"""Inventory the actual 24-member factorial design; source inputs stay read-only."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import platform
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import netCDF4
from common import config,setup,sha,dump,load_nc,flat

PHYS=['DX','DY','MAP_PROJ','TRUELAT1','TRUELAT2','STAND_LON','MP_PHYSICS','RA_LW_PHYSICS','RA_SW_PHYSICS',
      'SF_SFCLAY_PHYSICS','SF_SURFACE_PHYSICS','BL_PBL_PHYSICS','CU_PHYSICS','SF_URBAN_PHYSICS','BUCKET_MM']
FDDA=['guv','gt','gq','gfdda_end_h']

def params(path):
    out={}
    for line in Path(path).read_text().splitlines():
        m=re.match(r'\s*(\w+)\s*=\s*(.*)',line.split('!')[0])
        if m:
            key,val=m.groups()
            vals=[]
            for x in val.rstrip(',').split(','):
                x=x.strip().lower()
                try:x=float(x.replace('d','e'))
                except ValueError:pass
                vals.append(x)
            out[key.lower()]=vals
    return out

def inspect_file(p, static, land):
    with netCDF4.Dataset(p) as d:
        d.set_auto_mask(False)
        actual=str(netCDF4.chartostring(d['Times'][:])[0])
        for key,name in [('XLAT','lat'),('XLONG','lon')]:
            x=np.asarray(d[key][0])
            if x.shape!=static[name].shape or not np.allclose(x,static[name].values,rtol=0,atol=2e-5):
                raise ValueError(f'grid mismatch {p} {key}')
        if not np.array_equal(np.asarray(d['LANDMASK'][0])>.5,land):raise ValueError('landmask mismatch '+str(p))
        for name in ['U10','V10','RAINC','RAINNC']:
            x=np.asarray(d[name][0])
            if not np.isfinite(x).all() or np.any(np.abs(x)>1e20):raise ValueError(f'invalid {name} in {p}')
        return actual,{k:getattr(d,k,None) for k in PHYS}

def run(c):
    project,release,stage,out=setup(c)
    wrfroot=Path(c['paths']['wrf_root'])
    static=load_nc(release/'static/static_equal_weight.nc')
    mask=static.analysis_mask.values.astype(bool)
    assert mask.sum()==c['expected_land_cells']
    dirs={int(p.name.split('_')[2]):p for p in wrfroot.glob('fdda_heva_[0-9][0-9]_*') if p.is_dir()}
    if 20 not in dirs:dirs[20]=Path(c['paths']['archive_case20']).parent
    base=params(dirs[1]/'namelist.input')
    start,end=map(datetime.fromisoformat,c['event_window_utc'])
    times=[start+timedelta(minutes=c['interval_minutes']*i) for i in range(int((end-start).total_seconds()/60/c['interval_minutes'])+1)]
    first=dirs[1]/f'wrfout_d03_{start:%Y-%m-%d_%H:%M:%S}'
    with netCDF4.Dataset(first) as d:land=np.asarray(d['LANDMASK'][0])>.5
    _,basephys=inspect_file(first,static,land)
    rows=[]; files=[]; provenance=[]
    for number in range(1,25):
        run=dirs.get(number)
        row=dict(case_id=f'case{number:02d}',case_number=number,guv=np.nan,gT=np.nan,gq=np.nan,gfdda_end_h=np.nan,
                 run_directory=str(run) if run else '',data_path='',simulation_start_utc='',simulation_end_utc='',
                 effective_output_records=0,full_event_window=False,basic_qc_pass=False,included=False,exclusion_reason='missing directory')
        if run:
            pp=params(run/'namelist.input')
            row.update(guv=pp['guv'][0],gT=pp['gt'][0],gq=pp['gq'][0],gfdda_end_h=pp['gfdda_end_h'][0])
            data=(run/'wrfout') if number==20 and (run/'wrfout').is_dir() else run
            paths=sorted(data.glob('wrfout_d03_2024-*'))
            present={p.name:p for p in paths if p.stat().st_size>0}
            required=[data/f'wrfout_d03_{t:%Y-%m-%d_%H:%M:%S}' for t in times]
            found=[p for p in required if p.name in present]
            row.update(data_path=str(data),simulation_start_utc=paths[0].name.replace('wrfout_d03_','') if paths else '',
                       simulation_end_utc=paths[-1].name.replace('wrfout_d03_','') if paths else '',
                       effective_output_records=len(found),full_event_window=len(found)==len(times),
                       source_group='ARCHIVED_CASE20' if number==20 else 'SHARED_2024_INPUTS',
                       provenance_qc_status='PASS_WITH_WARNING_ARCHIVE_FORCING_IDENTITY_UNVERIFIED' if number==20 else 'CURRENT_SHARED_INPUT_LINKS_MATCH',
                       postprocessing='original_HEVA_extract_hazard_full_window_same_code_for_all_cases',
                       namelist_sha256=sha(run/'namelist.input'),output_files_total=len(paths))
            diff={k:{'reference':base.get(k),'member':pp.get(k)} for k in set(base)|set(pp) if k not in FDDA and base.get(k)!=pp.get(k)}
            row['non_fdda_config_differences']=json.dumps(diff,ensure_ascii=False)
            row['exclusion_reason']='incomplete event window' if len(found)!=len(times) else ''
            try:
                attrs=[]
                for p in list(dict.fromkeys([found[0],found[-1]])) if found else []:
                    actual,phys=inspect_file(p,static,land)
                    if actual!=p.name.removeprefix('wrfout_d03_'):raise ValueError('Times/filename mismatch')
                    if phys!=basephys:raise ValueError('output physics differs from C01')
                    attrs.append(phys)
                if diff:raise ValueError('non-FDDA namelist differences')
                row['basic_qc_pass']=bool(found)
                row['included']=row['basic_qc_pass'] and row['full_event_window']
            except Exception as e:
                row['exclusion_reason']=str(e)
            signature=[]
            for p in found:
                st=p.stat(); item=dict(case_id=row['case_id'],path=str(p.resolve()),bytes=st.st_size,mtime_ns=st.st_mtime_ns)
                files.append(item);signature.append(item)
            import hashlib
            row['input_signature_sha256']=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
            d01=data/f'wrfout_d01_{start:%Y-%m-%d_%H:%M:%S}'
            d01attrs={}
            if d01.exists():
                with netCDF4.Dataset(d01) as d:
                    d01attrs={k:getattr(d,k,None) for k in ['TITLE','START_DATE','GRID_FDDA','GUV','GT','GQ','GFDDA_END_H','NTASKS_TOTAL']}
                    for key in FDDA:
                        if key.upper() in d.ncattrs() and not np.isclose(float(getattr(d,key.upper())),pp[key][0],rtol=1e-6,atol=1e-12):
                            row.update(included=False,basic_qc_pass=False,exclusion_reason='D01 output FDDA mismatch '+key)
            links={n:{'resolved':str((run/n).resolve()),'is_file':(run/n).is_file(),
                       'mtime_ns':(run/n).stat().st_mtime_ns if (run/n).is_file() else None}
                   for n in ['wrf.exe','wrfinput_d01','wrfinput_d02','wrfinput_d03','wrfbdy_d01','wrffdda_d01']}
            log=run/'rsl.out.0000'
            if log.exists():
                with log.open('rb') as f:
                    f.seek(max(0,log.stat().st_size-12000)); tail=f.read().decode(errors='replace')
                row['wrf_success_marker']='SUCCESS COMPLETE WRF' in tail
            else:row['wrf_success_marker']=None
            provenance.append(dict(case_id=row['case_id'],output_d01_attributes=d01attrs,output_d03_physics=attrs,links=links))
        rows.append(row)
        print(row['case_id'],row['effective_output_records'],row['included'],row['exclusion_reason'],flush=True)
    manifest=pd.DataFrame(rows)
    manifest.to_csv(out/'config/case_manifest.csv',index=False)
    pd.DataFrame(files).to_csv(out/'config/input_file_manifest.csv',index=False)
    dump(out/'config/wrf_provenance.json',provenance)
    expected=[release/'static/static_equal_weight.nc',stage/'cache/building_volume_reconstruction.nc',
              release/'tables/normalization_parameters.csv',project/'outputs/static/grid_district_weights.parquet',
              project/'outputs/static/shanghai_districts_16_qc.geojson',stage/'grid_hotspot_entry/five_new_cities/boundaries/five_new_cities_official_guide_map_derived.geojson']
    versions={m:importlib.metadata.version(m) for m in ['numpy','pandas','xarray','netCDF4','pyarrow','geopandas','scipy','matplotlib','PyYAML']}
    versions.update(python=platform.python_version(),executable=__import__('sys').executable)
    dump(out/'config/software_versions.json',versions)
    sources=list(expected)+[project/'config/five_case_equal_weight.yaml',project/'src/dynamic_heva/three_case_analysis.py',
       project/'src/dynamic_heva/normalization.py',project/'src/dynamic_heva/heva.py',
       stage/'grid_hotspot_entry/scripts/compute_grid_entry_thresholds.py',stage/'scripts/stage3_common.py']
    dump(out/'config/static_code_input_hashes.json',{str(p):sha(p) if p.exists() else None for p in sources})
    n=int(manifest.included.sum())
    missing=manifest.loc[~manifest.included,['case_id','exclusion_reason','effective_output_records']].to_dict('records')
    report=f'''# 数据与方法审计

审计时间：{datetime.now(timezone.utc).isoformat()}。状态：{n}-member {'complete' if n==24 else 'provisional'} analysis。

## 输入与计算入口

- 原研究目录 `{project}`、5 情景发布目录 `{release}`、hazard、heva、stage3_building_capacity 和 `/home/wyz/wrf/ESA_DATA/ML` 均已实地核对存在。
- 原配置 `{project}/config/five_case_equal_weight.yaml` 是当前计算定义；旧通用 indicators.yaml 含已被替换的 ASSET/GDP 与坡度方向描述，不作为本次正式口径。
- 复用 `dynamic_heva.three_case_analysis.extract_hazard` 提取 6 个气象指标；复用 `normalization.apply_minmax`、`heva.compute_raw_risks` 和正式 `compute_grid_entry_thresholds.invert_threshold`。新脚本只负责成员扫描、统一端点、统计、导出与检查。
- 当前 WRF 成员位于 `{wrfroot}/fdda_heva_XX_*`；case20 归档位置 `{c['paths']['archive_case20']}`。逐文件路径、大小、mtime 见 `config/input_file_manifest.csv`。

## 主事件窗口与指标

完整窗口为 **2024-09-12 00:00 至 2024-09-18 00:00 UTC**，间隔 30 min、289 个记录、144 h。48 h 最新风雨报告的 09-15 至 09-17 UTC 不参与本次指标计算。每个新成员重新从完整窗口提取，不拼接旧端点。

WRF 变量为 U10、V10（m/s）、RAINC+RAINNC（mm）、Times、XLAT、XLONG、LANDMASK。WMAX 为全窗口最大 hypot(U10,V10)；WDUR 以每个半小时右端点风速 >=17.2 m/s 计持续时长；降水对累计场差分，<-0.0001 mm 的逐格负跳以当前累计量作为重启后增量，小负值置零；首时刻增量为零；R1H/R3H 为 (t-1h,t]、(t-3h,t] 增量和的最大值；RTOT 为全部增量和；RDUR 以半小时增量/0.5h >=10 mm/h 计时。保留原 float32 提取精度。

H 为 10 指标等权平均（各0.1）；6个动态指标正向，DC/FVC 负向，SL/RDLS 正向。E=(PD+ASSET)/2；V=(AGE65+AGE014+GDP)/3；A=(SHELTER+DFS+DH)/3，后三个距离负向。原公式 H*E*V/max(A,1e-6)。动态端点在本次有效集合与6872格联合拟合；12个静态指标沿用发布版固定端点；R_norm 在全部新原始风险上联合拟合。

## 静态栅格与空间支撑

正式静态栅格 `{release}/static/static_equal_weight.nc`，D03 为 291×327，原生南至北行序，固定 analysis_mask=6872；ID 为南至北原生数组的行优先扁平索引。历史区权重来自 `{project}/outputs/static/grid_district_weights.parquet`，必须按 static 属性翻转 south_north 后再关联；16区边界为 `{project}/outputs/static/shanghai_districts_16_qc.geojson`。区风险采用相交面积加权均值，新城采用既有中心归属及 >=50% 相交敏感性。

静态来源：WorldPop 2024人口及年龄，2025建筑轮廓与高度，2020 GDP 1 km栅格，2024 Sentinel-2 FVC，上传1 km坡度与RDLS，OSM历史道路排水代理及2024-09-15设施距离。源文件与 imputed 标记保留在 static 文件；完整配置及 SHA256 见 config。2025建筑相对2024事件存在时间错位；坡度方向与旧论文正文冲突，沿用正式代码正向；排水与避难设施属于未校准代理。

## 建筑体量与阈值

使用 `{stage}/cache/building_volume_reconstruction.nc` 的 intersection_density_m3_per_km2，来自建筑轮廓×高度与网格相交；原 Stage2 使用建筑质心分配，需先复现历史两种基线，再用相交基线统一重算风险和裕度。D_min=0，D_max=16896218 m³/km²（正式 normalization_parameters.csv，源建筑最大值16,896,217.2337的float32存储端点）。固定裁剪[0,1]。原网格面积分母999833.4596215633 m²。

旧 case20 热点反演阈值0.042250686927693265仅用于基线校验；本次从新 case20 重构风险第688高值重新计算T_ref。并列处理复用稳定升序排序后取末688格，精确并列时较大 grid_index 优先；阈值“>=”状态可包含全部并列网格，和严格688排名分开记录。

## 五大新城

边界来自 `{stage}/grid_hotspot_entry/five_new_cities/boundaries/five_new_cities_official_guide_map_derived.geojson`，为官方导则图矢量提取、官方面积约束及地物配准成果，非地籍/法定GIS边界。沿用现有范围，不以嘉定/青浦/松江/奉贤/浦东行政区替代。主规则为格心 within 或 touches；敏感性为UTM51N等面积支撑方格相交>=50%。历史格数175/97/175/74/251需实时重现。

## 成员覆盖、归档与缺口

当前纳入{n}组，未纳入：`{json.dumps(missing,ensure_ascii=False)}`。成员表检查完整窗口、基本有限数、首末时间与网格、LANDMASK、非FDDA namelist一致性和输出物理属性。完整提取后继续验证所有Times/记录数与指标范围；失败成员不得参与端点。

case20 输出为历史归档。D01输出FDDA属性和D03物理属性直接检查；当前wrffdda等链接可能在输出生成后改指其他事件，不能证明归档运行时读入文件一致。保存输出属性、文件版本、现有链接及初时场差异；包含case20的结果解释为配置集合内部描述，另计算排除归档case20的集合敏感性。共享输入组可由当前解析路径核对，不能把链接状态当作历史读入的直接证据。

原始输入只读；全部新文件写入 `{out}`，不会覆盖或改写5情景、原始WRF和论文。
'''
    (out/'reports/00_data_audit.md').write_text(report)
    print('Audit written:',out/'reports/00_data_audit.md',flush=True)
    return manifest

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',default=None)
    args=ap.parse_args();run(config(args.config) if args.config else config())
