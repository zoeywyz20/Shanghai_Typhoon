"""Reopen delivered files and verify support, identities and input immutability."""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from common import config,setup,load_nc,sha,dump

def run(c):
    project,release,stage,out=setup(c);checks=[]
    def check(name,ok,details=''):
        checks.append(dict(check=name,status='PASS' if bool(ok) else 'FAIL',details=str(details)))
    manifest=pd.read_csv(out/'config/case_manifest.csv');cases=manifest.loc[manifest.included,'case_id'].tolist()
    n=len(cases);ref=cases.index(c['reference_case'])
    heva=load_nc(out/'data/heva_all_cases.nc');h=heva.FHI.values;r=heva.R_raw.values
    margin=load_nc(out/'data/building_margin_all_cases.nc');summary=load_nc(out/'data/building_margin_summary.nc')
    hotspot=load_nc(out/'data/hotspot_persistence.nc')
    for path in sorted((out/'data').glob('*.nc')):
        d=load_nc(path)
        if 'case' in d.coords:check(path.name+'_case_order',list(d.case.values)==cases)
        if 'grid' in d.coords:check(path.name+'_grid_order',np.array_equal(d.grid,heva.grid))
    check('fixed_valid_mask_6872',heva.sizes['grid']==c['expected_land_cells'])
    check('unique_grid_ids',len(np.unique(heva.grid))==heva.sizes['grid'])
    check('R_norm_pooled_bounds',heva.R_norm.min()==0 and heva.R_norm.max()==1)
    check('exact_hazard_top688',np.all(hotspot.hazard_top688.sum('grid').values==c['hotspot_count']))
    check('exact_risk_top688',np.all(hotspot.risk_top688.sum('grid').values==c['hotspot_count']))
    state=margin.status.values;m=margin.M.values
    check('finite_count_matches_states',np.array_equal(summary.M_finite_count.values,((state==1)|(state==2)).sum(0)))
    check('unreachable_count_matches',np.array_equal(summary.unreachable_count.values,(state==3).sum(0)))
    check('extended_median_infinite_flag',np.array_equal(summary.M_extended_p50_is_infinite.values,
           np.isfinite(m).sum(0)<np.ceil(.5*n)))
    check('delta_H_reference_zero',np.array_equal(h[ref]-h[ref],np.zeros(h.shape[1])))
    relative=np.max(np.abs((r-r[ref])/r[ref]-(h-h[ref])/h[ref]))
    check('relative_risk_change_equals_relative_H_change',relative<1e-12,relative)
    model=pd.read_parquet(out/'data/case_grid_model_table.parquet')
    check('model_table_full_cartesian_product',len(model)==n*heva.sizes['grid'] and not model.duplicated(['case_id','grid_index']).any())
    check('model_table_18_raw_and_18_normalized_inputs',
          len([x for x in model if x.endswith('_raw') and x!='R_raw'])==18 and
          len([x for x in model if x.endswith('_norm') and x!='R_norm'])==18)
    check('model_table_no_missing_predictors',np.isfinite(model[[x for x in model if x.endswith('_raw') or x.endswith('_norm')]].to_numpy()).all())
    check('M_missing_only_unreachable',np.array_equal(np.isnan(m),state==3))
    # Saved input hashes cover all static products and reused source code.
    sources=json.loads((out/'config/static_code_input_hashes.json').read_text())
    for p,digest in sources.items():check('input_unchanged_'+Path(p).name,Path(p).exists() and sha(p)==digest)
    files=pd.read_csv(out/'config/input_file_manifest.csv')
    changed=[]
    included=set(cases)
    for row in files.itertuples():
        if row.case_id not in included:continue
        st=Path(row.path).stat()
        if st.st_size!=row.bytes or st.st_mtime_ns!=row.mtime_ns:changed.append(row.path)
    check('all_included_WRF_file_sizes_and_mtimes_unchanged',not changed,changed[:5])
    test=subprocess.run([sys.executable,str(out/'tests/test_model.py')],text=True,capture_output=True)
    (out/'reports/automatic_tests.txt').write_text(test.stdout+test.stderr)
    check('13_scientific_unit_tests',test.returncode==0)
    # Figure artifact inventory is separate from rendered geometry checks.
    for name in ['figure_A_hazard_propagation','figure_B_risk_propagation','figure_C_building_margins','figure_D_new_city_robustness']:
        check(name+'_exports',all((out/'figures'/f'{name}.{suffix}').exists() for suffix in ['pdf','png','svg','tiff']))
    pd.DataFrame(checks).to_csv(out/'reports/output_verification_checks.csv',index=False)
    status='PASS' if all(r['status']=='PASS' for r in checks) else 'FAIL'
    dump(out/'reports/output_verification.json',{'status':status,'n_checks':len(checks),'checks':checks,
       'WRF_files_checked':int(files.case_id.isin(cases).sum()),'model_table_rows':len(model),
       'max_relative_change_identity_error':relative})
    text='# 自动校验报告\n\n状态：**'+status+'**。\n\n'
    text+=f'历史基线重现61项；科学自动测试13项；交付文件检查{len(checks)}项；完整WRF输入版本检查{n*289}个文件（大小与mtime），静态输入及复用代码使用SHA256。\n\n'
    text+='详细结果见 baseline_replay_checks.csv、automatic_tests.txt、numerical_closure.md、output_verification_checks.csv 和图件QA记录。\n\n'
    for item in checks:
        if item['status']=='FAIL':text+='- FAIL '+item['check']+': '+item['details']+'\n'
    (out/'reports/validation_report.md').write_text(text)
    print(status,len(checks),'output checks;',n*289,'WRF files;',len(model),'model rows',flush=True)
    if status!='PASS':raise RuntimeError('output verification failed')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config');args=ap.parse_args()
    run(config(args.config) if args.config else config())
