"""Full-window extraction via the original HEVA extractor; case-level cache."""
from __future__ import annotations
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from common import config,setup,sha,dump,load_nc,require_same_grid

def one(job):
    row,c=job
    project,release,stage,out=setup(c)
    from dynamic_heva.three_case_analysis import extract_hazard
    case=row['case_id']
    signature=hashlib.sha256((row['input_signature_sha256']+sha(project/'src/dynamic_heva/three_case_analysis.py')+
                              json.dumps(c['thresholds'],sort_keys=True)+str(c['event_window_utc'])).encode()).hexdigest()
    directory=out/'cache/hazard'/case
    path=directory/'hazard_indicators.nc'
    meta=directory/'cache_signature.json'
    if path.exists() and meta.exists() and json.loads(meta.read_text()).get('signature')==signature:
        cached=True
    else:
        legacy=yaml_load(project/'config/five_case_equal_weight.yaml')
        legacy.update(output_root=str(out/'cache'),common_window_utc=c['event_window_utc'],thresholds=c['thresholds'])
        extract_hazard(case,dict(wrfout_dir=row['data_path'],label_cn=case),legacy,overwrite=True)
        cached=False
    static=load_nc(release/'static/static_equal_weight.nc')
    mask=static.analysis_mask.values.astype(bool)
    d=load_nc(path)
    if json.loads(d.attrs['output_interval_hours']) != [c['interval_minutes']/60]:
        raise ValueError(case+' irregular temporal intervals')
    require_same_grid(d.lat,d.lon,static.lat,static.lon)
    limits={'wind_max_ms':(0,100),'strong_wind_duration_h':(0,144),
            'rain_max_1h_mm':(0,2000),'rain_max_3h_mm':(0,3000),'rain_total_mm':(0,5000),'heavy_rain_duration_h':(0,144)}
    qc={}
    for k,(lo,hi) in limits.items():
        x=d[k].values[mask]
        if not np.isfinite(x).all() or np.min(x)<lo or np.max(x)>hi:
            raise ValueError(f'{case}: invalid meteorological values {k}')
        qc[k]={'min':float(x.min()),'max':float(x.max()),'mean':float(x.mean())}
    dump(meta,{'signature':signature,'input_signature_sha256':row['input_signature_sha256'],
               'extractor_sha256':sha(project/'src/dynamic_heva/three_case_analysis.py'),'qc':qc})
    return dict(case_id=case,status='PASS',cached=cached,path=str(path),**dict(d.attrs))

def yaml_load(p):
    import yaml
    return yaml.safe_load(p.read_text())

def run(c):
    _,_,_,out=setup(c)
    manifest=pd.read_csv(out/'config/case_manifest.csv')
    selected=manifest[manifest.included].to_dict('records')
    results=[];failed=[]
    with ProcessPoolExecutor(max_workers=c['workers']) as pool:
        futures={pool.submit(one,(r,c)):r['case_id'] for r in selected}
        for f in as_completed(futures):
            cid=futures[f]
            try:
                row=f.result();results.append(row)
                print(cid,'PASS', 'cached' if row['cached'] else 'extracted',flush=True)
            except Exception as e:
                failed.append({'case_id':cid,'error':repr(e)})
                print(cid,'FAIL',repr(e),flush=True)
                take=manifest.case_id==cid
                manifest.loc[take,['basic_qc_pass','included']]=False
                manifest.loc[take,'exclusion_reason']='full-window extraction QC: '+repr(e)
    manifest.to_csv(out/'config/case_manifest.csv',index=False)
    dump(out/'reports/extraction_qc.json',{'cases':sorted(results,key=lambda x:x['case_id']),'failed':failed})
    if c['reference_case'] not in manifest.loc[manifest.included,'case_id'].tolist():
        raise RuntimeError('reference member did not pass QC')
    print('QC passed:',len(results),'failed:',len(failed),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config');args=ap.parse_args()
    run(config(args.config) if args.config else config())
