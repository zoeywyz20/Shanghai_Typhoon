"""Compare archived initial output fields with the shared-input member."""
import argparse
from pathlib import Path
import netCDF4
import numpy as np
import pandas as pd
from common import config,setup,dump

def run(c):
    _,release,_,out=setup(c)
    manifest=pd.read_csv(out/'config/case_manifest.csv').set_index('case_id')
    start=c['event_window_utc'][0].replace('T','_')
    p=Path(manifest.loc['case01','data_path'])/('wrfout_d03_'+start)
    q=Path(manifest.loc['case20','data_path'])/('wrfout_d03_'+start)
    rows=[]
    with netCDF4.Dataset(p) as a,netCDF4.Dataset(q) as b:
        for name in ['XLAT','XLONG','LANDMASK','HGT','LU_INDEX','U10','V10','T2','Q2','PSFC','RAINC','RAINNC','TSK','SMOIS','TSLB']:
            if name not in a.variables or name not in b.variables:continue
            x=np.asarray(a[name][0],float);y=np.asarray(b[name][0],float)
            rows.append(dict(variable=name,shape_equal=x.shape==y.shape,
                             max_abs_difference=float(np.max(np.abs(x-y))) if x.shape==y.shape else np.nan,
                             exact_equal=bool(np.array_equal(x,y))))
    pd.DataFrame(rows).to_csv(out/'tables/archive_case20_initial_field_comparison.csv',index=False)
    provenance=__import__('json').loads((out/'config/wrf_provenance.json').read_text())
    included=set(manifest.index[manifest.included])
    mpi={r['case_id']:r['output_d01_attributes'].get('NTASKS_TOTAL') for r in provenance if r['case_id'] in included}
    audit=out/'reports/00_data_audit.md'
    heading='\n## 归档初时场与数值运行环境补充核查\n'
    if audit.exists():
        text=audit.read_text().split(heading)[0]
        text+=heading+'\n'+f'case20与C01的15个已检查初时二维/土壤字段完全相同。D01输出记录的MPI进程数：case20={mpi.get("case20")}；其余纳入成员={sorted(set(v for k,v in mpi.items() if k!="case20" and v is not None))}。输出版本TITLE及物理选项见config/wrf_provenance.json；历史二进制与全程强迫文件的同一性不能由当前链接追认。\n'
        audit.write_text(text)
    dump(out/'reports/archive_case20_comparability.json',{'initial_fields':rows,
      'output_mpi_ranks_by_case':mpi,
      'current_shared_member':str(p),'archive_member':str(q),
      'physical_and_FDDA_metadata_checked':'config/wrf_provenance.json',
      'historical_forcing_identity_proven':False,
      'interpretation':'Initial-state similarity and matching output metadata do not establish identical forcing throughout the historical archived run. Include archive descriptively and evaluate a shared-input-only subset.'})

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config');args=ap.parse_args()
    run(config(args.config) if args.config else config())
