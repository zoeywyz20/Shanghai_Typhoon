#!/usr/bin/env python3
"""One command rebuild; reuses unchanged per-case full-window hazard caches."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import sys
import yaml

ROOT=Path(__file__).resolve().parent
STAGES={
 'audit':['audit.py','archive_check.py'],
 'extract':['extract.py','validate_baseline.py'],
 'compute':['analysis.py'],
 'figures':['plot_figures.py','figure_qa.py'],
 'verify':['verify_outputs.py'],
 'report':['build_report.py','finalize.py']}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',default=str(ROOT/'config/analysis_config.yaml'))
    ap.add_argument('--reference-case',default=None,help='Reference member, default from config: case20')
    ap.add_argument('--stage',choices=['all']+list(STAGES),default='all')
    args=ap.parse_args()
    cfg=Path(args.config).resolve()
    c=yaml.safe_load(cfg.read_text())
    if args.reference_case:
        c['reference_case']=args.reference_case
        cfg=ROOT/'config/runtime_config.yaml';cfg.write_text(yaml.safe_dump(c,allow_unicode=True,sort_keys=False))
    out=Path(c['paths']['output_root']);(out/'logs').mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
               MPLCONFIGDIR=str(out/'cache/matplotlib'))
    selected=list(STAGES) if args.stage=='all' else [args.stage]
    with (out/'logs'/f'run_{args.stage}.log').open('w') as log:
        for group in selected:
            for script in STAGES[group]:
                label='RUN '+script
                print(label,flush=True);log.write(label+'\n');log.flush()
                with subprocess.Popen([sys.executable,str(ROOT/'scripts'/script),'--config',str(cfg)],
                      env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
                    for line in proc.stdout:
                        print(line,end='',flush=True);log.write(line);log.flush()
                    if proc.wait()!=0:raise SystemExit('Failed: '+script+'; see '+str(out/'logs'/f'run_{args.stage}.log'))
    print('COMPLETE:',out,flush=True)

if __name__=='__main__':main()
