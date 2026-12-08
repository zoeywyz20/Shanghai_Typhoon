"""Create a compact delivery status and SHA256 manifest of final artifacts."""
import argparse
import json
from pathlib import Path
import pandas as pd
from common import config,setup,sha,dump

def run(c):
    _,_,_,out=setup(c)
    manifest=pd.read_csv(out/'config/case_manifest.csv')
    cases=manifest.loc[manifest.included,'case_id'].tolist()
    verify=json.loads((out/'reports/output_verification.json').read_text())
    numerical=json.loads((out/'reports/numerical_closure.json').read_text())
    figures=json.loads((out/'reports/figure_qa_status.json').read_text())
    scope_path=out/'reports/figure_visual_review_scope.json'
    review=json.loads(scope_path.read_text()) if scope_path.exists() else {}
    image_hashes={p.name:sha(p) for p in sorted((out/'figures').glob('*.png'))}
    manual_current=(review.get('cases')==cases and review.get('png_sha256')==image_hashes and
       review.get('normalization_sha256')==sha(out/'config/normalization_parameters.json'))
    rows=[]
    for p in sorted(out.rglob('*')):
        rel=p.relative_to(out)
        if not p.is_file() or rel.parts[0] in ['cache','logs'] or p.name in ['delivery_manifest.csv','completion_status.json']:continue
        rows.append(dict(path=str(rel),bytes=p.stat().st_size,sha256=sha(p)))
    pd.DataFrame(rows).to_csv(out/'reports/delivery_manifest.csv',index=False)
    dump(out/'reports/completion_status.json',{'analysis_status':f'{len(cases)}-member '+('complete' if len(cases)==24 else 'provisional')+' analysis',
      'cases':cases,'pending_members':manifest.loc[~manifest.included,['case_id','effective_output_records','exclusion_reason']].to_dict('records'),
      'numerical_closure':numerical['status'],'output_verification':verify['status'],
      'automatic_figure_QA':figures['automatic_status'],'manual_figure_review_matches_current_exports':manual_current,
      'n_model_rows':verify['model_table_rows'],'n_WRF_source_files':verify['WRF_files_checked'],
      'n_hashed_delivery_artifacts':len(rows),'no_ML_or_clustering_performed':True})
    print('Delivery manifest:',len(rows),'artifacts; current manual figure review:',manual_current,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config');args=ap.parse_args()
    run(config(args.config) if args.config else config())
