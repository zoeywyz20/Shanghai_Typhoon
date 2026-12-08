"""Audit exported figures in the existing environment with PyMuPDF."""
import argparse
import json
import subprocess
from pathlib import Path
from common import config,setup,dump

AUDIT_PYTHON='/home/wyz/miniconda3/bin/python'
SKILL=Path('/home/wyz/.codex/skills/nature-figure/scripts')

def run(c):
    _,_,_,out=setup(c);records=[]
    for pdf in sorted((out/'figures').glob('figure_*.pdf')):
        name=pdf.stem
        cp=subprocess.run([AUDIT_PYTHON,str(SKILL/'audit_figure_collisions.py'),str(pdf),'--json-out',
            str(out/f'reports/{name}.collision.json'),'--overlay-pdf',str(out/f'reports/{name}.collision.pdf')],capture_output=True,text=True)
        (out/f'reports/{name}.collision.txt').write_text(cp.stdout+cp.stderr)
        tp=subprocess.run([AUDIT_PYTHON,str(SKILL/'audit_pdf_text.py'),str(pdf),'--min-pt','5','--json'],capture_output=True,text=True)
        (out/f'reports/{name}.text.json').write_text(tp.stdout)
        records.append({'figure':name,'collision_exit_code':cp.returncode,'text_exit_code':tp.returncode})
        print(name,'collision',cp.returncode,'text floor',tp.returncode,flush=True)
    sp=subprocess.run([AUDIT_PYTHON,str(SKILL/'validate_figure.py'),str(out/'scripts/plot_figures.py')],capture_output=True,text=True)
    (out/'reports/figure_source_preflight.txt').write_text(sp.stdout+sp.stderr)
    dump(out/'reports/figure_qa_status.json',{'figures':records,'source_preflight_exit_code':sp.returncode,
        'automatic_status':'PASS' if sp.returncode==0 and all(x['collision_exit_code']==0 and x['text_exit_code']==0 for x in records) else 'FAIL',
        'manual_review':'see figure_visual_review.md; automatic geometry does not verify data interpretation'})
    if sp.returncode!=0 or any(x['collision_exit_code']!=0 or x['text_exit_code']!=0 for x in records):
        raise RuntimeError('figure QA failed; see reports')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config');args=ap.parse_args()
    run(config(args.config) if args.config else config())
