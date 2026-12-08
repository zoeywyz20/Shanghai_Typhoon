"""Final PDF geometry/text audit and checked file manifest."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from .ensemble24 import ROOT, RELEASE, dump, sha

SKILL = Path('/home/wyz/.codex/skills/nature-figure/scripts')


def main():
    source = Path(__file__).with_name('ensemble24_figures.py')
    preflight = subprocess.run([sys.executable, str(SKILL / 'validate_figure.py'), str(source), '--json'], capture_output=True, text=True)
    (ROOT / 'qa/plot_source_preflight.json').write_text(preflight.stdout)
    assert preflight.returncode == 0, preflight.stdout
    rows = []
    for pdf in sorted((ROOT / 'figures').glob('*.pdf')):
        collision = ROOT / 'qa' / f'{pdf.stem}.collision.json'
        a = subprocess.run([sys.executable, str(SKILL / 'audit_figure_collisions.py'), str(pdf), '--json-out', str(collision)], capture_output=True, text=True)
        b = subprocess.run([sys.executable, str(SKILL / 'audit_pdf_text.py'), str(pdf), '--min-pt', '5', '--json'], capture_output=True, text=True)
        (ROOT / 'qa' / f'{pdf.stem}.text.json').write_text(b.stdout)
        data = json.loads(collision.read_text()) if collision.exists() else {}
        alignment = json.loads((ROOT / 'qa' / f'{pdf.stem}.alignment.json').read_text())
        row = dict(figure=pdf.stem, collision_verdict=data.get('verdict'), collision_fail=data.get('summary', {}).get('fail', -1),
                   collision_warn=data.get('summary', {}).get('warn', -1), collision_exit=a.returncode,
                   text_exit=b.returncode, alignment_verdict=alignment.get('verdict'))
        rows.append(row)
        print(row, flush=True)
    pd = __import__('pandas')
    pd.DataFrame(rows).to_csv(ROOT / 'qa/figure_qa.csv', index=False)
    assert len(rows) == 7
    assert not any(r['collision_fail'] or r['collision_exit'] or r['text_exit'] for r in rows), 'Figure QA needs fixes'
    # Hash every delivered artifact except this self-referential manifest.
    target = ROOT / 'analyze/output_manifest.csv'
    paths = sorted(p for p in ROOT.rglob('*') if p.is_file() and p != target)
    with target.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['relative_path', 'bytes', 'sha256'])
        for path in paths:
            writer.writerow([str(path.relative_to(ROOT)), path.stat().st_size, sha(path)])
    print('QA COMPLETE', len(rows), 'figures;', len(paths), 'files', flush=True)


if __name__ == '__main__':
    main()
