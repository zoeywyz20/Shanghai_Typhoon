"""Render complete 24-case OOF attributions as bar/beeswarm overlays.

The quantitative grid answers which features dominate the frozen HEVA
surrogate and how their signed contributions vary with predictor values.
Each single-panel figure combines magnitude bars with the full distribution;
the top and bottom axes have different meanings. The reference's Python
layout is structurally adapted to the two existing feature-level models.
No model fitting, SHAP recomputation, observation exclusion or sampling occurs.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/heva_24cases_overlay_mpl')
import numpy as np
import pandas as pd
import shap
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize
from .config import INDICATORS

ML = Path(__file__).resolve().parents[1]
ROOT = ML / 'cases24'
OUT = ROOT / 'figures/reference_style'
QA = ROOT / 'qa/reference_style'
MATERIALS = ML.parent / 'materials/figures'
SKILL = Path('/home/wyz/.codex/skills/nature-figure/scripts')
sys.path.insert(0, str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def configure():
    font = '/usr/share/fonts/google-droid/DroidSansFallback.ttf'
    font_manager.fontManager.addfont(font)
    chinese = font_manager.FontProperties(fname=font).get_name()
    mpl.rcParams.update({
        'font.family': ['DejaVu Sans', chinese],
        'font.sans-serif': ['DejaVu Sans', chinese],
        'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 7,
        'ytick.labelsize': 7, 'axes.linewidth': .6,
        'axes.spines.top': False, 'axes.spines.right': False,
        'pdf.fonttype': 42, 'svg.fonttype': 'none',
        'axes.unicode_minus': False, 'savefig.facecolor': 'white',
    })


def make_figure(level):
    source = ROOT / 'SHAP' / f'pooled_XGB_{level}_raw.parquet'
    source_hash = sha(source)
    frame = pd.read_parquet(source)
    features = ['F_H', 'F_E', 'F_V', 'F_A'] if level == 'dimension' else list(INDICATORS)
    original_features = features.copy()
    expected_cases = {f'case{i:02d}' for i in range(1, 25)}
    assert len(frame) == 24 * 6872
    assert set(frame.scenario) == expected_cases
    assert frame.groupby('scenario').size().eq(6872).all()
    assert not frame.duplicated(['scenario', 'grid_id']).any()
    assert frame.groupby('grid_id').fold.nunique().eq(1).all()
    columns = features + ['shap_' + name for name in features]
    assert np.isfinite(frame[columns].to_numpy()).all()
    assert ((frame[features] >= 0) & (frame[features] <= 1)).all().all()
    error = np.abs(frame.expected_value + frame[['shap_' + f for f in features]].sum(axis=1)
                   - frame.OOF_prediction)
    assert error.max() < 1e-4
    means = {name: float(frame['shap_' + name].abs().mean()) for name in features}
    features = sorted(features, key=lambda name: -means[name])
    values = frame[['shap_' + name for name in features]].to_numpy()
    predictors = frame[features].to_numpy()
    importance = np.abs(values).mean(axis=0)
    display = {'F_H': '危险性 H', 'F_E': '暴露度 E',
               'F_V': '脆弱性 V', 'F_A': '适应能力 A'}
    names = [display.get(name, name) for name in features]
    table = pd.DataFrame({
        'rank': np.arange(1, len(features) + 1), 'feature': features,
        'display_label': names, 'mean_abs_oof_shap': importance,
        'share_percent': importance / importance.sum() * 100,
        'color_p05': np.percentile(predictors, 5, axis=0),
        'color_p95': np.percentile(predictors, 95, axis=0),
        'records_per_feature': len(frame),
    })
    stem = f'heva_24cases_{level}_shap_summary'
    table.to_csv(OUT / f'{stem}.source_data.csv', index=False)

    if level == 'dimension':
        fig = plt.figure(figsize=(5.2, 3.6))
        rect, cbar_rect = [.22, .22, .60, .48], [.86, .22, .02, .48]
        title, color_label = '四维主模型：维度 SHAP 贡献', '维度值（各维度内）'
    else:
        fig = plt.figure(figsize=(5.2, 5.5))
        rect, cbar_rect = [.17, .13, .65, .69], [.86, .13, .02, .69]
        title, color_label = '18 指标模型：单指标 SHAP 贡献', '指标值（各指标内）'
    fig.text(rect[0], .965, title, fontsize=9.5, va='top')
    fig.text(rect[0], .91 if level == 'dimension' else .925,
             '24 个情景 · 164,928 条空间 OOF 记录', fontsize=7, va='top', color='.35')
    ax = fig.add_axes(rect)
    # The seed controls vertical packing/draw order only; all real rows survive.
    np.random.seed(42)
    shap.plots.beeswarm(
        shap.Explanation(values=values, data=predictors, feature_names=names),
        max_display=len(features), order=np.arange(len(features)),
        color=plt.get_cmap('coolwarm'), color_bar=False, plot_size=None,
        show=False, ax=ax, s=2.2, alpha=.55, group_remaining_features=False,
    )
    nonempty = [c for c in ax.collections if len(c.get_offsets())]
    assert len(nonempty) == len(features)
    feature_checks = []
    for collection, feature in zip(nonempty, reversed(features)):
        offsets = np.asarray(collection.get_offsets())
        assert len(offsets) == len(frame)
        assert np.array_equal(np.sort(offsets[:, 0]), np.sort(frame['shap_' + feature].to_numpy()))
        collection.set_rasterized(True)
        feature_checks.append({'feature': feature, 'plotted_points': len(offsets),
                               'all_original_signed_values_preserved': True})
    ax.set_zorder(2)
    ax.patch.set_visible(False)
    ax.set_xlabel('OOF SHAP 值（对原始风险预测的贡献）', fontsize=7, labelpad=5)
    ax.set_ylabel('')
    ax.tick_params(axis='both', labelsize=7, length=2, pad=3)
    extent = float(np.abs(values).max()) * 1.08
    ax.set_xlim(-extent, extent)
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5, symmetric=True))
    ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%.2f'))
    ax.grid(axis='x', color='#e4e7eb', linewidth=.45)

    bars = ax.twiny()
    bars.set_zorder(1)
    bars.set_ylim(ax.get_ylim())
    cmap = plt.get_cmap('coolwarm')
    barcolors = [cmap(.15 + .70 * value / importance.max()) for value in importance]
    bars.barh(np.arange(len(features))[::-1], importance, height=.70,
              color=barcolors, alpha=.28, edgecolor='#89919b', linewidth=.3)
    bars.set_xlim(0, float(importance.max()) * 1.13)
    bars.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    bars.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%.3f'))
    bars.set_xlabel('平均绝对 OOF SHAP 值', labelpad=5)
    bars.tick_params(axis='x', labelsize=7, length=2, pad=3)
    bars.spines['top'].set_visible(True)
    bars.spines['top'].set_color('#8a8a8a')
    for side in ('bottom', 'left', 'right'):
        bars.spines[side].set_visible(False)
    assert np.array_equal(np.array([bar.get_width() for bar in bars.patches]), importance)

    cax = fig.add_axes(cbar_rect)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap), cax=cax)
    cb.set_ticks([0, 1], labels=['低', '高'])
    cb.ax.tick_params(labelsize=7, length=0, pad=3)
    cb.set_label(color_label, fontsize=7, labelpad=5)
    cb.outline.set_visible(False)
    fig.canvas.draw()
    assert np.allclose(ax.get_position().bounds, bars.get_position().bounds, atol=1e-12)
    # These are two x-scales on one plot, with an auxiliary colorbar.
    alignment = require_matplotlib_panel_alignment(
        fig, axes=[ax], json_out=QA / f'{stem}.alignment.json', strict=True,
    )
    prefix = OUT / stem
    fig.savefig(f'{prefix}.pdf', dpi=600)
    fig.savefig(f'{prefix}.svg', dpi=600)
    fig.savefig(f'{prefix}.png', dpi=600)
    fig.savefig(f'{prefix}.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)
    assert sha(source) == source_hash

    report = {
        'status': 'PASS', 'feature_level': level,
        'source': str(source.relative_to(ROOT)), 'source_sha256': source_hash,
        'rows': len(frame), 'scenarios': 24, 'unique_grids': 6872,
        'original_features': original_features, 'display_order': features,
        'features': len(features), 'plotted_points': len(frame) * len(features),
        'excluded_records': 0, 'sampling': False, 'retraining': False,
        'mapping': 'five-fold pooled spatial OOF, buffer 0, raw-risk target',
        'max_shap_additivity_error': float(error.max()),
        'bars': 'Mean absolute SHAP over all OOF records; separate top axis.',
        'points': 'All original signed SHAP values; bottom axis; point layers rasterized at 600 dpi.',
        'color': 'coolwarm: blue=low, red=high, per-feature 5th/95th percentiles; only display colors saturate.',
        'jitter_seed': 42,
        'uncertainty': 'Descriptive distribution of fixed case-grid records; not independent-event replicates or confidence intervals.',
        'alignment': alignment['verdict'],
        'axis_exemption': 'The top scale shares the primary plot rectangle exactly; colorbar is auxiliary.',
        'source_checks': feature_checks,
        'dimensions_inches': [5.2, 3.6 if level == 'dimension' else 5.5],
        'formats': ['PDF with editable text', 'SVG with editable text', '600 dpi PNG', '600 dpi LZW TIFF'],
    }
    dump(QA / f'{stem}.data_qa.json', report)
    print('EXPORTED', stem, report['plotted_points'], 'points', flush=True)
    return stem, report


def audit(stems):
    source = Path(__file__)
    preflight = subprocess.run([sys.executable, str(SKILL / 'validate_figure.py'),
                               str(source), '--json'], text=True, capture_output=True)
    (QA / 'plot_source_preflight.json').write_text(preflight.stdout)
    assert preflight.returncode == 0, preflight.stdout + preflight.stderr
    results = []
    for stem in stems:
        pdf = OUT / f'{stem}.pdf'
        collision_path = QA / f'{stem}.collision.json'
        collision = subprocess.run([
            sys.executable, str(SKILL / 'audit_figure_collisions.py'), str(pdf),
            '--json-out', str(collision_path), '--overlay-pdf', str(QA / f'{stem}.collision.pdf'),
        ], text=True, capture_output=True)
        text = subprocess.run([
            sys.executable, str(SKILL / 'audit_pdf_text.py'), str(pdf), '--min-pt', '5', '--json',
        ], text=True, capture_output=True)
        (QA / f'{stem}.text.json').write_text(text.stdout)
        collision_data = json.loads(collision_path.read_text())
        assert collision.returncode == 0, collision.stdout + collision.stderr
        assert text.returncode == 0, text.stdout + text.stderr
        assert collision_data.get('summary', {}).get('fail') == 0
        results.append({'figure': stem, 'collision': collision_data['verdict'],
                        'fail': collision_data['summary']['fail'],
                        'warn': collision_data['summary']['warn'], 'text_exit': text.returncode,
                        'pdf_sha256': sha(pdf)})
        import fitz
        with fitz.open(pdf) as document:
            page = document[0]
            page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False).save(QA / f'{stem}.preview.png')
            text_runs = [span for block in page.get_text('dict')['blocks'] if 'lines' in block
                         for line in block['lines'] for span in line['spans']]
            assert text_runs and min(span['size'] for span in text_runs) >= 5
        print('AUDITED', results[-1], flush=True)
    dump(QA / 'automated_qa.json', results)
    return results


def publish(stems):
    for stem in stems:
        for suffix in ('pdf', 'svg', 'png', 'tiff'):
            source = OUT / f'{stem}.{suffix}'
            destination = MATERIALS / source.name
            shutil.copy2(source, destination)
            assert sha(source) == sha(destination)
    rows = []
    for folder in (OUT, QA):
        for path in sorted(folder.glob('*')):
            if path.is_file() and path.name != 'delivery_manifest.csv':
                rows.append({'relative_path': str(path.relative_to(ROOT)),
                             'bytes': path.stat().st_size, 'sha256': sha(path)})
    rows.append({'relative_path': str(Path('..') / 'ml_shap' / Path(__file__).name),
                 'bytes': Path(__file__).stat().st_size, 'sha256': sha(__file__)})
    pd.DataFrame(rows).to_csv(QA / 'delivery_manifest.csv', index=False)


def main():
    for folder in (OUT, QA, MATERIALS):
        folder.mkdir(parents=True, exist_ok=True)
    configure()
    stems = []
    for level in ('dimension', 'indicator'):
        stem, _ = make_figure(level)
        stems.append(stem)
    audit(stems)
    publish(stems)


if __name__ == '__main__':
    main()
