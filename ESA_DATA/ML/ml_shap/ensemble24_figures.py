"""All-record scientific figures for the 24-scenario HEVA surrogate."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable
from .ensemble24 import ROOT, CASES, INDICATORS

SKILL = Path('/home/wyz/.codex/skills/nature-figure/scripts')
sys.path.insert(0, str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 9,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 8,
    'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.linewidth': .7, 'savefig.facecolor': 'white'})
COLORS = dict(H='#4C78A8', E='#E69F00', V='#8C6BB1', A='#55A868')
LABELS = dict(F_H='Hazard (H)', F_E='Exposure (E)', F_V='Vulnerability (V)', F_A='Adaptation (A)')


def save(fig, name, excluded=()):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=ROOT / 'qa' / f'{name}.alignment.json',
        exclude_axes=list(excluded), tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    prefix = ROOT / 'figures' / name
    fig.savefig(f'{prefix}.pdf', bbox_inches='tight')
    fig.savefig(f'{prefix}.svg', bbox_inches='tight')
    fig.savefig(f'{prefix}.png', dpi=600, bbox_inches='tight')
    fig.savefig(f'{prefix}.tiff', dpi=600, bbox_inches='tight', pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)
    print('FIGURE', name, flush=True)


def packed_offsets(values, seed):
    """Deterministic signed layers within 100 equal-width SHAP bins; no sampling."""
    rng = np.random.default_rng(seed)
    span = float(np.ptp(values))
    bins = np.minimum(99, ((values - values.min()) / max(span, 1e-15) * 100).astype(int))
    offsets = np.zeros(len(values))
    for b in np.unique(bins):
        positions = np.flatnonzero(bins == b)
        rng.shuffle(positions)
        layer = np.arange(len(positions))
        offsets[positions] = ((layer + 1) // 2) * np.where(layer % 2, 1, -1)
    return offsets * (.34 / max(1, np.max(np.abs(offsets))))


def beeswarm(ax, frame, features):
    means = {f: float(frame['shap_' + f].abs().mean()) for f in features}
    order = sorted(features, key=lambda f: means[f], reverse=True)
    for i, feature in enumerate(order):
        values = frame['shap_' + feature].to_numpy()
        yy = i + packed_offsets(values, 42 + i)
        ax.scatter(values, yy, c=frame[feature].to_numpy(), s=.7, alpha=.35,
                   cmap='coolwarm', vmin=0, vmax=1, linewidths=0, rasterized=True)
    ax.axvline(0, color='.6', lw=.65, zorder=0)
    ax.set_yticks(range(len(order)), [LABELS.get(f, f) for f in order])
    ax.set_ylim(len(order) - .4, -.6)
    ax.set_xlabel('OOF SHAP contribution to raw risk')
    return order, means


def main():
    primary = pd.read_parquet(ROOT / 'SHAP/pooled_XGB_dimension_raw.parquet')
    indicator = pd.read_parquet(ROOT / 'SHAP/pooled_XGB_indicator_raw.parquet')
    metrics = pd.read_csv(ROOT / 'analyze/model_metrics.csv')
    shares = pd.read_csv(ROOT / 'analyze/dimension_group_shares_by_scenario.csv')
    # Contract: observed model reconstruction versus held-out surrogate predictions.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    fig.subplots_adjust(left=.10, right=.98, bottom=.19, top=.84, wspace=.38)
    for ax, frame, level, title in zip(axes, [primary, indicator], ['dimension', 'indicator'],
                                     ['Four HEVA dimensions', '18 normalized indicators']):
        m = metrics.loc[(metrics.scenario == 'pooled') & (metrics.feature_set == level) & (metrics.buffer == 0)].iloc[0]
        ax.hexbin(frame.R_raw, frame.OOF_prediction, gridsize=85, mincnt=1, bins='log', cmap='Blues', rasterized=True)
        lim = max(frame.R_raw.max(), frame.OOF_prediction.max()) * 1.02
        ax.plot([0, lim], [0, lim], '--', color='.4', lw=.7)
        lower = min(0., float(frame.OOF_prediction.min()) * 1.1)
        ax.set(xlim=(0, lim), ylim=(lower, lim), xlabel='HEVA raw risk', ylabel='OOF prediction',
               title=f'{title}\nR² = {m.r2:.4f}; RMSE = {m.rmse:.4f}')
    save(fig, '01_oof_reconstruction')
    # Contract: importance magnitude and signed distribution use every OOF row.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    fig.subplots_adjust(left=.16, right=.90, bottom=.20, top=.87, wspace=.58)
    order, means = beeswarm(axes[1], primary, ['F_H', 'F_E', 'F_V', 'F_A'])
    axes[0].barh(range(4), [means[f] for f in order], color=[COLORS[f[-1]] for f in order], height=.58)
    axes[0].set_yticks(range(4), [LABELS[f] for f in order])
    axes[0].set_ylim(3.6, -.6)
    axes[0].set_xlabel('Mean absolute OOF SHAP')
    axes[0].set_title('Global dimension importance')
    axes[1].set_title('All 164,928 OOF records')
    cax = fig.add_axes([.94, .23, .013, .58])
    bar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap='coolwarm'), cax=cax)
    bar.set_ticks([0, 1], labels=['Low', 'High']);bar.set_label('Dimension value')
    save(fig, '02_dimension_shap_distribution', [cax])
    # Contract: scenario rankings, without probability weights or inferential error bars.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 6.4))
    fig.subplots_adjust(left=.13, right=.97, bottom=.10, top=.88, wspace=.29)
    for ax, level, title in zip(axes, ['dimension', 'indicator'], ['Four-dimension model', 'Grouped 18-indicator model']):
        take = shares.loc[(shares.mapping == 'oof') & (shares.buffer == 0) & (shares.feature_set == level) & (shares.scenario != 'pooled')]
        pivot = take.pivot(index='scenario', columns='dimension', values='share').loc[list(CASES)]
        left = np.zeros(24)
        for group in 'HEVA':
            ax.barh(np.arange(24), pivot[group], left=left, color=COLORS[group], label=group, height=.75)
            left += pivot[group].to_numpy()
        ax.set_yticks(range(24), CASES)
        ax.set_ylim(23.7, -.7);ax.set_xlim(0, 1)
        ax.set_xlabel('Normalized mean absolute group SHAP')
        ax.set_title(title)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc='upper center', bbox_to_anchor=(.52, .98), frameon=False)
    save(fig, '03_scenario_dimension_shares')
    # Contract: all pairwise Exposure maps; dimension-level statistics only.
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9))
    fig.subplots_adjust(left=.08, right=.96, bottom=.30, top=.88, wspace=.30)
    caxes = []
    for ax, metric, title in zip(axes, ['spearman', 'jaccard'], ['Exposure SHAP Spearman', 'Exposure top-688 Jaccard']):
        mat = pd.read_csv(ROOT / 'analyze' / f'exposure_oof_dimension_buffer0_{metric}_matrix.csv', index_col=0)
        im = ax.imshow(mat.to_numpy(), cmap='viridis', vmin=float(mat.to_numpy().min()), vmax=1, aspect='auto', interpolation='nearest')
        ax.set_xticks(range(24), [c[-2:] for c in CASES], rotation=90, rotation_mode='anchor', ha='right', va='center', fontsize=6)
        ax.set_yticks(range(24), [c[-2:] for c in CASES], fontsize=6)
        ax.set_title(title);ax.set_xlabel('Scenario');ax.set_ylabel('Scenario')
        pos = ax.get_position()
        cax = fig.add_axes([pos.x0, .12, pos.width, .025]);caxes.append(cax)
        fig.colorbar(im, cax=cax, orientation='horizontal')
    save(fig, '04_exposure_spatial_stability', caxes)
    # Contract: raw signed feature associations, with 20 equal-count bin medians.
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.7))
    fig.subplots_adjust(left=.11, right=.98, bottom=.11, top=.92, wspace=.35, hspace=.45)
    for ax, feature in zip(axes.ravel(), ['F_H', 'F_E', 'F_V', 'F_A']):
        x, y = primary[feature].to_numpy(), primary['shap_' + feature].to_numpy()
        ax.scatter(x, y, s=.5, alpha=.07, c='#4C78A8', rasterized=True, linewidths=0)
        chunks = np.array_split(np.argsort(x, kind='stable'), 20)
        ax.plot([np.median(x[p]) for p in chunks], [np.median(y[p]) for p in chunks], color='#B44B45', lw=1)
        ax.set(xlabel=LABELS[feature], ylabel='OOF SHAP contribution', title=LABELS[feature])
    save(fig, '05_dimension_shap_dependence')
    # Contract: same cell-level mean Exposure contribution under OOF/final mapping.
    final = pd.read_parquet(ROOT / 'SHAP/final_all24_XGB_dimension_raw.parquet')
    maps = [f.groupby('grid_id').agg(lon=('lon', 'first'), lat=('lat', 'first'), value=('shap_F_E', 'mean')) for f in (primary, final)]
    limit = max(float(np.max(np.abs(m.value))) for m in maps)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.2))
    fig.subplots_adjust(left=.09, right=.98, bottom=.25, top=.88, wspace=.30)
    for ax, data, title in zip(axes, maps, ['Spatial OOF mappings', 'One final all-data model']):
        ax.scatter(data.lon, data.lat, c=data.value, s=3.8, marker='s',
                   cmap='RdBu_r', norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), linewidths=0, rasterized=True)
        ax.set(xlabel='Longitude (°E)', ylabel='Latitude (°N)', title=title)
    cax = fig.add_axes([.25, .10, .54, .025])
    fig.colorbar(ScalarMappable(norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), cmap='RdBu_r'), cax=cax, orientation='horizontal', label='Mean Exposure SHAP across 24 scenarios')
    save(fig, '06_exposure_contribution_maps', [cax])
    # Supplement: all 2,968,704 indicator/record contributions, rasterized only.
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    fig.subplots_adjust(left=.17, right=.87, bottom=.10, top=.93)
    beeswarm(ax, indicator, list(INDICATORS))
    ax.set_title('18-indicator XGBoost · all 164,928 records per feature')
    cax = fig.add_axes([.91, .25, .014, .50])
    bar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap='coolwarm'), cax=cax)
    bar.set_ticks([0, 1], labels=['Low', 'High']);bar.set_label('Normalized indicator value')
    save(fig, 'S01_indicator_shap_distribution', [cax])


if __name__ == '__main__':
    main()
