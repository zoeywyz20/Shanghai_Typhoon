"""Render matched all-record OOF plots and spatial diagnostics for the slide deck."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from .config import FEATURE_SETS
from .ensemble24 import dump
from .ensemble24_comparison import LABELS, OUT, atomic_save, result_path
from .ensemble24_figures import packed_offsets
from .ensemble24_reference_style import configure
from .ensemble24_slide_results import MODELS, load_data, predictions


FIGURES = OUT / 'figures'
QA = OUT / 'qa/figures'
BOUNDARY = OUT.parents[3] / 'dynamic_heva/outputs/static/shanghai_districts_16_qc.geojson'
NAVY = '#18304b'
FOLD_COLORS = ['#30759a', '#c47e36', '#7a6294', '#4c927d', '#ba6663']
MODEL_COLORS = {'RF': '#297c77', 'XGB': '#35577e', 'LGBM': '#b96f39'}
DIMENSIONS = {'F_H': '危险性 H', 'F_E': '暴露度 E', 'F_V': '脆弱性 V', 'F_A': '适应能力 A'}
LEVELS = ('dimension', 'indicator')

sys.path.insert(0, str(Path.home() / '.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment


def save(fig, stem, axes=None):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, axes=axes, json_out=QA / f'{stem}.alignment.json', strict=True)
    for suffix in ('.pdf', '.svg', '.png'):
        atomic_save(FIGURES / f'{stem}{suffix}',
                    lambda pending: fig.savefig(pending, format=suffix[1:], dpi=300))
    plt.close(fig)
    print('FIGURE', stem, flush=True)


def section_labels(fig, y, text, size=11):
    fig.text(.5, y, text, va='center', ha='center', fontsize=size, color=NAVY)


def performance(models=MODELS):
    frame = load_data()
    metric = pd.read_csv(OUT / 'metrics_comparison.csv').query("scenario == 'pooled' and buffer_grid_cells == 0")
    samples = {name: {lv: predictions(frame, name, lv, 0) for lv in LEVELS} for name in models}
    low = min(-.008, min(float(item.OOF_prediction.min()) for group in samples.values() for item in group.values()) * 1.06)
    high = max(.375, max(float(item.OOF_prediction.max()) for group in samples.values() for item in group.values()) * 1.04)
    joint = len(models) > 1
    rows, cols = (2, len(models)) if joint else (1, 2)
    fig, axes = plt.subplots(rows, cols, figsize=(10.9, 6.2) if joint else (7.6, 3.45), squeeze=False)
    fig.subplots_adjust(left=.14 if joint else .12, right=.905, top=.85, bottom=.125 if joint else .19,
                        wspace=.26, hspace=.36)
    bins, counts = [], []
    for i, lv in enumerate(LEVELS):
        for j, name in enumerate(models):
            ax = axes[i, j] if joint else axes[0, i]
            group = samples[name][lv]
            artist = ax.hexbin(group.R_raw, group.OOF_prediction, gridsize=82, mincnt=1,
                               extent=(low, high, low, high), cmap='Blues', linewidths=0, rasterized=True)
            point_count = int(artist.get_array().sum())
            if point_count != len(group):
                raise ValueError('Hexbin omits observations')
            bins.append(artist)
            counts.append(dict(model=name, level=lv, represented_rows=point_count))
            ax.plot([low, high], [low, high], '--', lw=.7, c='#68778b', zorder=2)
            ax.set(xlim=(low, high), ylim=(low, high), xticks=[0, .1, .2, .3], yticks=[0, .1, .2, .3])
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
            ax.tick_params(axis='both', length=2.5, labelsize=9)
            scores = metric.query('feature_set == @lv and model == @name').iloc[0]
            text = f'R² = {scores.r2:.4f}   RMSE = {scores.rmse:.5f}'
            if not joint:
                level_label = '四个 HEVA 维度' if lv == 'dimension' else '18 个归一化指标'
                text = f'{level_label}\n{text}'
            ax.set_title(text, pad=7, fontsize=9.5, color=NAVY)
            if joint and i == 0:
                ax.tick_params(labelbottom=False)
            if (joint and j != 0) or (not joint and i != 0):
                ax.tick_params(labelleft=False)
    if joint:
        for name, ax in zip(models, axes[0]):
            bbox = ax.get_position()
            fig.text((bbox.x0 + bbox.x1) / 2, .953, LABELS[name], ha='center', va='center', fontsize=13,
                     color=MODEL_COLORS[name], weight='bold')
        for row, label in enumerate(('四维输入', '18 指标输入')):
            bbox = axes[row, 0].get_position()
            fig.text(.026, (bbox.y0 + bbox.y1) / 2, label, rotation=90, rotation_mode='anchor', ha='center',
                     va='center', fontsize=11, color=NAVY)
    else:
        section_labels(fig, .96, LABELS[models[0]], 12)
    fig.text(.072 if joint else .038, .49, 'OOF 预测', rotation=90, rotation_mode='anchor',
             ha='center', va='center', fontsize=10, color=NAVY)
    section_labels(fig, .049 if joint else .061, 'HEVA 原始风险', 10)
    norm = LogNorm(vmin=1, vmax=max(float(h.get_array().max()) for h in bins))
    for artist in bins:
        artist.set_norm(norm)
    cax = fig.add_axes([.924, .125 if joint else .19, .009, .725 if joint else .65])
    cb = fig.colorbar(bins[0], cax=cax)
    cb.ax.tick_params(labelsize=8, length=2)
    cb.set_label('网格—情景记录数', size=8, labelpad=5)
    cb.outline.set_visible(False)
    stem = 'oof_reconstruction_comparison' if joint else f'{models[0]}_oof_reconstruction'
    dump(QA / f'{stem}.data.json', counts)
    save(fig, stem, axes=axes.ravel().tolist())


def shap_points(ax, bars, frame, order, extent, magnitude_limit, seed):
    checks = []
    # Randomness affects draw order and vertical packing, not the data values.
    rng = np.random.default_rng(seed)
    cmap = mpl.colormaps['coolwarm']
    bar_means = []
    for i, feature in enumerate(order):
        values = frame[f'shap_{feature}'].to_numpy()
        predictors = frame[feature].to_numpy()
        mean = np.abs(values).mean()
        bar_means.append(mean)
        lo, hi = np.quantile(predictors, [.05, .95])
        if lo == hi:
            lo, hi = float(predictors.min()), float(predictors.max())
        perm = rng.permutation(len(values))
        jitter = packed_offsets(values, seed + i) * .90
        collection = ax.scatter(values[perm], i + jitter[perm], c=predictors[perm], cmap=cmap,
                                vmin=lo, vmax=hi, s=1.18 if len(order) > 4 else 1.55,
                                alpha=.55, linewidths=0, rasterized=True, zorder=3)
        shown = np.asarray(collection.get_offsets())
        if not np.array_equal(shown[:, 0], values[perm]):
            raise ValueError(f'Changed or missing SHAP values for {feature}')
        checks.append(dict(feature=feature, rows=len(shown), mean_absolute_shap=float(mean),
                           color_vmin=float(lo), color_vmax=float(hi)))

    colors = [cmap(.12 + .76 * m / max(bar_means)) for m in bar_means]
    bars.barh(range(len(order)), bar_means, height=.71, color=colors, alpha=.26, linewidth=0)
    bars.set(xlim=(0, magnitude_limit), ylim=(len(order) - .52, -.48))
    bars.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 4, 5, 10]))
    bars.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    bars.tick_params(axis='x', labelsize=8, length=2.5, pad=2)
    bars.spines['top'].set_visible(True)
    bars.spines['top'].set_color('#81909e')
    for side in ('bottom', 'left', 'right'):
        bars.spines[side].set_visible(False)

    ax.set_zorder(2)
    ax.patch.set_visible(False)
    ax.set(xlim=(-extent, extent), ylim=bars.get_ylim(), yticks=range(len(order)))
    ax.set_yticklabels([DIMENSIONS.get(name, name) for name in order])
    ax.tick_params(axis='both', labelsize=9, length=2.5, pad=3)
    ax.tick_params(axis='y', length=0)
    ax.xaxis.set_major_locator(MaxNLocator(4, symmetric=True))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.axvline(0, color='#778898', lw=.85, zorder=2)
    ax.grid(axis='x', color='#e1e7ed', linewidth=.55, zorder=1)
    ax.grid(axis='y', color='#e1e7ed', linewidth=.45, ls=':', zorder=1)
    ax.spines['left'].set_visible(False)
    return checks


def shap_figure(level, models=MODELS):
    joint = len(models) > 1
    cols = len(models)
    features = list(FEATURE_SETS[level])
    columns = features + [f'shap_{feature}' for feature in features]
    frames = {name: pd.read_parquet(result_path(name, level), columns=columns) for name in models}
    reference = frames['XGB'] if joint else frames[models[0]]
    order = [col.removeprefix('shap_') for col in reference[columns[len(features):]].abs().mean().sort_values(ascending=False).index]
    extent = 1.06 * max(f[columns[len(features):]].abs().to_numpy().max() for f in frames.values())
    magnitude_limit = 1.10 * max(f[columns[len(features):]].abs().mean().max() for f in frames.values())
    tall = level == 'indicator'
    if joint:
        size = (15.3, 6.95 if tall else 3.12)
        left, right, top_y, bottom = (.075, .935, .82, .11) if tall else (.107, .934, .68, .22)
    else:
        size = (5.8, 6.4 if tall else 3.65)
        left, right, top_y, bottom = (.145, .83, .82, .12) if tall else (.19, .83, .70, .20)
    fig, axes = plt.subplots(1, cols, figsize=size, squeeze=False)
    axes = list(axes[0])
    fig.subplots_adjust(left=left, right=right, top=top_y, bottom=bottom, wspace=.20)
    checks = {}
    for j, (name, ax) in enumerate(zip(models, axes)):
        bars = ax.twiny()
        checks[name] = shap_points(ax, bars, frames[name], order, extent, magnitude_limit, 42)
        if j:
            ax.tick_params(labelleft=False)
        bbox = ax.get_position()
        fig.text((bbox.x0 + bbox.x1) / 2, .955, LABELS[name], ha='center', va='center', fontsize=13,
                 color=MODEL_COLORS[name], weight='bold')
        if not np.allclose(ax.get_position().bounds, bars.get_position().bounds, atol=1e-12):
            raise ValueError('SHAP magnitude and signed value axes must coincide')
    section_labels(fig, .89 if tall else .828, '平均绝对 OOF SHAP 值', 10)
    section_labels(fig, .044 if tall else .062, 'OOF SHAP 值（对原始风险预测的贡献）', 10)
    cax = fig.add_axes([.952 if joint else .863, bottom, .010 if joint else .017, top_y - bottom])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0, 1), cmap='coolwarm'), cax=cax)
    cb.set_ticks([0, 1], labels=['低', '高'])
    cb.ax.tick_params(length=0, labelsize=9, pad=2.5)
    if not joint:
        cb.set_label('维度值（维度内）' if level == 'dimension' else '指标值（指标内）', labelpad=4, size=9)
    cb.outline.set_visible(False)
    stem = f'{level}_shap_comparison' if joint else f'{models[0]}_{level}_shap'
    dump(QA / f'{stem}.data.json', dict(rows_by_feature=checks, display_order=order,
         signed_extent=[-extent, extent], absolute_extent=[0, magnitude_limit], excluded_records=0))
    save(fig, stem, axes=axes)


@lru_cache(maxsize=1)
def geography():
    boundary = json.loads(BOUNDARY.read_text())
    if not boundary['crs']['properties']['name'].endswith('CRS84'):
        raise ValueError('Expected longitude–latitude administrative boundaries')
    rings = []
    for feature in boundary['features']:
        geometry = feature['geometry']
        if geometry['type'] not in ('Polygon', 'MultiPolygon'):
            raise ValueError('Invalid district geometry')
        polygons = geometry['coordinates'] if geometry['type'] == 'MultiPolygon' else [geometry['coordinates']]
        rings.extend(ring for polygon in polygons for ring in polygon)
    return rings


def basemap(ax, data, draw_support=True):
    if draw_support:
        ax.scatter(data.lon, data.lat, s=4.9, marker='s', color='#e2e9ef', linewidths=0, zorder=1, rasterized=True)
    ax.add_collection(LineCollection(geography(), colors='#abb9c4', linewidths=.47, zorder=2))
    ax.set(xlim=(120.80, 121.99), ylim=(30.67, 31.91))
    ax.set_aspect(1 / np.cos(np.deg2rad(31.2)), adjustable='box')
    ax.set_axis_off()


def fold_map():
    data = pd.read_parquet(OUT / 'hotspot_grid.parquet')
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    fig.subplots_adjust(left=.06, right=.94, bottom=.135, top=.96)
    basemap(ax, data, draw_support=False)
    ax.scatter(data.lon, data.lat, c=data.fold, cmap=ListedColormap(FOLD_COLORS), vmin=.5, vmax=5.5,
               s=9, marker='s', linewidths=0, zorder=3, rasterized=True)
    handles = [Line2D([], [], marker='s', ms=7, linestyle='', color=c, label=f'第 {i + 1} 折')
               for i, c in enumerate(FOLD_COLORS)]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .035), ncol=5, fontsize=9, frameon=False)
    save(fig, 'spatial_folds')


def ale_figures(models=MODELS):
    data = pd.read_csv(OUT / 'ale_interaction_H_E.csv')
    limit = float(data.ale.abs().max())
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    single = len(models) == 1
    fig, axes = plt.subplots(1, len(models), figsize=(4.7, 3.5) if single else (11.9, 4.1), squeeze=False)
    fig.subplots_adjust(left=.153 if single else .075, right=.96, top=.85, bottom=.32, wspace=.28)
    for name, ax in zip(models, axes[0]):
        table = data.loc[data.model == name].pivot(index='e_bin', columns='h_bin', values='ale')
        im = ax.imshow(table, cmap='RdBu_r', norm=norm, interpolation='nearest', origin='lower', aspect='auto',
                       extent=(0, 100, 0, 100))
        ax.set_title(LABELS[name], color=MODEL_COLORS[name], fontsize=12, pad=7)
        ax.set(xticks=[0, 25, 50, 75, 100], yticks=[0, 25, 50, 75, 100], xlabel='危险性 H（分位，%）')
        ax.tick_params(labelsize=8, length=2)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0, 0].set_ylabel('暴露度 E（分位，%）')
    cax = fig.add_axes([.30, .125, .42, .032])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-limit, 0, limit])
    cb.ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    cb.ax.tick_params(labelsize=8, length=2)
    cb.set_label('H × E 二阶 ALE（原始风险单位）', fontsize=9, labelpad=3)
    cb.outline.set_visible(False)
    stem = 'ale_H_E_xgb' if single else 'ale_H_E_comparison'
    save(fig, stem, axes=list(axes[0]))


def ale_main_effects():
    data = pd.read_csv(OUT / 'ale_1d.csv')
    fig, axes = plt.subplots(1, 4, figsize=(13.1, 3.4))
    fig.subplots_adjust(left=.075, right=.975, bottom=.235, top=.82, wspace=.39)
    for ax, feature in zip(axes, DIMENSIONS):
        for model in MODELS:
            part = data[(data.model == model) & (data.feature == feature)]
            ax.plot(part.midpoint, part.ale, marker='o', ms=3, lw=1.3, color=MODEL_COLORS[model], label=LABELS[model])
        ax.axhline(0, color='#8491a2', lw=.7, ls='--', zorder=0)
        ax.set_xlabel(DIMENSIONS[feature] + '（归一化）', fontsize=9)
        ax.tick_params(axis='both', length=2, labelsize=8)
    axes[0].set_ylabel('一阶 ALE（原始风险单位）')
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc='upper center', bbox_to_anchor=(.5, .97), frameon=False)
    save(fig, 'ale_main_effects')


def exposure_maps(models=MODELS):
    data = pd.read_parquet(OUT / 'exposure_spatial_attribution.parquet')
    single = len(models) == 1
    fig, axes = plt.subplots(1, len(models), figsize=(4.65, 3.5) if single else (11.3, 4.1), squeeze=False)
    fig.subplots_adjust(left=.045, right=.965, bottom=.21, top=.87, wspace=.08)
    limit = float(data.mean_E_shap.abs().max())
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    for name, ax in zip(models, axes[0]):
        subset = data.loc[data.model == name]
        basemap(ax, subset, draw_support=False)
        sc = ax.scatter(subset.lon, subset.lat, c=subset.mean_E_shap, s=5.7, linewidths=0, marker='s',
                        cmap='RdBu_r', norm=norm, zorder=3, rasterized=True)
        ax.set_title(LABELS[name], color=MODEL_COLORS[name], fontsize=12, pad=7)
    cax = fig.add_axes([.28, .119, .44, .027])
    cb = fig.colorbar(sc, cax=cax, orientation='horizontal', ticks=[-limit, 0, limit])
    cb.ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    cb.ax.tick_params(labelsize=8, length=2, pad=2)
    cb.set_label('24 情景平均 E–SHAP（有符号）', fontsize=9, labelpad=3)
    cb.outline.set_visible(False)
    stem = 'exposure_attribution_xgb' if single else 'exposure_attribution_comparison'
    save(fig, stem, axes=list(axes[0]))


def hotspot_maps():
    data = pd.read_parquet(OUT / 'hotspot_grid.parquet')
    fig, axes = plt.subplots(1, 3, figsize=(11.15, 5.25))
    fig.subplots_adjust(left=.025, right=.974, top=.89, bottom=.24, wspace=.08)
    cmap = ListedColormap(['#f4d6a3', '#eaa45f', '#d97347', '#ac4938', '#731e32'])
    edges = [.5, 6.5, 12.5, 18.5, 23.5, 24.5]
    norm = BoundaryNorm(edges, cmap.N)
    for ax, model, title in zip(axes[:2], ('HEVA', 'LGBM'), ('HEVA 热点频次', 'LightGBM OOF 热点频次')):
        basemap(ax, data)
        selected = data.loc[data[f'{model}_count'] > 0]
        artist = ax.scatter(selected.lon, selected.lat, c=selected[f'{model}_count'], cmap=cmap, norm=norm,
                            s=8, marker='s', linewidths=0, zorder=4, rasterized=True)
        ax.set_title(title, fontsize=12, color=NAVY, pad=8)
    ax = axes[2]
    basemap(ax, data)
    truth, pred = data.HEVA_count.between(1, 23), data.LGBM_count.between(1, 23)
    groups = [(truth & pred, '#2b8282', '共同识别'), (truth & ~pred, '#bd4b57', '仅 HEVA'),
              (~truth & pred, '#7757a1', '仅 LightGBM')]
    handles = []
    for membership, color, label in groups:
        ax.scatter(data.lon[membership], data.lat[membership], s=8, marker='s', c=color,
                   linewidths=0, zorder=4, rasterized=True)
        handles.append(Line2D([], [], marker='s', linestyle='', ms=6, color=color,
                              label=f'{label}  {membership.sum()}'))
    ax.set_title('潜在热点识别', color=NAVY, fontsize=12, pad=8)
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(.715, .068), frameon=False, fontsize=9,
               borderaxespad=0, labelspacing=.33, handletextpad=.4)
    cax = fig.add_axes([.163, .181, .373, .032])
    cb = fig.colorbar(artist, cax=cax, orientation='horizontal', ticks=[3.5, 9.5, 15.5, 21, 24])
    cb.set_ticklabels(['1–6', '7–12', '13–18', '19–23', '24'])
    cb.ax.tick_params(labelsize=9, length=0, pad=4)
    cb.set_label('入选情景数 / 24（灰色为 0 次）', fontsize=9, labelpad=5)
    cb.outline.set_visible(False)
    save(fig, 'hotspot_frequency_and_prediction', axes=list(axes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['validation', 'shap_dimension', 'shap_indicator', 'spatial_attribution'])
    args = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    QA.mkdir(parents=True, exist_ok=True)
    configure()
    mpl.rcParams.update({
        'font.family': ['DejaVu Sans', 'Droid Sans Fallback', 'sans-serif'],
        'font.size': 9, 'axes.labelsize': 9, 'axes.linewidth': .7,
        'svg.fonttype': 'none', 'pdf.fonttype': 42,
    })
    if args.stage == 'validation':
        performance()
        for name in ('RF', 'LGBM'):
            performance((name,))
        fold_map()
        ale_figures()
        ale_figures(('XGB',))
        ale_main_effects()
        hotspot_maps()
    elif args.stage == 'spatial_attribution':
        exposure_maps()
        exposure_maps(('XGB',))
    else:
        level = args.stage.removeprefix('shap_')
        shap_figure(level)
        for name in ('RF', 'LGBM'):
            shap_figure(level, (name,))


if __name__ == '__main__':
    main()
