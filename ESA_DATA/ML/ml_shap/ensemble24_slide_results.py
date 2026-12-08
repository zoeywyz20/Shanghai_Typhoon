"""Calculate the evidence tables for the 24-configuration, three-model comparison."""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import FEATURE_SETS, GROUPS
from .ensemble24 import CASES, N_GRID, ROOT, TOP_N, dump, jaccard, load_data, metrics, sha, top
from .ensemble24_comparison import (
    ADDITIVITY_LIMIT, DATA, DIRECTORIES, EXPERIMENTS, KEYS, OUT, evaluate, load_estimator,
    model_directory, model_path, predict, result_path, training_positions, verify_input,
)


MODELS = tuple(DIRECTORIES)


def predictions(frame, algorithm, level, buffer):
    if algorithm == 'XGB':
        saved = pd.read_parquet(result_path(algorithm, level, buffer), columns=KEYS + ['R_raw', 'OOF_prediction'])
        if not saved[KEYS + ['R_raw']].equals(frame[KEYS + ['R_raw']]):
            raise ValueError('Frozen XGBoost output does not match the pooled design')
    else:
        directory = model_directory(algorithm, level, buffer)
        files = [directory / f'fold{fold}.predictions.parquet' for fold in range(1, 6)]
        parts = []
        for fold, path in enumerate(files, 1):
            part = pd.read_parquet(path)
            expected = np.flatnonzero(frame.fold.to_numpy() == fold)
            if not np.array_equal(part.position, expected):
                raise ValueError(f'Wrong test support in {path}')
            parts.append(part)
        pooled = pd.concat(parts, ignore_index=True).sort_values('position')
        if not np.array_equal(pooled.position, np.arange(len(frame))):
            raise ValueError('OOF predictions are missing or duplicated')
        saved = frame[KEYS + ['R_raw']].assign(OOF_prediction=pooled.prediction.to_numpy())
    if not np.isfinite(saved.OOF_prediction).all():
        raise ValueError('Non-finite OOF prediction')
    return saved


def evaluate_models(frame):
    all_metrics, fold_metrics, primary = [], [], {'HEVA': frame.R_raw.to_numpy()}
    data_hash = sha(DATA)
    for level, buffer in EXPERIMENTS:
        verify_input(frame, level, buffer, data_hash)
        for model in MODELS:
            table = predictions(frame, model, level, buffer)
            values = table.OOF_prediction.to_numpy()
            if (level, buffer) == ('dimension', 0):
                primary[model] = values
            tags = dict(model=model, feature_set=level, buffer_grid_cells=buffer)
            for scored in evaluate(table):
                all_metrics.append(tags | scored)
            for fold in range(1, 6):
                train, test = training_positions(frame, fold, buffer)
                fold_metrics.append(tags | dict(fold=fold, n_train=len(train), n_test=len(test),
                                                **metrics(frame.R_raw.iloc[test], values[test])))
            print('OOF', model, level, buffer, all_metrics[-25], flush=True)
    values = pd.DataFrame(all_metrics)
    values.to_csv(OUT / 'metrics_comparison.csv', index=False)
    pd.DataFrame(fold_metrics).to_csv(OUT / 'fold_metrics.csv', index=False)
    evaluate_hotspots(frame, primary)


def evaluate_hotspots(frame, primary):
    grid = frame.groupby('grid_id', sort=True)[['row', 'col', 'lat', 'lon', 'district', 'fold']].first()
    counts = {name: np.zeros(N_GRID, dtype=np.int16) for name in primary}
    full_case, flags = [], []
    for name, values in primary.items():
        for scenario, sub in frame.groupby('scenario', sort=True):
            ids = sub.grid_id.to_numpy()
            if not np.array_equal(grid.index, ids):
                raise ValueError('Case-grid rows are not aligned for hotspot comparison')
            true_top = sub.risk_top688.to_numpy(dtype=bool)
            if name == 'HEVA' and not np.array_equal(true_top, np.isin(ids, list(top(ids, sub.R_raw)))):
                raise ValueError('Frozen HEVA Top-688 membership changed')
            predicted = np.isin(ids, list(top(ids, values[sub.index])))
            if predicted.sum() != TOP_N or true_top.sum() != TOP_N:
                raise ValueError('Unexpected hotspot size')
            counts[name] += predicted
            overlap = np.count_nonzero(true_top & predicted)
            full_case.append(dict(model=name, scenario=scenario, overlap=overlap, top_n=TOP_N,
                                  jaccard=overlap / (2 * TOP_N - overlap), recall=overlap / TOP_N))
            flags.append(pd.DataFrame(dict(model=name, scenario=scenario, grid_id=ids, top688=predicted)))

    for name, count in counts.items():
        grid[f'{name}_count'] = count
        grid[f'{name}_freq'] = count / len(CASES)
    by_grid = frame.groupby('grid_id', sort=True)
    spread = by_grid[['F_H', 'R_raw']].quantile(.90) - by_grid[['F_H', 'R_raw']].quantile(.10)
    grid['H_p90_p10'], grid['R_p90_p10'] = spread.F_H, spread.R_raw
    background = by_grid[['F_E', 'F_V', 'F_A']].first()
    closure = (grid.R_p90_p10 - grid.H_p90_p10 * background.F_E * background.F_V
               / np.maximum(background.F_A, 1e-6)).abs().max()
    if closure > 1e-12 or not by_grid[['F_E', 'F_V', 'F_A']].nunique().eq(1).all().all():
        raise ValueError('Within-cell changes differ from the frozen fixed-background HEVA identity')

    rows = []
    reference = (grid.HEVA_count > 0) & (grid.HEVA_count < len(CASES))
    for name, count in counts.items():
        selected = (count > 0) & (count < len(CASES))
        overlap = int(np.count_nonzero(selected & reference))
        rows.append(dict(model=name, potential=int(selected.sum()), persistent=int((count == len(CASES)).sum()),
                         never=int((count == 0).sum()), at_least_20=int((count >= 20).sum()),
                         potential_overlap=overlap, potential_precision=overlap / selected.sum(),
                         potential_recall=overlap / reference.sum(),
                         potential_jaccard=overlap / np.count_nonzero(selected | reference),
                         mean_absolute_freq_error=float(np.abs(grid.HEVA_freq - grid[f'{name}_freq']).mean()),
                         exact_frequency_count=int(np.count_nonzero(grid.HEVA_count == count))))
    grid.reset_index().to_parquet(OUT / 'hotspot_grid.parquet', index=False)
    pd.concat(flags, ignore_index=True).to_parquet(OUT / 'hotspot_membership.parquet', index=False)
    pd.DataFrame(full_case).to_csv(OUT / 'hotspot_case_validation.csv', index=False)
    pd.DataFrame(rows).to_csv(OUT / 'hotspot_frequency_validation.csv', index=False)
    dump(OUT / 'hotspot_definition.json', dict(cases=len(CASES), grid_count=N_GRID,
         top_n=TOP_N, ties='larger native grid_id', potential='1–23 top-688 configurations',
         persistent='24 top-688 configurations', weather_spread='within-grid raw HEVA risk P90−P10',
         fixed_background_identity_max_error=float(closure),
         median_risk_spread={name: float(grid.loc[mask, 'R_p90_p10'].median())
                             for name, mask in [('potential', reference),
                                 ('persistent', grid.HEVA_count == len(CASES)), ('never', grid.HEVA_count == 0)]}))


def bin_average(index, differences, count):
    return np.bincount(index, weights=differences, minlength=len(count)) / count


def quantile_bins(values, count):
    edges = np.unique(np.quantile(values, np.linspace(0, 1, count + 1)))
    index = np.searchsorted(edges[1:-1], values, side='left')
    return edges, index


def predict_difference(model_name, model, frame, changes, threads):
    stacked = pd.concat([frame.assign(**update) for update in changes], ignore_index=True)
    return predict(model_name, model, stacked, threads).reshape(len(changes), len(frame))


def second_order_center(local, count):
    """Accumulate mixed differences, remove lower-order ALEs, then center."""
    vertices = np.pad(local.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    h_change = np.diff(vertices, axis=0)
    e_change = np.diff(vertices, axis=1)
    h_delta = (((h_change[:, :-1] + h_change[:, 1:]) / 2) * count).sum(axis=1) / count.sum(axis=1)
    e_delta = (((e_change[:-1] + e_change[1:]) / 2) * count).sum(axis=0) / count.sum(axis=0)
    mids = (vertices[:-1, :-1] + vertices[1:, :-1] + vertices[:-1, 1:] + vertices[1:, 1:]) / 4
    result = mids - (h_delta.cumsum() - .5 * h_delta)[:, None] - (e_delta.cumsum() - .5 * e_delta)[None, :]
    return result - np.average(result, weights=count)


def evaluate_ale(frame, threads):
    features = list(FEATURE_SETS['dimension'])
    x = frame[features]
    individual = {feature: quantile_bins(x[feature], 16) for feature in features}
    h_edges, h_index = quantile_bins(x.F_H, 8)
    e_edges, e_index = quantile_bins(x.F_E, 8)
    shape = len(h_edges) - 1, len(e_edges) - 1
    joint_index = np.ravel_multi_index((h_index, e_index), shape)
    joint_count = np.bincount(joint_index, minlength=np.prod(shape)).reshape(shape)
    if (joint_count < 1).any():
        raise ValueError('H×E ALE grid has unsupported bins')
    np.testing.assert_allclose(second_order_center(np.zeros(shape), joint_count), 0, atol=1e-15)
    one_d, two_d = [], []
    for name in MODELS:
        deltas = {feature: np.full(len(frame), np.nan) for feature in features}
        mixed = np.full(len(frame), np.nan)
        for fold in range(1, 6):
            selected = np.flatnonzero(frame.fold.to_numpy() == fold)
            model = load_estimator(name, model_path(model_directory(name, 'dimension'), name, fold), threads)
            x_test = x.iloc[selected]
            for feature, (edges, index) in individual.items():
                interval = index[selected]
                lo, hi = predict_difference(name, model, x_test,
                                            [{feature: edges[interval]}, {feature: edges[interval + 1]}], threads)
                deltas[feature][selected] = hi - lo
            h_lo, h_hi = h_edges[h_index[selected]], h_edges[h_index[selected] + 1]
            e_lo, e_hi = e_edges[e_index[selected]], e_edges[e_index[selected] + 1]
            ll, lh, hl, hh = predict_difference(name, model, x_test,
                [{'F_H': h, 'F_E': e} for h in (h_lo, h_hi) for e in (e_lo, e_hi)], threads)
            mixed[selected] = hh - hl - lh + ll
            print('ALE OOF', name, fold, flush=True)

        if not all(np.isfinite(a).all() for a in [*deltas.values(), mixed]):
            raise ValueError('Missing ALE predictions')
        for feature, (edges, index) in individual.items():
            count = np.bincount(index, minlength=len(edges) - 1)
            if (count < 1).any():
                raise ValueError(f'{feature} ALE has unsupported intervals')
            difference = bin_average(index, deltas[feature], count)
            effect = difference.cumsum() - .5 * difference
            effect -= np.average(effect, weights=count)
            for i, n in enumerate(count):
                one_d.append(dict(model=name, feature=feature, bin=i + 1, lo=edges[i], hi=edges[i+1],
                                  midpoint=(edges[i] + edges[i+1]) / 2, count=n,
                                  local_difference=difference[i], ale=effect[i]))
        local = bin_average(joint_index, mixed, joint_count.ravel()).reshape(shape)
        effect = second_order_center(local, joint_count)
        if abs(np.average(effect, weights=joint_count)) > 1e-10:
            raise ValueError('H×E ALE is not centered')
        for i, j in np.ndindex(shape):
            two_d.append(dict(model=name, h_bin=i + 1, e_bin=j + 1, h_lo=h_edges[i], h_hi=h_edges[i+1],
                              e_lo=e_edges[j], e_hi=e_edges[j+1], count=joint_count[i, j],
                              local_double_difference=local[i, j], ale=effect[i, j]))
    pd.DataFrame(one_d).to_csv(OUT / 'ale_1d.csv', index=False)
    pd.DataFrame(two_d).to_csv(OUT / 'ale_interaction_H_E.csv', index=False)


def evaluate_attributions(frame):
    all_shares, map_parts, provenance, cases = [], [], {}, []
    keys = KEYS + ['R_raw']
    for name in MODELS:
        for level, buffer in EXPERIMENTS:
            path = result_path(name, level, buffer)
            explanation = pd.read_parquet(path)
            if not explanation[keys].equals(frame[keys]):
                raise ValueError(f'Model SHAP data is misaligned: {path}')
            xnames = list(FEATURE_SETS[level])
            columns = [f'shap_{feature}' for feature in xnames]
            error = np.abs(explanation.expected_value + explanation[columns].sum(axis=1) - explanation.OOF_prediction)
            if not np.isfinite(explanation[xnames + columns].to_numpy()).all() or error.max() >= ADDITIVITY_LIMIT:
                raise ValueError(f'Model SHAP failed data checks: {path}')
            provenance[path.name] = dict(sha256=sha(path), rows=len(explanation), max_error=float(error.max()))
            means = explanation[columns].abs().mean().to_numpy()
            all_shares.extend(feature_shares(name, level, buffer, xnames, means))
            if level == 'indicator':
                grouped = explanation[[f'shap_{group}' for group in GROUPS]].abs().mean().to_numpy()
                all_shares.extend(feature_shares(name, 'grouped_indicator', buffer, list(GROUPS), grouped))
            if (level, buffer) == ('dimension', 0):
                group = explanation.groupby('grid_id', sort=True)
                spatial = group[['lat', 'lon']].first()
                spatial['mean_E_shap'] = group.shap_F_E.mean()
                spatial['mean_H_shap'] = group.shap_F_H.mean()
                spatial['model'] = name
                map_parts.append(spatial.reset_index())
                for scenario, part in explanation.groupby('scenario', sort=True):
                    shares = part[columns].abs().mean().to_numpy()
                    cases.extend(dict(model=name, scenario=scenario, feature=k, share=float(v / shares.sum()))
                                 for k, v in zip(xnames, shares))
    pd.DataFrame(all_shares).to_csv(OUT / 'importance_comparison.csv', index=False)
    pd.DataFrame(cases).to_csv(OUT / 'dimension_shares_by_case.csv', index=False)
    spatial = pd.concat(map_parts, ignore_index=True)
    spatial.to_parquet(OUT / 'exposure_spatial_attribution.parquet', index=False)
    maps = spatial.pivot(index='grid_id', columns='model', values='mean_E_shap')
    overlaps = [dict(model=name, spearman=float(spearmanr(maps.XGB, maps[name]).statistic),
                     top688_jaccard=jaccard(top(maps.index, maps.XGB), top(maps.index, maps[name]))) for name in MODELS]
    pd.DataFrame(overlaps).to_csv(OUT / 'exposure_attribution_vs_xgboost.csv', index=False)
    dump(OUT / 'shap_provenance.json', provenance)


def feature_shares(model, level, buffer, names, means):
    return [dict(model=model, feature_set=level, buffer_grid_cells=buffer, feature=names[i],
                 mean_absolute_shap=means[i], share=means[i] / means.sum(), rank=rank)
            for rank, i in enumerate(np.argsort(-means, kind='stable'), 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['metrics', 'ale', 'attribution'])
    parser.add_argument('--threads', type=int, default=6)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_data()
    if args.stage == 'metrics':
        evaluate_models(data)
    elif args.stage == 'ale':
        evaluate_ale(data, args.threads)
    else:
        evaluate_attributions(data)


if __name__ == '__main__':
    main()
