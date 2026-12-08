"""Reproducible 24-member HEVA XGBoost/OOF TreeSHAP extension.

The original five-member experiment is read-only. This module imports its
model, spatial splitting and TreeSHAP implementations without changing them.
"""
import argparse
import hashlib
import importlib.metadata
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, skew
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

from .config import ROOT as LEGACY_ROOT, GROUPS, FEATURE_SETS, INDICATORS
from .models import make_model
from .spatial_cv import splits
from .shap_analysis import heldout_shap

ROOT = LEGACY_ROOT / 'cases24'
RELEASE = Path('/home/wyz/wrf/WRF-4.3.3/9-3-1-new/outputs/fdda_heva_24cases')
SOURCE23 = RELEASE.parent / 'fdda_heva_propagation_v1'
CASES = tuple(f'case{i:02d}' for i in range(1, 25))
N_GRID, TOP_N = 6872, 688


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value):
    if isinstance(value, dict): return {key: canonical(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)): return [canonical(item) for item in value]
    if isinstance(value, np.generic): return canonical(value.item())
    if isinstance(value, float) and not np.isfinite(value): return str(value)
    return value


def dump(path, value):
    Path(path).write_text(json.dumps(canonical(value), indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def folders():
    for name in ('XGBoost', 'SHAP', 'analyze', 'figures', 'logs', 'qa'):
        (ROOT / name).mkdir(parents=True, exist_ok=True)


def top(ids, values):
    # Preserve the preceding HEVA release's tie rule: larger native grid ID.
    order = np.lexsort((-np.asarray(ids), -np.asarray(values)))[:TOP_N]
    return set(np.asarray(ids)[order])


def jaccard(a, b):
    return len(a & b) / len(a | b)


def metrics(y, pred):
    return dict(r2=float(r2_score(y, pred)), mae=float(mean_absolute_error(y, pred)),
                rmse=float(np.sqrt(mean_squared_error(y, pred))),
                spearman=float(spearmanr(y, pred).statistic))


def prepare():
    folders()
    source = RELEASE / 'data/case_grid_model_table.parquet'
    original = pd.read_parquet(source)
    frame = original.rename(columns={'case_id': 'scenario', 'grid_index': 'grid_id',
                                    'district_adcode_primary': 'district'}).copy()
    frame['row'], frame['col'] = frame.grid_id // 327, frame.grid_id % 327
    for feature in INDICATORS:
        frame[feature] = frame[feature + '_norm']
    for group, name in zip('HEVA', ['FHI', 'FEI', 'FVI', 'FAI']):
        frame['F_' + group] = frame[name]
    frame = frame.sort_values(['scenario', 'grid_id']).reset_index(drop=True)
    assert len(frame) == 24 * N_GRID and tuple(sorted(frame.scenario.unique())) == CASES
    assert not frame.duplicated(['scenario', 'grid_id']).any()
    assert frame.groupby('scenario').size().eq(N_GRID).all()
    assert frame.groupby('grid_id').scenario.nunique().eq(24).all()
    assert np.isfinite(frame[[*INDICATORS, *FEATURE_SETS['dimension'], 'R_raw']]).all().all()
    assert frame[list(INDICATORS)].min().min() >= 0 and frame[list(INDICATORS)].max().max() <= 1
    static = list(INDICATORS[6:])
    assert frame.groupby('grid_id')[static].nunique().to_numpy().max() == 1
    for group, features in GROUPS.items():
        assert np.allclose(frame[list(features)].mean(axis=1), frame['F_' + group], rtol=0, atol=1e-12)
    formula = frame.F_H * frame.F_E * frame.F_V / np.maximum(frame.F_A, 1e-6)
    formula_error = float(np.abs(formula - frame.R_raw).max())
    assert formula_error < 1e-12
    assert (frame.R_raw > 0).all()
    fold_list, groups = splits(frame)
    frame['spatial_block'] = groups
    frame['fold'] = 0
    for fold, (train, test) in enumerate(fold_list, 1):
        frame.loc[test, 'fold'] = fold
        assert not set(frame.grid_id.iloc[train]) & set(frame.grid_id.iloc[test])
    assert frame.groupby('grid_id').fold.nunique().max() == 1
    assert frame.groupby('spatial_block').fold.nunique().max() == 1
    frame.to_parquet(ROOT / 'analyze/pooled_dataset.parquet', index=False)
    frame[['scenario', 'grid_id', 'row', 'col', 'spatial_block', 'fold']].to_csv(
        ROOT / 'analyze/spatial_cv_folds.csv', index=False)
    frame.groupby('fold').agg(n_rows=('grid_id', 'size'), n_grids=('grid_id', 'nunique'),
                             n_blocks=('spatial_block', 'nunique')).to_csv(ROOT / 'analyze/fold_counts.csv')
    frame[list(INDICATORS)].corr(method='pearson').to_csv(ROOT / 'analyze/feature_correlation_pearson.csv')
    frame[list(INDICATORS)].corr(method='spearman').to_csv(ROOT / 'analyze/feature_correlation_spearman.csv')
    audit_rows = []
    for case, sub in frame.groupby('scenario'):
        risk, adaptation = sub.R_raw.to_numpy(), sub.F_A.to_numpy()
        audit_rows.append(dict(scenario=case, n_grid=len(sub), min_FAI=float(adaptation.min()),
            P1_FAI=float(np.quantile(adaptation, .01)), P5_FAI=float(np.quantile(adaptation, .05)),
            median_FAI=float(np.median(adaptation)), P95_FAI=float(np.quantile(adaptation, .95)),
            epsilon_affected_n=int((adaptation < 1e-6).sum()),
            risk_min=float(risk.min()), risk_median=float(np.median(risk)),
            **{f'risk_P{p:g}': float(np.quantile(risk, p / 100)) for p in (90, 95, 99, 99.9)},
            risk_max=float(risk.max()), risk_mean=float(risk.mean()),
            risk_std=float(risk.std(ddof=1)), risk_skewness=float(skew(risk, bias=False))))
    pd.DataFrame(audit_rows).to_csv(ROOT / 'analyze/pre_model_diagnostics.csv', index=False)
    norm_new = json.loads((RELEASE / 'config/normalization_parameters.json').read_text())
    norm_old = json.loads((SOURCE23 / 'config/normalization_parameters.json').read_text())
    delta = []
    for feature in INDICATORS:
        old, new = norm_old['parameters'][feature], norm_new['parameters'][feature]
        delta.append(dict(feature=feature, old_min=old['minimum'], new_min=new['minimum'],
                          old_max=old['maximum'], new_max=new['maximum']))
    pd.DataFrame(delta).to_csv(ROOT / 'analyze/normalization_23_to_24.csv', index=False)
    signature = dict(source_sha256=sha(source), normalization_sha256=sha(RELEASE / 'config/normalization_parameters.json'),
                     source_rows=len(frame), cases=list(CASES), grids=N_GRID, spatial_blocks=int(frame.spatial_block.nunique()),
                     formula_max_absolute_error=formula_error,
                     model_parameters=make_model('XGB').get_params(),
                     versions={p: importlib.metadata.version(p) for p in ('numpy', 'pandas', 'scikit-learn', 'xgboost', 'shap')},
                     excluded_predictors=['scenario', 'grid_id', 'row', 'col', 'lat', 'lon', 'district', 'fold', 'spatial_block', 'R_raw', 'R_norm', 'risk_top688', 'margin_status', 'M_m3_per_km2'])
    dump(ROOT / 'analyze/data_audit.json', signature)
    print('PREPARED', len(frame), 'rows;', frame.spatial_block.nunique(), 'blocks', flush=True)


def load_data():
    return pd.read_parquet(ROOT / 'analyze/pooled_dataset.parquet')


def train(level, buffer=0):
    folders()
    frame = load_data()
    features = list(FEATURE_SETS[level])
    x, y = frame[features], frame.R_raw.to_numpy()
    name = f'pooled_XGB_{level}_raw' + (f'_buffer{buffer}' if buffer else '')
    model_dir = ROOT / 'XGBoost' / name
    model_dir.mkdir(exist_ok=True)
    fingerprint = canonical(dict(data_sha256=sha(ROOT / 'analyze/pooled_dataset.parquet'),
                       code_sha256=sha(__file__), model_source_sha256=sha(Path(__file__).with_name('models.py')),
                       features=features, buffer_grid_cells=buffer, params=make_model('XGB').get_params()))
    fp_file = model_dir / 'fingerprint.json'
    if fp_file.exists():
        assert json.loads(fp_file.read_text()) == fingerprint, 'Cached model fingerprint differs; use a new output version'
    else:
        dump(fp_file, fingerprint)
    prediction = np.full(len(frame), np.nan)
    baseline = np.full(len(frame), np.nan)
    values = np.full((len(frame), len(features)), np.nan)
    audits = []
    for fold in range(1, 6):
        test = np.flatnonzero(frame.fold.to_numpy() == fold)
        train_ids = np.flatnonzero(frame.fold.to_numpy() != fold)
        if buffer:
            test_points = frame.iloc[test][['row', 'col']].drop_duplicates().to_numpy()
            distances = cKDTree(test_points).query(frame.iloc[train_ids][['row', 'col']].to_numpy())[0]
            train_ids = train_ids[distances > buffer]
        assert len(train_ids) > 0
        assert not set(frame.spatial_block.iloc[train_ids]) & set(frame.spatial_block.iloc[test])
        fold_path = model_dir / f'fold{fold}_oof.parquet'
        if fold_path.exists():
            part = pd.read_parquet(fold_path)
            assert np.array_equal(part.position, test)
            pred, shap_values, base = part.prediction.to_numpy(), part[features].to_numpy(), float(part.baseline.iloc[0])
            error = np.abs(base + shap_values.sum(axis=1) - pred)
        else:
            model = make_model('XGB')
            model.fit(x.iloc[train_ids], y[train_ids])
            pred = np.asarray(model.predict(x.iloc[test]), dtype=float)
            shap_values, base, error = heldout_shap(model, x.iloc[test], pred)
            model.save_model(model_dir / f'fold{fold}.ubj')
            part = pd.DataFrame(shap_values, columns=features)
            part['position'], part['prediction'], part['baseline'] = test, pred, base
            part.to_parquet(fold_path, index=False)
        assert np.isfinite(shap_values).all() and error.max() < 1e-4
        prediction[test], values[test], baseline[test] = pred, shap_values, base
        audits.append(dict(fold=fold, n_train=len(train_ids), n_test=len(test),
                           max_additivity_error=float(error.max()), **metrics(y[test], pred)))
        print(name, 'fold', fold, 'R2', audits[-1]['r2'], 'additivity', error.max(), flush=True)
    assert np.isfinite(prediction).all() and np.isfinite(values).all()
    result = frame[['scenario', 'grid_id', 'row', 'col', 'lat', 'lon', 'district', 'spatial_block', 'fold', 'R_raw'] + features].copy()
    result['OOF_prediction'], result['expected_value'] = prediction, baseline
    for j, feature in enumerate(features):
        result['shap_' + feature] = values[:, j]
    if level == 'indicator':
        for group, names in GROUPS.items():
            result['shap_' + group] = result[['shap_' + feature for feature in names]].sum(axis=1)
    result.to_parquet(ROOT / 'SHAP' / f'{name}.parquet', index=False)
    pd.DataFrame(audits).to_csv(model_dir / 'fold_metrics_additivity.csv', index=False)
    rows = [dict(scenario='pooled', **metrics(y, prediction), hotspot_jaccard=np.nan, n_rows=len(frame))]
    for case, sub in result.groupby('scenario'):
        rows.append(dict(scenario=case, **metrics(sub.R_raw, sub.OOF_prediction), n_rows=len(sub),
                          hotspot_jaccard=jaccard(top(sub.grid_id, sub.R_raw), top(sub.grid_id, sub.OOF_prediction))))
    pd.DataFrame(rows).to_csv(ROOT / 'XGBoost' / f'{name}_metrics.csv', index=False)
    if not buffer:
        final_model = make_model('XGB')
        final_model.fit(x, y)
        final_model.save_model(model_dir / 'final_all24.ubj')
        final_pred = np.asarray(final_model.predict(x), dtype=float)
        final_values, final_base, final_error = heldout_shap(final_model, x, final_pred)
        assert final_error.max() < 1e-4
        final = result.drop(columns=[c for c in result if c.startswith('shap_')] + ['OOF_prediction']).copy()
        final['fitted_prediction'], final['expected_value'] = final_pred, final_base
        for j, feature in enumerate(features):
            final['shap_' + feature] = final_values[:, j]
        if level == 'indicator':
            for group, names in GROUPS.items():
                final['shap_' + group] = final[['shap_' + feature for feature in names]].sum(axis=1)
        final.to_parquet(ROOT / 'SHAP' / f'final_all24_XGB_{level}_raw.parquet', index=False)
        reloaded = XGBRegressor()
        reloaded.load_model(model_dir / 'final_all24.ubj')
        assert np.array_equal(final_model.predict(x.iloc[:100]), reloaded.predict(x.iloc[:100]))
        dump(model_dir / 'model_card.json', dict(features=features, training_rows=len(frame),
             cases=list(CASES), target='R_raw', primary_validation='five-fold spatial OOF; not final-model training metrics',
             final_model_max_additivity_error=float(final_error.max()), training_metrics=metrics(y, final_pred),
             final_model_sha256=sha(model_dir / 'final_all24.ubj'), data_fingerprint=fingerprint))
    print('COMPLETE', name, flush=True)


def summarize():
    folders()
    shares, importance, directions, pairs, summaries = [], [], [], [], []
    for level, buffer, mapping in [('dimension', 0, 'oof'), ('indicator', 0, 'oof'),
                                    ('dimension', 5, 'oof'), ('dimension', 0, 'final'), ('indicator', 0, 'final')]:
        name = (f'pooled_XGB_{level}_raw' + (f'_buffer{buffer}' if buffer else '') if mapping == 'oof'
                else f'final_all24_XGB_{level}_raw')
        frame = pd.read_parquet(ROOT / 'SHAP' / f'{name}.parquet')
        for case, sub in [('pooled', frame), *list(frame.groupby('scenario'))]:
            column = lambda group: 'shap_F_' + group if level == 'dimension' else 'shap_' + group
            weights = np.array([sub[column(group)].abs().mean() for group in 'HEVA'])
            for group, absolute, share in zip('HEVA', weights, weights / weights.sum()):
                shares.append(dict(scenario=case, feature_set=level, mapping=mapping, buffer=buffer,
                                   dimension=group, mean_abs_shap=absolute, share=share))
            if level == 'indicator':
                means = sub[['shap_' + f for f in INDICATORS]].abs().mean().to_numpy()
                for feature, value, rank in zip(INDICATORS, means, pd.Series(means).rank(ascending=False, method='min')):
                    importance.append(dict(scenario=case, mapping=mapping, feature=feature,
                                           mean_abs_shap=value, share=value / means.sum(), rank=int(rank)))
            if level == 'dimension':
                for group in 'HEVA':
                    corr = float(spearmanr(sub['F_' + group], sub['shap_F_' + group]).statistic)
                    directions.append(dict(scenario=case, mapping=mapping, buffer=buffer, dimension=group,
                                           feature_shap_spearman=corr, expected_sign=-1 if group == 'A' else 1))
        aligned = {case: sub.sort_values('grid_id') for case, sub in frame.groupby('scenario')}
        col = 'shap_F_E' if level == 'dimension' else 'shap_E'
        corrmat = pd.DataFrame(np.eye(24), index=CASES, columns=CASES)
        jmat = corrmat.copy()
        for left, right in itertools.combinations(CASES, 2):
            a, b = aligned[left], aligned[right]
            assert np.array_equal(a.grid_id, b.grid_id)
            assert a[col].nlargest(TOP_N).min() > 0 and b[col].nlargest(TOP_N).min() > 0
            corr = float(spearmanr(a[col], b[col]).statistic)
            j = jaccard(top(a.grid_id, a[col]), top(b.grid_id, b[col]))
            pairs.append(dict(feature_set=level, mapping=mapping, buffer=buffer, case_a=left, case_b=right,
                              spearman=corr, top688_jaccard=j))
            corrmat.loc[left, right] = corrmat.loc[right, left] = corr
            jmat.loc[left, right] = jmat.loc[right, left] = j
        corrmat.to_csv(ROOT / 'analyze' / f'exposure_{mapping}_{level}_buffer{buffer}_spearman_matrix.csv', index_label='scenario')
        jmat.to_csv(ROOT / 'analyze' / f'exposure_{mapping}_{level}_buffer{buffer}_jaccard_matrix.csv', index_label='scenario')
        values = frame[[column(group) for group in 'HEVA']].to_numpy()
        means = np.abs(values).mean(axis=0)
        for group, value in zip('HEVA', means):
            summaries.append(dict(model=name, dimension=group, mean_abs_shap=value, share=value / means.sum()))
    pd.DataFrame(shares).to_csv(ROOT / 'analyze/dimension_group_shares_by_scenario.csv', index=False)
    pd.DataFrame(importance).to_csv(ROOT / 'analyze/indicator_importance_by_scenario.csv', index=False)
    pd.DataFrame(directions).to_csv(ROOT / 'analyze/shap_direction_checks.csv', index=False)
    pd.DataFrame(pairs).to_csv(ROOT / 'analyze/exposure_cross_scenario_pairs.csv', index=False)
    pd.DataFrame(summaries).to_csv(ROOT / 'analyze/pooled_group_importance.csv', index=False)
    all_metrics = []
    for level, buffer in [('dimension', 0), ('indicator', 0), ('dimension', 5)]:
        name = f'pooled_XGB_{level}_raw' + (f'_buffer{buffer}' if buffer else '')
        table = pd.read_csv(ROOT / 'XGBoost' / f'{name}_metrics.csv')
        table['feature_set'], table['buffer'] = level, buffer
        all_metrics.append(table)
    pd.concat(all_metrics).to_csv(ROOT / 'analyze/model_metrics.csv', index=False)
    print('SUMMARIZED 24 scenarios; 276 pairs per model/mapping', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'train', 'summarize'])
    parser.add_argument('--feature-set', choices=FEATURE_SETS, default='dimension')
    parser.add_argument('--buffer', type=int, default=0)
    args = parser.parse_args()
    if args.stage == 'prepare': prepare()
    elif args.stage == 'train': train(args.feature_set, args.buffer)
    else: summarize()


if __name__ == '__main__':
    main()
