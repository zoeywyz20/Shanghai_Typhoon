"""Fit RF and LightGBM on the frozen 24-configuration XGBoost experiment."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .config import FEATURE_SETS, GROUPS
from .ensemble24 import CASES, N_GRID, ROOT, canonical, dump, jaccard, load_data, metrics, sha, top
from .models import make_model


DIRECTORIES = {'RF': 'RandomForest', 'XGB': 'XGBoost', 'LGBM': 'LightGBM'}
LABELS = {'RF': '随机森林', 'XGB': 'XGBoost', 'LGBM': 'LightGBM'}
EXPERIMENTS = (('dimension', 0), ('indicator', 0), ('dimension', 5))
OUT = ROOT / 'analyze/three_models'
DATA = ROOT / 'analyze/pooled_dataset.parquet'
META = ['scenario', 'grid_id', 'row', 'col', 'lat', 'lon', 'district', 'spatial_block', 'fold', 'R_raw']
KEYS = ['scenario', 'grid_id', 'fold']
ADDITIVITY_LIMIT = 1e-4  # Same threshold as the frozen XGBoost analysis.


def model_name(algorithm, level, buffer=0, final=False):
    prefix = 'final_all24' if final else 'pooled'
    suffix = f'_buffer{buffer}' if buffer else ''
    return f'{prefix}_{algorithm}_{level}_raw{suffix}'


def model_directory(algorithm, level, buffer=0):
    return ROOT / DIRECTORIES[algorithm] / model_name(algorithm, level, buffer)


def result_path(algorithm, level, buffer=0, final=False):
    return ROOT / 'SHAP' / f'{model_name(algorithm, level, buffer, final)}.parquet'


def estimator(algorithm, threads):
    if algorithm == 'RF':
        return make_model('RF').set_params(n_jobs=threads)

    from lightgbm import LGBMRegressor

    xgb = make_model('XGB').get_params()
    # For L2 regression the per-row Hessian is one. Disable the additional
    # LightGBM leaf-count floor so the shared minimum Hessian sets that floor.
    return LGBMRegressor(
        boosting_type='gbdt', objective='regression_l2',
        n_estimators=xgb['n_estimators'], max_depth=xgb['max_depth'],
        num_leaves=2 ** xgb['max_depth'], learning_rate=xgb['learning_rate'],
        min_child_weight=xgb['min_child_weight'], min_child_samples=1,
        subsample=xgb['subsample'], subsample_freq=1,
        colsample_bytree=xgb['colsample_bytree'], reg_lambda=xgb['reg_lambda'],
        reg_alpha=xgb['reg_alpha'], max_bin=256, random_state=xgb['random_state'],
        deterministic=True, force_col_wise=True, verbosity=-1, n_jobs=threads,
    )


def training_positions(frame, fold, buffer):
    if fold == 0:
        positions = np.arange(len(frame))
        return positions, positions

    memberships = frame.fold.to_numpy()
    train = np.flatnonzero(memberships != fold)
    test = np.flatnonzero(memberships == fold)
    if buffer:
        locations = frame[['row', 'col']].to_numpy()
        distances = cKDTree(np.unique(locations[test], axis=0)).query(locations[train])[0]
        train = train[distances > buffer]
    if not len(train) or set(frame.spatial_block.iloc[train]) & set(frame.spatial_block.iloc[test]):
        raise ValueError(f'Invalid spatial split in fold {fold}')
    return train, test


def verify_input(frame, level, buffer, data_hash):
    reference_dir = model_directory('XGB', level, buffer)
    reference = json.loads((reference_dir / 'fingerprint.json').read_text())
    if (data_hash != reference['data_sha256'] or list(FEATURE_SETS[level]) != reference['features']
            or buffer != reference['buffer_grid_cells']):
        raise ValueError('Input, features or buffer differ from the XGBoost experiment')
    if (len(frame) != len(CASES) * N_GRID or set(frame.scenario) != set(CASES)
            or frame.duplicated(['scenario', 'grid_id']).any()
            or not frame.groupby('scenario').size().eq(N_GRID).all()
            or not frame.groupby('grid_id').fold.nunique().eq(1).all()
            or not frame.groupby('spatial_block').fold.nunique().eq(1).all()
            or set(frame.fold) != set(range(1, 6))):
        raise ValueError('Incomplete input or spatial leakage')
    return reference_dir


def atomic_save(path, writer):
    path = Path(path)
    pending = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        writer(pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def fold_stem(fold):
    return f'fold{fold}' if fold else 'final_all24'


def model_path(directory, algorithm, fold):
    ext = {'RF': 'joblib', 'LGBM': 'txt', 'XGB': 'ubj'}[algorithm]
    return directory / f'{fold_stem(fold)}.{ext}'


def load_estimator(algorithm, path, threads):
    if algorithm == 'RF':
        return joblib.load(path).set_params(n_jobs=threads)
    if algorithm == 'LGBM':
        from lightgbm import Booster

        return Booster(model_file=str(path))

    model = make_model('XGB')
    model.load_model(path)
    return model.set_params(n_jobs=threads)


def predict(algorithm, model, x, threads):
    if algorithm == 'LGBM':
        return np.asarray(model.predict(x, num_threads=threads), dtype=float)
    return np.asarray(model.predict(x), dtype=float)


def fit_one(algorithm, level, buffer, fold, threads):
    frame = load_data()
    data_hash = sha(DATA)
    reference_dir = verify_input(frame, level, buffer, data_hash)
    train, test = training_positions(frame, fold, buffer)
    if fold:
        expected = pd.read_parquet(reference_dir / f'fold{fold}_oof.parquet', columns=['position'])
        counts = pd.read_csv(reference_dir / 'fold_metrics_additivity.csv').set_index('fold')
        if not np.array_equal(expected.position, test) or counts.loc[fold, 'n_train'] != len(train):
            raise ValueError('Spatial split differs from stored XGBoost indices or training counts')

    features = list(FEATURE_SETS[level])
    model = estimator(algorithm, threads)
    package = 'scikit-learn' if algorithm == 'RF' else 'lightgbm'
    parameters = model.get_params().copy()
    parameters.pop('n_jobs')
    signature = canonical(dict(data_sha256=data_hash, feature_set=level, features=features,
        buffer_grid_cells=buffer, fold=fold, target='R_raw', n_train=len(train), n_explained=len(test),
        params=parameters, package=package, package_version=importlib.metadata.version(package)))
    directory = model_directory(algorithm, level, buffer)
    directory.mkdir(parents=True, exist_ok=True)
    path = model_path(directory, algorithm, fold)
    prefix = directory / fold_stem(fold)
    meta = prefix.with_suffix('.json')
    pred_path = prefix.with_suffix('.predictions.parquet')
    if meta.exists():
        if json.loads(meta.read_text()) != signature:
            raise ValueError(f'Model signature changed: {meta}')
        if path.exists() and pred_path.exists():
            cached = pd.read_parquet(pred_path)
            if np.array_equal(cached.position, test) and np.isfinite(cached.prediction).all():
                print('REUSED', algorithm, level, buffer, fold, flush=True)
                return

    x, y = frame[features], frame.R_raw.to_numpy()
    print('FITTING', algorithm, level, buffer, fold, len(train), flush=True)
    model.fit(x.iloc[train], y[train])
    if algorithm == 'LGBM':
        model = model.booster_
    prediction = predict(algorithm, model, x.iloc[test], threads)
    if not np.isfinite(prediction).all():
        raise ValueError('Non-finite predictions')
    if algorithm == 'RF':
        atomic_save(path, lambda pending: joblib.dump(model, pending))
    else:
        atomic_save(path, lambda pending: model.save_model(str(pending)))
    values = pd.DataFrame({'position': test, 'prediction': prediction})
    atomic_save(pred_path, lambda pending: values.to_parquet(pending, index=False))
    atomic_save(meta, lambda pending: dump(pending, signature))
    print('FITTED', algorithm, level, buffer, fold, metrics(y[test], prediction), flush=True)


def explain_one(algorithm, level, buffer, fold, threads):
    from .shap_analysis import heldout_shap

    frame = load_data()
    _, test = training_positions(frame, fold, buffer)
    features = list(FEATURE_SETS[level])
    x = frame[features].iloc[test]
    directory = model_directory(algorithm, level, buffer)
    prefix = directory / fold_stem(fold)
    output = prefix.with_suffix('.contributions.parquet')
    audit_path = prefix.with_suffix('.shap.json')
    prediction = pd.read_parquet(prefix.with_suffix('.predictions.parquet'))
    if not np.array_equal(prediction.position, test):
        raise ValueError('Prediction indices changed')
    if output.exists() and audit_path.exists():
        read_contributions(output, test, features, prediction.prediction.to_numpy())
        print('REUSED SHAP', algorithm, level, buffer, fold, flush=True)
        return

    print('EXPLAINING', algorithm, level, buffer, fold, len(test), flush=True)
    model = load_estimator(algorithm, model_path(directory, algorithm, fold), threads)
    if algorithm == 'RF':
        from .ensemble24_rf_shap import explain_forest

        checkpoint = prefix.with_suffix('.shap_checkpoint.npz')
        values, baseline, qa = explain_forest(model, x, prediction.prediction.to_numpy(), threads, checkpoint)
    else:
        contributions = np.asarray(model.predict(x, pred_contrib=True, num_threads=threads))
        values, baseline = contributions[:, :-1], contributions[:, -1]
        # Use the same TreeExplainer interface as XGBoost as an independent
        # shape, column order and baseline check on held-out rows.
        sample = np.random.default_rng(42).choice(len(x), 64, replace=False)
        check, base, _ = heldout_shap(model, x.iloc[sample], prediction.prediction.to_numpy()[sample])
        np.testing.assert_allclose(values[sample], check, atol=1e-10, rtol=0)
        np.testing.assert_allclose(baseline, base, atol=1e-10, rtol=0)
        qa = {'method': 'LightGBM native path-dependent TreeSHAP', 'reference_rows': len(sample)}
    part = pd.DataFrame(values, columns=features)
    part['position'], part['baseline'] = test, baseline
    error = validate_contributions(part, test, features, prediction.prediction.to_numpy())
    qa['max_additivity_error'] = float(error.max())
    atomic_save(output, lambda pending: part.to_parquet(pending, index=False))
    atomic_save(audit_path, lambda pending: dump(pending, qa))
    if algorithm == 'RF':
        checkpoint.unlink(missing_ok=True)
    print('EXPLAINED', algorithm, level, buffer, fold, qa, flush=True)


def validate_contributions(part, positions, features, prediction):
    values, baseline = part[features].to_numpy(), part.baseline.to_numpy()
    errors = np.abs(baseline + values.sum(axis=1) - prediction)
    if (not np.array_equal(part.position, positions) or not np.isfinite(values).all()
            or not np.isfinite(errors).all() or np.ptp(baseline) > 1e-10
            or errors.max() >= ADDITIVITY_LIMIT):
        raise ValueError('Missing or non-additive TreeSHAP contributions')
    return errors


def read_contributions(path, positions, features, prediction):
    part = pd.read_parquet(path)
    errors = validate_contributions(part, positions, features, prediction)
    return part, float(errors.max())


def assemble(algorithm, level, buffer, final=False):
    frame = load_data()
    features = list(FEATURE_SETS[level])
    directory = model_directory(algorithm, level, buffer)
    parts, checks = [], []
    for fold in ([0] if final else range(1, 6)):
        train, test = training_positions(frame, fold, buffer)
        prefix = directory / fold_stem(fold)
        predictions = pd.read_parquet(prefix.with_suffix('.predictions.parquet'))
        if not np.array_equal(test, predictions.position):
            raise ValueError('Prediction indices changed')
        part, error = read_contributions(prefix.with_suffix('.contributions.parquet'), test, features,
                                         predictions.prediction.to_numpy())
        part['prediction'] = predictions.prediction
        parts.append(part)
        checks.append(dict(fold=fold, n_train=len(train), n_test=len(test), max_additivity_error=error,
                           **metrics(frame.R_raw.iloc[test], predictions.prediction)))

    full = pd.concat(parts, ignore_index=True).sort_values('position')
    if not np.array_equal(full.position, np.arange(len(frame))):
        raise ValueError('One contribution and prediction per case-grid row is required')
    result = frame[META + features].copy()
    pred_column = 'fitted_prediction' if final else 'OOF_prediction'
    result[pred_column], result['expected_value'] = full.prediction.to_numpy(), full.baseline.to_numpy()
    for feature in features:
        result[f'shap_{feature}'] = full[feature].to_numpy()
    if level == 'indicator':
        for group, members in GROUPS.items():
            result[f'shap_{group}'] = result[[f'shap_{feature}' for feature in members]].sum(axis=1)
    output = result_path(algorithm, level, buffer, final)
    atomic_save(output, lambda pending: result.to_parquet(pending, index=False))
    if final:
        dump(directory / 'model_card.json', dict(features=features, training_rows=len(frame), cases=list(CASES),
             target='R_raw', training_metrics=checks[0],
             resubstitution=True, final_model_sha256=sha(model_path(directory, algorithm, 0))))
    else:
        pd.DataFrame(checks).to_csv(directory / 'fold_metrics_additivity.csv', index=False)
        rows = evaluate(result)
        pd.DataFrame(rows).to_csv(directory.parent / f'{model_name(algorithm, level, buffer)}_metrics.csv', index=False)
    print('ASSEMBLED', output.name, len(result), flush=True)


def evaluate(result):
    rows = [dict(scenario='pooled', n_rows=len(result), **metrics(result.R_raw, result.OOF_prediction))]
    for scenario, group in result.groupby('scenario', sort=True):
        truth = top(group.grid_id, group.R_raw)
        predicted = top(group.grid_id, group.OOF_prediction)
        rows.append(dict(scenario=scenario, n_rows=len(group), **metrics(group.R_raw, group.OOF_prediction),
                         hotspot_jaccard=jaccard(truth, predicted)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['fit', 'explain', 'assemble'])
    parser.add_argument('--model', choices=['RF', 'LGBM'], required=True)
    parser.add_argument('--feature-set', choices=FEATURE_SETS, required=True)
    parser.add_argument('--buffer', type=int, choices=[0, 5], default=0)
    parser.add_argument('--fold', type=int, choices=range(6), required=True, help='0 fits and explains all rows')
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    if (args.feature_set, args.buffer) not in EXPERIMENTS or (args.buffer and args.fold == 0):
        parser.error('Expected dimension, indicator, or buffered dimension; final fits have no buffer')
    fields = (args.model, args.feature_set, args.buffer)
    if args.stage == 'assemble':
        assemble(*fields, final=(args.fold == 0))
    else:
        action = fit_one if args.stage == 'fit' else explain_one
        action(*fields, args.fold, args.threads)


if __name__ == '__main__':
    main()
