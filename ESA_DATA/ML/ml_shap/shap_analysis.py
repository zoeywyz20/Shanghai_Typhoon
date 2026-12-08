"""Held-out TreeSHAP and additive/group importance summaries."""
import numpy as np
import pandas as pd
import shap
from .config import GROUPS


def heldout_shap(model, x_test, prediction):
    explainer = shap.TreeExplainer(model, feature_perturbation='tree_path_dependent', model_output='raw')
    values = np.asarray(explainer(x_test, check_additivity=False).values)
    if values.shape != x_test.shape:
        raise ValueError(f'SHAP shape {values.shape} != {x_test.shape}')
    base = np.asarray(explainer.expected_value).reshape(-1)
    if base.size != 1:
        raise ValueError(f'Unexpected SHAP baseline shape: {base.shape}')
    errors = np.abs(float(base[0]) + values.sum(axis=1) - prediction)
    if not np.isfinite(errors).all():
        raise ValueError('Non-finite SHAP additivity error')
    return values, float(base[0]), errors


def importance(case, algorithm, feature_set, frame, values):
    features = list(frame.columns)
    means = np.mean(np.abs(values), axis=0)
    if feature_set == 'dimension':
        total = means.sum()
        return pd.DataFrame({'case':case,'model':algorithm,'dimension':['H','E','V','A'],
                             'mean_abs_shap':means,'share':means/total})
    feature_table = pd.DataFrame({'case':case,'model':algorithm,'feature':features,
                                  'mean_abs_shap':means,'share':means/means.sum()})
    feature_table['rank_18'] = feature_table['mean_abs_shap'].rank(method='min', ascending=False).astype(int)
    groups = []
    for group, names in GROUPS.items():
        indexes = [features.index(name) for name in names]
        signed = values[:,indexes].sum(axis=1)
        groups.append({'case':case,'model':algorithm,'group':group,
                       'mean_abs_group_shap':np.mean(np.abs(signed)),
                       'sum_feature_mean_abs_shap':means[indexes].sum()})
    group_table = pd.DataFrame(groups)
    group_table['share'] = group_table.mean_abs_group_shap / group_table.mean_abs_group_shap.sum()
    group_table['sensitivity_share'] = group_table.sum_feature_mean_abs_shap / group_table.sum_feature_mean_abs_shap.sum()
    return feature_table, group_table


def parquet_table(frame, features, prediction, values, base):
    cols = ['grid_id','row','col','lon','lat','district','R_raw']
    result = frame[cols + list(features)].copy()
    result['OOF_prediction'] = prediction
    result['expected_value'] = base
    for j, name in enumerate(features):
        result['shap_'+name] = values[:,j]
    if len(features) == 18:
        for group, names in GROUPS.items():
            result['shap_'+group] = result[['shap_'+n for n in names]].sum(axis=1)
    return result
