"""Fixed, comparable surrogate model specifications."""
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor


def make_model(algorithm):
    if algorithm == 'RF':
        return RandomForestRegressor(n_estimators=600, max_depth=None,
            min_samples_leaf=5, max_features=0.7, bootstrap=True,
            random_state=42, n_jobs=-1)
    if algorithm == 'XGB':
        return XGBRegressor(objective='reg:squarederror', n_estimators=600,
            max_depth=4, learning_rate=0.03, min_child_weight=5,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            reg_alpha=0.0, tree_method='hist', random_state=42, n_jobs=-1)
    raise ValueError(algorithm)
