from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
from scipy.stats import rankdata


def _weighted_moments(y: np.ndarray, x: np.ndarray, weights: np.ndarray):
    weights = weights / weights.sum()
    y_centered = y - np.sum(weights * y)
    x_centered = x - np.sum(weights[:, None] * x, axis=0)
    var_y = float(np.sum(weights * y_centered**2))
    cov_x = (x_centered * weights[:, None]).T @ x_centered
    cov_xy = (x_centered * weights[:, None]).T @ y_centered
    return var_y, cov_x, cov_xy


def _subset_r2(var_y: float, cov_x: np.ndarray, cov_xy: np.ndarray, subset: tuple[int, ...]) -> float:
    if not subset:
        return 0.0
    if not np.isfinite(var_y) or var_y <= np.finfo(float).eps:
        return float("nan")
    indices = np.asarray(subset, dtype=int)
    covariance = cov_x[np.ix_(indices, indices)]
    cross = cov_xy[indices]
    explained = float(cross @ np.linalg.pinv(covariance, rcond=1e-12) @ cross)
    return float(np.clip(explained / var_y, 0.0, 1.0))


def weighted_spearman(x, y, weights) -> float:
    """Area-weighted Spearman association; returns zero for a constant variable."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(weights) & (weights > 0)
    if valid.sum() < 3:
        return float("nan")
    x, y, weights = x[valid], y[valid], weights[valid]
    if np.ptp(x) <= np.finfo(float).eps or np.ptp(y) <= np.finfo(float).eps:
        return 0.0
    rx = rankdata(x, method="average")
    ry = rankdata(y, method="average")
    weights = weights / weights.sum()
    rx = rx - np.sum(weights * rx)
    ry = ry - np.sum(weights * ry)
    denominator = np.sqrt(np.sum(weights * rx**2) * np.sum(weights * ry**2))
    if denominator <= np.finfo(float).eps:
        return 0.0
    return float(np.clip(np.sum(weights * rx * ry) / denominator, -1.0, 1.0))


def dominance_shapley_r2(y, predictors: dict[str, np.ndarray], weights) -> dict:
    """All-subsets LMG/Shapley decomposition of weighted spatial R-squared.

    The value function is the weighted least-squares R-squared for every
    predictor subset. Averaging the nested R-squared increments across all
    predictor orderings allocates shared/correlated explanatory power without
    using a single arbitrary variable order.
    """
    names = list(predictors)
    y = np.asarray(y, dtype=float)
    weights = np.asarray(weights, dtype=float)
    x = np.column_stack([np.asarray(predictors[name], dtype=float) for name in names])
    valid = np.isfinite(y) & np.isfinite(weights) & (weights > 0) & np.isfinite(x).all(axis=1)
    if valid.sum() < max(5, len(names) + 1):
        raise ValueError("insufficient valid spatial samples for dominance analysis")
    y, x, weights = y[valid], x[valid], weights[valid]
    weights = weights / weights.sum()
    var_y, cov_x, cov_xy = _weighted_moments(y, x, weights)
    if var_y <= np.finfo(float).eps:
        return {
            "shares": {name: float("nan") for name in names},
            "raw_shapley_r2": {name: float("nan") for name in names},
            "full_r2": float("nan"),
            "sample_count": int(valid.sum()),
            "informative": False,
        }

    n = len(names)
    values: dict[tuple[int, ...], float] = {}
    for size in range(n + 1):
        for subset in combinations(range(n), size):
            values[subset] = _subset_r2(var_y, cov_x, cov_xy, subset)

    raw = np.zeros(n, dtype=float)
    normalizer = factorial(n)
    for feature in range(n):
        others = [index for index in range(n) if index != feature]
        for size in range(n):
            coefficient = factorial(size) * factorial(n - size - 1) / normalizer
            for subset in combinations(others, size):
                with_feature = tuple(sorted((*subset, feature)))
                raw[feature] += coefficient * (values[with_feature] - values[tuple(sorted(subset))])

    raw[np.abs(raw) < 1e-12] = 0.0
    if np.any(raw < -1e-9):
        raise RuntimeError("dominance Shapley increment became materially negative")
    raw = np.maximum(raw, 0.0)
    full_r2 = values[tuple(range(n))]
    total = raw.sum()
    shares = raw / total if total > 0 else np.full(n, np.nan)
    return {
        "shares": dict(zip(names, shares)),
        "raw_shapley_r2": dict(zip(names, raw)),
        "full_r2": float(full_r2),
        "sample_count": int(valid.sum()),
        "informative": bool(total > 0),
    }
