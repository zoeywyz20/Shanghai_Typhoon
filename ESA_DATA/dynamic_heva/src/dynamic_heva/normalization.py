from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MinMaxParameters:
    minimum: float
    maximum: float
    direction: str = "positive"

    @property
    def informative(self) -> bool:
        return np.isfinite(self.minimum) and np.isfinite(self.maximum) and self.maximum > self.minimum


def fit_minmax(values, direction: str = "positive", mask=None) -> MinMaxParameters:
    array = np.asarray(values, dtype=float)
    valid = np.isfinite(array)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    if not np.any(valid):
        return MinMaxParameters(np.nan, np.nan, direction)
    return MinMaxParameters(float(np.min(array[valid])), float(np.max(array[valid])), direction)


def apply_minmax(values, params: MinMaxParameters):
    array = np.asarray(values, dtype=float)
    if not params.informative:
        raise ValueError("constant, near-constant, or empty indicator is non-informative")
    if params.direction == "positive":
        result = (array - params.minimum) / (params.maximum - params.minimum)
    elif params.direction == "negative":
        result = (params.maximum - array) / (params.maximum - params.minimum)
    else:
        raise ValueError(f"unknown direction: {params.direction}")
    return np.clip(result, 0.0, 1.0)

