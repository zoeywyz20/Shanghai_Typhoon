from __future__ import annotations

from datetime import datetime
import numpy as np


def parse_wrf_times(char_array):
    array = np.asarray(char_array)
    if array.ndim == 1:
        array = array[None, :]
    parsed = []
    for row in array:
        if row.dtype.kind == "S":
            text = b"".join(row.tolist()).decode("ascii")
        else:
            text = "".join(str(item) for item in row.tolist())
        parsed.append(datetime.strptime(text.strip().replace("\x00", ""), "%Y-%m-%d_%H:%M:%S"))
    return parsed


def wind_speed(u10, v10):
    return np.hypot(np.asarray(u10, dtype=float), np.asarray(v10, dtype=float))


def sort_unique_records(times, records):
    if len(times) != len(records):
        raise ValueError("times and records length mismatch")
    order = np.argsort(np.asarray(times, dtype="datetime64[ns]"), kind="stable")
    sorted_times = [times[index] for index in order]
    if len(set(sorted_times)) != len(sorted_times):
        raise ValueError("duplicate WRF times")
    return sorted_times, [records[index] for index in order]


def cumulative_to_increments(cumulative, negative_tolerance=1e-5):
    """Convert accumulated precipitation to increments and handle restart resets.

    A negative jump larger than tolerance is treated as a reset, so the current
    cumulative field is the increment since restart. Small negative noise is zero.
    """
    total = np.asarray(cumulative, dtype=float)
    if total.ndim < 1 or total.shape[0] < 1:
        raise ValueError("cumulative precipitation requires a time dimension")
    increments = np.zeros_like(total)
    resets = np.zeros(total.shape[0], dtype=bool)
    for index in range(1, total.shape[0]):
        delta = total[index] - total[index - 1]
        reset = delta < -negative_tolerance
        small_negative = (delta < 0) & ~reset
        increments[index] = np.where(reset, total[index], np.where(small_negative, 0.0, delta))
        resets[index] = bool(np.any(reset))
    return increments, resets
