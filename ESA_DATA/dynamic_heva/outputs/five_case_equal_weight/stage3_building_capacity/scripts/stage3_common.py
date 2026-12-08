from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE.parent / "config.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def git_commit(path: str | Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def fixed_minmax(values: np.ndarray, minimum: float, maximum: float) -> np.ndarray:
    if not np.isfinite(minimum) or not np.isfinite(maximum) or maximum <= minimum:
        raise ValueError("invalid fixed min-max limits")
    return np.clip((np.asarray(values, dtype=float) - minimum) / (maximum - minimum), 0.0, 1.0)


def exact_top_mask(values: np.ndarray, valid_mask: np.ndarray, count: int) -> np.ndarray:
    flat_valid = np.flatnonzero(valid_mask.ravel())
    ranked = flat_valid[np.argsort(values.ravel()[flat_valid], kind="mergesort")]
    selected = ranked[-count:]
    out = np.zeros(valid_mask.size, dtype=bool)
    out[selected] = True
    return out.reshape(valid_mask.shape)


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    intersection = np.count_nonzero(a & b)
    union = np.count_nonzero(a | b)
    return float(intersection / union) if union else 1.0


def comparison_metrics(reference: np.ndarray, candidate: np.ndarray, mask: np.ndarray) -> dict:
    x = np.asarray(reference, dtype=float)[mask]
    y = np.asarray(candidate, dtype=float)[mask]
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    error = y - x
    scale = max(float(np.max(np.abs(x))) if x.size else 0.0, np.finfo(float).tiny)
    return {
        "n": int(x.size),
        "max_absolute_error": float(np.max(np.abs(error))) if x.size else np.nan,
        "mean_absolute_error": float(np.mean(np.abs(error))) if x.size else np.nan,
        "rmse": float(np.sqrt(np.mean(error**2))) if x.size else np.nan,
        "pearson_r": float(np.corrcoef(x, y)[0, 1]) if x.size > 1 else np.nan,
        "exact_fraction": float(np.mean(error == 0)) if x.size else np.nan,
        "near_exact_fraction": float(np.mean(np.abs(error) <= max(1e-7 * scale, 1e-12))) if x.size else np.nan,
    }


def read_norm_limits(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if frame["abbr"].duplicated().any():
        raise RuntimeError("normalization table contains duplicate abbreviations")
    return frame.set_index("abbr")


def write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_log(config: dict, message: str) -> None:
    path = Path(config["paths"]["output_root"]) / "stage3_run_log.txt"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(f"{utc_now()} {message}\n")

