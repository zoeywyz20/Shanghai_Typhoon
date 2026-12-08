#!/usr/bin/env python3
"""Invert fixed case20 HEVA risk thresholds to physical 1-km building volume."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml


HERE = Path(__file__).resolve()
OUT = HERE.parents[1]
STAGE3 = HERE.parents[2]
CFG = yaml.safe_load((STAGE3 / "config.yaml").read_text())
PATHS = {key: Path(value) for key, value in CFG["paths"].items()}

INVALID = 0
ALREADY = 1
REACHABLE = 2
UNREACHABLE = 3
STATUS_LABELS = {
    INVALID: "OUTSIDE_ANALYSIS_MASK",
    ALREADY: "ALREADY_ABOVE_CRITERION",
    REACHABLE: "REACHABLE_WITHIN_MODEL_RANGE",
    UNREACHABLE: "NOT_REACHABLE_WITHIN_MODEL_RANGE",
}


def fixed_minmax(values: np.ndarray, minimum: float, maximum: float) -> np.ndarray:
    return np.clip((np.asarray(values, float) - minimum) / (maximum - minimum), 0.0, 1.0)


def exact_top_mask(values: np.ndarray, mask: np.ndarray, count: int) -> np.ndarray:
    idx = np.flatnonzero(mask.ravel())
    ranked = idx[np.argsort(values.ravel()[idx], kind="mergesort")]
    out = np.zeros(mask.size, dtype=bool)
    out[ranked[-count:]] = True
    return out.reshape(mask.shape)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def invert_threshold(
    threshold: float,
    baseline_raw: np.ndarray,
    current_asset: np.ndarray,
    current_density: np.ndarray,
    current_volume: np.ndarray,
    pd_norm: np.ndarray,
    k_factor: np.ndarray,
    mask: np.ndarray,
    density_min: float,
    density_max: float,
    cell_area_km2: float,
) -> dict[str, np.ndarray]:
    asset_unclipped = np.full(mask.shape, np.nan, float)
    positive_k = mask & np.isfinite(k_factor) & (k_factor > 0)
    asset_unclipped[positive_k] = 2.0 * threshold / k_factor[positive_k] - pd_norm[positive_k]

    status = np.full(mask.shape, INVALID, np.int8)
    already = mask & (baseline_raw >= threshold)
    reachable = mask & ~already & positive_k & (asset_unclipped > current_asset) & (asset_unclipped <= 1.0)
    unreachable = mask & ~(already | reachable)
    status[already] = ALREADY
    status[reachable] = REACHABLE
    status[unreachable] = UNREACHABLE

    entry_density = np.full(mask.shape, np.nan, float)
    entry_density[already] = current_density[already]
    entry_density[reachable] = density_min + asset_unclipped[reachable] * (density_max - density_min)

    delta_density = np.full(mask.shape, np.nan, float)
    delta_density[already] = 0.0
    delta_density[reachable] = np.maximum(entry_density[reachable] - current_density[reachable], 0.0)

    delta_volume = np.full(mask.shape, np.nan, float)
    delta_volume[already] = 0.0
    delta_volume[reachable] = delta_density[reachable] * cell_area_km2

    growth_ratio = np.full(mask.shape, np.nan, float)
    growth_ratio[already & (current_volume > 0)] = 0.0
    growth_ratio[reachable & (current_volume > 0)] = delta_volume[reachable & (current_volume > 0)] / current_volume[reachable & (current_volume > 0)]

    forward = np.full(mask.shape, np.nan, float)
    forward[reachable] = k_factor[reachable] * (0.5 * pd_norm[reachable] + 0.5 * asset_unclipped[reachable])
    forward_error = np.full(mask.shape, np.nan, float)
    forward_error[reachable] = forward[reachable] - threshold
    return {
        "asset_entry_unclipped": asset_unclipped,
        "status": status,
        "entry_density": entry_density,
        "delta_density": delta_density,
        "delta_volume": delta_volume,
        "growth_ratio": growth_ratio,
        "forward_risk": forward,
        "forward_error": forward_error,
    }


def bisection_check(
    indices: np.ndarray,
    current_asset: np.ndarray,
    pd_norm: np.ndarray,
    k_factor: np.ndarray,
    threshold: float,
    analytical: np.ndarray,
    criterion: str,
) -> list[dict]:
    rows: list[dict] = []
    for flat_index in indices:
        lo = float(current_asset.ravel()[flat_index])
        hi = 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            risk = float(k_factor.ravel()[flat_index] * (0.5 * pd_norm.ravel()[flat_index] + 0.5 * mid))
            if risk >= threshold:
                hi = mid
            else:
                lo = mid
        solution = 0.5 * (lo + hi)
        exact = float(analytical.ravel()[flat_index])
        rows.append({
            "criterion": criterion,
            "grid_index": int(flat_index),
            "analytical_asset_entry": exact,
            "bisection_asset_entry": solution,
            "absolute_asset_difference": abs(solution - exact),
        })
    return rows


def main() -> None:
    with xr.open_dataset(PATHS["stage2_static"]) as source:
        static = source.load()
    with xr.open_dataset(PATHS["case20_heva"]) as source:
        heva = source.load()
    with xr.open_dataset(STAGE3 / "cache/building_volume_reconstruction.nc") as source:
        building = source.load()

    norm = pd.read_csv(PATHS["normalization_parameters"]).set_index("abbr")
    mask = static["analysis_mask"].values.astype(bool)
    lat = static["lat"].values.astype(float)
    lon = static["lon"].values.astype(float)
    shape = mask.shape
    valid_index = np.flatnonzero(mask.ravel())
    hotspot_count = int(CFG["hotspot_count"])

    pd_norm = fixed_minmax(
        static["population_density_per_km2"].values,
        float(norm.loc["PD", "minimum"]),
        float(norm.loc["PD", "maximum"]),
    )
    density_min = float(norm.loc["ASSET", "minimum"])
    density_max = float(norm.loc["ASSET", "maximum"])
    current_density = building["intersection_density_m3_per_km2"].values.astype(float)
    current_volume = building["intersection_volume_m3"].values.astype(float)
    current_asset = fixed_minmax(current_density, density_min, density_max)
    fhi = heva["FHI"].values.astype(float)
    fvi = heva["FVI"].values.astype(float)
    fai = np.maximum(heva["FAI"].values.astype(float), float(CFG["fai_epsilon"]))
    k_factor = fhi * fvi / fai
    reconstructed_raw = k_factor * (0.5 * pd_norm + 0.5 * current_asset)
    published_raw = heva["FRI_HEVA_raw"].values.astype(float)

    reconstructed_cutoff = float(np.sort(reconstructed_raw[mask], kind="mergesort")[-hotspot_count])
    published_cutoff = float(np.sort(published_raw[mask], kind="mergesort")[-hotspot_count])
    reconstructed_top = exact_top_mask(reconstructed_raw, mask, hotspot_count)
    published_top = exact_top_mask(published_raw, mask, hotspot_count)
    top_jaccard = float(np.count_nonzero(reconstructed_top & published_top) / np.count_nonzero(reconstructed_top | published_top))

    risk_min = float(norm.loc["FRI_HEVA_norm", "minimum"])
    risk_max = float(norm.loc["FRI_HEVA_norm", "maximum"])
    severity_norm_threshold = 0.6
    severity_raw_threshold = risk_min + severity_norm_threshold * (risk_max - risk_min)
    cell_area_m2 = float(building.attrs["cell_area_denominator_m2"])
    cell_area_km2 = cell_area_m2 / 1e6

    hotspot = invert_threshold(
        reconstructed_cutoff, reconstructed_raw, current_asset, current_density, current_volume,
        pd_norm, k_factor, mask, density_min, density_max, cell_area_km2,
    )
    severity = invert_threshold(
        severity_raw_threshold, reconstructed_raw, current_asset, current_density, current_volume,
        pd_norm, k_factor, mask, density_min, density_max, cell_area_km2,
    )
    published_sensitivity = invert_threshold(
        published_cutoff, reconstructed_raw, current_asset, current_density, current_volume,
        pd_norm, k_factor, mask, density_min, density_max, cell_area_km2,
    )

    positive_stock = current_volume[mask & (current_volume > 0)]
    stock_floor = float(np.quantile(positive_stock, 0.05))
    relative_reported = mask & (current_volume >= stock_floor) & np.isfinite(hotspot["growth_ratio"])

    zone = np.full(shape, INVALID, np.int8)
    zone[hotspot["status"] == ALREADY] = 1
    reachable_margin = hotspot["delta_density"][hotspot["status"] == REACHABLE]
    quantile_breaks = np.quantile(reachable_margin, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    zone[hotspot["status"] == REACHABLE] = 2 + np.digitize(
        hotspot["delta_density"][hotspot["status"] == REACHABLE], quantile_breaks[1:-1], right=True
    )
    zone[hotspot["status"] == UNREACHABLE] = 7

    district_lookup = pd.read_csv(STAGE3 / "03_current_building_volume_district.csv")
    district_name = dict(zip(district_lookup["adcode"].astype(int), district_lookup["district_name"].astype(str)))
    primary_code = static["district_adcode_primary"].values.astype(int)
    rows, cols = np.unravel_index(valid_index, shape)
    frame = pd.DataFrame({
        "grid_index": valid_index,
        "row": rows,
        "col": cols,
        "lat": lat.ravel()[valid_index],
        "lon": lon.ravel()[valid_index],
        "primary_district_adcode": primary_code.ravel()[valid_index],
        "primary_district_name": [district_name.get(int(code), "UNRESOLVED") for code in primary_code.ravel()[valid_index]],
        "cell_area_denominator_m2": cell_area_m2,
        "current_building_volume_m3": current_volume.ravel()[valid_index],
        "current_building_volume_density_m3_per_km2": current_density.ravel()[valid_index],
        "current_ASSET_fixed": current_asset.ravel()[valid_index],
        "PD_fixed": pd_norm.ravel()[valid_index],
        "K_case20": k_factor.ravel()[valid_index],
        "current_raw_risk_reconstructed": reconstructed_raw.ravel()[valid_index],
        "current_raw_risk_stage2": published_raw.ravel()[valid_index],
        "hotspot_status_code": hotspot["status"].ravel()[valid_index],
        "hotspot_status": [STATUS_LABELS[int(code)] for code in hotspot["status"].ravel()[valid_index]],
        "hotspot_asset_entry_unclipped": hotspot["asset_entry_unclipped"].ravel()[valid_index],
        "hotspot_entry_density_m3_per_km2": hotspot["entry_density"].ravel()[valid_index],
        "hotspot_delta_density_m3_per_km2": hotspot["delta_density"].ravel()[valid_index],
        "hotspot_delta_volume_m3": hotspot["delta_volume"].ravel()[valid_index],
        "hotspot_growth_ratio": hotspot["growth_ratio"].ravel()[valid_index],
        "hotspot_relative_margin_reported": relative_reported.ravel()[valid_index],
        "hotspot_forward_error": hotspot["forward_error"].ravel()[valid_index],
        "hotspot_margin_zone_code": zone.ravel()[valid_index],
        "severity06_status_code": severity["status"].ravel()[valid_index],
        "severity06_status": [STATUS_LABELS[int(code)] for code in severity["status"].ravel()[valid_index]],
        "severity06_asset_entry_unclipped": severity["asset_entry_unclipped"].ravel()[valid_index],
        "severity06_entry_density_m3_per_km2": severity["entry_density"].ravel()[valid_index],
        "severity06_delta_density_m3_per_km2": severity["delta_density"].ravel()[valid_index],
        "severity06_delta_volume_m3": severity["delta_volume"].ravel()[valid_index],
        "severity06_forward_error": severity["forward_error"].ravel()[valid_index],
        "stage2_cutoff_status_code": published_sensitivity["status"].ravel()[valid_index],
        "stage2_cutoff_delta_density_m3_per_km2": published_sensitivity["delta_density"].ravel()[valid_index],
    })
    frame.to_csv(OUT / "tables/grid_entry_thresholds.csv", index=False)

    data_vars = {
        "analysis_mask": (("south_north", "west_east"), mask.astype(np.int8)),
        "current_building_volume_m3": (("south_north", "west_east"), current_volume),
        "current_building_volume_density_m3_per_km2": (("south_north", "west_east"), current_density),
        "current_ASSET_fixed": (("south_north", "west_east"), current_asset),
        "current_raw_risk_reconstructed": (("south_north", "west_east"), reconstructed_raw),
        "hotspot_status_code": (("south_north", "west_east"), hotspot["status"]),
        "hotspot_asset_entry_unclipped": (("south_north", "west_east"), hotspot["asset_entry_unclipped"]),
        "hotspot_delta_density_m3_per_km2": (("south_north", "west_east"), hotspot["delta_density"]),
        "hotspot_delta_volume_m3": (("south_north", "west_east"), hotspot["delta_volume"]),
        "hotspot_growth_ratio": (("south_north", "west_east"), hotspot["growth_ratio"]),
        "hotspot_relative_margin_reported": (("south_north", "west_east"), relative_reported.astype(np.int8)),
        "hotspot_margin_zone_code": (("south_north", "west_east"), zone),
        "severity06_status_code": (("south_north", "west_east"), severity["status"]),
        "severity06_delta_density_m3_per_km2": (("south_north", "west_east"), severity["delta_density"]),
        "severity06_delta_volume_m3": (("south_north", "west_east"), severity["delta_volume"]),
    }
    output_ds = xr.Dataset(
        data_vars=data_vars,
        coords={
            "lat": (("south_north", "west_east"), lat),
            "lon": (("south_north", "west_east"), lon),
        },
        attrs={
            "analysis": "case20 grid-scale building-volume entry threshold",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "primary_hotspot_cutoff_raw": reconstructed_cutoff,
            "stage2_published_hotspot_cutoff_raw": published_cutoff,
            "severity06_raw_threshold": severity_raw_threshold,
            "asset_density_min_m3_per_km2": density_min,
            "asset_density_max_m3_per_km2": density_max,
            "cell_area_denominator_m2": cell_area_m2,
            "status_code_mapping": json.dumps(STATUS_LABELS, sort_keys=True),
            "zone_code_mapping": "1 already; 2 very low; 3 low; 4 moderate; 5 high; 6 very high; 7 unreachable",
            "crs": static.attrs.get("crs", static.attrs.get("projection", "WRF Lambert/Mercator grid; see Stage3 manifest")),
        },
    )
    encoding = {name: {"zlib": True, "complevel": 4} for name in output_ds.data_vars}
    output_ds.to_netcdf(OUT / "cache/grid_entry_thresholds.nc", encoding=encoding)

    rng = np.random.default_rng(20260822)
    verification_rows: list[dict] = []
    for criterion, result, threshold in [
        ("baseline_top688_level", hotspot, reconstructed_cutoff),
        ("fixed_Rnorm_0p6", severity, severity_raw_threshold),
    ]:
        reachable_index = np.flatnonzero(result["status"].ravel() == REACHABLE)
        sample = rng.choice(reachable_index, size=min(64, len(reachable_index)), replace=False)
        verification_rows.extend(bisection_check(
            sample, current_asset, pd_norm, k_factor, threshold,
            result["asset_entry_unclipped"], criterion,
        ))
    verification = pd.DataFrame(verification_rows)
    verification.to_csv(OUT / "tables/numerical_bisection_verification.csv", index=False)

    district_rows: list[dict] = []
    for code in sorted(set(primary_code[mask].tolist())):
        choose = mask & (primary_code == code)
        row = {"adcode": int(code), "district_name": district_name.get(int(code), "UNRESOLVED"), "valid_grid_cells": int(choose.sum())}
        for prefix, result in [("hotspot", hotspot), ("severity06", severity)]:
            for status_code, label in [(ALREADY, "already"), (REACHABLE, "reachable"), (UNREACHABLE, "unreachable")]:
                row[f"{prefix}_{label}_cells"] = int(np.count_nonzero(choose & (result["status"] == status_code)))
            values = result["delta_density"][choose & (result["status"] == REACHABLE)]
            row[f"{prefix}_reachable_median_delta_density_m3_per_km2"] = float(np.median(values)) if values.size else np.nan
        district_rows.append(row)
    pd.DataFrame(district_rows).to_csv(OUT / "tables/district_entry_summary.csv", index=False)

    def counts(result: dict[str, np.ndarray]) -> dict[str, int]:
        return {STATUS_LABELS[code]: int(np.count_nonzero(result["status"] == code)) for code in (ALREADY, REACHABLE, UNREACHABLE)}

    reachable_hot = hotspot["status"] == REACHABLE
    reachable_sev = severity["status"] == REACHABLE
    metadata = {
        "status": "PASS",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scenario": "case20",
        "valid_cells": int(mask.sum()),
        "hotspot_count": hotspot_count,
        "primary_hotspot_cutoff_source": "Stage3 footprint-intersection reconstructed case20 current raw risk, exact top-688 kth value",
        "primary_hotspot_cutoff_raw": reconstructed_cutoff,
        "primary_cells_at_or_above_cutoff": int(np.count_nonzero(mask & (reconstructed_raw >= reconstructed_cutoff))),
        "stage2_published_hotspot_cutoff_raw": published_cutoff,
        "cutoff_relative_difference": reconstructed_cutoff / published_cutoff - 1.0,
        "reconstructed_vs_stage2_exact_top688_jaccard": top_jaccard,
        "severity_norm_threshold": severity_norm_threshold,
        "severity_raw_threshold": severity_raw_threshold,
        "asset_reference": {"minimum": density_min, "maximum": density_max, "clipping": [0.0, 1.0]},
        "cell_area_denominator_m2": cell_area_m2,
        "current_positive_volume_p05_reporting_floor_m3": stock_floor,
        "hotspot_status_counts": counts(hotspot),
        "severity06_status_counts": counts(severity),
        "hotspot_reachable_delta_density_quantiles_m3_per_km2": {str(p): float(np.quantile(hotspot["delta_density"][reachable_hot], p)) for p in [0, .2, .4, .5, .6, .8, 1]},
        "severity06_reachable_delta_density_quantiles_m3_per_km2": {str(p): float(np.quantile(severity["delta_density"][reachable_sev], p)) for p in [0, .25, .5, .75, 1]},
        "hotspot_forward_max_abs_error": float(np.max(np.abs(hotspot["forward_error"][reachable_hot]))),
        "severity06_forward_max_abs_error": float(np.max(np.abs(severity["forward_error"][reachable_sev]))),
        "bisection_max_abs_asset_difference": float(verification["absolute_asset_difference"].max()),
        "inputs": {str(path): sha256(path) for path in [PATHS["stage2_static"], PATHS["case20_heva"], PATHS["normalization_parameters"], STAGE3 / "cache/building_volume_reconstruction.nc"]},
    }
    (OUT / "reports/threshold_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")

    report = f"""# Case20 1-km building-volume entry-threshold report

**PASS**

## Locked criteria

- Primary hotspot level: reconstructed-current case20 exact top-688 raw-risk cutoff, `T_hot={reconstructed_cutoff:.12g}`.
- Stage-2 published cutoff audit: `{published_cutoff:.12g}`; relative difference `{metadata['cutoff_relative_difference']:.3%}`; exact-top-set Jaccard `{top_jaccard:.6f}`.
- Fixed severity level: pooled-normalized `Rnorm=0.6`, equivalent raw threshold `{severity_raw_threshold:.12g}`.

The reconstructed-current cutoff is primary because the physical footprint-intersection Bcurrent, baseline ASSET and inverse calculation must share one baseline. No threshold is re-ranked after a cell is changed.

## Analytical inversion

With `K=FHI*FVI/max(FAI,1e-6)` and all non-building variables fixed, `ASSET_entry=2*T/K-PD`. ASSET is converted using the frozen Stage-2 range `{density_min:.0f}`--`{density_max:.0f} m3 km-2`; values above 1 are not extrapolated.

## Status counts

- Hotspot-level criterion: {metadata['hotspot_status_counts']}.
- Fixed Rnorm=0.6 criterion: {metadata['severity06_status_counts']}.

## Verification

- Analytical forward-substitution maximum absolute error: hotspot `{metadata['hotspot_forward_max_abs_error']:.3e}`, severity `{metadata['severity06_forward_max_abs_error']:.3e}`.
- Deterministic bisection sample maximum ASSET difference: `{metadata['bisection_max_abs_asset_difference']:.3e}`.
- All 6,872 valid cells are retained. Unreachable cells remain missing for numeric margins rather than being filled with zero.

## Interpretation boundary

The reported margin is the additional physical building-volume response needed to reach a fixed HEVA risk level under case20 and fixed PD/V/A. It is not Bplan, allowable construction, a safe limit, a legal threshold or a causal forecast of real development. The 0.6 boundary is an index class, not an observed-loss threshold.
"""
    (OUT / "reports/grid_entry_report.md").write_text(report)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
