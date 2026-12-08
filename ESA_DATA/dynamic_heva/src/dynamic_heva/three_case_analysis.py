from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
import yaml
from netCDF4 import Dataset
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from scipy.stats import rankdata
from scipy.spatial import cKDTree

from .heva import compute_raw_risks, effective_factors
from .normalization import apply_minmax, fit_minmax
from .spatial_dominance import dominance_shapley_r2, weighted_spearman


matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)
_CJK_FONT = Path("/usr/share/fonts/google-droid/DroidSansFallback.ttf")
if _CJK_FONT.exists():
    font_manager.fontManager.addfont(str(_CJK_FONT))
    matplotlib.rcParams["font.family"] = font_manager.FontProperties(fname=str(_CJK_FONT)).get_name()
matplotlib.rcParams["axes.unicode_minus"] = False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _wrf_time(variable) -> datetime:
    row = np.asarray(variable[0])
    if row.dtype.kind == "S":
        text = b"".join(row.tolist()).decode("ascii")
    else:
        text = "".join(str(value) for value in row.tolist())
    return datetime.strptime(text.strip().replace("\x00", ""), "%Y-%m-%d_%H:%M:%S")


def _write_dataset(dataset: xr.Dataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoding = {
        name: {"zlib": True, "complevel": 2, "shuffle": True}
        for name in dataset.data_vars
        if dataset[name].dtype.kind in "fiu" and dataset[name].ndim >= 2
    }
    dataset.to_netcdf(path, engine="netcdf4", encoding=encoding)


def _grid_definition(dataset: xr.Dataset):
    crs = CRS.from_user_input(dataset.attrs["proj4"])
    transformer = Transformer.from_crs(4326, crs, always_xy=True)
    x, y = transformer.transform(dataset["lon"].values, dataset["lat"].values)
    dx = float(np.median(np.diff(x, axis=1)))
    dy = float(np.median(np.diff(y, axis=0)))
    transform = Affine(dx, 0.0, x[0, 0] - dx / 2.0, 0.0, dy, y[0, 0] - dy / 2.0)
    return crs, transform, dataset.sizes["west_east"], dataset.sizes["south_north"]


def _reproject_continuous(source_path: Path, dataset: xr.Dataset) -> np.ndarray:
    crs, transform, width, height = _grid_definition(dataset)
    with rasterio.open(source_path) as source:
        with WarpedVRT(
            source,
            crs=crs,
            transform=transform,
            width=width,
            height=height,
            src_nodata=source.nodata,
            nodata=np.nan,
            dtype="float32",
            resampling=Resampling.bilinear,
        ) as vrt:
            return vrt.read(1).astype("float32")


def _write_tif(path: Path, array: np.ndarray, dataset: xr.Dataset) -> None:
    crs, transform, width, height = _grid_definition(dataset)
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "nodata": -9999.0,
        "compress": "deflate",
        "tiled": True,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as target:
        target.write(np.where(np.isfinite(array), array, -9999.0).astype("float32"), 1)


def prepare_static(config: dict, overwrite: bool = False) -> Path:
    output_root = Path(config["output_root"])
    output = output_root / "static" / "static_equal_weight.nc"
    if output.exists() and not overwrite:
        return output

    base_path = Path(config["inputs"]["base_static_nc"])
    slope_path = Path(config["inputs"]["slope_1km"])
    rdls_path = Path(config["inputs"]["rdls_1km"])
    fvc_path = Path(config["inputs"]["fvc_2024_nc"])
    gdp_path = Path(config["inputs"]["gdp_2020_shanghai_tif"])
    building_path = Path(config["inputs"]["building_height_asset_nc"])
    for source in (base_path, slope_path, rdls_path, fvc_path, gdp_path, building_path):
        if not source.exists():
            raise FileNotFoundError(source)

    with xr.open_dataset(base_path) as source:
        static = source.load()
    mask = static["analysis_mask"].values.astype(bool)
    slope = _reproject_continuous(slope_path, static)
    rdls = _reproject_continuous(rdls_path, static)
    slope[~mask] = np.nan
    rdls[~mask] = np.nan
    primary = static["district_adcode_primary"].values.astype("int64")
    slope_imputed = mask & ~np.isfinite(slope)
    if slope_imputed.any():
        rows, cols = np.indices(mask.shape)
        for code in np.unique(primary[slope_imputed]):
            missing = slope_imputed & (primary == code)
            valid = mask & np.isfinite(slope) & (primary == code)
            if not valid.any():
                raise RuntimeError(f"SL has no valid source cells in district {code}")
            tree = cKDTree(np.column_stack((rows[valid], cols[valid])))
            _, nearest = tree.query(np.column_stack((rows[missing], cols[missing])), k=1)
            slope[missing] = slope[valid][nearest]
    if not np.isfinite(slope[mask]).all() or not np.isfinite(rdls[mask]).all():
        raise RuntimeError("SL/RDLS remain incomplete after audited within-district nearest fill")

    gdp = _reproject_continuous(gdp_path, static)
    gdp[~mask] = np.nan
    gdp_imputed = mask & ~np.isfinite(gdp)
    rows, cols = np.indices(mask.shape)
    if gdp_imputed.any():
        for code in np.unique(primary[gdp_imputed]):
            missing = gdp_imputed & (primary == code)
            valid = mask & np.isfinite(gdp) & (primary == code)
            if not valid.any():
                raise RuntimeError(f"GDP raster has no valid source cells in district {code}")
            tree = cKDTree(np.column_stack((rows[valid], cols[valid])))
            _, nearest = tree.query(np.column_stack((rows[missing], cols[missing])), k=1)
            gdp[missing] = gdp[valid][nearest]

    with xr.open_dataset(fvc_path) as source:
        fvc_source = source.load()
    with xr.open_dataset(building_path) as source:
        building_source = source.load()
    for name, source in (("FVC", fvc_source), ("ASSET", building_source)):
        if source["lat"].shape != static["lat"].shape:
            raise RuntimeError(f"{name} grid shape does not match static D03")
        if not np.allclose(source["lat"], static["lat"], atol=2e-5) or not np.allclose(
            source["lon"], static["lon"], atol=2e-5
        ):
            raise RuntimeError(f"{name} D03 latitude/longitude mismatch")
    fvc = fvc_source["fvc"].values.astype("float32")
    asset = building_source["building_volume_density_2025_m3_per_km2"].values.astype("float32")
    fvc_imputed = mask & ~np.isfinite(fvc)
    if fvc_imputed.any():
        for code in np.unique(primary[fvc_imputed]):
            missing = fvc_imputed & (primary == code)
            valid = mask & np.isfinite(fvc) & (primary == code)
            if not valid.any():
                raise RuntimeError(f"FVC has no >=3-quarter valid cells in district {code}")
            tree = cKDTree(np.column_stack((rows[valid], cols[valid])))
            _, nearest = tree.query(np.column_stack((rows[missing], cols[missing])), k=1)
            fvc[missing] = fvc[valid][nearest]
    if not np.isfinite(fvc[mask]).all():
        raise RuntimeError("FVC remains incomplete after audited within-district nearest fill")
    if not np.isfinite(asset[mask]).all():
        raise RuntimeError("Building-height asset proxy has invalid cells in the fixed Shanghai analysis mask")

    static["slope_1km_degree"] = (("south_north", "west_east"), slope)
    static["slope_1km_imputed"] = (("south_north", "west_east"), slope_imputed.astype("int8"))
    static["rdls_1km_index"] = (("south_north", "west_east"), rdls)
    static["fvc_sentinel2_2024_all_scenes"] = (("south_north", "west_east"), fvc)
    static["fvc_sentinel2_2024_imputed"] = (("south_north", "west_east"), fvc_imputed.astype("int8"))
    static["gdp_2020_grid"] = (("south_north", "west_east"), gdp.astype("float32"))
    static["gdp_2020_grid_imputed"] = (("south_north", "west_east"), gdp_imputed.astype("int8"))
    static["building_volume_density_2025_m3_per_km2"] = (
        ("south_north", "west_east"), asset
    )
    static["slope_1km_degree"].attrs.update(
        abbreviation="SL", units="degree", source=str(slope_path), resampling="bilinear",
        nodata_fill="nearest valid D03 cell within the same primary district",
    )
    static["slope_1km_imputed"].attrs.update(
        flag_values="0,1", flag_meanings="source_value within_district_nearest_fill"
    )
    static["rdls_1km_index"].attrs.update(
        abbreviation="RDLS",
        units="1",
        source=str(rdls_path),
        formula="[Max(H)-Min(H)]*[1-P(A)/A]/500",
        note="Uploaded RDLS used directly; not a simple elevation-range field",
        resampling="bilinear",
    )
    static["fvc_sentinel2_2024_all_scenes"].attrs.update(
        abbreviation="FVC", units="1", source=str(fvc_path),
        method=fvc_source.attrs.get("method", "see FVC source NetCDF"),
        note="Sentinel-2 NDVI-inverted annual FVC estimate; not measured FVC",
    )
    static["fvc_sentinel2_2024_imputed"].attrs.update(
        flag_values="0,1",
        flag_meanings="at_least_three_valid_quarters within_district_nearest_fill",
        imputed_cell_count=int(fvc_imputed.sum()),
    )
    static["gdp_2020_grid"].attrs.update(
        abbreviation="GDP",
        units="10,000 RMB km-2",
        source=str(gdp_path),
        method="local Shanghai-city 2020 GDP raster reprojected to D03 with bilinear resampling",
    )
    static["gdp_2020_grid_imputed"].attrs.update(
        flag_values="0,1", flag_meanings="source_value within_district_nearest_fill"
    )
    static["building_volume_density_2025_m3_per_km2"].attrs.update(
        abbreviation="ASSET", units="m3 km-2", source=str(building_path),
        method="building footprint area times supplied Height, aggregated to D03",
        note="physical building-volume exposure proxy; not monetary asset value",
    )
    static.attrs.update(
        analysis_status=config.get("status", "MULTI_SCENARIO_EQUAL_WEIGHT"),
        weighting_method="equal within H/E/V/A; AHP and EW disabled",
        fvc_method="all qualified Sentinel-2 L2A scenes, SCL mask, quarterly median, annual median, linear FVC",
        gdp_method="local 2020 Shanghai 1 km GDP raster; spatially varying; unit 10,000 RMB km-2",
        asset_method="local 2025 building footprint-height volume density; replaces OSM building proxy",
        terrain_method="uploaded 1 km SL and RDLS reprojected to D03 with bilinear resampling",
        terrain_direction_note="SL and RDLS positive per frame.pdf Table 2; paper body has conflicting negative text",
        created_utc=datetime.now(timezone.utc).isoformat(),
    )
    # The inherited static product is stored north-to-south, while native WRF
    # D03 arrays are south-to-north.  Flip every 2-D field without interpolation
    # so the analysis NetCDF has exact WRF row order.  The district-weight
    # grid_index is remapped by compute_analysis using the recorded contract.
    static = static.isel(south_north=slice(None, None, -1))
    static.attrs.update(
        grid_orientation="native WRF D03 south-to-north row order",
        district_weight_grid_index_transform="flip_south_north_from_source_weights",
    )
    _write_dataset(static, output)
    static_dir = output.parent
    pd.DataFrame(
        [{
            "source": str(gdp_path),
            "source_sha256": _sha256(gdp_path),
            "valid_analysis_cells": int(np.isfinite(gdp[mask]).sum()),
            "source_nodata_cells_filled_within_district": int(gdp_imputed.sum()),
            "minimum": float(np.nanmin(gdp[mask])),
            "maximum": float(np.nanmax(gdp[mask])),
            "mean": float(np.nanmean(gdp[mask])),
            "unit": "10,000 RMB km-2",
            "unit_qc": "consistent with the published China 1 km GDP-grid convention and Shanghai city-total magnitude",
        }]
    ).to_csv(static_dir / "gdp_2020_raster_qc.csv", index=False)
    terrain_qc = pd.DataFrame(
        [
            {
                "abbr": "SL",
                "source": str(slope_path),
                "sha256_w001001_adf": _sha256(slope_path / "w001001.adf"),
                "valid_cells": int(np.isfinite(slope[mask]).sum()),
                "source_nodata_cells_filled": int(slope_imputed.sum()),
                "minimum": float(np.nanmin(slope[mask])),
                "maximum": float(np.nanmax(slope[mask])),
                "mean": float(np.nanmean(slope[mask])),
                "unit": "degree",
            },
            {
                "abbr": "RDLS",
                "source": str(rdls_path),
                "sha256_w001001_adf": _sha256(rdls_path / "w001001.adf"),
                "valid_cells": int(np.isfinite(rdls[mask]).sum()),
                "source_nodata_cells_filled": 0,
                "minimum": float(np.nanmin(rdls[mask])),
                "maximum": float(np.nanmax(rdls[mask])),
                "mean": float(np.nanmean(rdls[mask])),
                "unit": "dimensionless index",
            },
        ]
    )
    terrain_qc.to_csv(static_dir / "terrain_1km_qc.csv", index=False)
    # GeoTIFF export is intentionally kept out of this mixed NetCDF/GDAL
    # process.  This local environment can abort during GDAL driver teardown;
    # the audited NetCDF is the canonical analysis input.
    return output


def extract_hazard(scenario_id: str, scenario: dict, config: dict, overwrite: bool = False) -> Path:
    output = Path(config["output_root"]) / "hazard" / scenario_id / "hazard_indicators.nc"
    if output.exists() and not overwrite:
        return output
    files = sorted(Path(scenario["wrfout_dir"]).glob("wrfout_d03_*"))
    if not files:
        raise FileNotFoundError(f"No D03 wrfout files in {scenario['wrfout_dir']}")

    expected_start = datetime.fromisoformat(str(config["common_window_utc"][0]))
    expected_end = datetime.fromisoformat(str(config["common_window_utc"][1]))
    threshold = config["thresholds"]
    times: list[datetime] = []
    lat = lon = None
    wmax = wdur = r1max = r3max = rtotal = rdur = None
    previous_time = None
    previous_cumulative = None
    rolling_1h: deque[tuple[datetime, np.ndarray]] = deque()
    rolling_3h: deque[tuple[datetime, np.ndarray]] = deque()
    sum_1h = sum_3h = None
    reset_times = 0
    reset_cells = 0
    small_negative_cells = 0
    intervals: list[float] = []

    for file_index, path in enumerate(files):
        with Dataset(path) as source:
            current_time = _wrf_time(source.variables["Times"])
            u10 = np.asarray(source.variables["U10"][0], dtype="float32")
            v10 = np.asarray(source.variables["V10"][0], dtype="float32")
            cumulative = (
                np.asarray(source.variables["RAINC"][0], dtype="float32")
                + np.asarray(source.variables["RAINNC"][0], dtype="float32")
            )
            if file_index == 0:
                lat = np.asarray(source.variables["XLAT"][0], dtype="float32")
                lon = np.asarray(source.variables["XLONG"][0], dtype="float32")
                shape = u10.shape
                wmax = np.zeros(shape, dtype="float32")
                wdur = np.zeros(shape, dtype="float32")
                r1max = np.zeros(shape, dtype="float32")
                r3max = np.zeros(shape, dtype="float32")
                rtotal = np.zeros(shape, dtype="float32")
                rdur = np.zeros(shape, dtype="float32")
                sum_1h = np.zeros(shape, dtype="float32")
                sum_3h = np.zeros(shape, dtype="float32")
            elif u10.shape != wmax.shape:
                raise RuntimeError(f"D03 grid shape changed at {path}")

        if times and current_time <= times[-1]:
            raise RuntimeError(f"Duplicate or unsorted WRF time at {path}: {current_time}")
        times.append(current_time)
        speed = np.hypot(u10, v10)
        np.maximum(wmax, speed, out=wmax)
        if previous_time is None:
            increment = np.zeros_like(cumulative)
        else:
            dt_h = (current_time - previous_time).total_seconds() / 3600.0
            if dt_h <= 0:
                raise RuntimeError("Non-positive WRF output interval")
            intervals.append(dt_h)
            wdur += (speed >= float(threshold["strong_wind_ms"])) * dt_h
            delta = cumulative - previous_cumulative
            reset = delta < -float(threshold["precipitation_negative_tolerance_mm"])
            small_negative = (delta < 0) & ~reset
            if reset.any():
                reset_times += 1
                reset_cells += int(reset.sum())
            small_negative_cells += int(small_negative.sum())
            increment = np.where(reset, cumulative, np.where(small_negative, 0.0, delta)).astype("float32")
            rtotal += increment
            rate = increment / dt_h
            rdur += (rate >= float(threshold["heavy_rain_rate_mm_h"])) * dt_h

        rolling_1h.append((current_time, increment))
        rolling_3h.append((current_time, increment))
        sum_1h += increment
        sum_3h += increment
        cutoff_1h = current_time - timedelta(hours=1)
        cutoff_3h = current_time - timedelta(hours=3)
        while rolling_1h and rolling_1h[0][0] <= cutoff_1h:
            _, old = rolling_1h.popleft()
            sum_1h -= old
        while rolling_3h and rolling_3h[0][0] <= cutoff_3h:
            _, old = rolling_3h.popleft()
            sum_3h -= old
        np.maximum(r1max, sum_1h, out=r1max)
        np.maximum(r3max, sum_3h, out=r3max)
        previous_time = current_time
        previous_cumulative = cumulative

    if times[0] != expected_start or times[-1] != expected_end:
        raise RuntimeError(f"Incomplete common window for {scenario_id}: {times[0]} to {times[-1]}")
    if len(set(times)) != len(times):
        raise RuntimeError(f"Duplicate times in {scenario_id}")
    expected_count = int((expected_end - expected_start).total_seconds() / 1800) + 1
    if len(times) != expected_count:
        raise RuntimeError(f"Expected {expected_count} half-hour outputs, found {len(times)} for {scenario_id}")

    dataset = xr.Dataset(
        data_vars={
            "lat": (("south_north", "west_east"), lat),
            "lon": (("south_north", "west_east"), lon),
            "wind_max_ms": (("south_north", "west_east"), wmax),
            "strong_wind_duration_h": (("south_north", "west_east"), wdur),
            "rain_max_1h_mm": (("south_north", "west_east"), r1max),
            "rain_max_3h_mm": (("south_north", "west_east"), r3max),
            "rain_total_mm": (("south_north", "west_east"), rtotal),
            "heavy_rain_duration_h": (("south_north", "west_east"), rdur),
        },
        attrs={
            "scenario_id": scenario_id,
            "scenario_label_cn": scenario["label_cn"],
            "source_dir": scenario["wrfout_dir"],
            "analysis_start_utc": times[0].isoformat(),
            "analysis_end_utc": times[-1].isoformat(),
            "analysis_start_asia_shanghai": (times[0] + timedelta(hours=8)).isoformat(),
            "analysis_end_asia_shanghai": (times[-1] + timedelta(hours=8)).isoformat(),
            "file_count": len(files),
            "output_interval_hours": json.dumps(sorted(set(intervals))),
            "rain_reset_time_count": reset_times,
            "rain_reset_cell_count": reset_cells,
            "small_negative_increment_cell_count": small_negative_cells,
            "strong_wind_threshold_ms": float(threshold["strong_wind_ms"]),
            "heavy_rain_rate_threshold_mm_h": float(threshold["heavy_rain_rate_mm_h"]),
            "interpretation": "representative FDDA path-intensity-structure joint scenario",
        },
    )
    units = {
        "wind_max_ms": "m s-1",
        "strong_wind_duration_h": "h",
        "rain_max_1h_mm": "mm",
        "rain_max_3h_mm": "mm",
        "rain_total_mm": "mm",
        "heavy_rain_duration_h": "h",
    }
    for variable, unit in units.items():
        dataset[variable].attrs["units"] = unit
    _write_dataset(dataset, output)
    summary = []
    for variable in units:
        values = dataset[variable].values
        summary.append(
            {
                "scenario_id": scenario_id,
                "variable": variable,
                "minimum_full_d03": float(np.nanmin(values)),
                "maximum_full_d03": float(np.nanmax(values)),
                "mean_full_d03": float(np.nanmean(values)),
            }
        )
    pd.DataFrame(summary).to_csv(output.with_name("hazard_summary.csv"), index=False)
    output.with_name("hazard_qc.json").write_text(
        json.dumps(dict(dataset.attrs), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return output


def _equal_weight_rows(config: dict) -> pd.DataFrame:
    rows = []
    for dimension, indicators in config["indicators"].items():
        weight = 1.0 / len(indicators)
        for indicator in indicators:
            rows.append(
                {
                    "dimension": dimension,
                    "abbr": indicator["abbr"],
                    "variable": indicator["variable"],
                    "name_cn": indicator["name_cn"],
                    "direction": indicator["direction"],
                    "unit": indicator["unit"],
                    "weight": weight,
                    "weight_method": "EQUAL_WITHIN_DIMENSION",
                    "AHP_used": False,
                    "EW_used": False,
                }
            )
    return pd.DataFrame(rows)


def _rank(frame: pd.DataFrame, group_columns: list[str], value_column: str = "value") -> pd.Series:
    return frame.groupby(group_columns, group_keys=False)[value_column].transform(
        lambda values: rankdata(-values.to_numpy(dtype=float), method="average")
    )


def _district_value(values: np.ndarray, group: pd.DataFrame, field: str = "district_weight") -> float:
    idx = group["grid_index"].to_numpy(dtype="int64")
    weights = group[field].to_numpy(dtype=float)
    data = values.ravel()[idx]
    valid = np.isfinite(data) & np.isfinite(weights) & (weights > 0)
    if not valid.any():
        return float("nan")
    if field == "district_weight":
        weights = weights[valid] / weights[valid].sum()
        return float(np.sum(weights * data[valid]))
    return float(np.sum(weights[valid] * data[valid]))


def _spatial_dominance_tables(
    config: dict,
    scenario_products: dict,
    static: xr.Dataset,
    normalized: dict,
    dimension_indicators: dict[str, list[str]],
    dimension_weights: dict[str, np.ndarray],
    district_groups: dict[int, pd.DataFrame],
    name_lookup: dict[int, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Explain within-district risk heterogeneity using all-subsets dominance.

    The top level decomposes area-weighted R-squared of log(FRI_HEVA_raw)
    across log(FHI), log(FEI), log(FVI), and log(FAI). This is exact for the
    positive multiplicative HEVA model. The second level decomposes each
    dimension index across its normalized sub-indicators, then preserves the
    top-level total through hierarchical allocation psi(D,j)=phi(D)*q(D,j).
    """
    dimension_rows: list[dict] = []
    subindicator_rows: list[dict] = []
    for scenario_id, products in scenario_products.items():
        for adcode, group in district_groups.items():
            idx = group["grid_index"].to_numpy(dtype="int64")
            area = group["intersection_area_m2"].to_numpy(dtype=float)
            all_sub_arrays: dict[str, dict[str, np.ndarray]] = {}
            factors: dict[str, np.ndarray] = {}
            for dimension, abbreviations in dimension_indicators.items():
                all_sub_arrays[dimension] = {}
                arrays = []
                for abbr in abbreviations:
                    source = normalized["dynamic"].get(abbr, {}).get(scenario_id)
                    if source is None:
                        source = normalized["static"][abbr]
                    values = np.asarray(source).ravel()[idx].astype(float)
                    all_sub_arrays[dimension][abbr] = values
                    arrays.append(values)
                factors[dimension] = np.tensordot(
                    dimension_weights[dimension], np.stack(arrays, axis=0), axes=(0, 0)
                )
            risk = factors["H"] * factors["E"] * factors["V"] / np.maximum(
                factors["A"], float(config["thresholds"]["fai_epsilon"])
            )
            positive = np.isfinite(risk) & (risk > 0) & np.isfinite(area) & (area > 0)
            for values in factors.values():
                positive &= np.isfinite(values) & (values > 0)
            positive_coverage = float(area[positive].sum() / area[np.isfinite(area) & (area > 0)].sum())
            top = dominance_shapley_r2(
                np.log(risk[positive]),
                {name: np.log(values[positive]) for name, values in factors.items()},
                area[positive],
            )
            top_share = top["shares"]
            for dimension, values in factors.items():
                rho = weighted_spearman(values, risk, area)
                dimension_rows.append(
                    {
                        "scenario_id": scenario_id,
                        "scenario_label_cn": config["scenarios"][scenario_id]["label_cn"],
                        "adcode": adcode,
                        "district_name": name_lookup[adcode],
                        "dimension": dimension,
                        "spatial_explanation_share": top_share[dimension],
                        "shapley_r2_raw": top["raw_shapley_r2"][dimension],
                        "direction_spearman_rho": rho,
                        "direction": "positive" if rho > 0 else "negative" if rho < 0 else "neutral",
                        "full_model_r2": top["full_r2"],
                        "positive_area_coverage": positive_coverage,
                        "sample_count": top["sample_count"],
                        "target": "log(FRI_HEVA_raw)",
                        "method": "AREA_WEIGHTED_ALL_SUBSETS_LMG_SHAPLEY_R2",
                        "district_overlap_adjustment": "all raster indicators sampled on polygon-grid intersection pieces",
                    }
                )

            for dimension, abbreviations in dimension_indicators.items():
                dimension_target = factors[dimension]
                sub_arrays = all_sub_arrays[dimension]
                internal = dominance_shapley_r2(dimension_target, sub_arrays, area)
                for abbr in abbreviations:
                    q = internal["shares"][abbr]
                    phi = top_share[dimension]
                    hierarchical = float(phi * q) if np.isfinite(phi) and np.isfinite(q) else 0.0
                    rho = weighted_spearman(sub_arrays[abbr], risk, area)
                    subindicator_rows.append(
                        {
                            "scenario_id": scenario_id,
                            "scenario_label_cn": config["scenarios"][scenario_id]["label_cn"],
                            "adcode": adcode,
                            "district_name": name_lookup[adcode],
                            "dimension": dimension,
                            "abbr": abbr,
                            "equal_weight": float(dimension_weights[dimension][abbreviations.index(abbr)]),
                            "dimension_spatial_explanation_share": phi,
                            "within_dimension_shapley_share": q,
                            "hierarchical_risk_explanation_share": hierarchical,
                            "direction_spearman_rho": rho,
                            "direction": "positive" if rho > 0 else "negative" if rho < 0 else "neutral",
                            "dimension_full_model_r2": internal["full_r2"],
                            "dimension_spatially_informative": internal["informative"],
                            "sample_count": internal["sample_count"],
                            "method": "HIERARCHICAL_AREA_WEIGHTED_LMG_SHAPLEY_R2",
                            "district_overlap_adjustment": "all raster indicators sampled on polygon-grid intersection pieces",
                        }
                    )
    return pd.DataFrame(dimension_rows), pd.DataFrame(subindicator_rows)


def compute_analysis(config: dict, static_path: Path, hazard_paths: dict[str, Path], overwrite: bool = False) -> dict:
    root = Path(config["output_root"])
    tables = root / "tables"
    heva_root = root / "heva"
    figures = root / "figures"
    report_dir = root / "report"
    for directory in (tables, heva_root, figures, report_dir):
        directory.mkdir(parents=True, exist_ok=True)
    final_gate = report_dir / "analysis_complete.json"
    if final_gate.exists() and not overwrite:
        return json.loads(final_gate.read_text(encoding="utf-8"))

    with xr.open_dataset(static_path) as source:
        static = source.load()
    mask = static["analysis_mask"].values.astype(bool)
    hazards = {}
    for scenario_id, path in hazard_paths.items():
        with xr.open_dataset(path) as source:
            hazards[scenario_id] = source.load()
        if hazards[scenario_id]["lat"].shape != static["lat"].shape:
            raise RuntimeError(f"Grid shape mismatch for {scenario_id}")
        if not np.allclose(hazards[scenario_id]["lat"], static["lat"], atol=2e-5):
            raise RuntimeError(f"Latitude grid mismatch for {scenario_id}")
        if not np.allclose(hazards[scenario_id]["lon"], static["lon"], atol=2e-5):
            raise RuntimeError(f"Longitude grid mismatch for {scenario_id}")

    weights_table = _equal_weight_rows(config)
    weights_table.to_csv(tables / "equal_weights.csv", index=False)
    registry_rows = []
    for dimension, indicators in config["indicators"].items():
        registry_rows.extend({"dimension": dimension, **indicator} for indicator in indicators)
    pd.DataFrame(registry_rows).to_csv(tables / "indicator_registry.csv", index=False)

    normalized: dict[str, dict[str, np.ndarray] | dict[str, dict[str, np.ndarray]]] = {
        "static": {}, "dynamic": {}
    }
    normalization_rows = []
    for dimension, indicators in config["indicators"].items():
        for indicator in indicators:
            abbr, variable, direction = indicator["abbr"], indicator["variable"], indicator["direction"]
            if dimension == "H" and variable in next(iter(hazards.values())).data_vars:
                pool = np.concatenate([hazards[s][variable].values[mask] for s in config["scenarios"]])
                params = fit_minmax(pool, direction)
                if not params.informative:
                    raise RuntimeError(f"Non-informative pooled dynamic indicator {abbr}")
                normalized["dynamic"][abbr] = {
                    s: apply_minmax(hazards[s][variable].values, params).astype("float32")
                    for s in config["scenarios"]
                }
                scope = f"{len(config['scenarios'])}_SCENARIOS_POOLED_VALID_SHANGHAI_CELLS"
            else:
                values = static[variable].values
                params = fit_minmax(values, direction, mask=mask)
                if not params.informative:
                    raise RuntimeError(f"Non-informative static indicator {abbr}")
                normalized["static"][abbr] = apply_minmax(values, params).astype("float32")
                scope = "STATIC_SHANGHAI_VALID_CELLS_ONCE"
            normalization_rows.append(
                {
                    "dimension": dimension,
                    "abbr": abbr,
                    "variable": variable,
                    "direction": direction,
                    "minimum": params.minimum,
                    "maximum": params.maximum,
                    "scope": scope,
                }
            )
    pd.DataFrame(normalization_rows).to_csv(tables / "normalization_parameters.csv", index=False)

    dimension_indicators = {d: [item["abbr"] for item in items] for d, items in config["indicators"].items()}
    dimension_weights = {d: np.full(len(items), 1.0 / len(items)) for d, items in dimension_indicators.items()}

    static_indices = {}
    for dimension in ("E", "V", "A"):
        arrays = np.stack([normalized["static"][abbr] for abbr in dimension_indicators[dimension]], axis=0)
        static_indices[dimension] = np.tensordot(dimension_weights[dimension], arrays, axes=(0, 0)).astype("float32")
        static_indices[dimension][~mask] = np.nan

    scenario_products = {}
    epsilon = float(config["thresholds"]["fai_epsilon"])
    for scenario_id in config["scenarios"]:
        h_arrays = []
        for abbr in dimension_indicators["H"]:
            if abbr in normalized["dynamic"]:
                h_arrays.append(normalized["dynamic"][abbr][scenario_id])
            else:
                h_arrays.append(normalized["static"][abbr])
        h_stack = np.stack(h_arrays, axis=0)
        fhi = np.tensordot(dimension_weights["H"], h_stack, axes=(0, 0)).astype("float32")
        fhi[~mask] = np.nan
        raw = compute_raw_risks(fhi, static_indices["E"], static_indices["V"], static_indices["A"], epsilon)
        scenario_products[scenario_id] = {
            "FHI": fhi,
            "FEI": static_indices["E"],
            "FVI": static_indices["V"],
            "FAI": static_indices["A"],
            **{name: np.asarray(value, dtype="float32") for name, value in raw.items() if name != "epsilon_affected"},
            "epsilon_affected": np.asarray(raw["epsilon_affected"], dtype=bool),
        }

    risk_norm_rows = []
    for risk in ("FRI_HE_raw", "FRI_HEV_raw", "FRI_HEVA_raw"):
        pool = np.concatenate([scenario_products[s][risk][mask] for s in config["scenarios"]])
        params = fit_minmax(pool, "positive")
        if not params.informative:
            raise RuntimeError(f"Non-informative pooled risk product {risk}")
        norm_name = risk.replace("_raw", "_norm")
        for scenario_id in config["scenarios"]:
            values = apply_minmax(scenario_products[scenario_id][risk], params).astype("float32")
            values[~mask] = np.nan
            scenario_products[scenario_id][norm_name] = values
        risk_norm_rows.append(
            {"dimension": "RISK", "abbr": norm_name, "variable": risk, "direction": "positive", "minimum": params.minimum, "maximum": params.maximum, "scope": f"{len(config['scenarios'])}_SCENARIOS_POOLED_VALID_SHANGHAI_CELLS"}
        )
    norm_frame = pd.read_csv(tables / "normalization_parameters.csv")
    pd.concat([norm_frame, pd.DataFrame(risk_norm_rows)], ignore_index=True).to_csv(
        tables / "normalization_parameters.csv", index=False
    )

    for scenario_id, products in scenario_products.items():
        data_vars = {
            "lat": static["lat"], "lon": static["lon"], "analysis_mask": static["analysis_mask"]
        }
        for name, values in products.items():
            if name == "epsilon_affected":
                data_vars[name] = (("south_north", "west_east"), values.astype("int8"))
            else:
                data_vars[name] = (("south_north", "west_east"), values)
        risk_norm = products["FRI_HEVA_norm"]
        risk_class = np.full(mask.shape, -1, dtype="int8")
        risk_class[mask] = np.minimum((risk_norm[mask] * 5).astype("int8"), 4)
        data_vars["FRI_HEVA_class"] = (("south_north", "west_east"), risk_class)
        ds = xr.Dataset(
            data_vars=data_vars,
            attrs={
                "scenario_id": scenario_id,
                "scenario_label_cn": config["scenarios"][scenario_id]["label_cn"],
                "weighting": "equal within each H/E/V/A dimension; no AHP or EW",
                "normalization": f"fixed pooled {len(config['scenarios'])}-scenario min-max for dynamic H and risk; fixed one-time min-max for static E/V/A",
                "interpretation": "joint FDDA path-intensity-structure scenario response",
            },
        )
        ds["FRI_HEVA_class"].attrs.update(
            long_name="five-level FRI_HEVA class using fixed pooled normalization",
            flag_values=np.asarray([0, 1, 2, 3, 4], dtype="int8"),
            flag_meanings="very_low low medium high very_high",
            class_intervals="[0,0.2);[0.2,0.4);[0.4,0.6);[0.6,0.8);[0.8,1.0]",
        )
        _write_dataset(ds, heva_root / scenario_id / "heva_indices.nc")

    district_weights = pd.read_parquet(config["inputs"]["district_weights"])
    if static.attrs.get("district_weight_grid_index_transform") == "flip_south_north_from_source_weights":
        width = static.sizes["west_east"]
        height = static.sizes["south_north"]
        old_index = district_weights["grid_index"].to_numpy(dtype="int64")
        old_row, column = divmod(old_index, width)
        district_weights = district_weights.copy()
        district_weights["grid_index"] = (height - 1 - old_row) * width + column
    boundaries = gpd.read_file(config["inputs"]["district_boundaries"])
    name_lookup = {int(row.adcode): row["name"] for _, row in boundaries.iterrows()}
    district_groups = {int(code): frame for code, frame in district_weights.groupby("adcode")}
    metrics = ["FHI", "FEI", "FVI", "FAI", "FRI_HE_raw", "FRI_HEV_raw", "FRI_HEVA_raw", "FRI_HE_norm", "FRI_HEV_norm", "FRI_HEVA_norm"]
    risk_rows = []
    factor_rows = []
    sub_rows = []
    for scenario_id, products in scenario_products.items():
        for adcode, group in district_groups.items():
            district_name = name_lookup[adcode]
            for metric in metrics:
                risk_rows.append(
                    {
                        "scenario_id": scenario_id,
                        "scenario_label_cn": config["scenarios"][scenario_id]["label_cn"],
                        "adcode": adcode,
                        "district_name": district_name,
                        "metric": metric,
                        "value": _district_value(products[metric], group),
                        "total_burden_m2": _district_value(products[metric], group, "intersection_area_m2"),
                    }
                )
            high_area = group.loc[
                products["FRI_HEVA_norm"].ravel()[group["grid_index"].to_numpy(dtype="int64")] >= 0.5,
                "intersection_area_m2",
            ].sum()
            risk_rows.append(
                {
                    "scenario_id": scenario_id,
                    "scenario_label_cn": config["scenarios"][scenario_id]["label_cn"],
                    "adcode": adcode,
                    "district_name": district_name,
                    "metric": "FRI_HEVA_high_very_high_area_fraction",
                    "value": float(high_area / group["intersection_area_m2"].sum()),
                    "total_burden_m2": float(high_area),
                }
            )
            idx = group["grid_index"].to_numpy(dtype="int64")
            omega = group["district_weight"].to_numpy(dtype=float)
            factors = effective_factors(
                products["FHI"].ravel()[idx], products["FEI"].ravel()[idx],
                products["FVI"].ravel()[idx], products["FAI"].ravel()[idx], omega, epsilon,
            )
            factor_rows.append(
                {"scenario_id": scenario_id, "adcode": adcode, "district_name": district_name, **factors}
            )

            for dimension, abbreviations in dimension_indicators.items():
                direct_values = []
                conditional_values = []
                for abbr in abbreviations:
                    array = normalized["dynamic"][abbr][scenario_id] if abbr in normalized["dynamic"] else normalized["static"][abbr]
                    direct = _district_value(array, group)
                    data = array.ravel()[idx]
                    h = products["FHI"].ravel()[idx]
                    e = products["FEI"].ravel()[idx]
                    v = products["FVI"].ravel()[idx]
                    if dimension == "H":
                        conditional = direct
                    elif dimension == "E":
                        conditional = float(np.sum(omega * h * data) / np.sum(omega * h))
                    elif dimension == "V":
                        conditional = float(np.sum(omega * h * e * data) / np.sum(omega * h * e))
                    else:
                        conditional = float(np.sum(omega * h * e * v * data) / np.sum(omega * h * e * v))
                    direct_values.append(direct)
                    conditional_values.append(conditional)
                direct_contributions = dimension_weights[dimension] * np.asarray(direct_values)
                direct_shares = (
                    direct_contributions / direct_contributions.sum()
                    if direct_contributions.sum() > 0 else np.zeros_like(direct_contributions)
                )
                conditional_contributions = dimension_weights[dimension] * np.asarray(conditional_values)
                conditional_shares = (
                    conditional_contributions / conditional_contributions.sum()
                    if conditional_contributions.sum() > 0 else np.zeros_like(conditional_contributions)
                )
                for position, abbr in enumerate(abbreviations):
                    sub_rows.append(
                        {
                            "scenario_id": scenario_id,
                            "adcode": adcode,
                            "district_name": district_name,
                            "dimension": dimension,
                            "abbr": abbr,
                            "district_static_or_direct_value": direct_values[position],
                            "scenario_conditional_value": conditional_values[position],
                            "equal_weight": dimension_weights[dimension][position],
                            "weighted_direct_index_contribution": direct_contributions[position],
                            "share_within_dimension": direct_shares[position],
                            "weighted_conditional_contribution": conditional_contributions[position],
                            "conditional_share_within_dimension": conditional_shares[position],
                            "note": "share_within_dimension is the equal-weight index composition requested by the user; spatial Shapley explanation is stored separately",
                        }
                    )

    risk_frame = pd.DataFrame(risk_rows)
    risk_frame["rank"] = _rank(risk_frame, ["scenario_id", "metric"])
    baseline_ranks = risk_frame[risk_frame["scenario_id"] == config["baseline"]][["adcode", "metric", "rank"]].rename(columns={"rank": "baseline_rank"})
    risk_frame = risk_frame.merge(baseline_ranks, on=["adcode", "metric"], how="left")
    risk_frame["rank_change_vs_baseline"] = risk_frame["baseline_rank"] - risk_frame["rank"]
    risk_frame.to_csv(tables / "district_risk_ranks.csv", index=False)

    factors_frame = pd.DataFrame(factor_rows)
    if factors_frame["identity_relative_error"].max() >= 1e-8:
        raise RuntimeError("Effective-factor multiplicative identity failed")
    for metric in ("H", "E_eff", "V_eff", "Adef_eff", "R_raw_mean"):
        factors_frame[f"{metric}_rank"] = factors_frame.groupby("scenario_id")[metric].transform(
            lambda values: rankdata(-values.to_numpy(dtype=float), method="average")
        )
    factors_frame.to_csv(tables / "district_effective_factors.csv", index=False)

    conditional_factor_labels = {
        "H": "H",
        "E_eff": "E_eff",
        "V_eff": "V_eff",
        "Adef_eff": "Adef_eff",
    }
    conditional_factor_frame = factors_frame.melt(
        id_vars=["scenario_id", "adcode", "district_name"],
        value_vars=list(conditional_factor_labels),
        var_name="factor_source_column",
        value_name="conditional_value",
    )
    conditional_factor_frame["conditional_factor"] = conditional_factor_frame["factor_source_column"].map(
        conditional_factor_labels
    )
    baseline_conditional_factor = conditional_factor_frame[
        conditional_factor_frame["scenario_id"] == config["baseline"]
    ][["adcode", "conditional_factor", "conditional_value"]].rename(
        columns={"conditional_value": "baseline_conditional_value"}
    )
    conditional_factor_frame = conditional_factor_frame.merge(
        baseline_conditional_factor, on=["adcode", "conditional_factor"], validate="many_to_one"
    )
    conditional_factor_frame["change_vs_baseline"] = (
        conditional_factor_frame["conditional_value"]
        - conditional_factor_frame["baseline_conditional_value"]
    )
    conditional_factor_frame["pct_change_vs_baseline"] = np.where(
        np.abs(conditional_factor_frame["baseline_conditional_value"]) > 1e-12,
        100.0 * conditional_factor_frame["change_vs_baseline"]
        / conditional_factor_frame["baseline_conditional_value"],
        np.nan,
    )
    conditional_factor_frame["interpretation"] = (
        "event-footprint-conditioned spatial coupling result; not a change in static E/V/A attributes"
    )
    conditional_factor_frame.to_csv(tables / "district_conditional_heva_indices.csv", index=False)

    sub_frame = pd.DataFrame(sub_rows)
    sub_frame["conditional_rank"] = _rank(sub_frame, ["scenario_id", "dimension", "abbr"], "scenario_conditional_value")
    sub_frame.to_csv(tables / "district_subindicator_contributions.csv", index=False)

    conditional_sub_frame = sub_frame.copy()
    conditional_sub_frame["conditional_value"] = np.where(
        conditional_sub_frame["dimension"] == "A",
        1.0 - conditional_sub_frame["scenario_conditional_value"],
        conditional_sub_frame["scenario_conditional_value"],
    )
    conditional_sub_frame["conditional_indicator"] = np.where(
        conditional_sub_frame["dimension"] == "A",
        conditional_sub_frame["abbr"] + "_def_eff",
        np.where(
            conditional_sub_frame["dimension"] == "H",
            conditional_sub_frame["abbr"],
            conditional_sub_frame["abbr"] + "_eff",
        ),
    )
    baseline_conditional_sub = conditional_sub_frame[
        conditional_sub_frame["scenario_id"] == config["baseline"]
    ][["adcode", "dimension", "abbr", "conditional_value"]].rename(
        columns={"conditional_value": "baseline_conditional_value"}
    )
    conditional_sub_frame = conditional_sub_frame.merge(
        baseline_conditional_sub, on=["adcode", "dimension", "abbr"], validate="many_to_one"
    )
    conditional_sub_frame["change_vs_baseline"] = (
        conditional_sub_frame["conditional_value"]
        - conditional_sub_frame["baseline_conditional_value"]
    )
    conditional_sub_frame["pct_change_vs_baseline"] = np.where(
        np.abs(conditional_sub_frame["baseline_conditional_value"]) > 1e-12,
        100.0 * conditional_sub_frame["change_vs_baseline"]
        / conditional_sub_frame["baseline_conditional_value"],
        np.nan,
    )
    conditional_sub_frame["interpretation"] = (
        "event-footprint-conditioned spatial coupling result; E/V/A source layers remain static"
    )
    conditional_sub_frame.to_csv(tables / "district_conditional_subindicator_indices.csv", index=False)
    index_composition_summary = (
        sub_frame.groupby(["scenario_id", "dimension", "abbr"], as_index=False)
        .agg(
            within_dimension_share_mean=("share_within_dimension", "mean"),
            within_dimension_share_median=("share_within_dimension", "median"),
            conditional_share_mean=("conditional_share_within_dimension", "mean"),
        )
    )
    index_composition_summary.to_csv(tables / "subindicator_within_dimension_mean_shares.csv", index=False)

    dominance_frame, sub_dominance_frame = _spatial_dominance_tables(
        config,
        scenario_products,
        static,
        normalized,
        dimension_indicators,
        dimension_weights,
        district_groups,
        name_lookup,
    )
    share_sums = dominance_frame.groupby(["scenario_id", "adcode"])["spatial_explanation_share"].sum()
    if not np.allclose(share_sums.to_numpy(dtype=float), 1.0, atol=1e-10):
        raise RuntimeError("HEVA spatial dominance shares do not sum to one")
    hierarchy_sums = sub_dominance_frame.groupby(["scenario_id", "adcode"])[
        "hierarchical_risk_explanation_share"
    ].sum()
    if not np.allclose(hierarchy_sums.to_numpy(dtype=float), 1.0, atol=1e-10):
        raise RuntimeError("hierarchical sub-indicator shares do not sum to one")
    dominance_frame.to_csv(tables / "district_heva_spatial_dominance.csv", index=False)
    sub_dominance_frame.to_csv(tables / "district_subindicator_spatial_dominance.csv", index=False)
    subindicator_mean_shares = (
        sub_dominance_frame.groupby(["scenario_id", "scenario_label_cn", "dimension", "abbr"], as_index=False)
        .agg(
            within_dimension_shapley_share_mean=("within_dimension_shapley_share", "mean"),
            within_dimension_shapley_share_median=("within_dimension_shapley_share", "median"),
            hierarchical_risk_explanation_share_mean=("hierarchical_risk_explanation_share", "mean"),
            direction_spearman_rho_mean=("direction_spearman_rho", "mean"),
        )
    )
    subindicator_mean_shares.to_csv(tables / "subindicator_spatial_explanation_mean_shares.csv", index=False)

    baseline_dominance = dominance_frame[dominance_frame["scenario_id"] == config["baseline"]][
        ["adcode", "dimension", "spatial_explanation_share", "direction_spearman_rho"]
    ].rename(
        columns={
            "spatial_explanation_share": "baseline_spatial_explanation_share",
            "direction_spearman_rho": "baseline_direction_spearman_rho",
        }
    )
    dominance_changes = dominance_frame[dominance_frame["scenario_id"] != config["baseline"]].merge(
        baseline_dominance, on=["adcode", "dimension"], validate="many_to_one"
    )
    dominance_changes["share_change_percentage_points"] = 100.0 * (
        dominance_changes["spatial_explanation_share"]
        - dominance_changes["baseline_spatial_explanation_share"]
    )
    dominance_changes["rho_change"] = (
        dominance_changes["direction_spearman_rho"]
        - dominance_changes["baseline_direction_spearman_rho"]
    )
    dominance_changes.to_csv(tables / "district_heva_spatial_dominance_changes.csv", index=False)

    dominance_wide = dominance_frame.pivot_table(
        index=["scenario_id", "adcode", "district_name"],
        columns="dimension",
        values=["spatial_explanation_share", "direction_spearman_rho"],
        aggfunc="first",
    )
    dominance_wide.columns = [f"{metric}_{dimension}" for metric, dimension in dominance_wide.columns]
    dominance_wide.reset_index().to_csv(tables / "district_heva_spatial_dominance_wide.csv", index=False)

    baseline_factors = factors_frame[factors_frame["scenario_id"] == config["baseline"]].set_index("adcode")
    factor_changes = factors_frame[factors_frame["scenario_id"] != config["baseline"]].merge(
        baseline_factors.reset_index()[["adcode", "H", "E_eff", "V_eff", "Adef_eff", "R_raw_mean"]],
        on="adcode", suffixes=("", "_baseline"), validate="many_to_one",
    )
    for factor in ("H", "E_eff", "V_eff", "Adef_eff", "R_raw_mean"):
        factor_changes[f"delta_{factor}"] = factor_changes[factor] - factor_changes[f"{factor}_baseline"]
        factor_changes[f"pct_change_{factor}"] = (
            factor_changes[factor] / factor_changes[f"{factor}_baseline"] - 1.0
        ) * 100.0
    factor_changes.to_csv(tables / "district_effective_factor_changes.csv", index=False)

    _make_figures(
        config, scenario_products, static, boundaries, risk_frame, factors_frame,
        sub_frame, dominance_frame, sub_dominance_frame,
        conditional_factor_frame, conditional_sub_frame, figures,
    )
    report_path = _write_report(
        config, risk_frame, factors_frame, sub_frame, dominance_frame, sub_dominance_frame,
        conditional_factor_frame, conditional_sub_frame, report_dir,
    )
    gate = {
        "status": "FIVE_SCENARIOS_SPATIAL_DOMINANCE_COMPLETE" if len(config["scenarios"]) == 5 else "MULTI_SCENARIO_SPATIAL_DOMINANCE_COMPLETE",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scenarios": list(config["scenarios"]),
        "baseline": config["baseline"],
        "weighting": "equal within dimension; AHP=false; EW=false",
        "analysis_cell_count": int(mask.sum()),
        "district_count": len(district_groups),
        "effective_identity_max_relative_error": float(factors_frame["identity_relative_error"].max()),
        "mechanism_method": "within-district area-weighted all-subsets LMG/Shapley R2 dominance on log raw risk",
        "dominance_share_max_sum_error": float(np.max(np.abs(share_sums.to_numpy(dtype=float) - 1.0))),
        "hierarchical_share_max_sum_error": float(np.max(np.abs(hierarchy_sums.to_numpy(dtype=float) - 1.0))),
        "dominance_full_model_min_r2": float(dominance_frame["full_model_r2"].min()),
        "dominance_positive_area_coverage_min": float(dominance_frame["positive_area_coverage"].min()),
        "report": str(report_path),
    }
    final_gate.write_text(json.dumps(gate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return gate


def _bubble_size_legend(ax, scale: float, values: tuple[float, ...], title: str):
    handles = [ax.scatter([], [], s=8 + scale * value, facecolor="white", edgecolor="0.35") for value in values]
    labels = [f"{value:.0%}" for value in values]
    return ax.legend(handles, labels, title=title, loc="lower left", bbox_to_anchor=(1.01, 0.0), frameon=False)


def _make_figures_legacy(
    config, products, static, boundaries, risk, factors, sub, dominance, sub_dominance,
    conditional_factors, conditional_sub, output,
):
    order = list(config["scenarios"])
    labels = {key: config["scenarios"][key]["label_cn"] for key in order}
    shapes = boundaries[["adcode", "name", "geometry"]].copy()
    shapes["adcode"] = shapes["adcode"].astype(int)
    shapes = shapes.to_crs(4326)

    # Figure 1: total risk spatial distribution on the common pooled 0-1 scale.
    fig, axes = plt.subplots(1, len(order), figsize=(5.2 * len(order), 5.6), constrained_layout=True, sharex=True, sharey=True)
    min_x, min_y, max_x, max_y = shapes.total_bounds
    pad_x = 0.04 * (max_x - min_x)
    pad_y = 0.04 * (max_y - min_y)
    for column, scenario in enumerate(order):
        image = axes[column].pcolormesh(
            static["lon"], static["lat"], products[scenario]["FRI_HEVA_norm"],
            shading="auto", cmap="YlOrRd", vmin=0, vmax=1,
        )
        shapes.boundary.plot(ax=axes[column], color="0.25", linewidth=0.45)
        axes[column].set_title(f"{scenario}\n{labels[scenario]}")
        axes[column].set_xlabel("经度")
        if column == 0:
            axes[column].set_ylabel("纬度")
        axes[column].set_xlim(min_x - pad_x, max_x + pad_x)
        axes[column].set_ylim(min_y - pad_y, max_y + pad_y)
        axes[column].set_aspect("equal", adjustable="box")
    colorbar = fig.colorbar(image, ax=axes, shrink=0.82, pad=0.02)
    colorbar.set_label("FRI_HEVA（跨情景统一归一化，0–1）")
    fig.suptitle("三个 FDDA 联合情景的总风险连续空间分布", fontsize=15)
    fig.savefig(output / "risk_spatial_distribution_continuous.png", dpi=300)
    fig.savefig(output / "risk_spatial_distribution_continuous.pdf")
    plt.close(fig)

    comparison_order = [scenario for scenario in order if scenario != config["baseline"]]
    differences = {
        scenario: products[scenario]["FRI_HEVA_norm"] - products[config["baseline"]]["FRI_HEVA_norm"]
        for scenario in comparison_order
    }
    difference_limit = max(float(np.nanmax(np.abs(values))) for values in differences.values())
    fig, axes = plt.subplots(1, len(comparison_order), figsize=(5.4 * len(comparison_order), 5.6), constrained_layout=True, sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for column, scenario in enumerate(comparison_order):
        image = axes[column].pcolormesh(
            static["lon"], static["lat"], differences[scenario], shading="auto",
            cmap="RdBu_r", vmin=-difference_limit, vmax=difference_limit,
        )
        shapes.boundary.plot(ax=axes[column], color="0.25", linewidth=0.45)
        axes[column].set_title(f"{scenario} - {config['baseline']}\n{labels[scenario]}")
        axes[column].set_xlabel("经度")
        if column == 0:
            axes[column].set_ylabel("纬度")
        axes[column].set_xlim(min_x - pad_x, max_x + pad_x)
        axes[column].set_ylim(min_y - pad_y, max_y + pad_y)
        axes[column].set_aspect("equal", adjustable="box")
    colorbar = fig.colorbar(image, ax=axes, shrink=0.82, pad=0.02)
    colorbar.set_label("ΔFRI_HEVA（统一归一化风险；红增、蓝减）")
    fig.suptitle(f"相对 {config['baseline']} 的总风险连续空间变化", fontsize=15)
    fig.savefig(output / f"risk_spatial_change_vs_{config['baseline']}_continuous.png", dpi=300)
    fig.savefig(output / f"risk_spatial_change_vs_{config['baseline']}_continuous.pdf")
    plt.close(fig)

    baseline_order = (
        risk[(risk["scenario_id"] == config["baseline"]) & (risk["metric"] == "FRI_HEVA_norm")]
        .sort_values("rank")["district_name"].tolist()
    )
    y_lookup = {name: position for position, name in enumerate(baseline_order)}

    # Figure 2: HEVA spatial dominance. Bubble size is Shapley R2 share;
    # color is an independent area-weighted Spearman direction diagnostic.
    dimensions = ["H", "E", "V", "A"]
    fig, axes = plt.subplots(1, len(order), figsize=(15.8, 8.8), constrained_layout=True, sharey=True)
    scatter = None
    for column, scenario in enumerate(order):
        frame = dominance[dominance["scenario_id"] == scenario].copy()
        x = frame["dimension"].map({name: index for index, name in enumerate(dimensions)}).to_numpy()
        y = frame["district_name"].map(y_lookup).to_numpy()
        scatter = axes[column].scatter(
            x, y,
            s=8 + 1800 * frame["spatial_explanation_share"].to_numpy(dtype=float),
            c=frame["direction_spearman_rho"], cmap="RdBu", vmin=-1, vmax=1,
            edgecolor="0.25", linewidth=0.35,
        )
        axes[column].set_xticks(range(4), dimensions)
        axes[column].set_yticks(range(len(baseline_order)), baseline_order)
        axes[column].invert_yaxis()
        axes[column].grid(color="0.85", linewidth=0.6)
        axes[column].set_title(f"{scenario}\n{labels[scenario]}")
        axes[column].set_xlabel("HEVA维度")
    axes[0].set_ylabel("行政区（按case20风险排名）")
    colorbar = fig.colorbar(scatter, ax=axes, shrink=0.78, pad=0.02)
    colorbar.set_label("与总风险的面积加权 Spearman ρ（红负、蓝正）")
    _bubble_size_legend(axes[-1], 1800, (0.1, 0.25, 0.5), "空间解释份额")
    fig.suptitle("不同情景下 HEVA 对区内风险空间格局的解释份额", fontsize=15)
    fig.savefig(output / "heva_spatial_dominance_bubbles.png", dpi=300)
    fig.savefig(output / "heva_spatial_dominance_bubbles.pdf")
    plt.close(fig)

    # Event-footprint-conditioned H/E_eff/V_eff/Adef_eff profiles. These are
    # coupling results, not changes in the underlying static E/V/A layers.
    factor_order = ["H", "E_eff", "V_eff", "Adef_eff"]
    factor_titles = {
        "H": "H：平均危险负荷",
        "E_eff": "E_eff：危险足迹条件有效暴露",
        "V_eff": "V_eff：危险足迹条件有效脆弱性",
        "Adef_eff": "Adef_eff：危险足迹条件有效适应能力缺口",
    }
    district_colors = plt.cm.tab20(np.linspace(0, 1, len(baseline_order)))
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), constrained_layout=True)
    x = np.arange(len(order))
    for axis, factor in zip(axes.ravel(), factor_order):
        frame = conditional_factors[conditional_factors["conditional_factor"] == factor]
        for color, district in zip(district_colors, baseline_order):
            values = frame[frame["district_name"] == district].set_index("scenario_id").loc[order, "conditional_value"]
            axis.plot(x, values, marker="o", linewidth=1.2, markersize=3.5, color=color, alpha=0.9, label=district)
        axis.set_xticks(x, order)
        axis.set_title(factor_titles[factor])
        axis.set_ylabel("空间耦合条件值")
        axis.grid(alpha=0.25)
    axes[0, 1].legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=7, ncol=1)
    fig.suptitle("危险足迹条件下 H、E_eff、V_eff、Adef_eff 的情景变化", fontsize=16)
    fig.savefig(output / "conditional_heva_factor_profiles.png", dpi=300)
    fig.savefig(output / "conditional_heva_factor_profiles.pdf")
    plt.close(fig)

    comparison_order = [scenario for scenario in order if scenario != config["baseline"]]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 12), constrained_layout=True)
    for axis, factor in zip(axes.ravel(), factor_order):
        frame = conditional_factors[
            (conditional_factors["conditional_factor"] == factor)
            & (conditional_factors["scenario_id"].isin(comparison_order))
        ].pivot(index="district_name", columns="scenario_id", values="change_vs_baseline")
        matrix = frame.reindex(index=baseline_order, columns=comparison_order).to_numpy(dtype=float) * 100.0
        limit = max(float(np.nanmax(np.abs(matrix))), 1e-6)
        image = axis.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
        axis.set_xticks(range(len(comparison_order)), [f"{scenario}-{config['baseline']}" for scenario in comparison_order])
        axis.set_yticks(range(len(baseline_order)), baseline_order)
        axis.set_title(factor_titles[factor])
        for row_index in range(matrix.shape[0]):
            for column_index in range(matrix.shape[1]):
                axis.text(column_index, row_index, f"{matrix[row_index, column_index]:+.2f}", ha="center", va="center", fontsize=6.5)
        colorbar = fig.colorbar(image, ax=axis, fraction=0.046, pad=0.03)
        colorbar.set_label("相对case20变化（百分点）")
    fig.suptitle("危险足迹条件下 HEVA 空间耦合指标相对 case20 的变化", fontsize=16)
    fig.savefig(output / "conditional_heva_factor_change_heatmaps.png", dpi=300)
    fig.savefig(output / "conditional_heva_factor_change_heatmaps.pdf")
    plt.close(fig)

    # Event-conditioned sub-indicator values. Bubble size is the conditional
    # value; color is the change versus case20. A is plotted as 1-A_j_eff.
    for dimension in dimensions:
        abbreviations = [item["abbr"] for item in config["indicators"][dimension]]
        dimension_frame = conditional_sub[conditional_sub["dimension"] == dimension]
        color_limit = max(
            float(np.nanmax(np.abs(dimension_frame["change_vs_baseline"].to_numpy(dtype=float) * 100.0))),
            1e-6,
        )
        fig, axes = plt.subplots(1, len(order), figsize=(5.3 * len(order), 8.8), constrained_layout=True, sharey=True)
        scatter = None
        for column, scenario in enumerate(order):
            frame = dimension_frame[dimension_frame["scenario_id"] == scenario].copy()
            x_values = frame["abbr"].map({name: index for index, name in enumerate(abbreviations)}).to_numpy()
            y_values = frame["district_name"].map(y_lookup).to_numpy()
            scatter = axes[column].scatter(
                x_values, y_values,
                s=8 + 1800 * np.clip(frame["conditional_value"].to_numpy(dtype=float), 0, 1),
                c=frame["change_vs_baseline"].to_numpy(dtype=float) * 100.0,
                cmap="RdBu_r", vmin=-color_limit, vmax=color_limit,
                edgecolor="0.25", linewidth=0.3,
            )
            axes[column].set_xticks(range(len(abbreviations)), abbreviations, rotation=55, ha="right")
            axes[column].set_yticks(range(len(baseline_order)), baseline_order)
            axes[column].invert_yaxis()
            axes[column].grid(color="0.86", linewidth=0.55)
            axes[column].set_title(f"{scenario}\n{labels[scenario]}")
        axes[0].set_ylabel("行政区（按case20风险排名）")
        colorbar = fig.colorbar(scatter, ax=axes, shrink=0.78, pad=0.02)
        colorbar.set_label("条件值相对case20变化（百分点；红增、蓝减）")
        _bubble_size_legend(axes[-1], 1800, (0.10, 0.30, 0.50), "危险足迹条件值")
        indicator_label = (
            "H_j" if dimension == "H" else
            "E_j,eff" if dimension == "E" else
            "V_j,eff" if dimension == "V" else "A_j,def,eff = 1-A_j,eff"
        )
        fig.suptitle(f"危险足迹条件下 {indicator_label} 的情景变化", fontsize=15)
        fig.savefig(output / f"conditional_subindicator_coupling_{dimension}.png", dpi=300)
        fig.savefig(output / f"conditional_subindicator_coupling_{dimension}.pdf")
        plt.close(fig)

    # Figure 3: equal-weight index-composition shares within each HEVA
    # dimension. Each district/dimension sums to 100%. Spatial Shapley shares
    # remain available as a distinct auxiliary diagnostic.
    for dimension in dimensions:
        abbreviations = [item["abbr"] for item in config["indicators"][dimension]]
        fig, axes = plt.subplots(1, len(order), figsize=(5.3 * len(order), 8.8), constrained_layout=True, sharey=True)
        scatter = None
        for column, scenario in enumerate(order):
            frame = sub[
                (sub["scenario_id"] == scenario) & (sub["dimension"] == dimension)
            ].merge(
                sub_dominance[
                    (sub_dominance["scenario_id"] == scenario) & (sub_dominance["dimension"] == dimension)
                ][["adcode", "abbr", "direction_spearman_rho"]],
                on=["adcode", "abbr"], validate="one_to_one",
            )
            x = frame["abbr"].map({name: index for index, name in enumerate(abbreviations)}).to_numpy()
            y = frame["district_name"].map(y_lookup).to_numpy()
            scatter = axes[column].scatter(
                x, y,
                s=8 + 1800 * frame["share_within_dimension"].fillna(0).to_numpy(dtype=float),
                c=frame["direction_spearman_rho"], cmap="RdBu", vmin=-1, vmax=1,
                edgecolor="0.25", linewidth=0.3,
            )
            axes[column].set_xticks(range(len(abbreviations)), abbreviations, rotation=55, ha="right")
            axes[column].set_yticks(range(len(baseline_order)), baseline_order)
            axes[column].invert_yaxis()
            axes[column].grid(color="0.86", linewidth=0.55)
            axes[column].set_title(f"{scenario}\n{labels[scenario]}")
        axes[0].set_ylabel("行政区（按case20风险排名）")
        colorbar = fig.colorbar(scatter, ax=axes, shrink=0.78, pad=0.02)
        colorbar.set_label("与总风险的面积加权 Spearman ρ（红负、蓝正）")
        _bubble_size_legend(axes[-1], 1800, (0.10, 0.25, 0.50), f"{dimension}指数构成占比")
        fig.suptitle(f"{dimension} 内部各子指标的指数构成占比（区内合计100%）", fontsize=15)
        fig.savefig(output / f"subindicator_spatial_dominance_{dimension}.png", dpi=300)
        fig.savefig(output / f"subindicator_spatial_dominance_{dimension}.pdf")
        plt.close(fig)

    # Fig. 9b-style complete summary: all indicators, with each dimension
    # independently normalized to 100%.
    average_sub = sub.groupby(["scenario_id", "dimension", "abbr"], as_index=False)["share_within_dimension"].mean()
    fig, axes = plt.subplots(len(dimensions), len(order), figsize=(15.5, 14.5), constrained_layout=True)
    dimension_colors = {"H": "#d73027", "E": "#fc8d59", "V": "#4575b4", "A": "#74add1"}
    for row, dimension in enumerate(dimensions):
        abbreviations = [item["abbr"] for item in config["indicators"][dimension]]
        for column, scenario in enumerate(order):
            frame = (
                average_sub[(average_sub["scenario_id"] == scenario) & (average_sub["dimension"] == dimension)]
                .set_index("abbr").reindex(abbreviations).reset_index()
            )
            axes[row, column].barh(
                frame["abbr"].iloc[::-1],
                frame["share_within_dimension"].fillna(0).iloc[::-1] * 100,
                color=dimension_colors[dimension], edgecolor="white", linewidth=0.4,
            )
            axes[row, column].set_xlim(0, 70)
            axes[row, column].grid(axis="x", alpha=0.25)
            axes[row, column].set_xlabel(f"{dimension}内部份额（%）")
            if row == 0:
                axes[row, column].set_title(f"{scenario}\n{labels[scenario]}")
            if column == 0:
                axes[row, column].set_ylabel(f"{dimension} 子指标")
            for y_position, value in enumerate(frame["share_within_dimension"].fillna(0).iloc[::-1] * 100):
                axes[row, column].text(value + 0.7, y_position, f"{value:.1f}", va="center", fontsize=7)
    fig.suptitle("三个情景下所有子指标在各自 H/E/V/A 指数中的平均构成占比", fontsize=16)
    for stem in ("subindicator_all_within_dimension_shares", "subindicator_top3_spatial_dominance"):
        fig.savefig(output / f"{stem}.png", dpi=300)
        fig.savefig(output / f"{stem}.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(2, len(order), figsize=(5 * len(order), 9), constrained_layout=True)
    for column, scenario in enumerate(order):
        for row, metric in enumerate(("FHI", "FRI_HEVA_norm")):
            image = axes[row, column].pcolormesh(
                static["lon"], static["lat"], products[scenario][metric], shading="auto", cmap="YlOrRd", vmin=0, vmax=1
            )
            axes[row, column].set_title(f"{scenario} {metric}")
            axes[row, column].set_xlabel("Longitude")
            axes[row, column].set_ylabel("Latitude")
            fig.colorbar(image, ax=axes[row, column], fraction=0.046)
    fig.savefig(output / "fhi_fri_heva_maps.png", dpi=300)
    fig.savefig(output / "fhi_fri_heva_maps.pdf")
    plt.close(fig)

    ranked = risk[risk["metric"] == "FRI_HEVA_norm"].copy()
    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
    x = np.arange(len(order))
    for district, frame in ranked.groupby("district_name"):
        frame = frame.set_index("scenario_id").loc[order]
        ax.plot(x, frame["rank"], marker="o", linewidth=1, alpha=0.8, label=district)
    ax.set_xticks(x, order)
    ax.set_ylabel("Descending rank")
    ax.set_title("District FRI_HEVA rank transitions")
    ax.invert_yaxis()
    ax.grid(alpha=0.25)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
    fig.savefig(output / "district_risk_rank_bump.png", dpi=300)
    fig.savefig(output / "district_risk_rank_bump.pdf")
    plt.close(fig)

    h = sub[sub["dimension"] == "H"].copy()
    dominant = h.loc[h.groupby(["scenario_id", "district_name"])["share_within_dimension"].idxmax()]
    pivot = dominant.pivot(index="district_name", columns="scenario_id", values="abbr").reindex(columns=order)
    pivot.to_csv(output.parent / "tables" / "dominant_h_indicator.csv")


def _load_track_overlay_data(config: dict) -> tuple[dict[str, pd.DataFrame], Path]:
    """Load one unambiguous, common-window 3-hourly track for each scenario."""
    track_path = Path(config["inputs"]["track_centers_csv"])
    if not track_path.is_file():
        raise FileNotFoundError(f"Track overlay source does not exist: {track_path}")

    frame = pd.read_csv(track_path, parse_dates=["time"])
    required = {"case_name", "time", "lon", "lat"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(f"Track overlay source is missing columns: {missing}")
    if frame[list(required)].isna().any().any():
        raise RuntimeError("Track overlay source has missing case/time/coordinate values")

    start, end = pd.to_datetime(config["common_window_utc"])
    tracks: dict[str, pd.DataFrame] = {}
    for scenario in config["scenarios"]:
        if not scenario.startswith("case") or not scenario[4:].isdigit():
            raise RuntimeError(f"Scenario cannot be mapped to a track case number: {scenario}")
        case_number = int(scenario[4:])
        prefix = f"run_fdda_{case_number:02d}_"
        candidates = frame[frame["case_name"].astype(str).str.startswith(prefix)].copy()
        case_names = candidates["case_name"].unique().tolist()
        if len(case_names) != 1:
            raise RuntimeError(
                f"Expected one track case for {scenario} ({prefix}*), found {case_names}"
            )
        candidates = candidates[
            candidates["time"].between(start, end, inclusive="both")
        ].sort_values("time")
        if len(candidates) < 2:
            raise RuntimeError(f"Track overlay for {scenario} has fewer than two common-window points")
        if candidates["time"].duplicated().any():
            raise RuntimeError(f"Track overlay for {scenario} has duplicate timestamps")
        coordinates = candidates[["lon", "lat"]].to_numpy(dtype=float)
        if not np.isfinite(coordinates).all():
            raise RuntimeError(f"Track overlay for {scenario} has non-finite coordinates")
        tracks[scenario] = candidates.reset_index(drop=True)
    return tracks, track_path


def plot_fhi_fri_track_maps(
    config: dict,
    products: dict[str, xr.Dataset | dict[str, np.ndarray]],
    static: xr.Dataset,
    boundaries: gpd.GeoDataFrame,
    output: Path,
) -> Path:
    """Render the five-case FHI/FRI map with matched 3-hourly track overlays."""
    from matplotlib.colors import ListedColormap
    import shapely

    output.mkdir(parents=True, exist_ok=True)
    order = list(config["scenarios"])
    shapes = boundaries[["adcode", "name", "geometry"]].copy()
    shapes["adcode"] = shapes["adcode"].astype(int)
    shapes = shapes.to_crs(4326)
    min_x, min_y, max_x, max_y = shapes.total_bounds
    pad_x = 0.025 * (max_x - min_x)
    pad_y = 0.025 * (max_y - min_y)
    lon = static["lon"].values
    lat = static["lat"].values
    tracks, track_path = _load_track_overlay_data(config)
    land = static["analysis_mask"].values.astype(bool)

    boundary_union = shapes.geometry.union_all()
    filled_parts = [
        shapely.Polygon(part.exterior)
        for part in shapely.get_parts(boundary_union)
        if part.geom_type == "Polygon"
    ]
    display_union = shapely.union_all(filled_parts)
    inside = shapely.contains_xy(display_union, lon, lat)
    water = np.where(inside & ~land, 1.0, np.nan)
    water_cmap = ListedColormap(["#dceff7"])

    def decorate_map(axis, show_ylabel=False):
        axis.pcolormesh(lon, lat, water, shading="auto", cmap=water_cmap, vmin=0, vmax=1, zorder=0)
        shapes.boundary.plot(ax=axis, color="0.25", linewidth=0.45, zorder=3)
        axis.set_xlim(min_x - pad_x, max_x + pad_x)
        axis.set_ylim(min_y - pad_y, max_y + pad_y)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("经度")
        if show_ylabel:
            axis.set_ylabel("纬度")

    fig, axes = plt.subplots(
        2, len(order), figsize=(4.15 * len(order), 8.55),
        constrained_layout=True, sharex=True, sharey=True,
    )
    row_images = [None, None]
    track_qc = []
    for column, scenario in enumerate(order):
        track = tracks[scenario]
        track_lon = track["lon"].to_numpy(dtype=float)
        track_lat = track["lat"].to_numpy(dtype=float)
        in_map = (
            (track_lon >= min_x - pad_x) & (track_lon <= max_x + pad_x)
            & (track_lat >= min_y - pad_y) & (track_lat <= max_y + pad_y)
        )
        track_qc.append(
            {
                "scenario_id": scenario,
                "track_case_name": track["case_name"].iat[0],
                "track_source": str(track_path),
                "track_start_utc": track["time"].min().isoformat(),
                "track_end_utc": track["time"].max().isoformat(),
                "track_point_interval_h": float(
                    track["time"].diff().dropna().dt.total_seconds().median() / 3600.0
                ),
                "n_track_points_total": int(len(track)),
                "n_track_points_in_map_extent": int(in_map.sum()),
            }
        )
        for row, metric in enumerate(("FHI", "FRI_HEVA_norm")):
            decorate_map(axes[row, column], show_ylabel=column == 0)
            image = axes[row, column].pcolormesh(
                lon, lat, products[scenario][metric], shading="auto", cmap="YlOrRd",
                vmin=0, vmax=1, zorder=1,
            )
            row_images[row] = image
            axes[row, column].plot(
                track_lon, track_lat,
                color="#ff2424", linewidth=1.8, linestyle=(0, (3.2, 2.1)),
                dash_capstyle="butt", alpha=0.98, zorder=5,
            )
            axes[row, column].scatter(
                track_lon, track_lat, s=14, marker="o", color="black",
                linewidths=0, zorder=6,
            )
            axes[row, column].set_title(f"{scenario} {metric}", fontsize=10)
        if column == 0:
            axes[0, column].set_ylabel("纬度\nFHI")
            axes[1, column].set_ylabel("纬度\nFRI_HEVA_norm")

    pd.DataFrame(track_qc).to_csv(output.parent / "tables" / "fhi_fri_track_overlay_qc.csv", index=False)
    fig.colorbar(row_images[0], ax=axes[0, :], shrink=0.78, pad=0.012).set_label("FHI（0–1）")
    fig.colorbar(row_images[1], ax=axes[1, :], shrink=0.78, pad=0.012).set_label("FRI_HEVA（0–1）")
    fig.suptitle(
        "五个情景的危险度与总风险空间分布（等比例上海范围；红虚线为WRF模式路径，黑点为3小时中心）",
        fontsize=15,
    )
    figure_path = output / "fhi_fri_heva_maps.png"
    fig.savefig(figure_path, dpi=300)
    plt.close(fig)
    return figure_path


def _make_figures(
    config, products, static, boundaries, risk, factors, sub, dominance, sub_dominance,
    conditional_factors, conditional_sub, output,
):
    """Create the five-scenario PNG figure set without bubble or PDF output."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    import shapely

    output.mkdir(parents=True, exist_ok=True)
    order = list(config["scenarios"])
    labels = {key: config["scenarios"][key]["label_cn"] for key in order}
    shapes = boundaries[["adcode", "name", "geometry"]].copy()
    shapes["adcode"] = shapes["adcode"].astype(int)
    shapes = shapes.to_crs(4326)
    min_x, min_y, max_x, max_y = shapes.total_bounds
    pad_x = 0.025 * (max_x - min_x)
    pad_y = 0.025 * (max_y - min_y)
    lon = static["lon"].values
    lat = static["lat"].values
    land = static["analysis_mask"].values.astype(bool)
    boundary_union = shapes.geometry.union_all()
    # Administrative polygons encode some internal rivers/lakes as geometry
    # holes. Fill polygon interiors only for the display background so these
    # non-land cells are shown as water rather than unexplained white gaps;
    # the HEVA calculation mask itself remains unchanged.
    filled_parts = [
        shapely.Polygon(part.exterior)
        for part in shapely.get_parts(boundary_union)
        if part.geom_type == "Polygon"
    ]
    display_union = shapely.union_all(filled_parts)
    inside = shapely.contains_xy(display_union, lon, lat)
    water = np.where(inside & ~land, 1.0, np.nan)
    water_cmap = ListedColormap(["#dceff7"])

    def decorate_map(axis, show_ylabel=False):
        axis.pcolormesh(lon, lat, water, shading="auto", cmap=water_cmap, vmin=0, vmax=1, zorder=0)
        shapes.boundary.plot(ax=axis, color="0.25", linewidth=0.45, zorder=3)
        axis.set_xlim(min_x - pad_x, max_x + pad_x)
        axis.set_ylim(min_y - pad_y, max_y + pad_y)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("经度")
        if show_ylabel:
            axis.set_ylabel("纬度")

    # Total-risk maps: one common pooled scale and an explicit water colour.
    fig, axes = plt.subplots(
        1, len(order), figsize=(4.15 * len(order), 4.9),
        constrained_layout=True, sharex=True, sharey=True,
    )
    axes = np.atleast_1d(axes)
    image = None
    for column, scenario in enumerate(order):
        decorate_map(axes[column], show_ylabel=column == 0)
        image = axes[column].pcolormesh(
            lon, lat, products[scenario]["FRI_HEVA_norm"], shading="auto",
            cmap="YlOrRd", vmin=0, vmax=1, zorder=1,
        )
        axes[column].set_title(f"{scenario}\n{labels[scenario]}", fontsize=10.5)
    colorbar = fig.colorbar(image, ax=axes, shrink=0.82, pad=0.012)
    colorbar.set_label("FRI_HEVA（五情景统一归一化，0–1）")
    axes[0].legend(
        handles=[Patch(facecolor="#dceff7", edgecolor="0.5", label="行政区内水域/非陆地网格（不参与HEVA）")],
        loc="lower left", fontsize=7, frameon=True,
    )
    fig.suptitle("五个代表性 FDDA 联合情景的总风险连续空间分布", fontsize=15)
    fig.savefig(output / "risk_spatial_distribution_continuous.png", dpi=300)
    plt.close(fig)

    comparison_order = [scenario for scenario in order if scenario != config["baseline"]]
    differences = {
        scenario: products[scenario]["FRI_HEVA_norm"] - products[config["baseline"]]["FRI_HEVA_norm"]
        for scenario in comparison_order
    }
    difference_limit = max(float(np.nanmax(np.abs(values))) for values in differences.values())
    fig, axes = plt.subplots(
        1, len(comparison_order), figsize=(4.4 * len(comparison_order), 4.9),
        constrained_layout=True, sharex=True, sharey=True,
    )
    axes = np.atleast_1d(axes)
    for column, scenario in enumerate(comparison_order):
        decorate_map(axes[column], show_ylabel=column == 0)
        image = axes[column].pcolormesh(
            lon, lat, differences[scenario], shading="auto", cmap="RdBu_r",
            vmin=-difference_limit, vmax=difference_limit, zorder=1,
        )
        axes[column].set_title(f"{scenario} - {config['baseline']}\n{labels[scenario]}", fontsize=10.5)
    colorbar = fig.colorbar(image, ax=axes, shrink=0.82, pad=0.012)
    colorbar.set_label("ΔFRI_HEVA（五情景统一归一化；红增、蓝减）")
    fig.suptitle(f"相对 {config['baseline']} 的总风险连续空间变化", fontsize=15)
    fig.savefig(output / f"risk_spatial_change_vs_{config['baseline']}_continuous.png", dpi=300)
    plt.close(fig)

    baseline_order = (
        risk[(risk["scenario_id"] == config["baseline"]) & (risk["metric"] == "FRI_HEVA_norm")]
        .sort_values("rank")["district_name"].tolist()
    )
    dimensions = ["H", "E", "V", "A"]

    # HEVA explanation shares as Fig.3-style stacked bars, replacing bubbles.
    dimension_colors = {"H": "#d73027", "E": "#fc8d59", "V": "#4575b4", "A": "#74add1"}
    fig, axes = plt.subplots(
        len(order), 1, figsize=(12.5, 2.65 * len(order)),
        constrained_layout=True, sharex=True, sharey=True,
    )
    axes = np.atleast_1d(axes)
    for axis, scenario in zip(axes, order):
        frame = dominance[dominance["scenario_id"] == scenario].pivot(
            index="district_name", columns="dimension", values="spatial_explanation_share"
        ).reindex(index=baseline_order, columns=dimensions).fillna(0)
        left = np.zeros(len(frame))
        for dimension in dimensions:
            values = frame[dimension].to_numpy(dtype=float) * 100
            axis.barh(frame.index, values, left=left, color=dimension_colors[dimension],
                      edgecolor="white", linewidth=0.35, label=dimension)
            left += values
        axis.invert_yaxis()
        axis.set_xlim(0, 100)
        axis.set_title(f"{scenario}：{labels[scenario]}", loc="left", fontsize=10.5)
        axis.grid(axis="x", alpha=0.22)
        axis.set_ylabel("行政区")
    axes[-1].set_xlabel("区内总风险空间异质性的条件 Shapley 解释份额（%）")
    axes[0].legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.suptitle("不同情景下 H、E、V、A 对区内风险空间格局的解释份额", fontsize=15)
    fig.savefig(output / "heva_spatial_explanation_stacked_bars.png", dpi=300)
    plt.close(fig)

    # Hazard-footprint-conditioned dimension indices across scenarios.
    factor_order = ["H", "E_eff", "V_eff", "Adef_eff"]
    factor_titles = {
        "H": "H：平均危险负荷", "E_eff": "E_eff：暴露空间耦合",
        "V_eff": "V_eff：脆弱性空间耦合", "Adef_eff": "Adef_eff：适应能力缺口空间耦合",
    }
    district_colors = plt.cm.tab20(np.linspace(0, 1, len(baseline_order)))
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), constrained_layout=True)
    x = np.arange(len(order))
    for axis, factor in zip(axes.ravel(), factor_order):
        frame = conditional_factors[conditional_factors["conditional_factor"] == factor]
        for color, district in zip(district_colors, baseline_order):
            values = frame[frame["district_name"] == district].set_index("scenario_id").loc[order, "conditional_value"]
            axis.plot(x, values, marker="o", linewidth=1.1, markersize=3.2,
                      color=color, alpha=0.9, label=district)
        axis.set_xticks(x, order)
        axis.set_title(factor_titles[factor])
        axis.set_ylabel("危险足迹条件值")
        axis.grid(alpha=0.25)
    axes[0, 1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
    fig.suptitle("危险足迹条件下 H、E、V、A 总指标的情景变化", fontsize=15)
    fig.savefig(output / "conditional_heva_factor_profiles.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(14, 12), constrained_layout=True)
    for axis, factor in zip(axes.ravel(), factor_order):
        frame = conditional_factors[
            (conditional_factors["conditional_factor"] == factor)
            & (conditional_factors["scenario_id"].isin(comparison_order))
        ].pivot(index="district_name", columns="scenario_id", values="change_vs_baseline")
        matrix = frame.reindex(index=baseline_order, columns=comparison_order).to_numpy(dtype=float) * 100
        limit = max(float(np.nanmax(np.abs(matrix))), 1e-6)
        image = axis.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
        axis.set_xticks(range(len(comparison_order)), comparison_order)
        axis.set_yticks(range(len(baseline_order)), baseline_order)
        axis.set_title(factor_titles[factor])
        for row_index in range(matrix.shape[0]):
            for column_index in range(matrix.shape[1]):
                axis.text(column_index, row_index, f"{matrix[row_index, column_index]:+.2f}",
                          ha="center", va="center", fontsize=6.2)
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.03).set_label("相对基准变化（百分点）")
    fig.suptitle(f"危险足迹条件下 HEVA 空间耦合指标相对 {config['baseline']} 的变化", fontsize=15)
    fig.savefig(output / "conditional_heva_factor_change_heatmaps.png", dpi=300)
    plt.close(fig)

    # District sub-indicator shares within each dimension. The conditional
    # shares are used so the five panels show how the hazard footprint changes
    # the composition; each district bar sums to exactly 100%.
    palette = plt.cm.tab20(np.linspace(0, 1, 20))
    for dimension in dimensions:
        abbreviations = [item["abbr"] for item in config["indicators"][dimension]]
        colors = {abbr: palette[index % len(palette)] for index, abbr in enumerate(abbreviations)}
        fig, axes = plt.subplots(
            len(order), 1, figsize=(13.5, 2.7 * len(order)),
            constrained_layout=True, sharex=True, sharey=True,
        )
        axes = np.atleast_1d(axes)
        for axis, scenario in zip(axes, order):
            frame = sub[(sub["scenario_id"] == scenario) & (sub["dimension"] == dimension)].pivot(
                index="district_name", columns="abbr", values="conditional_share_within_dimension"
            ).reindex(index=baseline_order, columns=abbreviations).fillna(0)
            left = np.zeros(len(frame))
            for abbr in abbreviations:
                values = frame[abbr].to_numpy(dtype=float) * 100
                axis.barh(frame.index, values, left=left, color=colors[abbr],
                          edgecolor="white", linewidth=0.3, label=abbr)
                left += values
            axis.invert_yaxis()
            axis.set_xlim(0, 100)
            axis.set_title(f"{scenario}：{labels[scenario]}", loc="left", fontsize=10.5)
            axis.grid(axis="x", alpha=0.22)
            axis.set_ylabel("行政区")
        axes[-1].set_xlabel(f"危险足迹条件下 {dimension} 子指标内部构成占比（%，区内合计100%）")
        axes[0].legend(ncol=min(5, len(abbreviations)), loc="lower center",
                       bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=8)
        fig.suptitle(f"{dimension} 子指标在五个情景下的区级构成（Fig.3式堆叠柱）", fontsize=15)
        fig.savefig(output / f"conditional_subindicator_shares_{dimension}_stacked_bars.png", dpi=300)
        plt.close(fig)

    # Citywide mean shares show every sub-indicator, never only a top-three.
    average_sub = sub.groupby(["scenario_id", "dimension", "abbr"], as_index=False)[
        "conditional_share_within_dimension"
    ].mean()
    fig, axes = plt.subplots(len(dimensions), len(order), figsize=(4.0 * len(order), 14.5), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for row, dimension in enumerate(dimensions):
        abbreviations = [item["abbr"] for item in config["indicators"][dimension]]
        for column, scenario in enumerate(order):
            frame = average_sub[
                (average_sub["scenario_id"] == scenario) & (average_sub["dimension"] == dimension)
            ].set_index("abbr").reindex(abbreviations).reset_index()
            values = frame["conditional_share_within_dimension"].fillna(0).to_numpy() * 100
            axes[row, column].barh(frame["abbr"].iloc[::-1], values[::-1],
                                   color=[palette[i % len(palette)] for i in range(len(values) - 1, -1, -1)])
            axes[row, column].set_xlim(0, max(55, np.ceil(values.max() / 10) * 10 + 10))
            axes[row, column].grid(axis="x", alpha=0.22)
            axes[row, column].set_xlabel(f"{dimension}内部份额（%）")
            if row == 0:
                axes[row, column].set_title(f"{scenario}\n{labels[scenario]}", fontsize=9.5)
            for y_position, value in enumerate(values[::-1]):
                axes[row, column].text(value + 0.5, y_position, f"{value:.1f}", va="center", fontsize=6.5)
    fig.suptitle("五个情景下所有子指标在各自 H/E/V/A 指数中的平均构成占比", fontsize=15)
    fig.savefig(output / "subindicator_all_within_dimension_shares.png", dpi=300)
    plt.close(fig)

    # Keep the map rerenderable without recomputing all HEVA tables.
    plot_fhi_fri_track_maps(config, products, static, boundaries, output)

    ranked = risk[risk["metric"] == "FRI_HEVA_norm"].copy()
    fig, ax = plt.subplots(figsize=(11, 8), constrained_layout=True)
    x = np.arange(len(order))
    for district, frame in ranked.groupby("district_name"):
        frame = frame.set_index("scenario_id").loc[order]
        ax.plot(x, frame["rank"], marker="o", linewidth=1, alpha=0.82, label=district)
    ax.set_xticks(x, order)
    ax.set_ylabel("降序排名")
    ax.set_title("五个联合情景下行政区 FRI_HEVA 排名转换")
    ax.invert_yaxis()
    ax.grid(alpha=0.25)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
    fig.savefig(output / "district_risk_rank_bump.png", dpi=300)
    plt.close(fig)

    h = sub[sub["dimension"] == "H"].copy()
    dominant = h.loc[h.groupby(["scenario_id", "district_name"])["conditional_share_within_dimension"].idxmax()]
    dominant.pivot(index="district_name", columns="scenario_id", values="abbr").reindex(columns=order).to_csv(
        output.parent / "tables" / "dominant_h_indicator.csv"
    )


def _write_report(
    config, risk, factors, sub, dominance, sub_dominance,
    conditional_factors, conditional_sub, output,
) -> Path:
    lines = [
        f"# {len(config['scenarios'])}个代表性 FDDA 联合情景：固定等权 HEVA 结果",
        "",
        f"> 状态：{config.get('status', 'MULTI_SCENARIO')}。动态 H 与最终风险使用全部{len(config['scenarios'])}个情景的共同样本池拟合固定归一化参数。",
        "",
        "## 固定评价体系",
        "",
        "- H：WMAX、WDUR、R1H、R3H、RTOT、RDUR、DC、FVC、SL、RDLS，各 0.10。",
        "- E：PD、ASSET，各 0.50。",
        "- V：AGE65、AGE014、GDP，各 1/3。",
        "- A：SHELTER、DFS、DH，各 1/3。",
        "- AHP 与 EW 均未使用。GDP 使用本地2020年上海1 km GDP空间栅格，单位为万元/km²，并在D03上作0—1空间相对标准化。",
        "- ASSET使用2025年带高度建筑数据计算的建筑体量密度，替换原OSM建筑代理。",
        "- FVC为2024年Sentinel-2 L2A全部合格影像经SCL掩膜、季度中位数和线性像元二分模型反演的年度估算值。",
        "- RDLS 使用上传的 1 km 指数，公式为 [Max(H)-Min(H)]×[1-P(A)/A]/500，并非简单高差米数。",
        "",
        "## 区级风险排名",
        "",
    ]
    ranked = risk[risk["metric"] == "FRI_HEVA_norm"]
    for scenario in config["scenarios"]:
        top = ranked[ranked["scenario_id"] == scenario].sort_values("rank").head(5)
        listing = "；".join(f"{row.district_name}({row.value:.4f}, rank {row.rank:g})" for row in top.itertuples())
        lines.append(f"- {scenario}：{listing}")
    lines.extend(["", "## 风险与有效因子变化", ""])
    baseline_factor = factors[factors["scenario_id"] == config["baseline"]].set_index("adcode")
    for scenario in [item for item in config["scenarios"] if item != config["baseline"]]:
        current = factors[factors["scenario_id"] == scenario].set_index("adcode")
        risk_pct = (current["R_raw_mean"] / baseline_factor["R_raw_mean"] - 1.0) * 100.0
        h_pct = (current["H"] / baseline_factor["H"] - 1.0) * 100.0
        line = (
            f"- {scenario}：区级原始平均 FRI_HEVA 变化 {risk_pct.min():.2f}% 至 {risk_pct.max():.2f}%"
            f"（中位数 {risk_pct.median():.2f}%）；H 变化 {h_pct.min():.2f}% 至 {h_pct.max():.2f}%"
            f"（中位数 {h_pct.median():.2f}%）。"
        )
        lines.append(line)
        negative = risk_pct[risk_pct < 0].sort_values()
        if len(negative):
            names = "、".join(f"{baseline_factor.loc[code, 'district_name']}({value:.2f}%)" for code, value in negative.items())
            lines.append(f"  - 风险下降区：{names}。")
        shifts = ranked[ranked["scenario_id"] == scenario].copy()
        shifts = shifts[shifts["rank_change_vs_baseline"] != 0].sort_values("rank_change_vs_baseline", ascending=False)
        if len(shifts):
            names = "；".join(
                f"{row.district_name} {row.rank_change_vs_baseline:+.0f} 位" for row in shifts.itertuples()
            )
            lines.append(f"  - FRI_HEVA 排名变化：{names}。")

    lines.extend(["", "## 危险足迹条件下 HEVA 空间耦合指标的情景变化", ""])
    lines.extend(
        [
            "- H为区内平均危险负荷；E_eff、V_eff、Adef_eff仅表示危险足迹与静态E/V/A格局的空间耦合结果。",
            f"- 原始FEI、FVI、FAI和全部静态源图层在{len(config['scenarios'])}个情景中保持不变；不得表述为社会属性随台风过程改变。",
            "- A子指标图使用A_j,def,eff=1-A_j,eff作描述性能力缺口；严格乘法恒等式只适用于总因子Adef_eff。",
        ]
    )
    for scenario in [item for item in config["scenarios"] if item != config["baseline"]]:
        frame = conditional_factors[conditional_factors["scenario_id"] == scenario]
        median_changes = frame.groupby("conditional_factor")["pct_change_vs_baseline"].median()
        lines.append(
            f"- {scenario}相对{config['baseline']}的16区条件指标变化中位数："
            + "、".join(f"{factor}={median_changes.get(factor, 0):+.2f}%" for factor in ("H", "E_eff", "V_eff", "Adef_eff"))
            + "。"
        )
        for dimension in ("H", "E", "V", "A"):
            changed = conditional_sub[
                (conditional_sub["scenario_id"] == scenario) & (conditional_sub["dimension"] == dimension)
            ].copy()
            row = changed.loc[changed["change_vs_baseline"].abs().idxmax()]
            lines.append(
                f"  - {dimension}子指标条件值变化绝对值最大：{row.district_name} {row.conditional_indicator} "
                f"{row.change_vs_baseline:+.4f}。"
            )
    lines.extend(["", "## HEVA 对区内风险空间格局的解释份额（主机制）", ""])
    lines.extend(
        [
            "- 方法：把每个情景、每个行政区内的 D03 相交格点作为面积加权样本，对 log(FRI_HEVA_raw) 与 log(H/E/V/A) 做全子集 LMG/Shapley R² 优势度分解。",
            "- 四维份额严格和为 100%；它回答区内风险为什么有高有低，不回答跨情景风险增量来自哪里。",
            "- 主图使用Fig.3式堆叠柱表示解释份额；四维在每个区、每个情景合计100%。方向诊断仍保存在CSV中，不再使用气泡图。",
            "- A 在风险方程中的结构边际方向固定为负；若图中 A 的 Spearman ρ 为正，仅表示高适应能力区域与高风险区域空间共置，不能解释为适应能力提高风险。",
        ]
    )
    dominant = dominance.loc[
        dominance.groupby(["scenario_id", "adcode"])["spatial_explanation_share"].idxmax()
    ]
    for scenario in config["scenarios"]:
        frame = dominance[dominance["scenario_id"] == scenario]
        medians = frame.groupby("dimension")["spatial_explanation_share"].median()
        counts = dominant[dominant["scenario_id"] == scenario]["dimension"].value_counts().to_dict()
        lines.append(
            f"- {scenario}：16区第一主导维度计数 {counts}；中位解释份额 "
            f"H={medians.get('H', 0):.1%}、E={medians.get('E', 0):.1%}、"
            f"V={medians.get('V', 0):.1%}、A={medians.get('A', 0):.1%}。"
        )
    baseline_spatial = dominance[dominance["scenario_id"] == config["baseline"]][
        ["adcode", "dimension", "spatial_explanation_share"]
    ].rename(columns={"spatial_explanation_share": "baseline_share"})
    for scenario in [item for item in config["scenarios"] if item != config["baseline"]]:
        changed = dominance[dominance["scenario_id"] == scenario].merge(
            baseline_spatial, on=["adcode", "dimension"], validate="many_to_one"
        )
        changed["delta_pp"] = 100 * (changed["spatial_explanation_share"] - changed["baseline_share"])
        median_delta = changed.groupby("dimension")["delta_pp"].median()
        h_max = changed[changed["dimension"] == "H"].sort_values("delta_pp", ascending=False).iloc[0]
        lines.append(
            f"  - {scenario} 相对 {config['baseline']} 的份额变化中位数："
            f"H={median_delta.get('H', 0):+.2f}、E={median_delta.get('E', 0):+.2f}、"
            f"V={median_delta.get('V', 0):+.2f}、A={median_delta.get('A', 0):+.2f} 个百分点；"
            f"H 份额增幅最大为{h_max.district_name}（{h_max.delta_pp:+.2f}个百分点）。"
        )
    songjiang = dominance[dominance["district_name"] == "松江区"].pivot(
        index="scenario_id", columns="dimension", values="spatial_explanation_share"
    ).reindex(config["scenarios"])
    if not songjiang.empty:
        for scenario, row in songjiang.iterrows():
            lines.append(
                f"  - 松江区 {scenario}：H={row.get('H', 0):.1%}、E={row.get('E', 0):.1%}、"
                f"V={row.get('V', 0):.1%}、A={row.get('A', 0):.1%}。"
            )

    lines.extend(["", "## 子指标在 H/E/V/A 各指数内部的构成占比", ""])
    lines.extend(
        [
            "- 主图采用危险足迹条件值 S_eff(D,j)=w(D,j)×x_eff(D,j)/Σk[w(D,k)×x_eff(D,k)]；H内部10项、E内部2项、V内部3项、A内部3项分别独立合计为100%。",
            "- 这是危险足迹条件下的等权指数数值构成占比，不是空间Shapley解释份额。GDP现为区内连续变化的2020栅格，不再是区级统一常数。",
            "- 区内空间Shapley份额 q(D,j) 和折算到总风险的 ψ(D,j) 继续保存在空间优势度辅助表中，不能与本节构成占比混称。",
        ]
    )
    for scenario in config["scenarios"]:
        lines.append(f"- {scenario}：")
        for dimension in ("H", "E", "V", "A"):
            frame = sub[
                (sub["scenario_id"] == scenario) & (sub["dimension"] == dimension)
            ].groupby("abbr")["conditional_share_within_dimension"].mean().sort_values(ascending=False)
            listing = "、".join(f"{abbr}={value:.1%}" for abbr, value in frame.items())
            lines.append(f"  - {dimension}内部：{listing}。")
    noninformative = sub_dominance.loc[
        ~sub_dominance["dimension_spatially_informative"], ["district_name", "dimension"]
    ].drop_duplicates()
    if len(noninformative):
        summary = noninformative.groupby("dimension")["district_name"].nunique().to_dict()
        lines.append(
            f"- 区内无空间方差的维度计数：{summary}。这些维度在相应区内不能解释格点差异，份额记为0；"
            "这不等于该维度对区际风险水平没有作用。"
        )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            f"- 原始 FEI、FVI、FAI 在{len(config['scenarios'])}个情景中固定，但它们对区内空间格局的解释份额可因 H 足迹及维度间相关结构改变而变化。",
            "- 优势度分解在 log 风险尺度上进行，因为 HEVA 是正值乘法模型；log 变换保持风险高低顺序并使完整模型精确可加。",
            "- 份额是空间统计解释度，不是物理因果贡献、灾损归因或发生概率。格点存在空间自相关，因此不提供独立样本式显著性推断。",
            "- LMDI 已从主分析和主图移除；旧结果仅作为历史补充，不作为本研究机制证据。",
            "- SL/RDLS 方向采用 frame.pdf Table 2 的正向符号；论文正文存在负向表述冲突，必须作为限制保留。",
        ]
    )
    path = output / "results_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run(config_path: str | Path, overwrite: bool = False) -> dict:
    config = _load_config(config_path)
    static_path = prepare_static(config, overwrite=overwrite)
    hazard_paths = {
        scenario_id: extract_hazard(scenario_id, scenario, config, overwrite=overwrite)
        for scenario_id, scenario in config["scenarios"].items()
    }
    return compute_analysis(config, static_path, hazard_paths, overwrite=overwrite)
