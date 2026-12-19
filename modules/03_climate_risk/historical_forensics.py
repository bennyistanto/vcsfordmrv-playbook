"""Module 03 Historical Forensics: VPD, Gamma-MLE SPI-3/SPI-12, El Nino Replay & Fire Attribution.

Computes past-to-present hydrometeorological context from AOI-clipped ERA5-Land, CHIRPS,
MODIS MCD64A1 burned area, and optional PRIMS burn-scar / canal / peatland vectors:
- Vapor Pressure Deficit (VPD, kPa) via Magnus-Tetens saturation vapor pressure formula
  (with explicit Celsius domain guard; note monthly-mean VPD underestimates afternoon peak
  fire-weather VPD due to Jensen's inequality on convex e_s(T)).
- Standardized Precipitation Index (SPI-3 and SPI-12) via per-calendar-month Gamma MLE
  using Stagge et al. (2015) zero-rain midpoint adjustment (`q * 0.5` at x == 0; `q + (1-q)*G(x)`
  for x > 0), fitted strictly on pre-monitoring reference years when `baseline_end_year` is set.
- Strictly mutually exclusive, collectively exhaustive (MECE) 4-way fire-climate attribution
  (`drought_coincident`, `transitional_dry`, `non_drought`, `indeterminate_spi`) plus 1-month
  lagged SPI sensitivity and complete-year (`12/12` valid months) annual fire denominators.
- AOI-clipped spatial burn-scar forensics (mineral vs. peatland burn separation, area-weighted
  canal proximity, and PRIMS-vs-MCD64A1 2015-2019 under-detection ratio).

NOTE:
- Historical climate/fire outputs carry `compliance_level = "forensic_signal"`.
- MODIS MCD64A1 (500 m) omits small (<25 ha) agricultural/peat-edge ignitions and starts in
  Nov 2000 (missing months preserved as `NaN`; partial year 2000 excluded from annual means).
- Under Verra VCS Program Definitions, human-ignited fires in Indonesia cannot be auto-classified
  as unavoidable natural reversals; proponent/partner clearing, negligence, or failure to maintain
  committed fire mitigation constitutes an avoidable reversal (proponent liability), whereas
  third-party arson outside proponent control despite active mitigation requires forensic proof.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS
from scipy import stats
from shapely import make_valid
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box
from shapely.ops import unary_union


@dataclass(frozen=True)
class HistoricalClimateSummary:
    """Enriched monthly climate series and forensic attribution summary."""

    monthly_df: pd.DataFrame
    total_months: int
    missing_burn_months: int
    complete_fire_years: int
    partial_fire_years: list[int]
    monitoring_period_summary: dict[str, Any]
    el_nino_replay: dict[str, Any]
    fire_forensics: dict[str, Any]
    precip_source_agreement: dict[str, Any]
    observed_baseline_2000_2014: dict[str, float | None]
    spatial_burn_forensics: dict[str, Any] | None
    unmapped_burn_months: int = 0
    fire_season_unmapped_years: list[int] = field(default_factory=list)


# Calendar months whose SPI Gamma fit fell back to all years because the pre-monitoring baseline
# was too short (reported so the 'strictly pre-monitoring' claim can be checked).
SPI_FIT_FALLBACK_MONTHS: set[int] = set()

# MCD64A1 masks both unburned and unmapped pixels in BurnDate, so a month with too few valid
# observations (QA bit 1, e.g. under the Sep-Nov 2015 smoke haze) reads as 0 ha. Months whose
# valid-data share of land pixels falls below this threshold are treated as UNMAPPED (NaN), not
# as zero burn. The 50% cut-off and the Aug-Oct fire-season window are playbook choices.
MCD64A1_MIN_VALID_PCT: float = 50.0
FIRE_SEASON_MONTHS: tuple[int, ...] = (8, 9, 10)

def _finite_or_none(val: Any, digits: int = 4) -> float | None:
    """Return rounded float if finite, else None (strict RFC-8259 JSON safety)."""
    if val is None:
        return None
    fval = float(val)
    return round(fval, digits) if np.isfinite(fval) else None


def _extract_polygons_safe(geoms: gpd.GeoSeries) -> list[Polygon | MultiPolygon]:
    """Repair invalid geometries via make_valid and retain only non-empty polygonal parts."""
    out: list[Polygon | MultiPolygon] = []
    for g in geoms:
        if g is None or g.is_empty:
            continue
        fg = g if g.is_valid else make_valid(g)
        if isinstance(fg, (Polygon, MultiPolygon)):
            out.append(fg)
        elif isinstance(fg, GeometryCollection):
            polys = [p for p in fg.geoms if isinstance(p, (Polygon, MultiPolygon)) and not p.is_empty]
            if polys:
                out.append(polys[0] if len(polys) == 1 else unary_union(polys))
    return out


def compute_vpd_kpa(temp_c: np.ndarray, dewpoint_c: np.ndarray) -> np.ndarray:
    """Compute Vapor Pressure Deficit (kPa) via Magnus-Tetens saturation vapor pressure.

    Expects temperatures strictly in degrees Celsius (`-90 <= T <= 80 C`) to block silent Kelvin bugs.
    NOTE: Monthly-mean T & Td underestimate mean/peak daytime VPD due to convexity of e_s(T).
    """
    t = np.asarray(temp_c, dtype=float)
    td = np.asarray(dewpoint_c, dtype=float)
    valid = np.isfinite(t) & np.isfinite(td)
    if np.any(valid):
        if np.any((t[valid] > 80.0) | (t[valid] < -90.0)) or np.any((td[valid] > 80.0) | (td[valid] < -90.0)):
            raise ValueError(
                "Temperature/dewpoint values out of Celsius bounds [-90, 80]; check Kelvin conversion."
            )
    out = np.full(t.shape, np.nan, dtype=float)
    es = 0.6108 * np.exp((17.27 * t[valid]) / (t[valid] + 237.3))
    ea = 0.6108 * np.exp((17.27 * td[valid]) / (td[valid] + 237.3))
    out[valid] = np.maximum(0.0, es - ea)
    return out


def compute_gamma_spi(
    precip_series: pd.Series,
    months: pd.Series,
    *,
    scale_months: int = 3,
    years: pd.Series | None = None,
    baseline_end_year: int | None = None,
    min_positive_samples: int = 5,
) -> np.ndarray:
    """Compute Standardized Precipitation Index (SPI-k) via per-calendar-month Gamma MLE.

    Follows McKee et al. (1993) with Stagge et al. (2015) zero-rain midpoint adjustment:
        H(x) = q * 0.5                 if x == 0 (when 0 < q < 1)
        H(x) = q + (1 - q) * Gamma(x)  if x > 0
    When `years` and `baseline_end_year` are supplied, Gamma parameters are fitted strictly
    on the pre-monitoring baseline (`year <= baseline_end_year`) to prevent monitoring leakage.
    """
    if scale_months < 1:
        raise ValueError("scale_months must be >= 1.")
    vals_raw = precip_series.to_numpy(dtype=float)
    if np.any(np.isfinite(vals_raw) & (vals_raw < 0.0)):
        raise ValueError("Precipitation series contains negative values; refusing silent clamping.")

    rolling = precip_series.astype(float).rolling(window=scale_months, min_periods=scale_months).sum()
    roll_arr = rolling.to_numpy(dtype=float)
    month_arr = months.to_numpy(dtype=int)
    year_arr = years.to_numpy(dtype=int) if years is not None else None
    spi = np.full(len(precip_series), np.nan, dtype=float)

    for m in range(1, 13):
        all_idx = np.where((month_arr == m) & np.isfinite(roll_arr))[0]
        if len(all_idx) < min_positive_samples:
            continue

        if year_arr is not None and baseline_end_year is not None:
            fit_idx = all_idx[year_arr[all_idx] <= baseline_end_year]
            if len(fit_idx) < min_positive_samples:
                # NOTE: baseline too short for this calendar month; the Gamma fit falls back to ALL
                # years (monitoring period included), so this month is NOT strictly pre-monitoring.
                fit_idx = all_idx
                SPI_FIT_FALLBACK_MONTHS.add(int(m))
        else:
            fit_idx = all_idx

        fit_vals = roll_arr[fit_idx]
        eval_vals = roll_arr[all_idx]
        pos_fit = fit_vals[fit_vals > 0.0]
        q = float(np.mean(fit_vals == 0.0))

        if q >= 1.0:
            # All baseline months had zero precipitation -> dry bound
            probs = np.where(eval_vals == 0.0, 0.5, 0.999)
        elif len(pos_fit) < min_positive_samples or float(np.std(pos_fit)) < 1e-9:
            ranks = stats.rankdata(eval_vals)
            probs = (ranks - 0.375) / (len(eval_vals) + 0.25)
        else:
            shape, _, scale = stats.gamma.fit(pos_fit, floc=0.0)
            cdf_pos = stats.gamma.cdf(np.maximum(eval_vals, 0.0), shape, loc=0.0, scale=scale)
            probs = np.where(eval_vals == 0.0, q * 0.5, q + (1.0 - q) * cdf_pos)

        # Clamp to Stagge/WMO practical bounds (~ +/- 3.09 sigma -> [0.001, 0.999] or 1e-4 -> +/-3.72)
        probs_clamped = np.clip(probs, 1e-4, 1.0 - 1e-4)
        spi[all_idx] = stats.norm.ppf(probs_clamped)

    return spi


def analyze_spatial_burn_forensics(
    socio_layers_gdf: gpd.GeoDataFrame,
    *,
    aoi_bbox_wgs84: list[float] | None = None,
    aoi_total_area_ha: float | None = None,
    mcd64a1_2015_2019_burned_ha: float | None = None,
    prims_peat_gdf: gpd.GeoDataFrame | None = None,
    klhk_peat_gdf: gpd.GeoDataFrame | None = None,
    equal_area_crs: str = "EPSG:6933",
    local_metric_crs: str = "EPSG:32748",
    canal_proximity_m: float = 500.0,
) -> dict[str, Any] | None:
    """Clip PRIMS burn scars strictly to AOI, stratify mineral vs peat burn, and measure canal proximity."""
    if not CRS.from_user_input(equal_area_crs).is_projected or not CRS.from_user_input(local_metric_crs).is_projected:
        raise ValueError("equal_area_crs and local_metric_crs must both be projected CRSs.")
    if socio_layers_gdf is None or socio_layers_gdf.empty or "layer_type" not in socio_layers_gdf.columns:
        return None
    if socio_layers_gdf.crs is None:
        raise ValueError("socio_layers_gdf has no CRS defined.")

    burns_raw = socio_layers_gdf[socio_layers_gdf["layer_type"] == "burnscar_2015_2019"].copy()
    if burns_raw.empty:
        return None

    # Clip burn scars strictly to unbuffered AOI bbox so spatial extent matches MCD64A1 & aoi_total_area_ha
    burns_wgs = burns_raw.to_crs("EPSG:4326")
    burns_wgs = burns_wgs[burns_wgs.geometry.notna() & (~burns_wgs.geometry.is_empty)].copy()
    burns_wgs["geometry"] = burns_wgs.geometry.apply(lambda g: g if g.is_valid else make_valid(g))
    if aoi_bbox_wgs84 is not None:
        aoi_clip_gdf = gpd.GeoDataFrame(geometry=[box(*aoi_bbox_wgs84)], crs="EPSG:4326")
        burns_wgs = gpd.clip(burns_wgs, aoi_clip_gdf)
        burns_wgs = burns_wgs[burns_wgs.geometry.notna() & (~burns_wgs.geometry.is_empty)].copy()

    if burns_wgs.empty:
        return {
            "clipped_to_unbuffered_aoi": aoi_bbox_wgs84 is not None,
            "burnscar_feature_count": 0,
            "burnscar_union_area_ha": 0.0,
            "burnscar_on_peat_ha": 0.0,
            "burnscar_on_mineral_ha": 0.0,
            "burnscar_on_peat_pct": 0.0,
            "mineral_burnscar_pct_of_mineral_aoi": 0.0,
            "canal_proximity_threshold_m": canal_proximity_m,
            "median_dist_burnscar_to_canal_m": None,
            "burnscars_within_canal_proximity_area_pct": 0.0,
            "prims_to_mcd64a1_2015_2019_ratio": None,
        }

    burns_ea = burns_wgs.to_crs(equal_area_crs)
    burn_polys_ea = _extract_polygons_safe(burns_ea.geometry)
    if not burn_polys_ea:
        return None
    burn_union_ea = unary_union(burn_polys_ea)
    total_burn_ha = float(burn_union_ea.area / 10000.0)

    peat_polys_ea: list[Polygon | MultiPolygon] = []
    for pg in (prims_peat_gdf, klhk_peat_gdf):
        if pg is not None and not pg.empty:
            if pg.crs is None:
                raise ValueError("Peatland GeoDataFrame has no CRS defined.")
            pg_wgs = pg.to_crs("EPSG:4326")
            if aoi_bbox_wgs84 is not None:
                aoi_clip_gdf = gpd.GeoDataFrame(geometry=[box(*aoi_bbox_wgs84)], crs="EPSG:4326")
                pg_wgs = pg_wgs[pg_wgs.geometry.notna() & (~pg_wgs.geometry.is_empty)].copy()
                pg_wgs["geometry"] = pg_wgs.geometry.apply(lambda g: g if g.is_valid else make_valid(g))
                pg_wgs = gpd.clip(pg_wgs, aoi_clip_gdf)
            peat_polys_ea.extend(_extract_polygons_safe(pg_wgs.to_crs(equal_area_crs).geometry))

    peat_burn_ha: float | None = None
    mineral_burn_ha: float | None = None
    peat_burn_pct: float | None = None
    mineral_burn_pct_of_mineral_aoi: float | None = None
    if peat_polys_ea and total_burn_ha > 0:
        peat_union_ea = unary_union(peat_polys_ea)
        peat_burn_ha = float(burn_union_ea.intersection(peat_union_ea).area / 10000.0)
        mineral_burn_ha = max(0.0, total_burn_ha - peat_burn_ha)
        peat_burn_pct = round(min(100.0, 100.0 * peat_burn_ha / total_burn_ha), 2)
        if aoi_total_area_ha is not None and aoi_total_area_ha > 0:
            peat_aoi_ha = float(peat_union_ea.area / 10000.0)
            mineral_aoi_ha = max(aoi_total_area_ha - peat_aoi_ha, 0.0)
            if mineral_aoi_ha > 1.0:
                mineral_burn_pct_of_mineral_aoi = round(
                    min(100.0, 100.0 * mineral_burn_ha / mineral_aoi_ha), 2
                )

    canals = socio_layers_gdf[socio_layers_gdf["layer_type"] == "canal_network"].copy()
    canals = canals[canals.geometry.notna() & (~canals.geometry.is_empty)].copy()
    median_dist_to_canal_m: float | None = None
    burns_near_canal_area_pct: float | None = None
    if not canals.empty:
        canals_m = canals.to_crs(local_metric_crs)
        canals_clean_s = gpd.GeoSeries(
            [g if g.is_valid else make_valid(g) for g in canals_m.geometry],
            crs=local_metric_crs,
        )
        burns_m = burns_wgs.to_crs(local_metric_crs)
        # Exact nearest-canal distance via spatial index (fast even when socio_layers spans 10 km buffer)
        idx_b, idx_c = canals_clean_s.sindex.nearest(burns_m.geometry, return_all=False)
        dists = np.array(
            [
                float(burns_m.geometry.iloc[b_i].distance(canals_clean_s.iloc[c_i]))
                for b_i, c_i in zip(idx_b, idx_c)
            ],
            dtype=float,
        )
        median_dist_to_canal_m = _finite_or_none(np.median(dists), 1)
        if total_burn_ha > 0:
            # Only canals within canal_proximity_m of burns can overlap burn_union_ea
            burn_env_m = unary_union(burns_m.geometry).envelope.buffer(canal_proximity_m + 50.0)
            cand_idx = list(canals_clean_s.sindex.query(burn_env_m, predicate="intersects"))
            if cand_idx:
                near_canals = canals_clean_s.iloc[cand_idx].intersection(burn_env_m)
                near_canals = near_canals[~near_canals.is_empty].explode(index_parts=False)
                if len(near_canals):
                    canal_buf_m = unary_union(near_canals.buffer(canal_proximity_m, resolution=6).tolist())
                    canal_buf_ea = (
                        gpd.GeoSeries([canal_buf_m], crs=local_metric_crs)
                        .to_crs(equal_area_crs)
                        .iloc[0]
                    )
                    near_area_ha = float(burn_union_ea.intersection(canal_buf_ea).area / 10000.0)
                    burns_near_canal_area_pct = round(min(100.0, 100.0 * near_area_ha / total_burn_ha), 2)
                else:
                    burns_near_canal_area_pct = 0.0
            else:
                burns_near_canal_area_pct = 0.0

    prims_vs_mcd_ratio = (
        round(total_burn_ha / mcd64a1_2015_2019_burned_ha, 2)
        if (mcd64a1_2015_2019_burned_ha is not None and mcd64a1_2015_2019_burned_ha > 1.0)
        else None
    )

    return {
        "clipped_to_unbuffered_aoi": aoi_bbox_wgs84 is not None,
        "burnscar_feature_count": int(len(burns_wgs)),
        "burnscar_union_area_ha": round(total_burn_ha, 2),
        "burnscar_on_peat_ha": _finite_or_none(peat_burn_ha, 2),
        "burnscar_on_mineral_ha": _finite_or_none(mineral_burn_ha, 2),
        "burnscar_on_peat_pct": peat_burn_pct,
        "mineral_burnscar_pct_of_mineral_aoi": mineral_burn_pct_of_mineral_aoi,
        "canal_proximity_threshold_m": canal_proximity_m,
        "median_dist_burnscar_to_canal_m": median_dist_to_canal_m,
        "burnscars_within_canal_proximity_area_pct": burns_near_canal_area_pct,
        "mcd64a1_2015_2019_burned_ha": _finite_or_none(mcd64a1_2015_2019_burned_ha, 2),
        "prims_to_mcd64a1_2015_2019_ratio": prims_vs_mcd_ratio,
    }


def analyze_historical_climate_and_fire(
    hist_df: pd.DataFrame,
    *,
    aoi_total_area_ha: float,
    aoi_bbox_wgs84: list[float] | None = None,
    monitoring_start: str = "2024-01",
    monitoring_end: str = "2025-12",
    el_nino_years: tuple[int, ...] | list[int] = (2015, 2019, 2023),
    socio_layers_gdf: gpd.GeoDataFrame | None = None,
    prims_peat_gdf: gpd.GeoDataFrame | None = None,
    klhk_peat_gdf: gpd.GeoDataFrame | None = None,
    equal_area_crs: str = "EPSG:6933",
    local_metric_crs: str = "EPSG:32748",
    canal_proximity_m: float = 500.0,
) -> HistoricalClimateSummary:
    """Compute VPD, baseline-fitted Gamma SPI-3/SPI-12, El Nino replay, and MECE fire forensics."""
    if aoi_total_area_ha <= 0.0:
        raise ValueError(f"aoi_total_area_ha must be strictly positive; got {aoi_total_area_ha}.")
    required_cols = {
        "year_month",
        "chirps_precip_mm",
        "era5_precip_mm",
        "era5_temp_2m_c",
        "era5_dewpoint_2m_c",
        "mcd64a1_burned_ha",
    }
    missing = required_cols - set(hist_df.columns)
    if missing:
        raise ValueError(f"Historical climate DataFrame missing required columns: {sorted(missing)}")

    df = hist_df.sort_values("year_month").reset_index(drop=True).copy()
    if df["year_month"].duplicated().any():
        raise ValueError("Duplicate year_month timestamps found in historical climate table.")

    dt = pd.to_datetime(df["year_month"] + "-01")
    month_ord = dt.dt.year * 12 + dt.dt.month
    if len(month_ord) > 1 and not np.all(np.diff(month_ord.to_numpy()) == 1):
        raise ValueError("Historical climate time series must have contiguous monthly timestamps for SPI.")

    df["year"] = dt.dt.year
    df["month"] = dt.dt.month

    # Product availability (MCD64A1 image exists) vs. mappability (enough valid observations)
    df["mcd64a1_product_available"] = df["mcd64a1_burned_ha"].notna()
    if "mcd64a1_valid_data_pct" in df.columns:
        valid_pct = pd.to_numeric(df["mcd64a1_valid_data_pct"], errors="coerce")
        df["mcd64a1_unmapped"] = df["mcd64a1_product_available"] & (valid_pct < MCD64A1_MIN_VALID_PCT)
    else:
        df["mcd64a1_unmapped"] = False
    df.loc[df["mcd64a1_unmapped"], "mcd64a1_burned_ha"] = np.nan

    # Fit climatology strictly on pre-monitoring baseline years (prevents monitoring leakage)
    mon_start_year = int(monitoring_start[:4])
    baseline_end_year = mon_start_year - 1 if (df["year"] < mon_start_year).sum() >= 60 else None

    df["vpd_kpa"] = compute_vpd_kpa(df["era5_temp_2m_c"].to_numpy(), df["era5_dewpoint_2m_c"].to_numpy())
    base_mask = (df["year"] <= baseline_end_year) if baseline_end_year is not None else pd.Series(True, index=df.index)
    vpd_stats = df.loc[base_mask].groupby("month")["vpd_kpa"].agg(["mean", "std"])
    df["vpd_zscore"] = [
        ((v - vpd_stats.loc[m, "mean"]) / vpd_stats.loc[m, "std"])
        if (m in vpd_stats.index and np.isfinite(v) and np.isfinite(vpd_stats.loc[m, "std"]) and vpd_stats.loc[m, "std"] > 1e-9)
        else np.nan
        for v, m in zip(df["vpd_kpa"], df["month"])
    ]

    df["spi_3"] = compute_gamma_spi(
        df["chirps_precip_mm"], df["month"], scale_months=3, years=df["year"], baseline_end_year=baseline_end_year
    )
    df["spi_12"] = compute_gamma_spi(
        df["chirps_precip_mm"], df["month"], scale_months=12, years=df["year"], baseline_end_year=baseline_end_year
    )
    df["spi_3_lag1_min"] = np.fmin(df["spi_3"], df["spi_3"].shift(1))

    # Strict MECE 4-way fire-climate partition (sum of buckets == total_burned_ha_observed)
    df["drought_moderate_or_worse"] = (df["spi_3"] <= -1.0) | (df["vpd_zscore"] >= 1.0)
    df["drought_severe"] = df["spi_3"] <= -1.5

    burn_valid = df["mcd64a1_burned_ha"].notna()
    missing_burn_months = int((~df["mcd64a1_product_available"]).sum())
    unmapped_burn_months = int(df["mcd64a1_unmapped"].sum())
    is_drought = burn_valid & df["drought_moderate_or_worse"]
    is_transitional = burn_valid & (~df["drought_moderate_or_worse"]) & df["spi_3"].notna() & (df["spi_3"] <= -0.5)
    is_non_drought = burn_valid & (~df["drought_moderate_or_worse"]) & df["spi_3"].notna() & (df["spi_3"] > -0.5)
    is_indeterminate = burn_valid & (~df["drought_moderate_or_worse"]) & df["spi_3"].isna()

    df["fire_climate_bucket"] = np.where(
        ~burn_valid,
        "missing_burn_data",
        np.where(
            is_drought,
            "drought_coincident",
            np.where(is_transitional, "transitional_dry", np.where(is_non_drought, "non_drought", "indeterminate_spi")),
        ),
    )
    df["non_drought_fire_flag"] = is_non_drought & (df["mcd64a1_burned_ha"] > 0.0)

    # Monitoring-period summary
    mon = df[(df["year_month"] >= monitoring_start) & (df["year_month"] <= monitoring_end)]
    monitoring_summary = {
        "window": f"{monitoring_start}..{monitoring_end}",
        "months": int(len(mon)),
        "mean_temp_c": _finite_or_none(mon["era5_temp_2m_c"].mean(), 2) if len(mon) else None,
        "mean_vpd_kpa": _finite_or_none(mon["vpd_kpa"].mean(), 3) if len(mon) else None,
        "min_spi_3": _finite_or_none(mon["spi_3"].min(), 3) if mon["spi_3"].notna().any() else None,
        "drought_months_spi3_le_neg1": int((mon["spi_3"] <= -1.0).sum()),
        # Same drought rule as the MECE partition above (SPI-3 <= -1.0 OR VPD z >= 1.0)
        "drought_months_spi_or_vpd_rule": int(mon["drought_moderate_or_worse"].fillna(False).sum()),
        "burned_ha_in_drought_rule_months": _finite_or_none(
            mon.loc[mon["drought_moderate_or_worse"].fillna(False), "mcd64a1_burned_ha"].sum(min_count=1), 2
        )
        if mon["mcd64a1_burned_ha"].notna().any()
        else None,
        "total_burned_ha": _finite_or_none(mon["mcd64a1_burned_ha"].sum(min_count=1), 2)
        if mon["mcd64a1_burned_ha"].notna().any()
        else None,
    }

    # Annual aggregation separating complete 12-month fire years from partial years (e.g., year 2000)
    annual = (
        df.groupby("year")
        .agg(
            annual_precip_mm=("chirps_precip_mm", "sum"),
            min_spi_3=("spi_3", "min"),
            max_vpd_kpa=("vpd_kpa", "max"),
            valid_burn_months=("mcd64a1_product_available", lambda s: int(s.sum())),
            unmapped_months=("mcd64a1_unmapped", lambda s: int(s.sum())),
            burned_ha=("mcd64a1_burned_ha", lambda s: s.sum(min_count=1)),
        )
        .reset_index()
    )
    season_unmapped = (
        df[df["month"].isin(FIRE_SEASON_MONTHS)].groupby("year")["mcd64a1_unmapped"].any()
    )
    annual["fire_season_unmapped"] = annual["year"].map(season_unmapped).fillna(False).astype(bool)
    fire_season_unmapped_years = [int(y) for y in annual.loc[annual["fire_season_unmapped"], "year"]]
    complete_fire = annual[annual["valid_burn_months"] == 12].copy()
    partial_fire_years = [int(y) for y in annual.loc[annual["valid_burn_months"] < 12, "year"].tolist()]

    present_en = [int(y) for y in el_nino_years if int(y) in set(annual["year"].astype(int))]
    en_rows = annual[annual["year"].isin(present_en)]
    non_en_rows = annual[~annual["year"].isin(present_en)]

    burn_ref = complete_fire if not complete_fire.empty else annual
    worst_year_row = burn_ref.loc[burn_ref["burned_ha"].idxmax()] if burn_ref["burned_ha"].notna().any() else None
    worst_burn_ha = float(worst_year_row["burned_ha"]) if worst_year_row is not None else 0.0
    worst_burn_pct = round(100.0 * worst_burn_ha / aoi_total_area_ha, 3)

    el_nino_replay = {
        "el_nino_years_requested": [int(y) for y in el_nino_years],
        "el_nino_years_evaluated": present_en,
        "el_nino_mean_min_spi3": _finite_or_none(en_rows["min_spi_3"].mean(), 3) if en_rows["min_spi_3"].notna().any() else None,
        "non_el_nino_mean_min_spi3": _finite_or_none(non_en_rows["min_spi_3"].mean(), 3) if non_en_rows["min_spi_3"].notna().any() else None,
        "el_nino_mean_max_vpd_kpa": _finite_or_none(en_rows["max_vpd_kpa"].mean(), 3) if len(en_rows) else None,
        "el_nino_mean_burned_ha": _finite_or_none(en_rows["burned_ha"].mean(), 2) if en_rows["burned_ha"].notna().any() else None,
        "worst_historical_burn_year": int(worst_year_row["year"]) if worst_year_row is not None else None,
        "worst_historical_burn_ha": round(worst_burn_ha, 2),
        "worst_historical_burn_pct_of_aoi": worst_burn_pct,
        "severe_drought_years_count": int((annual["min_spi_3"] <= -1.5).sum()),
        "total_climate_years": int(len(annual)),
        "complete_fire_years": int(len(complete_fire)),
        "partial_fire_years": partial_fire_years,
        "mcd64a1_min_valid_pct_threshold": MCD64A1_MIN_VALID_PCT,
        "fire_season_months": list(FIRE_SEASON_MONTHS),
        "years_with_unmapped_fire_season_month": fire_season_unmapped_years,
        "el_nino_years_with_unmapped_fire_season_month": [y for y in present_en if y in fire_season_unmapped_years],
        "note": (
            "Annual burned_ha sums only MAPPED months; months with < "
            f"{MCD64A1_MIN_VALID_PCT:.0f}% MCD64A1 valid data are excluded (unmapped, not zero). Years listed in "
            "years_with_unmapped_fire_season_month are lower bounds."
        ),
    }

    # MECE fire attribution totals
    total_burned_ha = float(df.loc[burn_valid, "mcd64a1_burned_ha"].sum())
    drought_burned_ha = float(df.loc[is_drought, "mcd64a1_burned_ha"].sum())
    transitional_burned_ha = float(df.loc[is_transitional, "mcd64a1_burned_ha"].sum())
    non_drought_burned_ha = float(df.loc[is_non_drought, "mcd64a1_burned_ha"].sum())
    indet_burned_ha = float(df.loc[is_indeterminate, "mcd64a1_burned_ha"].sum())

    # 1-month lagged SPI sensitivity check
    lag1_non_drought_mask = (
        burn_valid & (~df["drought_moderate_or_worse"]) & df["spi_3_lag1_min"].notna() & (df["spi_3_lag1_min"] > -0.5)
    )
    lag1_non_drought_ha = float(df.loc[lag1_non_drought_mask, "mcd64a1_burned_ha"].sum())

    non_drought_share_pct = round(100.0 * non_drought_burned_ha / total_burned_ha, 2) if total_burned_ha > 0 else 0.0
    lag1_non_drought_share_pct = round(100.0 * lag1_non_drought_ha / total_burned_ha, 2) if total_burned_ha > 0 else 0.0

    fire_years_with_burn = int((burn_ref["burned_ha"].fillna(0.0) > 0.0).sum())
    denom_fire_years = max(len(burn_ref), 1)
    fire_forensics = {
        "total_burned_ha_observed": round(total_burned_ha, 2),
        "mean_annual_burned_ha_complete_years": _finite_or_none(burn_ref["burned_ha"].mean(), 2)
        if burn_ref["burned_ha"].notna().any()
        else 0.0,
        "years_with_detected_burn": fire_years_with_burn,
        "complete_fire_years_evaluated": int(len(burn_ref)),
        "fire_return_frequency_pct_years": round(100.0 * fire_years_with_burn / denom_fire_years, 1),
        "drought_coincident_burned_ha": round(drought_burned_ha, 2),
        "transitional_dry_burned_ha": round(transitional_burned_ha, 2),
        "non_drought_burned_ha": round(non_drought_burned_ha, 2),
        "indeterminate_spi_burned_ha": round(indet_burned_ha, 2),
        "non_drought_burn_share_pct": non_drought_share_pct,
        "lag1_non_drought_burn_share_pct": lag1_non_drought_share_pct,
    }

    # CHIRPS vs ERA5-Land precipitation agreement (raw AND deseasonalized anomaly correlation)
    both_pr = df[["month", "chirps_precip_mm", "era5_precip_mm"]].dropna().copy()
    pr_corr = None
    anom_corr = None
    if len(both_pr) >= 12 and both_pr["chirps_precip_mm"].std() > 1e-9 and both_pr["era5_precip_mm"].std() > 1e-9:
        pr_corr = _finite_or_none(both_pr["chirps_precip_mm"].corr(both_pr["era5_precip_mm"]), 3)
        both_pr["c_anom"] = both_pr["chirps_precip_mm"] - both_pr.groupby("month")["chirps_precip_mm"].transform("mean")
        both_pr["e_anom"] = both_pr["era5_precip_mm"] - both_pr.groupby("month")["era5_precip_mm"].transform("mean")
        if both_pr["c_anom"].std() > 1e-9 and both_pr["e_anom"].std() > 1e-9:
            anom_corr = _finite_or_none(both_pr["c_anom"].corr(both_pr["e_anom"]), 3)

    chirps_mean = float(both_pr["chirps_precip_mm"].mean()) if len(both_pr) else 0.0
    era5_mean = float(both_pr["era5_precip_mm"].mean()) if len(both_pr) else 0.0
    rel_bias_pct = _finite_or_none(100.0 * (era5_mean - chirps_mean) / chirps_mean, 2) if chirps_mean > 1e-6 else None
    precip_agreement = {
        "chirps_mean_monthly_mm": round(chirps_mean, 2),
        "era5_mean_monthly_mm": round(era5_mean, 2),
        "pearson_r_raw": pr_corr,
        "pearson_r_deseasonalized_anomaly": anom_corr,
        "era5_vs_chirps_bias_pct": rel_bias_pct,
    }

    # Overlapping 2000-2014 observed baseline for CCKP CMIP6 bias check (ST-03-CMIP6-BASELINE-BIAS)
    obs_00_14 = df[(df["year"] >= 2000) & (df["year"] <= 2014)]
    obs_baseline = {
        "period": "2000-2014",
        "era5_mean_temp_c": _finite_or_none(obs_00_14["era5_temp_2m_c"].mean(), 2) if len(obs_00_14) else None,
        "chirps_mean_annual_precip_mm": _finite_or_none(
            obs_00_14.groupby("year")["chirps_precip_mm"].sum().mean(), 1
        )
        if len(obs_00_14)
        else None,
    }

    mcd_15_19 = df[(df["year"] >= 2015) & (df["year"] <= 2019)]["mcd64a1_burned_ha"].sum(min_count=1)
    mcd_15_19_val = float(mcd_15_19) if pd.notna(mcd_15_19) else None

    spatial_burn = analyze_spatial_burn_forensics(
        socio_layers_gdf,
        aoi_bbox_wgs84=aoi_bbox_wgs84,
        aoi_total_area_ha=aoi_total_area_ha,
        mcd64a1_2015_2019_burned_ha=mcd_15_19_val,
        prims_peat_gdf=prims_peat_gdf,
        klhk_peat_gdf=klhk_peat_gdf,
        equal_area_crs=equal_area_crs,
        local_metric_crs=local_metric_crs,
        canal_proximity_m=canal_proximity_m,
    )

    return HistoricalClimateSummary(
        monthly_df=df,
        total_months=int(len(df)),
        missing_burn_months=missing_burn_months,
        complete_fire_years=int(len(complete_fire)),
        partial_fire_years=partial_fire_years,
        monitoring_period_summary=monitoring_summary,
        el_nino_replay=el_nino_replay,
        fire_forensics=fire_forensics,
        precip_source_agreement=precip_agreement,
        observed_baseline_2000_2014=obs_baseline,
        spatial_burn_forensics=spatial_burn,
        unmapped_burn_months=unmapped_burn_months,
        fire_season_unmapped_years=fire_season_unmapped_years,
    )
