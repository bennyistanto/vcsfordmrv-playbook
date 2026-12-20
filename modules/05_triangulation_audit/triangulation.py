"""Module 05 Triangulation Engine: Canonical 250 m Multi-Attribute Audit Grid & EO x Climate x Socio Conflict Scoring.

Architectural Separation (Zero-MAUP Compromise):
- Native-resolution pipelines in Modules 01-04 compute all Verra VCS v5 legal areas,
  Peatland Screening Gate exclusions, EO matching/Olofsson statistics, climate anomalies,
  and tenure overlaps.
- This module projects heterogeneous EO (15-30 m), Climate/Fire (burn scars, canals, peat
  edges), and Socio-Economic (Kemenhut Kawasan Hutan 2025, PRIMS concessions, KLHK 2024 land
  cover, WorldPop 100 m, OSM roads/waterways) layers onto a canonical **250 m x 250 m
  (6.25 ha nominal UTM)** regular metric grid (`EPSG:32748`) strictly for cross-domain
  conflict detection, VVB risk-based field targeting, and interactive browser visualization.

NOTE (Verra Methodological Honesty & Proxy Caveats):
- Domain weights, within-domain sub-score weights and tier thresholds are playbook heuristics (no published source
  or calibration); Chapter 05 exposes the domain weights as sliders.
- All triangulation grid scores and conflict flags carry ``compliance_level = "forensic_signal"``
  and NEVER replace native-resolution Verra area accounting or independent VVB ground audits.
- ``meta_ch_m``, ``gem15_ndsm_m``, ``hansen_tc_pct``, ``si_2023/2024``, and ``worldpop_2024``
  are uncalibrated global/medium-resolution ``screening_proxy`` / ``forensic_signal`` inputs.
- Per-cell ``leakage_pressure_index`` [0, 1] is a heuristic surrounding-frontier spatial proxy
  and NOT an official Verra **VMD0054** foregone-production leakage deduction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject
from scipy.ndimage import distance_transform_edt
from shapely.geometry import box

from adapters.base import extract_homogeneous_geometries, sanitize_geometries
from adapters.indonesia.adapter import (
    KLHK_ANTHROPOGENIC_CODES,
    KLHK_LIVELIHOOD_DISPLACEMENT_CODES,
    KLHK_NATURAL_FOREST_CODES,
    KLHK_SWIDDEN_FALLOW_GRAZING_CODES,
    extract_klhk_landcover_codes,
)

# Canonical integer codes for Kawasan Hutan 2025 on the 250 m grid
KH_CODE_TO_INT = {
    "UNCLASSIFIED": 0,
    "APL": 1,
    "HP": 2,
    "HPT": 3,
    "HPK": 4,
    "HL": 5,
    "TAHURA": 6,
    "HK": 7,
    "WATER": 8,
    "OTHER": 9,
}
INT_TO_KH_CODE = {v: k for k, v in KH_CODE_TO_INT.items()}

# KLHK 2024 industrial/estate monoculture classes (Hutan Tanaman 2006 + Perkebunan 2010)
KLHK_MONOCULTURE_CODES = {2006, 2010}
# Managed-forest (wood production) proxy, same class as Module 01 `validator.KLHK_MANAGED_FOREST_CLASSES`
# (VM0047 v1.1 Sec 4.4.1(1)); code 2006 is the fallback when the class-name column is absent.
KLHK_MANAGED_FOREST_CLASSES = ("Hutan Tanaman",)
KLHK_MANAGED_FOREST_CODES = {2006}
# KLHK 2024 smallholder dryland-agriculture / mixed shrub mosaic (flagged in Module 02 ST-02-MONOCULTURE)
KLHK_SMALLHOLDER_MOSAIC_CODES = {20091, 20092}


def _block_mean_2d(fine_arr: np.ndarray, factor: int) -> np.ndarray:
    """Exact block-mean downsampling from (ny*factor, nx*factor) to (ny, nx)."""
    ny = fine_arr.shape[0] // factor
    nx = fine_arr.shape[1] // factor
    trimmed = fine_arr[: ny * factor, : nx * factor]
    return trimmed.reshape(ny, factor, nx, factor).mean(axis=(1, 3))


def _block_min_2d(fine_arr: np.ndarray, factor: int) -> np.ndarray:
    """Exact block-min downsampling from (ny*factor, nx*factor) to (ny, nx)."""
    ny = fine_arr.shape[0] // factor
    nx = fine_arr.shape[1] // factor
    trimmed = fine_arr[: ny * factor, : nx * factor]
    return trimmed.reshape(ny, factor, nx, factor).min(axis=(1, 3))


def _block_mode_int_2d(fine_arr: np.ndarray, factor: int, fill_val: int = 0) -> np.ndarray:
    """True area-majority mode downsampling on a fine integer sub-grid."""
    ny = fine_arr.shape[0] // factor
    nx = fine_arr.shape[1] // factor
    blocks = fine_arr[: ny * factor, : nx * factor].reshape(ny, factor, nx, factor)
    flat = blocks.transpose(0, 2, 1, 3).reshape(ny * nx, factor * factor)
    # Fast vectorized mode over small integer code sets
    uniq = np.unique(flat)
    if uniq.size == 0:
        return np.full((ny, nx), fill_val, dtype=np.int32)
    counts = np.stack([(flat == u).sum(axis=1) for u in uniq], axis=1)
    # Prefer non-fill classes when a cell has any valid cover, break ties deterministically
    best_idx = np.argmax(counts, axis=1)
    out = uniq[best_idx].reshape(ny, nx).astype(np.int32)
    return out


def _rasterize_fraction_pct(
    gdf_metric: gpd.GeoDataFrame | None,
    *,
    fine_shape: tuple[int, int],
    fine_transform: Any,
    sub_factor: int,
) -> np.ndarray:
    """Rasterize polygonal geometries at fine sub-grid and return exact [0, 100]% area per coarse cell."""
    ny = fine_shape[0] // sub_factor
    nx = fine_shape[1] // sub_factor
    if gdf_metric is None or gdf_metric.empty:
        return np.zeros((ny, nx), dtype=np.float32)
    poly_gdf = extract_homogeneous_geometries(gdf_metric, "polygon")
    if poly_gdf is None or poly_gdf.empty:
        return np.zeros((ny, nx), dtype=np.float32)
    mask = rasterize(
        [(geom, 1) for geom in poly_gdf.geometry if geom is not None and not geom.is_empty],
        out_shape=fine_shape,
        transform=fine_transform,
        fill=0,
        dtype=np.uint8,
        all_touched=False,
    )
    return np.clip(_block_mean_2d(mask.astype(np.float32), sub_factor) * 100.0, 0.0, 100.0).astype(np.float32)


def _rasterize_area_mode_int(
    gdf_metric: gpd.GeoDataFrame | None,
    value_col: str,
    *,
    fine_shape: tuple[int, int],
    fine_transform: Any,
    sub_factor: int,
    fill_val: int = 0,
) -> np.ndarray:
    """Rasterize integer class codes on the fine sub-grid and aggregate by true area-majority mode."""
    ny = fine_shape[0] // sub_factor
    nx = fine_shape[1] // sub_factor
    if gdf_metric is None or gdf_metric.empty or value_col not in gdf_metric.columns:
        return np.full((ny, nx), fill_val, dtype=np.int32)
    poly_gdf = extract_homogeneous_geometries(gdf_metric, "polygon")
    if poly_gdf is None or poly_gdf.empty:
        return np.full((ny, nx), fill_val, dtype=np.int32)
    shapes = [
        (geom, int(val))
        for geom, val in zip(poly_gdf.geometry, pd.to_numeric(poly_gdf[value_col], errors="coerce").fillna(fill_val))
        if geom is not None and not geom.is_empty
    ]
    if not shapes:
        return np.full((ny, nx), fill_val, dtype=np.int32)
    fine_int = rasterize(
        shapes,
        out_shape=fine_shape,
        transform=fine_transform,
        fill=fill_val,
        dtype=np.int32,
        all_touched=False,
    )
    return _block_mode_int_2d(fine_int, sub_factor, fill_val=fill_val)


def _padded_distance_to_features_m(
    gdf_metric: gpd.GeoDataFrame | None,
    *,
    target_dim: str,
    origin_x: float,
    top_y: float,
    fine_shape: tuple[int, int],
    fine_res_m: float,
    sub_factor: int,
    pad_m: float = 5000.0,
    max_cap_m: float = 25_000.0,
) -> np.ndarray:
    """Compute minimum Euclidean distance (m) via padded EDT so AOI border cells see buffered features."""
    ny = fine_shape[0] // sub_factor
    nx = fine_shape[1] // sub_factor
    if gdf_metric is None or gdf_metric.empty:
        return np.full((ny, nx), max_cap_m, dtype=np.float32)
    clean_gdf = extract_homogeneous_geometries(gdf_metric, target_dim)
    if clean_gdf is None or clean_gdf.empty:
        return np.full((ny, nx), max_cap_m, dtype=np.float32)

    pad_px = int(np.ceil(pad_m / fine_res_m))
    pad_shape = (fine_shape[0] + 2 * pad_px, fine_shape[1] + 2 * pad_px)
    pad_transform = from_origin(
        origin_x - pad_px * fine_res_m,
        top_y + pad_px * fine_res_m,
        fine_res_m,
        fine_res_m,
    )
    mask = rasterize(
        [(geom, 1) for geom in clean_gdf.geometry if geom is not None and not geom.is_empty],
        out_shape=pad_shape,
        transform=pad_transform,
        fill=0,
        dtype=np.uint8,
        all_touched=(target_dim == "line"),
    )
    if not np.any(mask):
        return np.full((ny, nx), max_cap_m, dtype=np.float32)
    dist_pad = distance_transform_edt(mask == 0).astype(np.float32) * float(fine_res_m)
    dist_fine = dist_pad[pad_px : pad_px + fine_shape[0], pad_px : pad_px + fine_shape[1]]
    dist_coarse = _block_min_2d(dist_fine, sub_factor)
    return np.clip(dist_coarse, 0.0, max_cap_m).astype(np.float32)


def _reproject_raster_band_to_grid(
    raster_path: Path | None,
    band_index: int,
    *,
    dst_shape: tuple[int, int],
    dst_transform: Any,
    dst_crs: str,
    resampling: Resampling = Resampling.average,
    scale_factor: float = 1.0,
    valid_min: float | None = None,
    valid_max: float | None = None,
) -> np.ndarray:
    """Reproject a single raster band onto the canonical metric grid, applying `scale_factor` BEFORE clipping."""
    out = np.full(dst_shape, np.nan, dtype=np.float32)
    if raster_path is None or not raster_path.exists():
        return out
    with rasterio.open(raster_path) as src:
        if band_index < 1 or band_index > src.count:
            return out
        raw = src.read(band_index).astype(np.float32)
        src_nodata = src.nodata
        if src_nodata is not None and np.isfinite(src_nodata):
            raw = np.where(np.isclose(raw, float(src_nodata)), np.nan, raw)
        if scale_factor != 1.0:
            raw = raw * np.float32(scale_factor)
        if valid_min is not None:
            raw = np.where(raw < valid_min, np.nan, raw)
        if valid_max is not None:
            raw = np.where(raw > valid_max, np.nan, raw)
        reproject(
            source=raw,
            destination=out,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            src_nodata=np.nan,
            dst_nodata=np.nan,
            resampling=resampling,
        )
    return out


def compute_weighted_conflict_scores(
    df: pd.DataFrame,
    *,
    w_eo: float = 1.0 / 3.0,
    w_climate: float = 1.0 / 3.0,
    w_socio: float = 1.0 / 3.0,
) -> pd.DataFrame:
    """Compute normalized composite risk score & non-compensatory VVB priority tiers.

    Anti-compensatory & Specificity-Calibrated Tier Logic:
    - ``EXCLUDED_PEAT``: any cell with mapped ``peat_union_pct > 0`` (excluded from mineral-soil ARR).
    - **Hard Single-Domain Red-Line Gate:** a mineral cell hitting a fatal single-domain disqualifier
      (statutory protected forest >0%, SK Pelepasan >0%, HPK >0%, in-parcel concession >=20%,
      or positive EO greening on >=50% monoculture) can NEVER be downgraded to ``P3_ROUTINE``.
    - ``P1_CRITICAL``: selective top-priority mineral stratum (~15-30% target) combining severe
      composite risk (`>=0.52`), OR true cross-domain contradiction with elevated risk (`>=0.44`),
      OR hard single-domain red-line with `>=0.42` composite risk (the threshold the code applies below).
    - ``P2_ELEVATED``: moderate composite risk (`>=0.30`), OR any hard red-line below P1, OR
      mineral-peat edge `<250 m` requiring soil-auger check.
    - ``P3_ROUTINE``: genuinely low-conflict mineral strata (preserves unbiased audit coverage).
    """
    w_sum = float(w_eo + w_climate + w_socio)
    if w_sum <= 0.0:
        raise ValueError("Domain weights must sum to a positive value.")
    we, wc, ws = float(w_eo) / w_sum, float(w_climate) / w_sum, float(w_socio) / w_sum

    out = df.copy()
    eo_s = pd.to_numeric(out["eo_conflict_score"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    cl_s = pd.to_numeric(out["climate_fire_conflict_score"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    so_s = pd.to_numeric(out["socio_safeguard_conflict_score"], errors="coerce").fillna(0.0).clip(0.0, 1.0)

    comp_raw = (we * eo_s + wc * cl_s + ws * so_s).clip(0.0, 1.0)
    out["_composite_raw"] = comp_raw
    out["composite_risk_score"] = comp_raw.round(4)

    is_peat = pd.to_numeric(out["peat_union_pct"], errors="coerce").fillna(0.0) > 0.0
    has_disagree = out["cross_domain_disagreement_flag"].fillna(False).astype(bool)
    has_redline = (
        out["single_domain_redline_flag"].fillna(False).astype(bool)
        if "single_domain_redline_flag" in out.columns
        else pd.Series(False, index=out.index)
    )
    near_peat_edge = (
        out["near_peat_edge_250m"].fillna(False).astype(bool)
        if "near_peat_edge_250m" in out.columns
        else pd.Series(False, index=out.index)
    )

    is_p1 = (
        (comp_raw >= 0.52)
        | (has_disagree & (comp_raw >= 0.44))
        | (has_redline & (comp_raw >= 0.42))
    )
    is_p2 = (~is_p1) & ((comp_raw >= 0.30) | has_redline | near_peat_edge)

    tiers = np.where(
        is_peat,
        "EXCLUDED_PEAT",
        np.where(is_p1, "P1_CRITICAL", np.where(is_p2, "P2_ELEVATED", "P3_ROUTINE")),
    )
    out["vvb_priority_tier"] = tiers
    return out


def build_canonical_audit_grid_250m(
    bbox_wgs84: list[float],
    *,
    cell_size_m: float = 250.0,
    sub_factor: int = 5,
    metric_crs: str = "EPSG:32748",
    peat_edge_warn_m: float = 250.0,
    prims_peat_gdf: gpd.GeoDataFrame | None = None,
    klhk_peat_gdf: gpd.GeoDataFrame | None = None,
    kawasan_hutan_gdf: gpd.GeoDataFrame | None = None,
    prims_socio_gdf: gpd.GeoDataFrame | None = None,
    klhk_landcover_gdf: gpd.GeoDataFrame | None = None,
    osm_network_gdf: gpd.GeoDataFrame | None = None,
    podes_desa_gdf: gpd.GeoDataFrame | None = None,
    project_parcels_gdf: gpd.GeoDataFrame | None = None,
    matched_plots_gdf: gpd.GeoDataFrame | None = None,
    jrc_tmf_path: Path | None = None,
    hansen_path: Path | None = None,
    si_change_path: Path | None = None,
    sentinel1_path: Path | None = None,
    topography_path: Path | None = None,
    canopy_height_path: Path | None = None,
    worldpop_path: Path | None = None,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """Build the canonical 250 m x 250 m multi-attribute triangulation grid across the AOI."""
    if cell_size_m <= 0.0 or sub_factor < 1:
        raise ValueError("cell_size_m must be positive and sub_factor >= 1.")

    aoi_wgs = gpd.GeoDataFrame(geometry=[box(*bbox_wgs84)], crs="EPSG:4326")
    aoi_m = aoi_wgs.to_crs(metric_crs)
    minx, miny, maxx, maxy = aoi_m.total_bounds

    origin_x = float(np.floor(minx / cell_size_m) * cell_size_m)
    top_y = float(np.ceil(maxy / cell_size_m) * cell_size_m)
    nx = int(np.ceil((maxx - origin_x) / cell_size_m))
    ny = int(np.ceil((top_y - miny) / cell_size_m))
    coarse_shape = (ny, nx)
    coarse_transform = from_origin(origin_x, top_y, cell_size_m, cell_size_m)

    fine_res = float(cell_size_m) / float(sub_factor)
    fine_shape = (ny * sub_factor, nx * sub_factor)
    fine_transform = from_origin(origin_x, top_y, fine_res, fine_res)

    def _to_m(gdf: gpd.GeoDataFrame | None) -> gpd.GeoDataFrame | None:
        if gdf is None or gdf.empty:
            return None
        return sanitize_geometries(gdf).to_crs(metric_crs)

    prims_peat_m = _to_m(prims_peat_gdf)
    klhk_peat_m = _to_m(klhk_peat_gdf)
    kh_m = _to_m(kawasan_hutan_gdf)
    prims_soc_m = _to_m(prims_socio_gdf)
    klhk_lc_m = _to_m(klhk_landcover_gdf)
    osm_m = _to_m(osm_network_gdf)
    parcels_m = _to_m(project_parcels_gdf)

    # --- Domain 1: Peatland Screening Gate, Peat-Edge Distance & 10-yr Forest Eligibility Drift ---
    peat_prims_pct = _rasterize_fraction_pct(
        prims_peat_m, fine_shape=fine_shape, fine_transform=fine_transform, sub_factor=sub_factor
    )
    peat_klhk_pct = _rasterize_fraction_pct(
        klhk_peat_m, fine_shape=fine_shape, fine_transform=fine_transform, sub_factor=sub_factor
    )
    peat_union_frames = [g[["geometry"]] for g in (prims_peat_m, klhk_peat_m) if g is not None and not g.empty]
    peat_union_m = (
        gpd.GeoDataFrame(pd.concat(peat_union_frames, ignore_index=True), crs=metric_crs)
        if peat_union_frames
        else None
    )
    peat_union_pct = _rasterize_fraction_pct(
        peat_union_m, fine_shape=fine_shape, fine_transform=fine_transform, sub_factor=sub_factor
    )
    dist_to_peat_m = _padded_distance_to_features_m(
        peat_union_m,
        target_dim="polygon",
        origin_x=origin_x,
        top_y=top_y,
        fine_shape=fine_shape,
        fine_res_m=fine_res,
        sub_factor=sub_factor,
    )
    near_peat_edge_250m = (peat_union_pct <= 0.0) & (dist_to_peat_m <= float(peat_edge_warn_m))

    # JRC TMF 10-year ever-forest union (aligned with Module 01 validator.py: forest classes 1,2,4 across all bands; JRC TMF Data Users Guide v2025)
    jrc_forest_pct = np.zeros(coarse_shape, dtype=np.float32)
    if jrc_tmf_path is not None and jrc_tmf_path.exists():
        with rasterio.open(jrc_tmf_path) as src:
            stack = src.read()  # (bands, H, W)
            valid = np.any((stack > 0) & (stack != 255), axis=0)
            ever_forest = np.any(np.isin(stack, [1, 2, 4]), axis=0)  # JRC TMF: 3 = deforested land (non-forest)
            forest_bin = np.where(valid, ever_forest.astype(np.float32) * 100.0, np.nan)
            reproject(
                source=forest_bin,
                destination=jrc_forest_pct,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=coarse_transform,
                dst_crs=metric_crs,
                src_nodata=np.nan,
                dst_nodata=np.nan,
                resampling=Resampling.average,
            )
            jrc_forest_pct = np.nan_to_num(jrc_forest_pct, nan=0.0).clip(0.0, 100.0)

    hansen_tc_pct = _reproject_raster_band_to_grid(
        hansen_path, 1, dst_shape=coarse_shape, dst_transform=coarse_transform, dst_crs=metric_crs, valid_min=0.0, valid_max=100.0
    )
    hansen_ge30_pct = np.zeros(coarse_shape, dtype=np.float32)
    if hansen_path is not None and hansen_path.exists():
        with rasterio.open(hansen_path) as src:
            tc = src.read(1).astype(np.float32)
            valid = (tc >= 0.0) & (tc <= 100.0)
            ge30 = np.where(valid, (tc >= 30.0).astype(np.float32) * 100.0, np.nan)
            reproject(
                source=ge30,
                destination=hansen_ge30_pct,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=coarse_transform,
                dst_crs=metric_crs,
                src_nodata=np.nan,
                dst_nodata=np.nan,
                resampling=Resampling.average,
            )
            hansen_ge30_pct = np.nan_to_num(hansen_ge30_pct, nan=0.0).clip(0.0, 100.0)

    forest_def_drift_pct = np.abs(hansen_ge30_pct - jrc_forest_pct).astype(np.float32)

    # --- Domain 2: EO Biophysical (SI change, S1 SAR db100-scaled linear->dB, GEM-15 dm-scaled, Meta CH) ---
    si_2023 = np.full(coarse_shape, np.nan, dtype=np.float32)
    si_2024 = np.full(coarse_shape, np.nan, dtype=np.float32)
    delta_si = np.full(coarse_shape, np.nan, dtype=np.float32)
    if si_change_path is not None and si_change_path.exists():
        with rasterio.open(si_change_path) as src:
            descs = [str(d or "").lower() for d in src.descriptions]
            idx_23 = next((i + 1 for i, d in enumerate(descs) if "2023" in d and "si" in d), 1)
            idx_24 = next((i + 1 for i, d in enumerate(descs) if "2024" in d and "si" in d), min(2, src.count))
            idx_d = next((i + 1 for i, d in enumerate(descs) if "delta" in d), min(3, src.count))
        si_2023 = _reproject_raster_band_to_grid(
            si_change_path, idx_23, dst_shape=coarse_shape, dst_transform=coarse_transform, dst_crs=metric_crs
        )
        si_2024 = _reproject_raster_band_to_grid(
            si_change_path, idx_24, dst_shape=coarse_shape, dst_transform=coarse_transform, dst_crs=metric_crs
        )
        delta_si = _reproject_raster_band_to_grid(
            si_change_path, idx_d, dst_shape=coarse_shape, dst_transform=coarse_transform, dst_crs=metric_crs
        )

    # Sentinel-1 VH 2023 & 2024: apply db100 (0.01) scaling BEFORE linear-power averaging!
    s1_vh_db = np.full(coarse_shape, np.nan, dtype=np.float32)
    s1_vh_delta_db = np.full(coarse_shape, np.nan, dtype=np.float32)
    if sentinel1_path is not None and sentinel1_path.exists():
        with rasterio.open(sentinel1_path) as src:
            descs = [str(d or "").lower() for d in src.descriptions]
            vh24_idx = next((i + 1 for i, d in enumerate(descs) if "vh" in d and "2024" in d), None)
            if vh24_idx is None:
                vh24_idx = next((i + 1 for i, d in enumerate(descs) if "vh" in d), src.count)
            vh23_idx = next((i + 1 for i, d in enumerate(descs) if "vh" in d and "2023" in d), None)

            def _read_s1_db_coarse(b_idx: int) -> np.ndarray:
                b_desc = descs[b_idx - 1] if b_idx - 1 < len(descs) else ""
                raw_b = src.read(b_idx).astype(np.float32)
                nodata = src.nodata
                if nodata is not None and np.isfinite(nodata):
                    raw_b = np.where(np.isclose(raw_b, float(nodata)), np.nan, raw_b)
                finite_v = raw_b[np.isfinite(raw_b)]
                if finite_v.size == 0:
                    return np.full(coarse_shape, np.nan, dtype=np.float32)
                med = float(np.nanmedian(finite_v))
                # Apply 0.01 scale factor when stored as int16 db100 (matching Module 02 eo_fusion.py)
                if "db100" in b_desc or abs(med) > 50.0:
                    raw_b = raw_b * np.float32(0.01)
                    med = med * 0.01
                if med < 0.0:
                    valid_db = np.isfinite(raw_b) & (raw_b >= -45.0) & (raw_b <= 15.0)
                    safe_db = np.where(valid_db, raw_b, -20.0)
                    lin = np.where(valid_db, np.power(10.0, safe_db / 10.0), np.nan).astype(np.float32)
                else:
                    lin = np.where((raw_b > 0.0) & (raw_b < 100.0), raw_b, np.nan).astype(np.float32)
                lin_coarse = np.full(coarse_shape, np.nan, dtype=np.float32)
                reproject(
                    source=lin,
                    destination=lin_coarse,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=coarse_transform,
                    dst_crs=metric_crs,
                    src_nodata=np.nan,
                    dst_nodata=np.nan,
                    resampling=Resampling.average,
                )
                return np.where(
                    np.isfinite(lin_coarse) & (lin_coarse > 1e-7),
                    10.0 * np.log10(np.maximum(lin_coarse, 1e-7)),
                    np.nan,
                ).astype(np.float32)

            s1_vh_db = _read_s1_db_coarse(vh24_idx)
            if vh23_idx is not None:
                s1_vh_2023 = _read_s1_db_coarse(vh23_idx)
                s1_vh_delta_db = (s1_vh_db - s1_vh_2023).astype(np.float32)

    # GEM-15 topography & nDSM: detect decimeter (_dm) scaling (0.1) matching Module 02 eo_fusion.py!
    topo_elev_scale = 1.0
    topo_ndsm_scale = 1.0
    if topography_path is not None and topography_path.exists():
        with rasterio.open(topography_path) as src:
            tdescs = [str(d or "").lower() for d in src.descriptions]
            is_int_topo = np.issubdtype(np.dtype(src.dtypes[0]), np.integer)
            if (len(tdescs) >= 1 and "_dm" in tdescs[0]) or is_int_topo:
                topo_elev_scale = 0.1
            if (len(tdescs) >= 3 and "_dm" in tdescs[2]) or is_int_topo:
                topo_ndsm_scale = 0.1

    gem15_elev_m = _reproject_raster_band_to_grid(
        topography_path,
        1,
        dst_shape=coarse_shape,
        dst_transform=coarse_transform,
        dst_crs=metric_crs,
        scale_factor=topo_elev_scale,
        valid_min=-20.0,
        valid_max=5000.0,
    )
    gem15_ndsm_m = _reproject_raster_band_to_grid(
        topography_path,
        3,
        dst_shape=coarse_shape,
        dst_transform=coarse_transform,
        dst_crs=metric_crs,
        scale_factor=topo_ndsm_scale,
        valid_min=0.0,
        valid_max=80.0,
    )
    meta_ch_m = _reproject_raster_band_to_grid(
        canopy_height_path, 1, dst_shape=coarse_shape, dst_transform=coarse_transform, dst_crs=metric_crs, valid_min=0.0, valid_max=80.0
    )
    eo_height_diff_m = np.abs(gem15_ndsm_m - meta_ch_m).astype(np.float32)

    # KLHK 2024 land-cover fractions (strictly dissolved unions — zero double-counting of class 2010!)
    klhk_2024_code = np.zeros(coarse_shape, dtype=np.int32)
    monoculture_pct = np.zeros(coarse_shape, dtype=np.float32)
    managed_forest_proxy_pct = np.zeros(coarse_shape, dtype=np.float32)
    smallholder_mosaic_pct = np.zeros(coarse_shape, dtype=np.float32)
    livelihood_pct = np.zeros(coarse_shape, dtype=np.float32)
    swidden_fallow_pct = np.zeros(coarse_shape, dtype=np.float32)
    anthropogenic_pct = np.zeros(coarse_shape, dtype=np.float32)
    natural_forest_pct = np.zeros(coarse_shape, dtype=np.float32)
    if klhk_lc_m is not None and not klhk_lc_m.empty:
        lc_codes = extract_klhk_landcover_codes(klhk_lc_m)
        klhk_lc_tagged = klhk_lc_m.copy()
        klhk_lc_tagged["_code_int"] = lc_codes.fillna(0).astype(int)
        klhk_2024_code = _rasterize_area_mode_int(
            klhk_lc_tagged,
            "_code_int",
            fine_shape=fine_shape,
            fine_transform=fine_transform,
            sub_factor=sub_factor,
            fill_val=0,
        )
        monoculture_pct = _rasterize_fraction_pct(
            klhk_lc_tagged[lc_codes.isin(KLHK_MONOCULTURE_CODES)],
            fine_shape=fine_shape,
            fine_transform=fine_transform,
            sub_factor=sub_factor,
        )
        managed_sel = (
            klhk_lc_tagged["KELAS_PL"].isin(KLHK_MANAGED_FOREST_CLASSES)
            if "KELAS_PL" in klhk_lc_tagged.columns
            else lc_codes.isin(KLHK_MANAGED_FOREST_CODES)
        )
        managed_forest_proxy_pct = _rasterize_fraction_pct(
            klhk_lc_tagged[managed_sel],
            fine_shape=fine_shape,
            fine_transform=fine_transform,
            sub_factor=sub_factor,
        )
        smallholder_mosaic_pct = _rasterize_fraction_pct(
            klhk_lc_tagged[lc_codes.isin(KLHK_SMALLHOLDER_MOSAIC_CODES)],
            fine_shape=fine_shape,
            fine_transform=fine_transform,
            sub_factor=sub_factor,
        )
        livelihood_pct = _rasterize_fraction_pct(
            klhk_lc_tagged[lc_codes.isin(KLHK_LIVELIHOOD_DISPLACEMENT_CODES)],
            fine_shape=fine_shape,
            fine_transform=fine_transform,
            sub_factor=sub_factor,
        )
        swidden_fallow_pct = _rasterize_fraction_pct(
            klhk_lc_tagged[lc_codes.isin(KLHK_SWIDDEN_FALLOW_GRAZING_CODES)],
            fine_shape=fine_shape,
            fine_transform=fine_transform,
            sub_factor=sub_factor,
        )
        anthropogenic_pct = _rasterize_fraction_pct(
            klhk_lc_tagged[lc_codes.isin(KLHK_ANTHROPOGENIC_CODES.keys())],
            fine_shape=fine_shape,
            fine_transform=fine_transform,
            sub_factor=sub_factor,
        )
        natural_forest_pct = _rasterize_fraction_pct(
            klhk_lc_tagged[lc_codes.isin(KLHK_NATURAL_FOREST_CODES)],
            fine_shape=fine_shape,
            fine_transform=fine_transform,
            sub_factor=sub_factor,
        )

    # --- Domain 3: Climate & Fire Spatial Forensics (PRIMS Burn Scars + Padded Canal & Peat-Edge EDT) ---
    burnscar_m = None
    concession_m = None
    canal_m = None
    if prims_soc_m is not None and not prims_soc_m.empty and "layer_type" in prims_soc_m.columns:
        bs = prims_soc_m[prims_soc_m["layer_type"] == "burnscar_2015_2019"]
        if not bs.empty:
            burnscar_m = bs
        conc = prims_soc_m[prims_soc_m["layer_type"] == "concession"]
        if not conc.empty:
            concession_m = conc
        can = prims_soc_m[prims_soc_m["layer_type"] == "canal_network"]
        if not can.empty:
            canal_m = can

    burnscar_pct = _rasterize_fraction_pct(
        burnscar_m, fine_shape=fine_shape, fine_transform=fine_transform, sub_factor=sub_factor
    )
    dist_to_canal_m = _padded_distance_to_features_m(
        canal_m,
        target_dim="line",
        origin_x=origin_x,
        top_y=top_y,
        fine_shape=fine_shape,
        fine_res_m=fine_res,
        sub_factor=sub_factor,
    )

    # --- Domain 4: Socio-Economic, Kawasan Hutan 2025, Concessions, WorldPop, OSM Roads + Waterways ---
    kh_int = np.zeros(coarse_shape, dtype=np.int32)
    sk_overlap_pct = np.zeros(coarse_shape, dtype=np.float32)
    statutory_prot_pct = np.zeros(coarse_shape, dtype=np.float32)
    hp_hpt_pct = np.zeros(coarse_shape, dtype=np.float32)
    hpk_pct = np.zeros(coarse_shape, dtype=np.float32)
    if kh_m is not None and not kh_m.empty and "kh_code" in kh_m.columns:
        kh_tagged = kh_m.copy()
        kh_tagged["_kh_int"] = kh_tagged["kh_code"].map(lambda c: KH_CODE_TO_INT.get(str(c), 9))
        kh_int = _rasterize_area_mode_int(
            kh_tagged,
            "_kh_int",
            fine_shape=fine_shape,
            fine_transform=fine_transform,
            sub_factor=sub_factor,
            fill_val=0,
        )
        if "sk_overlap_flag" in kh_tagged.columns:
            sk_overlap_pct = _rasterize_fraction_pct(
                kh_tagged[kh_tagged["sk_overlap_flag"].fillna(False).astype(bool)],
                fine_shape=fine_shape,
                fine_transform=fine_transform,
                sub_factor=sub_factor,
            )
        if "is_statutory_protected" in kh_tagged.columns:
            statutory_prot_pct = _rasterize_fraction_pct(
                kh_tagged[kh_tagged["is_statutory_protected"].fillna(False).astype(bool)],
                fine_shape=fine_shape,
                fine_transform=fine_transform,
                sub_factor=sub_factor,
            )
        hp_hpt_pct = _rasterize_fraction_pct(
            kh_tagged[kh_tagged["kh_code"].isin(["HP", "HPT"])],
            fine_shape=fine_shape,
            fine_transform=fine_transform,
            sub_factor=sub_factor,
        )
        hpk_pct = _rasterize_fraction_pct(
            kh_tagged[kh_tagged["kh_code"].isin(["HPK"])],
            fine_shape=fine_shape,
            fine_transform=fine_transform,
            sub_factor=sub_factor,
        )
    state_prod_pct = np.clip(hp_hpt_pct + hpk_pct, 0.0, 100.0).astype(np.float32)
    concession_pct = _rasterize_fraction_pct(
        concession_m, fine_shape=fine_shape, fine_transform=fine_transform, sub_factor=sub_factor
    )

    roads_m = None
    water_frames: list[gpd.GeoDataFrame] = []
    if osm_m is not None and not osm_m.empty and "network_type" in osm_m.columns:
        r_sub = osm_m[osm_m["network_type"] == "road"]
        if not r_sub.empty:
            roads_m = r_sub
        w_sub = osm_m[osm_m["network_type"] == "waterway"]
        if not w_sub.empty:
            water_frames.append(w_sub[["geometry"]])
    if canal_m is not None and not canal_m.empty:
        water_frames.append(canal_m[["geometry"]])
    water_union_m = (
        gpd.GeoDataFrame(pd.concat(water_frames, ignore_index=True), crs=metric_crs)
        if water_frames
        else None
    )

    dist_to_road_m = _padded_distance_to_features_m(
        roads_m,
        target_dim="line",
        origin_x=origin_x,
        top_y=top_y,
        fine_shape=fine_shape,
        fine_res_m=fine_res,
        sub_factor=sub_factor,
    )
    dist_to_water_or_canal_m = _padded_distance_to_features_m(
        water_union_m,
        target_dim="line",
        origin_x=origin_x,
        top_y=top_y,
        fine_shape=fine_shape,
        fine_res_m=fine_res,
        sub_factor=sub_factor,
    )

    # WorldPop 2024: derive exact pixel_area_km2 from raster transform & unmask interior nodata to 0.0
    pop_dens_km2 = np.zeros(coarse_shape, dtype=np.float32)
    if worldpop_path is not None and worldpop_path.exists():
        with rasterio.open(worldpop_path) as src:
            if src.crs is None or src.crs.is_geographic:
                raise ValueError(f"WorldPop raster must use a projected metric CRS, got {src.crs}.")
            px_area_km2 = abs(float(src.transform.a) * float(src.transform.e)) / 1_000_000.0
            wp_raw = src.read(1).astype(np.float32)
            nodata = src.nodata
            # Interior uninhabited cells in settlement-constrained WorldPop equal 0.0 persons/km^2
            valid_wp = np.isfinite(wp_raw) & (wp_raw >= 0.0)
            if nodata is not None and np.isfinite(nodata):
                valid_wp &= ~np.isclose(wp_raw, float(nodata))
            dens_src = np.where(valid_wp, wp_raw / np.float32(px_area_km2), 0.0).astype(np.float32)
            reproject(
                source=dens_src,
                destination=pop_dens_km2,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=coarse_transform,
                dst_crs=metric_crs,
                src_nodata=np.nan,
                dst_nodata=0.0,
                resampling=Resampling.average,
            )
            pop_dens_km2 = np.nan_to_num(pop_dens_km2, nan=0.0).clip(min=0.0)

    # Leakage pressure index per 250 m cell (EXACT formula parity with adapters/base.py: dissolved anthropogenic union + OSM/canal water)
    road_score = np.exp(-np.maximum(0.0, dist_to_road_m) / 2000.0)
    water_score = np.exp(-np.maximum(0.0, dist_to_water_or_canal_m) / 1500.0)
    pop_score = np.minimum(1.0, np.log1p(np.maximum(0.0, pop_dens_km2)) / np.log1p(2500.0))
    ag_score = np.clip(anthropogenic_pct / 100.0, 0.0, 1.0)
    lpi = np.clip(0.35 * road_score + 0.20 * water_score + 0.25 * pop_score + 0.20 * ag_score, 0.0, 1.0)

    # Project parcel membership + exact VCS v5 parcel_id traceability
    in_project_parcel_pct = _rasterize_fraction_pct(
        parcels_m, fine_shape=fine_shape, fine_transform=fine_transform, sub_factor=sub_factor
    )
    parcel_id_map: dict[int, str] = {}
    parcel_id_grid = np.zeros(coarse_shape, dtype=np.int32)
    if parcels_m is not None and not parcels_m.empty:
        pid_col = next((c for c in ("unit_id", "parcel_id", "stratum_id", "id") if c in parcels_m.columns), None)
        p_tagged = parcels_m.copy().reset_index(drop=True)
        p_tagged["_pid_int"] = np.arange(1, len(p_tagged) + 1, dtype=int)
        for i_val, row in p_tagged.iterrows():
            parcel_id_map[int(row["_pid_int"])] = str(row[pid_col]) if pid_col else f"PARCEL-{i_val + 1:02d}"
        parcel_id_grid = _rasterize_area_mode_int(
            p_tagged,
            "_pid_int",
            fine_shape=fine_shape,
            fine_transform=fine_transform,
            sub_factor=sub_factor,
            fill_val=0,
        )

    # Module 02 matched control-plot cell flags (for VVB control-baseline ground verification)
    has_matched_control = np.zeros(coarse_shape, dtype=bool)
    if matched_plots_gdf is not None and not matched_plots_gdf.empty:
        mp_m = sanitize_geometries(matched_plots_gdf).to_crs(metric_crs)
        role_col = next((c for c in ("role", "plot_type", "group") if c in mp_m.columns), None)
        ctrl_pts = mp_m[mp_m[role_col].astype(str).str.lower().str.contains("control")] if role_col else mp_m
        for geom in ctrl_pts.geometry:
            if geom is None or geom.is_empty:
                continue
            pt = geom if geom.geom_type == "Point" else geom.representative_point()
            c_idx = int(np.floor((pt.x - origin_x) / cell_size_m))
            r_idx = int(np.floor((top_y - pt.y) / cell_size_m))
            if 0 <= r_idx < ny and 0 <= c_idx < nx:
                has_matched_control[r_idx, c_idx] = True

    # --- Domain 5: Orthogonalized Cross-Domain Conflict Scoring & Red-Line Gate ---
    # 1. EO conflict: forest-definition drift, monoculture/smallholder-mosaic contamination, optical-vs-SAR divergence, height diff
    drift_norm = np.clip(forest_def_drift_pct / 60.0, 0.0, 1.0)
    mono_norm = np.clip((monoculture_pct + 0.5 * smallholder_mosaic_pct) / 100.0, 0.0, 1.0)
    opt_sar_div = np.where(
        np.isfinite(delta_si) & np.isfinite(s1_vh_delta_db) & (delta_si > 0.01) & (s1_vh_delta_db < -0.5),
        np.clip(-s1_vh_delta_db / 2.5, 0.0, 1.0),
        0.0,
    )
    neg_si_norm = np.clip(np.where(np.isfinite(delta_si) & (delta_si < 0.0), -delta_si / 0.15, 0.0), 0.0, 1.0)
    hdiff_norm = np.clip(np.where(np.isfinite(eo_height_diff_m), eo_height_diff_m / 12.0, 0.0), 0.0, 1.0)
    eo_conflict = np.clip(
        0.30 * drift_norm + 0.25 * mono_norm + 0.20 * opt_sar_div + 0.15 * hdiff_norm + 0.10 * neg_si_norm,
        0.0,
        1.0,
    )

    # 2. Climate/Fire conflict: burn scars, canal drainage, AND mineral peat-edge fire contagion (spans full [0, 1] on mineral!)
    burn_norm = np.clip(burnscar_pct / 50.0, 0.0, 1.0)
    canal_norm = np.exp(-np.maximum(0.0, dist_to_canal_m) / 500.0)
    peat_contagion_norm = np.where(peat_union_pct > 0.0, 1.0, np.exp(-np.maximum(0.0, dist_to_peat_m) / 500.0))
    climate_conflict = np.clip(0.45 * burn_norm + 0.30 * canal_norm + 0.25 * peat_contagion_norm, 0.0, 1.0)

    # 3. Socio/Safeguard conflict: orthogonalized (no double-counting canals or monoculture inside socio)
    tenure_norm = np.clip(
        np.maximum.reduce(
            [
                statutory_prot_pct / 100.0,
                sk_overlap_pct / 100.0,
                hpk_pct / 100.0,
                0.75 * (hp_hpt_pct / 100.0),
                concession_pct / 100.0,
            ]
        ),
        0.0,
        1.0,
    )
    live_norm = np.clip((livelihood_pct + 0.5 * swidden_fallow_pct) / 100.0, 0.0, 1.0)
    access_pop_pressure = np.clip(0.55 * road_score + 0.45 * pop_score, 0.0, 1.0)
    socio_conflict = np.clip(0.50 * tenure_norm + 0.30 * live_norm + 0.20 * access_pop_pressure, 0.0, 1.0)

    # True multi-domain contradictions (intra-EO sensor drift kept strictly separate so alert specificity stays sharp!)
    in_parcel_bool = in_project_parcel_pct >= 25.0
    green_on_contested = (
        np.isfinite(delta_si)
        & (delta_si >= 0.02)
        & (
            (monoculture_pct >= 30.0)
            | (concession_pct >= 20.0)
            | (state_prod_pct >= 20.0)
            | (statutory_prot_pct > 0.0)
            | (sk_overlap_pct > 0.0)
            | (peat_union_pct > 0.0)
        )
    )
    # Active smallholder livelihood or burn scar inside a parcel or "clean" APL parcel/fire zone
    parcel_apl_livelihood_or_burn = (
        (in_parcel_bool & ((livelihood_pct >= 25.0) | (swidden_fallow_pct >= 25.0)))
        | ((kh_int == KH_CODE_TO_INT["APL"]) & (burnscar_pct >= 20.0))
    )
    optical_sar_contradiction = (
        np.isfinite(delta_si) & np.isfinite(s1_vh_delta_db) & (delta_si >= 0.02) & (s1_vh_delta_db <= -1.0)
    )
    # Intra-EO diagnostic only (NOT OR'd into cross_domain_disagreement_flag)
    eo_sensor_disagree = (forest_def_drift_pct >= 30.0) | (np.isfinite(eo_height_diff_m) & (eo_height_diff_m >= 8.0))

    cross_disagree = green_on_contested | parcel_apl_livelihood_or_burn | optical_sar_contradiction

    # Non-compensatory single-domain red-line gate (prevents legal/eligibility deal-breakers leaking into P3_ROUTINE)
    single_domain_redline = (
        (statutory_prot_pct > 0.0)
        | (sk_overlap_pct > 0.0)
        | (hpk_pct > 0.0)
        | (concession_pct >= 50.0)
        | (in_parcel_bool & ((concession_pct >= 20.0) | (state_prod_pct > 0.0) | (livelihood_pct >= 25.0)))
        | (green_on_contested & (monoculture_pct >= 50.0))
    )

    # Build flat table & cell geometries
    rows_idx, cols_idx = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    rows_f = rows_idx.ravel()
    cols_f = cols_idx.ravel()
    x_centers = origin_x + (cols_f + 0.5) * cell_size_m
    y_centers = top_y - (rows_f + 0.5) * cell_size_m

    tr_to_wgs = Transformer.from_crs(metric_crs, "EPSG:4326", always_xy=True)
    lons, lats = tr_to_wgs.transform(x_centers, y_centers)

    half = cell_size_m / 2.0
    cell_geoms_m = [box(xc - half, yc - half, xc + half, yc + half) for xc, yc in zip(x_centers, y_centers)]

    def _r1(arr: np.ndarray, decimals: int = 2) -> np.ndarray:
        return np.round(arr.ravel().astype(np.float64), decimals)

    df = pd.DataFrame(
        {
            "cell_id": [f"R{r:03d}_C{c:03d}" for r, c in zip(rows_f, cols_f)],
            "row": rows_f.astype(int),
            "col": cols_f.astype(int),
            "lon": np.round(lons, 6),
            "lat": np.round(lats, 6),
            "x_utm": np.round(x_centers, 1),
            "y_utm": np.round(y_centers, 1),
            "area_ha": round((cell_size_m * cell_size_m) / 10_000.0, 4),
            "in_project_parcel": in_parcel_bool.ravel().astype(bool),
            "parcel_id": [parcel_id_map.get(int(v)) for v in parcel_id_grid.ravel()],
            "has_matched_control_plot": has_matched_control.ravel().astype(bool),
            "peat_prims_pct": _r1(peat_prims_pct, 1),
            "peat_klhk_pct": _r1(peat_klhk_pct, 1),
            "peat_union_pct": _r1(peat_union_pct, 1),
            "dist_to_peat_m": _r1(dist_to_peat_m, 1),
            "near_peat_edge_250m": near_peat_edge_250m.ravel().astype(bool),
            "jrc_forest_pct": _r1(jrc_forest_pct, 1),
            "hansen_tc_pct": _r1(hansen_tc_pct, 1),
            "hansen_ge30_pct": _r1(hansen_ge30_pct, 1),
            "forest_def_drift_pct": _r1(forest_def_drift_pct, 1),
            "klhk_2024_code": klhk_2024_code.ravel().astype(int),
            "monoculture_pct": _r1(monoculture_pct, 1),
            "managed_forest_proxy_pct": _r1(managed_forest_proxy_pct, 1),
            "smallholder_mosaic_pct": _r1(smallholder_mosaic_pct, 1),
            "natural_forest_pct": _r1(natural_forest_pct, 1),
            "anthropogenic_pct": _r1(anthropogenic_pct, 1),
            "si_2023": _r1(si_2023, 4),
            "si_2024": _r1(si_2024, 4),
            "delta_si": _r1(delta_si, 4),
            "s1_vh_db": _r1(s1_vh_db, 2),
            "s1_vh_delta_db": _r1(s1_vh_delta_db, 2),
            "gem15_elev_m": _r1(gem15_elev_m, 2),
            "gem15_ndsm_m": _r1(gem15_ndsm_m, 2),
            "meta_ch_m": _r1(meta_ch_m, 2),
            "eo_height_diff_m": _r1(eo_height_diff_m, 2),
            "burnscar_pct": _r1(burnscar_pct, 1),
            "dist_to_canal_m": _r1(dist_to_canal_m, 1),
            "kh_code": [INT_TO_KH_CODE.get(int(v), "OTHER") for v in kh_int.ravel()],
            "sk_overlap_pct": _r1(sk_overlap_pct, 1),
            "statutory_prot_pct": _r1(statutory_prot_pct, 1),
            "hp_hpt_pct": _r1(hp_hpt_pct, 1),
            "hpk_pct": _r1(hpk_pct, 1),
            "state_prod_pct": _r1(state_prod_pct, 1),
            "concession_pct": _r1(concession_pct, 1),
            "pop_dens_km2": _r1(pop_dens_km2, 2),
            "dist_to_road_m": _r1(dist_to_road_m, 1),
            "dist_to_water_or_canal_m": _r1(dist_to_water_or_canal_m, 1),
            "livelihood_pct": _r1(livelihood_pct, 1),
            "swidden_fallow_pct": _r1(swidden_fallow_pct, 1),
            "leakage_pressure_index": _r1(lpi, 4),
            "eo_conflict_score": _r1(eo_conflict, 4),
            "climate_fire_conflict_score": _r1(climate_conflict, 4),
            "socio_safeguard_conflict_score": _r1(socio_conflict, 4),
            "contradiction_green_on_contested": green_on_contested.ravel().astype(bool),
            "contradiction_parcel_or_apl_risk": parcel_apl_livelihood_or_burn.ravel().astype(bool),
            "contradiction_optical_sar_div": optical_sar_contradiction.ravel().astype(bool),
            "intra_eo_sensor_disagree_flag": eo_sensor_disagree.ravel().astype(bool),
            "cross_domain_disagreement_flag": cross_disagree.ravel().astype(bool),
            "single_domain_redline_flag": single_domain_redline.ravel().astype(bool),
        }
    )

    df = compute_weighted_conflict_scores(df)
    df = df.drop(columns=["_composite_raw"], errors="ignore")

    drivers = []
    for eo_v, cl_v, so_v, is_p, is_edge in zip(
        df["eo_conflict_score"],
        df["climate_fire_conflict_score"],
        df["socio_safeguard_conflict_score"],
        df["peat_union_pct"] > 0.0,
        df["near_peat_edge_250m"],
    ):
        if is_p:
            drivers.append("peatland_exclusion_zone")
        elif is_edge and cl_v >= max(eo_v, so_v) * 0.85:
            drivers.append("mineral_peat_edge_auger")
        elif so_v >= eo_v and so_v >= cl_v:
            drivers.append("socio_tenure_livelihood")
        elif cl_v >= eo_v and cl_v >= so_v:
            drivers.append("climate_fire_canal")
        else:
            drivers.append("eo_drift_monoculture")
    df["primary_conflict_driver"] = drivers

    gdf_m = gpd.GeoDataFrame(df, geometry=cell_geoms_m, crs=metric_crs)

    # Optional BPS PODES 2024 village join via 50 m sub-grid area-majority mode + any-overlap high-sensitivity flags
    if podes_desa_gdf is not None and not podes_desa_gdf.empty:
        podes_m = _to_m(podes_desa_gdf)
        if podes_m is not None and not podes_m.empty:
            podes_m = podes_m.reset_index(drop=True).copy()
            podes_m["_vid_int"] = np.arange(1, len(podes_m) + 1, dtype=int)
            vid_grid = _rasterize_area_mode_int(
                podes_m,
                "_vid_int",
                fine_shape=fine_shape,
                fine_transform=fine_transform,
                sub_factor=sub_factor,
                fill_val=0,
            ).ravel()
            matched = vid_grid > 0
            gdf_m["podes_matched"] = matched.astype(bool)

            # Lookup dicts keyed by 1-based village ID
            v_idx = podes_m.set_index("_vid_int")

            def _map_str(col: str, default: str = "") -> list[str]:
                if col not in v_idx.columns:
                    return [default] * len(vid_grid)
                lut = v_idx[col].fillna(default).astype(str).to_dict()
                return [lut.get(int(v), default) if int(v) > 0 else default for v in vid_grid]

            def _map_bool(col: str, invert: bool = False) -> np.ndarray:
                if col not in v_idx.columns:
                    return np.zeros(len(vid_grid), dtype=bool)
                lut = v_idx[col].fillna(False).astype(bool).to_dict()
                arr = np.array([bool(lut.get(int(v), False)) if int(v) > 0 else False for v in vid_grid], dtype=bool)
                return (matched & (~arr)) if invert else (matched & arr)

            def _any_overlap_flag(mask_series: pd.Series) -> np.ndarray:
                sub = podes_m[mask_series.fillna(False).astype(bool)]
                if sub.empty:
                    return np.zeros(len(vid_grid), dtype=bool)
                frac = _rasterize_fraction_pct(
                    sub, fine_shape=fine_shape, fine_transform=fine_transform, sub_factor=sub_factor
                ).ravel()
                return (frac > 0.0).astype(bool)

            tkd_col = (
                "has_tanah_kas_desa_or_ulayat"
                if "has_tanah_kas_desa_or_ulayat" in v_idx.columns
                else "has_communal_ulayat_land"
            )
            sktm_lut = (
                pd.to_numeric(v_idx["sktm_poverty_letters_2023"], errors="coerce").fillna(0).astype(int).to_dict()
                if "sktm_poverty_letters_2023" in v_idx.columns
                else {}
            )
            lembaga_lut = (
                (pd.to_numeric(v_idx["lembaga_adat_count"], errors="coerce").fillna(0) > 0).to_dict()
                if "lembaga_adat_count" in v_idx.columns
                else {}
            )
            gdf_m["desa_name"] = _map_str("desa_name", "")
            gdf_m["podes_forest_edge"] = _map_str("forest_edge_status", "unknown")
            gdf_m["podes_has_official_map"] = _map_bool("has_official_village_map", invert=False)
            # High-sensitivity flags use any sub-grid overlap so cells straddling village borders are never missed
            gdf_m["podes_hutan_adat"] = (
                _any_overlap_flag(podes_m["forest_tenure_status"].astype(str) == "customary_hutan_adat")
                if "forest_tenure_status" in podes_m.columns
                else np.zeros(len(vid_grid), dtype=bool)
            )
            gdf_m["podes_mass_conflict"] = (
                _any_overlap_flag(podes_m["mass_conflict_past_yr"])
                if "mass_conflict_past_yr" in podes_m.columns
                else np.zeros(len(vid_grid), dtype=bool)
            )
            gdf_m["podes_karhutla_2023_24"] = (
                _any_overlap_flag(podes_m["karhutla_occurred_2023_2024"])
                if "karhutla_occurred_2023_2024" in podes_m.columns
                else np.zeros(len(vid_grid), dtype=bool)
            )
            gdf_m["podes_agri_burning"] = _map_bool("agri_burning_practice", invert=False)
            gdf_m["podes_fuelwood_forest"] = _map_bool("fuelwood_from_forest_estate", invert=False)
            gdf_m["podes_flood_2023_24"] = _map_bool("flood_occurred_2023_2024", invert=False)
            gdf_m["podes_lembaga_adat"] = np.array(
                [bool(lembaga_lut.get(int(v), False)) if int(v) > 0 else False for v in vid_grid], dtype=bool
            )
            gdf_m["podes_tanah_kas_desa_or_ulayat"] = _map_bool(tkd_col, invert=False)
            gdf_m["podes_road_4wd_restricted"] = _map_bool("road_4wd_passable_all_year", invert=True)
            gdf_m["podes_has_4g_5g"] = _map_bool("has_4g_5g_internet", invert=False)
            gdf_m["podes_sktm_letters"] = np.array(
                [int(sktm_lut.get(int(v), 0)) if int(v) > 0 else 0 for v in vid_grid], dtype=int
            )

    gdf_wgs = gdf_m.to_crs("EPSG:4326")

    w_minx, w_miny, w_maxx, w_maxy = [round(float(v), 6) for v in gdf_wgs.total_bounds]
    grid_meta = {
        "crs_native": metric_crs,
        "crs_export": "EPSG:4326",
        "cell_size_m": float(cell_size_m),
        "nominal_utm_cell_area_ha": round((cell_size_m * cell_size_m) / 10_000.0, 4),
        "area_note": "Nominal UTM cell area (~0.03% conformal distortion vs EPSG:6933 at Jambi); non-accounting forensic grid.",
        "sub_factor": int(sub_factor),
        "nx": int(nx),
        "ny": int(ny),
        "total_cells": int(nx * ny),
        "origin_x_utm": round(origin_x, 2),
        "top_y_utm": round(top_y, 2),
        "bounds_wgs84": [w_minx, w_miny, w_maxx, w_maxy],
    }
    return gdf_wgs, grid_meta
