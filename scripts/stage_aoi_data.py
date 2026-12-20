"""Phase 1B Maintainer Staging Pipeline: clip & compress Jambi AOI datasets into `data/`.

Clips raw local archives (configured via `.env`) and cloud EO/topography/climate datasets
(Google Earth Engine) to the pilot AOI bounding box defined in `config/project_template.yaml`,
compresses outputs into tiled COGs with overviews and ZSTD GeoParquets/Parquets inside
tracked `data/`, enforces the GitHub-friendly size budget (default <= 35 MB total) and open
redistribution license guardrails, and writes `data/manifest.json` with SHA-256 checksums,
git commit SHA, and source provenance.

NOTE:
- Everyday playbook users and Quarto builds do NOT need to run this script once `data/`
  is staged; they read directly from tracked `data/` offline.
- Non-commercial / no-redistribution datasets (e.g., `CC BY-NC-SA 4.0` FABDEM or raw
  UNEP-WCMC WDPA polygons) are strictly excluded from tracked `data/`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
# Dataset versions read from Earth Engine (audit item 18, dataset currency, 2026-12-20).
JRC_TMF_ANNUAL_CHANGES = "projects/JRC/TMF/v1_2025/AnnualChanges"
# CHIRPS v3 daily: pentad totals split into days with ERA5 timing ("RNL"); 1981 onward like v2. CHC ends
# CHIRPS v2 production after December 2026 (chc.ucsb.edu/data/chirps). Monthly sums of the daily values
# are used, as before.
CHIRPS_DAILY = "UCSB-CHC/CHIRPS/V3/DAILY_RNL"
# VIIRS VNP64A1 v002 burned area (500 m, March 2012 onward), the successor record to MODIS MCD64A1.
VIIRS_BURNED_AREA = "NASA/VIIRS/002/VNP64A1"
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
import xarray as xr
import yaml
from dotenv import load_dotenv
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.mask import mask as rio_mask
from rasterio.warp import calculate_default_transform, reproject
from shapely import make_valid
from shapely.geometry import box

from vcsdmrv.catalog import (
    MANIFEST_IGNORED_DIRS,
    MANIFEST_IGNORED_NAMES,
    RESTRICTED_LICENSE_MARKERS,
    DataCatalog,
    compute_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
VECTOR_SUFFIXES = (".parquet", ".geoparquet", ".gpkg", ".geojson", ".shp")
RASTER_SUFFIXES = (".tif", ".tiff")


def load_project_config(config_path: Path) -> dict[str, Any]:
    """Load `config/project_template.yaml`."""
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def _require_env_dir(env_var: str) -> Path:
    """Resolve a required local directory environment variable safely (never defaults to `.`)."""
    raw = (os.environ.get(env_var) or "").strip()
    if not raw:
        raise EnvironmentError(
            f"Environment variable '{env_var}' is unset or empty. Populate it in `.env` first."
        )
    path = Path(raw).expanduser()
    if not path.exists() or not path.is_dir():
        raise FileNotFoundError(
            f"Directory configured in '{env_var}' does not exist: {path}"
        )
    return path


def _current_git_sha(repo_root: Path) -> str | None:
    """Return current HEAD git SHA if available, else None."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _init_ee(gee_project_id: str | None = None) -> Any:
    """Initialize Google Earth Engine using `.env` `GEE_PROJECT_ID`."""
    import ee

    project = (gee_project_id or os.environ.get("GEE_PROJECT_ID") or "").strip()
    if not project:
        raise EnvironmentError("GEE_PROJECT_ID must be set in `.env` for GEE staging tasks.")
    ee.Initialize(project=project)
    return ee


def bbox_to_geodataframe(
    bbox_wgs84: list[float],
    buffer_m: float = 0.0,
    metric_crs: str = "EPSG:32748",
) -> gpd.GeoDataFrame:
    """Create a single-polygon WGS84 GeoDataFrame from `[minx, miny, maxx, maxy]` with optional metric buffer."""
    geom = box(*bbox_wgs84)
    gdf = gpd.GeoDataFrame({"aoi_id": ["pilot_aoi"]}, geometry=[geom], crs="EPSG:4326")
    if buffer_m > 0:
        if not CRS.from_user_input(metric_crs).is_projected:
            raise ValueError(f"metric_crs '{metric_crs}' must be a projected CRS for meter buffers.")
        gdf = gdf.to_crs(metric_crs)
        gdf["geometry"] = gdf.geometry.buffer(buffer_m)
        gdf = gdf.to_crs("EPSG:4326")
    return gdf


def discover_matching_files(
    root_dir: Path,
    keywords: tuple[str, ...],
    suffixes: tuple[str, ...],
) -> list[Path]:
    """Find files under `root_dir` whose lowercase relative path matches any keyword & suffix."""
    if not root_dir.exists():
        return []
    matches: list[Path] = []
    for path in sorted(root_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        rel_lower = str(path.relative_to(root_dir)).lower()
        if not keywords or any(kw.lower() in rel_lower for kw in keywords):
            matches.append(path)
    return matches


def clip_vector_to_geoparquet(
    source_path: Path,
    bbox_wgs84: list[float],
    output_path: Path,
    buffer_m: float = 0.0,
    metric_crs: str = "EPSG:32748",
) -> dict[str, Any]:
    """Read a vector dataset using CRS-aware bbox filtering, repair geometries, clip, and write ZSTD GeoParquet."""
    aoi_gdf = bbox_to_geodataframe(bbox_wgs84, buffer_m=buffer_m, metric_crs=metric_crs)
    if source_path.suffix.lower() in (".parquet", ".geoparquet"):
        src = gpd.read_parquet(source_path)
    else:
        src = gpd.read_file(source_path, bbox=aoi_gdf)

    if src.crs is None:
        raise ValueError(f"Vector source {source_path} has no CRS defined; refusing silent assumption.")
    if src.crs.to_epsg() != 4326:
        src = src.to_crs("EPSG:4326")

    if not src.empty:
        invalid = ~src.geometry.is_valid
        if invalid.any():
            src = src.copy()
            src.loc[invalid, "geometry"] = src.loc[invalid, "geometry"].apply(make_valid)

    clipped = gpd.clip(src, aoi_gdf)
    clipped = clipped[~clipped.geometry.is_empty & clipped.geometry.notna()].copy()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    clipped.to_parquet(output_path, compression="zstd", index=False)
    return {
        "feature_count": int(len(clipped)),
        "crs": "EPSG:4326",
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 4),
    }


def _write_tiled_cog(
    array: np.ndarray,
    transform: Any,
    crs: Any,
    output_path: Path,
    *,
    nodata: float | int | None = None,
    band_descriptions: list[str] | None = None,
    tags: dict[str, str] | None = None,
    resampling: Resampling | None = None,
    compression: str = "DEFLATE",
) -> dict[str, Any]:
    """Write a 3D `(bands, H, W)` numpy array as a tiled compressed GeoTIFF with overviews."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    is_int = np.issubdtype(array.dtype, np.integer)
    chosen_resampling = resampling or (Resampling.nearest if is_int else Resampling.bilinear)

    profile = {
        "driver": "GTiff",
        "height": int(array.shape[1]),
        "width": int(array.shape[2]),
        "count": int(array.shape[0]),
        "dtype": str(array.dtype),
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": compression,
        "predictor": 2 if is_int else 3,
    }
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(array)
        if band_descriptions:
            for idx, desc in enumerate(band_descriptions, start=1):
                dst.set_band_description(idx, desc)
        if tags:
            dst.update_tags(**tags)
        if min(array.shape[1], array.shape[2]) >= 64:
            dst.build_overviews([2, 4, 8], chosen_resampling)
            dst.update_tags(ns="rio_overview", resampling=chosen_resampling.name)

    return {
        "shape": list(array.shape),
        "crs": str(crs),
        "dtype": str(array.dtype),
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 4),
    }


def clip_raster_to_cog(
    source_path: Path,
    bbox_wgs84: list[float],
    output_path: Path,
    target_crs: str | None = None,
    compression: str = "DEFLATE",
    dtype: str | None = None,
    resampling: Resampling | None = None,
    dst_nodata: float | int | None = None,
) -> dict[str, Any]:
    """Clip a raster to `bbox_wgs84` and write a tiled compressed GeoTIFF with overviews (COG-ready)."""
    aoi_wgs84 = bbox_to_geodataframe(bbox_wgs84)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(source_path) as src:
        if src.crs is None:
            raise ValueError(f"Raster source {source_path} has no CRS defined.")
        aoi_in_src = aoi_wgs84.to_crs(src.crs)
        out_image, out_transform = rio_mask(src, aoi_in_src.geometry, crop=True)
        out_crs = src.crs
        src_nodata = src.nodata
        band_descs = [d for d in (src.descriptions or ()) if d]

        resolved_dtype = np.dtype(dtype) if dtype else out_image.dtype
        is_int = np.issubdtype(resolved_dtype, np.integer)
        chosen_resampling = resampling or (Resampling.nearest if is_int else Resampling.bilinear)

        if dst_nodata is not None:
            resolved_nodata = dst_nodata
        elif src_nodata is not None:
            resolved_nodata = src_nodata
        else:
            resolved_nodata = 0 if resolved_dtype == np.uint8 else (-9999 if is_int else np.nan)

        needs_reproject = (
            target_crs is not None
            and CRS.from_user_input(src.crs) != CRS.from_user_input(target_crs)
        )

        if needs_reproject:
            dst_crs_obj = CRS.from_user_input(target_crs)
            dst_transform, dst_width, dst_height = calculate_default_transform(
                src.crs,
                dst_crs_obj,
                out_image.shape[2],
                out_image.shape[1],
                *rasterio.transform.array_bounds(out_image.shape[1], out_image.shape[2], out_transform),
            )
            reprojected = np.full(
                (out_image.shape[0], dst_height, dst_width),
                resolved_nodata,
                dtype=resolved_dtype,
            )
            for idx in range(out_image.shape[0]):
                reproject(
                    source=out_image[idx],
                    destination=reprojected[idx],
                    src_transform=out_transform,
                    src_crs=src.crs,
                    dst_transform=dst_transform,
                    dst_crs=dst_crs_obj,
                    resampling=chosen_resampling,
                    src_nodata=src_nodata,
                    dst_nodata=resolved_nodata,
                )
            out_image = reprojected
            out_transform = dst_transform
            out_crs = dst_crs_obj
        elif out_image.dtype != resolved_dtype:
            out_image = out_image.astype(resolved_dtype)

    info = _write_tiled_cog(
        out_image,
        out_transform,
        out_crs,
        output_path,
        nodata=resolved_nodata,
        band_descriptions=band_descs if len(band_descs) == out_image.shape[0] else None,
        resampling=chosen_resampling,
        compression=compression,
    )
    info["nodata"] = (
        None if (isinstance(resolved_nodata, float) and np.isnan(resolved_nodata)) else resolved_nodata
    )
    info["resampling"] = chosen_resampling.name
    return info


def _download_ee_image_to_cog(
    ee_image: Any,
    bbox_wgs84: list[float],
    output_path: Path,
    *,
    scale: int,
    crs: str,
    band_descriptions: list[str] | None = None,
    nodata: float | int | None = None,
    tags: dict[str, str] | None = None,
    resampling: Resampling | None = None,
) -> dict[str, Any]:
    """Download a single-file clipped GeoTIFF directly from GEE and re-pack as tiled COG."""
    import ee

    region = ee.Geometry.Rectangle(bbox_wgs84)
    url = ee_image.getDownloadURL(
        {
            "region": region,
            "scale": scale,
            "crs": crs,
            "format": "GEO_TIFF",
            "filePerBand": False,
        }
    )
    resp = requests.get(url, timeout=180)
    resp.raise_for_status()

    with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
        tmp.write(resp.content)
        tmp_path = Path(tmp.name)

    try:
        with rasterio.open(tmp_path) as src:
            arr = src.read()
            transform = src.transform
            src_crs = src.crs
            src_nodata = nodata if nodata is not None else src.nodata
        return _write_tiled_cog(
            arr,
            transform,
            src_crs,
            output_path,
            nodata=src_nodata,
            band_descriptions=band_descriptions,
            tags=tags,
            resampling=resampling,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def fuse_gem15_with_copdem_arrays(
    gem15_dtm: np.ndarray,
    copdem_elev: np.ndarray,
    *,
    datum_offset_m: float,
    gem15_vertical_datum: str = "EGM2008",
    copdem_vertical_datum: str = "EGM2008",
    gem15_nodata: float = -9999.0,
    copdem_nodata: float = -9999.0,
    water_mask: np.ndarray | None = None,
    land_void_fill: str = "delta_surface",
    holdout_seed: int = 11,
    reference_dtm: np.ndarray | None = None,
    reference_name: str = "FABDEM V1-2",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fuse GEM-15 DTM with COPDEM (EGM2008) for stereo voids and water bodies.

    Requires an explicit `datum_offset_m` (no silent `0.0` default) and reports overlap
    residual bias (`overlap_median_bias_m`, `overlap_rmse_m`) across valid non-water pixels
    to verify vertical datum alignment before mosaicking.

    COPDEM is a surface model (canopy and buildings included) while GEM-15 `dtm` is bare earth.
    Water pixels take COPDEM (a water surface carries no canopy). Land voids are filled with
    `land_void_fill`:
      - "delta_surface" (default): COPDEM plus the GEM-15 minus COPDEM difference interpolated
        from the void edge (delta surface fill, Luedeling et al. 2007, here with inverse-distance
        weights on edge pixels instead of a TIN), which removes the local canopy offset, floored at
        the AOI's 0.1th-percentile valid GEM-15 land height (river-bank voids);
      - "copdem": raw COPDEM (canopy-top heights in a bare-earth layer; the old behaviour);
      - "none": leave land voids as no-data.
    A hold-out test punches artificial voids into valid land and reports the fill error of both
    the delta fill and raw COPDEM against the true GEM-15 heights. An optional `reference_dtm`
    (FABDEM, a bare-earth COPDEM; CC BY-NC-SA 4.0, so used for comparison only and never written
    out) adds its own hold-out error and its difference from each fill inside the real voids.
    """
    if land_void_fill not in ("delta_surface", "copdem", "none"):
        raise ValueError("land_void_fill must be 'delta_surface', 'copdem' or 'none'.")
    if gem15_dtm.shape != copdem_elev.shape:
        raise ValueError(
            f"Shape mismatch between GEM-15 {gem15_dtm.shape} and COPDEM {copdem_elev.shape}."
        )
    if not np.isfinite(datum_offset_m):
        raise ValueError("datum_offset_m must be a finite float.")

    gem_valid = np.isfinite(gem15_dtm) & (gem15_dtm != gem15_nodata)
    cop_valid = np.isfinite(copdem_elev) & (copdem_elev != copdem_nodata)
    gem_aligned = np.where(
        gem_valid, gem15_dtm.astype(np.float32) + np.float32(datum_offset_m), np.nan
    )
    cop_clean = np.where(cop_valid, copdem_elev.astype(np.float32), np.nan)

    water_bool = np.zeros_like(gem_valid, dtype=bool)
    if water_mask is not None:
        if water_mask.shape != gem15_dtm.shape:
            raise ValueError("water_mask shape must match DEM shape.")
        water_bool = water_mask.astype(bool)

    use_copdem_water = water_bool & cop_valid
    land_void = (~gem_valid) & (~water_bool) & cop_valid
    valid_land = gem_valid & cop_valid & (~water_bool)
    fused = np.where(use_copdem_water, cop_clean, gem_aligned)
    fill_detail: dict[str, Any] = {"method": land_void_fill}
    if land_void.any():
        if land_void_fill == "copdem":
            fused = np.where(land_void, cop_clean, fused)
        elif land_void_fill == "delta_surface":
            delta = np.where(valid_land, gem_aligned - cop_clean, np.nan)
            filled_delta = _interpolate_delta_into_voids(delta, land_void, valid_land)
            fill = cop_clean + filled_delta
            # Plausibility floor: voids on river banks borrow canopy offsets from riparian forest and can
            # land below the water. Do not go below the AOI's 0.1th-percentile valid GEM-15 land height,
            # unless COPDEM itself is lower there.
            floor_m = float(np.percentile(gem_aligned[valid_land], 0.1)) if valid_land.any() else -np.inf
            floor = np.minimum(cop_clean, np.float32(floor_m))
            floored = land_void & (fill < floor)
            fill = np.where(floored, floor, fill)
            fused = np.where(land_void, fill, fused)
            fill_detail["median_delta_applied_m"] = round(float(np.nanmedian(filled_delta[land_void])), 3)
            fill_detail["floor_m"] = round(floor_m, 2)
            fill_detail["floored_pixels"] = int(floored.sum())
        ref = None
        if reference_dtm is not None:
            ref = np.where(np.isfinite(reference_dtm) & (reference_dtm != -9999.0), reference_dtm, np.nan).astype(np.float32)
        fill_detail["holdout"] = _delta_fill_holdout(
            gem_aligned, cop_clean, valid_land, land_void, seed=holdout_seed, reference=ref, reference_name=reference_name
        )
        fill_detail["holdout_largest_void_size"] = _delta_fill_holdout(
            gem_aligned, cop_clean, valid_land, land_void, seed=holdout_seed, reference=ref,
            reference_name=reference_name, size="max", n_holes=15,
        )
        if ref is not None:
            in_void = land_void & np.isfinite(ref)
            if in_void.any():
                d_fill = (fused - ref)[in_void]
                d_cop = (cop_clean - ref)[in_void]
                fill_detail["real_voids_vs_reference"] = {
                    "reference": reference_name,
                    "reference_licence": "CC BY-NC-SA 4.0 (comparison only; no reference pixels are bundled)",
                    "n_pixels": int(in_void.sum()),
                    "fill_minus_reference_median_m": round(float(np.median(d_fill)), 3),
                    "fill_minus_reference_mae_m": round(float(np.mean(np.abs(d_fill))), 3),
                    "raw_copdem_minus_reference_median_m": round(float(np.median(d_cop)), 3),
                    "raw_copdem_minus_reference_mae_m": round(float(np.mean(np.abs(d_cop))), 3),
                }
    use_copdem = use_copdem_water | (land_void if land_void_fill != "none" else np.zeros_like(land_void))

    overlap_land = gem_valid & cop_valid & (~water_bool)
    if np.any(overlap_land):
        diff = gem_aligned[overlap_land] - cop_clean[overlap_land]
        overlap_median_bias_m = round(float(np.median(diff)), 4)
        overlap_rmse_m = round(float(np.sqrt(np.mean(diff * diff))), 4)
    else:
        overlap_median_bias_m = None
        overlap_rmse_m = None

    filled_pixels = int(np.sum(use_copdem))
    total_pixels = int(fused.size)
    remaining_voids = int(np.sum(~np.isfinite(fused)))

    stats = {
        "gem15_vertical_datum": gem15_vertical_datum,
        "copdem_vertical_datum": copdem_vertical_datum,
        "target_vertical_datum": copdem_vertical_datum,
        "datum_offset_applied_m": float(datum_offset_m),
        "overlap_land_pixels": int(np.sum(overlap_land)),
        "overlap_median_bias_m": overlap_median_bias_m,
        "overlap_rmse_m": overlap_rmse_m,
        "total_pixels": total_pixels,
        "copdem_patched_pixels": filled_pixels,
        "copdem_patched_pct": round(100.0 * filled_pixels / max(total_pixels, 1), 3),
        "water_pixels_from_copdem": int(np.sum(use_copdem_water)),
        "land_void_pixels": int(np.sum(land_void)),
        "land_void_pct": round(100.0 * float(np.sum(land_void)) / max(total_pixels, 1), 3),
        "land_void_fill": fill_detail,
        "remaining_void_pixels": remaining_voids,
    }
    return fused, stats


def _interpolate_delta_into_voids(
    delta: np.ndarray,
    void: np.ndarray,
    valid: np.ndarray,
    *,
    edge_px: int = 2,
    k: int = 8,
    power: float = 2.0,
) -> np.ndarray:
    """Inverse-distance interpolation of `delta` from the valid pixels bordering each void."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    out = np.full(delta.shape, np.nan, dtype=np.float32)
    edge = ndimage.binary_dilation(void, iterations=edge_px) & valid & np.isfinite(delta)
    er, ec = np.nonzero(edge)
    vr, vc = np.nonzero(void)
    if len(vr) == 0:
        return out
    if len(er) == 0:
        out[void] = float(np.nanmedian(delta)) if np.isfinite(delta).any() else 0.0
        return out
    tree = cKDTree(np.column_stack([er, ec]))
    kk = min(k, len(er))
    dist, idx = tree.query(np.column_stack([vr, vc]), k=kk)
    if kk == 1:
        dist, idx = dist[:, None], idx[:, None]
    w = 1.0 / np.maximum(dist, 0.5) ** power
    vals = delta[er, ec][idx]
    out[vr, vc] = (np.sum(w * vals, axis=1) / np.sum(w, axis=1)).astype(np.float32)
    return out


def _delta_fill_holdout(
    gem: np.ndarray,
    cop: np.ndarray,
    valid_land: np.ndarray,
    real_voids: np.ndarray,
    *,
    n_holes: int = 40,
    seed: int = 11,
    reference: np.ndarray | None = None,
    reference_name: str = "FABDEM V1-2",
    size: str = "median",
) -> dict[str, Any]:
    """Hold-out test: artificial voids in valid land, sized like the real ones, filled both ways.

    `size="median"` uses discs the size of the median real void; `size="max"` the largest one.
    """
    from scipy import ndimage

    labels, n = ndimage.label(real_voids)
    sizes = np.bincount(labels.ravel())[1:] if n else np.array([])
    ref_px = (np.max(sizes) if size == "max" else np.median(sizes)) if len(sizes) else 25
    radius = int(np.clip(np.sqrt(ref_px / np.pi), 3, 30))
    interior = ndimage.binary_erosion(valid_land, iterations=radius + 3)
    rr, cc = np.nonzero(interior)
    if len(rr) == 0:
        return {"status": "not_run_no_interior"}
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(rr), size=min(n_holes, len(rr)), replace=False)
    yy, xx = np.ogrid[: gem.shape[0], : gem.shape[1]]
    holes = np.zeros(gem.shape, dtype=bool)
    for i in pick:
        holes |= (yy - rr[i]) ** 2 + (xx - cc[i]) ** 2 <= radius ** 2
    holes &= valid_land
    train = valid_land & ~holes
    delta = np.where(train, gem - cop, np.nan)
    filled = cop + _interpolate_delta_into_voids(delta, holes, train)
    err_delta = (filled - gem)[holes]
    err_cop = (cop - gem)[holes]

    def _s(e: np.ndarray) -> dict[str, float]:
        e = e[np.isfinite(e)]
        return {"bias_m": round(float(np.mean(e)), 3), "rmse_m": round(float(np.sqrt(np.mean(e * e))), 3),
                "mae_m": round(float(np.mean(np.abs(e))), 3)}

    extra: dict[str, Any] = {}
    if reference is not None:
        err_ref = (reference - gem)[holes]
        if np.isfinite(err_ref).any():
            extra = {"reference_dtm": {"name": reference_name, **_s(err_ref)}}
    return {
        **extra,
        "n_holes": int(len(pick)),
        "hole_radius_px": radius,
        "real_void_components": int(n),
        "real_void_median_px": float(np.median(sizes)) if len(sizes) else None,
        "real_void_max_px": int(sizes.max()) if len(sizes) else None,
        "held_out_pixels": int(holes.sum()),
        "delta_surface_fill": _s(err_delta),
        "raw_copdem": _s(err_cop),
    }


def stage_local_cckp_cmip6(
    cckp_root: Path,
    bbox_wgs84: list[float],
    output_path: Path,
    variables: tuple[str, ...] = ("cdd", "spei12", "hd35", "txx", "rx5day", "pr", "tas", "tasmax"),
) -> dict[str, Any]:
    """Extract AOI-mean World Bank CCKP CMIP6 climatologies (historical, SSP2-4.5, SSP5-8.5)."""
    cmip6_dir = cckp_root / "cmip6-x0.25"
    if not cmip6_dir.exists():
        raise FileNotFoundError(f"Expected World Bank CCKP directory at {cmip6_dir}")

    minx, miny, maxx, maxy = bbox_wgs84
    cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
    rows: list[dict[str, Any]] = []

    for var in variables:
        var_dir = cmip6_dir / var
        if not var_dir.exists():
            continue
        for nc_path in sorted(var_dir.rglob("climatology-*-annual-mean_*.nc")):
            name = nc_path.name
            if "(1)" in name:
                continue
            scenario = nc_path.parent.name.replace("ensemble-all-", "")
            if scenario not in ("historical", "ssp245", "ssp585"):
                continue
            parts = name.replace(".nc", "").split("_")
            stat = parts[-2] if len(parts) >= 2 else "unknown"
            period = parts[-1] if len(parts) >= 1 else "unknown"
            if stat not in ("median", "p10", "p90"):
                continue

            with xr.open_dataset(nc_path) as ds:
                lat_name = "lat" if "lat" in ds.coords else "latitude"
                lon_name = "lon" if "lon" in ds.coords else "longitude"
                data_vars = [v for v in ds.data_vars if v not in ("spatial_ref", "crs")]
                if not data_vars:
                    continue
                da = ds[data_vars[0]]
                # Select nearest 0.25 deg cell(s) to Jambi AOI center
                sel = da.sel({lat_name: cy, lon_name: cx}, method="nearest")
                val = float(np.nanmean(sel.values))
                units = str(da.attrs.get("units", ""))
            rows.append(
                {
                    "variable": var,
                    "scenario": scenario,
                    "statistic": stat,
                    "period": period,
                    "value": round(val, 4) if np.isfinite(val) else np.nan,
                    "units": units,
                    "source": f"WorldBank-CCKP:cmip6-x0.25/{var}/{name}",
                }
            )

    df = pd.DataFrame(rows).sort_values(["variable", "scenario", "period", "statistic"]).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, compression="zstd", index=False)
    return {"rows": int(len(df)), "size_mb": round(output_path.stat().st_size / (1024 * 1024), 4)}


def stage_local_socio_governance(
    peat_root: Path,
    bbox_wgs84: list[float],
    output_path: Path,
    buffer_m: float = 5000.0,
    metric_crs: str = "EPSG:32748",
) -> dict[str, Any]:
    """Clip open Indonesian governance & hazard vectors (Kawasan Hutan, concessions, burn scars, canals)."""
    vec_dir = peat_root / "prims" / "PRIMS_BRGM_Downloads" / "vectors"
    aoi_gdf = bbox_to_geodataframe(bbox_wgs84, buffer_m=buffer_m, metric_crs=metric_crs)

    candidates = [
        ("kawasan_hutan", vec_dir / "prims_kawasan_hutan.geojson"),
        ("concession", vec_dir / "prims_konsesi.geojson"),
        ("burnscar_2015_2019", vec_dir / "prims_burnscar_2015_2019.geojson"),
        ("canal_network", vec_dir / "prims_jaringan_kanal.geojson"),
    ]
    frames: list[gpd.GeoDataFrame] = []
    counts: dict[str, int] = {}

    for layer_type, path in candidates:
        if not path.exists():
            continue
        src = gpd.read_file(path, bbox=aoi_gdf)
        if src.empty:
            counts[layer_type] = 0
            continue
        if src.crs is None:
            src = src.set_crs("EPSG:4326")
        elif src.crs.to_epsg() != 4326:
            src = src.to_crs("EPSG:4326")
        invalid = ~src.geometry.is_valid
        if invalid.any():
            src = src.copy()
            src.loc[invalid, "geometry"] = src.loc[invalid, "geometry"].apply(make_valid)
        clipped = gpd.clip(src, aoi_gdf)
        clipped = clipped[~clipped.geometry.is_empty & clipped.geometry.notna()].copy()
        if clipped.empty:
            counts[layer_type] = 0
            continue

        # Extract homogeneous geometry dimension (polygons vs lines) from any GeometryCollection clip artifacts
        from shapely.geometry import GeometryCollection, MultiLineString, MultiPolygon

        def _filter_geom_dim(geom: Any, want_lines: bool) -> Any | None:
            if geom is None or geom.is_empty:
                return None
            target_types = ("LineString", "MultiLineString") if want_lines else ("Polygon", "MultiPolygon")
            if geom.geom_type in target_types:
                return geom
            if isinstance(geom, GeometryCollection):
                parts = [g for g in geom.geoms if g.geom_type in target_types and not g.is_empty]
                if not parts:
                    return None
                if len(parts) == 1:
                    return parts[0]
                return MultiLineString(parts) if want_lines else MultiPolygon(
                    [p for g in parts for p in (g.geoms if g.geom_type == "MultiPolygon" else [g])]
                )
            return None

        want_lines = layer_type == "canal_network"
        clipped["geometry"] = clipped.geometry.apply(lambda g: _filter_geom_dim(g, want_lines))
        clipped = clipped[clipped.geometry.notna() & (~clipped.geometry.is_empty)].copy()
        if clipped.empty:
            counts[layer_type] = 0
            continue

        # Standardize minimal attribute schema to keep GeoParquet compact & clean
        label_cols = [c for c in clipped.columns if c != "geometry"]
        first_label = (
            clipped[label_cols[0]].astype(str) if label_cols else pd.Series(["unknown"] * len(clipped))
        )
        std = gpd.GeoDataFrame(
            {
                "layer_type": layer_type,
                "source_file": path.name,
                "label": first_label.values,
            },
            geometry=clipped.geometry.values,
            crs="EPSG:4326",
        )
        frames.append(std)
        counts[layer_type] = int(len(std))

    if not frames:
        raise FileNotFoundError(f"No governance/socio layers intersected Jambi AOI under {vec_dir}.")

    combined = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs="EPSG:4326")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(output_path, compression="zstd", index=False)
    return {
        "feature_count": int(len(combined)),
        "by_layer": counts,
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 4),
    }


def _classify_kawasan_hutan_code(ket: str, fungsi_code: float | int | None) -> tuple[str, bool]:
    """Map KLHK KET/FUNGSIKWS strings to canonical Indonesian forest-estate codes and statutory protection flag."""
    text = (ket or "").strip().lower()
    code_int = int(fungsi_code) if fungsi_code is not None and pd.notna(fungsi_code) else -1
    if code_int == 100700 or "areal penggunaan lain" in text or text == "apl":
        return "APL", False
    if code_int == 100100 or "hutan lindung" in text:
        return "HL", True
    if code_int == 100260 or "taman hutan raya" in text or "tahura" in text:
        return "TAHURA", True
    if code_int in (100210, 100220, 100230, 100240, 100250) or any(
        k in text for k in ("cagar alam", "suaka margasatwa", "taman nasional", "taman wisata alam", "konservasi")
    ):
        return "HK", True
    if code_int == 100300 or "hutan produksi tetap" in text:
        return "HP", False
    if code_int == 100400 or "hutan produksi terbatas" in text:
        return "HPT", False
    if code_int == 100500 or "konversi" in text:
        return "HPK", False
    if "tubuh air" in text or "perairan" in text:
        return "WATER", False
    return "OTHER", False


def stage_local_kawasan_hutan_2025(
    socio_root: Path,
    bbox_wgs84: list[float],
    output_path: Path,
    buffer_m: float = 10000.0,
    metric_crs: str = "EPSG:32748",
) -> dict[str, Any]:
    """Clip official Kemenhut (formerly KLHK) Kawasan Hutan 2025 polygons to buffered AOI with standardized legal attributes."""
    candidates = discover_matching_files(socio_root, ("kawasan_hutan_2025", "kawasan_hutan"), VECTOR_SUFFIXES)
    if not candidates:
        raise FileNotFoundError(f"No Kawasan Hutan vector found under {socio_root}.")
    chosen = next((p for p in candidates if "2025" in p.name.lower()), candidates[0])

    aoi_gdf = bbox_to_geodataframe(bbox_wgs84, buffer_m=buffer_m, metric_crs=metric_crs)
    if chosen.suffix.lower() in (".parquet", ".geoparquet"):
        src = gpd.read_parquet(chosen)
        if src.crs is None:
            raise ValueError(f"Kawasan Hutan file '{chosen.name}' has no CRS metadata; refusing silent EPSG:4326 assumption.")
        if src.crs.to_epsg() != 4326:
            src = src.to_crs("EPSG:4326")
    else:
        probe = gpd.read_file(chosen, rows=1)
        if probe.crs is None:
            raise ValueError(f"Kawasan Hutan file '{chosen.name}' has no CRS metadata; refusing silent EPSG:4326 assumption.")
        aoi_native = aoi_gdf.to_crs(probe.crs)
        src = gpd.read_file(chosen, bbox=tuple(aoi_native.total_bounds))
        if src.crs is None:
            raise ValueError(f"Kawasan Hutan file '{chosen.name}' lost CRS on read.")
        if src.crs.to_epsg() != 4326:
            src = src.to_crs("EPSG:4326")

    if src.empty:
        raise ValueError(f"No Kawasan Hutan polygons intersected Jambi AOI in {chosen.name}.")

    invalid = ~src.geometry.is_valid
    if invalid.any():
        src = src.copy()
        src.loc[invalid, "geometry"] = src.loc[invalid, "geometry"].apply(make_valid)

    clipped = gpd.clip(src, aoi_gdf)
    clipped = clipped[~clipped.geometry.is_empty & clipped.geometry.notna()].copy()

    from shapely.geometry import GeometryCollection, MultiPolygon

    def _extract_poly(geom: Any) -> Any | None:
        if geom is None or geom.is_empty:
            return None
        if geom.geom_type in ("Polygon", "MultiPolygon"):
            return geom
        if isinstance(geom, GeometryCollection):
            polys = [
                p
                for g in geom.geoms
                if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty
                for p in (g.geoms if g.geom_type == "MultiPolygon" else [g])
            ]
            if not polys:
                return None
            return polys[0] if len(polys) == 1 else MultiPolygon(polys)
        return None

    clipped["geometry"] = clipped.geometry.apply(_extract_poly)
    clipped = clipped[clipped.geometry.notna() & (~clipped.geometry.is_empty)].copy()

    def _col(df: gpd.GeoDataFrame, name: str) -> pd.Series:
        if name in df.columns:
            return df[name]
        return pd.Series([None] * len(df), index=df.index)

    ket_s = _col(clipped, "KET").fillna("").astype(str)
    fungsi_s = _col(clipped, "FUNGSIKWS")
    remark_s = _col(clipped, "REMARK").fillna("").astype(str)

    codes: list[str] = []
    prot_flags: list[bool] = []
    for k_val, f_val in zip(ket_s, fungsi_s):
        c, is_p = _classify_kawasan_hutan_code(k_val, f_val)
        codes.append(c)
        prot_flags.append(is_p)

    out_gdf = gpd.GeoDataFrame(
        {
            "fungsi_code": pd.to_numeric(fungsi_s, errors="coerce"),
            "kh_code": codes,
            "ket": ket_s.values,
            "is_statutory_protected": prot_flags,
            "noskkws": _col(clipped, "NOSKKWS").fillna("").astype(str).values,
            "tglskkws": _col(clipped, "TGLSKKWS").fillna("").astype(str).values,
            "namobj": _col(clipped, "NAMOBJ").fillna("").astype(str).values,
            "remark": remark_s.values,
            "sk_overlap_flag": remark_s.str.lower().str.contains("tumpang tindih", regex=False).values,
        },
        geometry=clipped.geometry.values,
        crs="EPSG:4326",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_gdf.to_parquet(output_path, compression="zstd", index=False)
    return {
        "source_file": chosen.name,
        "feature_count": int(len(out_gdf)),
        "kh_classes": {str(k): int(v) for k, v in out_gdf["kh_code"].value_counts().items()},
        "sk_overlap_features": int(out_gdf["sk_overlap_flag"].sum()),
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 4),
    }


def stage_gee_worldpop_2024(
    bbox_wgs84: list[float],
    output_path: Path,
    buffer_m: float = 10000.0,
    metric_crs: str = "EPSG:32748",
    year: int = 2024,
    country_iso3: str = "IDN",
) -> dict[str, Any]:
    """Stage WorldPop 100 m settlement-constrained population (R2025A v1) as zero-filled areal density.

    WorldPop R2025A masks uninhabited non-built cells in GEE and stores counts per ~92.8 m x 92.2 m
    3-arc-second pixel. We unmask uninhabited interior pixels to 0.0 and convert counts via
    `pixelArea()` to persons per 10,000 m^2 (100 m x 100 m cell) prior to metric projection
    so zonal sums and densities do not inflate settlement-only density. Average resampling onto the metric
    grid keeps totals close to the source, not exactly equal (audit M35-17).
    """
    ee = _init_ee()
    aoi_buf = bbox_to_geodataframe(bbox_wgs84, buffer_m=buffer_m, metric_crs=metric_crs)
    buf_bbox = [float(x) for x in aoi_buf.total_bounds]
    region = ee.Geometry.Rectangle(buf_bbox)

    wp_raw = (
        ee.ImageCollection("WorldPop/GP/100m/R2025A/v1/pop")
        .filter(ee.Filter.eq("country", str(country_iso3).upper()))
        .filter(ee.Filter.eq("year", int(year)))
        .first()
        .select(["population"])
    )
    # Zero-filled conversion: unmask uninhabited land to 0.0, convert count/pixelArea -> persons per 100 m cell (1 ha)
    wp_density_per_100m = (
        wp_raw.unmask(0.0)
        .divide(ee.Image.pixelArea())
        .multiply(10_000.0)
        .clip(region)
        .toFloat()
        .unmask(-9999.0)
    )
    return _download_ee_image_to_cog(
        wp_density_per_100m,
        buf_bbox,
        output_path,
        scale=100,
        crs=metric_crs,
        band_descriptions=[f"worldpop_{year}_persons_per_100m_cell_mass_conserved"],
        nodata=-9999.0,
        resampling=Resampling.average,
        tags={
            "source": f"GEE:WorldPop/GP/100m/R2025A/v1/pop({country_iso3},{year},settlement_constrained_unmasked0_zero_filled)",
            "units": "persons_per_100m_cell",
            "license": "CC BY 4.0",
        },
    )


def stage_osm_accessibility_network(
    bbox_wgs84: list[float],
    output_path: Path,
    buffer_m: float = 10000.0,
    metric_crs: str = "EPSG:32748",
) -> dict[str, Any]:
    """Fetch OpenStreetMap roads and rivers/waterways over buffered AOI via Overpass API."""
    from shapely.geometry import LineString

    aoi_buf = bbox_to_geodataframe(bbox_wgs84, buffer_m=buffer_m, metric_crs=metric_crs)
    minx, miny, maxx, maxy = [float(x) for x in aoi_buf.total_bounds]
    query = (
        f"[out:json][timeout:60];"
        f"(way['highway']({miny:.5f},{minx:.5f},{maxy:.5f},{maxx:.5f});"
        f"way['waterway'~'^(river|canal|stream)$']({miny:.5f},{minx:.5f},{maxy:.5f},{maxx:.5f}););"
        f"out body geom;"
    )
    endpoints = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.private.coffee/api/interpreter",
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    ]
    payload: dict[str, Any] | None = None
    used_endpoint = ""
    last_err: Exception | None = None
    for url in endpoints:
        try:
            resp = requests.post(
                url,
                data={"data": query},
                headers={"User-Agent": "vcsfordmrv-playbook/0.1 (open-science dMRV)", "Accept": "application/json"},
                timeout=90,
            )
            resp.raise_for_status()
            data = resp.json()
            if "elements" in data:
                payload = data
                used_endpoint = url
                break
        except Exception as exc:
            last_err = exc
            continue

    if payload is None:
        raise RuntimeError(f"Overpass OSM staging failed across all endpoints: {last_err}")

    rows: list[dict[str, Any]] = []
    geoms: list[LineString] = []
    for el in payload.get("elements", []):
        if el.get("type") != "way":
            continue
        pts = el.get("geometry") or []
        if len(pts) < 2:
            continue
        coords = [(float(p["lon"]), float(p["lat"])) for p in pts]
        tags = el.get("tags") or {}
        if "highway" in tags:
            net_type = "road"
            osm_cls = str(tags["highway"])
        elif "waterway" in tags:
            net_type = "waterway"
            osm_cls = str(tags["waterway"])
        else:
            continue
        rows.append(
            {
                "osm_id": int(el["id"]),
                "network_type": net_type,
                "osm_class": osm_cls,
                "name": str(tags.get("name", "")),
            }
        )
        geoms.append(LineString(coords))

    if not geoms:
        raise ValueError("Overpass query returned zero OSM road/waterway ways for the Jambi AOI.")

    gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:4326")
    clipped = gpd.clip(gdf, aoi_buf)
    clipped = clipped[~clipped.geometry.is_empty & clipped.geometry.notna()].copy()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clipped.to_parquet(output_path, compression="zstd", index=False)
    return {
        "endpoint": used_endpoint,
        "feature_count": int(len(clipped)),
        "by_type": {str(k): int(v) for k, v in clipped["network_type"].value_counts().items()},
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 4),
    }


def stage_local_bps_podes_2024(
    podes_dir: Path,
    bnd_dir: Path,
    bbox_wgs84: list[float],
    output_path: Path,
    buffer_m: float = 10000.0,
    metric_crs: str = "EPSG:32748",
) -> dict[str, Any]:
    """Join BPS PODES 2024 disseminated village indicators to clipped BIG desa polygons."""
    import pyogrio
    import shapely

    desa_files = discover_matching_files(bnd_dir, ("desa",), VECTOR_SUFFIXES)
    if not desa_files:
        raise FileNotFoundError(f"No BIG desa boundary file found under {bnd_dir}.")
    desa_path = desa_files[0]

    aoi_buf = bbox_to_geodataframe(bbox_wgs84, buffer_m=buffer_m, metric_crs=metric_crs)
    buf_bounds = tuple(float(x) for x in aoi_buf.total_bounds)
    desa_raw = (
        gpd.read_parquet(desa_path, bbox=buf_bounds)
        if desa_path.suffix.lower() == ".parquet"
        else gpd.read_file(desa_path, bbox=buf_bounds)
    )
    if desa_raw.crs is None:
        raise ValueError(f"BIG desa boundary layer {desa_path.name} has no CRS defined.")
    if desa_raw.crs.to_epsg() != 4326:
        desa_raw = desa_raw.to_crs("EPSG:4326")
    desa_raw = desa_raw[desa_raw.geometry.notna() & (~desa_raw.geometry.is_empty)].copy()
    desa_raw["geometry"] = desa_raw.geometry.apply(lambda g: g if g.is_valid else shapely.make_valid(g))
    desa_clip = gpd.clip(desa_raw, aoi_buf)
    desa_clip = desa_clip[desa_clip.geometry.notna() & (~desa_clip.geometry.is_empty)].copy()
    desa_clip = desa_clip[desa_clip.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    if desa_clip.empty:
        raise ValueError("Clipped BIG desa layer is empty for the configured AOI.")

    id_col = next((c for c in ("a4bps", "KDEBPS", "iddesa") if c in desa_clip.columns), None)
    if id_col is None:
        raise ValueError(f"BIG desa boundary layer missing BPS 10-digit village code column: {list(desa_clip.columns)}")
    desa_clip["iddesa"] = desa_clip[id_col].astype(str).str.strip()
    prov_codes = sorted({code[:2] for code in desa_clip["iddesa"] if len(code) >= 2 and code[:2].isdigit()})
    if not prov_codes:
        raise ValueError("Could not extract 2-digit BPS province codes from clipped BIG desa layer.")

    dbf_dir = podes_dir / "data" if (podes_dir / "data").is_dir() else podes_dir
    dbf_files = sorted(dbf_dir.glob("podes2024_desa_*.dbf"))
    if not dbf_files:
        raise FileNotFoundError(f"No podes2024_desa_*.dbf files found under {dbf_dir}.")

    where_clause = " OR ".join(f"R101 = '{p}'" for p in prov_codes)
    podes_parts: list[pd.DataFrame] = []
    for idx, dbf_path in enumerate(dbf_files):
        info = pyogrio.read_info(dbf_path)
        fields_upper = {f.upper(): f for f in info["fields"]}
        r101_name = fields_upper.get("R101")
        part_where = where_clause.replace("R101", r101_name) if r101_name else None
        part = pyogrio.read_dataframe(dbf_path, where=part_where)
        part.columns = [c.lower() for c in part.columns]
        part["iddesa"] = part["iddesa"].astype(str).str.strip()
        if idx > 0:
            dup_cols = [c for c in part.columns if c in podes_parts[0].columns and c != "iddesa"]
            part = part.drop(columns=dup_cols)
        podes_parts.append(part)

    podes = podes_parts[0]
    for part in podes_parts[1:]:
        podes = podes.merge(part, on="iddesa", how="inner")

    def _num(series: pd.Series) -> pd.Series:
        return pd.to_numeric(series, errors="coerce")

    def _col(name: str) -> pd.Series:
        return podes[name] if name in podes.columns else pd.Series(np.nan, index=podes.index)

    forest_edge_map = {1: "inside_forest", 2: "edge_forest", 3: "outside_forest"}
    forest_tenure_map = {1: "state_forest", 2: "private_forest", 3: "customary_hutan_adat"}
    forest_dep_map = {1: "high", 2: "medium", 3: "low", 4: "none"}
    agri_sub_map = {
        1: "food_crops",
        2: "horticulture",
        3: "plantation",
        4: "livestock",
        5: "fishery",
        6: "forestry",
        7: "agri_services",
    }
    road_4wd_map = {1: "all_year", 2: "seasonal_limited", 3: "dry_season_only", 4: "impassable"}
    signal_map = {1: "very_strong", 2: "strong", 3: "weak", 4: "none"}

    podes_clean = pd.DataFrame(
        {
            "iddesa": podes["iddesa"],
            "urban_rural": _num(_col("r105")).map({1: "urban", 2: "rural"}).fillna("unknown"),
            "has_official_village_map": (_num(_col("r302")) == 1),
            "forest_edge_status": _num(_col("r309a")).map(forest_edge_map).fillna("unknown"),
            "forest_tenure_status": _num(_col("r309b")).map(forest_tenure_map).fillna("none"),
            "forest_dependence_level": _num(_col("r309d")).map(forest_dep_map).fillna("none"),
            "has_social_forestry_2023": (_num(_col("r309e")) == 1),
            "has_protected_wildlife_flora": (_num(_col("r310")) == 1),
            "primary_livelihood_agri": (_num(_col("r403a")) == 1),
            "agri_subsector": _num(_col("r403b1")).map(agri_sub_map).fillna("non_agri"),
            "uses_fuelwood": (_num(_col("r503a10")) == 1),
            "fuelwood_from_forest_estate": (_num(_col("r503c")) == 2),
            "has_tree_planting_critical_land": _num(_col("r515a")).isin([1, 2]),
            "has_active_env_group": (_num(_col("r516")) == 1),
            "agri_burning_practice": (_num(_col("r517")) == 1),
            "flood_occurred_2023_2024": (_num(_col("r601bk2")) == 1),
            "flood_events_2023": _num(_col("r601bk3")).fillna(0).astype(int),
            "karhutla_occurred_2023_2024": (_num(_col("r601ik2")) == 1),
            "karhutla_events_2023": _num(_col("r601ik3")).fillna(0).astype(int),
            "drought_occurred_2023_2024": (_num(_col("r601jk2")) == 1),
            "has_disaster_ews": (_num(_col("r604a")) == 1),
            "has_canal_drainage_maint": (_num(_col("r604e")) == 1),
            "is_destana": (_num(_col("r605a")) == 1),
            "is_proklim": (_num(_col("r605b")) == 1),
            "sktm_poverty_letters_2023": _num(_col("r710")).fillna(0).astype(int),
            "lembaga_adat_count": _num(_col("r809c")).fillna(0).astype(int),
            "farmer_group_count": _num(_col("r809d")).fillna(0).astype(int),
            "road_4wd_status": _num(_col("r1001b2")).map(road_4wd_map).fillna("unknown"),
            "road_4wd_passable_all_year": (_num(_col("r1001b2")) == 1),
            "mobile_signal_strength": _num(_col("r1005c")).map(signal_map).fillna("unknown"),
            "has_4g_5g_internet": (_num(_col("r1005d")) == 1),
            "mass_conflict_past_yr": (_num(_col("r1301a")) == 1),
            "arson_crime_past_yr": (_num(_col("r1303a5k3")) == 1),
            "bumdes_units": _num(_col("r1403a")).fillna(0).astype(int),
            # Blok XIV r1403b is a combined item ("Tanah kas desa/ulayat"); do not conflate routine village treasury land with Indigenous ulayat
            "has_tanah_kas_desa_or_ulayat": (_num(_col("r1403b")) == 1),
            "has_village_forest": (_num(_col("r1403f")) == 1),
            # Blok XV r1501a_k3 ("Penggunaan Dana Desa pada tahun 2023: BLT Tiga Bulan Pertama")
            "blt_poor_households_2023": _num(_col("r1501a_k3")).fillna(0).astype(int),
            "has_bpd": (_num(_col("r1603a")) == 1),
            "has_bpd_women": (_num(_col("r1603b")) == 1),
        }
    )

    keep_bnd = ["iddesa", "geometry"]
    rename_bnd = {}
    for src, dst in [
        ("a1name", "prov_name"),
        ("a2name", "kab_name"),
        ("a3name", "kec_name"),
        ("a4name", "desa_name"),
        ("a4type", "admin_type"),
    ]:
        if src in desa_clip.columns:
            keep_bnd.append(src)
            rename_bnd[src] = dst

    out_gdf = desa_clip[keep_bnd].rename(columns=rename_bnd).merge(podes_clean, on="iddesa", how="inner")
    out_gdf = gpd.GeoDataFrame(out_gdf, geometry="geometry", crs="EPSG:4326")
    out_gdf["geometry"] = out_gdf.geometry.apply(lambda g: shapely.force_2d(g) if g is not None else g)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_gdf.to_parquet(output_path, compression="zstd", index=False)

    return {
        "source_desa_file": desa_path.name,
        "podes_dbf_count": len(dbf_files),
        "clipped_desa_count": int(len(desa_clip)),
        "joined_desa_count": int(len(out_gdf)),
        "match_rate_pct": round(100.0 * len(out_gdf) / max(len(desa_clip), 1), 2),
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 4),
    }


# PRIMS SISFO field-inspection notes that mean a mapped R1.2 KSE canal block was not found, or was
# found but does not hold water. Matched case-insensitively on `sisfo_ket` (typos as they occur in
# PRIMS, e.g. "Belum ada sekt kanal", "Belumada sekat").
_KSE_NOTE_NO_BLOCK = re.compile(r"belum\s*ada\s*sek", re.IGNORECASE)
_KSE_NOTE_NOT_HOLDING = re.compile(r"tidak\s*menahan\s*air", re.IGNORECASE)


def classify_kse_field_status(condition: Any, note: Any) -> str:
    """Classify a PRIMS 3R record's SISFO field check into a playbook field status.

    Returns `no_block_found`, `not_holding_water`, `checked_good` (condition BAIK, no negative note),
    or `unchecked` (no SISFO condition recorded). A negative note overrides a BAIK condition, since
    PRIMS carries records rated BAIK whose note says no block exists yet.
    """
    note_s = "" if note is None or (isinstance(note, float) and np.isnan(note)) else str(note)
    cond_s = "" if condition is None or (isinstance(condition, float) and np.isnan(condition)) else str(condition)
    if _KSE_NOTE_NO_BLOCK.search(note_s):
        return "no_block_found"
    if _KSE_NOTE_NOT_HOLDING.search(note_s):
        return "not_holding_water"
    if cond_s.strip().upper() == "BAIK":
        return "checked_good"
    return "unchecked"


def stage_local_peat_rewetting(
    peat_root: Path,
    bbox_wgs84: list[float],
    output_path: Path,
    buffer_m: float = 5000.0,
    metric_crs: str = "EPSG:32750",
) -> dict[str, Any]:
    """Clip PRIMS BRGM 3R rewetting infrastructure, GWL stations, canal-block models, KHG, and DMPG villages."""
    aoi_gdf = bbox_to_geodataframe(bbox_wgs84, buffer_m=buffer_m, metric_crs=metric_crs)
    vec_dir = peat_root / "prims" / "PRIMS_BRGM_Downloads" / "vectors"
    if not vec_dir.exists():
        vec_dir = peat_root

    layer_specs = [
        ("rewet_infra_3r", "prims_infrastruktur_pembasahan_3r.geojson", "kegiatan", "kodefikasi", "tahun"),
        ("gwl_station", "prims_gwl.geojson", "status", "stasiun", None),
        ("hydro_block_model", "prims_model_hidrologi_sekat_kanal.geojson", "str_mode", "str_brname", None),
        ("khg_boundary", "prims_batas_khg.geojson", "kode_khg", "nama_khg", None),
        ("dmpg_village", "prims_dmpg.geojson", "skema_dmpg", "desa", None),
        # Planned (not built) assets from the BRGM restoration plan: a project scenario, never rewetting evidence.
        ("planned_canal_block", "prims_rencana_sekat_kanal.geojson", "tipe_kse", "kode_kse", "tahun"),
        ("planned_borehole", "prims_rencana_sumur_bor.geojson", "status_uprg", "kode_sbo", "tahun"),
        # Implemented BRGM R2 revegetation (government-funded tree planting): the VM0047 Table A1
        # policy-environment filter excludes donor-pool areas under a tree-planting incentive the project lacks.
        ("reveg_implemented", "prims_implementasi_revegetasi_v2.geojson", "pendanaan", "kode", "tahun"),
    ]

    frames: list[gpd.GeoDataFrame] = []
    counts: dict[str, int] = {}
    for layer_type, fname, cat_col, label_col, year_col in layer_specs:
        matches = list(vec_dir.rglob(fname))
        if not matches:
            counts[layer_type] = 0
            continue
        path = matches[0]
        src = gpd.read_file(path, bbox=aoi_gdf)
        if src.empty:
            counts[layer_type] = 0
            continue
        if src.crs is None:
            raise ValueError(f"PRIMS rewetting layer '{path.name}' has no CRS metadata.")
        if src.crs.to_epsg() != 4326:
            src = src.to_crs("EPSG:4326")
        invalid = ~src.geometry.is_valid
        if invalid.any():
            src = src.copy()
            src.loc[invalid, "geometry"] = src.loc[invalid, "geometry"].apply(make_valid)
        clipped = gpd.clip(src, aoi_gdf)
        clipped = clipped[clipped.geometry.notna() & (~clipped.geometry.is_empty)].copy()
        if clipped.empty:
            counts[layer_type] = 0
            continue

        def _get_col(df: gpd.GeoDataFrame, name: str | None) -> pd.Series:
            if name and name in df.columns:
                return df[name].fillna("").astype(str)
            return pd.Series([""] * len(df), index=df.index)

        # SISFO field-inspection attributes (built 3R assets only; empty for other layers).
        # Photo links, budgets and implementing-group names are deliberately not staged.
        field_condition = _get_col(clipped, "sisfo_kondisi")
        field_note = _get_col(clipped, "sisfo_ket")
        if layer_type == "rewet_infra_3r":
            field_status = [classify_kse_field_status(c, n) for c, n in zip(field_condition, field_note)]
        else:
            field_status = [""] * len(clipped)
        std = gpd.GeoDataFrame(
            {
                "layer_type": layer_type,
                "source_file": path.name,
                "category": _get_col(clipped, cat_col).values,
                "label": _get_col(clipped, label_col).values,
                "year": _get_col(clipped, year_col).values,
                "district": _get_col(clipped, "kabupaten").values,
                "subdistrict": _get_col(clipped, "kecamatan").values,
                "village": _get_col(clipped, "desa").values,
                "field_condition": field_condition.values,
                "field_construction": _get_col(clipped, "sisfo_konstruksi").values,
                "field_note": field_note.values,
                "field_check_year": _get_col(clipped, "sisfo_tahun").values,
                "field_status": field_status,
                "area_ha": pd.to_numeric(_get_col(clipped, "luas_ha"), errors="coerce").values,
            },
            geometry=gpd.GeoSeries(clipped.geometry.values, crs="EPSG:4326").force_2d().values,
            crs="EPSG:4326",
        )
        frames.append(std)
        counts[layer_type] = int(len(std))

    if not frames:
        raise FileNotFoundError(f"No PRIMS peatland rewetting layers intersected AOI under {vec_dir}.")

    combined = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs="EPSG:4326")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(output_path, compression="zstd", index=False)
    return {
        "feature_count": int(len(combined)),
        "by_layer": counts,
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 4),
    }


def stage_gee_gmw_2020_near_aoi(bbox_wgs84, output_path, metric_crs, margin_km: float = 40.0):
    """Global Mangrove Watch v3 2020 extent (1 = mangrove) over the AOI plus a margin, for the VM0033 Gate 0 cross-check.

    Gate 0 otherwise rests on one national land-cover map; GMW is an independent, globally consistent mangrove map
    (Bunting et al. 2022, CC BY 4.0). The margin lets Module 08 report the distance to the nearest mapped mangrove.
    """
    ee = _init_ee()
    dlat = margin_km / 111.32
    lat_mid = 0.5 * (bbox_wgs84[1] + bbox_wgs84[3])
    dlon = margin_km / (111.32 * max(math.cos(math.radians(lat_mid)), 0.2))
    big = [bbox_wgs84[0] - dlon, bbox_wgs84[1] - dlat, bbox_wgs84[2] + dlon, bbox_wgs84[3] + dlat]
    img = ee.Image("projects/sat-io/open-datasets/GMW/extent/GMW_V3/gmw_v3_2020").unmask(0).gt(0).toUint8().rename("gmw_v3_2020")
    return _download_ee_image_to_cog(
        img,
        big,
        output_path,
        scale=30,
        crs=metric_crs,
        band_descriptions=["gmw_v3_2020"],
        nodata=255,
        resampling=Resampling.nearest,
        tags={"source": "GEE:projects/sat-io/open-datasets/GMW/extent/GMW_V3/gmw_v3_2020", "margin_km": str(margin_km),
              "license": "CC BY 4.0 (Bunting et al. 2022, doi:10.3390/rs14153657)"},
    )


GMW_V4112_YEARS: tuple[int, ...] = (1996, 2020, 2025)


CHMV2_BUCKET = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global"
CHMV2_10M_MEAN = f"{CHMV2_BUCKET}/dinov3_global_chm_v2_ml3_10m_mean/chm"
CHMV2_METADATA = f"{CHMV2_BUCKET}/dinov3_global_chm_v2_ml3/metadata"


def _quadkeys_for_bbox(bbox: list[float], level: int) -> list[str]:
    """Web-mercator quadkeys (Bing scheme) of every tile at `level` touching the WGS84 bbox."""

    def tile(lon: float, lat: float) -> tuple[int, int]:
        n = 2**level
        x = int((lon + 180.0) / 360.0 * n)
        lat_r = math.radians(max(min(lat, 85.0511), -85.0511))
        y = int((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
        return min(max(x, 0), n - 1), min(max(y, 0), n - 1)

    x0, y0 = tile(bbox[0], bbox[3])
    x1, y1 = tile(bbox[2], bbox[1])
    keys = []
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            q = ""
            for i in range(level, 0, -1):
                mask = 1 << (i - 1)
                q += str((1 if x & mask else 0) + (2 if y & mask else 0))
            keys.append(q)
    return keys


def stage_s3_chmv2_canopy(
    bbox: list[float], output_path: Path, *, metric_crs: str, scale: int = 15
) -> dict[str, Any]:
    """Meta CHMv2 canopy height (10 m mean derivative, uint8 m, nodata 255) window-read from AWS Open Data.

    Reads only the AOI window of each level-7 COG over HTTP (no full-tile download), reprojects to
    `metric_crs` at `scale` m with average resampling, and records the per-tile imagery acquisition
    dates from the level-10 source metadata. Water is valid 0 m in the source (see its README).
    """
    import json as _json
    import urllib.request

    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform_bounds

    xmin, ymin, xmax, ymax = transform_bounds("EPSG:4326", metric_crs, *bbox, densify_pts=21)
    left, bottom = math.floor(xmin / scale) * scale, math.floor(ymin / scale) * scale
    right, top = math.ceil(xmax / scale) * scale, math.ceil(ymax / scale) * scale
    width, height = int(round((right - left) / scale)), int(round((top - bottom) / scale))
    dst_transform = rasterio.transform.from_origin(left, top, scale, scale)
    out = np.full((height, width), 255, dtype=np.uint8)
    tiles = _quadkeys_for_bbox(bbox, 7)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        for q in tiles:
            with rasterio.open(f"/vsicurl/{CHMV2_10M_MEAN}/{q}.tif") as src, WarpedVRT(
                src, crs=metric_crs, transform=dst_transform, width=width, height=height,
                resampling=Resampling.average, nodata=255, src_nodata=255,
            ) as vrt:
                arr = vrt.read(1)
            fill = (out == 255) & (arr != 255)
            out[fill] = arr[fill]
    dates: list[str] = []
    for q in _quadkeys_for_bbox(bbox, 10):
        try:
            with urllib.request.urlopen(f"{CHMV2_METADATA}/{q}.geojson", timeout=60) as r:
                fc = _json.loads(r.read().decode("utf-8"))
        except Exception:  # noqa: BLE001 - a missing metadata tile only drops its dates
            continue
        for f in fc.get("features", []):
            props = f.get("properties", {}) or {}
            for k, v in props.items():
                if "date" in k.lower() and v:
                    dates.append(str(v)[:10])
    span = f"{min(dates)} to {max(dates)}" if dates else "not recorded"
    res = _write_tiled_cog(
        out[None, ...], dst_transform, metric_crs, output_path, nodata=255,
        band_descriptions=["canopy_height_m"], resampling=Resampling.average,
        tags={
            "source": f"AWS:s3://dataforgood-fb-data/forests/v2/global/dinov3_global_chm_v2_ml3_10m_mean (tiles {','.join(tiles)})",
            "statistic": "mean canopy height of the 10 m derivative, averaged to the output grid",
            "imagery_acquisition_dates": span,
            "compliance_level": "screening_proxy",
        },
    )
    valid = out != 255
    res.update({
        "tiles_level7": tiles,
        "imagery_acquisition_dates": span,
        "n_acquisition_dates": len(dates),
        "valid_pct": round(100.0 * float(valid.mean()), 2),
        "mean_height_m": round(float(out[valid].mean()), 2) if valid.any() else None,
    })
    return res


FIRMS_COLUMNS = ("latitude", "longitude", "acq_date", "acq_time", "satellite", "instrument",
                 "confidence", "frp", "daynight", "type", "bright_ti4", "scan", "track")


def stage_local_firms_viirs(
    bbox: list[float], output_path: Path, firms_dir: Path, *, country: str, margin_km: float = 0.0
) -> dict[str, Any]:
    """FIRMS VIIRS S-NPP 375 m active-fire detections from the yearly per-country archive CSVs.

    Keeps detections whose pixel centre falls inside the AOI bbox (plus `margin_km`). Source files:
    `viirs-snpp_<year>_<Country>.csv` from https://firms.modaps.eosdis.nasa.gov/data/country/.
    """
    pad = margin_km / 111.32
    x0, y0, x1, y1 = bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad
    frames = []
    files = sorted(Path(firms_dir).glob(f"viirs-snpp_*_{country}.csv"))
    if not files:
        raise FileNotFoundError(f"No viirs-snpp_*_{country}.csv files under {firms_dir}")
    for f in files:
        df = pd.read_csv(f, dtype={"acq_time": str, "confidence": str, "version": str})
        m = df.longitude.between(x0, x1) & df.latitude.between(y0, y1)
        sub = df.loc[m, [c for c in FIRMS_COLUMNS if c in df.columns]].copy()
        sub["source_file"] = f.name
        frames.append(sub)
    out = pd.concat(frames, ignore_index=True)
    out["acq_date"] = pd.to_datetime(out["acq_date"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    years = [int(f.name.split("_")[1]) for f in files]
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pandas(out, preserve_index=False)
    meta = dict(table.schema.metadata or {})
    meta[b"firms_archive_years"] = f"{min(years)}-{max(years)}".encode()
    pq.write_table(table.replace_schema_metadata(meta), output_path, compression="zstd")
    return {
        "rows": int(len(out)),
        "years": [min(years), max(years)],
        "files": len(files),
        "last_acq_date": str(out["acq_date"].max().date()) if len(out) else None,
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 4),
    }


SOILGRIDS_DEPTHS: tuple[str, ...] = ("0-5cm", "5-15cm", "15-30cm", "30-60cm", "60-100cm", "100-200cm")
SOILGRIDS_BANDS: tuple[str, ...] = (
    "ocs_0-30cm_mean", "ocs_0-30cm_Q0.05", "ocs_0-30cm_Q0.95",
    *(f"{p}_{d}_mean" for p in ("soc", "bdod", "cfvo") for d in SOILGRIDS_DEPTHS),
)
SOILGRIDS_NODATA = -32768
SOILGRIDS_ISRIC_URL = "https://files.isric.org/soilgrids/latest/data"


def stage_local_soilgrids(
    bbox_wgs84: list[float],
    output_path: Path,
    soilgrids_dir: Path | None,
    metric_crs: str,
    scale_m: float = 250.0,
) -> dict[str, Any]:
    """Clip ISRIC SoilGrids 2.0 (Poggio et al. 2021, doi:10.5194/soil-7-217-2021, CC BY 4.0) to the AOI box.

    Bands (`SOILGRIDS_BANDS`, int16, ISRIC mapped units, nodata -32768):
    - `ocs_0-30cm_mean`, `_Q0.05`, `_Q0.95`: organic carbon stock 0-30 cm, t/ha (90% prediction interval);
    - `soc_<depth>_mean`: organic carbon content, dg/kg; `bdod_<depth>_mean`: bulk density of the fine
      earth, cg/cm3; `cfvo_<depth>_mean`: coarse fragments, cm3/dm3, for the six standard depths.

    Each band is read from the local VRT copy first, warped (nearest) onto a `scale_m` grid in `metric_crs`.
    A band whose local tiles are missing is read for the AOI window from ISRIC's public copy of the same VRTs
    (`SOILGRIDS_ISRIC_URL`, GDAL /vsicurl/); if that fails, a mean band falls back to the GEE asset
    `projects/soilgrids-isric/<prop>_mean` (GEE has no quantiles) and a quantile band is left as nodata. The
    source of every band is returned in `band_source`.
    """
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import reproject, transform_bounds

    left, bottom, right, top = transform_bounds("EPSG:4326", metric_crs, *bbox_wgs84, densify_pts=21)
    left, bottom = math.floor(left / scale_m) * scale_m, math.floor(bottom / scale_m) * scale_m
    right, top = math.ceil(right / scale_m) * scale_m, math.ceil(top / scale_m) * scale_m
    width, height = int(round((right - left) / scale_m)), int(round((top - bottom) / scale_m))
    transform = rasterio.transform.from_origin(left, top, scale_m, scale_m)
    stack = np.full((len(SOILGRIDS_BANDS), height, width), SOILGRIDS_NODATA, dtype=np.int16)
    band_source: dict[str, str] = {}
    ee = None
    for i, band in enumerate(SOILGRIDS_BANDS):
        prop = band.split("_", 1)[0]
        vrt = Path(soilgrids_dir) / prop / f"{band}.vrt" if soilgrids_dir else None
        if vrt is not None and vrt.exists():
            try:
                with rasterio.open(vrt) as src, WarpedVRT(
                    src, crs=metric_crs, transform=transform, width=width, height=height,
                    resampling=Resampling.nearest, src_nodata=src.nodata, nodata=SOILGRIDS_NODATA,
                ) as v:
                    stack[i] = v.read(1).astype(np.int16)
                band_source[band] = f"local:{prop}/{band}.vrt"
                continue
            except rasterio.errors.RasterioIOError:
                pass
        # ISRIC's own public copy of the same VRTs, read for this window only (GDAL /vsicurl/).
        remote = f"{SOILGRIDS_ISRIC_URL}/{prop}/{band}.vrt"
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".vrt,.tif"), \
                    rasterio.open(f"/vsicurl/{remote}") as src, WarpedVRT(
                        src, crs=metric_crs, transform=transform, width=width, height=height,
                        resampling=Resampling.nearest, src_nodata=src.nodata, nodata=SOILGRIDS_NODATA,
                    ) as v:
                stack[i] = v.read(1).astype(np.int16)
            band_source[band] = f"isric:{remote}"
            continue
        except rasterio.errors.RasterioIOError:
            pass
        if not band.endswith("_mean"):
            band_source[band] = "missing (local tiles and ISRIC server unavailable; GEE has no quantiles)"
            continue
        if ee is None:
            ee = _init_ee()
        asset = f"projects/soilgrids-isric/{prop}_mean"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "sg.tif"
            _download_ee_image_to_cog(
                ee.Image(asset).select([band]).unmask(SOILGRIDS_NODATA).toInt16(),
                bbox_wgs84, tmp, scale=int(scale_m), crs=metric_crs, nodata=SOILGRIDS_NODATA,
                resampling=Resampling.nearest,
            )
            with rasterio.open(tmp) as src:
                dst = np.full((height, width), SOILGRIDS_NODATA, dtype=np.int16)
                reproject(
                    rasterio.band(src, 1), dst, dst_transform=transform, dst_crs=metric_crs,
                    src_nodata=SOILGRIDS_NODATA, dst_nodata=SOILGRIDS_NODATA, resampling=Resampling.nearest,
                )
        stack[i] = dst
        band_source[band] = f"GEE:{asset}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    res = _write_tiled_cog(
        stack, transform, metric_crs, output_path, nodata=SOILGRIDS_NODATA,
        band_descriptions=list(SOILGRIDS_BANDS),
        tags={
            "source": "ISRIC SoilGrids 2.0 (Poggio et al. 2021, doi:10.5194/soil-7-217-2021)",
            "license": "CC BY 4.0",
            "units": "ocs t/ha; soc dg/kg; bdod cg/cm3; cfvo cm3/dm3",
            "band_source": json.dumps(band_source),
        },
        resampling=Resampling.nearest,
    )
    res["band_source"] = band_source
    res["valid_pixels"] = int((stack[0] != SOILGRIDS_NODATA).sum())
    return res


def stage_local_gmw_v4112(
    bbox_wgs84: list[float],
    output_path: Path,
    gmw_dir: Path,
    margin_km: float = 40.0,
    years: tuple[int, ...] = GMW_V4112_YEARS,
) -> dict[str, Any]:
    """Clip Global Mangrove Watch v4.1.12 annual mangrove polygons (Zenodo doi:10.5281/zenodo.21346457, CC BY 4.0)
    to the AOI box plus a margin, one row set per year, into one GeoParquet (EPSG:4326, column `year`).

    The margin lets Module 08 report the distance to the nearest mapped mangrove (Gate 0). Polygons are cut at the
    clip box, so areas are exact inside it.
    """
    import pyogrio

    dlat = margin_km / 111.32
    lat_mid = 0.5 * (bbox_wgs84[1] + bbox_wgs84[3])
    dlon = margin_km / (111.32 * max(math.cos(math.radians(lat_mid)), 0.2))
    big = (bbox_wgs84[0] - dlon, bbox_wgs84[1] - dlat, bbox_wgs84[2] + dlon, bbox_wgs84[3] + dlat)
    clip_box = box(*big)
    parts = []
    for y in years:
        src = Path(gmw_dir) / f"gmw_v4112_{y}_mng_ext_cntry_info_vec.gpkg"
        if not src.exists():
            raise FileNotFoundError(f"GMW v4.1.12 {y} vector not found: {src} (unzip the Zenodo .gpkg.gz first)")
        g = pyogrio.read_dataframe(src, bbox=big)
        g = g.set_crs("EPSG:4326", allow_override=True)
        if not g.empty:
            g["geometry"] = g.geometry.intersection(clip_box)
            g = g[~g.geometry.is_empty]
        g = g.assign(year=int(y))[["year", "cntry_iso3", "geometry"]] if not g.empty else g
        parts.append(g)
    out = gpd.GeoDataFrame(pd.concat([p for p in parts if not p.empty], ignore_index=True), crs="EPSG:4326")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_path, compression="zstd")
    return {
        "path": str(output_path),
        "features_by_year": {int(y): int((out["year"] == y).sum()) for y in years},
        "margin_km": margin_km,
        "size_kb": round(output_path.stat().st_size / 1024.0, 1),
    }


def stage_gee_mangrove_water_stack(
    bbox_wgs84: list[float],
    output_path: Path,
    metric_crs: str = "EPSG:32737",
) -> dict[str, Any]:
    """Stage ESA WorldCover v200 (class 95 Mangrove, 80 Water, 50 Built), USGS Mangrove 2000, JRC GSW occurrence
    and Global Mangrove Watch v3 extent for 1996 and 2020 (Bunting et al. 2022; GEE community catalog copy).

    GMW v3 gives two epochs from one method, so mangrove loss is not confused with sensor or class-definition
    differences, as the USGS 2000 (Landsat) vs WorldCover 2021 (Sentinel) difference is (audit DP-16). GMW v4.1
    (annual 1985-2025) is not in the GEE catalog this playbook reads; it is a Zenodo download.
    """
    ee = _init_ee()
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").unmask(0).toUint8()
    m2000 = ee.ImageCollection("LANDSAT/MANGROVE_FORESTS").mosaic().unmask(0).gt(0).toUint8()
    gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).toUint8()
    gmw = "projects/sat-io/open-datasets/GMW/extent/GMW_V3/gmw_v3_"
    g96 = ee.Image(gmw + "1996").unmask(0).gt(0).toUint8()
    g20 = ee.Image(gmw + "2020").unmask(0).gt(0).toUint8()
    stack = ee.Image.cat([
        wc.rename("worldcover_2021"),
        m2000.rename("usgs_mangrove_2000"),
        gsw.rename("jrc_gsw_occurrence_pct"),
        g96.rename("gmw_v3_1996"),
        g20.rename("gmw_v3_2020"),
    ])
    return _download_ee_image_to_cog(
        stack,
        bbox_wgs84,
        output_path,
        scale=30,
        crs=metric_crs,
        band_descriptions=["worldcover_2021", "usgs_mangrove_2000", "jrc_gsw_occurrence_pct", "gmw_v3_1996", "gmw_v3_2020"],
        nodata=255,
        resampling=Resampling.nearest,
        tags={
            "source": "GEE:ESA/WorldCover/v200+LANDSAT/MANGROVE_FORESTS+JRC/GSW1_4+projects/sat-io/open-datasets/GMW/extent/GMW_V3(1996,2020)",
            "gmw_license": "CC BY 4.0 (Bunting et al. 2022, doi:10.3390/rs14153657)",
        },
    )


# Shared EO composite recipes. Used for the 2023/2024 composites and for the historic Stocking Index
# epochs, so every SI epoch is built the same way (VM0047 v1.1 Table A2 matching covariates).
_HLS_COMMON_BANDS: tuple[str, ...] = ("Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2")


def _hls_mask(img: Any) -> Any:
    """Mask HLS Fmask bits 1 (cloud), 2 (adjacent cloud) and 3 (cloud shadow)."""
    fmask = img.select("Fmask")
    clear = (
        fmask.bitwiseAnd(1 << 1).eq(0)
        .And(fmask.bitwiseAnd(1 << 2).eq(0))
        .And(fmask.bitwiseAnd(1 << 3).eq(0))
    )
    return img.updateMask(clear)


def _hls_dry_season_median(ee: Any, region: Any, year: int) -> Any:
    """Merged HLSL30 + HLSS30 v002 May-Oct median surface reflectance (0-1), bands `_HLS_COMMON_BANDS`."""
    start, end = f"{year}-05-01", f"{year}-11-01"
    l30 = (
        ee.ImageCollection("NASA/HLS/HLSL30/v002")
        .filterBounds(region)
        .filterDate(start, end)
        .map(_hls_mask)
        .select(["B2", "B3", "B4", "B5", "B6", "B7"], list(_HLS_COMMON_BANDS))
    )
    s30 = (
        ee.ImageCollection("NASA/HLS/HLSS30/v002")
        .filterBounds(region)
        .filterDate(start, end)
        .map(_hls_mask)
        .select(["B2", "B3", "B4", "B8A", "B11", "B12"], list(_HLS_COMMON_BANDS))
    )
    return l30.merge(s30).median()


def _s1_orbit_from_cfg(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """The pinned Sentinel-1 `{pass, relative_orbit}` of an AOI config (`aoi.s1_orbit`), or None."""
    orb = (cfg.get("aoi") or {}).get("s1_orbit")
    if not orb:
        return None
    return {"pass": str(orb["pass"]).upper(), "relative_orbit": int(orb["relative_orbit"])}


def _s1_orbit_label(s1_orbit: dict[str, Any] | None) -> str:
    return "all passes and orbits" if not s1_orbit else f"{s1_orbit['pass']} relative orbit {s1_orbit['relative_orbit']}"


def _s1_year_db100(ee: Any, region: Any, year: int, s1_orbit: dict[str, Any] | None = None) -> Any:
    """Sentinel-1 IW VV+VH annual mean in LINEAR power, returned as dB x 100 int16 (`VV_db100_Y`, `VH_db100_Y`).

    `s1_orbit` (`{"pass": "ASCENDING"|"DESCENDING", "relative_orbit": int}`) keeps one acquisition
    geometry for every year (audit DP-11). Without it, ascending/descending passes and several relative
    orbits (different look directions and incidence angles) mix in proportions that change by year,
    so part of a between-year change would be geometry rather than vegetation.
    """
    col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(region)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )
    if s1_orbit:
        col = col.filter(ee.Filter.eq("orbitProperties_pass", s1_orbit["pass"])).filter(
            ee.Filter.eq("relativeOrbitNumber_start", int(s1_orbit["relative_orbit"]))
        )
    col = col.select(["VV", "VH"])
    # Convert dB -> linear power before mean, then back to dB (never average dB directly!)
    lin_mean = col.map(lambda im: ee.Image(10).pow(im.divide(10))).mean()
    db_scaled = lin_mean.log10().multiply(1000).round().toInt16()
    return db_scaled.rename([f"VV_db100_{year}", f"VH_db100_{year}"])


def stage_gee_historic_si_components(
    bbox_wgs84: list[float],
    output_path: Path,
    years: list[int],
    metric_crs: str = "EPSG:32748",
    s1_orbit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stage the inputs of historic Stocking Index epochs: HLS EVI and Sentinel-1 VV/VH per year.

    Same recipes as the 2023/2024 composites (`_hls_dry_season_median`, `_s1_year_db100`). EVI is
    computed in GEE from the median reflectance with the formula of `eo_fusion.compute_hls_indices`
    and stored as int16 x 10000 (only EVI is kept, to stay inside the 35 MB Jambi budget).
    Years without Sentinel-1 coverage give nodata VV/VH, so the SI falls back to optical-only there.
    """
    ee = _init_ee()
    region = ee.Geometry.Rectangle(bbox_wgs84)
    stack = None
    names: list[str] = []
    for year in years:
        m = _hls_dry_season_median(ee, region, year)
        evi = m.expression(
            "2.5 * (N - R) / (N + 6 * R - 7.5 * B + 1)",
            {"N": m.select("NIR"), "R": m.select("Red"), "B": m.select("Blue")},
        ).clamp(-1, 1).multiply(10000).round().toInt16().rename(f"EVI_x10000_{year}")
        img = evi.addBands(_s1_year_db100(ee, region, year, s1_orbit))
        stack = img if stack is None else stack.addBands(img)
        names += [f"EVI_x10000_{year}", f"VV_db100_{year}", f"VH_db100_{year}"]
    res = _download_ee_image_to_cog(
        stack.unmask(-9999).toInt16(),
        bbox_wgs84,
        output_path,
        scale=30,
        crs=metric_crs,
        band_descriptions=names,
        nodata=-9999,
        resampling=Resampling.bilinear,
        tags={
            "source": "GEE:NASA/HLS/HLSL30_v002+HLSS30_v002(May-Oct median EVI)+COPERNICUS/S1_GRD(linear_power)",
            "years": ",".join(str(y) for y in years),
            "scale_factor_evi": "0.0001",
            "scale_factor_sar": "0.01_dB",
            "s1_orbit": _s1_orbit_label(s1_orbit),
            **({"s1_orbit_pass": s1_orbit["pass"], "s1_relative_orbit": str(s1_orbit["relative_orbit"])} if s1_orbit else {}),
        },
    )
    return res


ESA_CCI_BIOMASS_V7_BASE = "https://dap.ceda.ac.uk/neodc/esacci/biomass/data/agb/maps/v7.0/geotiff"
ESA_CCI_BIOMASS_V7_DOI = "10.5285/6429d1aafe1e43b9b414e4a5a7f8b903"


def _esa_cci_tile_name(lon: float, lat: float) -> str:
    """10 x 10 degree Biomass_cci tile name from its upper-left corner (e.g. N00E100 covers 0..10S, 100..110E)."""
    import math

    top = math.ceil(lat / 10.0) * 10
    left = math.floor(lon / 10.0) * 10
    ns = "N" if top >= 0 else "S"
    ew = "E" if left >= 0 else "W"
    return f"{ns}{abs(top):02d}{ew}{abs(left):03d}"


def stage_esa_cci_biomass_v7(
    bbox_wgs84: list[float],
    output_path: Path,
    years: list[int],
) -> dict[str, Any]:
    """Stage ESA CCI Biomass v7.0 AGB and per-pixel SD (Mg/ha, 100 m) for the AOI by HTTP range reads.

    Reads only the AOI window of each CEDA GeoTIFF tile through GDAL `/vsicurl/` (no full tile download)
    and keeps the native EPSG:4326 100 m grid, so neither AGB nor SD is resampled. Source:
    Santoro & Cartus (2026), doi:10.5285/6429d1aafe1e43b9b414e4a5a7f8b903 (CEDA, open access).
    """
    from rasterio.windows import Window, from_bounds

    minx, miny, maxx, maxy = bbox_wgs84
    tile_ul = _esa_cci_tile_name(minx, maxy)
    if tile_ul != _esa_cci_tile_name(maxx, miny):
        raise NotImplementedError("AOI spans more than one ESA CCI 10-degree tile; mosaicking is not implemented.")
    env = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
        "GDAL_HTTP_MAX_RETRY": "3",
        "GDAL_HTTP_TIMEOUT": "60",
    }
    arrays: list[np.ndarray] = []
    names: list[str] = []
    out_transform = None
    with rasterio.Env(**env):
        for year in years:
            for var, tag in (("AGB", "AGB"), ("AGB_SD", "SD")):
                url = (
                    f"/vsicurl/{ESA_CCI_BIOMASS_V7_BASE}/{year}/"
                    f"{tile_ul}_ESACCI-BIOMASS-L4-{var}-MERGED-100m-{year}-fv7.0.tif"
                )
                with rasterio.open(url) as src:
                    fw = from_bounds(minx, miny, maxx, maxy, src.transform)
                    c0, r0 = int(np.floor(fw.col_off)), int(np.floor(fw.row_off))
                    c1, r1 = int(np.ceil(fw.col_off + fw.width)), int(np.ceil(fw.row_off + fw.height))
                    win = Window(c0, r0, c1 - c0, r1 - r0)
                    arrays.append(src.read(1, window=win))
                    t = src.window_transform(win)
                    if out_transform is None:
                        out_transform, out_crs = t, src.crs
                    elif t != out_transform:
                        raise ValueError(f"ESA CCI window grid differs for {year} {var}.")
                names.append(f"{tag}_{year}")
    stack = np.stack(arrays).astype(np.uint16)
    res = _write_tiled_cog(
        stack,
        out_transform,
        out_crs,
        output_path,
        nodata=None,
        band_descriptions=names,
        tags={
            "source": f"ESA CCI Biomass v7.0 ({tile_ul} tiles via CEDA)",
            "doi": ESA_CCI_BIOMASS_V7_DOI,
            "units": "Mg/ha (AGB: oven-dry woody above-ground biomass; SD: per-pixel standard deviation)",
            "years": ",".join(str(y) for y in years),
        },
        resampling=Resampling.average,
    )
    return res


def stage_gee_resolve_ecoregions(bbox: list[float], output_path: Path) -> dict[str, Any]:
    """Clip RESOLVE Ecoregions 2017 (Dinerstein et al. 2017, CC-BY 4.0) to the AOI bbox.

    VM0047 v1.1 Table A1 requires the donor pool to share the project's ecoregion at biome level
    (Olson et al. 2001 biomes, which RESOLVE 2017 carries as BIOME_NUM / BIOME_NAME).
    """
    ee = _init_ee()
    region = ee.Geometry.Rectangle(list(bbox))
    keep = ["ECO_ID", "ECO_NAME", "BIOME_NUM", "BIOME_NAME", "REALM", "LICENSE"]
    fc = (
        ee.FeatureCollection("RESOLVE/ECOREGIONS/2017")
        .filterBounds(region)
        .map(lambda f: ee.Feature(f.geometry().intersection(region, 1), f.toDictionary(keep)))
    )
    info = fc.getInfo()
    gdf = gpd.GeoDataFrame.from_features(info["features"], crs="EPSG:4326")
    if gdf.empty:
        raise ValueError("No RESOLVE ecoregion intersects the AOI bbox.")
    gdf["ECO_ID"] = gdf["ECO_ID"].astype(int)
    gdf["BIOME_NUM"] = gdf["BIOME_NUM"].astype(int)
    gdf = gdf[keep + ["geometry"]]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(output_path, compression="zstd", index=False)
    return {
        "feature_count": int(len(gdf)),
        "ecoregions": sorted(gdf["ECO_NAME"].unique().tolist()),
        "biomes": sorted(gdf["BIOME_NAME"].unique().tolist()),
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 4),
    }


DESCALS_OIL_PALM_ASSET = "BIOPAMA/GlobalOilPalm/v1_2"


def _descals_oil_palm(ee: Any, region: Any) -> Any:
    """Descals et al. (2024) global oil palm v1_2: `classification` 0 other, 1 industrial, 2 smallholder."""
    return ee.ImageCollection(DESCALS_OIL_PALM_ASSET).filterBounds(region).mosaic()


def stage_gee_descals_oil_palm(bbox_wgs84: list[float], output_path: Path, metric_crs: str = "EPSG:32748") -> dict[str, Any]:
    """Stage the Descals oil palm map (classification + planting_year, 10 m, nearest) for the AOI.

    Closed-canopy industrial and smallholder oil palm, 2016-2021 extent, planting years to 2021
    (CC BY 4.0, Descals et al. 2024, ESSD 16:5111). Used by Module 02 to keep oil palm out of the
    control pool and to test project plots for plantation contamination (ST-02-MONOCULTURE).
    """
    ee = _init_ee()
    region = ee.Geometry.Rectangle(bbox_wgs84)
    img = _descals_oil_palm(ee, region).select(["classification", "planting_year"]).unmask(0).toUint16()
    res = _download_ee_image_to_cog(
        img,
        bbox_wgs84,
        output_path,
        scale=10,
        crs=metric_crs,
        band_descriptions=["oil_palm_class", "planting_year"],
        nodata=None,
        resampling=Resampling.nearest,
        tags={
            "source": f"GEE:{DESCALS_OIL_PALM_ASSET}",
            "classes": "0=other,1=industrial_oil_palm,2=smallholder_oil_palm",
            "planting_year_nodata": "0",
            "license": "CC BY 4.0 (Descals et al. 2024, doi:10.5194/essd-16-5111-2024)",
        },
    )
    with rasterio.open(output_path) as src:
        cls = src.read(1)
        px_ha = abs(src.transform.a * src.transform.e) / 10_000.0
    res["class_area_ha"] = {
        "industrial": round(float((cls == 1).sum()) * px_ha, 1),
        "smallholder": round(float((cls == 2).sum()) * px_ha, 1),
    }
    return res


DONOR_POOL_RAW_BANDS: tuple[str, ...] = (
    *(f"{b}_{y}" for y in (2023, 2024) for b in ("Blue", "Red", "NIR", "SWIR1", "SWIR2")),
    *(f"{p}_db100_{y}" for y in (2015, 2018, 2023, 2024) for p in ("VV", "VH")),
    "EVI_x10000_2015",
    "EVI_x10000_2018",
    "elevation_m",
    "slope_deg",
    "gem15_ndsm_m",
    "meta_canopy_height_m",
)


def _donor_pool_ee_image(ee: Any, region: Any, metric_crs: str, s1_orbit: dict[str, Any] | None = None) -> Any:
    """Raw point covariates, built with the same GEE recipes as the bundled Jambi rasters.

    HLS 2023/2024 May-Oct medians (`_hls_dry_season_median`, x10000 int as bundled), Sentinel-1
    linear-power annual means (`_s1_year_db100`), historic EVI with the `stage_gee_historic_si_components`
    expression, and the GEM-15 / COPDEM / JRC-GSW fused DTM of `stage_gee_topography_gem15_copdem`
    averaged from 15 m to 30 m (as `eo_fusion` resamples it). `slope_deg` is filled later by
    `_sample_slope_central_difference`, not here: `ee.Terrain.slope` on a reprojected image masks
    pixels at computation-tile edges, which differ between runs (measured: 447 of 7,360 points changed).
    Derived indices (EVI, RVI, SI) are NOT computed here: Module 02 derives them with `eo_fusion`.
    """
    bands = []
    for year in (2023, 2024):
        m = _hls_dry_season_median(ee, region, year)
        bands.append(
            m.select(["Blue", "Red", "NIR", "SWIR1", "SWIR2"]).multiply(10000).round()
            .rename([f"{b}_{year}" for b in ("Blue", "Red", "NIR", "SWIR1", "SWIR2")])
        )
    for year in (2015, 2018, 2023, 2024):
        bands.append(_s1_year_db100(ee, region, year, s1_orbit))
    for year in (2015, 2018):
        m = _hls_dry_season_median(ee, region, year)
        bands.append(
            m.expression(
                "2.5 * (N - R) / (N + 6 * R - 7.5 * B + 1)",
                {"N": m.select("NIR"), "R": m.select("Red"), "B": m.select("Blue")},
            ).clamp(-1, 1).multiply(10000).round().rename(f"EVI_x10000_{year}")
        )
    gem = ee.ImageCollection("projects/climate-and-sustainability/assets/gem-15_v1_1").filterBounds(region).mosaic()
    canopy = ee.ImageCollection("projects/meta-forest-monitoring-okw37/assets/CanopyHeight").mosaic().rename("canopy")
    fused = _donor_fused_dtm(ee, region, metric_crs)
    ndsm = gem.select("dsm").subtract(fused).clamp(0, 120).rename("ndsm")
    elev30 = _donor_to30(ee, fused, metric_crs).rename("elevation_m")
    bands += [elev30, _donor_to30(ee, ndsm, metric_crs).rename("gem15_ndsm_m"),
              _donor_to30(ee, canopy, metric_crs).rename("meta_canopy_height_m")]
    img = ee.Image.cat(bands).toFloat()
    return img.select([b for b in DONOR_POOL_RAW_BANDS if b != "slope_deg"]).unmask(-9999)


def _donor_fused_dtm(ee: Any, region: Any, metric_crs: str = "EPSG:32748") -> Any:
    """GEM-15 DTM with COPDEM over JRC-GSW water; GEM-15 land voids left as no-data.

    The bundled AOI rasters fill land voids with a delta surface fill
    (`fuse_gem15_with_copdem_arrays`), but that fill is too slow in Earth Engine across a 100 km
    donor region. Raw COPDEM would put canopy-top heights into the voids, so they stay masked
    instead: the 30 m block mean (`_donor_to30`) then uses only the valid GEM-15 ground pixels in
    each block, and a point whose whole block is void gets no elevation and leaves the pool.
    """
    gem = ee.ImageCollection("projects/climate-and-sustainability/assets/gem-15_v1_1").filterBounds(region).mosaic()
    cop = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM").mosaic()
    water = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).gte(50)
    return gem.select("dtm").unmask(cop.updateMask(water)).where(water.And(cop.mask()), cop).rename("elev")


def _donor_to30(ee: Any, img: Any, metric_crs: str) -> Any:
    """15 m -> 30 m block mean in the metric CRS (the stack's `Resampling.average`)."""
    return (
        img.reproject(crs=metric_crs, scale=15)
        .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=64)
        .reproject(crs=metric_crs, scale=30)
    )


def _sample_slope_central_difference(
    ee: Any,
    region: Any,
    pts_metric: gpd.GeoDataFrame,
    idx: np.ndarray,
    metric_crs: str,
    chunk: int = 400,
    step_m: float = 30.0,
) -> np.ndarray:
    """Slope (degrees) from the 30 m DTM at the four neighbouring pixels: the `np.gradient` central
    difference that `eo_fusion.compute_slope_aspect_from_dtm` applies to the bundled raster."""
    elev30 = _donor_to30(ee, _donor_fused_dtm(ee, region, metric_crs), metric_crs).rename("e").unmask(-9999)
    offsets = {"E": (step_m, 0.0), "W": (-step_m, 0.0), "N": (0.0, step_m), "S": (0.0, -step_m)}
    vals = {k: np.full(len(pts_metric), np.nan) for k in offsets}
    for start in range(0, len(idx), chunk):
        part = idx[start:start + chunk]
        feats = []
        for i in part:
            x, y = float(pts_metric.geometry.iloc[i].x), float(pts_metric.geometry.iloc[i].y)
            for k, (dx, dy) in offsets.items():
                feats.append(ee.Feature(ee.Geometry.Point([x + dx, y + dy], metric_crs), {"i": int(i), "k": k}))
        res = elev30.reduceRegions(collection=ee.FeatureCollection(feats), reducer=ee.Reducer.first(),
                                   scale=30, crs=metric_crs)
        for feat in res.getInfo()["features"]:
            pr = feat["properties"]
            v = pr.get("first")
            if v is not None and v != -9999:
                vals[pr["k"]][int(pr["i"])] = float(v)
    dzdx = (vals["E"] - vals["W"]) / (2 * step_m)
    dzdy = (vals["N"] - vals["S"]) / (2 * step_m)
    return np.degrees(np.arctan(np.hypot(dzdx, dzdy))).astype(np.float32)


def stage_donor_pool_points(
    bbox_wgs84: list[float],
    output_path: Path,
    *,
    bnd_dir: Path,
    peat_dir: Path,
    socio_dir: Path,
    metric_crs: str = "EPSG:32748",
    radius_m: float = 100_000.0,
    spacing_m: float = 1500.0,
    n_aoi_check: int = 300,
    seed: int = 7,
    chunk: int = 400,
    s1_orbit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stage VM0047 v1.1 donor-pool candidates out to 100 km beyond the AOI (Table A1, A1.4 Step 3).

    Candidates are the centres of a regular `spacing_m` grid within `radius_m` of the AOI box,
    outside the AOI itself (inside it, Module 02 samples the bundled rasters). Each point carries
    the Table A1 tags taken from the national source files (province, forest-estate function or APL,
    biome, the PRIMS revegetation programme), a peat flag (PRIMS + KLHK peat maps, for the mineral
    gate) and the KLHK land-cover class. Raw covariates are sampled in Earth Engine only where a
    point can pass the province and mineral filters; elsewhere they are left empty.

    `n_aoi_check` extra points inside the AOI carry the same GEE values so Module 02 can measure how
    closely point sampling reproduces the bundled rasters before mixing the two sources.
    """
    ee = _init_ee()
    rng = np.random.default_rng(seed)
    aoi_m = bbox_to_geodataframe(bbox_wgs84).to_crs(metric_crs).geometry.iloc[0]
    region_m = aoi_m.buffer(radius_m)
    minx, miny, maxx, maxy = region_m.bounds
    x0 = np.floor(minx / spacing_m) * spacing_m + spacing_m / 2
    y0 = np.floor(miny / spacing_m) * spacing_m + spacing_m / 2
    xx, yy = np.meshgrid(np.arange(x0, maxx, spacing_m), np.arange(y0, maxy, spacing_m))
    grid = gpd.GeoDataFrame(geometry=gpd.points_from_xy(xx.ravel(), yy.ravel()), crs=metric_crs)
    grid = grid[grid.within(region_m) & ~grid.intersects(aoi_m)].reset_index(drop=True)
    grid["source"] = "wider_100km"
    ax0, ay0, ax1, ay1 = aoi_m.buffer(-300).bounds
    check = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(rng.uniform(ax0, ax1, n_aoi_check), rng.uniform(ay0, ay1, n_aoi_check)),
        crs=metric_crs,
    )
    check["source"] = "aoi_check"
    pts = pd.concat([grid, check], ignore_index=True)
    pts.insert(0, "point_id", [f"D-{i:05d}" if s == "wider_100km" else f"K-{i:05d}" for i, s in enumerate(pts["source"])])
    pts = gpd.GeoDataFrame(pts, geometry="geometry", crs=metric_crs).to_crs("EPSG:4326")
    region_wgs = gpd.GeoSeries([region_m], crs=metric_crs).to_crs("EPSG:4326")
    rb = tuple(float(v) for v in region_wgs.total_bounds)

    def _read(path: Path) -> gpd.GeoDataFrame:
        if path.suffix.lower() in (".parquet", ".geoparquet"):
            g = gpd.read_parquet(path, bbox=rb)
        else:
            probe = gpd.read_file(path, rows=1)
            box_native = tuple(region_wgs.to_crs(probe.crs).total_bounds) if probe.crs else rb
            g = gpd.read_file(path, bbox=box_native)
        if g.crs is None:
            raise ValueError(f"{path.name} has no CRS; refusing to assume one.")
        g = g.to_crs("EPSG:4326")
        bad = ~g.geometry.is_valid
        if bad.any():
            g.loc[bad, "geometry"] = g.loc[bad, "geometry"].apply(make_valid)
        return g

    def _first(polys: gpd.GeoDataFrame, col: str) -> pd.Series:
        j = gpd.sjoin(pts[["geometry"]], polys[[col, "geometry"]], how="left", predicate="intersects")
        return j[~j.index.duplicated(keep="first")][col].reindex(pts.index)

    sources: dict[str, str] = {}
    prov_file = discover_matching_files(bnd_dir, ("provinsi",), VECTOR_SUFFIXES)[0]
    pts["WADMPR"] = _first(_read(prov_file), "WADMPR")
    sources["WADMPR"] = f"local:VCS_LOCAL_IDN_BND_DIR/{prov_file.name}"

    prims_peat = discover_matching_files(peat_dir, ("prims_area_gambut", "prims_gambut"), VECTOR_SUFFIXES)[0]
    klhk_peat = discover_matching_files(peat_dir, ("gambut_simontana", "khg_gambut"), VECTOR_SUFFIXES)[0]
    on_peat = pd.Series(False, index=pts.index)
    for f in (prims_peat, klhk_peat):
        g = _read(f)
        hit = gpd.sjoin(pts[["geometry"]], g[["geometry"]], how="inner", predicate="intersects").index.unique()
        on_peat.loc[hit] = True
    pts["on_peat"] = on_peat.values
    sources["on_peat"] = f"local:VCS_LOCAL_PEAT_DIR/{prims_peat.name} + {klhk_peat.name}"

    kh_file = next(
        (p for p in discover_matching_files(socio_dir, ("kawasan_hutan_2025", "kawasan_hutan"), VECTOR_SUFFIXES)
         if "2025" in p.name.lower()),
        None,
    )
    kh = _read(kh_file)
    kh["kh_code"] = [
        _classify_kawasan_hutan_code(str(k or ""), f)[0]
        for k, f in zip(kh.get("KET", pd.Series([""] * len(kh))), kh.get("FUNGSIKWS", pd.Series([None] * len(kh))))
    ]
    pts["kh_code"] = _first(kh, "kh_code").fillna("APL").astype(str)
    sources["kh_code"] = f"local:VCS_LOCAL_SOCIO_DIR/{kh_file.name} (no polygon = APL)"

    lc_file = discover_matching_files(peat_dir, ("idn_landcover",), VECTOR_SUFFIXES)[0]
    pts["ID_Penutu4"] = pd.to_numeric(_first(_read(lc_file), "ID_Penutu4"), errors="coerce")
    sources["ID_Penutu4"] = f"local:VCS_LOCAL_PEAT_DIR/{lc_file.name}"

    reveg_file = discover_matching_files(peat_dir, ("implementasi_revegetasi",), VECTOR_SUFFIXES)[0]
    rv = _read(reveg_file)
    if "luas_ha" in rv.columns and len(rv):
        rv_m = rv.to_crs(metric_crs)
        radius = np.sqrt(pd.to_numeric(rv_m["luas_ha"], errors="coerce").fillna(0).clip(lower=0) * 10_000 / np.pi)
        rv = gpd.GeoDataFrame(geometry=rv_m.geometry.buffer(radius.values), crs=metric_crs).to_crs("EPSG:4326")
    rv["_flag"] = True
    pts["policy_programme"] = _first(rv, "_flag").fillna(False).astype(bool).values if len(rv) else False
    sources["policy_programme"] = f"local:VCS_LOCAL_PEAT_DIR/{reveg_file.name} (implemented R2 revegetation, circle of luas_ha)"

    keep_eco = ["ECO_NAME", "BIOME_NUM"]
    eco_fc = (
        ee.FeatureCollection("RESOLVE/ECOREGIONS/2017")
        .filterBounds(ee.Geometry.Rectangle(list(rb)))
        .map(lambda f: ee.Feature(f.geometry().intersection(ee.Geometry.Rectangle(list(rb)), 1), f.toDictionary(keep_eco)))
    )
    eco = gpd.GeoDataFrame.from_features(eco_fc.getInfo()["features"], crs="EPSG:4326")
    pts["BIOME_NUM"] = pd.to_numeric(_first(eco, "BIOME_NUM"), errors="coerce")
    pts["ECO_NAME"] = _first(eco, "ECO_NAME")
    sources["BIOME_NUM"] = "GEE:RESOLVE/ECOREGIONS/2017 (CC-BY 4.0)"

    aoi_prov = sorted({str(v) for v in pts.loc[pts["source"] == "aoi_check", "WADMPR"].dropna()})
    need = (pts["source"] == "aoi_check") | (pts["WADMPR"].isin(aoi_prov) & ~pts["on_peat"])
    idx = np.flatnonzero(need.values)
    raw = {b: np.full(len(pts), np.nan, dtype=np.float32) for b in DONOR_POOL_RAW_BANDS}
    region_ee = ee.Geometry.Rectangle(list(rb))
    image = _donor_pool_ee_image(ee, region_ee, metric_crs, s1_orbit)
    for start in range(0, len(idx), chunk):
        part = idx[start:start + chunk]
        fc = ee.FeatureCollection([
            ee.Feature(ee.Geometry.Point([float(pts.geometry.iloc[i].x), float(pts.geometry.iloc[i].y)]), {"i": int(i)})
            for i in part
        ])
        res = image.reduceRegions(collection=fc, reducer=ee.Reducer.first(), scale=30, crs=metric_crs, tileScale=4)
        for feat in res.getInfo()["features"]:
            props = feat["properties"]
            i = int(props["i"])
            for b in DONOR_POOL_RAW_BANDS:
                v = props.get(b)
                if v is not None and v != -9999:
                    raw[b][i] = float(v)
    raw["slope_deg"] = _sample_slope_central_difference(
        ee, region_ee, pts.to_crs(metric_crs), idx, metric_crs, chunk=chunk
    )
    for b, arr in raw.items():
        pts[b] = arr
    # Descals oil palm class at its native ~10 m (not resampled to 30 m), for the playbook monoculture exclusion.
    palm = _descals_oil_palm(ee, region_ee).select("classification").unmask(0).rename("oil_palm_class")
    palm_arr = np.full(len(pts), np.nan, dtype=np.float32)
    for start in range(0, len(idx), chunk * 2):
        part = idx[start:start + chunk * 2]
        fc = ee.FeatureCollection([
            ee.Feature(ee.Geometry.Point([float(pts.geometry.iloc[i].x), float(pts.geometry.iloc[i].y)]), {"i": int(i)})
            for i in part
        ])
        res = palm.reduceRegions(collection=fc, reducer=ee.Reducer.first(), scale=10)
        for feat in res.getInfo()["features"]:
            v = feat["properties"].get("first", feat["properties"].get("oil_palm_class"))
            if v is not None:
                palm_arr[int(feat["properties"]["i"])] = float(v)
    pts["oil_palm_class"] = palm_arr
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pts.to_parquet(output_path, compression="zstd", index=False)
    wider = pts["source"] == "wider_100km"
    return {
        "n_points": int(len(pts)),
        "n_wider": int(wider.sum()),
        "n_aoi_check": int((~wider).sum()),
        "n_sampled": int(len(idx)),
        "aoi_provinces": aoi_prov,
        "spacing_m": spacing_m,
        "radius_m": radius_m,
        "tag_sources": sources,
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 4),
    }


def stage_gee_eo_benchmarks(
    bbox_wgs84: list[float],
    data_dir: Path,
    metric_crs: str = "EPSG:32748",
    allowed_ids: set[str] | None = None,
    s1_orbit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stage JRC TMF 10-yr stack, Hansen v1.13 drift mask, Meta Canopy Height, HLS L30+S30, and S1 SAR."""
    ee = _init_ee()
    region = ee.Geometry.Rectangle(bbox_wgs84)
    out: dict[str, Any] = {}

    def _want(ds_id: str) -> bool:
        return allowed_ids is None or ds_id in allowed_ids

    # 1. JRC TMF AnnualChanges (10-band 2014-2023 stack, uint8, 30 m). Read from the v1_2025 release (maps
    #    Dec1990..Dec2025), which supersedes v1_2023; the 2014-2023 window is kept on purpose because the
    #    playbook's 10-year history and reference periods end in 2023 (project start 2024).
    if _want("jrc_tmf"):
        jrc_bands = [f"Dec{y}" for y in range(2014, 2024)]
        jrc_img = (
            ee.ImageCollection(JRC_TMF_ANNUAL_CHANGES)
            .mosaic()
            .select(jrc_bands)
            .toUint8()
        )
        out["jrc_tmf"] = _download_ee_image_to_cog(
            jrc_img,
            bbox_wgs84,
            data_dir / "eo" / "jrc_tmf_annual.tif",
            scale=30,
            crs="EPSG:4326",
            band_descriptions=jrc_bands,
            nodata=0,
            resampling=Resampling.nearest,
            tags={"source": f"GEE:{JRC_TMF_ANNUAL_CHANGES}", "release": "v1_2025", "years": "2014-2023"},
        )

    # 2. Hansen GFC v1.13 (pre-2014 loss-adjusted treecover2000, uint8, 30 m) for ST-01-FOREST-DEF-DRIFT
    if _want("hansen_gfc_comparison"):
        hansen = ee.Image("UMD/hansen/global_forest_change_2025_v1_13")
        tc2000 = hansen.select("treecover2000")
        lossyear = hansen.select("lossyear")
        # Mask out pre-2014 loss (lossyear 1..13) so drift reflects 2014+ monoculture/tree cover
        tc_2014_adj = tc2000.where(lossyear.gt(0).And(lossyear.lte(13)), 0).toUint8()
        out["hansen_gfc_comparison"] = _download_ee_image_to_cog(
            tc_2014_adj,
            bbox_wgs84,
            data_dir / "eo" / "hansen_gfc_comparison.tif",
            scale=30,
            crs="EPSG:4326",
            band_descriptions=["treecover2014_loss_adjusted_pct"],
            nodata=255,
            resampling=Resampling.nearest,
            tags={"source": "GEE:UMD/hansen/global_forest_change_2025_v1_13"},
        )

    # 3. Canopy Height Proxy (Meta/WRI Global Canopy Height, uint8, 15 m metric CRS)
    if _want("canopy_height_proxy"):
        meta_ch = (
            ee.ImageCollection("projects/meta-forest-monitoring-okw37/assets/CanopyHeight")
            .mosaic()
            .toUint8()
        )
        out["canopy_height_proxy"] = _download_ee_image_to_cog(
            meta_ch,
            bbox_wgs84,
            data_dir / "eo" / "canopy_height_proxy.tif",
            scale=15,
            crs=metric_crs,
            band_descriptions=["canopy_height_m"],
            nodata=255,
            resampling=Resampling.bilinear,
            tags={"source": "GEE:projects/meta-forest-monitoring-okw37/assets/CanopyHeight", "compliance_level": "screening_proxy"},
        )

    # 4. Merged HLS (HLSL30 + HLSS30) 2023 & 2024 dry-season (May-Oct) median composites (int16 * 10000, 30 m)
    common_bands = list(_HLS_COMMON_BANDS)

    def hls_year_composite(year: int) -> Any:
        merged = _hls_dry_season_median(ee, region, year).multiply(10000).round().toInt16()
        return merged.rename([f"{b}_{year}" for b in common_bands])

    hls_stack = hls_year_composite(2023).addBands(hls_year_composite(2024)).unmask(-9999).toInt16()
    hls_names = [f"{b}_2023" for b in common_bands] + [f"{b}_2024" for b in common_bands]
    out["hls_optical_merged"] = _download_ee_image_to_cog(
        hls_stack,
        bbox_wgs84,
        data_dir / "eo" / "hls_l30_s30_composites.tif",
        scale=30,
        crs=metric_crs,
        band_descriptions=hls_names,
        nodata=-9999,
        resampling=Resampling.bilinear,
        tags={"source": "GEE:NASA/HLS/HLSL30_v002+HLSS30_v002", "scale_factor": "0.0001"},
    )

    # 5. Sentinel-1 SAR (linear-power averaged VV & VH converted to dB * 100 int16, 2023 & 2024, 30 m)
    if _want("sentinel1_sar_rtc"):
        out["sentinel1_sar_rtc"] = stage_gee_sentinel1_composites(bbox_wgs84, data_dir, metric_crs, s1_orbit=s1_orbit)
    return out


def stage_gee_sentinel1_composites(
    bbox_wgs84: list[float],
    data_dir: Path,
    metric_crs: str = "EPSG:32748",
    *,
    s1_orbit: dict[str, Any] | None = None,
    years: tuple[int, ...] = (2023, 2024),
) -> dict[str, Any]:
    """Sentinel-1 GRD sigma0 annual linear-power means (dB x 100 int16, 30 m), one orbit geometry (DP-11)."""
    ee = _init_ee()
    region = ee.Geometry.Rectangle(bbox_wgs84)
    stack = None
    names: list[str] = []
    for y in years:
        img = _s1_year_db100(ee, region, y, s1_orbit)
        stack = img if stack is None else stack.addBands(img)
        names += [f"VV_db100_{y}", f"VH_db100_{y}"]
    tags = {"source": "GEE:COPERNICUS/S1_GRD", "scale_factor": "0.01_dB", "averaging": "linear_power",
            "product": "GRD sigma0 (not terrain-flattened)", "s1_orbit": _s1_orbit_label(s1_orbit)}
    if s1_orbit:
        tags.update({"s1_orbit_pass": s1_orbit["pass"], "s1_relative_orbit": str(s1_orbit["relative_orbit"])})
    return _download_ee_image_to_cog(
        stack.unmask(-9999).toInt16(),
        bbox_wgs84,
        data_dir / "eo" / "sentinel1_rtc_composites.tif",
        scale=30,
        crs=metric_crs,
        band_descriptions=names,
        nodata=-9999,
        resampling=Resampling.bilinear,
        tags=tags,
    )


def restage_donor_pool_s1(
    points_path: Path,
    *,
    metric_crs: str = "EPSG:32748",
    s1_orbit: dict[str, Any] | None = None,
    years: tuple[int, ...] = (2015, 2018, 2023, 2024),
    chunk: int = 400,
) -> dict[str, Any]:
    """Re-sample only the Sentinel-1 columns of the donor points with the pinned orbit (DP-11).

    The other covariates and tags are left as staged. Only points that were sampled before (any raw
    HLS band present) are sampled again; the rest stay empty, as `stage_donor_pool_points` leaves them.
    """
    import geopandas as gpd

    ee = _init_ee()
    pts = gpd.read_parquet(points_path)
    idx = np.flatnonzero(pts[["Blue_2023", "Blue_2024"]].notna().any(axis=1).values)
    rb = pts.to_crs("EPSG:4326").total_bounds
    region_ee = ee.Geometry.Rectangle([float(v) for v in rb])
    image = None
    for y in years:
        img = _s1_year_db100(ee, region_ee, y, s1_orbit)
        image = img if image is None else image.addBands(img)
    cols = [f"{p}_db100_{y}" for y in years for p in ("VV", "VH")]
    new = {c: np.full(len(pts), np.nan, dtype=np.float32) for c in cols}
    geo = pts.to_crs("EPSG:4326").geometry
    for start in range(0, len(idx), chunk):
        part = idx[start:start + chunk]
        fc = ee.FeatureCollection([
            ee.Feature(ee.Geometry.Point([float(geo.iloc[i].x), float(geo.iloc[i].y)]), {"i": int(i)}) for i in part
        ])
        res = image.reduceRegions(collection=fc, reducer=ee.Reducer.first(), scale=30, crs=metric_crs, tileScale=4)
        for feat in res.getInfo()["features"]:
            props = feat["properties"]
            i = int(props["i"])
            for c in cols:
                v = props.get(c)
                if v is not None and v != -9999:
                    new[c][i] = float(v)
    before = {c: int(pts[c].notna().sum()) for c in cols}
    for c in cols:
        pts[c] = new[c]
    pts.to_parquet(points_path, compression="zstd", index=False)
    return {
        "n_points": int(len(pts)),
        "n_sampled": int(len(idx)),
        "s1_orbit": _s1_orbit_label(s1_orbit),
        "non_null_before": before,
        "non_null_after": {c: int(pts[c].notna().sum()) for c in cols},
        "size_mb": round(points_path.stat().st_size / (1024 * 1024), 4),
    }


def stage_gee_topography_gem15_copdem(
    bbox_wgs84: list[float],
    output_path: Path,
    metric_crs: str = "EPSG:32748",
    scale: int = 15,
    compare_fabdem: bool = True,
) -> dict[str, Any]:
    """Download GEM-15 (DTM/DSM) + COPDEM GLO-30 + JRC water mask via GEE, harmonize vertical datum, and fuse.

    Land voids get the delta surface fill (see `fuse_gem15_with_copdem_arrays`). With `compare_fabdem`,
    FABDEM V1-2 (community asset `projects/sat-io/open-datasets/FABDEM`, CC BY-NC-SA 4.0) is downloaded
    into the temporary folder for comparison statistics only; it is never written to the bundle.
    """
    ee = _init_ee()
    region = ee.Geometry.Rectangle(bbox_wgs84)

    gem15 = ee.ImageCollection("projects/climate-and-sustainability/assets/gem-15_v1_1").filterBounds(region).mosaic()
    copdem = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM").mosaic()
    water = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).gte(50)

    stack = (
        gem15.select(["dtm", "dsm"]).unmask(-9999)
        .addBands(copdem.rename("copdem").unmask(-9999))
        .addBands(water.rename("water").toFloat())
        .toFloat()
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        raw_tif = Path(tmp_dir) / "gem15_copdem_raw.tif"
        _download_ee_image_to_cog(
            stack,
            bbox_wgs84,
            raw_tif,
            scale=scale,
            crs=metric_crs,
            nodata=-9999.0,
        )
        with rasterio.open(raw_tif) as src:
            gem_dtm = src.read(1)
            gem_dsm = src.read(2)
            cop_elev = src.read(3)
            water_mask = src.read(4) > 0.5
            transform = src.transform
            src_crs = src.crs
            grid_shape = (src.height, src.width)
        fab_arr = None
        if compare_fabdem:
            # Separate 30 m request (the 5-band 15 m stack exceeds the 50 MB getDownloadURL limit),
            # bilinear-resampled onto the 15 m grid in the temporary folder; never bundled.
            from rasterio.warp import Resampling, reproject

            fab = ee.ImageCollection("projects/sat-io/open-datasets/FABDEM").filterBounds(region).mosaic().select([0])
            fab_tif = Path(tmp_dir) / "fabdem_30m.tif"
            _download_ee_image_to_cog(
                fab.rename("fabdem").unmask(-9999).toFloat(), bbox_wgs84, fab_tif, scale=30, crs=metric_crs, nodata=-9999.0
            )
            fab_arr = np.full(grid_shape, -9999.0, dtype=np.float32)
            with rasterio.open(fab_tif) as fsrc:
                reproject(
                    source=fsrc.read(1), destination=fab_arr, src_transform=fsrc.transform, src_crs=fsrc.crs,
                    src_nodata=-9999.0, dst_transform=transform, dst_crs=src_crs, dst_nodata=-9999.0,
                    resampling=Resampling.bilinear,
                )

    # Vertical datum: GEM-15 v1.1 and Copernicus GLO-30 are BOTH referenced to the EGM2008 geoid
    # (EPSG:3855) per their Earth Engine catalog pages (checked 2026-12-19), so no datum shift applies.
    # NOTE: COPDEM is a Digital Surface Model (includes canopy and buildings) while the GEM-15 `dtm`
    # band is bare earth. Their median difference therefore measures surface height, NOT a datum
    # offset. An earlier version applied that median as a "datum offset", which raised terrain by
    # 1.2-17.5 m depending on canopy. It is now reported as a diagnostic only.
    gem_valid = np.isfinite(gem_dtm) & (gem_dtm != -9999.0)
    cop_valid = np.isfinite(cop_elev) & (cop_elev != -9999.0)
    overlap_land = gem_valid & cop_valid & (~water_mask)
    if not np.any(overlap_land):
        raise RuntimeError("Zero valid land overlap pixels between GEM-15 and COPDEM in AOI.")
    copdem_dsm_minus_gem_dtm_median_m = round(float(np.median(cop_elev[overlap_land] - gem_dtm[overlap_land])), 4)
    datum_offset_m = 0.0

    fused_dtm, stats = fuse_gem15_with_copdem_arrays(
        gem_dtm,
        cop_elev,
        datum_offset_m=datum_offset_m,
        gem15_vertical_datum="EGM2008",
        copdem_vertical_datum="EGM2008",
        water_mask=water_mask,
        reference_dtm=fab_arr,
    )
    stats["copdem_dsm_minus_gem15_dtm_median_m"] = copdem_dsm_minus_gem_dtm_median_m
    stats["copdem_fill_note"] = (
        "COPDEM fills JRC GSW water pixels (water surface, no canopy). GEM-15 land voids use the delta surface "
        "fill: COPDEM plus the GEM-15 minus COPDEM difference interpolated from the void edge (Luedeling et al. 2007), "
        "which removes the local canopy offset that raw COPDEM (a DSM) would carry."
    )

    # Compute GEM-15 nDSM (DSM - DTM) strictly as a screening_proxy structural height layer
    dsm_aligned = np.where(gem_valid & np.isfinite(gem_dsm) & (gem_dsm != -9999.0), gem_dsm + datum_offset_m, np.nan)
    ndsm = np.where(np.isfinite(dsm_aligned) & np.isfinite(fused_dtm), np.clip(dsm_aligned - fused_dtm, 0.0, 120.0), np.nan)

    # Store as int16 decimeters (scale=0.1 m) for crisp 15 m resolution + compact COG (~2-4 MB)
    def to_dm_int16(arr: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(arr), np.round(arr * 10.0), -9999).astype(np.int16)

    out_stack = np.stack([to_dm_int16(fused_dtm), to_dm_int16(dsm_aligned), to_dm_int16(ndsm)], axis=0)
    info = _write_tiled_cog(
        out_stack,
        transform,
        src_crs,
        output_path,
        nodata=-9999,
        band_descriptions=["dtm_fused_dm", "dsm_aligned_dm", "ndsm_canopy_proxy_dm"],
        resampling=Resampling.bilinear,
        tags={
            "source": "GEE:gem-15_v1_1+COPERNICUS/DEM/GLO30_2024_1+JRC/GSW1_4",
            "scale_factor": "0.1_m",
            "target_vertical_datum": "EGM2008",
            "datum_offset_applied_m": str(stats["datum_offset_applied_m"]),
            "overlap_median_bias_m": str(stats["overlap_median_bias_m"]),
            "overlap_rmse_m": str(stats["overlap_rmse_m"]),
            "copdem_dsm_minus_gem15_dtm_median_m": str(stats["copdem_dsm_minus_gem15_dtm_median_m"]),
            "land_void_fill": "delta_surface (Luedeling et al. 2007; IDW of edge GEM-15 minus COPDEM); water = COPDEM",
            "land_void_pct": str(stats["land_void_pct"]),
            "land_void_fill_holdout": json.dumps(stats["land_void_fill"].get("holdout", {})),
            "land_void_fill_holdout_largest": json.dumps(stats["land_void_fill"].get("holdout_largest_void_size", {})),
            "land_void_vs_fabdem": json.dumps(stats["land_void_fill"].get("real_voids_vs_reference", {})),
        },
    )
    info["fusion_stats"] = stats
    return info


def stage_gee_climate_historical(
    bbox_wgs84: list[float],
    output_path: Path,
    start_year: int = 2000,
    end_year: int = 2025,
    gee_project_id: str | None = None,
) -> dict[str, Any]:
    """Fetch AOI-mean monthly ERA5-Land + CHIRPS + MODIS MCD64A1 burned area via GEE into Parquet."""
    ee = _init_ee(gee_project_id)
    region = ee.Geometry.Rectangle(bbox_wgs84)
    end_exclusive = f"{end_year + 1}-01-01"
    era5 = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterDate(
        f"{start_year}-01-01", end_exclusive
    )
    chirps = ee.ImageCollection(CHIRPS_DAILY).filterDate(
        f"{start_year}-01-01", end_exclusive
    )
    burned = ee.ImageCollection("MODIS/061/MCD64A1").filterDate(
        f"{start_year}-01-01", end_exclusive
    )
    viirs_burned = ee.ImageCollection(VIIRS_BURNED_AREA).filterDate(f"{start_year}-01-01", end_exclusive)

    def summarize_month(img: Any) -> Any:
        date = ee.Date(img.get("system:time_start"))
        next_month = date.advance(1, "month")
        era_stats = img.select(
            ["temperature_2m", "dewpoint_temperature_2m", "total_precipitation_sum"]
        ).reduceRegion(ee.Reducer.mean(), region, scale=11132, maxPixels=1e7)

        chirps_sum = (
            chirps.filterDate(date, next_month)
            .sum()
            .reduceRegion(ee.Reducer.mean(), region, scale=5566, maxPixels=1e7)
            .get("precipitation")
        )
        burned_month = burned.filterDate(date, next_month)
        burn_area_m2 = ee.Algorithms.If(
            burned_month.size().gt(0),
            burned_month.select("BurnDate")
            .max()
            .gt(0)
            .multiply(ee.Image.pixelArea())
            .reduceRegion(ee.Reducer.sum(), region, scale=500, maxPixels=1e7)
            .get("BurnDate"),
            None,
        )
        # MCD64A1 masks both unburned and unmapped pixels in BurnDate, so a zero burn sum can mean
        # "no fire" or "could not map" (e.g. smoke haze in Oct 2015). QA bit 1 = "sufficient valid
        # data in the reflectance time series" (GEE catalog, MODIS_061_MCD64A1); record its share of
        # land pixels (QA bit 0) so consumers can treat low-coverage months as unmapped, not zero.
        valid_pct = ee.Algorithms.If(
            burned_month.size().gt(0),
            ee.Image(burned_month.first())
            .select("QA")
            .bitwiseAnd(2)
            .neq(0)
            .multiply(100)
            .updateMask(ee.Image(burned_month.first()).select("QA").bitwiseAnd(1).neq(0))
            .reduceRegion(ee.Reducer.mean(), region, scale=500, maxPixels=1e7)
            .get("QA"),
            None,
        )
        viirs_month = viirs_burned.filterDate(date, next_month)
        viirs_area_m2 = ee.Algorithms.If(
            viirs_month.size().gt(0),
            viirs_month.select("Burn_Date")
            .max()
            .gt(0)
            .multiply(ee.Image.pixelArea())
            .reduceRegion(ee.Reducer.sum(), region, scale=500, maxPixels=1e7)
            .get("Burn_Date"),
            None,
        )
        return ee.Feature(
            None,
            {
                "vnp64a1_burned_area_m2": viirs_area_m2,
                "mcd64a1_valid_data_pct": valid_pct,
                "year_month": date.format("YYYY-MM"),
                "era5_temp_2m_k": era_stats.get("temperature_2m"),
                "era5_dewpoint_2m_k": era_stats.get("dewpoint_temperature_2m"),
                "era5_precip_m": era_stats.get("total_precipitation_sum"),
                "chirps_precip_mm": chirps_sum,
                "mcd64a1_burned_area_m2": burn_area_m2,
            },
        )

    fc = ee.FeatureCollection(era5.map(summarize_month)).getInfo()
    rows = [feat["properties"] for feat in fc.get("features", [])]
    df = pd.DataFrame(rows).sort_values("year_month").reset_index(drop=True)
    df["era5_temp_2m_c"] = pd.to_numeric(df["era5_temp_2m_k"], errors="coerce") - 273.15
    df["era5_dewpoint_2m_c"] = pd.to_numeric(df["era5_dewpoint_2m_k"], errors="coerce") - 273.15
    df["era5_precip_mm"] = pd.to_numeric(df["era5_precip_m"], errors="coerce") * 1000.0
    df["chirps_precip_mm"] = pd.to_numeric(df["chirps_precip_mm"], errors="coerce")
    df["mcd64a1_burned_ha"] = pd.to_numeric(df["mcd64a1_burned_area_m2"], errors="coerce") / 10000.0
    df["mcd64a1_valid_data_pct"] = pd.to_numeric(df.get("mcd64a1_valid_data_pct"), errors="coerce")
    df["vnp64a1_burned_ha"] = pd.to_numeric(df.get("vnp64a1_burned_area_m2"), errors="coerce") / 10000.0
    df["source"] = "GEE:ERA5_LAND+CHIRPS_V3_DAILY_RNL+MCD64A1+VNP64A1"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, compression="zstd", index=False)
    return {"rows": int(len(df)), "size_mb": round(output_path.stat().st_size / (1024 * 1024), 4)}


def stage_gee_climate_reference(
    bbox_wgs84: list[float],
    output_path: Path,
    start_year: int = 1981,
    end_year: int = 2025,
    gee_project_id: str | None = None,
) -> dict[str, Any]:
    """AOI-mean monthly ERA5-Land T/Td/precip + CHIRPS rainfall over a long reference window.

    Module 03 fits SPI and the VPD z-score climatology on this series (CHIRPS starts in 1981) and
    takes the 1995-2014 observed means for the CCKP CMIP6 baseline-bias check, so both use the full
    reference window rather than the 2000+ MODIS fire record. Same reducers and scales as
    `stage_gee_climate_historical`; no burned area (MCD64A1 starts in November 2000).
    """
    ee = _init_ee(gee_project_id)
    region = ee.Geometry.Rectangle(bbox_wgs84)
    end_exclusive = f"{end_year + 1}-01-01"
    era5 = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterDate(f"{start_year}-01-01", end_exclusive)
    chirps = ee.ImageCollection(CHIRPS_DAILY).filterDate(f"{start_year}-01-01", end_exclusive)

    def summarize_month(img: Any) -> Any:
        date = ee.Date(img.get("system:time_start"))
        next_month = date.advance(1, "month")
        era_stats = img.select(
            ["temperature_2m", "dewpoint_temperature_2m", "total_precipitation_sum"]
        ).reduceRegion(ee.Reducer.mean(), region, scale=11132, maxPixels=1e7)
        chirps_sum = (
            chirps.filterDate(date, next_month)
            .sum()
            .reduceRegion(ee.Reducer.mean(), region, scale=5566, maxPixels=1e7)
            .get("precipitation")
        )
        return ee.Feature(
            None,
            {
                "year_month": date.format("YYYY-MM"),
                "era5_temp_2m_k": era_stats.get("temperature_2m"),
                "era5_dewpoint_2m_k": era_stats.get("dewpoint_temperature_2m"),
                "era5_precip_m": era_stats.get("total_precipitation_sum"),
                "chirps_precip_mm": chirps_sum,
            },
        )

    fc = ee.FeatureCollection(era5.map(summarize_month)).getInfo()
    rows = [feat["properties"] for feat in fc.get("features", [])]
    df = pd.DataFrame(rows).sort_values("year_month").reset_index(drop=True)
    df["era5_temp_2m_c"] = pd.to_numeric(df["era5_temp_2m_k"], errors="coerce") - 273.15
    df["era5_dewpoint_2m_c"] = pd.to_numeric(df["era5_dewpoint_2m_k"], errors="coerce") - 273.15
    df["era5_precip_mm"] = pd.to_numeric(df["era5_precip_m"], errors="coerce") * 1000.0
    df["chirps_precip_mm"] = pd.to_numeric(df["chirps_precip_mm"], errors="coerce")
    df["source"] = "GEE:ERA5_LAND+CHIRPS_V3_DAILY_RNL"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, compression="zstd", index=False)
    return {"rows": int(len(df)), "first": str(df["year_month"].iloc[0]), "last": str(df["year_month"].iloc[-1]),
            "size_mb": round(output_path.stat().st_size / (1024 * 1024), 4)}


def stage_gee_mcd64a1_annual_stack(
    bbox_wgs84: list[float],
    output_path: Path,
    *,
    start_year: int = 2001,
    end_year: int = 2025,
    crs: str = "EPSG:32748",
    gee_project_id: str | None = None,
) -> dict[str, Any]:
    """Per-pixel MODIS MCD64A1 annual burn flags plus fire-season mappability, for parcel statistics.

    Two uint8 bands per year:
    - `burn_YYYY`: 1 where any month of the year has BurnDate > 0 (mapped burned pixel), else 0.
    - `fsvalid_YYYY`: bit 0/1/2 set when August/September/October had sufficient valid data
      (QA bit 1, "sufficient valid data in the reflectance time series", GEE catalog MODIS_061_MCD64A1)
      on a land pixel (QA bit 0). Module 03 uses it to mark zone-years whose fire season was unmapped.
    Exported at the MODIS nominal 463.3127 m grid spacing, nearest neighbour, in the AOI metric CRS.
    """
    ee = _init_ee(gee_project_id)
    coll = ee.ImageCollection("MODIS/061/MCD64A1")
    bands = []
    names: list[str] = []
    for y in range(start_year, end_year + 1):
        yc = coll.filterDate(f"{y}-01-01", f"{y + 1}-01-01")
        burn = yc.select("BurnDate").max().gt(0).unmask(0).rename(f"burn_{y}")
        fs = ee.Image(0)
        for bit, m in enumerate((8, 9, 10)):
            m_end = f"{y + 1}-01-01" if m == 12 else f"{y}-{m + 1:02d}-01"
            # Composite (max of the single monthly image): a native-projection single image came back
            # fully masked when reprojected to UTM in Earth Engine, a composite does not.
            qa = coll.filterDate(f"{y}-{m:02d}-01", m_end).select("QA").max()
            ok = qa.bitwiseAnd(2).neq(0).And(qa.bitwiseAnd(1).neq(0)).unmask(0)
            fs = fs.add(ok.multiply(2 ** bit))
        bands += [burn.toUint8(), fs.rename(f"fsvalid_{y}").toUint8()]
        names += [f"burn_{y}", f"fsvalid_{y}"]
    stack = ee.Image.cat(bands)
    res = _download_ee_image_to_cog(
        stack,
        bbox_wgs84,
        output_path,
        scale=463.3127,
        crs=crs,
        band_descriptions=names,
        nodata=None,
        tags={
            "source": "GEE MODIS/061/MCD64A1 (BurnDate, QA)",
            "years": f"{start_year}-{end_year}",
            "fsvalid_bits": "bit0=Aug, bit1=Sep, bit2=Oct: QA bit 1 (sufficient valid data) and QA bit 0 (land)",
            "resampling": "nearest, 463.3127 m in AOI metric CRS",
        },
        resampling=Resampling.nearest,
    )
    return res


def build_manifest(
    data_dir: Path,
    repo_root: Path,
    catalog: DataCatalog,
    aoi_id: str,
    bbox_wgs84: list[float],
    size_budget_mb: float = 35.0,
    source_provenance_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Scan staged files under `data/` and build a SHA-256 manifest enforcing budget & open licenses."""
    path_to_meta: dict[str, dict[str, Any]] = {}
    for ds_id in catalog.dataset_ids:
        entry = catalog.get_entry(ds_id)
        bundled = entry.get("bundled_path")
        if bundled:
            path_to_meta[Path(bundled).as_posix()] = {"dataset_id": ds_id, **entry}

    provenance_map = dict(source_provenance_overrides or {})
    existing_manifest_path = data_dir / "manifest.json"
    if existing_manifest_path.exists():
        try:
            prev = json.loads(existing_manifest_path.read_text(encoding="utf-8"))
            for prev_entry in prev.get("files", []):
                prev_id = prev_entry.get("dataset_id")
                prev_prov = prev_entry.get("source_provenance")
                if prev_id and prev_prov and prev_id not in provenance_map:
                    provenance_map[prev_id] = str(prev_prov)
        except Exception:
            pass
    records: list[dict[str, Any]] = []
    total_bytes = 0

    for file_path in sorted(data_dir.rglob("*")):
        if not file_path.is_file():
            continue
        rel_to_data = file_path.relative_to(data_dir)
        if any(part.lower() in MANIFEST_IGNORED_DIRS for part in rel_to_data.parts):
            continue
        if file_path.name.lower() in MANIFEST_IGNORED_NAMES or file_path.name.startswith("."):
            continue

        rel_posix = file_path.resolve().relative_to(repo_root.resolve()).as_posix()
        meta = path_to_meta.get(rel_posix)
        if meta is None:
            raise ValueError(
                f"Unregistered file '{rel_posix}' found in tracked data/. "
                "Register it in config/catalog.yaml or move it to git-ignored data/staging/."
            )

        license_str = str(meta.get("license", ""))
        for marker in RESTRICTED_LICENSE_MARKERS:
            if marker in license_str.upper():
                raise ValueError(
                    f"Restricted license marker '{marker}' on '{rel_posix}' ({license_str}) "
                    "cannot be committed to tracked open data/."
                )

        size_bytes = file_path.stat().st_size
        total_bytes += size_bytes
        ds_id = str(meta["dataset_id"])

        records.append(
            {
                "dataset_id": ds_id,
                "path": rel_posix,
                "size_mb": round(size_bytes / (1024 * 1024), 4),
                "sha256": compute_sha256(file_path),
                "license": license_str,
                "compliance_level": meta.get("compliance_level", "screening_proxy"),
                "vertical_datum": meta.get("vertical_datum"),
                "source_provenance": provenance_map.get(ds_id, meta.get("cloud_fallback", "local_staged")),
            }
        )

    total_mb = round(total_bytes / (1024 * 1024), 4)
    if total_mb > size_budget_mb:
        raise ValueError(
            f"Staged `data/` size ({total_mb:.2f} MB) exceeds repo budget ({size_budget_mb:.2f} MB). "
            "Reduce AOI window, increase compression, or move raw files to `data/raw/`."
        )

    return {
        "manifest_version": "1.1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit_sha": _current_git_sha(repo_root),
        "aoi_id": aoi_id,
        "bbox_wgs84": bbox_wgs84,
        "size_budget_mb": size_budget_mb,
        "total_size_mb": total_mb,
        "status": "staged_ready" if records else "scaffold_ready_awaiting_clip_staging",
        "files": records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage clipped Jambi pilot AOI datasets into `data/`.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config" / "project_template.yaml",
        help="Path to project configuration YAML.",
    )
    parser.add_argument(
        "--layers",
        nargs="+",
        default=["manifest_only"],
        choices=[
            "all",
            "manifest_only",
            "local_boundaries",
            "local_peatland",
            "local_peat_rewetting",
            "local_klhk_landcover",
            "local_socio_governance",
            "local_kawasan_hutan_2025",
            "local_bps_podes_2024",
            "local_cckp_cmip6",
            "gee_eo_benchmarks",
            "gee_jrc_tmf",
            "gee_historic_si",
            "gee_sentinel1",
            "donor_pool_s1",
            "esa_cci_biomass_v7",
            "gee_resolve_ecoregions",
            "donor_pool_100km",
            "gee_descals_oil_palm",
            "gee_mangrove_water",
            "gee_gmw_2020_gate",
            "local_gmw_v4112",
            "s3_chmv2_canopy",
            "local_firms_viirs",
            "local_soilgrids",
            "gee_topography_gem15_copdem",
            "gee_climate_historical",
            "gee_climate_reference",
            "gee_mcd64a1_annual",
            "gee_worldpop_2024",
            "osm_accessibility_network",
        ],
        help="Staging tasks to run.",
    )
    parser.add_argument(
        "--historic-si-years",
        nargs="+",
        type=int,
        default=[2015, 2018],
        help="Calendar years for historic Stocking Index epochs (gee_historic_si). With a 2024-01-01 "
        "project start, 2015 is t=-8 (Table A2 window t-10..t-8) and 2018 is t=-5 (window t-8..t-1).",
    )
    parser.add_argument("--size-budget-mb", type=float, default=35.0)
    args = parser.parse_args(argv)

    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)

    cfg = load_project_config(args.config)
    bbox = cfg["aoi"]["bbox_wgs84"]
    aoi_id = cfg["aoi"]["name"]
    metric_crs = cfg["aoi"]["local_metric_crs"]
    s1_orbit = _s1_orbit_from_cfg(cfg)
    outer_buffer_m = float(
        max(
            cfg["aoi"].get("control_pool_outer_buffer_m", 10000),
            cfg["aoi"].get("peatland_edge_warn_buffer_m", 250),
        )
    )
    data_dir = REPO_ROOT / cfg["data_mode"]["data_dir"]
    catalog = DataCatalog(REPO_ROOT / cfg["data_mode"]["catalog_path"], repo_root=REPO_ROOT)

    selected = set(args.layers)
    if "all" in selected:
        selected = {
            "local_boundaries",
            "local_peatland",
            "local_klhk_landcover",
            "local_socio_governance",
            "local_kawasan_hutan_2025",
            "local_bps_podes_2024",
            "local_cckp_cmip6",
            "gee_eo_benchmarks",
            "gee_mangrove_water",
            "gee_topography_gem15_copdem",
            "gee_climate_historical",
            "gee_worldpop_2024",
            "osm_accessibility_network",
        }
        if "peat_rewetting_infra" in catalog.dataset_ids:
            selected.add("local_peat_rewetting")

    results: dict[str, Any] = {}
    provenance_overrides: dict[str, str] = {}

    if "local_boundaries" in selected:
        bnd_dir = _require_env_dir("VCS_LOCAL_IDN_BND_DIR")
        files = discover_matching_files(bnd_dir, ("kecamatan", "kabkota", "adm"), VECTOR_SUFFIXES)
        if not files:
            raise FileNotFoundError(f"No matching BIG boundary files found under {bnd_dir}.")
        # Prefer kecamatan (subdistrict) level for ~22 km Jambi pilot
        chosen = next((f for f in files if "kecamatan" in f.name.lower()), files[0])
        results["admin_boundaries"] = clip_vector_to_geoparquet(
            chosen,
            bbox,
            data_dir / "boundaries" / "admin_boundaries.parquet",
            buffer_m=outer_buffer_m,
            metric_crs=metric_crs,
        )
        provenance_overrides["admin_boundaries"] = f"local:VCS_LOCAL_IDN_BND_DIR/{chosen.name}"

    if "local_peatland" in selected:
        peat_dir = _require_env_dir("VCS_LOCAL_PEAT_DIR")
        prims_candidates = discover_matching_files(peat_dir, ("prims_area_gambut", "prims_gambut"), VECTOR_SUFFIXES)
        klhk_candidates = discover_matching_files(peat_dir, ("gambut_simontana", "khg_gambut"), VECTOR_SUFFIXES)
        if prims_candidates:
            results["peatland_prims_brgm"] = clip_vector_to_geoparquet(
                prims_candidates[0],
                bbox,
                data_dir / "peatland" / "peatland_prims_brgm.parquet",
                buffer_m=outer_buffer_m,
                metric_crs=metric_crs,
            )
            provenance_overrides["peatland_prims_brgm"] = f"local:VCS_LOCAL_PEAT_DIR/{prims_candidates[0].name}"
        if klhk_candidates:
            results["peatland_klhk_khg"] = clip_vector_to_geoparquet(
                klhk_candidates[0],
                bbox,
                data_dir / "peatland" / "peatland_klhk_khg.parquet",
                buffer_m=outer_buffer_m,
                metric_crs=metric_crs,
            )
            provenance_overrides["peatland_klhk_khg"] = f"local:VCS_LOCAL_PEAT_DIR/{klhk_candidates[0].name}"
        if not prims_candidates and not klhk_candidates:
            raise FileNotFoundError(f"No PRIMS BRGM or KLHK SIMONTANA peatland files found under {peat_dir}.")

    if "local_peat_rewetting" in selected:
        peat_dir = _require_env_dir("VCS_LOCAL_PEAT_DIR")
        rewet_res = stage_local_peat_rewetting(
            peat_dir,
            bbox,
            data_dir / "peatland" / "peat_rewetting_infra.parquet",
            buffer_m=outer_buffer_m,
            metric_crs=metric_crs,
        )
        results["peat_rewetting_infra"] = rewet_res
        provenance_overrides["peat_rewetting_infra"] = (
            "local:PRIMS_BRGM(infrastruktur_pembasahan_3r,gwl,model_hidrologi_sekat_kanal,batas_khg,dmpg,"
            "rencana_sekat_kanal,rencana_sumur_bor,implementasi_revegetasi_v2)"
        )

    if "local_klhk_landcover" in selected:
        peat_dir = _require_env_dir("VCS_LOCAL_PEAT_DIR")
        lc_files = discover_matching_files(peat_dir, ("idn_landcover", "landcover"), VECTOR_SUFFIXES)
        if not lc_files:
            raise FileNotFoundError(f"No KLHK landcover file found under {peat_dir}.")
        results["klhk_landcover_2024"] = clip_vector_to_geoparquet(
            lc_files[0],
            bbox,
            data_dir / "eo" / "klhk_landcover_2024.parquet",
            buffer_m=outer_buffer_m,
            metric_crs=metric_crs,
        )
        provenance_overrides["klhk_landcover_2024"] = f"local:VCS_LOCAL_PEAT_DIR/{lc_files[0].name}"

    if "local_socio_governance" in selected:
        peat_dir = _require_env_dir("VCS_LOCAL_PEAT_DIR")
        results["socio_safeguards_layers"] = stage_local_socio_governance(
            peat_dir,
            bbox,
            data_dir / "socio" / "socio_layers.parquet",
            buffer_m=outer_buffer_m,
            metric_crs=metric_crs,
        )
        buf_km = int(round(outer_buffer_m / 1000.0))
        provenance_overrides["socio_safeguards_layers"] = (
            f"local:PRIMS_BRGM(kawasan_hutan,konsesi,burnscar_2015_2019,jaringan_kanal;buffer_{buf_km}km)"
        )

    if "local_kawasan_hutan_2025" in selected:
        socio_dir = _require_env_dir("VCS_LOCAL_SOCIO_DIR")
        kh_res = stage_local_kawasan_hutan_2025(
            socio_dir,
            bbox,
            data_dir / "socio" / "kawasan_hutan_2025.parquet",
            buffer_m=outer_buffer_m,
            metric_crs=metric_crs,
        )
        results["klhk_kawasan_hutan_2025"] = kh_res
        provenance_overrides["klhk_kawasan_hutan_2025"] = f"local:VCS_LOCAL_SOCIO_DIR/{kh_res['source_file']}"

    if "local_bps_podes_2024" in selected:
        podes_env_val = os.environ.get("VCS_LOCAL_BPS_PODES_DIR", "").strip()
        if "all" in args.layers and not podes_env_val:
            results["bps_podes_2024_desa"] = {
                "skipped": True,
                "reason": "Optional VCS_LOCAL_BPS_PODES_DIR unset during --layers all; keeping bundled/fallback mode.",
            }
        else:
            podes_dir = _require_env_dir("VCS_LOCAL_BPS_PODES_DIR")
            bnd_dir = _require_env_dir("VCS_LOCAL_IDN_BND_DIR")
            podes_res = stage_local_bps_podes_2024(
                podes_dir,
                bnd_dir,
                bbox,
                data_dir / "socio" / "bps_podes_2024_desa.parquet",
                buffer_m=outer_buffer_m,
                metric_crs=metric_crs,
            )
            results["bps_podes_2024_desa"] = podes_res
            buf_km = int(round(outer_buffer_m / 1000.0))
            provenance_overrides["bps_podes_2024_desa"] = (
                f"local:BPS_PODES_2024(podes2024_desa_01..04.dbf)+BIG({podes_res['source_desa_file']};"
                f"joined={podes_res['joined_desa_count']};buffer_{buf_km}km)"
            )

    if "gee_worldpop_2024" in selected:
        iso3 = str(cfg.get("project", {}).get("jurisdictional_context", {}).get("country_iso3", "IDN"))
        results["worldpop_population_2024"] = stage_gee_worldpop_2024(
            bbox,
            data_dir / "socio" / "worldpop_2024.tif",
            buffer_m=outer_buffer_m,
            metric_crs=metric_crs,
            year=2024,
            country_iso3=iso3,
        )
        provenance_overrides["worldpop_population_2024"] = (
            f"GEE:WorldPop/GP/100m/R2025A/v1/pop({iso3},2024,settlement_constrained_unmasked0_mass_conserved)"
        )

    if "osm_accessibility_network" in selected:
        osm_res = stage_osm_accessibility_network(
            bbox,
            data_dir / "socio" / "osm_roads_waterways.parquet",
            buffer_m=outer_buffer_m,
            metric_crs=metric_crs,
        )
        results["osm_accessibility_network"] = osm_res
        snap_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        provenance_overrides["osm_accessibility_network"] = (
            f"Overpass:{osm_res['endpoint']}(OpenStreetMap highway,waterway;snapshot={snap_date})"
        )

    if "local_cckp_cmip6" in selected:
        cckp_dir = _require_env_dir("VCS_LOCAL_CMIP6_DIR")
        results["climate_cmip6_cckp"] = stage_local_cckp_cmip6(
            cckp_dir,
            bbox,
            data_dir / "climate" / "cmip6_cckp_nprt.parquet",
        )
        provenance_overrides["climate_cmip6_cckp"] = "local:WorldBank-CCKP(cmip6-x0.25)"

    if "esa_cci_biomass_v7" in selected:
        results["esa_cci_biomass_v7"] = stage_esa_cci_biomass_v7(
            bbox, data_dir / "eo" / "esa_cci_biomass_v7.tif", years=[2023, 2024]
        )
        provenance_overrides["esa_cci_biomass_v7"] = (
            f"CEDA:esacci/biomass/agb/maps/v7.0(2023,2024)doi:{ESA_CCI_BIOMASS_V7_DOI}"
        )

    if "gee_descals_oil_palm" in selected:
        results["oil_palm_descals_v1_2"] = stage_gee_descals_oil_palm(
            bbox, data_dir / "eo" / "oil_palm_descals_v1_2.tif", metric_crs=metric_crs
        )
        provenance_overrides["oil_palm_descals_v1_2"] = f"GEE:{DESCALS_OIL_PALM_ASSET}(classification, planting_year; 10 m nearest)"

    if "donor_pool_100km" in selected:
        results["eo_donor_pool_100km"] = stage_donor_pool_points(
            bbox,
            data_dir / "eo" / "donor_pool_100km_points.parquet",
            bnd_dir=_require_env_dir("VCS_LOCAL_IDN_BND_DIR"),
            peat_dir=_require_env_dir("VCS_LOCAL_PEAT_DIR"),
            socio_dir=_require_env_dir("VCS_LOCAL_SOCIO_DIR"),
            metric_crs=metric_crs,
            s1_orbit=s1_orbit,
        )
        provenance_overrides["eo_donor_pool_100km"] = (
            f"GEE:NASA/HLS+COPERNICUS/S1_GRD({_s1_orbit_label(s1_orbit)})+gem-15_v1_1+COPERNICUS/DEM/GLO30+Meta CanopyHeight (point samples, "
            "1.5 km grid within 100 km of the AOI) + local tags: BIG province, KLHK Kawasan Hutan 2025, "
            "PRIMS/KLHK peat, KLHK land cover 2024, PRIMS implementasi_revegetasi_v2, RESOLVE 2017"
        )

    if "gee_resolve_ecoregions" in selected:
        results["resolve_ecoregions_2017"] = stage_gee_resolve_ecoregions(
            bbox, data_dir / "boundaries" / "resolve_ecoregions_2017.parquet"
        )
        provenance_overrides["resolve_ecoregions_2017"] = "GEE:RESOLVE/ECOREGIONS/2017(clip to AOI bbox)"

    if "gee_historic_si" in selected:
        results["eo_historic_si_components"] = stage_gee_historic_si_components(
            bbox,
            data_dir / "eo" / "historic_si_components.tif",
            years=sorted(args.historic_si_years),
            metric_crs=metric_crs,
            s1_orbit=s1_orbit,
        )
        provenance_overrides["eo_historic_si_components"] = (
            "GEE:NASA/HLS/HLSL30_v002+HLSS30_v002(May-Oct median EVI)"
            f"+COPERNICUS/S1_GRD(linear_power, {_s1_orbit_label(s1_orbit)})"
            f"({','.join(str(y) for y in sorted(args.historic_si_years))})"
        )

    if "gee_sentinel1" in selected:
        results["sentinel1_sar_rtc"] = stage_gee_sentinel1_composites(bbox, data_dir, metric_crs, s1_orbit=s1_orbit)
        provenance_overrides["sentinel1_sar_rtc"] = f"GEE:COPERNICUS/S1_GRD(linear_power_2023-2024, {_s1_orbit_label(s1_orbit)})"

    if "donor_pool_s1" in selected:
        results["eo_donor_pool_100km_s1"] = restage_donor_pool_s1(
            data_dir / "eo" / "donor_pool_100km_points.parquet", metric_crs=metric_crs, s1_orbit=s1_orbit
        )
        provenance_overrides["eo_donor_pool_100km"] = (
            f"GEE:NASA/HLS+COPERNICUS/S1_GRD({_s1_orbit_label(s1_orbit)})+gem-15_v1_1+COPERNICUS/DEM/GLO30+Meta CanopyHeight (point samples, "
            "1.5 km grid within 100 km of the AOI) + local tags: BIG province, KLHK Kawasan Hutan 2025, "
            "PRIMS/KLHK peat, KLHK land cover 2024, PRIMS implementasi_revegetasi_v2, RESOLVE 2017"
        )

    if "gee_eo_benchmarks" in selected:
        eo_res = stage_gee_eo_benchmarks(
            bbox,
            data_dir,
            metric_crs=metric_crs,
            allowed_ids=set(catalog.dataset_ids),
            s1_orbit=s1_orbit,
        )
        results.update(eo_res)
        provenance_overrides["jrc_tmf"] = f"GEE:{JRC_TMF_ANNUAL_CHANGES}(2014-2023)"
        provenance_overrides["hansen_gfc_comparison"] = "GEE:UMD/hansen/global_forest_change_2025_v1_13"
        provenance_overrides["canopy_height_proxy"] = "GEE:projects/meta-forest-monitoring-okw37/assets/CanopyHeight"
        provenance_overrides["hls_optical_merged"] = "GEE:NASA/HLS/HLSL30_v002+HLSS30_v002(2023-2024)"
        provenance_overrides["sentinel1_sar_rtc"] = f"GEE:COPERNICUS/S1_GRD(linear_power_2023-2024, {_s1_orbit_label(s1_orbit)})"

    if "gee_jrc_tmf" in selected and "gee_eo_benchmarks" not in selected:
        results.update(stage_gee_eo_benchmarks(bbox, data_dir, metric_crs=metric_crs, allowed_ids={"jrc_tmf"}, s1_orbit=s1_orbit))
        provenance_overrides["jrc_tmf"] = f"GEE:{JRC_TMF_ANNUAL_CHANGES}(2014-2023)"

    if "gee_gmw_2020_gate" in selected:
        results["gmw_v3_2020_near_aoi"] = stage_gee_gmw_2020_near_aoi(
            bbox, data_dir / "eo" / "gmw_v3_2020_near_aoi.tif", metric_crs=metric_crs
        )
        provenance_overrides["gmw_v3_2020_near_aoi"] = "GEE:projects/sat-io/open-datasets/GMW/extent/GMW_V3/gmw_v3_2020(AOI + 40 km)"

    if "s3_chmv2_canopy" in selected:
        results["canopy_height_proxy"] = stage_s3_chmv2_canopy(
            bbox, data_dir / "eo" / "canopy_height_proxy.tif", metric_crs=metric_crs
        )
        provenance_overrides["canopy_height_proxy"] = (
            "AWS Open Data s3://dataforgood-fb-data/forests/v2/global/dinov3_global_chm_v2_ml3_10m_mean "
            f"(Meta CHMv2, 10 m mean; imagery {results['canopy_height_proxy']['imagery_acquisition_dates']})"
        )

    if "local_firms_viirs" in selected:
        iso = str(next((v["country_iso3"] for v in (cfg.get("project", {}).get("jurisdictional_context"), cfg.get("aoi"), cfg.get("jurisdictional_context")) if isinstance(v, dict) and v.get("country_iso3")), "")).upper()
        country = {"IDN": "Indonesia", "KEN": "Kenya"}.get(iso)
        if country is None:
            raise ValueError(f"local_firms_viirs: no FIRMS country file mapped for ISO3 '{iso}'")
        results["firms_viirs_snpp_375m"] = stage_local_firms_viirs(
            bbox, data_dir / "climate" / "firms_viirs_snpp_375m.parquet",
            _require_env_dir("VCS_LOCAL_FIRMS_DIR"), country=country,
        )
        provenance_overrides["firms_viirs_snpp_375m"] = (
            f"NASA FIRMS VIIRS S-NPP 375 m archive viirs-snpp_<year>_{country}.csv "
            f"({results['firms_viirs_snpp_375m']['years'][0]}-{results['firms_viirs_snpp_375m']['years'][1]}; AOI bbox)"
        )

    if "local_soilgrids" in selected:
        sg_raw = (os.environ.get("VCS_LOCAL_SOILGRIDS_DIR") or "").strip()
        results["soilgrids_v2"] = stage_local_soilgrids(
            bbox, data_dir / "soil" / "soilgrids_v2.tif",
            Path(sg_raw) if sg_raw else None, metric_crs=metric_crs,
        )
        srcs = list(results["soilgrids_v2"]["band_source"].values())
        n_local = sum(v.startswith("local") for v in srcs)
        n_isric = sum(v.startswith("isric") for v in srcs)
        n_gee = sum(v.startswith("GEE") for v in srcs)
        provenance_overrides["soilgrids_v2"] = (
            f"ISRIC SoilGrids 2.0 250 m; of {len(SOILGRIDS_BANDS)} bands, {n_local} from the local copy, {n_isric} read "
            f"for the AOI window from {SOILGRIDS_ISRIC_URL}, {n_gee} from GEE projects/soilgrids-isric "
            "(see band_source tag)"
        )

    if "local_gmw_v4112" in selected:
        results["gmw_v4112_extent"] = stage_local_gmw_v4112(
            bbox, data_dir / "eo" / "gmw_v4112_extent.parquet", gmw_dir=_require_env_dir("VCS_LOCAL_GMW_DIR")
        )
        provenance_overrides["gmw_v4112_extent"] = (
            "Zenodo doi:10.5281/zenodo.21346457 GMW v4.1.12 gmw_v4112_<year>_mng_ext_cntry_info_vec.gpkg "
            f"({', '.join(str(y) for y in GMW_V4112_YEARS)}; AOI + 40 km)"
        )

    if "gee_mangrove_water" in selected:
        results["mangrove_extent_and_water"] = stage_gee_mangrove_water_stack(
            bbox,
            data_dir / "eo" / "mangrove_water_stack.tif",
            metric_crs=metric_crs,
        )
        provenance_overrides["mangrove_extent_and_water"] = (
            "GEE:ESA/WorldCover/v200+LANDSAT/MANGROVE_FORESTS+JRC/GSW1_4+GMW_V3(1996,2020)"
        )

    if "gee_topography_gem15_copdem" in selected:
        topo_res = stage_gee_topography_gem15_copdem(
            bbox,
            data_dir / "topography" / "gem15_copdem_fused.tif",
            metric_crs=metric_crs,
            scale=15,
        )
        results["topography_gem15_copdem"] = topo_res
        provenance_overrides["topography_gem15_copdem"] = (
            "GEE:gem-15_v1_1+COPERNICUS/DEM/GLO30_2024_1+JRC/GSW1_4"
            f"(datum_offset_m={topo_res['fusion_stats']['datum_offset_applied_m']})"
        )

    if "gee_climate_historical" in selected:
        y_start = int(str(cfg["time_windows"]["climate_historical_start"])[:4])
        y_end = int(str(cfg["time_windows"]["climate_historical_end"])[:4])
        results["climate_historical_fire"] = stage_gee_climate_historical(
            bbox,
            data_dir / "climate" / "historical_climate_fire.parquet",
            start_year=y_start,
            end_year=y_end,
        )
        provenance_overrides["climate_historical_fire"] = f"GEE:ERA5_LAND+{CHIRPS_DAILY}+MCD64A1+{VIIRS_BURNED_AREA}({y_start}-{y_end})"

    if "gee_climate_reference" in selected:
        y_end = int(str(cfg["time_windows"]["climate_historical_end"])[:4])
        results["climate_reference_1981"] = stage_gee_climate_reference(
            bbox, data_dir / "climate" / "climate_reference_1981.parquet", start_year=1981, end_year=y_end
        )
        provenance_overrides["climate_reference_1981"] = f"GEE:ERA5_LAND+{CHIRPS_DAILY}(1981-{y_end})"

    if "gee_mcd64a1_annual" in selected:
        y_end = int(str(cfg["time_windows"]["climate_historical_end"])[:4])
        results["mcd64a1_annual_burn_stack"] = stage_gee_mcd64a1_annual_stack(
            bbox, data_dir / "climate" / "mcd64a1_annual_burn_stack.tif", end_year=y_end, crs=metric_crs
        )
        provenance_overrides["mcd64a1_annual_burn_stack"] = f"GEE:MODIS/061/MCD64A1(2001-{y_end})"

    manifest = build_manifest(
        data_dir=data_dir,
        repo_root=REPO_ROOT,
        catalog=catalog,
        aoi_id=aoi_id,
        bbox_wgs84=bbox,
        size_budget_mb=args.size_budget_mb,
        source_provenance_overrides=provenance_overrides,
    )
    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({"staged": results, "manifest_total_mb": manifest["total_size_mb"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
