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
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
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
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fuse GEM-15 DTM with COPDEM (EGM2008) for stereo voids and water bodies.

    Requires an explicit `datum_offset_m` (no silent `0.0` default) and reports overlap
    residual bias (`overlap_median_bias_m`, `overlap_rmse_m`) across valid non-water pixels
    to verify vertical datum alignment before mosaicking.
    """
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

    use_copdem = ((~gem_valid) | water_bool) & cop_valid
    fused = np.where(use_copdem, cop_clean, gem_aligned)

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
        "remaining_void_pixels": remaining_voids,
    }
    return fused, stats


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
    """Clip official KLHK Kawasan Hutan 2025 polygons to buffered AOI with standardized legal attributes."""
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
    """Stage WorldPop 100 m settlement-constrained population (R2025A v1) as mass-conserving areal density.

    WorldPop R2025A masks uninhabited non-built cells in GEE and stores counts per ~92.8 m x 92.2 m
    3-arc-second pixel. We unmask uninhabited interior pixels to 0.0 and convert counts via
    `pixelArea()` to persons per 10,000 m^2 (100 m x 100 m cell) prior to metric projection
    so zonal population sums and densities remain mass-conserving without settlement-only inflation.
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
    # Mass-conserving conversion: unmask uninhabited land to 0.0, convert count/pixelArea -> persons per 100 m cell (1 ha)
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
            "source": f"GEE:WorldPop/GP/100m/R2025A/v1/pop(IDN,{year},settlement_constrained_unmasked0_mass_conserved)",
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
            },
            geometry=clipped.geometry.values,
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


def stage_gee_mangrove_water_stack(
    bbox_wgs84: list[float],
    output_path: Path,
    metric_crs: str = "EPSG:32737",
) -> dict[str, Any]:
    """Stage ESA WorldCover v200 (class 95 Mangrove, 80 Water, 50 Built), USGS Mangrove 2000 & JRC GSW occurrence."""
    ee = _init_ee()
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").unmask(0).toUint8()
    m2000 = ee.ImageCollection("LANDSAT/MANGROVE_FORESTS").mosaic().unmask(0).gt(0).toUint8()
    gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).toUint8()
    stack = ee.Image.cat([wc.rename("worldcover_2021"), m2000.rename("usgs_mangrove_2000"), gsw.rename("jrc_gsw_occurrence_pct")])
    return _download_ee_image_to_cog(
        stack,
        bbox_wgs84,
        output_path,
        scale=30,
        crs=metric_crs,
        band_descriptions=["worldcover_2021", "usgs_mangrove_2000", "jrc_gsw_occurrence_pct"],
        nodata=255,
        resampling=Resampling.nearest,
        tags={"source": "GEE:ESA/WorldCover/v200+LANDSAT/MANGROVE_FORESTS+JRC/GSW1_4"},
    )


def stage_gee_eo_benchmarks(
    bbox_wgs84: list[float],
    data_dir: Path,
    metric_crs: str = "EPSG:32748",
    allowed_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Stage JRC TMF 10-yr stack, Hansen v1.13 drift mask, Meta Canopy Height, HLS L30+S30, and S1 SAR."""
    ee = _init_ee()
    region = ee.Geometry.Rectangle(bbox_wgs84)
    out: dict[str, Any] = {}

    def _want(ds_id: str) -> bool:
        return allowed_ids is None or ds_id in allowed_ids

    # 1. JRC TMF AnnualChanges (10-band 2014-2023 stack, uint8, 30 m)
    if _want("jrc_tmf"):
        jrc_bands = [f"Dec{y}" for y in range(2014, 2024)]
        jrc_img = (
            ee.ImageCollection("projects/JRC/TMF/v1_2023/AnnualChanges")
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
            tags={"source": "GEE:projects/JRC/TMF/v1_2023/AnnualChanges", "years": "2014-2023"},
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
    def mask_hls(img: Any) -> Any:
        fmask = img.select("Fmask")
        # Bits 1=cloud, 2=adjacent cloud, 3=cloud shadow
        clear = (
            fmask.bitwiseAnd(1 << 1).eq(0)
            .And(fmask.bitwiseAnd(1 << 2).eq(0))
            .And(fmask.bitwiseAnd(1 << 3).eq(0))
        )
        return img.updateMask(clear)

    l30_bands_in = ["B2", "B3", "B4", "B5", "B6", "B7"]
    s30_bands_in = ["B2", "B3", "B4", "B8A", "B11", "B12"]
    common_bands = ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"]

    def hls_year_composite(year: int) -> Any:
        start, end = f"{year}-05-01", f"{year}-11-01"
        l30 = (
            ee.ImageCollection("NASA/HLS/HLSL30/v002")
            .filterBounds(region)
            .filterDate(start, end)
            .map(mask_hls)
            .select(l30_bands_in, common_bands)
        )
        s30 = (
            ee.ImageCollection("NASA/HLS/HLSS30/v002")
            .filterBounds(region)
            .filterDate(start, end)
            .map(mask_hls)
            .select(s30_bands_in, common_bands)
        )
        merged = l30.merge(s30).median().multiply(10000).round().toInt16()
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
    def s1_year_composite(year: int) -> Any:
        col = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(region)
            .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            .select(["VV", "VH"])
        )
        # Convert dB -> linear power before mean, then back to dB (never average dB directly!)
        lin_mean = col.map(lambda im: ee.Image(10).pow(im.divide(10))).mean()
        db_scaled = lin_mean.log10().multiply(1000).round().toInt16()
        return db_scaled.rename([f"VV_db100_{year}", f"VH_db100_{year}"])

    s1_stack = s1_year_composite(2023).addBands(s1_year_composite(2024)).unmask(-9999).toInt16()
    out["sentinel1_sar_rtc"] = _download_ee_image_to_cog(
        s1_stack,
        bbox_wgs84,
        data_dir / "eo" / "sentinel1_rtc_composites.tif",
        scale=30,
        crs=metric_crs,
        band_descriptions=["VV_db100_2023", "VH_db100_2023", "VV_db100_2024", "VH_db100_2024"],
        nodata=-9999,
        resampling=Resampling.bilinear,
        tags={"source": "GEE:COPERNICUS/S1_GRD", "scale_factor": "0.01_dB", "averaging": "linear_power"},
    )
    return out


def stage_gee_topography_gem15_copdem(
    bbox_wgs84: list[float],
    output_path: Path,
    metric_crs: str = "EPSG:32748",
    scale: int = 15,
) -> dict[str, Any]:
    """Download GEM-15 (DTM/DSM) + COPDEM GLO-30 + JRC water mask via GEE, harmonize vertical datum, and fuse."""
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
    )
    stats["copdem_dsm_minus_gem15_dtm_median_m"] = copdem_dsm_minus_gem_dtm_median_m
    stats["copdem_fill_note"] = (
        "COPDEM (a DSM) fills GEM-15 voids and JRC GSW water pixels; over land voids it carries canopy height."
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
    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterDate(
        f"{start_year}-01-01", end_exclusive
    )
    burned = ee.ImageCollection("MODIS/061/MCD64A1").filterDate(
        f"{start_year}-01-01", end_exclusive
    )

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
        return ee.Feature(
            None,
            {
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
    df["source"] = "GEE:ERA5_LAND+CHIRPS+MCD64A1"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, compression="zstd", index=False)
    return {"rows": int(len(df)), "size_mb": round(output_path.stat().st_size / (1024 * 1024), 4)}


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
            "gee_mangrove_water",
            "gee_topography_gem15_copdem",
            "gee_climate_historical",
            "gee_worldpop_2024",
            "osm_accessibility_network",
        ],
        help="Staging tasks to run.",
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
            "local:PRIMS_BRGM(infrastruktur_pembasahan_3r,gwl,model_hidrologi_sekat_kanal,batas_khg,dmpg)"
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

    if "gee_eo_benchmarks" in selected:
        eo_res = stage_gee_eo_benchmarks(
            bbox,
            data_dir,
            metric_crs=metric_crs,
            allowed_ids=set(catalog.dataset_ids),
        )
        results.update(eo_res)
        provenance_overrides["jrc_tmf"] = "GEE:projects/JRC/TMF/v1_2023/AnnualChanges(2014-2023)"
        provenance_overrides["hansen_gfc_comparison"] = "GEE:UMD/hansen/global_forest_change_2025_v1_13"
        provenance_overrides["canopy_height_proxy"] = "GEE:projects/meta-forest-monitoring-okw37/assets/CanopyHeight"
        provenance_overrides["hls_optical_merged"] = "GEE:NASA/HLS/HLSL30_v002+HLSS30_v002(2023-2024)"
        provenance_overrides["sentinel1_sar_rtc"] = "GEE:COPERNICUS/S1_GRD(linear_power_2023-2024)"

    if "gee_mangrove_water" in selected:
        results["mangrove_extent_and_water"] = stage_gee_mangrove_water_stack(
            bbox,
            data_dir / "eo" / "mangrove_water_stack.tif",
            metric_crs=metric_crs,
        )
        provenance_overrides["mangrove_extent_and_water"] = (
            "GEE:ESA/WorldCover/v200+LANDSAT/MANGROVE_FORESTS+JRC/GSW1_4"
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
        provenance_overrides["climate_historical_fire"] = f"GEE:ERA5_LAND+CHIRPS+MCD64A1({y_start}-{y_end})"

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
