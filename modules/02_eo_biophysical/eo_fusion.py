"""Module 02 EO Fusion Engine: Merged HLS (L30+S30) + Sentinel-1 GRD sigma0 + GEM-15/COPDEM Topography.

Computes physically interpretable vegetation & woody-structure indices on a common metric grid
(default 30 m `EPSG:32748` aligned to the bundled Jambi HLS composite):
- Optical (HLS L30+S30): NDVI, EVI, NBR, NDMI (surface reflectance scale factor 0.0001).
- Radar (Sentinel-1 GRD sigma0, `COPERNICUS/S1_GRD`): Converts dB -> linear power (`10**(dB/10)`) *before* spatial
  reprojection/resampling so spatial averaging strictly obeys linear-power physics, then
  computes bounded dual-pol Radar Vegetation Index (`RVI` in `[0, 1]`) and `VH/VV` ratio.
- Topography (Google GEM-15 + COPDEM GLO-30; raster tagged EGM2008, no offset applied): Elevation (m),
  metric slope (degrees), aspect (degrees clockwise from North; `NaN` on flat terrain),
  and GEM-15 `nDSM` canopy-height proxy (m), preserving vertical-datum provenance tags.
- Fused Stocking Index (`SI`): Transparent physical composite `0.5 * clip(EVI, 0, 1) + 0.5 * RVI`.
  `delta_si` is computed strictly on sensor-consistent pixels where both optical and SAR are
  valid in both epochs (preventing step-change artifacts from cloud fallback switching).

NOTE:
- Remote-sensing Stocking Index (`SI`), GEM-15 `nDSM`, and Meta/WRI Global Canopy Height are
  strictly `screening_proxy` indicators. In VM0047 v1.1 the SI is used only to derive the
  performance benchmark (Appendix 1); credited removals come from field measurement (Section 8),
  never from converting SI to tCO2e. VM0047 v1.1 A1.5 also requires the SI metric to be correlated
  with aboveground biomass in published studies or validated locally; this EVI/RVI composite has
  neither in this repository.
- C-band Sentinel-1 SAR and optical EVI saturate at low-to-moderate tropical woody biomass
  (unsourced figure in this repository: ~50-70 Mg/ha); high-biomass strata require L-band PALSAR-2 / GEDI / LiDAR or field plots.
- Bundled Jambi Sentinel-1 composites derive from `COPERNICUS/S1_GRD` (linear-power averaged,
  not terrain-flattened RTC across separated orbits); treat SAR shifts as screening signals.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pyproj import CRS
from rasterio.enums import Resampling
from rasterio.warp import reproject

SENSOR_INVALID = 0
SENSOR_BOTH = 1
SENSOR_ONLY_OPT = 2
SENSOR_ONLY_SAR = 3


@dataclass(frozen=True)
class FusedFeatureStack:
    """Co-registered 2D float32 arrays on the reference HLS metric grid."""

    transform: Any
    crs: Any
    nodata: float
    layers: dict[str, np.ndarray]
    metadata: dict[str, Any]


def _safe_divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Element-wise division returning NaN where denominator is ~0 or inputs are non-finite."""
    valid = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > 1e-6)
    out = np.full(num.shape, np.nan, dtype=np.float32)
    out[valid] = (num[valid] / den[valid]).astype(np.float32)
    return out


def compute_hls_indices(
    blue: np.ndarray,
    red: np.ndarray,
    nir: np.ndarray,
    swir1: np.ndarray,
    swir2: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute physical optical vegetation/moisture/burn indices from surface reflectance [0, 1]."""
    ndvi = np.clip(_safe_divide(nir - red, nir + red), -1.0, 1.0)
    evi = np.clip(
        _safe_divide(2.5 * (nir - red), nir + 6.0 * red - 7.5 * blue + 1.0),
        -1.0,
        1.0,
    )
    nbr = np.clip(_safe_divide(nir - swir2, nir + swir2), -1.0, 1.0)
    ndmi = np.clip(_safe_divide(nir - swir1, nir + swir1), -1.0, 1.0)
    return {"ndvi": ndvi, "evi": evi, "nbr": nbr, "ndmi": ndmi}


def db_to_linear_power(db_arr: np.ndarray, min_valid_db: float = -45.0) -> np.ndarray:
    """Convert Sentinel-1 backscatter from dB to linear power (`10**(dB/10)`)."""
    valid = np.isfinite(db_arr) & (db_arr > min_valid_db)
    out = np.full(db_arr.shape, np.nan, dtype=np.float32)
    out[valid] = np.power(10.0, db_arr[valid].astype(np.float64) / 10.0).astype(np.float32)
    return out


def compute_sar_metrics_from_linear(
    vv_lin: np.ndarray,
    vh_lin: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute dual-pol RVI (bounded to `[0, 1]` for SI fusion) and VH/VV from linear power."""
    valid = np.isfinite(vv_lin) & np.isfinite(vh_lin) & (vv_lin > 0.0) & (vh_lin > 0.0)
    vv_clean = np.where(valid, vv_lin, np.nan).astype(np.float32)
    vh_clean = np.where(valid, vh_lin, np.nan).astype(np.float32)

    rvi_raw = _safe_divide(4.0 * vh_clean, vv_clean + vh_clean)
    # Harmonized [0, 1] scale matches optical EVI [0, 1] so delta_si == w*delta_evi + (1-w)*delta_rvi
    rvi = np.clip(rvi_raw, 0.0, 1.0)
    vh_vv_ratio = np.clip(_safe_divide(vh_clean, vv_clean), 0.0, 2.0)
    return {
        "vv_lin": vv_clean,
        "vh_lin": vh_clean,
        "rvi_raw": rvi_raw,
        "rvi": rvi,
        "vh_vv_ratio": vh_vv_ratio,
    }


def compute_sar_linear_metrics(vv_db: np.ndarray, vh_db: np.ndarray) -> dict[str, np.ndarray]:
    """Convert Sentinel-1 dB arrays to linear power and compute RVI & VH/VV ratio."""
    return compute_sar_metrics_from_linear(db_to_linear_power(vv_db), db_to_linear_power(vh_db))


def compute_fused_stocking_index(
    evi: np.ndarray,
    rvi: np.ndarray,
    optical_weight: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute optical+SAR Stocking Index proxy (`SI` in `[0, 1]`) and explicit `sensor_mode` mask.

    Returns `(si, sensor_mode)` where `sensor_mode` encodes:
        `0` = invalid, `1` = both optical & SAR, `2` = optical only, `3` = SAR only.
    Callers computing multi-epoch `delta_si` MUST mask to `sensor_mode == 1` in both epochs
    so cloud-driven single-sensor fallbacks never inject artificial step changes.
    """
    if not (0.0 <= optical_weight <= 1.0):
        raise ValueError("optical_weight must lie in [0, 1].")
    radar_weight = 1.0 - optical_weight
    evi_norm = np.clip(evi, 0.0, 1.0)
    rvi_norm = np.clip(rvi, 0.0, 1.0)

    both = np.isfinite(evi_norm) & np.isfinite(rvi_norm)
    only_opt = np.isfinite(evi_norm) & (~np.isfinite(rvi_norm))
    only_sar = (~np.isfinite(evi_norm)) & np.isfinite(rvi_norm)

    si = np.full(evi.shape, np.nan, dtype=np.float32)
    mode = np.full(evi.shape, SENSOR_INVALID, dtype=np.uint8)
    si[both] = (optical_weight * evi_norm[both] + radar_weight * rvi_norm[both]).astype(np.float32)
    mode[both] = SENSOR_BOTH
    si[only_opt] = evi_norm[only_opt].astype(np.float32)
    mode[only_opt] = SENSOR_ONLY_OPT
    si[only_sar] = rvi_norm[only_sar].astype(np.float32)
    mode[only_sar] = SENSOR_ONLY_SAR
    return si, mode


def compute_slope_aspect_from_dtm(
    dtm_m: np.ndarray,
    pixel_size_x_m: float,
    pixel_size_y_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute terrain slope (degrees) and compass aspect (degrees CW from North; NaN on flat terrain).

    Assumes North-up raster layout (row index increases southward, so positive dz/dy points South).
    """
    if pixel_size_x_m <= 0 or pixel_size_y_m <= 0:
        raise ValueError("Pixel dimensions must be positive meters.")
    dz_dy, dz_dx = np.gradient(dtm_m.astype(np.float64), pixel_size_y_m, pixel_size_x_m)
    # In a North-up raster, y increases Southward, so downslope vector is (-dz/dx, -dz/dy) in (E, S)
    # = (-dz/dx East, +dz/dy North). Compass bearing CW from North = atan2(East, North) = atan2(-dz_dx, dz_dy).
    slope_rad = np.arctan(np.hypot(dz_dx, dz_dy))
    slope_deg = np.degrees(slope_rad).astype(np.float32)

    aspect_deg = (np.degrees(np.arctan2(-dz_dx, dz_dy)) + 360.0) % 360.0
    # Flat terrain (slope == 0) has undefined aspect -> NaN (not North = 0 deg)
    aspect_deg = np.where(np.isfinite(slope_deg) & (slope_deg > 1e-4), aspect_deg, np.nan).astype(
        np.float32
    )
    return slope_deg, aspect_deg


def _reproject_array_to_grid(
    src_array: np.ndarray,
    src_transform: Any,
    src_crs: Any,
    dst_shape: tuple[int, int],
    dst_transform: Any,
    dst_crs: Any,
    *,
    resampling: Resampling = Resampling.average,
) -> np.ndarray:
    """Reproject an in-memory float32 array with NaN nodata onto a target grid."""
    dst = np.full(dst_shape, np.nan, dtype=np.float32)
    reproject(
        source=src_array.astype(np.float32),
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        src_nodata=np.nan,
        dst_nodata=np.nan,
        resampling=resampling,
    )
    return dst


def _reproject_band_to_grid(
    src_path: Path,
    band_index: int,
    dst_shape: tuple[int, int],
    dst_transform: Any,
    dst_crs: Any,
    *,
    scale_factor: float = 1.0,
    resampling: Resampling = Resampling.average,
    convert_db_to_linear: bool = False,
) -> tuple[np.ndarray, dict[str, str]]:
    """Load a raster band, apply scaling (and optional dB->linear before resampling), and reproject."""
    with rasterio.open(src_path) as src:
        if src.crs is None:
            raise ValueError(f"Raster {src_path} has no CRS defined.")
        raw = src.read(band_index).astype(np.float32)
        src_nodata = src.nodata
        tags = dict(src.tags())
        if src_nodata is not None:
            raw = np.where(raw == src_nodata, np.nan, raw)
        scaled = raw * np.float32(scale_factor)
        if convert_db_to_linear:
            # Strictly convert dB -> linear power BEFORE spatial resampling (avoids Jensen's inequality bias)
            scaled = db_to_linear_power(scaled)
        dst = _reproject_array_to_grid(
            scaled, src.transform, src.crs, dst_shape, dst_transform, dst_crs, resampling=resampling
        )
    return dst, tags


def build_fused_feature_stack(
    *,
    hls_path: Path,
    s1_path: Path,
    topography_path: Path,
    canopy_height_path: Path | None = None,
    hls_scale: float = 0.0001,
    s1_db_scale: float = 0.01,
    topo_m_scale: float = 0.1,
) -> FusedFeatureStack:
    """Load and co-register HLS (2023/2024), Sentinel-1 GRD sigma0 (2023/2024), GEM-15/COPDEM, and Canopy Height."""
    with rasterio.open(hls_path) as hls_src:
        if hls_src.crs is None or not CRS.from_user_input(hls_src.crs).is_projected:
            raise ValueError(
                f"HLS composite {hls_path} must use a projected metric CRS (got {hls_src.crs})."
            )
        if hls_src.count < 12:
            raise ValueError(f"Expected 12-band 2023+2024 HLS composite; got {hls_src.count} bands.")
        ref_shape = (hls_src.height, hls_src.width)
        ref_transform = hls_src.transform
        ref_crs = hls_src.crs
        hls_nodata = hls_src.nodata
        hls_tags = dict(hls_src.tags())
        hls_raw = hls_src.read().astype(np.float32)

    if hls_nodata is not None:
        hls_raw = np.where(hls_raw == hls_nodata, np.nan, hls_raw)
    hls_sr = hls_raw * np.float32(hls_scale)

    opt_2023 = compute_hls_indices(hls_sr[0], hls_sr[2], hls_sr[3], hls_sr[4], hls_sr[5])
    opt_2024 = compute_hls_indices(hls_sr[6], hls_sr[8], hls_sr[9], hls_sr[10], hls_sr[11])

    # Convert Sentinel-1 dB -> linear power BEFORE spatial resampling
    vv_lin_2023, s1_tags = _reproject_band_to_grid(
        s1_path, 1, ref_shape, ref_transform, ref_crs,
        scale_factor=s1_db_scale, resampling=Resampling.average, convert_db_to_linear=True,
    )
    vh_lin_2023, _ = _reproject_band_to_grid(
        s1_path, 2, ref_shape, ref_transform, ref_crs,
        scale_factor=s1_db_scale, resampling=Resampling.average, convert_db_to_linear=True,
    )
    vv_lin_2024, _ = _reproject_band_to_grid(
        s1_path, 3, ref_shape, ref_transform, ref_crs,
        scale_factor=s1_db_scale, resampling=Resampling.average, convert_db_to_linear=True,
    )
    vh_lin_2024, _ = _reproject_band_to_grid(
        s1_path, 4, ref_shape, ref_transform, ref_crs,
        scale_factor=s1_db_scale, resampling=Resampling.average, convert_db_to_linear=True,
    )

    sar_2023 = compute_sar_metrics_from_linear(vv_lin_2023, vh_lin_2023)
    sar_2024 = compute_sar_metrics_from_linear(vv_lin_2024, vh_lin_2024)

    si_2023, mode_2023 = compute_fused_stocking_index(opt_2023["evi"], sar_2023["rvi"])
    si_2024, mode_2024 = compute_fused_stocking_index(opt_2024["evi"], sar_2024["rvi"])

    # Compute delta_si strictly on sensor-consistent pixels (both HLS & S1 valid in both epochs)
    consistent_both = (mode_2023 == SENSOR_BOTH) & (mode_2024 == SENSOR_BOTH)
    delta_si = np.where(consistent_both, si_2024 - si_2023, np.nan).astype(np.float32)

    dtm_m, topo_tags = _reproject_band_to_grid(
        topography_path, 1, ref_shape, ref_transform, ref_crs,
        scale_factor=topo_m_scale, resampling=Resampling.average,
    )
    ndsm_m, _ = _reproject_band_to_grid(
        topography_path, 3, ref_shape, ref_transform, ref_crs,
        scale_factor=topo_m_scale, resampling=Resampling.average,
    )
    slope_deg, aspect_deg = compute_slope_aspect_from_dtm(
        dtm_m, abs(float(ref_transform.a)), abs(float(ref_transform.e))
    )

    layers: dict[str, np.ndarray] = {
        "ndvi_2023": opt_2023["ndvi"],
        "ndvi_2024": opt_2024["ndvi"],
        "evi_2023": opt_2023["evi"],
        "evi_2024": opt_2024["evi"],
        "delta_evi": (opt_2024["evi"] - opt_2023["evi"]).astype(np.float32),
        "nbr_2023": opt_2023["nbr"],
        "nbr_2024": opt_2024["nbr"],
        "ndmi_2023": opt_2023["ndmi"],
        "ndmi_2024": opt_2024["ndmi"],
        "rvi_2023": sar_2023["rvi"],
        "rvi_2024": sar_2024["rvi"],
        "delta_rvi": (sar_2024["rvi"] - sar_2023["rvi"]).astype(np.float32),
        "vv_lin_2023": sar_2023["vv_lin"],
        "vh_lin_2023": sar_2023["vh_lin"],
        "si_2023": si_2023,
        "si_2024": si_2024,
        "sensor_mode_2023": mode_2023.astype(np.float32),
        "sensor_mode_2024": mode_2024.astype(np.float32),
        "delta_si": delta_si,
        "elevation_m": dtm_m,
        "slope_deg": slope_deg,
        "aspect_deg": aspect_deg,
        "gem15_ndsm_m": ndsm_m,
    }

    if canopy_height_path is not None and canopy_height_path.exists():
        ch_arr, _ = _reproject_band_to_grid(
            canopy_height_path, 1, ref_shape, ref_transform, ref_crs,
            scale_factor=1.0, resampling=Resampling.average,
        )
        layers["meta_canopy_height_m"] = ch_arr

    valid_si_pct = round(100.0 * float(np.isfinite(delta_si).mean()), 2)
    mode_switch_pct = round(100.0 * float((mode_2023 != mode_2024).mean()), 2)
    return FusedFeatureStack(
        transform=ref_transform,
        crs=ref_crs,
        nodata=float("nan"),
        layers=layers,
        metadata={
            "grid_shape": list(ref_shape),
            "crs": str(ref_crs),
            "pixel_size_m": [abs(float(ref_transform.a)), abs(float(ref_transform.e))],
            "valid_consistent_delta_si_pct": valid_si_pct,
            "sensor_mode_switch_pct": mode_switch_pct,
            "hls_source_tag": hls_tags.get("source"),
            "s1_source_tag": s1_tags.get("source"),
            "topo_vertical_datum": topo_tags.get("target_vertical_datum"),
            "topo_datum_offset_m": topo_tags.get("datum_offset_applied_m"),
            "topo_overlap_rmse_m": topo_tags.get("overlap_rmse_m"),
        },
    )


def write_stocking_index_cog(stack: FusedFeatureStack, output_path: Path) -> dict[str, Any]:
    """Write `(si_2023, si_2024, delta_si, delta_evi, delta_rvi)` as a tiled compressed float32 COG."""
    band_keys = ["si_2023", "si_2024", "delta_si", "delta_evi", "delta_rvi"]
    arr = np.stack([stack.layers[k] for k in band_keys], axis=0).astype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": int(arr.shape[1]),
        "width": int(arr.shape[2]),
        "count": len(band_keys),
        "dtype": "float32",
        "crs": stack.crs,
        "transform": stack.transform,
        "nodata": np.nan,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "DEFLATE",
        "predictor": 3,
    }
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(arr)
        for idx, name in enumerate(band_keys, start=1):
            dst.set_band_description(idx, name)
        dst.update_tags(
            compliance_level="screening_proxy",
            topo_vertical_datum=str(stack.metadata.get("topo_vertical_datum", "unknown")),
            note="Fused HLS+S1 GRD Stocking Index proxy (screening only); VM0047 uses SI for the performance benchmark, not for tCO2e.",
        )
        if min(arr.shape[1], arr.shape[2]) >= 64:
            dst.build_overviews([2, 4, 8], Resampling.average)
    return {
        "path": str(output_path),
        "bands": band_keys,
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 4),
    }
