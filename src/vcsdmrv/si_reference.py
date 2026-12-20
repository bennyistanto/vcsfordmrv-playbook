"""How far the Stocking Index (SI) agrees with independent EO biomass and canopy-height products.

VM0047 asks that an SI correlate with aboveground biomass in published studies and be validated against
direct measurements from the project's ecoregion (audit MA-10). Neither exists in this repository. This
check is the next best thing that can be measured offline, and it is not a validation: ESA CCI Biomass and
Meta/WRI CHMv2 are themselves models. It reports Spearman rank correlations, on the ESA CCI ~100 m grid,
between the SI and each reference, and between the two references, so the reader can see whether the SI
agrees with them about as well as they agree with each other.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject
from scipy.stats import spearmanr


def _onto(src_arr: np.ndarray, src_transform, src_crs, shape, dst_transform, dst_crs) -> np.ndarray:
    dst = np.full(shape, np.nan, dtype="float64")
    reproject(
        src_arr.astype("float64"), dst, src_transform=src_transform, src_crs=src_crs, src_nodata=np.nan,
        dst_transform=dst_transform, dst_crs=dst_crs, dst_nodata=np.nan, resampling=Resampling.average,
    )
    return dst


def _rho(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 30:
        return None
    return round(float(spearmanr(a, b).statistic), 3)


def si_reference_agreement(
    si: np.ndarray,
    si_transform,
    si_crs,
    *,
    cci_biomass_path: Path,
    cci_band: str = "AGB_2024",
    canopy_height_path: Path | None = None,
    peat_gdf: gpd.GeoDataFrame | None = None,
    si_label: str = "si_2024",
) -> dict[str, Any]:
    """Spearman correlations of the SI with ESA CCI AGB and (optionally) CHMv2 height, overall and on/off peat."""
    with rasterio.open(cci_biomass_path) as c:
        names = list(c.descriptions)
        agb = c.read(names.index(cci_band) + 1).astype("float64")
        if c.nodata is not None:
            agb[agb == c.nodata] = np.nan
        T, crs, shape = c.transform, c.crs, agb.shape
    si_g = _onto(np.where(np.isfinite(si), si, np.nan), si_transform, si_crs, shape, T, crs)
    chm = None
    if canopy_height_path is not None and Path(canopy_height_path).exists():
        with rasterio.open(canopy_height_path) as h:
            arr = h.read(1).astype("float64")
            if h.nodata is not None:
                arr[arr == h.nodata] = np.nan
            chm = _onto(arr, h.transform, h.crs, shape, T, crs)
    masks = {"all": np.ones(shape, dtype=bool)}
    if peat_gdf is not None and not peat_gdf.empty:
        geoms = [g for g in peat_gdf.to_crs(crs).geometry if g is not None and not g.is_empty]
        peat = ~geometry_mask(geoms, shape, T) if geoms else np.zeros(shape, dtype=bool)
        masks |= {"mineral": ~peat, "peat": peat}
    out: dict[str, Any] = {
        "method": "Spearman rank correlation on the ESA CCI Biomass ~100 m grid; SI and CHMv2 averaged onto it",
        "si_layer": si_label,
        "references": {"agb": f"ESA CCI Biomass v7 {cci_band} (Mg/ha)", "canopy_height": "Meta/WRI CHMv2 10 m mean (m)" if chm is not None else None},
        "caveat": "Both references are models, not direct measurements; this is not the VM0047 SI validation.",
        "by_mask": {},
    }
    for name, m in masks.items():
        ok = m & np.isfinite(si_g) & np.isfinite(agb)
        if chm is not None:
            ok &= np.isfinite(chm)
        row: dict[str, Any] = {"n_cells": int(ok.sum()), "rho_si_agb": _rho(si_g[ok], agb[ok])}
        if chm is not None:
            row["rho_si_canopy_height"] = _rho(si_g[ok], chm[ok])
            row["rho_canopy_height_agb"] = _rho(chm[ok], agb[ok])
        out["by_mask"][name] = row
    return out
