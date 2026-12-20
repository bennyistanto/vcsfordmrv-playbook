"""SoilGrids 2.0 diagnostics: how far a global soil map can be trusted over an AOI.

The staged raster (`scripts/stage_aoi_data.py --layers local_soilgrids`) keeps ISRIC's mapped units:
`ocs` t/ha, `soc` dg/kg, `bdod` cg/cm3, `cfvo` cm3/dm3 (nodata -32768).

Two checks, both measured on the staged pixels and status-neutral (they report, they do not gate):

1. Internal consistency. SoilGrids predicts the 0-30 cm organic carbon stock (`ocs`) with its own model,
   separately from the layer properties. Rebuilding the stock from the layers,
   sum(SOC g/kg x BD g/cm3 x (1 - CF) x thickness cm x 0.1) t/ha over 0-5, 5-15 and 15-30 cm,
   and comparing it with `ocs` shows whether the two agree over the AOI.
2. Peat discrimination. Medians on and off a mapped peat polygon set show whether SoilGrids separates the
   peat the playbook maps from PRIMS and SIMONTANA.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask

NODATA = -32768
TOP_LAYERS_CM: tuple[tuple[str, float], ...] = (("0-5cm", 5.0), ("5-15cm", 10.0), ("15-30cm", 15.0))


def _bands(path: Path) -> tuple[dict[str, np.ndarray], Any, Any, dict[str, str]]:
    with rasterio.open(path) as src:
        arr = src.read().astype("float64")
        names = list(src.descriptions)
        transform, crs, tags = src.transform, src.crs, src.tags()
    arr[arr == NODATA] = np.nan
    return {n: arr[i] for i, n in enumerate(names)}, transform, crs, tags


def layer_stock_0_30_t_ha(b: dict[str, np.ndarray]) -> np.ndarray:
    """0-30 cm organic carbon stock rebuilt from the layer bands, t/ha."""
    total = np.zeros_like(b["soc_0-5cm_mean"])
    for depth, thick in TOP_LAYERS_CM:
        soc_g_kg = b[f"soc_{depth}_mean"] / 10.0
        bd_g_cm3 = b[f"bdod_{depth}_mean"] / 100.0
        cf = b[f"cfvo_{depth}_mean"] / 1000.0
        total = total + soc_g_kg * bd_g_cm3 * (1.0 - cf) * thick * 0.1
    return total


def _med(x: np.ndarray, scale: float = 1.0) -> float | None:
    x = x[np.isfinite(x)]
    return round(float(np.median(x)) / scale, 2) if x.size else None


def soilgrids_diagnostic(
    raster_path: Path,
    peat_gdf: gpd.GeoDataFrame | None = None,
    zone_gdf: gpd.GeoDataFrame | None = None,
    zone_label: str = "zone",
) -> dict[str, Any]:
    """Summarise the staged SoilGrids raster over the AOI box, on/off peat and inside an optional zone."""
    b, transform, crs, tags = _bands(Path(raster_path))
    ocs = b["ocs_0-30cm_mean"]
    rebuilt = layer_stock_0_30_t_ha(b)
    ok = np.isfinite(ocs) & np.isfinite(rebuilt) & (ocs > 0)
    out: dict[str, Any] = {
        "source": "ISRIC SoilGrids 2.0, 250 m (Poggio et al. 2021)",
        "band_source": json.loads(tags["band_source"]) if tags.get("band_source") else None,
        "valid_pixels": int(ok.sum()),
        "aoi_median": {
            "ocs_0_30cm_t_ha": _med(ocs),
            "soc_0_5cm_g_kg": _med(b["soc_0-5cm_mean"], 10.0),
            "bdod_0_5cm_g_cm3": _med(b["bdod_0-5cm_mean"], 100.0),
            "layer_rebuilt_stock_0_30cm_t_ha": _med(rebuilt),
        },
        "consistency": {
            "median_ratio_layer_rebuilt_to_ocs": _med(rebuilt[ok] / ocs[ok]) if ok.any() else None,
            "pearson_r": round(float(np.corrcoef(rebuilt[ok], ocs[ok])[0, 1]), 3) if ok.sum() > 2 else None,
            "formula": "sum over 0-5, 5-15, 15-30 cm of SOC(g/kg) x BD(g/cm3) x (1 - CF) x thickness(cm) x 0.1",
        },
    }
    q05, q95 = b.get("ocs_0-30cm_Q0.05"), b.get("ocs_0-30cm_Q0.95")
    if q05 is not None and q95 is not None and np.isfinite(q05).any():
        out["aoi_median"]["ocs_0_30cm_q05_q95_t_ha"] = [_med(q05), _med(q95)]

    shape = ocs.shape

    def _mask(g: gpd.GeoDataFrame) -> np.ndarray:
        geoms = [x for x in g.to_crs(crs).geometry if x is not None and not x.is_empty]
        if not geoms:
            return np.zeros(shape, dtype=bool)
        return ~geometry_mask(geoms, shape, transform, all_touched=False)

    if peat_gdf is not None and not peat_gdf.empty:
        peat = _mask(peat_gdf)
        out["peat_vs_mineral"] = {
            "peat_pixels": int(peat.sum()),
            "mineral_pixels": int((~peat).sum()),
            "soc_0_5cm_g_kg": [_med(b["soc_0-5cm_mean"][peat], 10.0), _med(b["soc_0-5cm_mean"][~peat], 10.0)],
            "soc_30_60cm_g_kg": [_med(b["soc_30-60cm_mean"][peat], 10.0), _med(b["soc_30-60cm_mean"][~peat], 10.0)],
            "bdod_0_5cm_g_cm3": [_med(b["bdod_0-5cm_mean"][peat], 100.0), _med(b["bdod_0-5cm_mean"][~peat], 100.0)],
            "ocs_0_30cm_t_ha": [_med(ocs[peat]), _med(ocs[~peat])],
            "order": "[on mapped peat, off mapped peat]",
        }
    if zone_gdf is not None and not zone_gdf.empty:
        z = _mask(zone_gdf)
        out[f"{zone_label}_median"] = {
            "pixels": int(z.sum()),
            "ocs_0_30cm_t_ha": _med(ocs[z]),
            "layer_rebuilt_stock_0_30cm_t_ha": _med(rebuilt[z]),
            "soc_0_5cm_g_kg": _med(b["soc_0-5cm_mean"][z], 10.0),
        }
    return out
