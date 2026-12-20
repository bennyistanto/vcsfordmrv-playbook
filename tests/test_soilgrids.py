"""SoilGrids diagnostic: stock arithmetic and peat/zone splits on a synthetic raster."""

from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from vcsdmrv.soilgrids import layer_stock_0_30_t_ha, soilgrids_diagnostic

DEPTHS = ("0-5cm", "5-15cm", "15-30cm", "30-60cm", "60-100cm", "100-200cm")
BANDS = (
    "ocs_0-30cm_mean", "ocs_0-30cm_Q0.05", "ocs_0-30cm_Q0.95",
    *(f"{p}_{d}_mean" for p in ("soc", "bdod", "cfvo") for d in DEPTHS),
)


def _write(path, values: dict[str, np.ndarray]) -> None:
    h, w = next(iter(values.values())).shape
    arr = np.stack([values.get(b, np.full((h, w), -32768)) for b in BANDS]).astype("int16")
    with rasterio.open(
        path, "w", driver="GTiff", height=h, width=w, count=len(BANDS), dtype="int16",
        crs="EPSG:32748", transform=from_origin(0, 1000, 250, 250), nodata=-32768,
    ) as dst:
        dst.write(arr)
        for i, b in enumerate(BANDS, start=1):
            dst.set_band_description(i, b)
        dst.update_tags(band_source=json.dumps({b: "test" for b in BANDS}))


def test_layer_stock_matches_textbook_formula():
    # 10 g/kg (100 dg/kg), 1.0 g/cm3 (100 cg/cm3), no coarse fragments, 30 cm -> 30 t/ha.
    one = np.ones((1, 1))
    b = {f"soc_{d}_mean": 100 * one for d in DEPTHS}
    b |= {f"bdod_{d}_mean": 100 * one for d in DEPTHS}
    b |= {f"cfvo_{d}_mean": 0 * one for d in DEPTHS}
    assert np.isclose(layer_stock_0_30_t_ha(b)[0, 0], 30.0)
    b |= {f"cfvo_{d}_mean": 500 * one for d in DEPTHS}  # 50% coarse fragments halve the stock
    assert np.isclose(layer_stock_0_30_t_ha(b)[0, 0], 15.0)


def test_diagnostic_splits_peat_and_zone(tmp_path):
    h, w = 4, 4
    soc = np.full((h, w), 100)
    soc[:, :2] = 3000  # left half "peat-like" topsoil carbon
    vals = {f"soc_{d}_mean": soc for d in DEPTHS}
    vals |= {f"bdod_{d}_mean": np.full((h, w), 100) for d in DEPTHS}
    vals |= {f"cfvo_{d}_mean": np.zeros((h, w)) for d in DEPTHS}
    vals["ocs_0-30cm_mean"] = np.full((h, w), 30)
    p = tmp_path / "sg.tif"
    _write(p, vals)
    peat = gpd.GeoDataFrame(geometry=[box(0, 0, 500, 1000)], crs="EPSG:32748")  # left two columns
    zone = gpd.GeoDataFrame(geometry=[box(500, 0, 1000, 1000)], crs="EPSG:32748")
    out = soilgrids_diagnostic(p, peat_gdf=peat, zone_gdf=zone, zone_label="z")
    assert out["peat_vs_mineral"]["peat_pixels"] == 8
    assert out["peat_vs_mineral"]["soc_0_5cm_g_kg"] == [300.0, 10.0]
    assert out["z_median"]["layer_rebuilt_stock_0_30cm_t_ha"] == 30.0
    # Quantile bands are nodata here, so no interval is reported.
    assert "ocs_0_30cm_q05_q95_t_ha" not in out["aoi_median"]
    assert out["band_source"]["ocs_0-30cm_mean"] == "test"
