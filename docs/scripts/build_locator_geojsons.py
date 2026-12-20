"""Build the two locator-map GeoJSONs the site reads, from FAO GAUL 2025 (simplified 500 m) in Earth Engine.

Audit CV-15: these files had no generator. Outputs (display only, not used in any calculation; simplified to 500 m and 3 decimals, about 110 m):
- docs/data/kenya_vm0033_ccb/kenya_counties.geojson: Kenya's 47 counties (GAUL 2025 level 1). The earlier
  file held 74 pre-2010 districts from the deprecated GAUL 2015 level 2.
- docs/data/kaltim_jnr_vm0048/kaltim_kabkota.geojson: the 10 regencies and cities of Kalimantan Timur
  (GAUL 2025 level 2).

GAUL terms of use: see the GEE catalog page for FAO/GAUL_SIMPLIFIED_500m/2025 (not restated here).
The anonymised `pbph_concessions.geojson` files are built by `build_concession_geojsons.py` from PRIMS.

Run: python docs/scripts/build_locator_geojsons.py   (needs GEE_PROJECT_ID in .env)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(REPO)]

from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO / ".env")
import stage_aoi_data as stage  # noqa: E402

GAUL_L1 = "FAO/GAUL_SIMPLIFIED_500m/2025/level1"
GAUL_L2 = "FAO/GAUL_SIMPLIFIED_500m/2025/level2"


def _round(coords, nd=3):
    if isinstance(coords, (int, float)):
        return round(float(coords), nd)
    return [_round(c, nd) for c in coords]


def _write(fc_info: dict, out: Path, props) -> int:
    feats = []
    for i, f in enumerate(sorted(fc_info["features"], key=lambda f: props(f["properties"])["name"])):
        g = f["geometry"]
        if g["type"] == "GeometryCollection":  # keep polygon parts only
            polys = [p for p in g["geometries"] if p["type"] in ("Polygon", "MultiPolygon")]
            parts = [p["coordinates"] if p["type"] == "Polygon" else c for p in polys for c in ([p["coordinates"]] if p["type"] == "Polygon" else p["coordinates"])]
            g = {"type": "MultiPolygon", "coordinates": parts}
        feats.append({"type": "Feature", "properties": {"id": str(i), **props(f["properties"])},
                      "geometry": {"type": g["type"], "coordinates": _round(g["coordinates"])}})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"type": "FeatureCollection", "source": "FAO GAUL 2025 (simplified 500 m), via Google Earth Engine",
                               "features": feats}, separators=(",", ":")), encoding="utf-8")
    return len(feats)


def main() -> None:
    ee = stage._init_ee()
    ken = ee.FeatureCollection(GAUL_L1).filter(ee.Filter.eq("ISO3_CODE", "KEN")).map(lambda f: f.simplify(500))
    n_ken = _write(ken.getInfo(), REPO / "docs/data/kenya_vm0033_ccb/kenya_counties.geojson",
                   lambda p: {"name": p["GAUL1_NAME"], "region": "County"})
    kt = ee.FeatureCollection(GAUL_L2).filter(ee.Filter.eq("ISO3_CODE", "IDN")).filter(ee.Filter.eq("GAUL1_NAME", "Kalimantan Timur")).map(lambda f: f.simplify(500))
    n_kt = _write(kt.getInfo(), REPO / "docs/data/kaltim_jnr_vm0048/kaltim_kabkota.geojson",
                  lambda p: {"name": p["GAUL2_NAME"], "province": p["GAUL1_NAME"]})
    print(json.dumps({"kenya_counties": n_ken, "kaltim_kabkota": n_kt}))


if __name__ == "__main__":
    main()
