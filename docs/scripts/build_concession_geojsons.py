"""Build the anonymised concession overlays shown on the Chapter 07 and Extension B maps.

Source: PRIMS (BRGM) `prims_konsesi` vector layer, downloaded from the PRIMS GeoServer
(https://prims.brgm.go.id/geoserver) into `VCS_LOCAL_PEAT_DIR/prims/PRIMS_BRGM_Downloads/vectors/`.
Each AOI's polygons are clipped to the AOI box in its project config. Only the permit type (`jenis`:
HGU, HTI, HPH, Lainnya) is kept, as `permit_class`; the applicant name (`pemohon`), permit number
(`no_izin`) and PRIMS ids are dropped and replaced by sequential ids. Display only: no module reads
these files. Coordinates are rounded to 4 decimals (about 11 m).

Note: not every polygon is a PBPH. HGU is an estate-crop land right (Hak Guna Usaha), HTI and HPH are the
former names of PBPH plantation-forest and natural-forest permits, and "Lainnya" is "other". The file name
keeps `pbph_` for the pages that load it.

PRIMS redistribution terms are not established (see data/LICENSES.md). BRGM's mandate ended on
31 Dec 2024 (Perpres 120/2020 Art. 34); its successor body is BPGMN.

Run: python docs/scripts/build_concession_geojsons.py   (needs VCS_LOCAL_PEAT_DIR in .env)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import geopandas as gpd
import yaml
from dotenv import load_dotenv
from shapely import make_valid
from shapely.geometry import box, mapping

REPO = Path(__file__).resolve().parents[2]
TARGETS = {
    "jambi_jnr_vm0048": ("JAMBI", REPO / "docs" / "data" / "jambi_jnr_vm0048" / "pbph_concessions.geojson"),
    "kaltim_jnr_vm0048": ("BERAU", REPO / "docs" / "data" / "kaltim_jnr_vm0048" / "pbph_concessions.geojson"),
}


def _round(coords, nd=4):
    if isinstance(coords, (list, tuple)) and coords and isinstance(coords[0], (int, float)):
        return [round(float(c), nd) for c in coords]
    return [_round(c, nd) for c in coords]


def build(project: str, label: str, out: Path, konsesi: Path) -> int:
    cfg = yaml.safe_load((REPO / "config" / "projects" / f"{project}.yaml").read_text(encoding="utf-8"))
    bbox = cfg["aoi"]["bbox_wgs84"]
    clip = box(*bbox)
    g = gpd.read_file(konsesi, bbox=tuple(bbox)).to_crs("EPSG:4326")
    g["geometry"] = g.geometry.apply(make_valid).intersection(clip)
    g = g[~g.geometry.is_empty & g.geometry.geom_type.isin(["Polygon", "MultiPolygon", "GeometryCollection"])]
    feats = []
    for i, (_, r) in enumerate(g.iterrows(), start=1):
        geom = r.geometry
        if geom.geom_type == "GeometryCollection":
            polys = [p for p in geom.geoms if p.geom_type in ("Polygon", "MultiPolygon")]
            if not polys:
                continue
            geom = polys[0] if len(polys) == 1 else gpd.GeoSeries(polys).union_all()
        m = mapping(geom)
        feats.append({
            "type": "Feature",
            "properties": {"concession_id": f"PBPH-{label}-{i:02d}", "permit_class": str(r["jenis"])},
            "geometry": {"type": m["type"], "coordinates": _round(m["coordinates"])},
        })
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":")), encoding="utf-8")
    return len(feats)


def main() -> None:
    load_dotenv(REPO / ".env")
    peat = Path(os.environ["VCS_LOCAL_PEAT_DIR"])
    konsesi = peat / "prims" / "PRIMS_BRGM_Downloads" / "vectors" / "prims_konsesi.geojson"
    for project, (label, out) in TARGETS.items():
        print(project, build(project, label, out, konsesi), "features ->", out.relative_to(REPO))


if __name__ == "__main__":
    main()
