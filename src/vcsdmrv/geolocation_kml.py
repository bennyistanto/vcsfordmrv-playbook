"""Write a VCS geolocation file (KML/KMZ) following Verra's Geolocation File Requirements v5.0.

Requirements implemented (Geolocation File Requirements v5.0, 9 June 2026; section numbers below):

- 2.1.3(1) KML or KMZ format; 3.1.7 WGS 84 (EPSG:4326) decimal degrees.
- 3.1.2 non-grouped project: instances as placemarks in one project-area folder; each project-geodata
  type in its own folder.
- 3.1.4 styling: each project geodata polygon filled with 50% transparency.
- 3.1.5 project-area attributes: InstanceID, ProjectActivity, InstanceImplementationDate, Latitude,
  Longitude (polygon centroid), Area(ha); 3.1.6 geodata attributes: <Type>ID, Area(ha), Latitude, Longitude.
- 3.2.1 Table 3 names: document `[ProjectID]_KML_DDMMMYYYY`, folder `[ProjectID]_project_area`,
  placemarks `[ProjectID]_I#`; 3.2.2 geodata names carry the project ID, the geodata type and a number
  (the Box 2 example names `projectplots`, `donorpool`, `controlplots` are used).
- 3.3.1 valid geometry: shapely validity is checked, and rings are oriented (exterior counter-clockwise).
- 3.4.1(3) coordinates rounded to five decimal places.

Grouped-project structure (eligibility areas and batches, 3.1.1) is not implemented; the pilots are
non-grouped. Areas are computed in an equal-area CRS, centroids in a local metric CRS.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

import geopandas as gpd
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.polygon import orient

COORD_DECIMALS = 5


@dataclass
class GeodataFolder:
    """One project-geodata type (3.1.6): a folder `[ProjectID]_<suffix>` with placemarks `_<n>`."""

    suffix: str
    id_field: str
    gdf: gpd.GeoDataFrame
    extra_fields: list[str] = field(default_factory=list)


def kml_document_name(project_id: str, on: date) -> str:
    """Table 3: `[ProjectID]_KML_DDMMMYYYY`, e.g. `9999_KML_01JAN2026`."""
    return f"{project_id}_KML_{on.strftime('%d%b%Y').upper()}"


def _ring(coords) -> str:
    return " ".join(f"{x:.{COORD_DECIMALS}f},{y:.{COORD_DECIMALS}f}" for x, y, *_ in coords)


def _polygon_xml(p: Polygon) -> str:
    p = orient(p, sign=1.0)
    inner = "".join(
        f"<innerBoundaryIs><LinearRing><coordinates>{_ring(r.coords)}</coordinates></LinearRing></innerBoundaryIs>"
        for r in p.interiors
    )
    return (
        "<Polygon><outerBoundaryIs><LinearRing><coordinates>"
        f"{_ring(p.exterior.coords)}</coordinates></LinearRing></outerBoundaryIs>{inner}</Polygon>"
    )


def _geometry_xml(g) -> str:
    if isinstance(g, Polygon):
        return _polygon_xml(g)
    if isinstance(g, MultiPolygon):
        return "<MultiGeometry>" + "".join(_polygon_xml(p) for p in g.geoms) + "</MultiGeometry>"
    raise TypeError(f"Only polygons are written; got {g.geom_type}")


def _attrs(gdf: gpd.GeoDataFrame, equal_area_crs: str, metric_crs: str) -> gpd.GeoDataFrame:
    """Add Area(ha) (equal-area CRS) and centroid Latitude/Longitude (centroid in metric CRS, WGS 84 out)."""
    bad = ~gdf.geometry.is_valid
    if bad.any():
        raise ValueError(f"{int(bad.sum())} invalid geometries; repair them before export (3.3.1)")
    out = gdf.to_crs("EPSG:4326").copy()
    out["kml_area_ha"] = gdf.to_crs(equal_area_crs).geometry.area.values / 10_000.0
    cen = gdf.to_crs(metric_crs).geometry.centroid.to_crs("EPSG:4326")
    out["kml_lat"], out["kml_lon"] = cen.y.values, cen.x.values
    return out


def _data(name: str, value) -> str:
    return f'<Data name="{escape(name)}"><value>{escape(str(value))}</value></Data>'


def build_geolocation_kml(
    project_id: str,
    instances: gpd.GeoDataFrame,
    *,
    project_activity: str,
    implementation_date: date,
    geodata: list[GeodataFolder] | None = None,
    equal_area_crs: str = "EPSG:6933",
    metric_crs: str = "EPSG:32748",
    on: date | None = None,
    description: str | None = None,
) -> str:
    """Return the KML text for a non-grouped project (3.1.2)."""
    on = on or date.today()
    impl = implementation_date.strftime("%d %b %Y").upper()
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>',
        f"<name>{escape(kml_document_name(project_id, on))}</name>",
        f"<description>{escape(description)}</description>" if description else "",
        # 3.1.4(4): project geodata filled with 50% transparency (KML colour is aabbggrr; 7f = 50%).
        '<Style id="instance"><LineStyle><color>ff0000ff</color><width>2</width></LineStyle>'
        "<PolyStyle><fill>0</fill></PolyStyle></Style>",
        '<Style id="geodata"><LineStyle><color>ff00a5ff</color><width>1</width></LineStyle>'
        "<PolyStyle><color>7f00a5ff</color><fill>1</fill></PolyStyle></Style>",
        f"<Folder><name>{escape(project_id)}_project_area</name>",
    ]
    inst = _attrs(instances, equal_area_crs, metric_crs)
    for i, row in enumerate(inst.itertuples(index=False), start=1):
        parts.append(
            f"<Placemark><name>{escape(project_id)}_I{i}</name><styleUrl>#instance</styleUrl><ExtendedData>"
            + _data("InstanceID", f"I{i}")
            + _data("ProjectActivity", project_activity)
            + _data("InstanceImplementationDate", impl)
            + _data("Latitude", f"{row.kml_lat:.{COORD_DECIMALS}f}")
            + _data("Longitude", f"{row.kml_lon:.{COORD_DECIMALS}f}")
            + _data("Area(ha)", f"{row.kml_area_ha:.4f}")
            + (_data("SourceParcelID", getattr(row, "parcel_id")) if hasattr(row, "parcel_id") else "")
            + "</ExtendedData>"
            + _geometry_xml(row.geometry)
            + "</Placemark>"
        )
    parts.append("</Folder>")
    for folder in geodata or []:
        g = _attrs(folder.gdf, equal_area_crs, metric_crs)
        parts.append(f"<Folder><name>{escape(project_id)}_{folder.suffix}</name>")
        for i, row in enumerate(g.itertuples(index=False), start=1):
            extra = "".join(_data(f, getattr(row, f)) for f in folder.extra_fields if hasattr(row, f))
            parts.append(
                f"<Placemark><name>{escape(project_id)}_{folder.suffix}_{i}</name><styleUrl>#geodata</styleUrl>"
                "<ExtendedData>"
                + _data(folder.id_field, i)
                + _data("Area(ha)", f"{row.kml_area_ha:.4f}")
                + _data("Latitude", f"{row.kml_lat:.{COORD_DECIMALS}f}")
                + _data("Longitude", f"{row.kml_lon:.{COORD_DECIMALS}f}")
                + extra
                + "</ExtendedData>"
                + _geometry_xml(row.geometry)
                + "</Placemark>"
            )
        parts.append("</Folder>")
    parts.append("</Document></kml>")
    return "".join(p for p in parts if p)


def write_kmz(kml_text: str, out_path: Path) -> Path:
    """Write a KMZ (zip holding a single `doc.kml`, 1.2 glossary)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("doc.kml", kml_text)
    return out_path
