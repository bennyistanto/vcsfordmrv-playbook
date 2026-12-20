"""Geolocation KML/KMZ: Table 3 names, Sect. 3.1.5/3.1.6 attributes, 5-decimal WGS 84 coordinates."""

from __future__ import annotations

import re
import zipfile
from datetime import date

import geopandas as gpd
import pytest
from shapely.geometry import Polygon, box

from vcsdmrv.geolocation_kml import GeodataFolder, build_geolocation_kml, kml_document_name, write_kmz


def _inst():
    # ~1.1 km square near Jambi, drawn clockwise to check re-orientation.
    cw = Polygon([(103.70, -1.50), (103.70, -1.49), (103.71, -1.49), (103.71, -1.50)])
    return gpd.GeoDataFrame({"parcel_id": ["P-1"]}, geometry=[cw], crs="EPSG:4326")


def test_document_name_follows_table_3():
    assert kml_document_name("9999", date(2026, 1, 1)) == "9999_KML_01JAN2026"


def test_kml_structure_attributes_and_precision(tmp_path):
    plots = gpd.GeoDataFrame({"plot_id": ["A", "B"]},
                             geometry=[box(103.700, -1.500, 103.7003, -1.4997), box(103.705, -1.495, 103.7053, -1.4947)],
                             crs="EPSG:4326")
    kml = build_geolocation_kml(
        "9999", _inst(), project_activity="ARR", implementation_date=date(2024, 1, 1),
        geodata=[GeodataFolder("controlplots", "ControlPlotID", plots, ["plot_id"])],
        on=date(2026, 12, 20),
    )
    names = re.findall(r"<name>([^<]*)</name>", kml)
    assert names[:3] == ["9999_KML_20DEC2026", "9999_project_area", "9999_I1"]
    assert "9999_controlplots" in names and "9999_controlplots_2" in names
    for field in ("InstanceID", "ProjectActivity", "InstanceImplementationDate", "Latitude", "Longitude", "Area(ha)"):
        assert f'<Data name="{field}">' in kml
    assert '<Data name="ControlPlotID"><value>2</value>' in kml
    assert "<value>01 JAN 2024</value>" in kml
    coords = re.search(r"<coordinates>([^<]*)</coordinates>", kml).group(1).split()
    assert all(len(c.split(",")[0].split(".")[1]) == 5 for c in coords)
    # Exterior ring written counter-clockwise (positive signed area).
    pts = [tuple(map(float, c.split(","))) for c in coords]
    signed = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(pts, pts[1:]))
    assert signed > 0
    # Area(ha) of the ~0.01 x 0.01 degree square is about 123 ha at this latitude.
    area = float(re.search(r'<Data name="Area\(ha\)"><value>([\d.]+)</value>', kml).group(1))
    assert 115 < area < 130
    out = write_kmz(kml, tmp_path / "x.kmz")
    assert zipfile.ZipFile(out).namelist() == ["doc.kml"]


def test_invalid_geometry_is_refused():
    bow = Polygon([(0, 0), (1, 1), (1, 0), (0, 1)])  # self-intersecting
    bad = gpd.GeoDataFrame(geometry=[bow], crs="EPSG:4326")
    with pytest.raises(ValueError, match="invalid geometries"):
        build_geolocation_kml("9999", bad, project_activity="ARR", implementation_date=date(2024, 1, 1))
