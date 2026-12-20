"""Unit tests for Phase 1B staging utilities (projected GPKG clipping, categorical COG, GEM-15 fusion, manifest)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds
from shapely.geometry import Polygon, box

from vcsdmrv.catalog import DataCatalog

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE_SCRIPT = REPO_ROOT / "scripts" / "stage_aoi_data.py"


def _load_stage_module():
    spec = importlib.util.spec_from_file_location("stage_aoi_data", STAGE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_clip_projected_gpkg_with_invalid_geom_succeeds(tmp_path: Path) -> None:
    stage = _load_stage_module()
    # Projected EPSG:32748 GeoPackage containing an invalid bowtie inside Jambi + a polygon outside
    bowtie_in = Polygon(
        [(103.72, -1.48), (103.76, -1.44), (103.72, -1.44), (103.76, -1.48), (103.72, -1.48)]
    )
    outside = box(106.0, -6.5, 106.2, -6.3)
    gdf = gpd.GeoDataFrame(
        {"name": ["in_aoi_bowtie", "out_aoi"]},
        geometry=[bowtie_in, outside],
        crs="EPSG:4326",
    ).to_crs("EPSG:32748")

    src_gpkg = tmp_path / "raw_peat_utm48s.gpkg"
    gdf.to_file(src_gpkg, driver="GPKG")

    out_path = tmp_path / "data" / "peatland" / "peatland_prims_brgm.parquet"
    summary = stage.clip_vector_to_geoparquet(src_gpkg, [103.68, -1.54, 103.90, -1.34], out_path)

    assert summary["feature_count"] == 1
    assert summary["crs"] == "EPSG:4326"
    clipped = gpd.read_parquet(out_path)
    assert list(clipped["name"]) == ["in_aoi_bowtie"]
    assert clipped.geometry.is_valid.all()


def test_clip_categorical_raster_reprojects_with_nearest_and_preserves_classes(tmp_path: Path) -> None:
    stage = _load_stage_module()
    src_tif = tmp_path / "raw_jrc_tmf.tif"
    data = np.full((1, 100, 100), 6, dtype=np.uint8)
    data[:, :, 50:] = 1  # Sharp class boundary 6 vs 1
    transform = from_bounds(103.5, -1.7, 104.1, -1.1, 100, 100)
    with rasterio.open(
        src_tif,
        "w",
        driver="GTiff",
        height=100,
        width=100,
        count=1,
        dtype="uint8",
        nodata=0,
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(data)

    out_tif = tmp_path / "data" / "eo" / "jrc_tmf_annual.tif"
    info = stage.clip_raster_to_cog(
        src_tif,
        [103.68, -1.54, 103.90, -1.34],
        out_tif,
        target_crs="EPSG:32748",
    )

    assert info["resampling"] == "nearest"
    with rasterio.open(out_tif) as chk:
        assert chk.profile.get("tiled") is True
        assert chk.compression.name.upper() == "DEFLATE"
        arr = chk.read(1)
        # Nearest resampling must NOT invent intermediate values (2, 3, 4, 5)
        assert set(np.unique(arr)).issubset({0, 1, 6})


def test_fuse_gem15_with_copdem_requires_datum_offset_and_reports_overlap_bias() -> None:
    stage = _load_stage_module()
    gem15 = np.array([[20.0, -9999.0], [10.0, 25.0]], dtype=np.float32)
    copdem = np.array([[21.2, 18.0], [5.0, 26.2]], dtype=np.float32)
    water = np.array([[False, False], [True, False]])

    # Calling without explicit datum_offset_m must raise TypeError
    with pytest.raises(TypeError):
        stage.fuse_gem15_with_copdem_arrays(gem15, copdem)

    fused, stats = stage.fuse_gem15_with_copdem_arrays(
        gem15, copdem, water_mask=water, datum_offset_m=1.2
    )
    assert np.isclose(fused[0, 0], 21.2)
    assert np.isclose(fused[0, 1], 18.0)
    assert np.isclose(fused[1, 0], 5.0)
    assert np.isclose(fused[1, 1], 26.2)
    assert stats["copdem_patched_pixels"] == 2
    assert stats["overlap_land_pixels"] == 2
    assert abs(stats["overlap_median_bias_m"]) < 1e-4
    assert abs(stats["overlap_rmse_m"]) < 1e-4


def test_land_voids_get_delta_surface_fill_not_canopy_top_heights() -> None:
    """COPDEM is a surface model: inside a GEM-15 land void, raw COPDEM would add the canopy.

    The delta surface fill adds back the GEM-15 minus COPDEM difference from the void edge, so a
    uniform 15 m canopy over a sloping plane is removed exactly; water still takes COPDEM.
    """
    stage = _load_stage_module()
    yy, xx = np.mgrid[0:80, 0:80].astype(np.float32)
    ground = 5.0 + 0.2 * xx + 0.1 * yy
    copdem = ground + 15.0  # canopy-top surface
    gem15 = ground.copy()
    gem15[30:40, 30:40] = -9999.0  # land void
    water = np.zeros_like(gem15, dtype=bool)
    water[0:5, :] = True
    copdem_water = copdem.copy()
    copdem_water[0:5, :] = 3.0

    fused, stats = stage.fuse_gem15_with_copdem_arrays(
        gem15, copdem_water, water_mask=water, datum_offset_m=0.0
    )
    assert np.allclose(fused[30:40, 30:40], ground[30:40, 30:40], atol=1e-3)
    assert np.allclose(fused[0:5, :], 3.0)
    assert stats["land_void_pixels"] == 100
    ho = stats["land_void_fill"]["holdout"]
    assert ho["delta_surface_fill"]["rmse_m"] < 0.01 and abs(ho["raw_copdem"]["bias_m"] - 15.0) < 1e-3

    raw, _ = stage.fuse_gem15_with_copdem_arrays(
        gem15, copdem_water, water_mask=water, datum_offset_m=0.0, land_void_fill="copdem"
    )
    assert np.allclose(raw[30:40, 30:40] - ground[30:40, 30:40], 15.0)
    none, _ = stage.fuse_gem15_with_copdem_arrays(
        gem15, copdem_water, water_mask=water, datum_offset_m=0.0, land_void_fill="none"
    )
    assert np.isnan(none[30:40, 30:40]).all()


def test_build_manifest_enforces_budget_ignores_raw_and_rejects_unregistered(tmp_path: Path) -> None:
    stage = _load_stage_module()
    data_dir = tmp_path / "data"
    (data_dir / "peatland").mkdir(parents=True)
    (data_dir / "raw").mkdir(parents=True)
    (data_dir / "peatland" / ".gitkeep").write_text("", encoding="utf-8")
    (data_dir / "peatland" / "peatland_prims_brgm.parquet").write_bytes(b"0" * 1024)
    (data_dir / "raw" / "huge_unclipped.tif").write_bytes(b"1" * (2 * 1024 * 1024))

    catalog = DataCatalog(REPO_ROOT / "config" / "catalog.yaml", repo_root=tmp_path, load_env_file=False)
    manifest = stage.build_manifest(
        data_dir=data_dir,
        repo_root=tmp_path,
        catalog=catalog,
        aoi_id="muaro_jambi_batanghari_londerang_edge",
        bbox_wgs84=[103.68, -1.54, 103.90, -1.34],
        size_budget_mb=1.0,
    )
    assert len(manifest["files"]) == 1
    assert manifest["files"][0]["dataset_id"] == "peatland_prims_brgm"

    # Unregistered file dropped into data/ must be rejected
    rogue = data_dir / "peatland" / "unknown_file.parquet"
    rogue.write_bytes(b"rogue")
    with pytest.raises(ValueError, match="Unregistered file"):
        stage.build_manifest(
            data_dir=data_dir,
            repo_root=tmp_path,
            catalog=catalog,
            aoi_id="muaro_jambi_batanghari_londerang_edge",
            bbox_wgs84=[103.68, -1.54, 103.90, -1.34],
        )
    rogue.unlink()

    with pytest.raises(ValueError, match="exceeds repo budget"):
        stage.build_manifest(
            data_dir=data_dir,
            repo_root=tmp_path,
            catalog=catalog,
            aoi_id="muaro_jambi_batanghari_londerang_edge",
            bbox_wgs84=[103.68, -1.54, 103.90, -1.34],
            size_budget_mb=0.0001,
        )


def test_require_env_dir_rejects_empty_var(monkeypatch: pytest.MonkeyPatch) -> None:
    stage = _load_stage_module()
    monkeypatch.setenv("VCS_LOCAL_PEAT_DIR", "")
    with pytest.raises(EnvironmentError, match="unset or empty"):
        stage._require_env_dir("VCS_LOCAL_PEAT_DIR")
