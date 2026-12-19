"""Unit tests for Module 01: VCS v5 boundaries, Peatland Screening Gate, VM0047 eligibility & CLI."""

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

REPO_ROOT = Path(__file__).resolve().parents[1]
VALIDATOR_PATH = REPO_ROOT / "modules" / "01_boundaries_eligibility" / "validator.py"
CLI_PATH = REPO_ROOT / "modules" / "01_boundaries_eligibility" / "run.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_vcs_topology_detects_bowtie_overlap_sliver_and_handles_no_repair() -> None:
    val = _load_module("m01_validator", VALIDATOR_PATH)

    clean_poly = box(103.70, -1.50, 103.72, -1.48)
    overlap_poly = box(103.71, -1.50, 103.73, -1.48)
    bowtie_poly = Polygon(
        [(103.75, -1.50), (103.77, -1.48), (103.75, -1.48), (103.77, -1.50), (103.75, -1.50)]
    )
    sliver_poly = box(103.78, -1.50, 103.7802, -1.4998)

    gdf = gpd.GeoDataFrame(
        {
            "parcel_id": ["P-CLEAN", "P-OVERLAP", "P-BOWTIE", "P-SLIVER"],
            "role": ["project_area", "project_area", "project_area", "project_area"],
        },
        geometry=[clean_poly, overlap_poly, bowtie_poly, sliver_poly],
        crs="EPSG:4326",
    )

    audit = val.validate_vcs_boundaries(gdf, equal_area_crs="EPSG:6933", submission_crs="EPSG:4326")
    assert audit.all_valid_initially is False
    assert audit.self_intersections_count == 1
    assert audit.repaired_parcel_ids == ["P-BOWTIE"]
    assert audit.overlap_count >= 1
    assert audit.overlap_area_ha > 100.0
    assert "P-SLIVER" in audit.sliver_parcel_ids
    assert audit.cleaned_gdf_wgs84.crs.to_epsg() == 4326
    assert audit.cleaned_gdf_wgs84.geometry.is_valid.all()

    # repair_topology=False must NOT crash with GEOS TopologyException
    audit_norepair = val.validate_vcs_boundaries(gdf, repair_topology=False)
    assert audit_norepair.self_intersections_count == 1
    assert audit_norepair.repaired_parcel_ids == []


def test_peatland_gate_handles_invalid_peat_disjoint_drift_and_all_excluded(tmp_path: Path) -> None:
    val = _load_module("m01_validator", VALIDATOR_PATH)

    p_mineral_safe = box(103.70, -1.46, 103.72, -1.44)
    p_mineral_near_edge = box(103.78, -1.46, 103.799, -1.44)
    p_peat_overlap = box(103.81, -1.46, 103.85, -1.44)

    parcels = gpd.GeoDataFrame(
        {
            "parcel_id": ["P-MIN-SAFE", "P-MIN-EDGE", "P-PEAT-OV"],
            "role": ["project_area", "control_candidate", "project_area"],
        },
        geometry=[p_mineral_safe, p_mineral_near_edge, p_peat_overlap],
        crs="EPSG:4326",
    )

    # Disjoint equal-area PRIMS vs KLHK strips inside P-PEAT-OV (must NOT cancel to 0% drift!)
    # Also include a bowtie invalid polygon in PRIMS to test peat geometry sanitization.
    prims_strip = box(103.800, -1.50, 103.825, -1.35)
    prims_bowtie = Polygon(
        [(103.805, -1.49), (103.820, -1.47), (103.805, -1.47), (103.820, -1.49), (103.805, -1.49)]
    )
    prims = gpd.GeoDataFrame(
        {"source": ["PRIMS_BRGM", "PRIMS_BRGM"]},
        geometry=[prims_strip, prims_bowtie],
        crs="EPSG:4326",
    )
    klhk = gpd.GeoDataFrame(
        {"source": ["KLHK_KHG"]},
        geometry=[box(103.825, -1.50, 103.850, -1.35)],
        crs="EPSG:4326",
    )

    res = val.run_module_01(
        parcels,
        project_id="IDN-JAMBI-ARR-PILOT-01",
        prims_brgm_gdf=prims,
        klhk_khg_gdf=klhk,
        peat_edge_buffer_m=250.0,
        output_dir=tmp_path / "m01_out",
    )

    out_gdf = res["validated_gdf"].set_index("parcel_id")
    assert bool(out_gdf.loc["P-MIN-SAFE", "eligible_mineral_arr"]) is True
    assert bool(out_gdf.loc["P-MIN-EDGE", "eligible_mineral_arr"]) is True
    assert bool(out_gdf.loc["P-PEAT-OV", "eligible_mineral_arr"]) is False
    assert out_gdf.loc["P-PEAT-OV", "role"] == "excluded_peat"
    assert out_gdf.loc["P-PEAT-OV", "original_role"] == "project_area"
    assert out_gdf.loc["P-MIN-EDGE", "dist_to_peat_m"] < 250.0

    # Without raster forest screening, VM0047-Applicability-NonForest MUST NOT be claimed
    assert "VM0047-Applicability-NonForest" not in res["boundary_claim"]["verra_clauses"]
    assert res["twin_track"]["claim"]["compliance_level"] == "audit_ready"

    checks = {c["check_id"]: c for c in res["twin_track"]["stress_test"]["checks"]}
    assert checks["ST-01-PEAT-EDGE"]["status"] == "WARN"
    assert checks["ST-01-PEAT-SOURCE-DRIFT"]["status"] == "WARN"
    assert checks["ST-01-PEAT-SOURCE-DRIFT"]["observed_value"] > 10.0

    # 100%-peat AOI must return ST-01-PEAT-EDGE == FAIL (not PASS) and pct <= 100
    all_peat = parcels.iloc[[2]].copy()
    res_all_peat = val.run_module_01(
        all_peat,
        project_id="IDN-JAMBI-ARR-PILOT-01",
        prims_brgm_gdf=gpd.GeoDataFrame(geometry=[box(103.80, -1.50, 103.90, -1.35)], crs="EPSG:4326"),
    )
    assert res_all_peat["boundary_claim"]["peatland_screening_gate"]["peat_overlap_pct"] <= 100.0
    all_peat_checks = {c["check_id"]: c for c in res_all_peat["twin_track"]["stress_test"]["checks"]}
    assert all_peat_checks["ST-01-PEAT-EDGE"]["status"] == "FAIL"


def test_global_peat_fallback_downgrades_compliance_level() -> None:
    val = _load_module("m01_validator", VALIDATOR_PATH)
    parcels = gpd.GeoDataFrame(
        {"parcel_id": ["P-1"], "role": ["project_area"]},
        geometry=[box(103.70, -1.46, 103.72, -1.44)],
        crs="EPSG:4326",
    )
    global_peat = gpd.GeoDataFrame(
        {"source": ["PEATMAP"]},
        geometry=[box(103.85, -1.50, 103.90, -1.35)],
        crs="EPSG:4326",
    )
    res = val.run_module_01(
        parcels,
        project_id="IDN-JAMBI-ARR-PILOT-01",
        global_peat_fallback_gdf=global_peat,
    )
    assert res["twin_track"]["claim"]["compliance_level"] == "screening_proxy"


def test_multiband_jrc_tmf_catches_single_year_clearing_nodata_and_hansen_drift(tmp_path: Path) -> None:
    val = _load_module("m01_validator", VALIDATOR_PATH)

    # 3 mineral parcels:
    # - P-SCRUB: non-forest all 10 years (eligible)
    # - P-CLEARED: 100% forested in year 1 (band 0) then cleared years 2-10 -> MUST be excluded!
    # - P-OUTSIDE: completely outside raster extent -> MUST be conservatively excluded (NoData)!
    p_scrub = box(103.70, -1.46, 103.72, -1.44)
    p_cleared = box(103.73, -1.46, 103.75, -1.44)
    p_outside = box(103.80, -1.46, 103.82, -1.44)
    parcels = gpd.GeoDataFrame(
        {"parcel_id": ["P-SCRUB", "P-CLEARED", "P-OUTSIDE"], "role": ["project_area"] * 3},
        geometry=[p_scrub, p_cleared, p_outside],
        crs="EPSG:4326",
    )
    peat_far = gpd.GeoDataFrame(
        {"source": ["PRIMS_BRGM"]},
        geometry=[box(103.86, -1.50, 103.90, -1.35)],
        crs="EPSG:4326",
    )

    # 10-band JRC TMF stack covering 103.68..103.78
    transform = from_bounds(103.68, -1.50, 103.78, -1.40, 100, 100)
    jrc_path = tmp_path / "jrc_tmf_10yr.tif"
    jrc_arr = np.full((10, 100, 100), 6, dtype=np.uint8)
    jrc_arr[0, :, 45:] = 1  # Forested ONLY in year 1 on right half (P-CLEARED)
    with rasterio.open(
        jrc_path, "w", driver="GTiff", height=100, width=100, count=10,
        dtype="uint8", nodata=0, crs="EPSG:4326", transform=transform
    ) as dst:
        dst.write(jrc_arr)

    # Hansen marks P-SCRUB as 75% oil palm tree cover -> creates huge definition drift!
    hansen_path = tmp_path / "hansen_tc.tif"
    han_arr = np.full((1, 100, 100), 75, dtype=np.uint8)
    with rasterio.open(
        hansen_path, "w", driver="GTiff", height=100, width=100, count=1,
        dtype="uint8", nodata=255, crs="EPSG:4326", transform=transform
    ) as dst:
        dst.write(han_arr)

    res = val.run_module_01(
        parcels,
        project_id="IDN-JAMBI-ARR-PILOT-01",
        prims_brgm_gdf=peat_far,
        jrc_tmf_raster_path=jrc_path,
        hansen_comparison_raster_path=hansen_path,
    )

    # Default rule = VM0047 v1.1 area-based (Sec 4.4.1(1)): forest presence alone does NOT exclude
    # (only managed forest does); it is flagged for management-record verification instead.
    out_gdf = res["validated_gdf"].set_index("parcel_id")
    assert bool(out_gdf.loc["P-SCRUB", "eligible_mineral_arr"]) is True
    assert bool(out_gdf.loc["P-CLEARED", "eligible_mineral_arr"]) is True
    assert bool(out_gdf.loc["P-OUTSIDE", "eligible_mineral_arr"]) is False
    assert res["twin_track"]["claim"]["compliance_level"] == "screening_proxy"
    assert "VM0047-v1.1-4.4.1(1)-ManagedForest" in res["boundary_claim"]["verra_clauses"]
    assert res["twin_track"]["claim"]["metrics"]["excluded_forest_count"] == 1

    checks = {c["check_id"]: c for c in res["twin_track"]["stress_test"]["checks"]}
    assert checks["ST-01-FOREST-NODATA"]["status"] == "WARN"
    assert checks["ST-01-FOREST-PRESENT-VERIFY-MANAGEMENT"]["status"] == "WARN"
    assert "P-CLEARED" in checks["ST-01-FOREST-PRESENT-VERIFY-MANAGEMENT"]["observed_value"]

    # Stricter playbook rule excludes any forest presence (not a VM0047 v1.1 area-based requirement).
    res_cons = val.run_module_01(
        parcels,
        project_id="IDN-JAMBI-ARR-PILOT-01",
        prims_brgm_gdf=peat_far,
        jrc_tmf_raster_path=jrc_path,
        hansen_comparison_raster_path=hansen_path,
        eligibility_rule="conservative_non_forest",
    )
    cons_gdf = res_cons["validated_gdf"].set_index("parcel_id")
    assert bool(cons_gdf.loc["P-CLEARED", "eligible_mineral_arr"]) is False
    assert res_cons["twin_track"]["claim"]["metrics"]["excluded_forest_count"] == 2
    cons_checks = {c["check_id"]: c for c in res_cons["twin_track"]["stress_test"]["checks"]}
    assert cons_checks["ST-01-FOREST-DEF-DRIFT"]["status"] == "WARN"


def test_jrc_tmf_class3_is_non_forest_and_managed_forest_proxy_excludes(tmp_path: Path) -> None:
    """JRC TMF AnnualChanges class 3 = deforested land (non-forest); managed forest excludes."""
    val = _load_module("m01_validator", VALIDATOR_PATH)
    p_cleared_long_ago = box(103.70, -1.46, 103.72, -1.44)
    p_managed = box(103.73, -1.46, 103.75, -1.44)
    parcels = gpd.GeoDataFrame(
        {"parcel_id": ["P-CLASS3", "P-MANAGED"], "role": ["project_area"] * 2},
        geometry=[p_cleared_long_ago, p_managed],
        crs="EPSG:4326",
    )
    peat_far = gpd.GeoDataFrame(
        {"source": ["PRIMS_BRGM"]}, geometry=[box(103.86, -1.50, 103.90, -1.35)], crs="EPSG:4326"
    )
    transform = from_bounds(103.68, -1.50, 103.78, -1.40, 100, 100)
    jrc_path = tmp_path / "jrc_tmf_class3.tif"
    jrc_arr = np.full((10, 100, 100), 3, dtype=np.uint8)  # deforested land in every year
    with rasterio.open(
        jrc_path, "w", driver="GTiff", height=100, width=100, count=10,
        dtype="uint8", nodata=0, crs="EPSG:4326", transform=transform
    ) as dst:
        dst.write(jrc_arr)
    managed = gpd.GeoDataFrame(
        {"KELAS_PL": ["Hutan Tanaman"]}, geometry=[box(103.73, -1.46, 103.75, -1.44)], crs="EPSG:4326"
    )
    res = val.run_module_01(
        parcels,
        project_id="IDN-JAMBI-ARR-PILOT-01",
        prims_brgm_gdf=peat_far,
        jrc_tmf_raster_path=jrc_path,
        managed_forest_gdf=managed,
    )
    out = res["validated_gdf"].set_index("parcel_id")
    assert float(out.loc["P-CLASS3", "jrc_tmf_forest_pct"]) == 0.0
    assert bool(out.loc["P-CLASS3", "eligible_mineral_arr"]) is True
    assert bool(out.loc["P-MANAGED", "eligible_mineral_arr"]) is False
    assert float(out.loc["P-MANAGED", "managed_forest_proxy_pct"]) > 99.0
    assert "4.4.1(1)" in str(out.loc["P-MANAGED", "exclusion_reason"])


def test_validator_rejects_missing_crs_non_projected_crs_and_duplicate_ids() -> None:
    val = _load_module("m01_validator", VALIDATOR_PATH)
    gdf_no_crs = gpd.GeoDataFrame(
        {"parcel_id": ["P-1"]}, geometry=[box(103.7, -1.5, 103.72, -1.48)]
    )
    with pytest.raises(ValueError, match="no CRS"):
        val.validate_vcs_boundaries(gdf_no_crs)

    gdf_valid = gdf_no_crs.set_crs("EPSG:4326")
    with pytest.raises(ValueError, match="not a projected CRS"):
        val.validate_vcs_boundaries(gdf_valid, equal_area_crs="EPSG:4326")

    gdf_dup_id = gpd.GeoDataFrame(
        {"parcel_id": ["P-1", "P-1"]},
        geometry=[box(103.7, -1.5, 103.72, -1.48), box(103.73, -1.5, 103.75, -1.48)],
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="Duplicate values"):
        val.validate_vcs_boundaries(gdf_dup_id)


def test_module_01_cli_runs_end_to_end(tmp_path: Path) -> None:
    cli = _load_module("m01_run", CLI_PATH)
    parcels_path = tmp_path / "parcels.parquet"
    prims_path = tmp_path / "prims.parquet"
    out_dir = tmp_path / "cli_out"

    gpd.GeoDataFrame(
        {"parcel_id": ["P-1"], "role": ["project_area"]},
        geometry=[box(103.70, -1.46, 103.72, -1.44)],
        crs="EPSG:4326",
    ).to_parquet(parcels_path)
    gpd.GeoDataFrame(
        {"source": ["PRIMS_BRGM"]},
        geometry=[box(103.85, -1.50, 103.90, -1.35)],
        crs="EPSG:4326",
    ).to_parquet(prims_path)

    rc = cli.main(
        [
            "--parcels",
            str(parcels_path),
            "--prims-peat",
            str(prims_path),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "validated_boundaries_wgs84.geojson").exists()
    assert (out_dir / "twin_track_report.json").exists()
