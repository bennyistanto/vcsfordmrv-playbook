"""Unit & live offline integration tests for Module 04 (Socio-Economic, VMD0054 & Safeguards)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Polygon, box

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT, REPO_ROOT / "src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from adapters.base import (
    GlobalFallbackSocioAdapter,
    compute_leakage_pressure_index,
    dissolved_overlap_pct,
    sanitize_geometries,
    zonal_population_stats,
)
from adapters.indonesia.adapter import IndonesiaSocioAdapter, extract_klhk_landcover_codes
from vcsdmrv.schemas import validate_against_schema


def _load_mod(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_synthetic_worldpop(
    path: Path,
    arr: np.ndarray,
    *,
    x0: float = 350_000.0,
    y0: float = 9_840_000.0,
    px: float = 100.0,
    crs: str = "EPSG:32748",
) -> Path:
    transform = from_origin(x0, y0, px, px)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.write(arr.astype(np.float32), 1)
    return path


def test_dissolved_overlap_and_sparse_constrained_worldpop_mass_conservation(tmp_path: Path) -> None:
    """Overlapping polygons dissolve cleanly; sparse constrained WorldPop gives area-weighted totals and density."""
    unit = box(0.0, 0.0, 1000.0, 1000.0)
    ov = gpd.GeoDataFrame(
        {"id": [1, 2]},
        geometry=[box(-100.0, -100.0, 1100.0, 1100.0), box(0.0, 0.0, 1000.0, 1000.0)],
        crs="EPSG:6933",
    )
    assert dissolved_overlap_pct(unit, ov) == 100.0

    # Geographic CRS must be rejected by dissolved_overlap_pct
    ov_geo = ov.to_crs("EPSG:4326")
    with pytest.raises(ValueError, match="projected equal-area CRS"):
        dissolved_overlap_pct(unit, ov_geo)

    # Naive CRS must be rejected by sanitize_geometries
    with pytest.raises(ValueError, match="no CRS metadata"):
        sanitize_geometries(gpd.GeoDataFrame({"id": [1]}, geometry=[unit]))

    # CAR-01 regression: 10x10 (1 km^2) raster where ONLY 10% (10 pixels) are populated (5 persons each = 50 total)
    # and 90% are uninhabited (-9999 nodata). True density MUST be ~50/km^2 (NOT 500/km^2 built-pixel density!).
    arr = np.full((10, 10), -9999.0, dtype=np.float32)
    arr[0, :] = 5.0  # 10 pixels * 5 = 50 people total in 1 km^2
    wp_path = _write_synthetic_worldpop(tmp_path / "wp_sparse.tif", arr)
    poly_utm = gpd.GeoDataFrame(
        {"parcel_id": ["P1"]},
        geometry=[box(350_000.0, 9_839_000.0, 351_000.0, 9_840_000.0)],
        crs="EPSG:32748",
    ).to_crs("EPSG:4326")
    stats = zonal_population_stats(poly_utm, wp_path)[0]
    assert stats["estimated_population"] == pytest.approx(50.0, abs=0.5)
    assert stats["population_density_km2"] == pytest.approx(50.0, rel=0.02)

    # Sub-pixel polygon (< 100 m x 100 m) must not explode
    tiny = gpd.GeoDataFrame(
        {"parcel_id": ["TINY"]},
        geometry=[box(350_010.0, 9_839_910.0, 350_020.0, 9_839_920.0)],
        crs="EPSG:32748",
    ).to_crs("EPSG:4326")
    tiny_stat = zonal_population_stats(tiny, wp_path)[0]
    assert tiny_stat["population_density_km2"] == pytest.approx(500.0, rel=0.05)
    assert tiny_stat["estimated_population"] < 1.0

    # M35-17: a polygon covering half of each of a row of pixels gets half their people, not 0 or all of them.
    # Pixel centres sit 50 m in, so centre inclusion would return 0 for a strip 40 m deep.
    strip = gpd.GeoDataFrame(
        {"parcel_id": ["HALF"]},
        geometry=[box(350_000.0, 9_839_950.0, 351_000.0, 9_840_000.0)],  # top 50 m of row 0
        crs="EPSG:32748",
    ).to_crs("EPSG:4326")
    assert zonal_population_stats(strip, wp_path)[0]["estimated_population"] == pytest.approx(25.0, rel=0.03)
    thin = gpd.GeoDataFrame(
        {"parcel_id": ["THIN"]},
        geometry=[box(350_000.0, 9_839_960.0, 351_000.0, 9_840_000.0)],  # top 40 m, misses every centre
        crs="EPSG:32748",
    ).to_crs("EPSG:4326")
    assert zonal_population_stats(thin, wp_path)[0]["estimated_population"] == pytest.approx(20.0, rel=0.03)

    # Geographic WorldPop raster must raise ValueError
    wp_geo = _write_synthetic_worldpop(
        tmp_path / "wp_geo.tif", np.ones((5, 5), dtype=np.float32), x0=103.7, y0=-1.4, px=0.001, crs="EPSG:4326"
    )
    with pytest.raises(ValueError, match="projected metric CRS"):
        zonal_population_stats(poly_utm, wp_geo)

    # Leakage pressure index monotonicity & bounds
    lpi_near = compute_leakage_pressure_index(
        dist_to_road_m=50.0, dist_to_river_or_canal_m=100.0, population_density_km2=200.0, ag_frontier_pct=80.0
    )
    lpi_far = compute_leakage_pressure_index(
        dist_to_road_m=15_000.0, dist_to_river_or_canal_m=10_000.0, population_density_km2=2.0, ag_frontier_pct=0.0
    )
    assert 0.0 <= lpi_far < lpi_near <= 1.0


def test_fail_closed_missing_layers_and_zero_baseline_maup_guard(tmp_path: Path) -> None:
    """Missing national overlays must emit null & fail closed (never PASS); 0% vs 0.01% MAUP sliver must not auto-FAIL."""
    eng = _load_mod("m04_eng_fc", "modules/04_socioeconomic_safeguards/leakage_vmd0054.py")
    socio_schema = REPO_ROOT / "config" / "schemas" / "socio_adapter_schema.json"

    # Unrecognized KLHK land-cover column must fail closed
    bad_lc = gpd.GeoDataFrame({"foo": [1]}, geometry=[box(103.7, -1.5, 103.71, -1.49)], crs="EPSG:4326")
    with pytest.raises(ValueError, match="missing recognized code column"):
        extract_klhk_landcover_codes(bad_lc)

    parcels = gpd.GeoDataFrame(
        {"parcel_id": ["P1"]},
        geometry=[box(350_000.0, 9_839_000.0, 351_000.0, 9_840_000.0)],
        crs="EPSG:32748",
    ).to_crs("EPSG:4326")

    # Empty national layers -> null overlaps + fail-closed WARN (never PASS)
    empty_idn = IndonesiaSocioAdapter()
    empty_glob = GlobalFallbackSocioAdapter(country_iso3="IDN")
    nat_p, nat_d = empty_idn.build_adapter_payload(parcels, unit_id_col="parcel_id", unit_level="parcel")
    glob_p, glob_d = empty_glob.build_adapter_payload(parcels, unit_id_col="parcel_id", unit_level="parcel")
    validate_against_schema(nat_p, socio_schema)
    validate_against_schema(glob_p, socio_schema)

    assert glob_p["records"][0]["protected_area_overlap_pct"] is None
    assert nat_p["records"][0]["protected_area_overlap_pct"] is None
    assert nat_p["records"][0]["concession_overlap_pct"] is None
    assert nat_p["records"][0]["tenure_conflict_flag"] == "unverified_global_fallback"
    assert "missing_national_concession_registry" in nat_p["coverage_gaps"]

    belt = eng.evaluate_leakage_belt_sensitivity(parcels, radii_m=[500.0, 1000.0], nominal_radius_m=500.0)
    # Non-intersecting admin boundaries -> evaluated: False
    far_admin = gpd.GeoDataFrame(
        {"a3name": ["FarKec"], "a2name": ["FarKab"]},
        geometry=[box(400_000.0, 9_800_000.0, 405_000.0, 9_805_000.0)],
        crs="EPSG:32748",
    ).to_crs("EPSG:4326")
    maup_none = eng.run_maup_aggregation_audit(nat_d, parcels, far_admin, empty_idn)
    assert maup_none["evaluated"] is False

    checks, _ = eng.evaluate_socio_stress_tests(
        national_payload=nat_p,
        national_diag_df=nat_d,
        global_payload=glob_p,
        global_diag_df=glob_d,
        leakage_belt_summary=belt,
        maup_summary=maup_none,
    )
    by_id = {c["check_id"]: c["status"] for c in checks}
    assert by_id["ST-04-TENURE-CONCESSION-CONFLICT"] == "WARN"
    assert by_id["ST-04-PREPROJECT-LIVELIHOOD-DISPLACEMENT"] == "WARN"

    # CAR-04 regression: 0.0% parcel protected overlap vs tiny 0.01% admin sliver must NOT trigger 100% FAIL
    admin_sliver = gpd.GeoDataFrame(
        {"a3name": ["Kec_Sliver"], "a2name": ["Kab_Sliver"]},
        geometry=[box(350_000.0, 9_836_000.0, 354_000.0, 9_840_000.0)],
        crs="EPSG:32748",
    ).to_crs("EPSG:4326")
    # Tiny 40 m x 40 m (0.16 ha out of 1,600 ha = 0.01%) HL sliver far from parcel P1
    kh_sliver = gpd.GeoDataFrame(
        {"kh_code": ["APL", "HL"], "is_statutory_protected": [False, True], "sk_overlap_flag": [False, False]},
        geometry=[
            box(350_000.0, 9_836_000.0, 354_000.0, 9_840_000.0).difference(box(353_960.0, 9_836_000.0, 354_000.0, 9_836_040.0)),
            box(353_960.0, 9_836_000.0, 354_000.0, 9_836_040.0),
        ],
        crs="EPSG:32748",
    ).to_crs("EPSG:4326")
    sliver_adapter = IndonesiaSocioAdapter(kawasan_hutan_gdf=kh_sliver)
    _, sliver_d = sliver_adapter.build_adapter_payload(parcels, unit_id_col="parcel_id", unit_level="parcel")
    maup_sliver = eng.run_maup_aggregation_audit(sliver_d, parcels, admin_sliver, sliver_adapter)
    assert maup_sliver["evaluated"] is True
    assert maup_sliver["parcel_vs_subdistrict"]["protected_area_overlap_pct"]["paired_rel_distortion_pct"] == 0.0


def test_adapters_coverage_gap_and_maup_attenuation_synthetic(tmp_path: Path) -> None:
    """Synthetic fixture verifying adapter schema, hidden global conflicts, receiving forest, and paired MAUP."""
    eng = _load_mod("m04_eng_test", "modules/04_socioeconomic_safeguards/leakage_vmd0054.py")
    socio_schema = REPO_ROOT / "config" / "schemas" / "socio_adapter_schema.json"

    arr = np.full((40, 40), 0.2, dtype=np.float32)  # 20 persons/km^2 background
    arr[0:10, 0:10] = 5.0  # 500 persons/km^2 hotspot in NW 1 km x 1 km
    wp_path = _write_synthetic_worldpop(tmp_path / "wp_maup.tif", arr, x0=350_000.0, y0=9_840_000.0, px=100.0)

    parcels = gpd.GeoDataFrame(
        {"parcel_id": ["P1-HOTSPOT", "P2-QUIET"]},
        geometry=[
            box(350_000.0, 9_839_000.0, 351_000.0, 9_840_000.0),
            box(352_500.0, 9_836_500.0, 353_500.0, 9_837_500.0),
        ],
        crs="EPSG:32748",
    ).to_crs("EPSG:4326")

    admin = gpd.GeoDataFrame(
        {"a3name": ["Kec  Big"], "a2name": ["Kab  Big"]},
        geometry=[box(350_000.0, 9_836_000.0, 354_000.0, 9_840_000.0)],
        crs="EPSG:32748",
    ).to_crs("EPSG:4326")

    kh = gpd.GeoDataFrame(
        {
            "kh_code": ["HL", "APL"],
            "is_statutory_protected": [True, False],
            "sk_overlap_flag": [True, False],
        },
        geometry=[
            box(350_000.0, 9_839_000.0, 351_000.0, 9_840_000.0),
            box(351_000.0, 9_836_000.0, 354_000.0, 9_840_000.0),
        ],
        crs="EPSG:32748",
    ).to_crs("EPSG:4326")

    prims = gpd.GeoDataFrame(
        {"layer_type": ["concession", "canal_network"]},
        geometry=[
            box(350_000.0, 9_839_000.0, 350_600.0, 9_840_000.0),
            LineString([(350_000.0, 9_839_500.0), (354_000.0, 9_839_500.0)]),
        ],
        crs="EPSG:32748",
    ).to_crs("EPSG:4326")

    klhk_lc = gpd.GeoDataFrame(
        {"ID_Penutu4": [2010, 2002]},
        geometry=[
            box(350_000.0, 9_839_000.0, 350_500.0, 9_840_000.0),
            box(351_500.0, 9_838_000.0, 352_500.0, 9_839_000.0),
        ],
        crs="EPSG:32748",
    ).to_crs("EPSG:4326")

    osm = gpd.GeoDataFrame(
        {"network_type": ["road"]},
        geometry=[LineString([(350_000.0, 9_839_900.0), (354_000.0, 9_839_900.0)])],
        crs="EPSG:32748",
    ).to_crs("EPSG:4326")

    idn_adapter = IndonesiaSocioAdapter(
        kawasan_hutan_gdf=kh,
        prims_socio_gdf=prims,
        klhk_landcover_gdf=klhk_lc,
        osm_network_gdf=osm,
        worldpop_raster_path=wp_path,
    )
    glob_adapter = GlobalFallbackSocioAdapter(
        country_iso3="IDN", osm_network_gdf=osm, worldpop_raster_path=wp_path
    )

    nat_payload, nat_diag = idn_adapter.build_adapter_payload(
        parcels, unit_id_col="parcel_id", unit_level="parcel"
    )
    glob_payload, glob_diag = glob_adapter.build_adapter_payload(
        parcels, unit_id_col="parcel_id", unit_level="parcel"
    )
    validate_against_schema(nat_payload, socio_schema)
    validate_against_schema(glob_payload, socio_schema)

    assert nat_payload["records"][0]["tenure_conflict_flag"] == "overlap_flagged"
    assert nat_payload["records"][0]["forest_estate_class"] == "HL"
    assert nat_payload["records"][0]["protected_area_overlap_pct"] == 100.0
    assert nat_payload["records"][1]["tenure_conflict_flag"] == "none_detected_in_layer"
    assert glob_payload["records"][0]["protected_area_overlap_pct"] is None

    belt = eng.evaluate_leakage_belt_sensitivity(
        parcels,
        radii_m=[500.0, 1000.0, 3000.0],
        nominal_radius_m=1000.0,
        coverage_extent_gdf=admin,
        kawasan_hutan_gdf=kh,
        prims_socio_gdf=prims,
        klhk_landcover_gdf=klhk_lc,
        osm_network_gdf=osm,
        worldpop_raster_path=wp_path,
    )
    assert len(belt["by_radius"]) == 3
    assert belt["by_radius"][2]["within_data_extent_pct"] < 100.0
    assert belt["nominal_belt"]["receiving_natural_forest_pct"] > 0.0

    maup = eng.run_maup_aggregation_audit(nat_diag, parcels, admin, idn_adapter)
    assert maup["evaluated"] is True
    assert maup["scales"]["intersecting_subdistricts"] == ["Kec Big"]  # normalized whitespace
    assert maup["parcel_vs_subdistrict"]["population_density_km2"]["peak_attenuation_pct"] > 70.0
    assert maup["parcel_vs_subdistrict"]["protected_area_overlap_pct"]["max_hotspot_masking"] > 70.0

    checks, flags = eng.evaluate_socio_stress_tests(
        national_payload=nat_payload,
        national_diag_df=nat_diag,
        global_payload=glob_payload,
        global_diag_df=glob_diag,
        leakage_belt_summary=belt,
        maup_summary=maup,
    )
    by_id = {c["check_id"]: c["status"] for c in checks}
    assert by_id["ST-04-ADAPTER-COVERAGE-GAP"] == "FAIL"
    assert by_id["ST-04-TENURE-CONCESSION-CONFLICT"] == "FAIL"
    assert by_id["ST-04-MAUP-AGGREGATION-BIAS"] == "FAIL"
    assert by_id["ST-04-PREPROJECT-LIVELIHOOD-DISPLACEMENT"] == "FAIL"
    assert by_id["ST-04-CUSTOMARY-FPIC-BLIND-SPOT"] == "WARN"
    assert len(flags) >= 5


def test_run_module_04_sanitizes_invalid_and_pii_named_parcels(tmp_path: Path) -> None:
    """CAR-05 + SG-06 regression: invalid bowtie + null row + 'name' PII column must sanitize cleanly."""
    kh_file = REPO_ROOT / "data" / "socio" / "kawasan_hutan_2025.parquet"
    if not kh_file.exists():
        pytest.skip("Bundled Jambi layers not staged.")

    runner = _load_mod("m04_runner_san", "modules/04_socioeconomic_safeguards/run.py")
    bowtie = Polygon(
        [(103.695, -1.490), (103.705, -1.480), (103.705, -1.490), (103.695, -1.480), (103.695, -1.490)]
    )
    assert not bowtie.is_valid
    dirty = gpd.GeoDataFrame(
        {"name": ["Budi Santoso", "Empty Row"]},
        geometry=[bowtie, None],
        crs="EPSG:4326",
    )
    in_path = tmp_path / "dirty_parcels.parquet"
    dirty.to_parquet(in_path, index=False)

    out_dir = tmp_path / "out"
    env = runner.run_module_04(
        REPO_ROOT / "config" / "project_template.yaml",
        parcels_path=in_path,
        output_dir=out_dir,
    )
    # Null geometry dropped, bowtie repaired, PII farmer name NEVER used as unit_id
    assert env["claim"]["metrics"]["parcel_count"] == 1
    rec = json.loads((out_dir / "socio_adapter_indonesia.json").read_text(encoding="utf-8"))["records"][0]
    assert rec["unit_id"] == "PARCEL-01"
    exported = gpd.read_parquet(out_dir / "parcel_safeguards_summary.parquet")
    assert len(exported) == 1
    assert bool(exported.geometry.iloc[0].is_valid)


def test_live_offline_jambi_module_04_end_to_end(tmp_path: Path) -> None:
    """Offline integration test running Module 04 against real bundled Jambi `data/`."""
    kh_file = REPO_ROOT / "data" / "socio" / "kawasan_hutan_2025.parquet"
    if not kh_file.exists():
        pytest.skip("Bundled Jambi Kawasan Hutan 2025 layer not staged.")

    runner = _load_mod("m04_runner_test", "modules/04_socioeconomic_safeguards/run.py")
    envelope = runner.run_module_04(
        REPO_ROOT / "config" / "project_template.yaml",
        output_dir=tmp_path,
    )
    assert envelope["module_id"] == "04_socioeconomic_safeguards"
    assert envelope["claim"]["compliance_level"] == "forensic_signal"
    assert (tmp_path / "socio_adapter_indonesia.json").exists()
    assert (tmp_path / "socio_adapter_global_fallback.json").exists()
    assert (tmp_path / "parcel_safeguards_summary.parquet").exists()
    assert (tmp_path / "leakage_and_maup_summary.json").exists()
    assert (tmp_path / "twin_track_report.json").exists()

    idn_json = json.loads((tmp_path / "socio_adapter_indonesia.json").read_text(encoding="utf-8"))
    glob_json = json.loads((tmp_path / "socio_adapter_global_fallback.json").read_text(encoding="utf-8"))
    validate_against_schema(idn_json, REPO_ROOT / "config" / "schemas" / "socio_adapter_schema.json")
    validate_against_schema(glob_json, REPO_ROOT / "config" / "schemas" / "socio_adapter_schema.json")
    assert idn_json["data_tier"] == "hybrid_national_global"
    assert len(idn_json["records"]) == 4
    assert all(r["protected_area_overlap_pct"] is None for r in glob_json["records"])

    # Verify area-weighted WorldPop totals are physically realistic (< 250,000 in 10 km ring, never > 370k)
    summary = json.loads((tmp_path / "leakage_and_maup_summary.json").read_text(encoding="utf-8"))
    belt_10km = summary["surrounding_frontier_sensitivity"]["by_radius"][-1]
    assert belt_10km["estimated_population_exposed"] < 250_000.0
    assert belt_10km["population_density_km2"] < 250.0
    assert envelope["claim"]["metrics"]["global_fallback_comparison"]["conflicts_hidden_vs_national"] >= 1
    assert envelope["claim"]["metrics"]["maup_audit_headlines"]["evaluated"] is True
    podes_sum = envelope["claim"]["metrics"].get("podes_2024_aoi_summary", {})
    assert podes_sum.get("available") is True
    assert podes_sum.get("core_aoi_village_count", 0) >= 20
    assert "missing_bps_podes_village_livelihood_and_poverty_data" not in idn_json["coverage_gaps"]
    assert "bps_podes_2024_village_level_only_requires_household_fpic_survey" in idn_json["coverage_gaps"]
    check_ids = {c["check_id"] for c in envelope["stress_test"]["checks"]}
    assert "ST-04-PODES-VILLAGE-SAFEGUARDS" in check_ids
    live = next(c for c in envelope["stress_test"]["checks"] if c["check_id"] == "ST-04-PREPROJECT-LIVELIHOOD-DISPLACEMENT")
    hist = live["observed_value"]["preproject_history_10yr"]
    assert hist["evaluated"] is True and hist["window"] == "2014-2023" and hist["years_covered"] == 10
    assert "heuristic" in live["threshold"]["basis"]


def test_podes_2024_synthetic_village_flags_hutan_adat_and_updates_coverage_gaps(tmp_path: Path) -> None:
    """Verify BPS PODES 2024 village integration flags Hutan Adat / burning / missing maps cleanly."""
    eng = _load_mod("m04_eng_podes", "modules/04_socioeconomic_safeguards/leakage_vmd0054.py")
    parcel = gpd.GeoDataFrame(
        {"parcel_id": ["P-ADAT-01"]},
        geometry=[box(350_000.0, 9_839_000.0, 351_000.0, 9_840_000.0)],
        crs="EPSG:32748",
    ).to_crs("EPSG:4326")
    podes = gpd.GeoDataFrame(
        {
            "iddesa": ["1505030011"],
            "desa_name": ["Londerang"],
            "has_official_village_map": [False],
            "forest_edge_status": ["edge_forest"],
            "forest_tenure_status": ["customary_hutan_adat"],
            "agri_burning_practice": [True],
            "fuelwood_from_forest_estate": [True],
            "flood_occurred_2023_2024": [True],
            "karhutla_occurred_2023_2024": [False],
            "mass_conflict_past_yr": [False],
            "road_4wd_passable_all_year": [False],
            "has_4g_5g_internet": [True],
            "lembaga_adat_count": [1],
            "has_tanah_kas_desa_or_ulayat": [True],
            "has_social_forestry_2023": [False],
            "is_proklim": [False],
            "sktm_poverty_letters_2023": [42],
            "blt_poor_households_2023": [28],
        },
        geometry=[box(349_500.0, 9_838_500.0, 351_500.0, 9_840_500.0)],
        crs="EPSG:32748",
    ).to_crs("EPSG:4326")

    adapter = IndonesiaSocioAdapter(podes_desa_gdf=podes)
    payload, diag = adapter.build_adapter_payload(parcel, unit_id_col="parcel_id", unit_level="parcel")
    assert "missing_bps_podes_village_livelihood_and_poverty_data" not in payload["coverage_gaps"]
    assert "bps_podes_2024_village_level_only_requires_household_fpic_survey" in payload["coverage_gaps"]
    assert diag.iloc[0]["podes_hutan_adat_pct"] == 100.0
    assert diag.iloc[0]["podes_no_official_map_pct"] == 100.0
    assert diag.iloc[0]["podes_agri_burning_pct"] == 100.0
    assert bool(diag.iloc[0]["podes_lembaga_adat_present"]) is True

    glob_adapter = GlobalFallbackSocioAdapter(country_iso3="IDN")
    g_payload, g_diag = glob_adapter.build_adapter_payload(parcel, unit_id_col="parcel_id", unit_level="parcel")
    dummy_belt = {
        "nominal_belt": {
            "radius_m": 5000,
            "belt_area_ha": 1000.0,
            "within_data_extent_pct": 100.0,
            "population_density_km2": 10.0,
            "estimated_population_exposed": 100.0,
            "anthropogenic_frontier_pct": 10.0,
            "ag_plantation_livelihood_pct": 5.0,
            "receiving_natural_forest_pct": 50.0,
            "receiving_peatland_pct": 0.0,
            "belt_leakage_pressure_index": 0.2,
        },
        "sensitivity_spread_pct": {"max_metric_rel_spread_pct": 5.0},
    }
    checks, _ = eng.evaluate_socio_stress_tests(
        national_payload=payload,
        national_diag_df=diag,
        global_payload=g_payload,
        global_diag_df=g_diag,
        leakage_belt_summary=dummy_belt,
        maup_summary={"evaluated": False},
    )
    podes_chk = next(c for c in checks if c["check_id"] == "ST-04-PODES-VILLAGE-SAFEGUARDS")
    assert podes_chk["status"] == "FAIL"
    assert podes_chk["observed_value"]["max_hutan_adat_village_pct"] == 100.0


def test_preproject_history_screen_synthetic_rasters(tmp_path: Path) -> None:
    """M35-18: forest-then-cleared pixels, never-forest pixels and pre-start oil palm are counted per parcel."""
    import geopandas as gpd
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import box

    eng = _load_mod("m04_engine_hist", "modules/04_socioeconomic_safeguards/leakage_vmd0054.py")
    tf = from_origin(100.0, 0.0, 0.001, 0.001)  # 10 x 10 pixels covering (100, -0.01)-(100.01, 0)
    stack = np.ones((10, 10, 10), dtype=np.uint8)  # 10 years, all undisturbed forest
    stack[5:, :, :2] = 3  # columns 0-1 cleared from 2019 onward (20% of the parcel)
    stack[:, :, 9] = 6  # column 9 never forest (10%)
    jrc = tmp_path / "jrc.tif"
    with rasterio.open(jrc, "w", driver="GTiff", height=10, width=10, count=10, dtype="uint8", crs="EPSG:4326", transform=tf, nodata=0) as dst:
        dst.write(stack)
        dst.descriptions = tuple(f"Dec{y}" for y in range(2014, 2024))
    palm = np.zeros((2, 10, 10), dtype=np.uint16)
    palm[0, 0, :5] = 2
    palm[1, 0, :3] = 2018  # 3 px planted before 2024
    palm[1, 0, 3:5] = 2024  # 2 px planted in the start year (not counted)
    op = tmp_path / "palm.tif"
    with rasterio.open(op, "w", driver="GTiff", height=10, width=10, count=2, dtype="uint16", crs="EPSG:4326", transform=tf, nodata=0) as dst:
        dst.write(palm)
        dst.descriptions = ("oil_palm_class", "planting_year")
    parcels = gpd.GeoDataFrame({"pid": ["P1"]}, geometry=[box(100.0, -0.01, 100.01, 0.0)], crs="EPSG:4326")
    out = eng.screen_preproject_landuse_history(
        parcels, parcel_id_col="pid", project_start_year=2024, jrc_tmf_path=jrc, oil_palm_path=op
    )
    row = out.iloc[0]
    assert row["hist_years_covered"] == 10 and row["hist_window"] == "2014-2023"
    assert row["hist_nonforest_any_pct"] == 30.0
    assert row["hist_cleared_in_window_pct"] == 20.0
    assert row["hist_oil_palm_pre_start_pct"] == 3.0
    none = eng.screen_preproject_landuse_history(parcels, parcel_id_col="pid", project_start_year=2024, jrc_tmf_path=None)
    assert none.iloc[0]["hist_years_covered"] == 0 and none.iloc[0]["hist_nonforest_any_pct"] is None
