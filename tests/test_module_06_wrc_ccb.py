"""Unit tests for Multi-AOI ProjectContext, DataCatalog isolation, and Module 06 (WRC + CCB)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, box

from vcsdmrv.catalog import DataCatalog, compute_sha256, verify_manifest
from vcsdmrv.projects import discover_project_configs, load_project_context
from vcsdmrv.schemas import build_twin_track_envelope

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_mod(name: str, filename: str):
    path = REPO_ROOT / "modules" / "06_peatland_wrc_ccb" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hydro = _load_mod("hydrology_wrc_test", "hydrology_wrc.py")
mod06_run = _load_mod("run_wrc_test", "run.py")


def test_multi_aoi_catalog_repo_root_and_manifest_isolation(tmp_path: Path) -> None:
    configs = discover_project_configs(REPO_ROOT)
    names = [p.name for p in configs]
    assert "jambi_vm0047.yaml" in names
    assert "kalteng_wrc_ccb.yaml" in names

    # DP-01: Direct DataCatalog init with repo_root=None on config/catalogs/*.yaml must resolve repo root cleanly
    direct_cat = DataCatalog(REPO_ROOT / "config" / "catalogs" / "kalteng_wrc_ccb.yaml", load_env_file=False)
    assert direct_cat.repo_root == REPO_ROOT.resolve()
    res_peat = direct_cat.resolve("peatland_prims_brgm", resolution_order=["bundled"])
    assert res_peat.source_mode == "bundled"
    assert Path(res_peat.uri).exists()

    # Verify both live repo manifests cleanly pass bidirectional verification
    assert verify_manifest(REPO_ROOT / "data" / "manifest.json", REPO_ROOT) == []
    assert verify_manifest(REPO_ROOT / "data" / "aois" / "kalteng_wrc_ccb" / "manifest.json", REPO_ROOT) == []

    # DP-02: Root manifest forward entry pointing into data/aois/ must be rejected
    nested = tmp_path / "data" / "aois" / "aoi2" / "peatland" / "peat.parquet"
    nested.parent.mkdir(parents=True, exist_ok=True)
    nested.write_bytes(b"nested")
    bad_root_manifest = tmp_path / "data" / "manifest.json"
    bad_root_manifest.write_text(
        json.dumps(
            {
                "size_budget_mb": 35.0,
                "files": [{"path": "data/aois/aoi2/peatland/peat.parquet", "sha256": compute_sha256(nested), "license": "CC BY 4.0"}],
            }
        ),
        encoding="utf-8",
    )
    errs = verify_manifest(bad_root_manifest, tmp_path)
    assert any("ignored/isolated subdirectory" in e for e in errs)


def test_parse_peat_depth_midpoint_cm_including_shallow_lt50() -> None:
    assert hydro.parse_peat_depth_midpoint_cm("<50 cm") == 25.0
    assert hydro.parse_peat_depth_midpoint_cm("<30 cm") == 15.0
    assert hydro.parse_peat_depth_midpoint_cm("50-<100 cm") == 75.0
    assert hydro.parse_peat_depth_midpoint_cm("200-<300 cm") == 250.0
    assert hydro.parse_peat_depth_midpoint_cm("500-<700 cm") == 600.0
    assert hydro.parse_peat_depth_midpoint_cm(">700 cm") == 750.0
    assert hydro.parse_peat_depth_midpoint_cm("", "Sangat Dalam") == 400.0
    assert hydro.parse_peat_depth_midpoint_cm("", "") == 0.0


def test_peat_drift_uses_exact_spatial_symmetric_difference() -> None:
    # CAR-04: PRIMS covers west half (50%) and KLHK covers east half (50%) -> 0% scalar diff, 100% spatial drift!
    parcel = box(114.10, -2.55, 114.14, -2.51)
    prims = gpd.GeoDataFrame(
        {"kelas_gbt": ["500-<700 cm"], "ketebalan": ["Sangat Dalam Sekali"]},
        geometry=[box(114.10, -2.55, 114.12, -2.51)],
        crs="EPSG:4326",
    )
    klhk = gpd.GeoDataFrame(
        {"ket": ["gambut"]},
        geometry=[box(114.12, -2.55, 114.14, -2.51)],
        crs="EPSG:4326",
    )
    res = hydro.compute_peat_depth_and_drift(parcel, prims, klhk)
    assert res["prims_peat_pct"] == pytest.approx(50.0, abs=0.5)
    assert res["klhk_peat_pct"] == pytest.approx(50.0, abs=0.5)
    assert res["peat_union_pct"] == pytest.approx(100.0, abs=0.5)
    assert res["peat_source_drift_pct"] == pytest.approx(100.0, abs=0.5)


def test_exact_peat_canal_kse_intersection_prevents_mineral_overcounting() -> None:
    # CAR-01: West half is peat, east half is mineral. Canal + KSE sit ONLY on east mineral half!
    parcel = box(114.10, -2.54, 114.14, -2.50)
    peat_west = gpd.GeoDataFrame({"kelas_gbt": ["300-<500 cm"]}, geometry=[box(114.10, -2.54, 114.12, -2.50)], crs="EPSG:4326")
    peat_ea = hydro.dissolve_valid(peat_west, "EPSG:6933")

    # Canal & KSE block placed far east inside mineral half (x=114.135, >1.5 km from peat edge at 114.12)
    canals = gpd.GeoDataFrame({"layer_type": ["canal_network"]}, geometry=[LineString([(114.135, -2.54), (114.135, -2.50)])], crs="EPSG:4326")
    infra = gpd.GeoDataFrame(
        {"layer_type": ["rewet_infra_3r", "rewet_infra_3r"], "category": ["R1.2 KSE", "R1.1 SBO"]},
        geometry=[Point(114.135, -2.52), Point(114.11, -2.52)],
        crs="EPSG:4326",
    )
    res = hydro.compute_drainage_and_rewetting_metrics(
        parcel, canals, infra, peat_union_ea=peat_ea, metric_crs="EPSG:32750", equal_area_crs="EPSG:6933"
    )
    # Mineral canal drains parcel (>10%), yet drained_peat_ha & rewetted_screened_ha MUST be 0.0!
    assert res["drained_zone_share_pct"] > 10.0
    assert res["drained_peat_ha"] == 0.0
    assert res["rewetted_screened_ha"] == 0.0
    assert res["sbo_boreholes_count"] == 1



def test_kse_field_status_classifier_handles_prims_typos() -> None:
    import importlib.util as _iu

    spec = _iu.spec_from_file_location("stage_aoi_data_test", REPO_ROOT / "scripts" / "stage_aoi_data.py")
    stage = _iu.module_from_spec(spec)
    spec.loader.exec_module(stage)
    f = stage.classify_kse_field_status
    # Negative SISFO notes override a BAIK condition (as found in the Jambi PRIMS records).
    assert f("BAIK", "Belum ada sekat kanal") == "no_block_found"
    assert f("BAIK", "Belum ada sekt kanal") == "no_block_found"
    assert f("BAIK", "Belumada sekat (kanal PU)") == "no_block_found"
    assert f("BAIK", "Tidak menahan air") == "not_holding_water"
    assert f("BAIK", None) == "checked_good"
    assert f(None, None) == "unchecked"
    assert f(float("nan"), "") == "unchecked"


def test_failed_field_check_kse_excluded_and_planned_blocks_scenario_only() -> None:
    # Whole parcel is peat, drained by a central canal. One mapped KSE failed its field check,
    # one planned block sits on the canal: coverage must stay 0, the scenario must not.
    parcel = box(114.10, -2.54, 114.14, -2.50)
    peat = gpd.GeoDataFrame({"kelas_gbt": ["300-<500 cm"]}, geometry=[parcel], crs="EPSG:4326")
    peat_ea = hydro.dissolve_valid(peat, "EPSG:6933")
    canals = gpd.GeoDataFrame({"layer_type": ["canal_network"]}, geometry=[LineString([(114.12, -2.54), (114.12, -2.50)])], crs="EPSG:4326")
    infra = gpd.GeoDataFrame(
        {
            "layer_type": ["rewet_infra_3r", "planned_canal_block"],
            "category": ["R1.2 KSE", "Sekat Primer"],
            "field_status": ["no_block_found", ""],
        },
        geometry=[Point(114.12, -2.52), Point(114.12, -2.515)],
        crs="EPSG:4326",
    )
    res = hydro.compute_drainage_and_rewetting_metrics(
        parcel, canals, infra, peat_union_ea=peat_ea, metric_crs="EPSG:32750", equal_area_crs="EPSG:6933"
    )
    assert res["drained_peat_ha"] > 0.0
    assert res["kse_mapped_count"] == 1
    assert res["kse_field_failed_count"] == 1
    assert res["kse_canal_blocks_count"] == 0
    assert res["rewetted_screened_ha"] == 0.0
    assert res["planned_canal_blocks_count"] == 1
    assert res["rewetted_with_planned_scenario_ha"] > 0.0

    # Without SISFO attributes (e.g. the Kalteng bundle) field counts are None, not 0.
    res2 = hydro.compute_drainage_and_rewetting_metrics(
        parcel, canals, infra.drop(columns="field_status"), peat_union_ea=peat_ea,
        metric_crs="EPSG:32750", equal_area_crs="EPSG:6933",
    )
    assert res2["kse_field_failed_count"] is None
    assert res2["kse_canal_blocks_count"] == 1
    assert res2["rewetted_screened_ha"] > 0.0

def _kalteng_wrc_params() -> dict:
    import yaml

    cfg = yaml.safe_load((REPO_ROOT / "config" / "projects" / "kalteng_wrc_ccb.yaml").read_text(encoding="utf-8"))
    return dict(cfg["wrc_parameters"])


def test_wrc_ipcc_doc_fire_and_table_2_1_ci() -> None:
    """IPCC Wetlands Supplement Tier 1 screening: DOC Table 2.2 (0.82) vs Table 3.2 (0.51); fire Table 2.6 x 2.7."""
    wrc_params = _kalteng_wrc_params()
    budget = hydro.compute_wrc_screening_carbon_budget(drained_peat_ha=600.0, rewetted_screened_ha=300.0, wrc_params=wrc_params)
    ipcc = budget["ipcc_tier1_screening"]
    # DOC delta = (0.82 - 0.51) x 44/12 = 1.14 tCO2/ha/yr (not 0.92)
    assert ipcc["avoided_doc_tco2_ha_yr"] == pytest.approx(1.14, abs=0.005)
    # CH4: drained 1.41 (ditch 1.27 + land 0.14) vs rewetted 1.53 -> -0.12 tCO2e/ha/yr
    assert ipcc["net_ch4_delta_tco2e_ha_yr"] == pytest.approx(-0.12, abs=0.01)
    # Shrubland 5.3 t C x 44/12 = 19.43; net = 19.43 + 1.14 - 0.12 = 20.45
    assert ipcc["avoided_co2_tco2_ha_yr"] == pytest.approx(19.43, abs=0.01)
    assert ipcc["net_tco2e_per_ha_yr"] == pytest.approx(20.45, abs=0.02)
    assert ipcc["annual_tco2e_yr"] == pytest.approx(20.45 * 300.0, abs=5.0)
    # Credited reduction never exceeds the baseline emission
    assert ipcc["net_tco2e_per_ha_yr"] <= ipcc["baseline_emission_tco2e_ha_yr"]
    # Table 2.1 shrubland 95% CI (-0.7 to 9.5 t C) replaces the arbitrary +/-50%; lower bound is negative
    lo, hi = ipcc["table_2_1_co2_95ci_net_tco2e_ha_yr"]
    assert lo == pytest.approx(-0.7 * 44 / 12 + 1.14 - 0.12, abs=0.02)
    assert hi == pytest.approx(9.5 * 44 / 12 + 1.14 - 0.12, abs=0.02)
    # Cropland is 14 t C (51.33 tCO2), not grassland; plantations listed separately
    sens = ipcc["land_cover_ef_sensitivity"]
    assert sens["cropland"]["drained_co2_tco2_ha_yr"] == pytest.approx(51.33, abs=0.01)
    assert sens["grassland"]["drained_co2_tco2_ha_yr"] == pytest.approx(35.2, abs=0.01)
    assert {"oil_palm_plantation", "acacia_plantation"} <= set(sens)

    # Fire: 353 t d.m./ha x (464 g CO2-C x 44/12 + 21 g CH4 x 28) / 1000 = 808.1 tCO2e/ha
    fire = budget["fire_reversal_payback"]
    expected = 353.0 * (0.464 * 44 / 12 + 0.021 * 28)
    assert fire["single_fire_tco2e_per_ha"] == pytest.approx(expected, abs=0.1)
    assert fire["single_fire_tco2e_per_ha_ci95"][0] == pytest.approx(170.0 * expected / 353.0, abs=0.1)
    assert fire["years_of_ipcc_primary_wiped_out"] == pytest.approx(expected / 20.45, abs=0.1)


def test_hooijer_domain_gate_and_cap() -> None:
    """Hooijer et al. 2010 (agricultural sites, WTD > 0.3 m) must not be applied to shrubland, nor extrapolated."""
    wrc_params = _kalteng_wrc_params()
    shrub = hydro.compute_wrc_screening_carbon_budget(drained_peat_ha=600.0, rewetted_screened_ha=300.0, wrc_params=wrc_params)
    assert shrub["hooijer_domain"]["applicable"] is False
    assert shrub["hooijer_scenarios"]["lift_20cm"]["net_tco2e_per_ha_yr"] is None
    assert shrub["hooijer_vs_ipcc_divergence_pct"] is None

    palm = hydro.compute_wrc_screening_carbon_budget(
        drained_peat_ha=600.0, rewetted_screened_ha=300.0,
        wrc_params={**wrc_params, "baseline_land_use_class": "oil_palm_plantation", "hooijer_assumed_baseline_wtd_m": 0.6},
    )
    assert palm["hooijer_domain"]["applicable"] is True
    sc = palm["hooijer_scenarios"]
    # Lift limited to baseline WTD - 0.30 m (the shallowest fitted depth): 0.35 and 0.50 m lifts both cap at 0.30 m
    assert sc["lift_20cm"]["co2_only_tco2_per_ha_yr"] == pytest.approx(91.0 * 0.20)
    assert sc["lift_35cm"]["effective_lift_within_fitted_domain_m"] == pytest.approx(0.30)
    assert sc["lift_50cm"]["co2_only_tco2_per_ha_yr"] == pytest.approx(91.0 * 0.30)
    # Partial Hooijer lift must not exceed the CO2-only rate (no full ditch-CH4 credit)
    assert sc["lift_20cm"]["net_tco2e_per_ha_yr"] <= 91.0 * 0.20


def test_wrc_2060_2079_cmip6_fail_trigger() -> None:
    wrc_params = _kalteng_wrc_params()
    budget = hydro.compute_wrc_screening_carbon_budget(drained_peat_ha=600.0, rewetted_screened_ha=300.0, wrc_params=wrc_params)
    # CAR-05: 2060-2079 hd35 (+65.35 d) must trigger FAIL on ST-06-CMIP6-40YR-PEAT-DRYING
    checks, flags = hydro.evaluate_wrc_ccb_stress_tests(
        parcel_records=[
            {
                "parcel_id": "KALTENG-WRC-01",
                "statutory_protected_kh_pct": 90.0,
                "deep_peat_gt300cm_pct": 75.0,
                "drained_peat_share_pct": 40.0,
                "unblocked_drained_share_pct": 75.0,
                "burnscar_2015_2019_pct": 12.0,
            }
        ],
        aoi_summary={
            "aoi_area_ha": 54000.0,
            "gwl_stations_total": 7,
            "aoi_deep_peat_gt300cm_pct": 45.0,
            "kse_canal_blocks_total": 128,
            "sbo_boreholes_total": 1025,
            "unblocked_drained_share_pct": 75.0,
            "dmpg_villages_total": 7,
            "baseline_land_use_class": "shrubland",
            "hooijer_applicable": False,
            "fire_single_event_tco2e_per_ha": 808.1,
            "fire_single_event_tco2e_per_ha_ci95": [389.2, 1227.1],
            "fire_payback_years_hooijer": None,
            "fire_payback_years_ipcc_primary": 39.5,
            "fire_payback_years_ipcc_primary_ci95": [19.0, 60.0],
            "ipcc_table_2_1_co2_95ci_annual_tco2e_yr": [-465.0, 10755.0],
            "hooijer_vs_ipcc_divergence_pct": None,
        },
        climate_summary={
            "peak_el_nino_burned_ha": 4200.0,
            "ssp585_2040_2059_cdd_delta_days": 4.35,
            "ssp585_2060_2079_cdd_delta_days": 5.95,
            "ssp585_horizon_2040_2079_cdd_delta_days": 5.95,
            "ssp585_2040_2059_hd35_delta_days": 24.1,
            "ssp585_2060_2079_hd35_delta_days": 65.35,
            "ssp585_horizon_2040_2079_hd35_delta_days": 65.35,
            "ssp585_2060_2079_hd35_p10_p90_days": [25.0, 110.0],
        },
        podes_summary={
            "core_villages_matched": 7,
            "villages_with_karhutla_2023_24": 6,
            "villages_with_flood_2023_24": 1,
            "villages_with_agri_burning": 0,
        },
        cfg={"wrc_parameters": wrc_params, "stress_test": {}},
    )
    cmip_chk = next(c for c in checks if c["check_id"] == "ST-06-CMIP6-40YR-PEAT-DRYING")
    assert cmip_chk["status"] == "FAIL"
    ch4_chk = next(c for c in checks if c["check_id"] == "ST-06-CH4-AND-MODEL-UNCERTAINTY")
    assert ch4_chk["status"] == "WARN"  # Table 2.1 CI lower bound <= 0 and Hooijer not applicable

    env = build_twin_track_envelope(
        module_id="06_peatland_wrc_ccb",
        project_id="IDN-KALTENG-WRC-PILOT-02",
        compliance_level="screening_proxy",
        verra_clauses=["VCS-v5-WRC-Eligibility", "VM0007-v1.8-VMD0042-v1.1-BL-PEAT", "VM0007-v1.8-VMD0046-v1.1-M-PEAT"],
        claim_summary="Verified screening budget.",
        claim_metrics={"rewetted_screened_ha": 300.0},
        assumptions=[budget["note"]],
        stress_checks=checks,
        vvb_priority_flags=flags,
        validate=True,
    )
    assert env["stress_test"]["overall_status"] == "FAIL_NEEDS_MITIGATION"


def test_run_py_linear_power_sar_gem15_scaling_and_non_peat_grid_gate(tmp_path: Path) -> None:
    # CAR-06 & CAR-03: Synthetic Sentinel-1 & GEM-15 GeoTIFFs + Non_Peat_Mineral grid gating
    transform = from_origin(114.10, -2.50, 0.005, 0.005)
    parcel = box(114.10, -2.52, 114.12, -2.50)

    # 1. Synthetic Sentinel-1 (4 bands, int16 db100): half -10 dB (-1000), half -20 dB (-2000)
    # Naive dB mean = -15.0 dB; TRUE linear-power mean = 10*log10((0.1 + 0.01)/2) = -12.60 dB!
    s1_path = tmp_path / "sentinel1_test.tif"
    s1_arr = np.full((4, 4, 4), -1000, dtype=np.int16)
    s1_arr[:, :, 2:] = -2000
    with rasterio.open(
        s1_path, "w", driver="GTiff", height=4, width=4, count=4, dtype="int16",
        crs="EPSG:4326", transform=transform, nodata=-9999
    ) as dst:
        dst.write(s1_arr)

    s1_stats = mod06_run._safe_zonal_raster_stats(s1_path, parcel, metric_crs="EPSG:32750")
    expected_lin = round(10.0 * math.log10(0.5 * (10 ** -1.0 + 10 ** -2.0)), 2)
    assert s1_stats["s1_vh_db_2024"] == pytest.approx(expected_lin, abs=0.02)
    assert s1_stats["s1_vh_db_2024"] > -13.0  # Proves NOT naive -15.0 dB!

    # 2. Synthetic GEM-15 (3 bands, decimeters int16 with -9999 void in band 3)
    gem_path = tmp_path / "gem15_test.tif"
    gem_arr = np.full((3, 4, 4), 100, dtype=np.int16)  # 10.0 m
    gem_arr[2, :, :] = 50  # 5.0 m nDSM
    gem_arr[2, 0, 0] = -9999  # void pixel must be masked out
    with rasterio.open(
        gem_path, "w", driver="GTiff", height=4, width=4, count=3, dtype="int16",
        crs="EPSG:4326", transform=transform, nodata=-9999
    ) as dst:
        dst.write(gem_arr)

    gem_stats = mod06_run._safe_zonal_raster_stats(gem_path, parcel, metric_crs="EPSG:32750")
    assert gem_stats["gem15_elev_mean_m"] == pytest.approx(10.0, abs=0.01)
    assert gem_stats["gem15_ndsm_mean_m"] == pytest.approx(5.0, abs=0.01)

    # 3. CAR-03: Grid cells outside peat union MUST be labeled Non_Peat_Mineral even right on top of a canal
    empty_peat = gpd.GeoDataFrame({"kelas_gbt": []}, geometry=[], crs="EPSG:4326")
    canal_gdf = gpd.GeoDataFrame({"layer_type": ["canal_network"]}, geometry=[LineString([(114.10, -2.51), (114.12, -2.51)])], crs="EPSG:4326")
    empty_infra = gpd.GeoDataFrame({"layer_type": [], "category": []}, geometry=[], crs="EPSG:4326")
    empty_kh = gpd.GeoDataFrame({"kh_code": [], "is_statutory_protected": []}, geometry=[], crs="EPSG:4326")
    empty_bs = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    parcels_gdf = gpd.GeoDataFrame({"parcel_id": ["P1"]}, geometry=[parcel], crs="EPSG:4326")

    grid_gdf, _ = mod06_run._build_wrc_250m_grid(
        bbox_wgs84=(114.10, -2.52, 114.12, -2.50),
        metric_crs="EPSG:32750",
        prims_peat=empty_peat,
        klhk_peat=empty_peat,
        canals=canal_gdf,
        infra=empty_infra,
        kh=empty_kh,
        burnscars=empty_bs,
        parcels=parcels_gdf,
        gem15_path=gem_path,  # EPSG:4326 raster sampled by EPSG:32750 grid -> tests CRS-safe transform!
        hls_path=None,
        s1_path=s1_path,
        cell_size_m=500.0,
    )
    assert not grid_gdf.empty
    assert set(grid_gdf["wrc_zone_status"].unique()) == {"Non_Peat_Mineral"}
    assert grid_gdf["elev_m"].notna().all()
    assert grid_gdf["elev_m"].mean() == pytest.approx(10.0, abs=0.01)


def test_module_06_jambi_flagship_config_and_strata_transferability() -> None:
    """Prove Module 06 config & exact peat-drainage screening transfer cleanly onto Jambi's bundled data/."""
    from vcsdmrv.projects import load_project_context

    ctx = load_project_context(REPO_ROOT / "config" / "projects" / "jambi_wrc_ccb.yaml", repo_root=REPO_ROOT)
    assert ctx.project_id == "IDN-JAMBI-WRC-PILOT-01B"
    assert ctx.local_metric_crs == "EPSG:32748"
    strata = mod06_run._build_wrc_strata(ctx.raw_config, ctx.bbox_wgs84, ctx.aoi_id)
    assert list(strata["parcel_id"]) == ["JAMBI-WRC-01", "JAMBI-WRC-02", "JAMBI-WRC-03", "JAMBI-WRC-04"]

    cat = ctx.load_catalog(load_env_file=False)
    prims = gpd.read_parquet(cat.resolve("peatland_prims_brgm", resolution_order=["bundled"]).uri)
    klhk = gpd.read_parquet(cat.resolve("peatland_klhk_khg", resolution_order=["bundled"]).uri)
    peat_res = hydro.compute_peat_depth_and_drift(box(*ctx.bbox_wgs84), prims, klhk, equal_area_crs=ctx.equal_area_crs)
    assert 50.0 < peat_res["peat_union_pct"] < 65.0
    assert peat_res["weighted_mean_depth_cm"] > 150.0


def test_baseline_mix_from_klhk_landcover_and_frac_ditch() -> None:
    """M06-06: the baseline is the area-weighted IPCC mix of mapped land cover; wet classes avoid nothing."""
    wrc_params = {**_kalteng_wrc_params(), "hooijer_assumed_baseline_wtd_m": 0.6}
    lc = {"Semak/Belukar Rawa": 150.0, "Pertanian Lahan Kering": 90.0, "Tubuh Air": 60.0}
    b = hydro.compute_wrc_screening_carbon_budget(
        drained_peat_ha=600.0, rewetted_screened_ha=300.0, wrc_params=wrc_params, rewetted_ha_by_landcover=lc
    )
    ipcc = b["ipcc_tier1_screening"]
    sens = ipcc["land_cover_ef_sensitivity"]
    expected = 0.5 * sens["shrubland"]["net_tco2e_per_ha_yr"] + 0.3 * sens["cropland"]["net_tco2e_per_ha_yr"]
    assert ipcc["net_tco2e_per_ha_yr"] == pytest.approx(expected, abs=0.02)
    assert b["baseline_class_mix_pct"] == {"shrubland": 50.0, "cropland": 30.0, hydro.NO_IPCC_CLASS: 20.0}
    assert b["baseline_land_use_class"] == "shrubland"  # dominant class
    # Hooijer applies only to the 30% cropland share, but not as the dominant class here
    assert b["hooijer_domain"]["rewetted_share_in_fitted_domain_pct"] == pytest.approx(30.0)
    assert b["hooijer_domain"]["applicable"] is False
    crop_led = hydro.compute_wrc_screening_carbon_budget(
        drained_peat_ha=600.0, rewetted_screened_ha=300.0, wrc_params=wrc_params,
        rewetted_ha_by_landcover={"Pertanian Lahan Kering": 200.0, "Semak/Belukar Rawa": 100.0},
    )
    assert crop_led["hooijer_domain"]["applicable"] is True
    assert crop_led["hooijer_scenarios"]["lift_20cm"]["applied_to_ha"] == pytest.approx(200.0)
    # Frac_ditch: land-surface CH4 0.14 applies to (1 - 0.02) of the area
    assert ipcc["drained_ch4_total_tco2e_ha_yr"] == pytest.approx(1.27 + 0.14 * 0.98, abs=0.005)
    # No land cover -> configured class for the whole area, as before
    plain = hydro.compute_wrc_screening_carbon_budget(drained_peat_ha=600.0, rewetted_screened_ha=300.0, wrc_params=wrc_params)
    assert plain["baseline_class_mix_pct"] == {"shrubland": 100.0}


def test_vm0007_v1_8_rwe_applicability_screen() -> None:
    """SC-16: forest on the rewetted peat and active land use each need evidence; burning is not screenable."""
    scr = hydro.screen_vm0007_v1_8_rwe_applicability({"Hutan Rawa Sekunder": 10.0, "Perkebunan": 30.0, "Semak/Belukar Rawa": 60.0})
    assert scr["evaluated"] is True
    assert scr["forest_cover_pct"] == 10.0 and scr["active_land_use_pct"] == 30.0
    assert [c["status"] for c in scr["conditions"]] == ["needs_evidence", "needs_evidence", "not_screened"]
    clean = hydro.screen_vm0007_v1_8_rwe_applicability({"Semak/Belukar Rawa": 50.0})
    assert [c["status"] for c in clean["conditions"]][:2] == ["consistent_with_map", "consistent_with_map"]
    assert hydro.screen_vm0007_v1_8_rwe_applicability(None)["evaluated"] is False
