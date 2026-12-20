"""Unit tests for Module 08: Coastal Blue Carbon (VM0033 v2.1 + CCB Gold + SD VISta)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from vcsdmrv.schemas import build_twin_track_envelope

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_bc_mod():
    path = REPO_ROOT / "modules" / "08_blue_carbon_vm0033" / "blue_carbon_vm0033.py"
    spec = importlib.util.spec_from_file_location("blue_carbon_vm0033_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bc = _load_bc_mod()


def test_vm0033_eq33_cover_factor() -> None:
    # VM0033 v2.1 Sect. 8.1.4.2.3: zero below 15% cover, full at >= 50%, linear in between
    assert bc.vm0033_eq33_cover_factor(10.0) == 0.0
    assert bc.vm0033_eq33_cover_factor(15.0) == 0.0
    assert bc.vm0033_eq33_cover_factor(32.5) == pytest.approx(0.5)
    assert bc.vm0033_eq33_cover_factor(50.0) == 1.0
    assert bc.vm0033_eq33_cover_factor(90.0) == 1.0


def test_vm0033_restoration_only_budget_unclamped_ch4_and_tas_warning() -> None:
    params = {
        "vm0033_eq33_soc_tc_ha_yr": 1.46,
        "ipcc_t4_12_mangrove_soc_tc_ha_yr": 1.62,
        "cover_trajectory": {"years_to_15pct_cover": 3, "years_to_50pct_cover": 8, "averaging_horizon_years": 20},
        "ipcc_mangrove_agb_wet_tco2_ha_yr": 16.37,
        "ipcc_mangrove_agb_dry_tco2_ha_yr": 5.46,
        "illustrative_allochthonous_deduction_pct": 25.0,
        "vm0033_eq60_saline_ch4_tco2e_ha_yr": 0.308,
        "ipcc_t4_14_brackish_ch4_tco2e_ha_yr": 5.42,
    }
    budget = bc.compute_vm0033_screening_carbon_budget(
        mangrove_area_ha=800.0,
        restorable_intertidal_ha=150.0,
        bc_params=params,
    )
    # Restoration-only: existing intact mangroves are never credited
    assert budget["existing_mangrove_baseline_stock_ha"] == 800.0
    assert "annual_conserved_soil_tco2e_yr" not in budget
    # Eq. 33: 1.46 x 44/12 = 5.353; x 0.75 allochthonous = 4.015 at full cover
    assert budget["vm0033_eq33_soil_full_cover_gross_tco2_ha_yr"] == pytest.approx(5.35, abs=0.01)
    assert budget["autochthonous_soil_full_cover_tco2_ha_yr"] == pytest.approx(4.01, abs=0.01)
    by_year = budget["soil_by_year_tco2_ha_yr"]
    assert [y["soil_tco2_ha_yr"] for y in by_year[:3]] == [0.0, 0.0, 0.0]  # < 15% (and at 15%) cover: zero
    assert by_year[7]["eq33_cover_factor"] == 1.0  # year 8 reaches 50% cover
    # Horizon average: factors 0,0,0,0.2,0.4,0.6,0.8 then 13 x 1.0 over 20 years = 15/20 = 0.75 of full cover
    full = 1.46 * 44 / 12 * 0.75
    assert budget["autochthonous_soil_horizon_avg_tco2_ha_yr"] == pytest.approx(0.75 * full, abs=0.001)
    # M08-02: AGB phased by min(1, cover/50%): covers 5,10,15,22,29,36,43 then 13 x 50% -> (3.2 + 13) / 20 = 0.81
    assert budget["agb_cover_phasing"]["horizon_avg_factor"] == pytest.approx(0.81, abs=0.001)
    assert budget["agb_cover_phasing"]["by_year_factor"][0] == pytest.approx(0.1)
    assert budget["annual_saline_tco2e_yr"] == pytest.approx(150.0 * (0.75 * full + 0.81 * 16.37 - 0.308), abs=0.2)
    assert budget["full_cover_saline_tco2e_yr"] == pytest.approx(150.0 * (full + 16.37 - 0.308), abs=0.2)
    # The IPCC Table 4.12 comparison is larger and flagged as not usable under VM0033 for mangrove SOC
    assert budget["ipcc_t4_12_inventory_comparison"]["annual_saline_tco2e_yr_if_applied_from_year_one"] > budget["annual_saline_tco2e_yr"]
    assert "Eq. 60" in budget["saline_ch4_source"] and "Table 4.14" in budget["brackish_ch4_source"]
    assert budget["annual_brackish_tco2e_yr"] < budget["annual_saline_tco2e_yr"]
    assert budget["annual_dry_climate_saline_tco2e_yr"] < budget["annual_saline_tco2e_yr"]

    # Unclamped net GHG test: if CH4 exceeds CO2 removals (zero AGB, brackish), result MUST be negative
    net_source = bc.compute_vm0033_screening_carbon_budget(
        mangrove_area_ha=0.0,
        restorable_intertidal_ha=100.0,
        bc_params={**params, "ipcc_mangrove_agb_wet_tco2_ha_yr": 0.0},
    )
    assert net_source["annual_brackish_tco2e_yr"] < 0.0

    checks, flags = bc.evaluate_blue_carbon_stress_tests(
        aoi_summary={
            "coastal_squeeze_risk_pct": 48.0,
            "accommodation_space_ha": 420.0,
            "coastal_population_2024": 68000.0,
        },
        budget=budget,
        climate_summary={
            "ssp585_2040_2059_tas_delta_c": 1.45,
            "ssp585_2060_2079_tas_delta_c": 2.29,
            "ssp585_2040_2059_hd35_delta_days": 0.0,
            "ssp585_2060_2079_hd35_delta_days": 0.1,
            "ssp585_horizon_2040_2079_hd35_delta_days": 0.1,
            "ssp585_horizon_2040_2079_cdd_delta_days": -1.6,
        },
        cfg={"blue_carbon_parameters": {"slr_ssp585_2065_m": 0.48}, "stress_test": {"max_coastal_squeeze_risk_pct": 40.0}},
    )
    assert len(checks) == 6
    assert next(c for c in checks if c["check_id"] == "ST-08-NO-SOIL-CORES-OR-SALINITY-LOGS")["status"] == "FAIL"
    gf = next(c for c in checks if c["check_id"] == "ST-08-GLOBAL-FALLBACK-CFA-AND-SDVISTA")
    assert gf["status"] == "FAIL"
    assert "public and community land" in gf["interpretation"] and "29(3)" in gf["interpretation"]
    assert next(c for c in checks if c["check_id"] == "ST-08-SLR-COASTAL-SQUEEZE-2065")["status"] == "FAIL"
    # +2.29 C coastal warming must trigger WARN on ST-08-CMIP6-40YR-COASTAL-EXTREMES
    assert next(c for c in checks if c["check_id"] == "ST-08-CMIP6-40YR-COASTAL-EXTREMES")["status"] == "WARN"

    env = build_twin_track_envelope(
        module_id="08_blue_carbon_vm0033",
        project_id="KEN-KWALE-BLUECARBON-PILOT-04",
        compliance_level="screening_proxy",
        verra_clauses=[
            "VCS-v5-VM0033-v2.1-Restoration-Only",
            "VM0033-v2.1-Sect-8.1.4.2.3-Eq33-Cover-Gated-SOC",
            "CCB-v3.1-Gold-Target-Unverified",
            "SD-VISta-v1.0-Target-Unverified",
        ],
        claim_summary="Kwale / Gazi Bay Blue Carbon restoration-only screening.",
        claim_metrics={"budget": budget},
        assumptions=[budget["note"]],
        stress_checks=checks,
        vvb_priority_flags=flags,
        validate=True,
    )
    assert env["stress_test"]["overall_status"] == "FAIL_NEEDS_MITIGATION"


def test_kenya_isolated_manifest_clean() -> None:
    from vcsdmrv.catalog import verify_manifest

    errors = verify_manifest(REPO_ROOT / "data" / "aois" / "kenya_vm0033_ccb" / "manifest.json", REPO_ROOT)
    assert errors == []


def test_vm0033_gate0_outcomes() -> None:
    common = dict(coast_tolerance_km=5.0, min_coast_distance_km=10.0, land_cover_source="t", coastline_source="t")
    gate, chk, flag = bc.evaluate_vm0033_gate0(mangrove_ha=0.0, aquaculture_pond_ha=0.0, coast_distance_km=35.4, **common)
    assert gate["outcome"] == "NOT_APPLICABLE_ON_MAPPED_EVIDENCE" and chk["status"] == "FAIL" and flag
    gate, chk, flag = bc.evaluate_vm0033_gate0(mangrove_ha=0.0, aquaculture_pond_ha=0.0, coast_distance_km=12.0, **common)
    assert chk["status"] == "WARN" and flag is None  # within tolerance of the rule: inconclusive, not blocked
    gate, chk, _ = bc.evaluate_vm0033_gate0(mangrove_ha=0.0, aquaculture_pond_ha=0.0, coast_distance_km=None, **common)
    assert gate["outcome"] == "INCONCLUSIVE_COAST_DISTANCE_NOT_MEASURED" and chk["status"] == "WARN"
    gate, chk, _ = bc.evaluate_vm0033_gate0(mangrove_ha=0.0, aquaculture_pond_ha=3.2, coast_distance_km=80.0, **common)
    assert gate["outcome"] == "PROCEED_TO_VM0033_SCREENING" and chk["status"] == "PASS"  # ponds = converted mangrove


def test_jambi_gate0_run_blocks_vm0033_offline(tmp_path: Path) -> None:
    import importlib
    import json

    import yaml

    repo = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((repo / "config" / "projects" / "jambi_vm0033_gate.yaml").read_text(encoding="utf-8"))
    cfg["data_mode"]["outputs_dir"] = str(tmp_path / "out")
    cfg_path = tmp_path / "gate.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    m08 = importlib.import_module("modules.08_blue_carbon_vm0033.run")
    res = m08.run_module_08(cfg_path, export_web=False)
    assert res["mode"] == "gate0_only"
    assert res["gate0_outcome"] == "NOT_APPLICABLE_ON_MAPPED_EVIDENCE"
    rep = json.loads(Path(res["report_path"]).read_text(encoding="utf-8"))
    lc = rep["claim"]["metrics"]["landcover_by_class"]
    assert abs(sum(r["share_pct"] for r in lc) - 100.0) < 0.5  # land cover clipped to the AOI covers it
    assert {c["check_id"] for c in rep["stress_test"]["checks"]} == {"ST-08-GATE0-VM0033-APPLICABILITY", "ST-08-GATE0-EVIDENCE-LIMITS"}
    maps = {m["map"]: m for m in rep["claim"]["metrics"]["vm0033_gate0"]["independent_mangrove_maps"]}
    assert set(maps) == {"GMW v4.1.12 2025", "GMW v3 2020 (30 m raster)"}  # bundled GMW v4.1.12 and v3
    assert all(m["mangrove_ha"] == 0.0 and m["nearest_mangrove_km"] > 20.0 for m in maps.values())


def test_vm0033_gate0_independent_maps_open_the_gate_and_are_reported() -> None:
    common = dict(coast_tolerance_km=5.0, min_coast_distance_km=10.0, land_cover_source="t", coastline_source="t")
    # Mangrove in an independent map opens the gate even when the national land cover maps none.
    gate, chk, _ = bc.evaluate_vm0033_gate0(
        mangrove_ha=0.0, aquaculture_pond_ha=0.0, coast_distance_km=35.4,
        independent_maps=[{"map": "GMW v4.1.12 2025", "mangrove_ha": 4.5, "nearest_mangrove_km": 0.0}], **common,
    )
    assert gate["outcome"] == "PROCEED_TO_VM0033_SCREENING" and chk["status"] == "PASS"
    assert gate["independent_mangrove_maps"][0]["mangrove_ha"] == 4.5
    # All maps empty: blocked, and the interpretation names each map and its distance.
    maps = [
        {"map": "GMW v4.1.12 2025", "mangrove_ha": 0.0, "nearest_mangrove_km": 27.01},
        {"map": "GMW v3 2020 (30 m raster)", "mangrove_ha": 0.0, "nearest_mangrove_km": 27.97},
    ]
    gate, chk, flag = bc.evaluate_vm0033_gate0(
        mangrove_ha=0.0, aquaculture_pond_ha=0.0, coast_distance_km=35.4, independent_maps=maps, **common
    )
    assert chk["status"] == "FAIL" and flag
    assert "GMW v4.1.12 2025 0.0 ha (nearest 27.0 km)" in chk["interpretation"]
    assert [m["nearest_mangrove_km"] for m in chk["observed_value"]["independent_mangrove_maps"]] == [27.01, 27.97]
