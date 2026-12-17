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


def test_vm0033_restoration_only_budget_unclamped_ch4_and_tas_warning() -> None:
    params = {
        "ipcc_mangrove_soil_seq_tco2_ha_yr": 5.94,
        "ipcc_mangrove_agb_wet_tco2_ha_yr": 16.37,
        "ipcc_mangrove_agb_dry_tco2_ha_yr": 5.46,
        "illustrative_allochthonous_deduction_pct": 25.0,
        "vm0033_saline_ch4_tco2e_ha_yr": 0.308,
        "ipcc_brackish_ch4_tco2e_ha_yr": 5.42,
    }
    budget = bc.compute_vm0033_screening_carbon_budget(
        mangrove_area_ha=800.0,
        restorable_intertidal_ha=150.0,
        bc_params=params,
    )
    # VM0033 v2.1 is restoration-only: existing intact mangroves are baseline stock, never credited!
    assert budget["existing_mangrove_baseline_stock_ha"] == 800.0
    assert "annual_conserved_soil_tco2e_yr" not in budget
    assert budget["autochthonous_soil_seq_tco2_ha_yr"] == pytest.approx(4.46, abs=0.01)
    # Wet saline: 150 * (4.455 + 16.37 - 0.308) = 3,077.55 tCO2e/yr
    assert budget["annual_saline_tco2e_yr"] == pytest.approx(3077.6, abs=0.2)
    assert budget["annual_brackish_tco2e_yr"] < budget["annual_saline_tco2e_yr"]
    assert budget["annual_dry_climate_saline_tco2e_yr"] < budget["annual_saline_tco2e_yr"]

    # Unclamped net GHG test: if CH4 exceeds CO2 removals (e.g., soil-only / zero AGB brackish), result MUST be negative!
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
    assert next(c for c in checks if c["check_id"] == "ST-08-GLOBAL-FALLBACK-CFA-AND-SDVISTA")["status"] == "FAIL"
    assert next(c for c in checks if c["check_id"] == "ST-08-SLR-COASTAL-SQUEEZE-2065")["status"] == "FAIL"
    # +2.29 C coastal warming must trigger WARN on ST-08-CMIP6-40YR-COASTAL-EXTREMES
    assert next(c for c in checks if c["check_id"] == "ST-08-CMIP6-40YR-COASTAL-EXTREMES")["status"] == "WARN"

    env = build_twin_track_envelope(
        module_id="08_blue_carbon_vm0033",
        project_id="KEN-KWALE-BLUECARBON-PILOT-04",
        compliance_level="screening_proxy",
        verra_clauses=[
            "VCS-v5-VM0033-v2.1-Restoration-Only",
            "IPCC-2013-Wetlands-Ch4-Tables-4.2-4.4-4.12-4.14",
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
