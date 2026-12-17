"""Unit tests for Module 07: Jurisdictional & Nested REDD+ (VM0048 / VMD0055 / VT0007 / JNR)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from vcsdmrv.schemas import build_twin_track_envelope

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_jnr_mod():
    path = REPO_ROOT / "modules" / "07_redd_jnr_vm0048" / "jnr_risk_allocation.py"
    spec = importlib.util.spec_from_file_location("jnr_risk_allocation_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


jnr = _load_jnr_mod()


def test_shadow_vt0007_calibration_oos_auc_and_mass_conservation() -> None:
    rng = np.random.default_rng(7)
    n = 600
    # Synthetic distance to forest edge (m) and slope (deg): closer to edge + flatter -> higher deforestation
    dist_edge = rng.uniform(0.0, 5000.0, size=n)
    slope = rng.uniform(0.0, 30.0, size=n)
    X = np.column_stack([dist_edge, slope])

    true_logit = 1.6 - 0.0012 * dist_edge - 0.08 * slope
    true_p = 1.0 / (1.0 + np.exp(-true_logit))

    forest_2014 = np.ones(n, dtype=bool)
    defor_cal = (rng.random(n) < true_p * 0.35).astype(int)
    forest_2019 = forest_2014 & (defor_cal == 0)
    defor_val = np.where(forest_2019, (rng.random(n) < true_p * 0.35).astype(int), 0)

    stats = jnr.fit_shadow_vt0007_risk_model(
        X_features=X,
        feature_names=["dist_edge_m", "slope_deg"],
        forest_2014_mask=forest_2014,
        defor_calib_2014_2019=defor_cal,
        forest_2019_mask=forest_2019,
        defor_val_2020_2023=defor_val,
    )
    assert stats["oos_roc_auc_2020_2023"] > 0.72
    assert stats["oos_top20_capture_lift_x"] > 1.5
    assert stats["coefficients"]["dist_edge_m"] < 0.0  # closer to edge = higher risk

    # Allocation must conserve jurisdictional AD exactly
    f23 = forest_2019 & (defor_val == 0)
    alloc = jnr.allocate_vt0007_activity_data(
        cell_area_ha=np.full(n, 6.25),
        forest_2023_mask=f23,
        risk_probability=stats["risk_probability"],
        jurisdictional_annual_ad_ha_yr=250.0,
    )
    assert alloc["allocation_conservation_err_ha"] < 1e-6
    assert np.sum(alloc["vt0007_allocated_ad_ha_yr"]) == pytest.approx(250.0, abs=1e-5)
    assert np.sum(alloc["uniform_naive_ad_ha_yr"]) == pytest.approx(250.0, abs=1e-5)


def test_jnr_nesting_reconciliation_and_schema_validation() -> None:
    parcels = [
        {
            "parcel_id": "KALTIM-REDD-01",
            "dominant_kh_code": "HL",
            "apl_hp_hpk_share_pct": 0.0,
            "vt0007_allocated_ad_ha_yr": 8.0,
            "naive_uniform_ad_ha_yr": 22.0,
            "naive_vs_vt0007_inflation_pct": 175.0,
        },
        {
            "parcel_id": "KALTIM-REDD-02",
            "dominant_kh_code": "HPT",
            "apl_hp_hpk_share_pct": 85.0,
            "vt0007_allocated_ad_ha_yr": 42.0,
            "naive_uniform_ad_ha_yr": 22.0,
            "naive_vs_vt0007_inflation_pct": -47.6,
        },
    ]
    nesting = jnr.compute_jnr_nesting_reconciliation(
        parcel_records=parcels,
        jurisdictional_ad_ha_yr=200.0,
        pure_defor_ad_ha_yr=20.0,
        ef_tco2e_ha=550.0,
        degradation_ef_tco2e_ha=110.0,
        jnr_buffer_pct=20.0,
        leakage_pct=15.0,
        provincial_contribution_pct=20.0,
    )
    assert nesting["within_jurisdictional_frel_cap"] is True
    assert nesting["jnr_scenario"] == "JNR_v4.1_Scenario_2"
    assert nesting["proponent_governance_model"] == "PBPH_Concession_Company_Nested_Under_Provincial_ERP"
    assert nesting["nested_share_of_aoi_frel_pct"] == pytest.approx(25.0, abs=0.01)
    # 10% clear-cut (550) + 90% degradation (110) = 154.0 tCO2e/ha blended EF (never 550 on degradation!)
    assert nesting["blended_disturbance_ef_tco2e_ha"] == pytest.approx(154.0, abs=0.1)
    assert nesting["illustrative_leakage_assumption_pct"] == 15.0
    assert nesting["provincial_and_community_contribution_tco2e_yr"] + nesting["company_pbph_retained_screening_tco2e_yr"] == pytest.approx(
        nesting["net_screening_after_buffer_and_leakage_tco2e_yr"], abs=0.2
    )

    checks, flags = jnr.evaluate_jnr_vm0048_stress_tests(
        model_stats={
            "train_defor_cells_2014_2019": 120,
            "insample_roc_auc_2014_2019": 0.84,
            "oos_roc_auc_2020_2023": 0.81,
            "oos_top20_capture_pct": 54.0,
            "oos_top20_capture_lift_x": 2.7,
        },
        parcel_records=parcels,
        nesting_summary=nesting,
        podes_summary={"core_villages_matched": 8, "villages_with_social_forestry": 3, "villages_with_tanah_kas_or_ulayat": 4, "villages_with_karhutla_2023_24": 2},
        cfg={"stress_test": {"min_oos_roc_auc": 0.70, "max_baseline_inflation_pct": 25.0}},
    )
    assert len(checks) == 6
    assert next(c for c in checks if c["check_id"] == "ST-07-OFFICIAL-VT0007-DATA-REQUIRED")["status"] == "FAIL"
    assert next(c for c in checks if c["check_id"] == "ST-07-JNR-NESTING-AND-SRN-PPI-GATE")["status"] == "FAIL"
    assert next(c for c in checks if c["check_id"] == "ST-07-OUT-OF-SAMPLE-RISK-SKILL")["status"] == "PASS"
    # HPT production forest parcel must be flagged under planned-vs-unplanned scrutiny
    st4 = next(c for c in checks if c["check_id"] == "ST-07-PLANNED-VS-UNPLANNED-ELIGIBILITY")
    assert st4["status"] == "WARN"
    assert "KALTIM-REDD-02" in st4["observed_value"]["parcels_in_hpt_hp_hpk_apl"]

    env = build_twin_track_envelope(
        module_id="07_redd_jnr_vm0048",
        project_id="IDN-KALTIM-JNR-PILOT-03",
        compliance_level="screening_proxy",
        verra_clauses=["VCS-v5-VM0048", "VMD0055-v1.1", "VT0007-Shadow", "JNR-v4.1-Scenario-2", "Indonesia-Perpres110-2025-SRN-PPI"],
        claim_summary="Shadow VT0007 risk allocation & JNR Scenario 2 screening.",
        claim_metrics={"nesting": nesting},
        assumptions=[nesting["note"]],
        stress_checks=checks,
        vvb_priority_flags=flags,
        validate=True,
    )
    assert env["stress_test"]["overall_status"] == "FAIL_NEEDS_MITIGATION"


def test_kaltim_isolated_manifest_clean() -> None:
    from vcsdmrv.catalog import verify_manifest

    errors = verify_manifest(REPO_ROOT / "data" / "aois" / "kaltim_jnr_vm0048" / "manifest.json", REPO_ROOT)
    assert errors == []


def test_module_07_cross_aoi_transferability_on_jambi_flagship() -> None:
    """Prove Module 07 runs cleanly on Jambi BioCF-ISFL using zero extra datasets."""
    from modules import __path__ as _  # noqa: F401
    import importlib

    run_mod = importlib.import_module("modules.07_redd_jnr_vm0048.run")
    res = run_mod.run_module_07(REPO_ROOT / "config" / "projects" / "jambi_jnr_vm0048.yaml", export_web=False)
    assert res["project_id"] == "IDN-JAMBI-JNR-PILOT-01C"
    assert res["oos_roc_auc_2020_2023"] >= 0.70
    assert res["jurisdictional_annual_ad_ha_yr"] > 100.0
