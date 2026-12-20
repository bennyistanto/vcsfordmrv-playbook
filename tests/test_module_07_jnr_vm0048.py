"""Unit tests for Module 07: avoided unplanned deforestation screening (VM0048 v1.0 / VMD0055 / VT0007 emulation)."""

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


def test_logistic_risk_diagnostic_uses_period_start_covariates() -> None:
    rng = np.random.default_rng(7)
    n = 600
    dist_t1 = rng.uniform(0.0, 5000.0, size=n)
    slope = rng.uniform(0.0, 30.0, size=n)
    true_p = 1.0 / (1.0 + np.exp(-(1.6 - 0.0012 * dist_t1 - 0.08 * slope)))
    forest_t1 = np.ones(n, dtype=bool)
    defor_cal = (rng.random(n) < true_p * 0.35).astype(int)
    forest_t2 = forest_t1 & (defor_cal == 0)
    dist_t2 = np.maximum(dist_t1 - 200.0, 0.0)
    true_p2 = 1.0 / (1.0 + np.exp(-(1.6 - 0.0012 * dist_t2 - 0.08 * slope)))
    defor_val = np.where(forest_t2, (rng.random(n) < true_p2 * 0.35).astype(int), 0)

    stats = jnr.fit_logistic_risk_model(
        X_t1=np.column_stack([dist_t1, slope]),
        X_t2=np.column_stack([dist_t2, slope]),
        feature_names=["dist_nonforest_m", "slope_deg"],
        forest_t1_mask=forest_t1,
        defor_calib=defor_cal,
        forest_t2_mask=forest_t2,
        defor_confirm=defor_val,
    )
    assert stats["model_type"].endswith("not_vt0007")
    assert stats["oos_roc_auc_confirmation"] > 0.70
    assert stats["coefficients"]["dist_nonforest_m"] < 0.0
    # The T2 risk must be computed from T2 covariates, not T1
    assert not np.allclose(stats["risk_probability_t1"], stats["risk_probability_t2"])


def test_vt0007_distance_classes_follow_geometric_series() -> None:
    # VT0007 Eq. 1-2: r = (LLmax / NRT)^(1/29); class 1 at d >= NRT, class 30 for d < NRT * r^28
    nrt, res = 9125.0, 250.0
    d = np.array([10_000.0, nrt, nrt * 0.999, 251.0, 250.0, 0.0])
    cls = jnr.vt0007_distance_classes(d, np.ones(len(d), dtype=bool), nrt, res)
    assert cls[0] == 1 and cls[1] == 1
    assert cls[2] == 2
    assert cls[4] == 30 and cls[5] == 30
    assert np.all(np.diff(cls[1:]) >= 0)
    # Non-forest is class 0
    assert jnr.vt0007_distance_classes(d, np.zeros(len(d), dtype=bool), nrt, res).sum() == 0


def test_vt0007_negligible_risk_threshold_99_5_pct() -> None:
    # 1000 ha of deforestation at 300 m and 1 ha at 5,000 m: the 99.5% threshold sits in the 250-500 m bin
    d = np.array([300.0, 5000.0])
    w = np.array([1000.0, 1.0])
    assert jnr.vt0007_negligible_risk_threshold(d, w, 250.0) == pytest.approx(375.0)
    # 10 ha at 5,000 m pushes the threshold out to the 5,000 m bin midpoint
    w2 = np.array([1000.0, 10.0])
    assert jnr.vt0007_negligible_risk_threshold(d, w2, 250.0) == pytest.approx(5125.0)


def test_vt0007_quantity_adjustment_conserves_and_caps() -> None:
    dens = np.array([5.0, 1.0, 1.0, 1.0])
    cap = np.array([6.0, 6.0, 6.0, 6.0])
    adj, ar = jnr.vt0007_quantity_adjust(dens, cap, 20.0)
    assert ar == pytest.approx(20.0 / 8.0)
    assert adj.max() <= 6.0 + 1e-9
    assert adj.sum() == pytest.approx(20.0, rel=1e-4)


def test_vt0007_medae_by_block() -> None:
    pred = np.array([1.0, 1.0, 0.0, 0.0, 5.0])
    obs = np.array([0.0, 0.0, 0.0, 3.0, 5.0])
    blocks = np.array([0, 0, 1, 1, -1])
    # block 0: |0 - 2| = 2; block 1: |3 - 0| = 3; median = 2.5; block -1 ignored
    assert jnr.median_absolute_error_by_block(pred, obs, blocks) == pytest.approx(2.5)


def test_vmd0055_leakage_belt_rule() -> None:
    # 100 cells, distance 100 m .. 10,000 m, 10 ha forest each = 1,000 ha forest within 10 km
    d = np.linspace(100.0, 10_000.0, 100)
    fh = np.full(100, 10.0)
    # Forest within 10 km (1,000 ha) <= PA extent (2,000 ha): full 10 km kept
    b = jnr.delineate_vmd0055_leakage_belt(dist_to_pa_m=d, forest_ha=fh, pa_area_ha=2000.0)
    assert b["belt_width_m"] == 10_000.0
    # PA extent 500 ha: width reduced until belt forest = 500 ha (50 cells, about 5,000 m)
    b = jnr.delineate_vmd0055_leakage_belt(dist_to_pa_m=d, forest_ha=fh, pa_area_ha=500.0)
    assert b["belt_width_m"] == pytest.approx(5000.0, abs=1.0)
    assert b["belt_forest_ha"] == pytest.approx(500.0)
    # PA extent 50 ha would need < 2 km: stop at the 2 km minimum
    b = jnr.delineate_vmd0055_leakage_belt(dist_to_pa_m=d, forest_ha=fh, pa_area_ha=50.0)
    assert b["belt_width_m"] == 2000.0
    assert "2 km minimum" in b["rule_applied"]


def test_nesting_is_deforestation_only_and_schema_validation() -> None:
    parcels = [
        {"parcel_id": "KALTIM-REDD-01", "dominant_kh_code": "HL", "apl_hp_hpk_share_pct": 0.0,
         "allocated_defor_ad_ha_yr": 8.0, "naive_uniform_ad_ha_yr": 22.0, "naive_vs_allocated_inflation_pct": 175.0,
         "leakage_belt_width_m": 2000.0, "leakage_belt_truncated_by_aoi": True},
        {"parcel_id": "KALTIM-REDD-02", "dominant_kh_code": "HPT", "apl_hp_hpk_share_pct": 85.0,
         "allocated_defor_ad_ha_yr": 42.0, "naive_uniform_ad_ha_yr": 22.0, "naive_vs_allocated_inflation_pct": -47.6,
         "leakage_belt_width_m": 4000.0, "leakage_belt_truncated_by_aoi": False},
    ]
    nesting = jnr.compute_jnr_nesting_reconciliation(
        parcel_records=parcels, aoi_defor_ad_ha_yr=200.0, aoi_degradation_diag_ad_ha_yr=1000.0,
        ef_tco2e_ha=550.0, degradation_ef_tco2e_ha=110.0,
    )
    assert nesting["within_aoi_ad_total"] is True
    assert nesting["nested_share_of_aoi_ad_pct"] == pytest.approx(25.0, abs=0.01)
    # Headline uses the deforestation EF on deforestation AD only; degradation never enters it
    assert nesting["aoi_aud_baseline_tco2e_yr"] == pytest.approx(200.0 * 550.0)
    assert nesting["gross_nested_aud_tco2e_yr"] == pytest.approx(50.0 * 550.0)
    assert nesting["out_of_scope_degradation_diagnostic"]["aoi_degradation_tco2e_yr_not_credited"] == pytest.approx(110_000.0)
    assert "JNR" not in nesting["nesting_route"].split("(")[0]
    # Default basis is a labelled placeholder; a sourced basis changes the label, not the arithmetic
    assert nesting["ef_basis"] == "illustrative_placeholder"
    assert "illustrative placeholders" in nesting["note"]
    sourced = jnr.compute_jnr_nesting_reconciliation(
        parcel_records=parcels, aoi_defor_ad_ha_yr=200.0, ef_tco2e_ha=321.3, degradation_ef_tco2e_ha=169.7,
        ef_basis="ekjer_ermr1_program_average", ef_source_status="EK-JER ER-MR1 Table 4-1 / A4.1",
    )
    assert sourced["defor_ef_tco2e_ha"] == 321.3
    assert sourced["aoi_aud_baseline_tco2e_yr"] == pytest.approx(200.0 * 321.3)
    assert "is sourced (ekjer_ermr1_program_average" in sourced["note"] and "placeholder" not in sourced["note"]
    mixed = jnr.compute_jnr_nesting_reconciliation(
        parcel_records=parcels, aoi_defor_ad_ha_yr=200.0, ef_tco2e_ha=279.2, degradation_ef_tco2e_ha=110.0,
        ef_basis="jambi_erpd_stock_difference_aoi_weighted", ef_source_status="Jambi ER-PD Table A6-6",
        degradation_ef_basis="illustrative_placeholder",
    )
    assert mixed["degradation_ef_basis"] == "illustrative_placeholder"
    assert "degradation diagnostic EF (110 tCO2e/ha) is an illustrative placeholder" in mixed["note"]
    assert "deforestation EF (279.2 tCO2e/ha) is sourced" in mixed["note"]
    assert sourced["ef_source_status"] == "EK-JER ER-MR1 Table 4-1 / A4.1"
    assert "Permenhut No. 6 Tahun 2026" in nesting["note"]
    assert nesting["jurisdictional_and_community_contribution_tco2e_yr"] + nesting["proponent_retained_screening_tco2e_yr"] == pytest.approx(
        nesting["net_screening_after_buffer_and_leakage_tco2e_yr"], abs=0.2
    )

    bench = {
        "benchmark_distance_to_edge": {"fit_medae_ha": 1.0, "prediction_medae_ha": 0.5},
        "alternative_logistic": {"fit_medae_ha": 0.8, "prediction_medae_ha": 0.6},
        "alternative_qualifies_both_tests": False,
        "selected_model": "benchmark_distance_to_edge",
        "coarse_grid_blocks": 12,
    }
    checks, flags = jnr.evaluate_jnr_vm0048_stress_tests(
        model_stats={"oos_roc_auc_confirmation": 0.81, "oos_top20_capture_lift_x": 2.7},
        benchmark=bench,
        parcel_records=parcels,
        nesting_summary=nesting,
        podes_summary={"core_villages_matched": 8, "villages_with_social_forestry": 3, "villages_with_tanah_kas_or_ulayat": 4, "villages_with_karhutla_2023_24": 2},
        cfg={"stress_test": {"max_baseline_inflation_pct": 25.0}},
    )
    assert len(checks) == 6
    by_id = {c["check_id"]: c for c in checks}
    assert by_id["ST-07-OFFICIAL-VT0007-DATA-REQUIRED"]["status"] == "FAIL"
    assert by_id["ST-07-JNR-NESTING-AND-SRN-PPI-GATE"]["status"] == "FAIL"
    # Alternative beats the benchmark on the fit test only, so it does not qualify
    assert by_id["ST-07-RISK-MODEL-VS-VT0007-BENCHMARK"]["status"] == "WARN"
    st4 = by_id["ST-07-PLANNED-VS-UNPLANNED-ELIGIBILITY"]
    assert st4["status"] == "WARN"
    assert "KALTIM-REDD-02" in st4["observed_value"]["parcels_in_hpt_hp_hpk_apl"]

    env = build_twin_track_envelope(
        module_id="07_redd_jnr_vm0048",
        project_id="IDN-KALTIM-JNR-PILOT-03",
        compliance_level="screening_proxy",
        verra_clauses=["VCS-v5-VM0048-v1.0-AUD-only", "VMD0055-v1.2", "VT0007-v1.0-Emulated"],
        claim_summary="Avoided unplanned deforestation screening.",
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
    """Module 07 runs on the Jambi AOI using zero extra datasets and conserves the deforestation-only AD."""
    import importlib

    run_mod = importlib.import_module("modules.07_redd_jnr_vm0048.run")
    res = run_mod.run_module_07(REPO_ROOT / "config" / "projects" / "jambi_jnr_vm0048.yaml", export_web=False)
    assert res["project_id"] == "IDN-JAMBI-JNR-PILOT-01C"
    assert res["selected_allocation_model"] in ("benchmark_distance_to_edge", "alternative_logistic")
    assert res["aoi_defor_ad_ha_yr"] > 100.0
    assert 0.5 < res["oos_roc_auc_confirmation"] < 1.0


def test_vmd0055_v12_annualized_schedule_textbook() -> None:
    """v1.2 Eq. (18) shape: aboveground in year of loss, belowground 1/10 a year, SOC/WP 1/20 a year."""
    s = jnr.vmd0055_v12_annualized_schedule(ad_ha_yr=1.0, ef_tco2e_ha=100.0, belowground_share=0.2,
                                            buffer_pct=0.0, leakage_pct=0.0)
    yrs = [r["baseline_tco2e"] for r in s["years"]]
    assert yrs[0] == pytest.approx(82.0)  # 80 + 1 x 20/10
    assert yrs[9] == pytest.approx(100.0)  # steady state equals the per-year screen
    assert s["cumulative_share_pct"] == pytest.approx(91.0)  # (800 + 2 x 55) / 1000
    s2 = jnr.vmd0055_v12_annualized_schedule(ad_ha_yr=1.0, ef_tco2e_ha=100.0, belowground_share=0.0,
                                             soc_wp_tco2e_ha=20.0, years=20, buffer_pct=0.0, leakage_pct=0.0)
    assert s2["years"][0]["baseline_tco2e"] == pytest.approx(101.0)  # 100 + 20/20
    assert s2["years"][19]["baseline_tco2e"] == pytest.approx(120.0)
