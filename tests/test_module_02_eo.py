"""Unit and integration tests for Module 02: EO fusion, VM0047 v1.1 matching/benchmark/uncertainty, Olofsson (2014)."""

from __future__ import annotations

import importlib.util
import itertools
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, box

REPO_ROOT = Path(__file__).resolve().parents[1]
M02_DIR = REPO_ROOT / "modules" / "02_eo_biophysical"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, M02_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_hls_indices_sar_linear_power_sensor_modes_and_aspect() -> None:
    eo = _load("m02_eo_fusion", "eo_fusion.py")

    # Optical indices
    blue = np.array([[0.03]], dtype=np.float32)
    red = np.array([[0.04]], dtype=np.float32)
    nir = np.array([[0.40]], dtype=np.float32)
    swir1 = np.array([[0.15]], dtype=np.float32)
    swir2 = np.array([[0.08]], dtype=np.float32)
    idx = eo.compute_hls_indices(blue, red, nir, swir1, swir2)
    assert np.isclose(idx["ndvi"][0, 0], (0.40 - 0.04) / (0.40 + 0.04), atol=1e-4)
    assert 0.4 < idx["evi"][0, 0] < 1.0
    assert idx["nbr"][0, 0] > 0.6

    # SAR linear power & bounded RVI [0, 1]
    vv_db = np.array([[-10.0, -10.0]], dtype=np.float32)
    vh_db = np.array([[-13.0103, -20.0]], dtype=np.float32)
    sar = eo.compute_sar_linear_metrics(vv_db, vh_db)
    assert np.isclose(sar["vv_lin"][0, 0], 0.1, atol=1e-4)
    assert np.isclose(sar["vh_lin"][0, 0], 0.05, atol=1e-4)
    assert np.isclose(sar["rvi"][0, 0], 1.0, atol=1e-4)  # Bounded [0, 1]
    assert np.isclose(sar["rvi"][0, 1], 4.0 * 0.01 / 0.11, atol=1e-3)
    assert np.isclose(sar["vh_vv_ratio"][0, 0], 0.5, atol=1e-3)

    # Sensor mode tracking catches single-sensor fallback cleanly
    evi = np.array([[0.5, np.nan, 0.4]], dtype=np.float32)
    rvi = np.array([[0.7, 0.8, np.nan]], dtype=np.float32)
    si, mode = eo.compute_fused_stocking_index(evi, rvi)
    assert list(mode[0]) == [eo.SENSOR_BOTH, eo.SENSOR_ONLY_SAR, eo.SENSOR_ONLY_OPT]
    assert np.isclose(si[0, 0], 0.6)

    # Analytical slope & cardinal aspect + flat terrain -> NaN aspect
    x = np.arange(10, dtype=np.float32) * 30.0
    dtm_west_facing = np.tile(x, (10, 1))  # Elevation rises East -> downslope faces West (270 deg)
    slope_deg, aspect_deg = eo.compute_slope_aspect_from_dtm(dtm_west_facing, 30.0, 30.0)
    assert np.allclose(slope_deg[1:-1, 1:-1], 45.0, atol=1e-3)
    assert np.allclose(aspect_deg[1:-1, 1:-1], 270.0, atol=1e-2)

    flat_dtm = np.full((6, 6), 25.0, dtype=np.float32)
    flat_slope, flat_aspect = eo.compute_slope_aspect_from_dtm(flat_dtm, 30.0, 30.0)
    assert np.allclose(flat_slope, 0.0)
    assert np.all(np.isnan(flat_aspect))


def test_olofsson_2014_section5_worked_example_exact_values_and_json_safety() -> None:
    olof = _load("m02_olofsson", "olofsson_uncertainty.py")

    # Olofsson et al. (2014) RSE 148:42-57, doi:10.1016/j.rse.2014.02.015, Section 5 worked example.
    # Sample counts and published results as transcribed in the 2026-12-19 methods audit
    # (temp/audit/methods-auditor-01-02.md, finding MA-01). Map areas: 200,000 / 150,000 /
    # 3,200,000 / 6,450,000 pixels x 0.09 ha.
    cm = [
        [66, 0, 5, 4],
        [0, 55, 8, 12],
        [1, 0, 153, 11],
        [2, 1, 9, 313],
    ]
    map_areas_ha = [18000.0, 13500.0, 288000.0, 580500.0]
    classes = ["Deforestation", "Forest gain", "Stable forest", "Stable non-forest"]

    res = olof.compute_olofsson_2014(cm, map_areas_ha, classes, confidence_level=0.95)
    published_area_ha = {
        "Deforestation": (21158.0, 6158.0),
        "Forest gain": (11686.0, 3756.0),
        "Stable forest": (285770.0, 15510.0),
        "Stable non-forest": (581386.0, 16282.0),
    }
    for cls, (area, ci95) in published_area_ha.items():
        assert abs(res.adjusted_areas_ha[cls] - area) <= 1.0, cls
        assert abs(res.area_ci_halfwidth_ha[cls] - ci95) <= 1.0, cls
    published_ua = {"Deforestation": 0.88, "Forest gain": 0.73, "Stable forest": 0.93, "Stable non-forest": 0.96}
    published_pa = {"Deforestation": 0.75, "Forest gain": 0.85, "Stable forest": 0.93, "Stable non-forest": 0.96}
    for cls in classes:
        assert round(res.users_accuracy[cls], 2) == published_ua[cls], cls
        assert round(res.producers_accuracy[cls], 2) == published_pa[cls], cls
    # Published overall accuracy 0.95 +/- 0.02 (95% CI)
    assert round(res.overall_accuracy, 2) == 0.95
    assert round(1.96 * res.overall_accuracy_se, 2) == 0.02
    assert res.confidence_level == 0.95

    # Zero-count reference column must return None (strict RFC-8259 JSON, never Infinity!)
    res_zero = olof.compute_olofsson_2014([[10, 0], [5, 0]], [100.0, 200.0], ["A", "B"])
    assert res_zero.area_rel_uncertainty_pct["B"] is None
    assert res_zero.naive_vs_adjusted_bias_pct["B"] is None
    json.dumps(res_zero.area_rel_uncertainty_pct, allow_nan=False)

    # Validity check fails on synthetic demo and passes on adequate independent sample
    assert olof.evaluate_olofsson_validity_stress_test(res)["status"] == "PASS"
    res_synth = olof.compute_olofsson_2014(
        cm, map_areas_ha, classes, reference_source_type="unverified_synthetic_demo"
    )
    assert olof.evaluate_olofsson_validity_stress_test(res_synth)["status"] == "FAIL"

    with pytest.raises(ValueError, match="n_\\{i.\\} >= 2"):
        olof.compute_olofsson_2014([[1, 0], [0, 10]], [100.0, 200.0], ["A", "B"])


def test_matching_is_optimal_without_replacement_with_eq_a1_weights() -> None:
    m = _load("m02_matching", "matching_benchmark.py")
    rng = np.random.default_rng(11)
    proj = pd.DataFrame({"plot_id": [f"P-{i}" for i in range(3)], "x1": rng.normal(0, 1, 3), "x2": rng.normal(0, 1, 3)})
    ctrl = pd.DataFrame({"plot_id": [f"C-{j}" for j in range(7)], "x1": rng.normal(0, 1, 7), "x2": rng.normal(0, 1, 7)})

    res = m.match_control_plots(proj, ctrl, covariates=["x1", "x2"], k_neighbors=2)
    long_df = res.matched_sets_long_df
    # Without replacement: every control used at most once, every project plot gets exactly k controls.
    assert res.max_control_reuse == 1
    assert not long_df["control_plot_id"].duplicated().any()
    assert long_df.groupby("project_plot_id").size().eq(2).all()

    # Optimal: total distance equals the brute-force minimum over all assignments.
    dist = m._mahalanobis_matrix(proj[["x1", "x2"]].to_numpy(), ctrl[["x1", "x2"]].to_numpy())
    best = min(
        sum(dist[i, perm[2 * i + s]] for i in range(3) for s in range(2))
        for perm in itertools.permutations(range(7), 6)
    )
    assert np.isclose(res.total_mahalanobis_cost, best, atol=1e-3)

    # Eq. (A1): W = exp(-MD) / sum exp(-MD) within each matched set
    for _, grp in long_df.groupby("project_plot_id"):
        md = grp["mahalanobis_dist"].to_numpy()
        assert np.allclose(grp["weight_eq_a1"].to_numpy(), np.exp(-md) / np.exp(-md).sum())

    # Infeasible donor pool (needs k x n_project controls) must raise, not silently reuse.
    with pytest.raises(m.MatchingInfeasibleError, match="infeasible"):
        m.match_control_plots(proj, ctrl, covariates=["x1", "x2"], k_neighbors=3)


def test_weighted_slope_matches_eq_a5_a6_hand_calculation() -> None:
    m = _load("m02_matching", "matching_benchmark.py")
    # t = [0, 0, 1, 1], y = [1, 2, 3, 5], w = [1, 3, 1, 1]:
    # sxy = 8 - 2*15/6 = 3, sxx = 2 - 4/6 = 4/3 -> slope 2.25; intercept 1.75;
    # sum(w r^2) = 2.75, sigma^2 = 2.75/2, SE = sqrt(1.375 / (4/3)) = 1.015505
    fit = m.weighted_slope(np.array([0, 0, 1, 1]), np.array([1, 2, 3, 5]), np.array([1, 3, 1, 1]))
    assert np.isclose(fit["slope"], 2.25)
    assert np.isclose(fit["se"], np.sqrt(1.375 / (4.0 / 3.0)))
    # Scale invariance of the weights (Eq. A3/A4 normalisation must not change slope or SE)
    fit2 = m.weighted_slope(np.array([0, 0, 1, 1]), np.array([1, 2, 3, 5]), np.array([1, 3, 1, 1]) / 80.0)
    assert np.isclose(fit2["slope"], fit["slope"]) and np.isclose(fit2["se"], fit["se"])


def _synthetic_series(rng, n_proj: int, n_ctrl: int, proj_rate: float, ctrl_rate: float, noise: float = 0.01):
    proj = pd.DataFrame({"plot_id": [f"P-{i}" for i in range(n_proj)], "si_2023": rng.normal(0.40, 0.03, n_proj)})
    ctrl = pd.DataFrame({"plot_id": [f"C-{j}" for j in range(n_ctrl)], "si_2023": rng.normal(0.40, 0.03, n_ctrl)})
    for df, rate in ((proj, proj_rate), (ctrl, ctrl_rate)):
        df["si_t1"] = df["si_2023"] + rate * 1 + rng.normal(0, noise, len(df))
        df["si_t2"] = df["si_2023"] + rate * 2 + rng.normal(0, noise, len(df))
    return proj, ctrl


def test_performance_benchmark_pathways_eq_a7_a8() -> None:
    m = _load("m02_matching", "matching_benchmark.py")
    times = {"si_2023": 0.0, "si_t1": 1.0, "si_t2": 2.0}

    # (b) significant difference, control slope significant and positive -> PB = dSI_control / dSI_wp
    proj, ctrl = _synthetic_series(np.random.default_rng(1), 40, 200, proj_rate=0.05, ctrl_rate=0.02, noise=0.005)
    mres = m.match_control_plots(proj, ctrl, covariates=["si_2023"], k_neighbors=3)
    pb = m.compute_performance_benchmark(mres, proj, ctrl, times)
    assert pb["pathway"] == "b_significant_eq_a8" and abs(pb["z"]) >= 1.96
    assert not pb["delta_si_control_set_to_zero_in_eq_a8"]
    assert np.isclose(pb["pb_t"], pb["delta_si_control"] / pb["delta_si_wp"], rtol=1e-4)
    assert 0.3 < pb["pb_t"] < 0.5 and pb["removals_creditable_under_eq32"]
    assert pb["n_rs_t"] == {"si_2023": 40, "si_t1": 40, "si_t2": 40} and pb["status"] == "computed"

    # Negative control slope is floored to 0 in Eq. (A8) -> PB = 0
    proj, ctrl = _synthetic_series(np.random.default_rng(2), 40, 200, proj_rate=0.05, ctrl_rate=-0.02, noise=0.005)
    pb_neg = m.compute_performance_benchmark(m.match_control_plots(proj, ctrl, covariates=["si_2023"]), proj, ctrl, times)
    assert pb_neg["delta_si_control"] < 0 and pb_neg["delta_si_control_set_to_zero_in_eq_a8"]
    assert pb_neg["pb_t"] == 0.0

    # (a) not significantly different -> PB = 1 (no creditable removals under Eq. 32)
    proj, ctrl = _synthetic_series(np.random.default_rng(3), 40, 200, proj_rate=0.02, ctrl_rate=0.02, noise=0.05)
    pb_a = m.compute_performance_benchmark(m.match_control_plots(proj, ctrl, covariates=["si_2023"]), proj, ctrl, times)
    assert abs(pb_a["z"]) < 1.96 and pb_a["pb_t"] == 1.0
    assert pb_a["pathway"] == "a_not_significant_pb_equals_1" and not pb_a["removals_creditable_under_eq32"]

    # A matched set with a missing control SI at t is dropped at that t (Step 5)
    first_ctrl = mres.matched_sets_long_df["control_plot_id"].iloc[0]
    proj_b, ctrl_b = _synthetic_series(np.random.default_rng(1), 40, 200, proj_rate=0.05, ctrl_rate=0.02, noise=0.005)
    ctrl_b.loc[ctrl_b["plot_id"] == first_ctrl, "si_t2"] = np.nan
    pb_gap = m.compute_performance_benchmark(mres, proj_b, ctrl_b, times)
    assert pb_gap["n_rs_t"]["si_t2"] == 39 and pb_gap["n_rs_t"]["si_2023"] == 40

    # Insufficient Table A2 history is reported, not hidden
    a2 = m.assess_table_a2_si_covariates({"si_2023": 0.0, "si_t1": 1.0, "si_t2": 2.0})
    assert not a2["satisfied"] and a2["missing_required_windows"] == ["t-10_to_t-8", "t-8_to_t-1"]
    pb_a2 = m.compute_performance_benchmark(mres, proj_b, ctrl_b, times, table_a2=a2)
    assert pb_a2["status"] == "insufficient_data"
    assert m.evaluate_performance_benchmark_check(pb_a2)["status"] == "FAIL"


def test_table_a2_window_assessment() -> None:
    m = _load("m02_matching", "matching_benchmark.py")
    ok = m.assess_table_a2_si_covariates({"si_2014": -9.0, "si_2019": -4.0, "si_2023": 0.0, "si_2024": 1.0})
    assert ok["satisfied"] and ok["missing_required_windows"] == []
    # Two epochs in the t=-10..-8 window cannot also fill the t=-8..-1 window
    bad = m.assess_table_a2_si_covariates({"a": -9.5, "b": -8.5, "si_2023": 0.0})
    assert not bad["satisfied"] and bad["missing_required_windows"] == ["t-8_to_t-1"]
    one = m.assess_table_a2_si_covariates({"si_2023": 0.0, "si_2024": 1.0})
    assert one["n_historic_si_epochs"] == 1 and not one["satisfied"]


def test_matched_parallel_trends_greenwash_and_separated_monoculture() -> None:
    match_mod = _load("m02_matching", "matching_benchmark.py")

    rng = np.random.default_rng(7)
    n_proj = 30
    n_ctrl = 150

    proj_df = pd.DataFrame(
        {
            "plot_id": [f"P-{i}" for i in range(n_proj)],
            "si_2018": rng.normal(0.30, 0.02, n_proj),
            "si_2023": rng.normal(0.35, 0.03, n_proj),
            "elevation_m": rng.normal(25.0, 3.0, n_proj),
            "slope_deg": rng.normal(3.0, 0.8, n_proj),
            "vh_lin_2023": rng.normal(0.04, 0.005, n_proj),
            "evi_2024": rng.normal(0.45, 0.03, n_proj),
            "rvi_2024": rng.normal(0.50, 0.03, n_proj),
            "delta_evi": rng.normal(0.09, 0.01, n_proj),
            "delta_rvi": rng.normal(-0.03, 0.005, n_proj),  # optical greening without radar gain
        }
    )
    proj_df["delta_si"] = 0.5 * proj_df["delta_evi"] + 0.5 * proj_df["delta_rvi"]
    proj_df["si_2024"] = proj_df["si_2023"] + proj_df["delta_si"]

    # Controls similar on covariates at t=0 but flat over 2018->2023 (project rose 0.30 -> 0.35).
    ctrl_df = pd.DataFrame(
        {
            "plot_id": [f"C-{i}" for i in range(n_ctrl)],
            "si_2018": np.concatenate([rng.normal(0.35, 0.02, 120), rng.normal(0.65, 0.04, 30)]),
            "si_2023": np.concatenate([rng.normal(0.35, 0.03, 120), rng.normal(0.65, 0.05, 30)]),
            "elevation_m": np.concatenate([rng.normal(25.0, 3.0, 120), rng.normal(80.0, 8.0, 30)]),
            "slope_deg": np.concatenate([rng.normal(3.0, 0.8, 120), rng.normal(18.0, 3.0, 30)]),
            "vh_lin_2023": np.concatenate([rng.normal(0.04, 0.005, 120), rng.normal(0.09, 0.01, 30)]),
            "evi_2024": rng.normal(0.40, 0.03, n_ctrl),
            "rvi_2024": rng.normal(0.50, 0.03, n_ctrl),
            "delta_evi": rng.normal(0.00, 0.01, n_ctrl),
            "delta_rvi": rng.normal(0.00, 0.005, n_ctrl),
        }
    )
    ctrl_df["delta_si"] = 0.5 * ctrl_df["delta_evi"] + 0.5 * ctrl_df["delta_rvi"]
    ctrl_df["si_2024"] = ctrl_df["si_2023"] + ctrl_df["delta_si"]

    covs = ["si_2023", "elevation_m", "slope_deg", "vh_lin_2023"]
    times = {"si_2018": -5.0, "si_2023": 0.0, "si_2024": 1.0}
    res = match_mod.match_control_plots(proj_df, ctrl_df, covariates=covs, k_neighbors=3)
    assert res.max_control_reuse == 1 and res.n_unique_controls_used == 90
    a2 = match_mod.assess_table_a2_si_covariates(times)
    pb = match_mod.compute_performance_benchmark(res, proj_df, ctrl_df, times, table_a2=a2)

    klhk_lc = gpd.GeoDataFrame(
        {"ID_Penutu4": [2010], "KELAS_PL": ["Perkebunan"]},
        geometry=[box(103.69, -1.52, 103.75, -1.45)],
        crs="EPSG:4326",
    )
    proj_geoms = gpd.GeoDataFrame(
        {"plot_id": proj_df["plot_id"]},
        geometry=[Point(103.71 if i < 6 else 103.82, -1.48) for i in range(n_proj)],
        crs="EPSG:4326",
    )
    ctrl_geoms = gpd.GeoDataFrame(
        {"plot_id": ctrl_df["plot_id"]},
        geometry=[Point(103.85, -1.48) for _ in range(n_ctrl)],
        crs="EPSG:4326",
    )

    checks = {
        c["check_id"]: c
        for c in match_mod.run_matching_stress_tests(
            primary_match=res,
            project_df=proj_df,
            control_pool_df=ctrl_df,
            si_epoch_times=times,
            performance_benchmark=pb,
            table_a2=a2,
            covariates=covs,
            klhk_landcover_gdf=klhk_lc,
            project_geometries_gdf=proj_geoms,
            control_geometries_gdf=ctrl_geoms,
            gem15_vs_meta_canopy_corr=0.40,
        )
    }
    assert checks["ST-02-MATCHING-WITHOUT-REPLACEMENT"]["status"] == "PASS"
    assert checks["ST-02-MATCHING-WITHOUT-REPLACEMENT"]["observed_value"]["max_control_reuse"] == 1
    assert checks["ST-02-MATCHING-COVARIATES-TABLE-A2"]["status"] == "FAIL"
    # Placebo is on MATCHED sets: project pre-slope ~0.01/yr vs flat matched controls -> FAIL
    assert checks["ST-02-PARALLEL-TRENDS"]["status"] == "FAIL"
    assert checks["ST-02-PARALLEL-TRENDS"]["observed_value"]["n_sets"] == n_proj
    assert checks["ST-02-OPTICAL-SAR-DIVERGENCE"]["status"] == "FAIL"
    assert checks["ST-02-MONOCULTURE-CONTAMINATION"]["status"] == "FAIL"
    assert checks["ST-02-MONOCULTURE-CONTAMINATION"]["observed_value"]["project_plantation_pct"] == 20.0
    assert "ST-02-DONOR-REUSE-ESS" not in checks


def test_parallel_trends_equivalence_and_inconclusive() -> None:
    m = _load("m02_matching", "matching_benchmark.py")
    rng = np.random.default_rng(5)

    def _frames(noise: float, n_p: int = 40, n_c: int = 160):
        base_p = rng.normal(0.4, 0.05, n_p)
        base_c = rng.normal(0.4, 0.05, n_c)
        p = pd.DataFrame({"plot_id": [f"P-{i}" for i in range(n_p)], "si_2023": base_p})
        c = pd.DataFrame({"plot_id": [f"C-{j}" for j in range(n_c)], "si_2023": base_c})
        for df in (p, c):
            df["si_2014"] = df["si_2023"] - 0.09 + rng.normal(0, noise, len(df))
            df["si_2018"] = df["si_2023"] - 0.05 + rng.normal(0, noise, len(df))
        return p, c

    times = {"si_2014": -9.0, "si_2018": -5.0, "si_2023": 0.0}
    # Same pre-project trend, low noise: equivalence shown -> PASS
    p, c = _frames(noise=0.002)
    res = m.match_control_plots(p, c, covariates=["si_2014", "si_2018", "si_2023"], k_neighbors=3)
    chk = m._parallel_trends_check(res, p, c, times, 0.25, 0.05)
    assert chk["status"] == "PASS" and chk["observed_value"]["result"] == "equivalent_within_margin"

    # Few plots, high noise: no detectable difference must NOT be reported as parallel (inconclusive)
    p, c = _frames(noise=0.08, n_p=6, n_c=24)
    res = m.match_control_plots(p, c, covariates=["si_2023"], k_neighbors=3)
    chk = m._parallel_trends_check(res, p, c, times, 0.05, 0.05)
    assert chk["status"] in ("WARN", "FAIL")
    if chk["status"] == "WARN":
        assert chk["observed_value"]["result"] == "inconclusive"

    # One pre-project epoch only -> unverifiable WARN
    chk1 = m._parallel_trends_check(res, p, c, {"si_2023": 0.0}, 0.25, 0.05)
    assert chk1["status"] == "WARN" and chk1["observed_value"]["result"] == "unverifiable"


def test_vm0047_eq28_uncertainty_and_not_computable_without_field_plots() -> None:
    olof = _load("m02_olofsson", "olofsson_uncertainty.py")
    from scipy import stats as st

    none = olof.compute_vm0047_unc_eq28(se_stock_t0=None, se_stock_t=None, mean_stock_change=None, n_field_plots=None)
    assert none["status"] == "not_computable_no_field_plots" and none["unc_t_pct"] is None
    assert none["area_uncertainty_pct"] == 0.0 and none["performance_benchmark_uncertainty_pct"] == 0.0
    assert olof.evaluate_vm0047_uncertainty_check(none)["status"] == "FAIL"

    # Eq. (28) by hand: T(0.95, df=29) * sqrt(4^2 + 9^2) / 60 - 0.10
    t_crit = st.t.ppf(0.95, 29)
    expected = 100.0 * (t_crit * np.sqrt(16.0 + 81.0) / 60.0 - 0.10)
    r = olof.compute_vm0047_unc_eq28(se_stock_t0=4.0, se_stock_t=9.0, mean_stock_change=60.0, n_field_plots=30)
    assert r["status"] == "computed" and np.isclose(r["unc_t_pct"], expected, atol=1e-3)
    # Permanent plots: positive rho reduces the variance term
    r_rho = olof.compute_vm0047_unc_eq28(
        se_stock_t0=4.0, se_stock_t=9.0, mean_stock_change=60.0, n_field_plots=30, rho=0.6
    )
    assert r_rho["unc_t_pct"] < r["unc_t_pct"]
    # Below the 10% allowance -> 0; above 100% half-width -> capped at 100 and crediting blocked
    assert olof.compute_vm0047_unc_eq28(se_stock_t0=0.5, se_stock_t=0.5, mean_stock_change=60.0, n_field_plots=30)["unc_t_pct"] == 0.0
    big = olof.compute_vm0047_unc_eq28(se_stock_t0=40.0, se_stock_t=40.0, mean_stock_change=30.0, n_field_plots=30)
    assert big["unc_t_pct"] == 100.0 and big["crediting_blocked_halfwidth_exceeds_100pct"] is True


def test_module_05_budget_does_not_present_deduction_from_zeroed_terms() -> None:
    spec = importlib.util.spec_from_file_location(
        "m05_pkg_for_m02", REPO_ROOT / "modules" / "05_triangulation_audit" / "audit_package.py"
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pkg
    spec.loader.exec_module(pkg)

    olof = _load("m02_olofsson", "olofsson_uncertainty.py")
    unc = olof.compute_vm0047_unc_eq28(se_stock_t0=None, se_stock_t=None, mean_stock_change=None, n_field_plots=None)
    reports = {
        "02_eo_biophysical": {
            "claim": {
                "compliance_level": "screening_proxy",
                "metrics": {
                    "olofsson_reference_source": "unverified_synthetic_demo",
                    "vm0047_uncertainty_eq28": unc,
                    "performance_benchmark": {"pb_t": 1.0, "z": 0.8, "pathway": "a_not_significant_pb_equals_1",
                                              "status": "insufficient_data", "removals_creditable_under_eq32": False},
                    "eo_uncertainty_diagnostics_not_vm0047": {"olofsson_area_rel_uncertainty_pct": 14.3,
                                                              "si_slope_difference_rel_halfwidth_90pct": 203.0},
                },
            }
        }
    }
    ub = pkg.build_integrated_uncertainty_budget(reports)
    stat = ub["statistical_uncertainty_vm0047"]
    assert stat["status"] == "not_computable_no_field_plots"
    assert stat["unc_t_pct"] is None and stat["vm0047_sec85_deduction_pct"] is None
    assert stat["area_uncertainty_pct"] == 0.0 and stat["performance_benchmark_uncertainty_pct"] == 0.0
    assert stat["performance_benchmark_pb_t"] == 1.0 and stat["removals_creditable_under_eq32"] is False
    assert ub["eo_uncertainty_diagnostics_not_vm0047"]["olofsson_area_rel_uncertainty_pct"] == 14.3
    assert all(r["status_tag"] == "hypothetical_sensitivity_only" for r in ub["hypothetical_calibration_sensitivity"])


def test_spatial_validity_catches_custom_control_inside_leakage_belt_and_peat() -> None:
    m02_run = _load("m02_run", "run.py")
    proj = gpd.GeoDataFrame(
        {"plot_id": ["P-1", "P-2"]},
        geometry=[Point(103.70, -1.50), Point(103.71, -1.50)],
        crs="EPSG:4326",
    )
    # Control plot C-1 is only ~1.1 km away (< 5000 m leakage belt) AND inside peat!
    ctrl = gpd.GeoDataFrame(
        {"plot_id": ["C-1", "C-2"]},
        geometry=[Point(103.72, -1.50), Point(103.80, -1.40)],
        crs="EPSG:4326",
    ).to_crs("EPSG:32748")
    peat_union = box(103.715, -1.52, 103.73, -1.48)
    peat_m = gpd.GeoSeries([peat_union], crs="EPSG:4326").to_crs("EPSG:32748").iloc[0]

    chk = m02_run.evaluate_plot_spatial_validity(
        proj, ctrl, peat_union_metric=peat_m, metric_crs="EPSG:32748", leakage_belt_buffer_m=5000.0
    )
    assert chk["status"] == "FAIL"
    assert chk["observed_value"]["control_peat_hits"] == 1
    assert chk["observed_value"]["controls_inside_leakage_buffer"] == 1


def test_module_02_runs_offline_on_real_staged_jambi_data_strict_json(tmp_path: Path) -> None:
    """End-to-end offline smoke test directly on tracked Jambi `data/` bundle."""
    if not (REPO_ROOT / "data" / "eo" / "hls_l30_s30_composites.tif").exists():
        pytest.skip("Bundled Jambi EO data not present.")

    m02_run = _load("m02_run", "run.py")
    out_dir = tmp_path / "m02_out"
    rc = m02_run.main(["--output-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "si_change_2023_2024.tif").exists()
    assert (out_dir / "matched_plots_diagnostics.parquet").exists()

    assert (out_dir / "matched_sets_weights.parquet").exists()

    # Strict RFC-8259 JSON & presence of all Module 02 red-team checks
    olof_data = json.loads((out_dir / "olofsson_accuracy_summary.json").read_text(encoding="utf-8"))
    assert "users_accuracy_se" in olof_data and "producers_accuracy_se" in olof_data
    assert olof_data["confidence_level"] == 0.95 and olof_data["target_class"] == "canopy_gain"

    twin = json.loads((out_dir / "twin_track_report.json").read_text(encoding="utf-8"))
    assert twin["claim"]["compliance_level"] == "screening_proxy"
    metrics = twin["claim"]["metrics"]
    assert metrics["max_control_reuse"] == 1
    assert metrics["n_unique_controls_used"] == metrics["k_neighbors"] * metrics["n_project_matched"]
    # Bundled data hold one pre-project SI epoch: Table A2 cannot be met and this must be reported.
    assert metrics["table_a2_si_covariates"]["satisfied"] is False
    assert metrics["performance_benchmark"]["status"] == "insufficient_data"
    assert metrics["vm0047_uncertainty_eq28"]["status"] == "not_computable_no_field_plots"
    assert metrics["vm0047_uncertainty_eq28"]["unc_t_pct"] is None
    assert "uncertainty_budget" not in metrics
    check_ids = {c["check_id"] for c in twin["stress_test"]["checks"]}
    assert {
        "ST-02-CONTROL-SPATIAL-VALIDITY",
        "ST-02-DONOR-POOL-TABLE-A1",
        "ST-02-MATCHING-WITHOUT-REPLACEMENT",
        "ST-02-MATCHING-COVARIATES-TABLE-A2",
        "ST-02-COVARIATE-BALANCE",
        "ST-02-PARALLEL-TRENDS",
        "ST-02-DONOR-PERTURBATION",
        "ST-02-OPTICAL-SAR-DIVERGENCE",
        "ST-02-SATURATION-CEILING",
        "ST-02-MONOCULTURE-CONTAMINATION",
        "ST-02-PERFORMANCE-BENCHMARK",
        "ST-02-OLOFSSON-VALIDITY",
        "ST-02-VM0047-UNCERTAINTY-EQ28",
    }.issubset(check_ids)
    assert "ST-02-DONOR-REUSE-ESS" not in check_ids and "ST-02-MDE-UNCERTAINTY" not in check_ids
