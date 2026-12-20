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

    # SAR linear power; RVI is not clipped (audit MA-20) and enters SI as is
    vv_db = np.array([[-10.0, -10.0]], dtype=np.float32)
    vh_db = np.array([[-13.0103, -20.0]], dtype=np.float32)
    sar = eo.compute_sar_linear_metrics(vv_db, vh_db)
    assert np.isclose(sar["vv_lin"][0, 0], 0.1, atol=1e-4)
    assert np.isclose(sar["vh_lin"][0, 0], 0.05, atol=1e-4)
    assert np.isclose(sar["rvi"][0, 0], 4.0 * 0.05 / 0.15, atol=1e-3)  # 1.333: above 1, kept
    assert np.isclose(sar["rvi_si"][0, 0], 4.0 * 0.05 / 0.15, atol=1e-3)
    # A change above RVI = 1 still moves the SI term (it was flattened by the old clip)
    sar_b = eo.compute_sar_linear_metrics(np.array([[-10.0]], dtype=np.float32), np.array([[-12.0]], dtype=np.float32))
    assert sar_b["rvi"][0, 0] > sar["rvi"][0, 0] > 1.0 and sar_b["rvi_si"][0, 0] > sar["rvi_si"][0, 0]
    # Nothing is capped, even where VH > VV
    sar_c = eo.compute_sar_linear_metrics(np.array([[-12.0]], dtype=np.float32), np.array([[-10.0]], dtype=np.float32))
    assert sar_c["rvi"][0, 0] > 2.0 and np.isclose(sar_c["rvi_si"][0, 0], sar_c["rvi"][0, 0])
    assert np.isclose(sar["rvi"][0, 1], 4.0 * 0.01 / 0.11, atol=1e-3)
    assert np.isclose(sar["vh_vv_ratio"][0, 0], 0.5, atol=1e-3)

    # Sensor mode tracking catches single-sensor fallback cleanly
    evi = np.array([[0.5, np.nan, 0.4]], dtype=np.float32)
    rvi = np.array([[0.7, 0.8, np.nan]], dtype=np.float32)
    si, mode = eo.compute_fused_stocking_index(evi, rvi)
    assert list(mode[0]) == [eo.SENSOR_BOTH, eo.SENSOR_ONLY_SAR, eo.SENSOR_ONLY_OPT]
    assert np.isclose(si[0, 0], 0.6)
    assert np.isclose(si[0, 1], 0.8)  # SAR-only pixel uses RVI as is
    si_hi, _ = eo.compute_fused_stocking_index(np.array([0.5], dtype=np.float32), np.array([1.3], dtype=np.float32))
    assert np.isclose(si_hi[0], 0.9)  # RVI above 1 is kept (was 0.75 with the old clip)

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

    # Descals oil palm v1_2 at the plots: smallholder palm that KLHK maps as mosaic still counts as plantation,
    # and the KLHK-only and Descals-only shares are reported separately (union = 6 KLHK + 2 Descals-only = 8/30).
    proj_palm = proj_geoms.assign(oil_palm_class=[0] * 4 + [2] * 4 + [0] * 22)  # plots 4-5 overlap KLHK too
    ctrl_palm = ctrl_geoms.assign(oil_palm_class=0)
    mono = {
        c["check_id"]: c
        for c in match_mod.run_matching_stress_tests(
            primary_match=res, project_df=proj_df, control_pool_df=ctrl_df, si_epoch_times=times,
            performance_benchmark=pb, table_a2=a2, covariates=covs, klhk_landcover_gdf=klhk_lc,
            project_geometries_gdf=proj_palm, control_geometries_gdf=ctrl_palm, gem15_vs_meta_canopy_corr=0.80,
        )
    }["ST-02-MONOCULTURE-CONTAMINATION"]["observed_value"]
    assert mono["project_klhk_plantation_pct"] == 20.0
    assert mono["project_oil_palm_descals_pct"] == round(100 * 4 / 30, 2)
    assert mono["project_oil_palm_descals_by_type_pct"] == {"industrial": 0.0, "smallholder": round(100 * 4 / 30, 2)}
    assert mono["project_plantation_pct"] == round(100 * 8 / 30, 2)
    assert mono["matched_control_oil_palm_descals_pct"] == 0.0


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
    # Bundled data hold historic SI epochs 2015 (t=-8) and 2018 (t=-5) plus 2023 (t=0): Table A2 windows filled,
    # each from the same HLS/S1 recipe; historic epochs enter matching only (PB slopes use t >= 0).
    a2 = metrics["table_a2_si_covariates"]
    assert a2["satisfied"] is True
    assert a2["window_assignment"] == {"t-10_to_t-8": "si_2015", "t-8_to_t-1": "si_2018", "t0": "si_2023"}
    assert {"si_2015", "si_2018", "si_2023"} <= set(metrics["matching_covariates"])
    assert metrics["performance_benchmark"]["status"] == "computed"
    assert all(v["both_sensor_pct"] > 95.0 for v in metrics["historic_si_epoch_coverage"].values())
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

    # VM0047 Table A1: every required factor applied to the donor pool; policy sources are partial (WARN).
    checks = {c["check_id"]: c for c in twin["stress_test"]["checks"]}
    a1 = checks["ST-02-DONOR-POOL-TABLE-A1"]
    assert [st["filter"] for st in a1["observed_value"]["filters_applied"]] == [
        "jurisdictional_boundary", "ecoregion_biome", "policy_environment", "land_tenure", "distance_100km",
    ]
    assert a1["observed_value"]["filters_not_evaluated"] == [] and a1["observed_value"]["tenure_unrepresented"] == []
    assert a1["status"] == "WARN"
    # A1.4 Step 3 remedy (1): the donor pool spans 100 km (staged points beyond the AOI), so the SI covariates
    # pass at the configured k=3; elevation/slope (playbook covariates) stay visible as a WARN diagnostic.
    bal = checks["ST-02-COVARIATE-BALANCE"]["observed_value"]
    assert bal["step3_remedy"]["k_configured"] == 3 and bal["step3_remedy"]["k_selected"] == metrics["k_neighbors"] == 3
    assert bal["step3_remedy"]["radius_expansion"].startswith("applied")
    assert bal["si_max_post_smd"] <= 0.25 < bal["supplementary_max_post_smd"]
    assert "elevation_m" in bal["supplementary_imbalanced"]
    assert checks["ST-02-COVARIATE-BALANCE"]["status"] == "WARN"
    obs = a1["observed_value"]
    assert obs["matched_by_source"].get("wider_100km", 0) > 0 and obs["source_biased_covariates"] == []
    # Earth Engine point samples must reproduce the bundled rasters at the in-AOI check points.
    agree = obs["external_source_agreement"]
    assert all(abs(agree[k]["bias_in_sd"]) < 0.01 for k in ("si_2015", "si_2018", "si_2023", "elevation_m"))


def test_point_covariates_from_raw_bands_match_stack_formulas() -> None:
    """Donor points beyond the AOI use the stack's EVI, linear-power RVI and fused-SI formulas."""
    eo = _load("m02_eo_fusion_pts", "eo_fusion.py")
    raw = pd.DataFrame({
        **{f"{b}_{y}": [v] for y in (2023, 2024) for b, v in
           (("Blue", 300), ("Red", 400), ("NIR", 3000), ("SWIR1", 1500), ("SWIR2", 800))},
        "VV_db100_2023": [-700], "VH_db100_2023": [-1400], "VV_db100_2024": [-700], "VH_db100_2024": [-1300],
        "VV_db100_2015": [np.nan], "VH_db100_2015": [np.nan], "EVI_x10000_2015": [5000],
        "VV_db100_2018": [-700], "VH_db100_2018": [-1400], "EVI_x10000_2018": [np.nan],
        "elevation_m": [12.5], "slope_deg": [1.0], "gem15_ndsm_m": [8.0], "meta_canopy_height_m": [10.0],
    })
    cov = eo.point_covariates_from_raw_bands(raw)
    evi = 2.5 * (0.30 - 0.04) / (0.30 + 6 * 0.04 - 7.5 * 0.03 + 1.0)
    vv, vh = 10 ** (-0.7), 10 ** (-1.4)
    rvi = 4 * vh / (vv + vh)  # unclipped (audit MA-20)
    assert np.isclose(cov.loc[0, "si_2023"], 0.5 * evi + 0.5 * rvi, atol=1e-6)
    assert cov.loc[0, "delta_si"] > 0  # VH rose in 2024, optical unchanged
    assert np.isclose(cov.loc[0, "si_2015"], 0.5)  # no radar: optical-only SI
    assert np.isclose(cov.loc[0, "si_2018"], rvi, atol=1e-6)  # no optical: radar-only SI
    assert cov.loc[0, "elevation_m"] == np.float32(12.5)


def test_table_a1_donor_pool_filters_each_factor_and_flags_gaps() -> None:
    """Each Table A1 factor removes exactly the candidate that breaks it; gaps are reported, not assumed."""
    m = _load("m02_matching_a1", "matching_benchmark.py")
    crs = "EPSG:32748"
    proj = gpd.GeoDataFrame({"plot_id": ["P1", "P2"]}, geometry=[Point(1000, 1000), Point(1500, 1200)], crs=crs)
    cand = gpd.GeoDataFrame(
        {"plot_id": ["ok", "other_province", "other_biome", "planting_programme", "state_forest", "far"]},
        geometry=[Point(5000, 5000), Point(-5000, 5000), Point(5000, -5000), Point(8000, 8000),
                  Point(12000, 2000), Point(150_000, 1000)],
        crs=crs,
    )
    juris = gpd.GeoDataFrame({"WADMPR": ["Jambi", "Riau"]},
                             geometry=[box(0, -10000, 200_000, 20000), box(-10000, -10000, 0, 20000)], crs=crs)
    eco = gpd.GeoDataFrame({"BIOME_NUM": [1, 14], "ECO_NAME": ["lowland", "mangrove"]},
                           geometry=[box(-10000, 0, 200_000, 20000), box(-10000, -10000, 200_000, 0)], crs=crs)
    policy = gpd.GeoDataFrame(geometry=[Point(8000, 8000).buffer(300)], crs=crs)
    tenure = gpd.GeoDataFrame({"kh_code": ["HP"]}, geometry=[box(11000, 1000, 13000, 3000)], crs=crs)

    kept, rep = m.delineate_table_a1_donor_pool(
        proj, cand, metric_crs=crs, jurisdiction_gdf=juris, ecoregion_gdf=eco, tenure_gdf=tenure,
        policy_gdf=policy, policy_sources=("demo",),
    )
    assert kept["plot_id"].tolist() == ["ok"]
    assert [(st["filter"], st["n_after"]) for st in rep["steps"]] == [
        ("jurisdictional_boundary", 5), ("ecoregion_biome", 4), ("policy_environment", 3),
        ("land_tenure", 2), ("distance_100km", 1),
    ]
    assert rep["tenure_unrepresented"] == [] and rep["not_evaluated"] == [] and rep["partial"] == []

    # A project tenure class with no donor, and a missing layer, both fail the check.
    proj_hp = gpd.GeoDataFrame({"plot_id": ["P3"]}, geometry=[Point(12000, 2500)], crs=crs)
    only_apl = cand[cand["plot_id"] == "ok"]
    _, rep2 = m.delineate_table_a1_donor_pool(proj_hp, only_apl, metric_crs=crs, tenure_gdf=tenure)
    assert rep2["tenure_unrepresented"] == ["HP"]
    assert set(rep2["not_evaluated"]) == {"jurisdictional_boundary", "ecoregion_biome", "policy_environment"}
    match = m.match_control_plots(
        pd.DataFrame({"plot_id": ["A", "B"], "si_2023": [0.5, 0.6]}),
        pd.DataFrame({"plot_id": ["c1", "c2", "c3", "c4"], "si_2023": [0.5, 0.6, 0.55, 0.52]}),
        covariates=["si_2023"], k_neighbors=1,
    )
    chk = m.evaluate_donor_pool_table_a1_check(match, None, None, metric_crs=crs, donor_pool_report=rep2)
    assert chk["status"] == "FAIL" and chk["observed_value"]["tenure_unrepresented"] == ["HP"]


def test_historic_si_layers_read_year_triplets_and_fall_back_to_optical(tmp_path: Path) -> None:
    """Historic SI years come from `EVI_x10000_Y` / `VV_db100_Y` / `VH_db100_Y` band names.

    A year without Sentinel-1 (all VV/VH nodata, as 2013 over Jambi) must give an optical-only SI
    (sensor mode 2), never a fabricated radar term.
    """
    import rasterio
    from rasterio.transform import from_origin

    eo = _load("m02_eo_fusion_hist", "eo_fusion.py")
    h = w = 4
    transform = from_origin(400000.0, 9850000.0, 30.0, 30.0)
    evi = np.full((h, w), 5000, dtype=np.int16)  # EVI 0.5
    vv = np.full((h, w), -700, dtype=np.int16)  # -7 dB
    vh = np.full((h, w), -1400, dtype=np.int16)  # -14 dB
    nod = np.full((h, w), -9999, dtype=np.int16)
    path = tmp_path / "hist.tif"
    names = ["EVI_x10000_2013", "VV_db100_2013", "VH_db100_2013", "EVI_x10000_2018", "VV_db100_2018", "VH_db100_2018"]
    with rasterio.open(
        path, "w", driver="GTiff", height=h, width=w, count=6, dtype="int16",
        crs="EPSG:32748", transform=transform, nodata=-9999,
    ) as dst:
        for i, arr in enumerate([evi, nod, nod, evi, vv, vh], start=1):
            dst.write(arr, i)
            dst.set_band_description(i, names[i - 1])

    layers: dict[str, np.ndarray] = {}
    meta = eo.load_historic_si_layers(path, layers, (h, w), transform, "EPSG:32748")
    assert set(meta) == {"si_2013", "si_2018"}
    assert np.allclose(layers["si_2013"], 0.5)  # optical only: SI = EVI
    assert np.all(layers["sensor_mode_2013"] == eo.SENSOR_ONLY_OPT)
    assert meta["si_2013"]["both_sensor_pct"] == 0.0
    vv_l, vh_l = 10 ** (-0.7), 10 ** (-1.4)
    rvi = 4 * vh_l / (vv_l + vh_l)  # unclipped (audit MA-20)
    assert np.allclose(layers["si_2018"], 0.5 * 0.5 + 0.5 * rvi, atol=1e-5)
    assert meta["si_2018"]["both_sensor_pct"] == 100.0


def test_field_plot_table_gives_eq28_inputs_and_synthetic_never_passes() -> None:
    """Permanent-plot table -> Eq. (28) inputs; `synthetic_demo` evidence can never PASS the check."""
    olof = _load("m02_olofsson_fp", "olofsson_uncertainty.py")
    t0 = np.array([100.0, 120.0, 140.0, 160.0])
    t1 = t0 + np.array([10.0, 12.0, 8.0, 10.0])
    fi = olof.field_plot_stock_inputs_from_table(pd.DataFrame({"stock_t0_tco2e_ha": t0, "stock_t_tco2e_ha": t1}))
    assert fi["n_field_plots"] == 4
    assert fi["mean_stock_change"] == pytest.approx(10.0)
    assert fi["se_stock_t0"] == pytest.approx(t0.std(ddof=1) / 2.0)
    assert fi["rho"] == pytest.approx(np.corrcoef(t0, t1)[0, 1])

    unc = olof.compute_vm0047_unc_eq28(**{k: fi[k] for k in ("se_stock_t0", "se_stock_t", "mean_stock_change", "n_field_plots", "rho")})
    assert unc["status"] == "computed"
    real = olof.evaluate_vm0047_uncertainty_check({**unc, "unc_t_pct": 0.0, "crediting_blocked_halfwidth_exceeds_100pct": False})
    synth = olof.evaluate_vm0047_uncertainty_check(
        {**unc, "unc_t_pct": 0.0, "crediting_blocked_halfwidth_exceeds_100pct": False}, evidence_class="synthetic_demo"
    )
    assert real["status"] == "PASS"
    assert synth["status"] == "WARN"
    assert synth["interpretation"].startswith("SYNTHETIC DEMO INPUTS")
    assert synth["observed_value"]["field_plot_evidence_class"] == "synthetic_demo"


def test_bundled_synthetic_field_plots_are_labelled_and_derived_from_esa_cci() -> None:
    """Every synthetic plot row is labelled, and its map columns equal the bundled ESA CCI v7 pixel values."""
    import rasterio

    csv = REPO_ROOT / "synthetic_demo" / "jambi_vm0047_field_plots_synthetic.csv"
    meta = json.loads(csv.with_suffix(".json").read_text(encoding="utf-8"))
    df = pd.read_csv(csv)
    assert meta["evidence_class"] == "synthetic_demo" and meta["seed"] == 20240101
    assert (df["evidence_class"] == "synthetic_demo").all() and len(df) == meta["n_plots"] == 40

    with rasterio.open(REPO_ROOT / "data" / "eo" / "esa_cci_biomass_v7.tif") as src:
        bands = {d: src.read(i) for i, d in enumerate(src.descriptions, start=1)}
        rows, cols = rasterio.transform.rowcol(src.transform, df["lon"].to_numpy(), df["lat"].to_numpy())
    rows, cols = np.asarray(rows), np.asarray(cols)
    for y in (2023, 2024):
        assert np.array_equal(df[f"map_agb_{y}_mg_ha"].to_numpy(), bands[f"AGB_{y}"][rows, cols].astype(float))
        assert np.array_equal(df[f"map_sd_{y}_mg_ha"].to_numpy(), bands[f"SD_{y}"][rows, cols].astype(float))

    # Draw rule and unit conversion are what the metadata says.
    plot0 = np.clip(df["map_agb_2023_mg_ha"] + df["z_seeded"] * df["map_sd_2023_mg_ha"], 0.0, None)
    assert np.allclose(df["plot_agb_t0_mg_ha"], plot0, atol=2e-3)
    assert np.allclose(df["stock_t0_tco2e_ha"], df["plot_agb_t0_mg_ha"] * 0.47 * 44.0 / 12.0, atol=5e-3)


def test_equal_area_pixel_ha_matches_epsg6933_polygons() -> None:
    """MA-04: Olofsson map-area weights use ellipsoidal (EPSG:6933) pixel areas, not nominal UTM cells."""
    from rasterio.transform import from_origin
    from shapely.geometry import box

    m02_run = _load("m02_run", "run.py")
    t = from_origin(200_000.0, 9_900_000.0, 30.0, 30.0)  # far from the UTM 48S central meridian (500 km)
    ha = m02_run._equal_area_pixel_ha(t, "EPSG:32748", (3, 3))
    for r, c in ((0, 0), (2, 2)):
        x0, y0 = t * (c, r)
        x1, y1 = t * (c + 1, r + 1)
        cell = gpd.GeoSeries([box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)).segmentize(1.0)], crs="EPSG:32748")
        assert ha[r, c] == pytest.approx(cell.to_crs("EPSG:6933").area.iloc[0] / 10_000.0, rel=1e-5)
    assert not np.allclose(ha, 0.09)  # UTM nominal 30 m cell would be 0.09 ha
