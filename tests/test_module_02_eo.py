"""Unit and integration tests for Module 02: EO fusion, VM0047 covariate matching & Olofsson (2014)."""

from __future__ import annotations

import importlib.util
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


def test_olofsson_2014_table_8_and_9_exact_benchmark_and_json_safety() -> None:
    olof = _load("m02_olofsson", "olofsson_uncertainty.py")

    # Olofsson et al. (2014) RSE 148:42-57 Table 8 (at 0.09 ha/px -> 900,000 ha total)
    cm = [
        [66, 0, 5, 4],
        [0, 55, 8, 12],
        [1, 0, 153, 11],
        [2, 1, 9, 313],
    ]
    map_areas_ha = [18000.0, 13500.0, 288000.0, 580500.0]
    classes = ["Deforestation", "Forest gain", "Stable forest", "Stable non-forest"]

    res = olof.compute_olofsson_2014(cm, map_areas_ha, classes, confidence_level=0.95)
    assert np.isclose(res.adjusted_areas_ha["Deforestation"] / res.total_area_ha, 0.0235, atol=5e-4)
    assert np.isclose(res.overall_accuracy, 0.9462, atol=2e-3)
    assert res.overall_accuracy_se > 0.005
    assert np.isclose(res.users_accuracy["Deforestation"], 66.0 / 75.0, atol=1e-4)
    assert res.users_accuracy_se["Deforestation"] > 0.03
    assert np.isclose(res.producers_accuracy["Deforestation"], 0.7487, atol=5e-3)
    assert res.producers_accuracy_se["Deforestation"] > 0.05
    assert res.area_se_ha["Deforestation"] > 2000.0

    # Zero-count reference column must return None (strict RFC-8259 JSON, never Infinity!)
    res_zero = olof.compute_olofsson_2014([[10, 0], [5, 0]], [100.0, 200.0], ["A", "B"])
    assert res_zero.area_rel_uncertainty_pct["B"] is None
    assert res_zero.naive_vs_adjusted_bias_pct["B"] is None
    json.dumps(res_zero.area_rel_uncertainty_pct, allow_nan=False)

    # Validity check fails on synthetic demo and passes on adequate independent sample
    v_ok = olof.evaluate_olofsson_validity_stress_test(res)
    assert v_ok["status"] == "PASS"
    res_synth = olof.compute_olofsson_2014(
        cm, map_areas_ha, classes, reference_source_type="unverified_synthetic_demo"
    )
    assert olof.evaluate_olofsson_validity_stress_test(res_synth)["status"] == "FAIL"

    with pytest.raises(ValueError, match="n_\\{i.\\} >= 2"):
        olof.compute_olofsson_2014([[1, 0], [0, 10]], [100.0, 200.0], ["A", "B"])


def test_matching_reuse_se_parallel_trends_greenwash_and_separated_monoculture() -> None:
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
            "delta_rvi": rng.normal(-0.03, 0.005, n_proj),  # Green-washing divergence!
        }
    )
    proj_df["delta_si"] = 0.5 * proj_df["delta_evi"] + 0.5 * proj_df["delta_rvi"]
    proj_df["si_2024"] = proj_df["si_2023"] + proj_df["delta_si"]

    # Control pool with diverging pre-project trajectory (0.35 -> 0.35 vs project 0.30 -> 0.35!)
    ctrl_df = pd.DataFrame(
        {
            "plot_id": [f"C-{i}" for i in range(n_ctrl)],
            "si_2018": np.concatenate([rng.normal(0.35, 0.02, 75), rng.normal(0.65, 0.04, 75)]),
            "si_2023": np.concatenate([rng.normal(0.35, 0.03, 75), rng.normal(0.65, 0.05, 75)]),
            "elevation_m": np.concatenate([rng.normal(25.0, 3.0, 75), rng.normal(80.0, 8.0, 75)]),
            "slope_deg": np.concatenate([rng.normal(3.0, 0.8, 75), rng.normal(18.0, 3.0, 75)]),
            "vh_lin_2023": np.concatenate([rng.normal(0.04, 0.005, 75), rng.normal(0.09, 0.01, 75)]),
            "evi_2024": rng.normal(0.40, 0.03, n_ctrl),
            "rvi_2024": rng.normal(0.50, 0.03, n_ctrl),
            "delta_evi": rng.normal(0.00, 0.01, n_ctrl),
            "delta_rvi": rng.normal(0.00, 0.005, n_ctrl),
        }
    )
    ctrl_df["delta_si"] = 0.5 * ctrl_df["delta_evi"] + 0.5 * ctrl_df["delta_rvi"]
    ctrl_df["si_2024"] = ctrl_df["si_2023"] + ctrl_df["delta_si"]

    res = match_mod.match_control_plots(proj_df, ctrl_df, k_neighbors=3, caliper_mahalanobis=3.5)
    # Reuse-adjusted SE must be >= naive SE when donors are reused
    assert res.net_delta_si_se >= res.net_delta_si_se_naive
    assert res.kish_ess_controls <= res.n_unique_controls_used

    # 20% of PROJECT plots sit in KLHK Perkebunan (even with 150 clean controls -> MUST FAIL, not dilute!)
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
            pre_project_si_cols=["si_2018", "si_2023"],
            klhk_landcover_gdf=klhk_lc,
            project_geometries_gdf=proj_geoms,
            control_geometries_gdf=ctrl_geoms,
            gem15_vs_meta_canopy_corr=0.40,
        )
    }
    assert checks["ST-02-PARALLEL-TRENDS"]["status"] == "FAIL"
    assert checks["ST-02-OPTICAL-SAR-DIVERGENCE"]["status"] == "FAIL"
    assert checks["ST-02-MONOCULTURE-CONTAMINATION"]["status"] == "FAIL"
    assert checks["ST-02-MONOCULTURE-CONTAMINATION"]["observed_value"]["project_plantation_pct"] == 20.0


def test_uncertainty_sign_aware_mde_and_confidence_mismatch_guard() -> None:
    olof = _load("m02_olofsson", "olofsson_uncertainty.py")

    # Statistically significant NEGATIVE canopy loss MUST FAIL (never PASS!)
    budget_neg, check_neg = olof.compute_uncertainty_deduction_and_mde(
        area_rel_uncertainty_pct=8.0,
        stock_or_si_rel_uncertainty_pct=10.0,
        net_signal_value=-0.08,
        net_signal_ci_halfwidth=0.01,
        net_signal_se=0.006,
        confidence_level=0.90,
        area_confidence_level=0.90,
        calibration_rel_uncertainty_pct=0.0,
    )
    assert budget_neg["positive_signal_exceeds_ci"] is False
    assert check_neg["status"] == "FAIL"

    # Mismatched confidence levels must raise ValueError
    with pytest.raises(ValueError, match="Confidence-level mismatch"):
        olof.compute_uncertainty_deduction_and_mde(
            area_rel_uncertainty_pct=10.0,
            stock_or_si_rel_uncertainty_pct=10.0,
            net_signal_value=0.05,
            net_signal_ci_halfwidth=0.01,
            confidence_level=0.90,
            area_confidence_level=0.95,
        )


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

    # Verify strict RFC-8259 JSON & presence of all 10 Module 02 red-team checks
    olof_data = json.loads((out_dir / "olofsson_accuracy_summary.json").read_text(encoding="utf-8"))
    assert "users_accuracy_se" in olof_data and "producers_accuracy_se" in olof_data

    twin = json.loads((out_dir / "twin_track_report.json").read_text(encoding="utf-8"))
    assert twin["claim"]["compliance_level"] == "screening_proxy"
    check_ids = {c["check_id"] for c in twin["stress_test"]["checks"]}
    assert {
        "ST-02-CONTROL-SPATIAL-VALIDITY",
        "ST-02-COVARIATE-BALANCE",
        "ST-02-PARALLEL-TRENDS",
        "ST-02-DONOR-REUSE-ESS",
        "ST-02-DONOR-PERTURBATION",
        "ST-02-OPTICAL-SAR-DIVERGENCE",
        "ST-02-SATURATION-CEILING",
        "ST-02-MONOCULTURE-CONTAMINATION",
        "ST-02-OLOFSSON-VALIDITY",
        "ST-02-MDE-UNCERTAINTY",
    }.issubset(check_ids)
