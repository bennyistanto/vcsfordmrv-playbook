"""Unit & live offline integration tests for Module 05 (Multi-Source Triangulation & VVB Audit)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, box

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT, REPO_ROOT / "src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from vcsdmrv.schemas import validate_against_schema


def _load_mod(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_weighted_conflict_scores_non_compensatory_and_vvb_sampling_synthetic() -> None:
    """Verify non-compensatory red-lines, peat-edge auger allocation, spacing, SRS efficiency, and 100%-peat fail-closed."""
    tri = _load_mod("m05_tri_t1", "modules/05_triangulation_audit/triangulation.py")
    pkg = _load_mod("m05_pkg_t1", "modules/05_triangulation_audit/audit_package.py")

    rows = []
    geoms = []
    for r in range(20):
        for c in range(20):
            x = 350_000.0 + c * 250.0
            y = 9_840_000.0 - r * 250.0
            is_peat = c >= 16  # eastern 20% peatland
            is_edge = (not is_peat) and (c == 15)  # 250 m mineral-peat edge
            is_p1 = (not is_peat) and (r < 4) and (c < 8)  # 32 P1 cells (10% of mineral)
            is_p2 = (not is_peat) and (4 <= r < 10) and (c < 8)
            is_redline_low = (not is_peat) and (r == 18) and (c == 2)  # low composite, hard redline!
            eo = 0.80 if is_p1 else (0.45 if is_p2 else 0.05)
            cl = 0.70 if is_p1 else (0.40 if is_p2 else (0.25 if is_edge else 0.05))
            so = 0.75 if is_p1 else (0.40 if is_p2 else (0.50 if is_redline_low else 0.05))
            rows.append(
                {
                    "cell_id": f"R{r:03d}_C{c:03d}",
                    "row": r,
                    "col": c,
                    "lon": round(103.70 + c * 0.0022, 6),
                    "lat": round(-1.40 - r * 0.0022, 6),
                    "x_utm": x,
                    "y_utm": y,
                    "in_project_parcel": bool(is_p1 and c < 4),
                    "parcel_id": "P-01" if (is_p1 and c < 4) else None,
                    "has_matched_control_plot": bool((not is_peat) and r == 12 and c in (2, 6, 10)),
                    "peat_union_pct": 100.0 if is_peat else 0.0,
                    "dist_to_peat_m": 0.0 if is_peat else (100.0 if is_edge else 2000.0),
                    "near_peat_edge_250m": bool(is_edge),
                    "eo_conflict_score": eo,
                    "climate_fire_conflict_score": cl,
                    "socio_safeguard_conflict_score": so,
                    "cross_domain_disagreement_flag": bool(is_p1),
                    "single_domain_redline_flag": bool(is_p1 or is_redline_low),
                    "contradiction_green_on_contested": bool(is_p1),
                    "contradiction_parcel_or_apl_risk": False,
                    "contradiction_optical_sar_div": False,
                    "intra_eo_sensor_disagree_flag": False,
                    "primary_conflict_driver": "socio_tenure_livelihood" if is_p1 else "eo_drift_monoculture",
                    "kh_code": "HP" if is_p1 else "APL",
                    "sk_overlap_pct": 0.0,
                    "statutory_prot_pct": 0.0,
                    "hp_hpt_pct": 100.0 if is_p1 else 0.0,
                    "hpk_pct": 0.0,
                    "concession_pct": 80.0 if (is_p1 or is_redline_low) else 0.0,
                    "livelihood_pct": 40.0 if is_p1 else 0.0,
                    "swidden_fallow_pct": 0.0,
                    "pop_dens_km2": 30.0 if is_p1 else 2.0,
                    "burnscar_pct": 25.0 if is_p1 else 0.0,
                    "dist_to_canal_m": 200.0 if is_p1 else 2000.0,
                    "forest_def_drift_pct": 40.0 if is_p1 else 5.0,
                    "monoculture_pct": 50.0 if is_p1 else 0.0,
                }
            )
            geoms.append(box(103.70 + c * 0.0022, -1.40 - r * 0.0022, 103.7022 + c * 0.0022, -1.3978 - r * 0.0022))

    df = tri.compute_weighted_conflict_scores(pd.DataFrame(rows))
    gdf = gpd.GeoDataFrame(df, geometry=geoms, crs="EPSG:4326")

    # Non-compensatory check: redline cell with low composite (0.20) must NOT land in P3_ROUTINE
    rl_row = gdf[gdf["cell_id"] == "R018_C002"].iloc[0]
    assert rl_row["vvb_priority_tier"] != "P3_ROUTINE"
    assert (gdf["vvb_priority_tier"] == "EXCLUDED_PEAT").sum() == 80

    samples, summary = pkg.design_vvb_targeted_sampling_plan(gdf, n_samples=15, min_spacing_m=500.0, random_seed=7)
    assert summary["selected_samples"] == 15
    assert summary["min_spacing_realized_m"] >= 500.0
    assert summary["peat_edge_auger_samples"] >= 1
    assert summary["matched_control_samples"] >= 1
    assert summary["srs_comparison"]["p1_capture_efficiency_vs_srs"] > 2.0
    assert all(samples["priority_tier"] != "EXCLUDED_PEAT")
    # Soil auger protocol must actually fire on peat-edge mineral plots!
    auger_plots = samples[samples["near_peat_edge_250m"]]
    assert any("Soil auger" in p for p in auger_plots["recommended_field_protocol"])

    # 100%-peat AOI must fail closed (0 samples, never place ARR plots on EXCLUDED_PEAT)
    peat_only = gdf[gdf["vvb_priority_tier"] == "EXCLUDED_PEAT"].copy()
    empty_s, empty_sum = pkg.design_vvb_targeted_sampling_plan(peat_only, n_samples=10)
    assert len(empty_s) == 0
    assert empty_sum["selected_samples"] == 0

    sens = pkg.evaluate_weight_ranking_sensitivity(gdf, n_samples=15, min_spacing_m=500.0)
    assert "pairwise_extremes" in sens
    assert "min_vvb_sample_set_jaccard" in sens


def test_raster_scaling_padded_edt_and_no_klhk_double_counting_synthetic(tmp_path: Path) -> None:
    """CAR-01/02/03/07 regression: verify int16 db100 SAR, int16 dm GEM-15, padded EDT, and KLHK 2010 union."""
    tri = _load_mod("m05_tri_scale", "modules/05_triangulation_audit/triangulation.py")

    # Write synthetic 20x20 rasters fully spanning the snapped 250 m grid around [350000..351000, 9839000..9840000]
    tr = from_origin(349_500.0, 9_840_500.0, 100.0, 100.0)
    s1_path = tmp_path / "s1_db100.tif"
    with rasterio.open(
        s1_path, "w", driver="GTiff", height=20, width=20, count=2, dtype="int16", crs="EPSG:32748", transform=tr, nodata=-32768
    ) as dst:
        dst.write(np.full((20, 20), -1500, dtype=np.int16), 1)
        dst.write(np.full((20, 20), -1400, dtype=np.int16), 2)
        dst.set_band_description(1, "VH_db100_2023")
        dst.set_band_description(2, "VH_db100_2024")

    topo_path = tmp_path / "gem15_dm.tif"
    with rasterio.open(
        topo_path, "w", driver="GTiff", height=20, width=20, count=3, dtype="int16", crs="EPSG:32748", transform=tr, nodata=-9999
    ) as dst:
        dst.write(np.full((20, 20), 85, dtype=np.int16), 1)   # 8.5 m
        dst.write(np.full((20, 20), 235, dtype=np.int16), 2)  # 23.5 m
        dst.write(np.full((20, 20), 150, dtype=np.int16), 3)  # 15.0 m nDSM (>8 m!)
        dst.set_band_description(1, "dtm_fused_dm")
        dst.set_band_description(2, "dsm_dm")
        dst.set_band_description(3, "ndsm_canopy_proxy_dm")

    # Road strictly OUTSIDE the AOI (100 m west of AOI border) -> padded EDT must see it (~100 m, not 25000 m!)
    aoi_wgs = gpd.GeoDataFrame(geometry=[box(350_000.0, 9_839_000.0, 351_000.0, 9_840_000.0)], crs="EPSG:32748").to_crs("EPSG:4326")
    bbox = [float(v) for v in aoi_wgs.total_bounds]
    osm = gpd.GeoDataFrame(
        {"network_type": ["road"]},
        geometry=[LineString([(349_900.0, 9_838_500.0), (349_900.0, 9_840_500.0)])],
        crs="EPSG:32748",
    ).to_crs("EPSG:4326")
    klhk_lc = gpd.GeoDataFrame(
        {"ID_Penutu4": [2010]},
        geometry=[box(350_000.0, 9_839_000.0, 351_000.0, 9_840_000.0)],
        crs="EPSG:32748",
    ).to_crs("EPSG:4326")

    grid, _ = tri.build_canonical_audit_grid_250m(
        bbox,
        cell_size_m=250.0,
        osm_network_gdf=osm,
        klhk_landcover_gdf=klhk_lc,
        sentinel1_path=s1_path,
        topography_path=topo_path,
    )
    assert grid["s1_vh_db"].notna().mean() > 0.9
    assert float(grid["s1_vh_db"].median()) == pytest.approx(-14.0, abs=0.2)
    assert float(grid["s1_vh_delta_db"].median()) == pytest.approx(1.0, abs=0.2)
    assert float(grid["gem15_elev_m"].median()) == pytest.approx(8.5, abs=0.2)
    assert float(grid["gem15_ndsm_m"].median()) == pytest.approx(15.0, abs=0.2)
    assert float(grid["anthropogenic_pct"].max()) <= 100.0
    # West-border cells must detect road ~100-200 m away outside AOI via padded EDT!
    assert float(grid["dist_to_road_m"].min()) < 300.0

    # MA-17: managed-forest proxy column follows Module 01 (KLHK Hutan Tanaman), not Perkebunan (2010)
    assert float(grid["managed_forest_proxy_pct"].max()) == 0.0
    klhk_hti = gpd.GeoDataFrame(
        {"ID_Penutu4": [2006], "KELAS_PL": ["Hutan Tanaman"]},
        geometry=[box(350_000.0, 9_839_000.0, 350_500.0, 9_840_000.0)],
        crs="EPSG:32748",
    ).to_crs("EPSG:4326")
    grid_hti, _ = tri.build_canonical_audit_grid_250m(bbox, cell_size_m=250.0, klhk_landcover_gdf=klhk_hti)
    full = grid_hti["managed_forest_proxy_pct"] > 99.0
    assert full.sum() == 8 and float(grid_hti.loc[full, "area_ha"].sum()) == pytest.approx(50.0)


def test_upstream_rollup_uncertainty_zero_cap_and_truthiness(tmp_path: Path) -> None:
    """CAR-05 regression: missing module caps compliance; VM0047 Eq. (28) UNC_t passed through (None without field plots, 0.0 preserved)."""
    pkg = _load_mod("m05_pkg_t2", "modules/05_triangulation_audit/audit_package.py")

    m01_dir = tmp_path / "01_boundaries_eligibility"
    m02_dir = tmp_path / "02_eo_biophysical"
    m01_dir.mkdir(parents=True)
    m02_dir.mkdir(parents=True)
    (m01_dir / "twin_track_report.json").write_text(
        json.dumps(
            {
                "module_id": "01_boundaries_eligibility",
                "project_id": "TEST-01",
                "generated_at_utc": "2026-01-01T00:00:00+00:00",
                "claim": {"compliance_level": "audit_ready", "metrics": {"eligible_mineral_arr_ha": 0.0}},
                "stress_test": {"checks": [{"check_id": "ST-01-A", "status": "PASS", "attack_vector": "a", "interpretation": "ok"}]},
            }
        ),
        encoding="utf-8",
    )
    (m02_dir / "twin_track_report.json").write_text(
        json.dumps(
            {
                "module_id": "02_eo_biophysical",
                "project_id": "TEST-01",
                "generated_at_utc": "2026-01-01T00:00:00+00:00",
                "claim": {
                    "compliance_level": "screening_proxy",
                    "metrics": {
                        "olofsson_reference_source": "unverified_synthetic_demo",
                        "vm0047_uncertainty_eq28": {
                            "status": "not_computable_no_field_plots",
                            "unc_t_pct": None,
                            "area_uncertainty_pct": 0.0,
                            "performance_benchmark_uncertainty_pct": 0.0,
                        },
                        "performance_benchmark": {
                            "pb_t": 1.0,
                            "z": 0.81,
                            "pathway": "a_not_significant_pb_equals_1",
                            "status": "insufficient_data",
                            "removals_creditable_under_eq32": False,
                        },
                        "eo_uncertainty_diagnostics_not_vm0047": {
                            "olofsson_area_rel_uncertainty_pct": 10.0,
                            "si_slope_difference_rel_halfwidth_90pct": 102.0,
                        },
                    },
                },
                "stress_test": {"checks": [{"check_id": "ST-02-B", "status": "FAIL", "attack_vector": "b", "interpretation": "fail"}]},
            }
        ),
        encoding="utf-8",
    )

    up = pkg.aggregate_upstream_reports(tmp_path, expected_project_id="TEST-01", repo_root=tmp_path)
    # Missing Modules 03 & 04 must cap inherited compliance at forensic_signal
    assert up["inherited_portfolio_compliance_level"] == "forensic_signal"
    assert not any(":/" in h["report_path"] or ":\\" in h["report_path"] for h in up["upstream_hashes"].values())

    # VM0047 v1.1 Sec. 8.5.1 Eq. (28): no field plots -> no deduction may be synthesised from the
    # Olofsson area or SI noise diagnostics (VM0047 sets area and PB uncertainty to zero).
    ub = pkg.build_integrated_uncertainty_budget(up["loaded_reports"])
    stat = ub["statistical_uncertainty_vm0047"]
    assert stat["status"] == "not_computable_no_field_plots"
    assert stat["unc_t_pct"] is None and stat["vm0047_sec85_deduction_pct"] is None
    assert stat["conservative_multiplier"] is None
    assert stat["area_uncertainty_pct"] == 0.0 and stat["performance_benchmark_uncertainty_pct"] == 0.0
    assert stat["performance_benchmark_pb_t"] == 1.0 and stat["removals_creditable_under_eq32"] is False
    assert ub["eo_uncertainty_diagnostics_not_vm0047"]["si_slope_difference_rel_halfwidth_90pct"] == 102.0
    assert all(r["status_tag"] == "hypothetical_sensitivity_only" for r in ub["hypothetical_calibration_sensitivity"])

    # A computed UNC_t of 0.0 must NOT be lost to a truthiness fallback; 100% passes through unchanged.
    m02_metrics = up["loaded_reports"]["02_eo_biophysical"]["claim"]["metrics"]
    m02_metrics["vm0047_uncertainty_eq28"] = {"status": "computed", "unc_t_pct": 0.0}
    ub0 = pkg.build_integrated_uncertainty_budget(up["loaded_reports"])
    assert ub0["statistical_uncertainty_vm0047"]["unc_t_pct"] == 0.0
    assert ub0["statistical_uncertainty_vm0047"]["conservative_multiplier"] == 1.0
    m02_metrics["vm0047_uncertainty_eq28"] = {"status": "computed", "unc_t_pct": 100.0,
                                              "crediting_blocked_halfwidth_exceeds_100pct": True}
    ub100 = pkg.build_integrated_uncertainty_budget(up["loaded_reports"])
    assert ub100["statistical_uncertainty_vm0047"]["vm0047_sec85_deduction_pct"] == 100.0
    assert ub100["statistical_uncertainty_vm0047"]["conservative_multiplier"] == 0.0


def test_live_offline_jambi_module_05_end_to_end(tmp_path: Path) -> None:
    """Offline integration test running hardened Module 05 against bundled Jambi `data/` and upstream outputs."""
    kh_file = REPO_ROOT / "data" / "socio" / "kawasan_hutan_2025.parquet"
    if not kh_file.exists():
        pytest.skip("Bundled Jambi data not staged.")

    runner = _load_mod("m05_runner_live", "modules/05_triangulation_audit/run.py")
    envelope = runner.run_module_05(
        REPO_ROOT / "config" / "project_template.yaml",
        output_dir=tmp_path,
    )
    validate_against_schema(envelope, REPO_ROOT / "config" / "schemas" / "stress_test_schema.json")
    assert envelope["module_id"] == "05_triangulation_audit"
    assert envelope["claim"]["compliance_level"] == "forensic_signal"

    grid = gpd.read_parquet(tmp_path / "triangulation_grid_250m.parquet")
    assert 7_500 <= len(grid) <= 10_500
    # CAR-01 & CAR-02 physical range guards on live Jambi grid
    assert grid["s1_vh_db"].notna().mean() > 0.95
    assert -25.0 <= float(grid["s1_vh_db"].median()) <= -8.0
    assert 0.0 <= float(grid["gem15_elev_m"].median()) <= 25.0
    assert 0.0 <= float(grid["gem15_ndsm_m"].max()) <= 50.0
    assert float(grid["anthropogenic_pct"].max()) <= 100.0

    # VVB sampling quality guards (P1 capture > 1.0x SRS, peat-edge auger covered, zero peat plots)
    samples = gpd.read_parquet(tmp_path / "vvb_field_sampling_plan.parquet")
    assert len(samples) == 30
    assert all(samples["priority_tier"] != "EXCLUDED_PEAT")
    samp_sum = envelope["claim"]["metrics"]["vvb_sampling_summary"]
    assert samp_sum["peat_edge_auger_samples"] >= 1
    assert samp_sum["srs_comparison"]["p1_capture_efficiency_vs_srs"] > 1.0

    # DP-01 / CAR-06 path hygiene guard: ZERO local machine paths in audit_manifest.json!
    manifest_text = (tmp_path / "audit_manifest.json").read_text(encoding="utf-8")
    for forbidden in ("C:/Users/", "C:\\Users\\", "/Users/", "/home/"):
        assert forbidden not in manifest_text
    manifest = json.loads(manifest_text)
    assert manifest["config_lineage"]["data_manifest_verified"] is True
    assert len(manifest["direct_inputs"]) >= 12
    assert "twin_track_report" in manifest["output_artifacts"]
