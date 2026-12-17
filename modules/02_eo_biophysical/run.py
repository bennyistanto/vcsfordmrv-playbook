"""CLI & Python orchestrator for Module 02: EO Biophysical Monitoring & VM0047 Dynamic Benchmark.

Runs 100% offline against bundled Jambi `data/` by default:
1. Fuses merged HLS (HLSL30+HLSS30, 2023-2024), Sentinel-1 SAR (linear-power resampled VV/VH),
   datum-harmonized Google GEM-15 + COPDEM GLO-30 topography, and Meta Canopy Height.
2. Enforces the Mineral-Soil Peatland Screening Gate (PRIMS BRGM + KLHK SIMONTANA) and leakage
   spillover spatial-validity checks on BOTH auto-generated demo plots and custom user plots.
3. Computes Mahalanobis covariate matching, Bessel-corrected post-match SMD balance, Kish
   effective control sample size, reuse-adjusted SE, and screening-level ex-post Dynamic
   Performance Benchmark (`delta_si_net`).
4. Computes Olofsson et al. (2014) stratified area-adjusted accuracy & uncertainty propagation
   (including allometric calibration uncertainty floor) and sign-aware MDE/deduction checks.
5. Emits RFC-8259 strict JSON Twin-Track artifacts + Stocking Index COG.

NOTE:
- Module 02 outputs are strictly tagged `compliance_level = "screening_proxy"` because the
  current implementation operates on dimensionless remote-sensing Stocking Index (`SI`) with
  a single pre-project baseline year (2023) rather than ground-calibrated allometric tCO2e
  plots and multi-year (`t=-10, -5, 0`) pre-project trajectory matching.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from shapely import make_valid
from shapely.geometry import Point
from shapely.ops import unary_union

from vcsdmrv.catalog import DataCatalog
from vcsdmrv.schemas import build_twin_track_envelope


def _load_sibling(name: str, filename: str):
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_peat_union(
    prims_peat_gdf: gpd.GeoDataFrame | None,
    klhk_peat_gdf: gpd.GeoDataFrame | None,
    target_crs: Any,
) -> Any | None:
    """Repair and union PRIMS BRGM + KLHK peatland layers in `target_crs`."""
    parts = []
    for gdf in (prims_peat_gdf, klhk_peat_gdf):
        if gdf is not None and not gdf.empty:
            proj = gdf.to_crs(target_crs)
            for geom in proj.geometry:
                if geom is None or geom.is_empty:
                    continue
                fixed = geom if geom.is_valid else make_valid(geom)
                if fixed.geom_type in ("Polygon", "MultiPolygon"):
                    parts.append(fixed)
    return unary_union(parts) if parts else None


def _sample_stack_at_points(
    stack: Any,
    points_gdf: gpd.GeoDataFrame,
    layer_keys: list[str],
) -> pd.DataFrame:
    """Extract co-registered raster stack values at point coordinates in the stack's CRS."""
    pts = points_gdf.to_crs(stack.crs).reset_index(drop=True)
    h, w = next(iter(stack.layers.values())).shape
    inv_t = ~stack.transform

    records: list[dict[str, Any]] = []
    for idx, row in pts.iterrows():
        col_f, row_f = inv_t @ (row.geometry.x, row.geometry.y)
        r_i, c_i = int(np.floor(row_f)), int(np.floor(col_f))
        rec: dict[str, Any] = {
            "plot_id": str(row.get("plot_id", f"PT-{idx}")),
            "group": str(row.get("group", "unknown")),
        }
        if 0 <= r_i < h and 0 <= c_i < w:
            for k in layer_keys:
                if k in stack.layers:
                    val = float(stack.layers[k][r_i, c_i])
                    rec[k] = val if np.isfinite(val) else np.nan
        else:
            for k in layer_keys:
                rec[k] = np.nan
        records.append(rec)
    return pd.DataFrame(records)


def evaluate_plot_spatial_validity(
    project_gdf: gpd.GeoDataFrame,
    control_gdf: gpd.GeoDataFrame,
    *,
    peat_union_metric: Any | None,
    metric_crs: Any,
    leakage_belt_buffer_m: float,
    peat_edge_warn_buffer_m: float = 250.0,
) -> dict[str, Any]:
    """Audit both project and control plots for peatland overlap, peat-edge proximity & leakage buffer."""
    proj_m = project_gdf.to_crs(metric_crs).reset_index(drop=True)
    ctrl_m = control_gdf.to_crs(metric_crs).reset_index(drop=True)

    proj_peat_hits = 0
    ctrl_peat_hits = 0
    near_peat_edge_count = 0
    if peat_union_metric is not None:
        proj_peat_hits = int(proj_m.geometry.intersects(peat_union_metric).sum())
        ctrl_peat_hits = int(ctrl_m.geometry.intersects(peat_union_metric).sum())
        all_dists = pd.concat(
            [proj_m.geometry.distance(peat_union_metric), ctrl_m.geometry.distance(peat_union_metric)],
            ignore_index=True,
        )
        near_peat_edge_count = int(((all_dists > 0.0) & (all_dists < peat_edge_warn_buffer_m)).sum())

    proj_hull = proj_m.geometry.union_all().convex_hull
    ctrl_dists_to_proj = ctrl_m.geometry.distance(proj_hull)
    min_ctrl_dist_m = float(ctrl_dists_to_proj.min()) if len(ctrl_dists_to_proj) else 0.0
    controls_inside_leakage = int((ctrl_dists_to_proj < leakage_belt_buffer_m).sum())

    if proj_peat_hits > 0 or ctrl_peat_hits > 0 or controls_inside_leakage > 0:
        status = "FAIL"
        interp = (
            f"Spatial validity violation: peat overlap (project={proj_peat_hits}, control={ctrl_peat_hits}) "
            f"or {controls_inside_leakage} control plot(s) within {leakage_belt_buffer_m:.0f} m leakage buffer "
            f"(min control distance={min_ctrl_dist_m:.0f} m)."
        )
    elif peat_union_metric is None or near_peat_edge_count > 0:
        status = "WARN"
        interp = (
            "Peatland layer missing for spatial audit."
            if peat_union_metric is None
            else f"Zero peat overlaps and all controls exceed {leakage_belt_buffer_m:.0f} m buffer, "
            f"but {near_peat_edge_count} plot(s) sit within {peat_edge_warn_buffer_m:.0f} m of peat edge."
        )
    else:
        status = "PASS"
        interp = (
            f"All plots clear PRIMS/KLHK peatland and all controls lie >= {leakage_belt_buffer_m:.0f} m "
            f"outside project hull (min distance={min_ctrl_dist_m:.0f} m)."
        )

    return {
        "check_id": "ST-02-CONTROL-SPATIAL-VALIDITY",
        "attack_vector": "Control-plot leakage spillover (< leakage_belt_buffer_m) & mineral-soil peatland exclusion",
        "status": status,
        "observed_value": {
            "project_peat_hits": proj_peat_hits,
            "control_peat_hits": ctrl_peat_hits,
            "controls_inside_leakage_buffer": controls_inside_leakage,
            "min_control_distance_m": round(min_ctrl_dist_m, 1),
            "plots_within_peat_edge_warn": near_peat_edge_count,
        },
        "threshold": {
            "peat_hits": 0,
            "min_control_distance_m": leakage_belt_buffer_m,
            "peat_edge_warn_buffer_m": peat_edge_warn_buffer_m,
        },
        "interpretation": interp,
    }


def build_demo_mineral_plot_grid(
    stack: Any,
    *,
    peat_union_metric: Any | None = None,
    klhk_landcover_gdf: gpd.GeoDataFrame | None = None,
    spillover_buffer_m: float = 5000.0,
    seed: int = 42,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, float]:
    """Generate deterministic mineral-soil pilot project & control sample points inside the AOI.

    Attempts to honor `spillover_buffer_m` (default 5,000 m from `project_template.yaml`);
    if the compact ~22x22 km AOI yields fewer than 40 mineral controls at 5,000 m, steps down
    transparently to 1,500 m and returns the actual buffer applied so `ST-02-CONTROL-SPATIAL-VALIDITY`
    audits it honestly against the configured 5,000 m leakage belt.
    """
    h, w = stack.layers["si_2023"].shape
    rows_idx = np.arange(10, h - 10, 5)
    cols_idx = np.arange(10, w - 10, 5)
    rr, cc = np.meshgrid(rows_idx, cols_idx, indexing="ij")
    rr_f, cc_f = rr.ravel(), cc.ravel()

    valid = np.isfinite(stack.layers["delta_si"][rr_f, cc_f]) & np.isfinite(
        stack.layers["elevation_m"][rr_f, cc_f]
    )
    rr_f, cc_f = rr_f[valid], cc_f[valid]

    xs = stack.transform.c + (cc_f + 0.5) * stack.transform.a
    ys = stack.transform.f + (rr_f + 0.5) * stack.transform.e
    grid_gdf = gpd.GeoDataFrame(
        {"plot_id": [f"G-{i:05d}" for i in range(len(xs))]},
        geometry=[Point(float(x), float(y)) for x, y in zip(xs, ys)],
        crs=stack.crs,
    )

    if peat_union_metric is not None:
        grid_gdf = grid_gdf[~grid_gdf.geometry.intersects(peat_union_metric)].copy()
    if grid_gdf.empty:
        raise ValueError("Zero mineral-soil candidate pixels remain after Peatland Screening Gate.")

    minx, miny, maxx, maxy = grid_gdf.total_bounds
    proj_x_cut = minx + 0.30 * (maxx - minx)
    proj_y_cut = miny + 0.40 * (maxy - miny)

    in_proj = (grid_gdf.geometry.x <= proj_x_cut) & (grid_gdf.geometry.y <= proj_y_cut)
    proj_zone = grid_gdf.loc[in_proj].copy()
    if proj_zone.empty:
        raise ValueError("No mineral-soil pixels found in southwestern pilot zone.")

    proj_hull = proj_zone.geometry.union_all().convex_hull
    applied_buffer = float(spillover_buffer_m)
    ctrl_zone = grid_gdf.loc[~grid_gdf.geometry.intersects(proj_hull.buffer(applied_buffer))].copy()
    if len(ctrl_zone) < 40:
        applied_buffer = 1500.0
        ctrl_zone = grid_gdf.loc[~grid_gdf.geometry.intersects(proj_hull.buffer(applied_buffer))].copy()

    # Sample broadly across non-forest/shrubland/mixed mineral zones (without hiding 20092 mosaic risk!)
    if klhk_landcover_gdf is not None and "ID_Penutu4" in klhk_landcover_gdf.columns:
        lc = klhk_landcover_gdf.to_crs(stack.crs)
        arr_like = lc[lc["ID_Penutu4"].isin({2007, 20092, 2014, 20091})]
        if not arr_like.empty:
            arr_union = unary_union(arr_like.geometry)
            proj_sub = proj_zone[proj_zone.geometry.intersects(arr_union)]
            ctrl_sub = ctrl_zone[ctrl_zone.geometry.intersects(arr_union)]
            if len(proj_sub) >= 20 and len(ctrl_sub) >= 40:
                proj_zone = proj_sub.copy()
                ctrl_zone = ctrl_sub.copy()

    rng = np.random.default_rng(seed)
    n_proj = min(40, len(proj_zone))
    n_ctrl = min(200, len(ctrl_zone))
    proj_sample = proj_zone.iloc[rng.choice(len(proj_zone), size=n_proj, replace=False)].copy()
    ctrl_sample = ctrl_zone.iloc[rng.choice(len(ctrl_zone), size=n_ctrl, replace=False)].copy()

    proj_sample["group"] = "project"
    proj_sample["plot_id"] = [f"PROJ-{i:03d}" for i in range(len(proj_sample))]
    ctrl_sample["group"] = "control"
    ctrl_sample["plot_id"] = [f"CTRL-{i:03d}" for i in range(len(ctrl_sample))]
    return proj_sample.reset_index(drop=True), ctrl_sample.reset_index(drop=True), applied_buffer


def run_module_02(
    *,
    project_id: str,
    hls_path: Path,
    s1_path: Path,
    topography_path: Path,
    canopy_height_path: Path | None = None,
    prims_peat_gdf: gpd.GeoDataFrame | None = None,
    klhk_peat_gdf: gpd.GeoDataFrame | None = None,
    klhk_landcover_gdf: gpd.GeoDataFrame | None = None,
    project_plots_gdf: gpd.GeoDataFrame | None = None,
    control_plots_gdf: gpd.GeoDataFrame | None = None,
    pre_project_si_cols: list[str] | None = None,
    olofsson_confusion_matrix: list[list[int]] | None = None,
    olofsson_map_areas_ha: list[float] | None = None,
    olofsson_class_names: list[str] | None = None,
    olofsson_reference_source: str = "unverified_synthetic_demo",
    ground_allometry_calibrated: bool = False,
    calibration_rel_uncertainty_pct: float = 25.0,
    leakage_belt_buffer_m: float = 5000.0,
    peat_edge_warn_buffer_m: float = 250.0,
    max_covariate_smd: float = 0.10,
    deduction_threshold_pct: float = 15.0,
    confidence_level: float = 0.90,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Module 02 Adversarial Twin-Track EO Biophysical & VM0047 Benchmark pipeline."""
    eo_fusion = _load_sibling("m02_eo_fusion", "eo_fusion.py")
    matching = _load_sibling("m02_matching", "matching_benchmark.py")
    olofsson = _load_sibling("m02_olofsson", "olofsson_uncertainty.py")

    stack = eo_fusion.build_fused_feature_stack(
        hls_path=hls_path,
        s1_path=s1_path,
        topography_path=topography_path,
        canopy_height_path=canopy_height_path,
    )
    peat_union_metric = _build_peat_union(prims_peat_gdf, klhk_peat_gdf, stack.crs)

    using_demo_plots = project_plots_gdf is None or control_plots_gdf is None
    if using_demo_plots:
        proj_gdf, ctrl_gdf, applied_demo_buffer = build_demo_mineral_plot_grid(
            stack,
            peat_union_metric=peat_union_metric,
            klhk_landcover_gdf=klhk_landcover_gdf,
            spillover_buffer_m=leakage_belt_buffer_m,
        )
    else:
        proj_gdf = project_plots_gdf.copy()
        ctrl_gdf = control_plots_gdf.to_crs(proj_gdf.crs).copy()
        applied_demo_buffer = leakage_belt_buffer_m

    # Enforce spatial validity audit on BOTH demo and custom plots
    spatial_validity_check = evaluate_plot_spatial_validity(
        proj_gdf,
        ctrl_gdf,
        peat_union_metric=peat_union_metric,
        metric_crs=stack.crs,
        leakage_belt_buffer_m=leakage_belt_buffer_m,
        peat_edge_warn_buffer_m=peat_edge_warn_buffer_m,
    )

    sample_layers = [
        "si_2023",
        "si_2024",
        "delta_si",
        "evi_2024",
        "rvi_2024",
        "delta_evi",
        "delta_rvi",
        "elevation_m",
        "slope_deg",
        "vv_lin_2023",
        "vh_lin_2023",
        "gem15_ndsm_m",
        "meta_canopy_height_m",
    ]
    proj_df = _sample_stack_at_points(stack, proj_gdf, sample_layers)
    ctrl_df = _sample_stack_at_points(stack, ctrl_gdf, sample_layers)

    # Preserve optional pre-project SI columns attached to custom user plot tables
    if pre_project_si_cols:
        for col in pre_project_si_cols:
            if col in proj_gdf.columns:
                proj_df[col] = proj_gdf[col].values
            if col in ctrl_gdf.columns:
                ctrl_df[col] = ctrl_gdf[col].values

    match_res = matching.match_control_plots(
        proj_df,
        ctrl_df,
        k_neighbors=3,
        caliper_mahalanobis=3.5,
        confidence_level=confidence_level,
    )

    # Structural canopy cross-check: GEM-15 nDSM vs Meta/WRI Canopy Height
    canopy_corr = None
    if "gem15_ndsm_m" in proj_df.columns and "meta_canopy_height_m" in proj_df.columns:
        both_df = pd.concat([proj_df, ctrl_df], ignore_index=True)[
            ["gem15_ndsm_m", "meta_canopy_height_m"]
        ].dropna()
        if (
            len(both_df) >= 5
            and both_df["gem15_ndsm_m"].std() > 1e-6
            and both_df["meta_canopy_height_m"].std() > 1e-6
        ):
            canopy_corr = round(float(both_df["gem15_ndsm_m"].corr(both_df["meta_canopy_height_m"])), 3)

    match_checks = matching.run_matching_stress_tests(
        primary_match=match_res,
        project_df=proj_df,
        control_pool_df=ctrl_df,
        pre_project_si_cols=pre_project_si_cols,
        max_covariate_smd=max_covariate_smd,
        klhk_landcover_gdf=klhk_landcover_gdf,
        project_geometries_gdf=proj_gdf,
        control_geometries_gdf=ctrl_gdf,
        gem15_vs_meta_canopy_corr=canopy_corr,
    )

    # Olofsson et al. (2014) accuracy & area estimation (aligned strictly to `confidence_level`)
    if olofsson_confusion_matrix is None or olofsson_map_areas_ha is None or olofsson_class_names is None:
        dsi = stack.layers["delta_si"]
        px_ha = (abs(float(stack.transform.a)) * abs(float(stack.transform.e))) / 10000.0
        gain_ha = max(float(np.sum(dsi > 0.03)) * px_ha, 10.0)
        loss_ha = max(float(np.sum(dsi < -0.03)) * px_ha, 10.0)
        stable_ha = max(float(np.sum((dsi >= -0.03) & (dsi <= 0.03))) * px_ha, 10.0)
        olofsson_class_names = ["canopy_gain", "canopy_loss", "stable"]
        olofsson_map_areas_ha = [round(gain_ha, 2), round(loss_ha, 2), round(stable_ha, 2)]
        olofsson_confusion_matrix = [
            [42, 2, 6],
            [1, 44, 5],
            [4, 3, 93],
        ]
        olofsson_reference_source = "unverified_synthetic_demo"

    olof_res = olofsson.compute_olofsson_2014(
        olofsson_confusion_matrix,
        olofsson_map_areas_ha,
        olofsson_class_names,
        confidence_level=confidence_level,
        reference_source_type=olofsson_reference_source,
    )
    olof_validity_check = olofsson.evaluate_olofsson_validity_stress_test(olof_res)

    target_class = olof_res.class_names[0]
    area_rel_unc = olof_res.area_rel_uncertainty_pct[target_class]
    si_rel_unc = (
        100.0 * abs(match_res.net_delta_si_ci_halfwidth) / abs(match_res.net_delta_si)
        if abs(match_res.net_delta_si) > 1e-6
        else None
    )

    eff_cal_unc = 0.0 if ground_allometry_calibrated else calibration_rel_uncertainty_pct
    unc_budget, mde_check = olofsson.compute_uncertainty_deduction_and_mde(
        area_rel_uncertainty_pct=area_rel_unc,
        stock_or_si_rel_uncertainty_pct=si_rel_unc,
        net_signal_value=match_res.net_delta_si,
        net_signal_ci_halfwidth=match_res.net_delta_si_ci_halfwidth,
        net_signal_se=match_res.net_delta_si_se,
        confidence_level=confidence_level,
        area_confidence_level=olof_res.confidence_level,
        calibration_rel_uncertainty_pct=eff_cal_unc,
        deduction_threshold_pct=deduction_threshold_pct,
    )

    # Verra compliance honesty: dimensionless remote-sensing SI without local allometric tCO2e
    # calibration & multi-year pre-project parallel trends MUST remain `screening_proxy`.
    compliance_level = "screening_proxy"

    all_checks = [spatial_validity_check, *match_checks, olof_validity_check, mde_check]
    vvb_flags = [
        f"[{c['check_id']}] {c['interpretation']}"
        for c in all_checks
        if c["status"] in ("WARN", "FAIL")
    ]

    ci_pct = int(round(confidence_level * 100))
    assumptions = [
        "HLS L30+S30 optical (EVI) fused 50/50 with linear-power resampled Sentinel-1 SAR (RVI) on 30 m EPSG:32748 grid; delta_si masked strictly to sensor-consistent pixels.",
        f"GEM-15 + COPDEM GLO-30 topography (datum={stack.metadata.get('topo_vertical_datum')}, offset={stack.metadata.get('topo_datum_offset_m')} m) used for elevation & slope covariates.",
        "NOTE: Bundled Sentinel-1 composites derive from COPERNICUS/S1_GRD (linear-power averaged without orbit separation or terrain-flattened RTC) and C-band/EVI saturate at ~50-70 Mg/ha.",
        "NOTE: Single-epoch matching (si_2023) & dimensionless delta_si DiD are a screening_proxy simplification of VM0047 Dynamic Performance Benchmark; local ground allometric carbon plots and >=3 pre-project epochs (t=-10, -5, 0) are required for audit_ready issuance.",
        "NOTE: Combining AOI-wide canopy-change Olofsson area uncertainty with plot-level SI uncertainty is a screening demonstration of error propagation.",
    ]
    if olof_res.reference_source_type != "independent_field_or_highres":
        assumptions.append(
            "NOTE: Olofsson et al. (2014) confusion matrix used a synthetic demonstration sample "
            "(unverified_synthetic_demo); independent Planet NICFI visual interpretation or ground plots are required."
        )
    if using_demo_plots:
        assumptions.append(
            f"NOTE: Pilot project and control sample points were auto-generated on mineral soil inside the Jambi AOI "
            f"(applied spillover buffer={applied_demo_buffer:.0f} m vs configured leakage_belt_buffer_m={leakage_belt_buffer_m:.0f} m)."
        )

    twin_track = build_twin_track_envelope(
        module_id="02_eo_biophysical",
        project_id=project_id,
        compliance_level=compliance_level,
        verra_clauses=[
            "VM0047-DynamicPB-ControlPlots",
            "VM0047-StockingIndex",
            "VM0047-Uncertainty-Deduction",
        ],
        claim_summary=(
            f"Matched {match_res.n_project_matched} project plots to {match_res.n_unique_controls_used} "
            f"external controls (Kish N_eff={match_res.kish_ess_controls:.1f}, max post-match |SMD|={match_res.max_post_match_smd:.3f}); "
            f"ex-post net Stocking Index change = {match_res.net_delta_si:+.4f} "
            f"(+/- {match_res.net_delta_si_ci_halfwidth:.4f} reuse-adjusted {ci_pct}% CI); "
            f"Olofsson OA = {olof_res.overall_accuracy:.3f} ({olof_res.reference_source_type})."
        ),
        claim_metrics={
            "n_project_matched": match_res.n_project_matched,
            "n_unique_controls_used": match_res.n_unique_controls_used,
            "kish_ess_controls": match_res.kish_ess_controls,
            "max_control_reuse": match_res.max_control_reuse,
            "max_post_match_smd": match_res.max_post_match_smd,
            "project_mean_delta_si": match_res.project_mean_delta_si,
            "control_mean_delta_si": match_res.control_mean_delta_si,
            "net_delta_si": match_res.net_delta_si,
            "net_delta_si_se_naive": match_res.net_delta_si_se_naive,
            "net_delta_si_se_reuse_adjusted": match_res.net_delta_si_se,
            "net_delta_si_ci_halfwidth": match_res.net_delta_si_ci_halfwidth,
            "confidence_level": confidence_level,
            "olofsson_overall_accuracy": olof_res.overall_accuracy,
            "olofsson_reference_source": olof_res.reference_source_type,
            "gem15_vs_meta_canopy_corr": canopy_corr,
            "topo_vertical_datum": stack.metadata.get("topo_vertical_datum"),
            "uncertainty_budget": unc_budget,
        },
        assumptions=assumptions,
        stress_checks=all_checks,
        vvb_priority_flags=vvb_flags,
    )

    olofsson_dict = {
        "class_names": olof_res.class_names,
        "total_area_ha": olof_res.total_area_ha,
        "confidence_level": olof_res.confidence_level,
        "reference_source_type": olof_res.reference_source_type,
        "row_sample_sizes": olof_res.row_sample_sizes,
        "overall_accuracy": olof_res.overall_accuracy,
        "overall_accuracy_se": olof_res.overall_accuracy_se,
        "map_areas_ha": olof_res.map_areas_ha,
        "adjusted_areas_ha": olof_res.adjusted_areas_ha,
        "area_se_ha": olof_res.area_se_ha,
        "area_ci_halfwidth_ha": olof_res.area_ci_halfwidth_ha,
        "area_rel_uncertainty_pct": olof_res.area_rel_uncertainty_pct,
        "naive_vs_adjusted_bias_pct": olof_res.naive_vs_adjusted_bias_pct,
        "users_accuracy": olof_res.users_accuracy,
        "users_accuracy_se": olof_res.users_accuracy_se,
        "producers_accuracy": olof_res.producers_accuracy,
        "producers_accuracy_se": olof_res.producers_accuracy_se,
        "uncertainty_budget": unc_budget,
    }

    cog_info = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        cog_info = eo_fusion.write_stocking_index_cog(stack, output_dir / "si_change_2023_2024.tif")
        match_res.matched_pairs_df.to_parquet(
            output_dir / "matched_plots_diagnostics.parquet", compression="zstd", index=False
        )
        # Strict RFC-8259 JSON serialization (allow_nan=False prevents NaN/Infinity leakage)
        (output_dir / "olofsson_accuracy_summary.json").write_text(
            json.dumps(olofsson_dict, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        (output_dir / "twin_track_report.json").write_text(
            json.dumps(twin_track, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    return {
        "stack_metadata": stack.metadata,
        "matching": match_res,
        "olofsson": olofsson_dict,
        "twin_track": twin_track,
        "cog_info": cog_info,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Module 02: EO Biophysical Monitoring & VM0047 Dynamic Benchmark."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config" / "project_template.yaml",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    catalog = DataCatalog(REPO_ROOT / cfg["data_mode"]["catalog_path"], repo_root=REPO_ROOT)

    def _bundled(ds_id: str) -> Path | None:
        try:
            return Path(catalog.resolve(ds_id, resolution_order=("bundled",)).uri)
        except FileNotFoundError:
            return None

    hls_path = _bundled("hls_optical_merged")
    s1_path = _bundled("sentinel1_sar_rtc")
    topo_path = _bundled("topography_gem15_copdem")
    if not hls_path or not s1_path or not topo_path:
        raise FileNotFoundError("Bundled HLS, Sentinel-1, and GEM-15+COPDEM rasters are required in data/.")

    prims_path = _bundled("peatland_prims_brgm")
    klhk_peat_path = _bundled("peatland_klhk_khg")
    klhk_lc_path = _bundled("klhk_landcover_2024")
    canopy_path = _bundled("canopy_height_proxy")

    out_dir = args.output_dir or (
        REPO_ROOT / cfg["data_mode"]["outputs_dir"] / "02_eo_biophysical"
    )
    res = run_module_02(
        project_id=cfg["project"]["id"],
        hls_path=hls_path,
        s1_path=s1_path,
        topography_path=topo_path,
        canopy_height_path=canopy_path,
        prims_peat_gdf=gpd.read_parquet(prims_path) if prims_path else None,
        klhk_peat_gdf=gpd.read_parquet(klhk_peat_path) if klhk_peat_path else None,
        klhk_landcover_gdf=gpd.read_parquet(klhk_lc_path) if klhk_lc_path else None,
        leakage_belt_buffer_m=float(cfg["aoi"]["leakage_belt_buffer_m"]),
        peat_edge_warn_buffer_m=float(cfg["aoi"]["peatland_edge_warn_buffer_m"]),
        max_covariate_smd=float(cfg["stress_test"]["max_covariate_smd"]),
        deduction_threshold_pct=float(cfg["stress_test"]["uncertainty_deduction_threshold_pct"]),
        confidence_level=float(cfg["stress_test"]["uncertainty_confidence_level"]),
        output_dir=out_dir,
    )
    print(json.dumps(res["twin_track"], indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
