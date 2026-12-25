"""CLI & Python orchestrator for Module 02: EO monitoring and the VM0047 v1.1 performance benchmark.

Runs offline against bundled Jambi `data/` by default:
1. Fuses merged HLS (HLSL30+HLSS30, 2023-2024), Sentinel-1 GRD sigma0 (`COPERNICUS/S1_GRD`,
   linear-power resampled VV/VH; not terrain-flattened RTC), GEM-15 + COPDEM GLO-30 topography,
   and Meta Canopy Height.
2. Enforces the mineral-soil peatland screening gate (PRIMS BRGM + KLHK) and the playbook 5 km
   leakage-belt rule for controls (a playbook safeguard, not a VM0047 Table A1 factor).
3. VM0047 v1.1 Appendix 1, A1.4: Mahalanobis k-NN optimal matching WITHOUT replacement (Step 2),
   Eq. (A1) control weights, Eq. (A2) SDM balance (Step 3), WLS SI slopes Eqs. (A3)-(A6), Z test
   Eq. (A7) and PB_t Eq. (A8) (Steps 5-6). Table A1 / Table A2 data gaps are reported explicitly.
4. VM0047 v1.1 Section 8.5.1 Eq. (28) uncertainty: needs field-plot stock change; reported as not
   computable when no field data exist. Olofsson et al. (2014) area accuracy (95% CI) and SI slope
   noise are reported only as labelled diagnostics, never as the VM0047 deduction.
5. Emits RFC-8259 strict JSON claim and stress-test reports + Stocking Index COG.

NOTE:
- Outputs are tagged `compliance_level = "screening_proxy"`: the SI is an uncalibrated EVI/RVI
  composite, the bundled data hold one pre-project SI epoch (2023) where Table A2 needs three, and
  there are no field plots for Eq. (28). Project/control plots in the default run are
  auto-generated demonstration points, and the Olofsson confusion matrix is a synthetic demo.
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
            else f"No plot overlaps peat and all controls lie beyond the {leakage_belt_buffer_m:.0f} m buffer, "
            f"but {near_peat_edge_count} project or control plot(s) lie within {peat_edge_warn_buffer_m:.0f} m of the peat edge."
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


def _sample_class_raster(path: Path, points_gdf: gpd.GeoDataFrame, band: int = 1) -> pd.Series:
    """Nearest-pixel class value at each point (NaN outside the raster)."""
    import rasterio

    with rasterio.open(path) as src:
        pts = points_gdf.to_crs(src.crs)
        vals = np.full(len(pts), np.nan, dtype=np.float32)
        inv = ~src.transform
        arr = src.read(band)
        for i, g in enumerate(pts.geometry):
            c, r = inv * (g.x, g.y)
            r_i, c_i = int(np.floor(r)), int(np.floor(c))
            if 0 <= r_i < src.height and 0 <= c_i < src.width:
                vals[i] = float(arr[r_i, c_i])
    return pd.Series(vals, index=points_gdf.index)


def _point_source_agreement(
    stack: Any,
    check_gdf: gpd.GeoDataFrame,
    check_cov: pd.DataFrame,
    keys: list[str],
) -> dict[str, Any]:
    """Compare GEE point samples with the bundled raster stack at the same in-AOI points.

    Mixing donors from two sources is only fair if they agree: reports, per covariate, the
    median absolute difference, the mean bias, Pearson r, and the bias in raster SD units.
    """
    ras = _sample_stack_at_points(stack, check_gdf.assign(plot_id=check_gdf["point_id"]), keys)
    out: dict[str, Any] = {}
    for k in keys:
        if k not in ras.columns or k not in check_cov.columns:
            continue
        a = ras[k].to_numpy(dtype=float)
        b = check_cov[k].to_numpy(dtype=float)
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 10:
            out[k] = {"n": int(m.sum())}
            continue
        d = b[m] - a[m]
        sd = float(np.std(a[m], ddof=1))
        out[k] = {
            "n": int(m.sum()),
            "median_abs_diff": round(float(np.median(np.abs(d))), 5),
            "mean_bias": round(float(np.mean(d)), 5),
            "bias_in_sd": round(float(np.mean(d)) / sd, 4) if sd > 0 else None,
            "pearson_r": round(float(np.corrcoef(a[m], b[m])[0, 1]), 4),
        }
    return out


def build_demo_mineral_plot_grid(
    stack: Any,
    *,
    peat_union_metric: Any | None = None,
    klhk_landcover_gdf: gpd.GeoDataFrame | None = None,
    spillover_buffer_m: float = 5000.0,
    seed: int = 42,
    control_filter: Any | None = None,
    external_candidates: gpd.GeoDataFrame | None = None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, float]:
    """Generate deterministic mineral-soil pilot project & control sample points inside the AOI.

    Attempts to honor `spillover_buffer_m` (default 5,000 m from `project_template.yaml`);
    if the compact ~24.5 x 22.1 km AOI yields fewer than 40 mineral controls at 5,000 m, steps down
    transparently to 1,500 m and returns the actual buffer applied so `ST-02-CONTROL-SPATIAL-VALIDITY`
    audits it honestly against the configured 5,000 m leakage belt.

    `external_candidates` (staged donor points beyond the AOI, already off peat) join the control zone
    under the same leakage-belt and land-cover rules. With them, every eligible candidate enters the
    donor pool (VM0047 A1.4 matches against the whole pool); without them, 200 controls are sampled.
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
    ctrl_zone["source"] = "aoi_raster"
    if len(ctrl_zone) < 40:
        applied_buffer = 1500.0
        ctrl_zone = grid_gdf.loc[~grid_gdf.geometry.intersects(proj_hull.buffer(applied_buffer))].copy()

    lc_classes_applied: set[int] = set()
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
                lc_classes_applied = {2007, 20092, 2014, 20091}

    if external_candidates is not None and not external_candidates.empty:
        ext = external_candidates.to_crs(stack.crs)
        ext = ext[~ext.geometry.intersects(proj_hull.buffer(applied_buffer))]
        if lc_classes_applied and "ID_Penutu4" in ext.columns:
            ext = ext[ext["ID_Penutu4"].isin(lc_classes_applied)]
        ext = gpd.GeoDataFrame(
            {"plot_id": ext["point_id"].astype(str).values, "source": "wider_100km",
             **{c: ext[c].values for c in ("WADMPR", "BIOME_NUM", "ECO_NAME", "kh_code", "policy_programme", "oil_palm_class")
                if c in ext.columns}},
            geometry=ext.geometry.values, crs=stack.crs,
        )
        ctrl_zone = gpd.GeoDataFrame(pd.concat([ctrl_zone, ext], ignore_index=True), crs=stack.crs)

    rng = np.random.default_rng(seed)
    n_proj = min(40, len(proj_zone))
    proj_sample = proj_zone.iloc[rng.choice(len(proj_zone), size=n_proj, replace=False)].copy()
    # VM0047 Table A1: delineate the donor pool against the sampled project plots, then sample controls.
    if control_filter is not None:
        ctrl_zone = control_filter(proj_sample, ctrl_zone)
        if ctrl_zone.empty:
            raise ValueError("Table A1 donor-pool delineation left zero candidate control units.")
    if external_candidates is not None and not external_candidates.empty:
        ctrl_sample = ctrl_zone.copy()
    else:
        n_ctrl = min(200, len(ctrl_zone))
        ctrl_sample = ctrl_zone.iloc[rng.choice(len(ctrl_zone), size=n_ctrl, replace=False)].copy()
    ctrl_sample["candidate_id"] = ctrl_sample["plot_id"].astype(str).values

    proj_sample["group"] = "project"
    proj_sample["plot_id"] = [f"PROJ-{i:03d}" for i in range(len(proj_sample))]
    ctrl_sample["group"] = "control"
    ctrl_sample["plot_id"] = [f"CTRL-{i:04d}" if len(ctrl_sample) > 999 else f"CTRL-{i:03d}" for i in range(len(ctrl_sample))]
    return proj_sample.reset_index(drop=True), ctrl_sample.reset_index(drop=True), applied_buffer


def annual_composite_epoch_times(epoch_years: dict[str, int], project_start_year: int) -> dict[str, float]:
    """Map annual SI composites to VM0047 time t (years since project start, t=0 at start).

    Assumption (stated in outputs): the composite for calendar year Y represents conditions at the end
    of Y, so with a 1 January start in year S, t = Y + 1 - S (2023 -> t=0 and 2024 -> t=1 for S=2024).
    """
    return {col: float(year + 1 - project_start_year) for col, year in epoch_years.items()}


def _equal_area_pixel_ha(transform: Any, crs: Any, shape: tuple[int, int]) -> np.ndarray:
    """Ground area (ha) of each cell of a projected grid, as an equal-area CRS (EPSG:6933) would measure it.

    A projected cell's nominal area |a*e| is inflated by the projection's areal scale factor at that
    point (k^2 for UTM). Dividing by pyproj's ``areal_scale`` at each cell centre gives the ellipsoidal
    area, which is what EPSG:6933 preserves. Geographic grids are not supported here.
    """
    from pyproj import CRS, Proj, Transformer

    crs_obj = CRS.from_user_input(crs)
    if crs_obj.is_geographic:
        raise ValueError("_equal_area_pixel_ha expects a projected grid.")
    ny, nx = shape
    cols = np.arange(nx) + 0.5
    rows = np.arange(ny) + 0.5
    xs = transform.c + cols * transform.a
    ys = transform.f + rows * transform.e
    xx, yy = np.meshgrid(xs, ys)
    lon, lat = Transformer.from_crs(crs_obj, "EPSG:4326", always_xy=True).transform(xx, yy)
    areal = np.asarray(Proj(crs_obj).get_factors(lon, lat).areal_scale, dtype=np.float64).reshape(ny, nx)
    nominal_ha = abs(float(transform.a) * float(transform.e)) / 10_000.0
    return nominal_ha / areal


def run_module_02(
    *,
    project_id: str,
    hls_path: Path,
    s1_path: Path,
    topography_path: Path,
    canopy_height_path: Path | None = None,
    cci_biomass_path: Path | None = None,
    historic_si_path: Path | None = None,
    prims_peat_gdf: gpd.GeoDataFrame | None = None,
    klhk_peat_gdf: gpd.GeoDataFrame | None = None,
    klhk_landcover_gdf: gpd.GeoDataFrame | None = None,
    jurisdiction_gdf: gpd.GeoDataFrame | None = None,
    ecoregion_gdf: gpd.GeoDataFrame | None = None,
    tenure_gdf: gpd.GeoDataFrame | None = None,
    policy_gdf: gpd.GeoDataFrame | None = None,
    external_donor_points: gpd.GeoDataFrame | None = None,
    oil_palm_path: Path | None = None,
    policy_sources: tuple[str, ...] = (),
    policy_sources_unavailable: tuple[str, ...] = (),
    project_plots_gdf: gpd.GeoDataFrame | None = None,
    control_plots_gdf: gpd.GeoDataFrame | None = None,
    project_start_year: int = 2024,
    extra_si_epoch_times: dict[str, float] | None = None,
    k_neighbors: int = 3,
    olofsson_confusion_matrix: list[list[int]] | None = None,
    olofsson_map_areas_ha: list[float] | None = None,
    olofsson_class_names: list[str] | None = None,
    olofsson_target_class: str = "canopy_gain",
    olofsson_reference_source: str = "unverified_synthetic_demo",
    olofsson_confidence_level: float = 0.95,
    field_plot_stock_inputs: dict[str, Any] | None = None,
    field_plot_evidence_class: str | None = None,
    leakage_belt_buffer_m: float = 5000.0,
    peat_edge_warn_buffer_m: float = 250.0,
    max_covariate_smd: float = 0.10,
    confidence_level: float = 0.90,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the Module 02 twin-track EO and VM0047 v1.1 performance-benchmark pipeline.

    `extra_si_epoch_times` maps additional SI columns attached to custom plot tables to VM0047 time t
    (negative for pre-project epochs). `field_plot_stock_inputs` takes the Eq. (28) inputs
    (`se_stock_t0`, `se_stock_t`, `mean_stock_change`, `n_field_plots`, optional `rho`).
    """
    eo_fusion = _load_sibling("m02_eo_fusion", "eo_fusion.py")
    matching = _load_sibling("m02_matching", "matching_benchmark.py")
    olofsson = _load_sibling("m02_olofsson", "olofsson_uncertainty.py")

    stack = eo_fusion.build_fused_feature_stack(
        hls_path=hls_path,
        s1_path=s1_path,
        topography_path=topography_path,
        canopy_height_path=canopy_height_path,
        historic_si_path=historic_si_path,
    )
    historic_si_meta: dict[str, dict[str, Any]] = stack.metadata.get("historic_si_epochs") or {}
    peat_union_metric = _build_peat_union(prims_peat_gdf, klhk_peat_gdf, stack.crs)

    # Audit MA-10: status-neutral agreement of the SI with ESA CCI Biomass and CHMv2 (models, not field data).
    si_ref = None
    if cci_biomass_path is not None and Path(cci_biomass_path).exists():
        from vcsdmrv.si_reference import si_reference_agreement

        _peat = (
            gpd.GeoDataFrame(geometry=[peat_union_metric], crs=stack.crs)
            if peat_union_metric is not None and not peat_union_metric.is_empty else None
        )
        si_ref = si_reference_agreement(
            stack.layers["si_2024"], stack.transform, stack.crs,
            cci_biomass_path=Path(cci_biomass_path), canopy_height_path=canopy_height_path, peat_gdf=_peat,
        )

    donor_pool_report: dict[str, Any] = {}

    # VM0047 A1.4 Step 3 remedy (1): donor candidates out to the Table A1 100 km radius, staged as
    # points with raw bands; covariates derived with the same eo_fusion functions as the stack.
    ext_cov: pd.DataFrame | None = None
    external_candidates: gpd.GeoDataFrame | None = None
    if external_donor_points is not None and not external_donor_points.empty:
        hist_years = tuple(int(m["year"]) for m in historic_si_meta.values()) or (2015, 2018)
        pts_all = external_donor_points.reset_index(drop=True)
        cov_all = eo_fusion.point_covariates_from_raw_bands(pts_all, historic_years=hist_years)
        cov_all.index = pts_all["point_id"].astype(str).values
        check_mask = (pts_all["source"] == "aoi_check").values
        if check_mask.any():
            donor_pool_report["external_source_agreement"] = _point_source_agreement(
                stack, pts_all.loc[check_mask], cov_all.loc[pts_all.loc[check_mask, "point_id"].astype(str).values],
                ["si_2023", "si_2024", *[f"si_{y}" for y in hist_years], *matching.PLAYBOOK_SUPPLEMENTARY_COVARIATES],
            )
        wider = pts_all[(pts_all["source"] == "wider_100km").values]
        cov_w = cov_all.loc[wider["point_id"].astype(str).values]
        ok = np.isfinite(cov_w["delta_si"].to_numpy()) & np.isfinite(cov_w["elevation_m"].to_numpy())
        if "on_peat" in wider.columns:
            ok &= ~wider["on_peat"].fillna(True).astype(bool).to_numpy()
        external_candidates = wider.loc[ok].copy()
        ext_cov = cov_w.loc[ok]
        donor_pool_report["external_points"] = {
            "n_staged": int(len(wider)),
            "n_with_covariates_off_peat": int(ok.sum()),
            "spacing_m": 1500,
            "radius_m": 100000,
        }

    def _table_a1_filter(proj_pts: gpd.GeoDataFrame, candidates: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        # Playbook rule before Table A1: no oil palm (Descals et al. 2024, v1_2) in the control pool.
        if oil_palm_path is not None:
            candidates = candidates.copy()
            sampled = _sample_class_raster(oil_palm_path, candidates)
            if "oil_palm_class" in candidates.columns:
                candidates["oil_palm_class"] = candidates["oil_palm_class"].where(candidates["oil_palm_class"].notna(), sampled)
            else:
                candidates["oil_palm_class"] = sampled
            on_palm = candidates["oil_palm_class"].isin([1, 2])
            donor_pool_report["playbook_exclusions"] = {
                "oil_palm_descals_v1_2": {
                    "n_before": int(len(candidates)),
                    "n_removed_industrial": int((candidates["oil_palm_class"] == 1).sum()),
                    "n_removed_smallholder": int((candidates["oil_palm_class"] == 2).sum()),
                    "n_unknown_kept": int(candidates["oil_palm_class"].isna().sum()),
                }
            }
            candidates = candidates.loc[~on_palm]
        kept, rep_ = matching.delineate_table_a1_donor_pool(
            proj_pts,
            candidates,
            metric_crs=stack.crs,
            jurisdiction_gdf=jurisdiction_gdf,
            ecoregion_gdf=ecoregion_gdf,
            tenure_gdf=tenure_gdf,
            policy_gdf=policy_gdf,
            policy_sources=policy_sources,
            policy_sources_unavailable=policy_sources_unavailable,
        )
        donor_pool_report.update(rep_)
        return kept

    using_demo_plots = project_plots_gdf is None or control_plots_gdf is None
    if using_demo_plots:
        proj_gdf, ctrl_gdf, applied_demo_buffer = build_demo_mineral_plot_grid(
            stack,
            peat_union_metric=peat_union_metric,
            klhk_landcover_gdf=klhk_landcover_gdf,
            spillover_buffer_m=leakage_belt_buffer_m,
            control_filter=_table_a1_filter,
            external_candidates=external_candidates,
        )
    else:
        proj_gdf = project_plots_gdf.copy()
        ctrl_gdf = _table_a1_filter(proj_gdf, control_plots_gdf.to_crs(proj_gdf.crs).copy())
        applied_demo_buffer = leakage_belt_buffer_m

    if oil_palm_path is not None:
        proj_gdf = proj_gdf.copy()
        proj_gdf["oil_palm_class"] = _sample_class_raster(oil_palm_path, proj_gdf)
        if "oil_palm_class" not in ctrl_gdf.columns:
            ctrl_gdf = ctrl_gdf.copy()
            ctrl_gdf["oil_palm_class"] = _sample_class_raster(oil_palm_path, ctrl_gdf)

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
        *historic_si_meta.keys(),
    ]
    proj_df = _sample_stack_at_points(stack, proj_gdf, sample_layers)
    ctrl_df = _sample_stack_at_points(stack, ctrl_gdf, sample_layers)
    ctrl_df["source"] = ctrl_gdf["source"].values if "source" in ctrl_gdf.columns else "aoi_raster"
    if ext_cov is not None:
        is_ext = np.flatnonzero((ctrl_df["source"] == "wider_100km").to_numpy())
        if len(is_ext):
            vals = ext_cov.loc[ctrl_gdf["candidate_id"].astype(str).to_numpy()[is_ext]]
            for k in sample_layers:
                if k in vals.columns:
                    ctrl_df.loc[is_ext, k] = vals[k].to_numpy()

    # SI epochs on the VM0047 time axis (t=0 at project start).
    si_epoch_years = {"si_2023": 2023, "si_2024": 2024, **{c: int(m["year"]) for c, m in historic_si_meta.items()}}
    si_epoch_times = annual_composite_epoch_times(si_epoch_years, project_start_year)
    for col, t_val in (extra_si_epoch_times or {}).items():
        if col in proj_gdf.columns:
            proj_df[col] = proj_gdf[col].values
        if col in ctrl_gdf.columns:
            ctrl_df[col] = ctrl_gdf[col].values
        if col in proj_df.columns and col in ctrl_df.columns:
            si_epoch_times[col] = float(t_val)

    # Matching covariates: all historic SI epochs (t <= 0, Table A2) + playbook supplementary covariates.
    historic_si_cols = sorted((c for c, t in si_epoch_times.items() if t <= 0.0), key=lambda c: si_epoch_times[c])
    covariates = [*historic_si_cols, *matching.PLAYBOOK_SUPPLEMENTARY_COVARIATES]
    table_a2 = matching.assess_table_a2_si_covariates(si_epoch_times)

    # VM0047 v1.1 A1.4 Step 3: where SDM > 0.25 on any SI covariate, repeat matching with a wider donor
    # radius and/or a lower k until valid. Remedy (1) is the staged 100 km donor pool (when bundled); beyond
    # that, further 100 km increments are not staged, so k is lowered. With the Jambi bundle the SI balance
    # already holds at the configured k, so neither step is triggered.
    remedy_attempts: list[dict[str, Any]] = []
    match_res = None
    for k_try in range(int(k_neighbors), 0, -1):
        try:
            m_try = matching.match_control_plots(
                proj_df, ctrl_df, covariates=covariates, k_neighbors=k_try, confidence_level=confidence_level
            )
        except matching.MatchingInfeasibleError as exc:
            remedy_attempts.append({"k": k_try, "feasible": False, "reason": str(exc)[:160]})
            continue
        si_max_try = max(
            (abs(v) for c, v in m_try.post_match_smd.items() if c.startswith("si_") and v is not None), default=0.0
        )
        remedy_attempts.append({"k": k_try, "feasible": True, "si_max_post_smd": round(si_max_try, 4),
                                "max_post_smd_all": m_try.max_post_match_smd})
        if match_res is None:
            match_res = m_try  # configured k is the fallback when no k reaches validity
        if si_max_try <= matching.VM0047_SDM_LIMIT:
            match_res = m_try
            break
    if match_res is None:
        raise matching.MatchingInfeasibleError(f"No feasible k in {k_neighbors}..1: {remedy_attempts}")
    valid_ks = [a["k"] for a in remedy_attempts if a.get("feasible") and a["si_max_post_smd"] <= matching.VM0047_SDM_LIMIT]
    match_remedy = {
        "k_configured": int(k_neighbors),
        "k_selected": int(match_res.k_neighbors),
        "radius_expansion": (
            "applied: donor pool spans the Table A1 default 100 km radius (staged points beyond the AOI); "
            "further 100 km increments not staged"
            if ext_cov is not None
            else "not available: donor pool limited to the bundled AOI; needs covariates staged beyond it"
        ),
        "attempts": remedy_attempts,
        "summary": ", ".join(
            f"k={a['k']}: " + (f"SI max |SDM| {a['si_max_post_smd']}" if a.get("feasible") else "infeasible")
            for a in remedy_attempts
        ) + ("" if valid_ks else (
            "; radius already at 100 km, larger increments not staged" if ext_cov is not None
            else "; radius expansion not available in the bundled AOI"
        )),
    }
    src_of = dict(zip(ctrl_df["plot_id"].astype(str), ctrl_df["source"].astype(str)))
    donor_pool_report["donor_pool_by_source"] = {str(k): int(v) for k, v in ctrl_df["source"].value_counts().items()}
    donor_pool_report["matched_by_source"] = {
        str(k): int(v)
        for k, v in pd.Series([src_of.get(str(c), "unknown") for c in match_res.matched_sets_long_df["control_plot_id"]])
        .value_counts().items()
    }
    pb = matching.compute_performance_benchmark(match_res, proj_df, ctrl_df, si_epoch_times, table_a2=table_a2)
    pb_check = matching.evaluate_performance_benchmark_check(pb)
    donor_pool_check = matching.evaluate_donor_pool_table_a1_check(
        match_res, proj_gdf, ctrl_gdf, metric_crs=stack.crs, donor_pool_report=donor_pool_report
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
        si_epoch_times=si_epoch_times,
        performance_benchmark=pb,
        table_a2=table_a2,
        covariates=covariates,
        max_covariate_smd=max_covariate_smd,
        klhk_landcover_gdf=klhk_landcover_gdf,
        project_geometries_gdf=proj_gdf,
        control_geometries_gdf=ctrl_gdf,
        gem15_vs_meta_canopy_corr=canopy_corr,
        match_remedy=match_remedy,
    )

    # Olofsson et al. (2014) area accuracy: DIAGNOSTIC ONLY (VM0047 v1.1 Sec. 8.5.1 sets area uncertainty to 0).
    if olofsson_confusion_matrix is None or olofsson_map_areas_ha is None or olofsson_class_names is None:
        dsi = stack.layers["delta_si"]
        # Per-pixel ellipsoidal (EPSG:6933-equivalent) area, not the nominal UTM cell (audit MA-04).
        px_ha = _equal_area_pixel_ha(stack.transform, stack.crs, dsi.shape)
        olofsson_class_names = ["canopy_gain", "canopy_loss", "stable"]
        olofsson_map_areas_ha = [
            round(float(np.sum(px_ha[dsi > 0.03])), 2),
            round(float(np.sum(px_ha[dsi < -0.03])), 2),
            round(float(np.sum(px_ha[(dsi >= -0.03) & (dsi <= 0.03)])), 2),
        ]
        # SYNTHETIC demonstration confusion matrix (not interpreted reference data).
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
        confidence_level=olofsson_confidence_level,
        reference_source_type=olofsson_reference_source,
    )
    olof_validity_check = olofsson.evaluate_olofsson_validity_stress_test(olof_res)
    if olofsson_target_class not in olof_res.class_names:
        raise ValueError(
            f"olofsson_target_class '{olofsson_target_class}' not in class names {olof_res.class_names}."
        )

    # VM0047 v1.1 Sec. 8.5.1 Eq. (28): field-plot stock-change uncertainty (none in this repository).
    fi = field_plot_stock_inputs or {}
    unc_eq28 = olofsson.compute_vm0047_unc_eq28(
        se_stock_t0=fi.get("se_stock_t0"),
        se_stock_t=fi.get("se_stock_t"),
        mean_stock_change=fi.get("mean_stock_change"),
        n_field_plots=fi.get("n_field_plots"),
        rho=float(fi.get("rho", 0.0)),
    )
    unc_eq28["field_plot_evidence_class"] = field_plot_evidence_class if fi else None
    if fi:
        unc_eq28["field_plot_inputs"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in fi.items()}
    unc_check = olofsson.evaluate_vm0047_uncertainty_check(unc_eq28, evidence_class=field_plot_evidence_class)

    slope_diff = pb.get("slope_difference")
    slope_diff_se = pb.get("slope_difference_se")
    z90 = 1.6448536269514722  # two-sided 90% normal critical value
    eo_diagnostics = {
        "label": "diagnostics_not_vm0047_inputs",
        "note": (
            "VM0047 v1.1 Section 8.5.1 assumes zero area and zero performance-benchmark uncertainty. These EO "
            "figures describe map and SI quality only and are not used in any VM0047 deduction."
        ),
        "olofsson_target_class": olofsson_target_class,
        "olofsson_confidence_level": olof_res.confidence_level,
        "olofsson_area_rel_uncertainty_pct": olof_res.area_rel_uncertainty_pct[olofsson_target_class],
        "olofsson_reference_source": olof_res.reference_source_type,
        "si_slope_difference": slope_diff,
        "si_slope_difference_se": slope_diff_se,
        "si_slope_difference_rel_halfwidth_90pct": (
            round(100.0 * z90 * slope_diff_se / abs(slope_diff), 2)
            if (slope_diff not in (None, 0.0) and slope_diff_se is not None)
            else None
        ),
        "si_mde_80pct_power_slope_difference": pb.get("mde_80pct_power_slope_difference"),
    }

    # Verra compliance honesty: uncalibrated SI, one pre-project epoch, no field plots.
    compliance_level = "screening_proxy"

    all_checks = [
        spatial_validity_check,
        donor_pool_check,
        *match_checks,
        pb_check,
        olof_validity_check,
        unc_check,
    ]
    vvb_flags = [
        f"[{c['check_id']}] {c['interpretation']}"
        for c in all_checks
        if c["status"] in ("WARN", "FAIL")
    ]

    t_map_txt = ", ".join(f"{c} -> t={t:g}" for c, t in sorted(si_epoch_times.items(), key=lambda x: x[1]))
    assumptions = [
        "HLS L30+S30 optical (EVI) fused 50/50 with linear-power resampled Sentinel-1 RVI on the 30 m EPSG:32748 grid: SI = 0.5 clip(EVI, 0, 1) + 0.5 RVI with RVI unclipped (audit MA-20), so SI can exceed 1; delta_si masked to sensor-consistent pixels.",
        (
            "Historic SI epochs "
            + ", ".join(f"{c} ({m['both_sensor_pct']}% of pixels with both HLS and Sentinel-1)" for c, m in historic_si_meta.items())
            + " are built with the same HLS May-Oct median EVI and Sentinel-1 linear-power recipes as 2023 "
            "(data/eo/historic_si_components.tif); they enter matching only, never the PB slopes (t >= 0)."
            if historic_si_meta
            else "No historic SI epochs staged; Table A2 matching covariates are incomplete."
        ),
        f"GEM-15 + COPDEM GLO-30 topography (datum tag={stack.metadata.get('topo_vertical_datum')}, offset tag={stack.metadata.get('topo_datum_offset_m')} m) used for elevation and slope covariates.",
        "Sentinel-1 composites derive from COPERNICUS/S1_GRD sigma0 (linear-power averaged, a single pass and relative orbit for every year per config aoi.s1_orbit, not terrain-flattened RTC).",
        f"VM0047 time axis: annual composite of year Y taken as conditions at end of Y; project start year {project_start_year}; {t_map_txt}.",
        "VM0047 v1.1 A1.4 Step 2(3) matching without replacement implemented as a min-total-Mahalanobis-distance assignment (scipy.optimize.linear_sum_assignment) with each project plot replicated k times; Eq. (A1) weights exp(-MD)/sum exp(-MD).",
        "Slope standard errors for Eq. (A7) are model-based WLS SEs (VM0047 does not specify the SE formula); cluster-robust SEs by matched set are reported as a diagnostic.",
        f"Table A2 requires SI at >= 3 historic epochs; available historic SI epochs: {table_a2['historic_si_epochs_available']}. Elevation, slope and VH are playbook supplementary covariates, not Table A2 covariates.",
        "VM0047 Table A1 donor-pool filters (jurisdiction, ecoregion, policy environment, land tenure, 100 km distance) are applied where layers are available; ST-02-DONOR-POOL-TABLE-A1 lists counts and missing sources.",
        "VM0047 UNC_t (Sec. 8.5.1 Eq. 28) needs field-plot carbon stock data; none exist here, so no VM0047 uncertainty deduction is reported. Olofsson area error and SI noise are diagnostics only.",
        "The SI (0.5 EVI + 0.5 RVI) has no published biomass correlation or local validation in this repository (VM0047 v1.1 A1.5 SI QA/QC).",
    ]
    if olof_res.reference_source_type != "independent_field_or_highres":
        assumptions.append(
            "Olofsson et al. (2014) confusion matrix is a SYNTHETIC demonstration sample "
            "(unverified_synthetic_demo), not interpreted reference data."
        )
    if using_demo_plots:
        assumptions.append(
            f"Project and control plots are AUTO-GENERATED demonstration points on mineral soil inside the Jambi AOI "
            f"(no real planting; applied spillover buffer={applied_demo_buffer:.0f} m vs configured "
            f"leakage_belt_buffer_m={leakage_belt_buffer_m:.0f} m)."
        )

    pb_t = pb.get("pb_t")
    twin_track = build_twin_track_envelope(
        module_id="02_eo_biophysical",
        project_id=project_id,
        compliance_level=compliance_level,
        verra_clauses=[
            "VM0047-v1.1-A1.4-Step2-3-Matching-Without-Replacement",
            "VM0047-v1.1-A1.4-Step5-6-PerformanceBenchmark-EqA5-A8",
            "VM0047-v1.1-Sec8.5.1-Eq28-Uncertainty",
        ],
        claim_summary=(
            f"Matched {match_res.n_project_matched} project plots to k={match_res.k_neighbors} controls each "
            f"without replacement ({match_res.n_unique_controls_used} distinct controls from a pool of "
            f"{match_res.n_control_pool}; max post-match |SDM|={match_res.max_post_match_smd:.3f}). "
            f"VM0047 Eqs. (A5)-(A8): dSI_wp={pb.get('delta_si_wp')}, dSI_control={pb.get('delta_si_control')}, "
            f"Z={pb.get('z')}, PB_t={pb_t} ({pb.get('pathway')}); benchmark status={pb.get('status')}. "
            f"UNC_t (Eq. 28): {unc_eq28['status']}. "
            f"Olofsson OA = {olof_res.overall_accuracy:.3f} ({olof_res.reference_source_type}, diagnostic only)."
        ),
        claim_metrics={
            **({"si_reference_agreement": si_ref} if si_ref else {}),
            "n_project_matched": match_res.n_project_matched,
            "n_control_pool": match_res.n_control_pool,
            "n_unique_controls_used": match_res.n_unique_controls_used,
            "k_neighbors": match_res.k_neighbors,
            "max_control_reuse": match_res.max_control_reuse,
            "matching_covariates": match_res.covariates,
            "k_neighbors_selected": int(match_res.k_neighbors),
            "table_a1_donor_pool": {
                "n_candidates_in": donor_pool_report.get("n_candidates_in"),
                "n_donor_pool": donor_pool_report.get("n_donor_pool"),
                "donor_pool_by_source": donor_pool_report.get("donor_pool_by_source"),
                "matched_by_source": donor_pool_report.get("matched_by_source"),
                "external_points": donor_pool_report.get("external_points"),
                "external_source_agreement": donor_pool_report.get("external_source_agreement"),
                "playbook_exclusions": donor_pool_report.get("playbook_exclusions"),
                "steps": [
                    {"filter": st["filter"], "n_before": st["n_before"], "n_after": st["n_after"]}
                    for st in donor_pool_report.get("steps", [])
                ],
            },
            "mean_mahalanobis_dist": match_res.mean_mahalanobis_dist,
            "max_post_match_smd": match_res.max_post_match_smd,
            "table_a2_si_covariates": table_a2,
            "performance_benchmark": pb,
            "vm0047_uncertainty_eq28": unc_eq28,
            "eo_uncertainty_diagnostics_not_vm0047": eo_diagnostics,
            "diagnostic_did_not_vm0047": match_res.diagnostic_did,
            "confidence_level": confidence_level,
            "olofsson_overall_accuracy": olof_res.overall_accuracy,
            "olofsson_reference_source": olof_res.reference_source_type,
            "plots_source": "auto_generated_demo" if using_demo_plots else "user_supplied",
            "field_plot_evidence_class": field_plot_evidence_class if field_plot_stock_inputs else None,
            "gem15_vs_meta_canopy_corr": canopy_corr,
            "topo_vertical_datum": stack.metadata.get("topo_vertical_datum"),
            "historic_si_epoch_coverage": historic_si_meta,
        },
        assumptions=assumptions,
        stress_checks=all_checks,
        vvb_priority_flags=vvb_flags,
    )

    olofsson_dict = {
        "label": "diagnostic_not_vm0047_input",
        "class_names": olof_res.class_names,
        "target_class": olofsson_target_class,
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
    }

    cog_info = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        cog_info = eo_fusion.write_stocking_index_cog(stack, output_dir / "si_change_2023_2024.tif")
        match_res.matched_pairs_df.to_parquet(
            output_dir / "matched_plots_diagnostics.parquet", compression="zstd", index=False
        )
        match_res.matched_sets_long_df.to_parquet(
            output_dir / "matched_sets_weights.parquet", compression="zstd", index=False
        )
        # Plot locations (demo or user-supplied), so field data can be tied to the same plots.
        locs = pd.concat([proj_gdf.assign(group="project"), ctrl_gdf.assign(group="control")], ignore_index=True)
        locs = gpd.GeoDataFrame(locs[["plot_id", "group"]], geometry=locs.geometry.values, crs=proj_gdf.crs).to_crs(4326)
        locs["plots_source"] = "auto_generated_demo" if using_demo_plots else "user_supplied"
        locs.to_parquet(output_dir / "plot_locations.parquet", compression="zstd", index=False)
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
        "performance_benchmark": pb,
        "vm0047_uncertainty_eq28": unc_eq28,
        "olofsson": olofsson_dict,
        "twin_track": twin_track,
        "cog_info": cog_info,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Module 02: EO monitoring and the VM0047 v1.1 performance benchmark."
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
    s1_path = _bundled("sentinel1_sar_rtc")  # catalog id is historical: the data are COPERNICUS/S1_GRD sigma0, not RTC
    topo_path = _bundled("topography_gem15_copdem")
    if not hls_path or not s1_path or not topo_path:
        raise FileNotFoundError("Bundled HLS, Sentinel-1, and GEM-15+COPDEM rasters are required in data/.")

    prims_path = _bundled("peatland_prims_brgm")
    klhk_peat_path = _bundled("peatland_klhk_khg")
    klhk_lc_path = _bundled("klhk_landcover_2024")
    canopy_path = _bundled("canopy_height_proxy")
    historic_si_path = _bundled("eo_historic_si_components") if "eo_historic_si_components" in catalog.dataset_ids else None

    # VM0047 Table A1 donor-pool layers. Jurisdiction: Jambi sits in the province-wide ISFL J-SLMP
    # programme (config `jurisdictional_context`), so the province (first admin level) is used.
    def _opt_gdf(ds_id: str) -> gpd.GeoDataFrame | None:
        if ds_id not in catalog.dataset_ids:
            return None
        pth = _bundled(ds_id)
        return gpd.read_parquet(pth) if pth and pth.exists() else None

    jurisdiction_gdf = _opt_gdf("admin_boundaries")
    ecoregion_gdf = _opt_gdf("resolve_ecoregions_2017")
    tenure_gdf = _opt_gdf("klhk_kawasan_hutan_2025")
    infra = _opt_gdf("peat_rewetting_infra")
    policy_gdf = None
    if infra is not None and "layer_type" in infra.columns:
        reveg = infra[infra["layer_type"] == "reveg_implemented"].copy()
        metric = cfg["aoi"].get("local_metric_crs", "EPSG:32748")
        if not reveg.empty:
            # Implemented sites are recorded as points with an area: represent each as a circle of that area.
            reveg = reveg.to_crs(metric)
            radius = np.sqrt(reveg["area_ha"].fillna(0.0).astype(float) * 10_000.0 / np.pi)
            reveg["geometry"] = [g.buffer(float(r)) if r > 0 else g for g, r in zip(reveg.geometry, radius)]
            policy_gdf = reveg.to_crs("EPSG:4326")[["geometry"]]
        else:
            policy_gdf = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    donor_points = _opt_gdf("eo_donor_pool_100km")
    oil_palm_path = _bundled("oil_palm_descals_v1_2") if "oil_palm_descals_v1_2" in catalog.dataset_ids else None

    out_dir = args.output_dir or (
        REPO_ROOT / cfg["data_mode"]["outputs_dir"] / "02_eo_biophysical"
    )

    # Optional permanent field-plot table for VM0047 Eq. (28); `evidence_class` travels into every output.
    fp_cfg = cfg.get("field_plots") or {}
    field_inputs = None
    if fp_cfg.get("path"):
        olofsson_mod = _load_sibling("m02_olofsson", "olofsson_uncertainty.py")
        fp_table = pd.read_csv(REPO_ROOT / fp_cfg["path"])
        field_inputs = olofsson_mod.field_plot_stock_inputs_from_table(
            fp_table,
            stock_t0_col=fp_cfg.get("stock_t0_col", "stock_t0_tco2e_ha"),
            stock_t_col=fp_cfg.get("stock_t_col", "stock_t_tco2e_ha"),
        )
    res = run_module_02(
        project_id=cfg["project"]["id"],
        hls_path=hls_path,
        s1_path=s1_path,
        topography_path=topo_path,
        canopy_height_path=canopy_path,
        cci_biomass_path=_bundled("esa_cci_biomass_v7") if "esa_cci_biomass_v7" in catalog.dataset_ids else None,
        historic_si_path=historic_si_path if historic_si_path and historic_si_path.exists() else None,
        prims_peat_gdf=gpd.read_parquet(prims_path) if prims_path else None,
        klhk_peat_gdf=gpd.read_parquet(klhk_peat_path) if klhk_peat_path else None,
        klhk_landcover_gdf=gpd.read_parquet(klhk_lc_path) if klhk_lc_path else None,
        jurisdiction_gdf=jurisdiction_gdf,
        ecoregion_gdf=ecoregion_gdf,
        tenure_gdf=tenure_gdf,
        policy_gdf=policy_gdf,
        external_donor_points=donor_points,
        oil_palm_path=oil_palm_path if oil_palm_path and oil_palm_path.exists() else None,
        policy_sources=("PRIMS BRGM implementasi_revegetasi_v2 (R2 revegetation, APBN)",),
        policy_sources_unavailable=(
            "Kemenhut Rehabilitasi Hutan dan Lahan (RHL) plantings",
            "Perhutanan Sosial / PIAPS permits (vector query refused)",
        ),
        leakage_belt_buffer_m=float(cfg["aoi"]["leakage_belt_buffer_m"]),
        peat_edge_warn_buffer_m=float(cfg["aoi"]["peatland_edge_warn_buffer_m"]),
        max_covariate_smd=float(cfg["stress_test"]["max_covariate_smd"]),
        confidence_level=float(cfg["stress_test"]["uncertainty_confidence_level"]),
        project_start_year=int(str(cfg["time_windows"]["project_start_date"])[:4]),
        field_plot_stock_inputs=field_inputs,
        field_plot_evidence_class=fp_cfg.get("evidence_class") if field_inputs else None,
        output_dir=out_dir,
    )
    print(json.dumps(res["twin_track"], indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
