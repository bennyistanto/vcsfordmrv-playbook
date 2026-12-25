"""CLI & Python orchestrator for Module 07: avoided unplanned deforestation (VM0048 v1.0 / VMD0055 / VT0007 emulation).

Runs 100% offline against the bundled AOI data resolved via `config/projects/<case>.yaml`:
1. Builds an AOI-clipped 250 m lattice and aggregates the 30 m JRC TMF annual change stack to forest and
   DEFORESTATION fractions for T1 = Dec 2014, T2 = Dec 2019, T3 = Dec 2023 (VT0007 Table 1 logic).
2. Fits a PROJECT-BUILT logistic deforestation-risk diagnostic (not VT0007) with time-specific distance to
   non-forest and static terrain; the 2025 Kawasan Hutan map and 2024 WorldPop are not covariates.
3. Emulates the VT0007 v1.0 testing stage at AOI scale (distance-to-edge benchmark, 30 classes, relative
   frequency densities, quantity adjustment, MedAE fit and prediction tests on coarse blocks) and allocates
   deforestation-only AD for a 5-year baseline validity period with the selected model.
4. Treats each of 4 SYNTHETIC strata (hand-drawn boxes, not project parcels) as a hypothetical UDef PA and
   emulates the VMD0055 A1.2.2 leakage belt (10 km, reduced to PA extent, 2 km minimum).
5. Emits strict RFC-8259 JSON claim and stress-test outputs and web bundles under `docs/data/<case>/`.

NOTE (`screening_proxy` ONLY):
- Under VM0048 v1.0 with VMD0055 (v1.2 active since 2026-12-09; v1.1 still active), Verra provides
  jurisdictional AD, the allocated risk map and the leakage belt. Degradation is not creditable under
  VM0048 v1.0 and is reported only as a diagnostic. Emission factors come from the config: East Kalimantan uses
  the FCPF EK-JER ER-MR1 implied program averages; Jambi derives deforestation from its ISFL ER-PD stocks (degradation
  stays a labelled placeholder).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for extra_path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import distance_transform_edt
from shapely import make_valid
from shapely.geometry import box
from shapely.ops import unary_union

from vcsdmrv.projects import load_project_context
from vcsdmrv.schemas import build_twin_track_envelope


def _load_jnr():
    path = Path(__file__).resolve().parent / "jnr_risk_allocation.py"
    spec = importlib.util.spec_from_file_location("jnr_risk_allocation", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


jnr = _load_jnr()


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _sample_raster_crs_safe(
    raster_path: Path,
    pts_gdf: gpd.GeoDataFrame,
    indexes: list[int],
) -> tuple[np.ndarray, float | int | None]:
    with rasterio.open(raster_path) as src:
        pts_in_src = pts_gdf.to_crs(src.crs) if str(pts_gdf.crs) != str(src.crs) else pts_gdf
        coords = list(zip(pts_in_src.geometry.x.values, pts_in_src.geometry.y.values))
        vals = np.array(list(src.sample(coords, indexes=indexes)), dtype=float)
        return vals, src.nodata


def _build_default_berau_strata(kh_gdf: gpd.GeoDataFrame, bbox_wgs84: tuple[float, float, float, float]) -> gpd.GeoDataFrame:
    """Four SYNTHETIC Berau diagnostic strata (hand-drawn boxes, not project parcels or concessions)."""
    minx, miny, maxx, maxy = bbox_wgs84
    # Place 4 clean 3.3 x 3.3 km (~1,100 ha) diagnostic boxes across the four quadrants of Berau AOI
    # (exact KH class composition is computed dynamically in EPSG:6933 so no label is ever assumed!)
    specs = [
        (
            "KALTIM-REDD-01",
            "Berau_NW_HPT_Production_Interior",
            "Synthetic box in north-west Berau production-forest interior; tests planned-vs-unplanned scrutiny and uniform-vs-risk-weighted baseline inflation.",
            minx + 0.025, maxy - 0.055, minx + 0.058, maxy - 0.022,
        ),
        (
            "KALTIM-REDD-02",
            "Berau_SW_HL_HPT_Ridge_Stratum",
            "Synthetic box on the south-west Berau protection / limited-production ridge; tests edge-risk concentration.",
            minx + 0.030, miny + 0.025, minx + 0.063, miny + 0.058,
        ),
        (
            "KALTIM-REDD-03",
            "Berau_NE_HL_Protected_Slope",
            "Synthetic box on north-east Berau protection-forest slopes; tests low-accessibility allocation vs a uniform baseline.",
            maxx - 0.065, maxy - 0.060, maxx - 0.032, maxy - 0.027,
        ),
        (
            "KALTIM-REDD-04",
            "Berau_SE_Village_APL_Frontier",
            "Synthetic box on the south-east Berau village/APL/HP frontier; tests active edge risk, the VMD0055 leakage belt and PODES safeguards.",
            maxx - 0.060, miny + 0.025, maxx - 0.027, miny + 0.058,
        ),
    ]
    return gpd.GeoDataFrame(
        {
            "parcel_id": [s[0] for s in specs],
            "stratum_name": [s[1] for s in specs],
            "diagnostic_role": [s[2] for s in specs],
        },
        geometry=[box(s[3], s[4], s[5], s[6]) for s in specs],
        crs="EPSG:4326",
    )


def _build_redd_strata(
    cfg: dict[str, Any],
    kh_gdf: gpd.GeoDataFrame,
    bbox_wgs84: tuple[float, float, float, float],
    aoi_id: str,
) -> gpd.GeoDataFrame:
    """Build diagnostic REDD+ strata from YAML config, Berau curated quadrants, or generic AOI quadrants."""
    yaml_strata = cfg.get("diagnostic_strata")
    if yaml_strata:
        return gpd.GeoDataFrame(
            {
                "parcel_id": [str(s["parcel_id"]) for s in yaml_strata],
                "stratum_name": [str(s["stratum_name"]) for s in yaml_strata],
                "diagnostic_role": [str(s["diagnostic_role"]) for s in yaml_strata],
            },
            geometry=[box(*s["bbox_wgs84"]) for s in yaml_strata],
            crs="EPSG:4326",
        )
    if "berau" in aoi_id or "kaltim" in aoi_id:
        return _build_default_berau_strata(kh_gdf, bbox_wgs84)
    minx, miny, maxx, maxy = bbox_wgs84
    tag = aoi_id.split("_")[0].upper()
    specs = [
        (f"{tag}-REDD-01", f"{tag}_NW_Stratum", "Synthetic north-west box (diagnostic REDD+ stratum).", minx + 0.025, maxy - 0.055, minx + 0.058, maxy - 0.022),
        (f"{tag}-REDD-02", f"{tag}_SW_Stratum", "Synthetic south-west box (diagnostic REDD+ stratum).", minx + 0.030, miny + 0.025, minx + 0.063, miny + 0.058),
        (f"{tag}-REDD-03", f"{tag}_NE_Stratum", "Synthetic north-east box (diagnostic REDD+ stratum).", maxx - 0.065, maxy - 0.060, maxx - 0.032, maxy - 0.027),
        (f"{tag}-REDD-04", f"{tag}_SE_Stratum", "Synthetic south-east box (diagnostic REDD+ stratum).", maxx - 0.060, miny + 0.025, maxx - 0.027, miny + 0.058),
    ]
    return gpd.GeoDataFrame(
        {"parcel_id": [s[0] for s in specs], "stratum_name": [s[1] for s in specs], "diagnostic_role": [s[2] for s in specs]},
        geometry=[box(s[3], s[4], s[5], s[6]) for s in specs],
        crs="EPSG:4326",
    )


def run_module_07(config_path: Path, export_web: bool = True) -> dict[str, Any]:
    """Execute Module 07 (VM0048 v1.0 + VMD0055 avoided unplanned deforestation screening) offline."""
    ctx = load_project_context(config_path, repo_root=REPO_ROOT)
    catalog = ctx.load_catalog(load_env_file=False)
    cfg = ctx.raw_config
    redd_params = cfg.get("redd_parameters", {})
    vt_cfg = cfg.get("vt0007_emulation", {})
    out_dir = ctx.outputs_dir / "07_redd_jnr_vm0048"
    out_dir.mkdir(parents=True, exist_ok=True)

    def _res(ds_id: str) -> Path:
        return Path(catalog.resolve(ds_id, resolution_order=["bundled"]).uri)

    kh = gpd.read_parquet(_res("klhk_kawasan_hutan_2025"))
    podes = gpd.read_parquet(_res("bps_podes_2024_desa"))
    jrc_path = _res("jrc_tmf")
    hansen_path = _res("hansen_gfc_comparison")
    gem15_path = _res("topography_gem15_copdem")
    hist = pd.read_parquet(_res("climate_historical_fire"))
    cckp = pd.read_parquet(_res("climate_cmip6_cckp"))

    aoi_wgs = box(*ctx.bbox_wgs84)
    aoi_m = gpd.GeoSeries([aoi_wgs], crs="EPSG:4326").to_crs(ctx.local_metric_crs).iloc[0]
    aoi_ea = gpd.GeoSeries([aoi_wgs], crs="EPSG:4326").to_crs(ctx.equal_area_crs).iloc[0]
    aoi_ea_ha = float(aoi_ea.area / 10_000.0)

    # 1. Build the 250 m lattice in the local UTM CRS
    cell_size_m = 250.0
    minx, miny, maxx, maxy = aoi_m.bounds
    origin_x = math.floor(minx / cell_size_m) * cell_size_m
    top_y = math.ceil(maxy / cell_size_m) * cell_size_m
    nx = int(math.ceil((maxx - origin_x) / cell_size_m))
    ny = int(math.ceil((top_y - miny) / cell_size_m))

    xs = origin_x + (np.arange(nx) + 0.5) * cell_size_m
    ys = top_y - (np.arange(ny) + 0.5) * cell_size_m
    xx, yy = np.meshgrid(xs, ys)
    r_idx, c_idx = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")

    pts = gpd.GeoDataFrame(
        {
            "cell_id": [f"KLT_{r:03d}_{c:03d}" for r, c in zip(r_idx.ravel(), c_idx.ravel())],
            "row": r_idx.ravel().astype(int),
            "col": c_idx.ravel().astype(int),
            "x_utm": xx.ravel(),
            "y_utm": yy.ravel(),
        },
        geometry=gpd.points_from_xy(xx.ravel(), yy.ravel()),
        crs=ctx.local_metric_crs,
    )
    pts_wgs = pts.to_crs("EPSG:4326")
    pts["lon"] = pts_wgs.geometry.x.round(5)
    pts["lat"] = pts_wgs.geometry.y.round(5)
    in_aoi = pts_wgs.geometry.within(aoi_wgs).values
    in_aoi_2d = in_aoi.reshape((ny, nx))
    n_aoi = int(in_aoi.sum())
    cell_ha_exact = aoi_ea_ha / n_aoi

    # 2. JRC TMF annual change (Dec 2014 .. Dec 2023): 1 undisturbed, 2 degraded, 3 deforested, 4 regrowth,
    #    5 water, 6 other; 0 = no data. Forest = classes 1-2. VT0007 Table 1 FCBM logic with T1 = Dec 2014,
    #    T2 = Dec 2019, T3 = Dec 2023: forest at T2 requires forest at T1 and T2 (FCBM 5, 8); forest at T3 requires
    #    forest at T1, T2 and T3 (FCBM 5); calibration deforestation = FCBM 6-7; confirmation = FCBM 8.
    from rasterio.warp import reproject, Resampling

    with rasterio.open(jrc_path) as src:
        jrc = src.read()
        src_tr, src_crs = src.transform, src.crs
        b1, b2, b3 = jrc[0], jrc[5], jrc[9]
        valid30 = (b1 != 0) & (b2 != 0) & (b3 != 0)
        f1_30 = np.isin(b1, [1, 2]) & valid30
        f2_30 = f1_30 & np.isin(b2, [1, 2])
        f3_30 = f2_30 & np.isin(b3, [1, 2])
        defor_cal_30 = f1_30 & ~np.isin(b2, [1, 2])
        defor_conf_30 = f2_30 & ~np.isin(b3, [1, 2])
        # Out-of-scope diagnostic only: undisturbed forest that became degraded forest (still forest)
        degr_30 = ((b1 == 1) & (b2 == 2)) | ((b2 == 1) & (b3 == 2))

        dst_tr = rasterio.transform.from_origin(origin_x, top_y, cell_size_m, cell_size_m)

        def _agg250(arr30: np.ndarray) -> np.ndarray:
            out2d = np.zeros((ny, nx), dtype=np.float32)
            reproject(
                source=arr30.astype(np.float32), destination=out2d,
                src_transform=src_tr, src_crs=src_crs,
                dst_transform=dst_tr, dst_crs=ctx.local_metric_crs,
                resampling=Resampling.average,
            )
            return out2d.astype(float)

        valid_2d = _agg250(valid30) >= 0.5
        f1_frac, f2_frac, f3_frac = _agg250(f1_30), _agg250(f2_30), _agg250(f3_30)
        dcal_frac, dconf_frac, degr_frac = _agg250(defor_cal_30), _agg250(defor_conf_30), _agg250(degr_30)

    use_2d = valid_2d & in_aoi_2d

    def _dist_to_nonforest(frac_2d: np.ndarray) -> np.ndarray:
        """Distance (m) from each cell centre to the nearest valid non-forest-dominated cell (frac < 0.5).

        Cells without JRC data are NOT treated as non-forest, so the raster edge creates no artificial forest edge.
        Forest-bearing cells that are themselves non-forest-dominated are placed at the edge (one cell width).
        """
        nonforest = valid_2d & (frac_2d < 0.5)
        d = distance_transform_edt(~nonforest) * cell_size_m
        d = np.where((frac_2d > 0) & (d == 0), cell_size_m, d)
        return d

    dist_t1_2d = _dist_to_nonforest(f1_frac)
    dist_t2_2d = _dist_to_nonforest(f2_frac)
    dist_t3_2d = _dist_to_nonforest(f3_frac)

    # Static terrain covariates: GEM-15 DTM elevation & slope
    gem_vals, gem_nd = _sample_raster_crs_safe(gem15_path, pts, indexes=[1])
    elev_1d = np.where((gem_vals[:, 0] != gem_nd) & np.isfinite(gem_vals[:, 0]), gem_vals[:, 0] * 0.1, np.nan)
    elev_2d = elev_1d.reshape((ny, nx))
    med_elev = float(np.nanmedian(elev_2d))
    elev_filled = np.where(np.isfinite(elev_2d), elev_2d, med_elev)
    gy, gx = np.gradient(elev_filled, cell_size_m)
    slope_2d = np.degrees(np.arctan(np.hypot(gx, gy)))

    flat = lambda a: np.asarray(a).ravel()  # noqa: E731
    use = flat(use_2d)
    f1_ha, f2_ha, f3_ha = flat(f1_frac) * cell_ha_exact, flat(f2_frac) * cell_ha_exact, flat(f3_frac) * cell_ha_exact
    dcal_ha, dconf_ha = flat(dcal_frac) * cell_ha_exact, flat(dconf_frac) * cell_ha_exact
    degr_ha = flat(degr_frac) * cell_ha_exact
    for arr in (f1_ha, f2_ha, f3_ha, dcal_ha, dconf_ha, degr_ha):
        arr[~use] = 0.0
    fmask1 = use & (flat(f1_frac) > 0)
    fmask2 = use & (flat(f2_frac) > 0)
    fmask3 = use & (flat(f3_frac) > 0)

    # 3. Project-built logistic deforestation-risk diagnostic (NOT VT0007): T1 covariates to fit, T2 to test, T3 to apply.
    #    Covariates: time-specific distance to non-forest + static terrain. The 2025 Kawasan Hutan map and 2024
    #    WorldPop are NOT used as covariates because they postdate the 2014-2023 windows (temporal leakage).
    feature_names = ["dist_nonforest_m", "elev_m", "slope_deg"]
    elev_flat = np.where(np.isfinite(flat(elev_2d)), flat(elev_2d), med_elev)

    def _X(dist2d: np.ndarray) -> np.ndarray:
        return np.column_stack([flat(dist2d), elev_flat, flat(slope_2d)])

    X1, X2, X3 = _X(dist_t1_2d), _X(dist_t2_2d), _X(dist_t3_2d)
    lmask1 = use & (flat(f1_frac) >= 0.5)
    lmask2 = use & (flat(f2_frac) >= 0.5)
    y_cal = (lmask1 & (flat(dcal_frac) >= 0.01)).astype(int)
    y_conf = (lmask2 & (flat(dconf_frac) >= 0.01)).astype(int)
    model_res = jnr.fit_logistic_risk_model(
        X_t1=X1, X_t2=X2, feature_names=feature_names,
        forest_t1_mask=lmask1, defor_calib=y_cal,
        forest_t2_mask=lmask2, defor_confirm=y_conf,
    )
    risk_t3 = jnr.predict_logistic(model_res["_model"], X3)

    # 4. AOI-scale VT0007 v1.0 testing stage: benchmark vs logistic, MedAE fit and prediction tests on coarse blocks
    block_cells = max(1, int(round(float(vt_cfg.get("coarse_block_km", 5.0)) * 1000.0 / cell_size_m)))
    nby, nbx = ny // block_cells, nx // block_cells
    block_2d = np.full((ny, nx), -1, dtype=int)
    for by in range(nby):
        for bx in range(nbx):
            sl = (slice(by * block_cells, (by + 1) * block_cells), slice(bx * block_cells, (bx + 1) * block_cells))
            if in_aoi_2d[sl].all() and valid_2d[sl].all():
                block_2d[sl] = by * nbx + bx
    bench = jnr.run_vt0007_benchmark_comparison(
        dist_t1_m=flat(dist_t1_2d), dist_t2_m=flat(dist_t2_2d),
        forest_t1_ha=f1_ha, forest_t2_ha=f2_ha,
        forest_t1_mask=fmask1, forest_t2_mask=fmask2,
        defor_calib_ha=dcal_ha, defor_confirm_ha=dconf_ha,
        alt_score_t1=model_res["risk_probability_t1"], alt_score_t2=model_res["risk_probability_t2"],
        block_id=flat(block_2d), resolution_m=cell_size_m,
    )

    # 5. Deforestation-only AD over the 9-year HRP (Dec 2014 -> Dec 2023), allocated with the selected model
    hrp_years = 9.0
    defor_hrp_ha = dcal_ha + dconf_ha
    total_defor_hrp_ha = float(defor_hrp_ha.sum())
    aoi_defor_ad_ha_yr = total_defor_hrp_ha / hrp_years
    total_degr_ha = float(degr_ha.sum())
    aoi_degr_ad_ha_yr = total_degr_ha / hrp_years
    bvp_years = int(redd_params.get("baseline_validity_period_years", 5))
    alloc = jnr.vt0007_application_allocation(
        selected_model=bench["selected_model"], nrt_m=bench["negligible_risk_threshold_m"], resolution_m=cell_size_m,
        dist_t1_m=flat(dist_t1_2d), dist_t3_m=flat(dist_t3_2d),
        forest_t1_mask=fmask1, forest_t3_mask=fmask3, forest_t1_ha=f1_ha, forest_t3_ha=f3_ha,
        defor_hrp_ha=defor_hrp_ha, alt_score_t1=model_res["risk_probability_t1"], alt_score_t3=risk_t3,
        alt_edges=bench["_alt_class_edges"], annual_ad_ha_yr=aoi_defor_ad_ha_yr, bvp_years=bvp_years,
    )
    allocated = alloc["allocated_ad_ha_yr"]
    total_f3 = float(f3_ha[fmask3].sum())
    naive = np.where(fmask3, aoi_defor_ad_ha_yr * f3_ha / max(total_f3, 1e-9), 0.0)

    pts["forest_2014_frac"] = np.round(flat(f1_frac), 4)
    pts["forest_2019_frac"] = np.round(flat(f2_frac), 4)
    pts["forest_2023_frac"] = np.round(flat(f3_frac), 4)
    pts["forest_2023"] = use & (flat(f3_frac) >= 0.5)
    pts["defor_2015_2019_frac"] = np.round(flat(dcal_frac), 4)
    pts["defor_2020_2023_frac"] = np.round(flat(dconf_frac), 4)
    pts["degradation_diag_frac"] = np.round(flat(degr_frac), 4)
    pts["dist_nonforest_2014_m"] = np.round(flat(dist_t1_2d), 1)
    pts["dist_nonforest_2023_m"] = np.round(flat(dist_t3_2d), 1)
    pts["elev_m"] = np.round(elev_1d, 1)
    pts["slope_deg"] = np.round(flat(slope_2d), 2)
    pts["logistic_risk_prob_2019"] = np.round(model_res["risk_probability_t2"], 5)
    pts["logistic_risk_prob_2023"] = np.round(risk_t3, 5)
    pts["vt0007_class_2023"] = alloc["classes_t3"].astype(int)
    pts["allocated_ad_ha_yr"] = np.round(allocated, 6)
    pts["naive_ad_ha_yr"] = np.round(naive, 6)
    pts["coarse_block_id"] = flat(block_2d)

    h_vals, h_nd = _sample_raster_crs_safe(hansen_path, pts, indexes=[1])
    pts["hansen_ge30"] = ((h_vals[:, 0] != h_nd) & (h_vals[:, 0] >= 30)).astype(bool)

    # Map tiers from allocated density per forest hectare (selected model)
    dens_per_ha = np.where(fmask3 & (f3_ha > 0), allocated / np.maximum(f3_ha, 1e-9), np.nan)
    fd = dens_per_ha[fmask3 & pts["forest_2023"].values]
    q60, q85 = (float(np.nanquantile(fd, 0.60)), float(np.nanquantile(fd, 0.85))) if fd.size else (np.inf, np.inf)
    tier = np.full(len(pts), "Non_Forest_2023", dtype=object)
    f23 = pts["forest_2023"].values
    tier[f23] = "Low_Allocated_Density_Interior"
    tier[f23 & (dens_per_ha >= q60)] = "Moderate_Allocated_Density"
    tier[f23 & (dens_per_ha >= q85)] = "High_Allocated_Density_Frontier"
    tier[(flat(dcal_frac) + flat(dconf_frac)) >= 0.01] = "Deforested_2015_2023"
    pts["redd_risk_tier"] = tier

    # Leakage-belt distances need the full lattice (cells outside the AOI box carry no forest anyway)
    import shapely

    lattice_geoms = pts.geometry.values

    # Clip to AOI cells for outputs
    pts_full = pts
    pts = pts[in_aoi].reset_index(drop=True)
    pts["area_ha"] = round(cell_ha_exact, 4)

    kh_m = kh.to_crs(ctx.local_metric_crs)[["kh_code", "is_statutory_protected", "geometry"]]
    j_kh = gpd.sjoin(pts[["geometry"]], kh_m, how="left", predicate="within")
    first_kh = j_kh.groupby(level=0).first().reindex(pts.index)
    pts["kh_code"] = first_kh["kh_code"].fillna("OTHER").astype(str)

    # 6. Evaluate synthetic diagnostic strata (each treated as a hypothetical UDef PA)
    parcels = _build_redd_strata(cfg, kh, ctx.bbox_wgs84, ctx.aoi_id)
    p_m = parcels.to_crs(ctx.local_metric_crs)
    j_par = gpd.sjoin(pts[["geometry"]], p_m[["parcel_id", "geometry"]], how="left", predicate="within")
    pts["parcel_id"] = j_par.groupby(level=0)["parcel_id"].first().reindex(pts.index).fillna("")

    kh_ea = kh.to_crs(ctx.equal_area_crs).copy()
    # Sourced factors (defor_ef_tco2e_ha + ef_basis + ef_source) win; otherwise the labelled placeholders.
    if "defor_ef_tco2e_ha" in redd_params:
        ef_tco2e_ha = float(redd_params["defor_ef_tco2e_ha"])
        deg_ef_tco2e_ha = float(redd_params["degradation_ef_tco2e_ha"])
        ef_basis = str(redd_params["ef_basis"])
        ef_source_status = str(redd_params["ef_source"])
        deg_ef_basis = str(redd_params.get("degradation_ef_basis", ef_basis))
    else:
        ef_tco2e_ha = float(redd_params.get("illustrative_placeholder_defor_ef_tco2e_ha", 550.0))
        deg_ef_tco2e_ha = float(redd_params.get("illustrative_placeholder_degradation_ef_tco2e_ha", 110.0))
        ef_basis = "illustrative_placeholder"
        ef_source_status = redd_params.get("ef_source")
        deg_ef_basis = ef_basis
    belt_max_m = float(redd_params.get("leakage_belt_max_width_m", 10_000.0))
    belt_min_m = float(redd_params.get("leakage_belt_min_width_m", 2_000.0))

    alloc_full = pts_full["allocated_ad_ha_yr"].values
    parcel_records: list[dict[str, Any]] = []
    for idx_p, prow in parcels.iterrows():
        pid = str(prow["parcel_id"])
        p_ea = gpd.GeoSeries([prow.geometry], crs="EPSG:4326").to_crs(ctx.equal_area_crs).iloc[0]
        p_area_ha = float(p_ea.area / 10_000.0)
        sub = pts[pts["parcel_id"] == pid]

        kh_shares: dict[str, float] = {}
        for code, grp in kh_ea.groupby("kh_code"):
            g_u = unary_union(grp.geometry.apply(make_valid).values)
            inter_a = float(p_ea.intersection(make_valid(g_u)).area)
            if inter_a > 0:
                kh_shares[str(code)] = 100.0 * inter_a / float(p_ea.area)
        dom_kh = max(kh_shares, key=kh_shares.get) if kh_shares else "OTHER"
        apl_hp_pct = round(sum(kh_shares.get(c, 0.0) for c in ("APL", "HP", "HPK", "HPT")), 2)

        f23_ha = float((sub["forest_2023_frac"].values * cell_ha_exact).sum())
        alloc_ad = float(sub["allocated_ad_ha_yr"].sum())
        naive_ad = float(sub["naive_ad_ha_yr"].sum())
        inflation_pct = round(100.0 * (naive_ad - alloc_ad) / alloc_ad, 1) if alloc_ad > 0 else None
        defor_obs_ha = float(((sub["defor_2015_2019_frac"] + sub["defor_2020_2023_frac"]) * cell_ha_exact).sum())
        degr_obs_ha = float((sub["degradation_diag_frac"] * cell_ha_exact).sum())
        fsub = sub[sub["forest_2023"]]

        # VMD0055 A1.2.2 belt emulation around this synthetic PA
        pa_geom_m = p_m.loc[idx_p, "geometry"]
        d_pa = shapely.distance(lattice_geoms, pa_geom_m)
        d_pa = np.where(shapely.within(lattice_geoms, pa_geom_m), 0.0, d_pa)
        truncated = not pa_geom_m.buffer(belt_max_m).within(aoi_m)
        belt = jnr.delineate_vmd0055_leakage_belt(
            dist_to_pa_m=d_pa, forest_ha=f3_ha, pa_area_ha=p_area_ha,
            max_width_m=belt_max_m, min_width_m=belt_min_m, buffer_truncated=truncated,
        )

        parcel_records.append(
            {
                "parcel_id": pid,
                "analysis_unit_type": "synthetic_box_not_a_project_parcel",
                "stratum_name": str(prow["stratum_name"]),
                "diagnostic_role": str(prow["diagnostic_role"]),
                "area_ha": round(p_area_ha, 2),
                "dominant_kh_code": dom_kh,
                "apl_hp_hpk_share_pct": apl_hp_pct,
                "forest_2023_ha": round(f23_ha, 1),
                "forest_2023_pct": round(100.0 * float(sub["forest_2023_frac"].mean()), 1) if len(sub) else 0.0,
                "observed_defor_2015_2023_ha": round(defor_obs_ha, 1),
                "observed_degradation_diag_ha": round(degr_obs_ha, 1),
                "mean_logistic_risk_prob_2023": round(float(fsub["logistic_risk_prob_2023"].mean()), 4) if len(fsub) else None,
                "mean_dist_nonforest_2023_m": round(float(fsub["dist_nonforest_2023_m"].mean()), 0) if len(fsub) else None,
                "mean_slope_deg": round(float(sub["slope_deg"].mean()), 2) if len(sub) else None,
                "allocated_defor_ad_ha_yr": round(alloc_ad, 3),
                "naive_uniform_ad_ha_yr": round(naive_ad, 3),
                "naive_vs_allocated_inflation_pct": inflation_pct,
                "allocated_aud_tco2e_yr": round(alloc_ad * ef_tco2e_ha, 1),
                "naive_aud_tco2e_yr": round(naive_ad * ef_tco2e_ha, 1),
                "leakage_belt_width_m": belt["belt_width_m"],
                "leakage_belt_forest_ha": belt["belt_forest_ha"],
                "leakage_belt_rule_applied": belt["rule_applied"],
                "leakage_belt_truncated_by_aoi": belt["buffer_truncated_by_aoi_data_extent"],
                "leakage_belt_allocated_ad_ha_yr": round(float(alloc_full[belt["_in_belt_mask"]].sum()), 3),
            }
        )

    nesting = jnr.compute_jnr_nesting_reconciliation(
        parcel_records=parcel_records,
        aoi_defor_ad_ha_yr=aoi_defor_ad_ha_yr,
        aoi_degradation_diag_ad_ha_yr=aoi_degr_ad_ha_yr,
        ef_tco2e_ha=ef_tco2e_ha,
        degradation_ef_tco2e_ha=deg_ef_tco2e_ha,
        ef_basis=ef_basis,
        ef_source_status=ef_source_status,
        degradation_ef_basis=deg_ef_basis,
        buffer_pct=float(redd_params.get("illustrative_buffer_pct", 20.0)),
        leakage_pct=float(redd_params.get("illustrative_leakage_assumption_pct", 15.0)),
        jurisdictional_contribution_pct=float(redd_params.get("illustrative_jurisdictional_contribution_pct", 20.0)),
        ef_belowground_share=(float(redd_params["ef_belowground_share"]) if "ef_belowground_share" in redd_params else None),
        ef_belowground_share_source=redd_params.get("ef_belowground_share_source"),
    )

    podes_core = podes[podes.intersects(aoi_wgs)].copy()
    podes_summary = {
        "core_villages_matched": int(len(podes_core)),
        "villages_with_social_forestry": int(podes_core["has_social_forestry_2023"].fillna(False).sum()),
        "villages_with_tanah_kas_or_ulayat": int(podes_core["has_tanah_kas_desa_or_ulayat"].fillna(False).sum()),
        "villages_with_karhutla_2023_24": int(podes_core["karhutla_occurred_2023_2024"].fillna(False).sum()),
        "villages_with_flood_2023_24": int(podes_core["flood_occurred_2023_2024"].fillna(False).sum()),
        "total_sktm_poverty_letters_2023": int(pd.to_numeric(podes_core["sktm_poverty_letters_2023"], errors="coerce").fillna(0).sum()),
    }

    model_summary = {k: v for k, v in model_res.items() if not k.startswith("_") and not k.startswith("risk_probability")}
    bench_summary = {k: v for k, v in bench.items() if not k.startswith("_")}
    checks, flags = jnr.evaluate_jnr_vm0048_stress_tests(
        model_stats=model_summary,
        benchmark=bench_summary,
        parcel_records=parcel_records,
        nesting_summary=nesting,
        podes_summary=podes_summary,
        cfg=cfg,
    )

    aoi_summary = {
        "aoi_id": ctx.aoi_id,
        "aoi_area_ha": round(aoi_ea_ha, 1),
        "forest_2014_ha": round(float(f1_ha.sum()), 1),
        "forest_2023_ha": round(float(f3_ha.sum()), 1),
        "observed_defor_2015_2023_ha": round(total_defor_hrp_ha, 1),
        "observed_defor_calibration_2015_2019_ha": round(float(dcal_ha.sum()), 1),
        "observed_defor_confirmation_2020_2023_ha": round(float(dconf_ha.sum()), 1),
        "aoi_defor_ad_ha_yr": round(aoi_defor_ad_ha_yr, 2),
        "out_of_scope_degradation_diag_2015_2023_ha": round(total_degr_ha, 1),
        "out_of_scope_degradation_diag_ad_ha_yr": round(aoi_degr_ad_ha_yr, 2),
        "hrp_years": hrp_years,
        "baseline_validity_period_years": bvp_years,
        "selected_allocation_model": bench["selected_model"],
        "allocation_adjustment_ratio": alloc["adjustment_ratio"],
        "allocation_conservation_err_ha": alloc["allocation_conservation_err_ha"],
        "hansen_vs_jrc_2023_drift_pct": round(100.0 * float((pts["hansen_ge30"] & (~pts["forest_2023"])).mean()), 2),
    }
    aoi_summary["firms_viirs_375m_active_fire"] = _firms_summary(catalog, hist)

    proj_name = cfg.get("project", {}).get("name", ctx.aoi_id)
    j_ctx = cfg.get("project", {}).get("jurisdictional_context", {})
    j_prog = j_ctx.get("jurisdictional_program", "provincial jurisdictional program")
    envelope = build_twin_track_envelope(
        module_id="07_redd_jnr_vm0048",
        project_id=ctx.project_id,
        compliance_level="screening_proxy",
        verra_clauses=[
            "VCS-v5-VM0048-v1.0-AUD-only",
            "VMD0055-v1.2-Avoiding-Unplanned-Deforestation",
            "VMD0055-A1.2.2-Leakage-Belt-Emulated",
            "VT0007-v1.0-Benchmark-and-MedAE-Emulated-AOI-Scale",
            "Indonesia-Perpres110-2025-SRUK-SRN-PPI",
            "Indonesia-Permenhut-6-2026",
        ],
        claim_summary=(
            f"Screened avoided unplanned DEFORESTATION across {aoi_ea_ha:,.0f} ha of {proj_name} ({j_prog}). Deforestation-only AD "
            f"(JRC TMF, Dec 2014 to Dec 2023) = {aoi_defor_ad_ha_yr:.1f} ha/yr; degradation ({aoi_degr_ad_ha_yr:.1f} ha/yr) is reported "
            f"separately as out of VM0048 v1.0 scope. An AOI-scale VT0007 emulation selected the {bench['selected_model']} model "
            f"(benchmark MedAE fit/prediction {bench['benchmark_distance_to_edge']['fit_medae_ha']:.2f}/"
            f"{bench['benchmark_distance_to_edge']['prediction_medae_ha']:.2f} ha vs logistic "
            f"{bench['alternative_logistic']['fit_medae_ha']:.2f}/{bench['alternative_logistic']['prediction_medae_ha']:.2f} ha). "
            f"Illustrative AOI AUD baseline = {nesting['aoi_aud_baseline_tco2e_yr']:,.0f} tCO2e/yr at an EF of {ef_tco2e_ha:g} tCO2e/ha ({ef_basis}). "
            "These are screening_proxy values pending Verra's jurisdictional AD and allocated risk map, field biomass plots, SRUK/Kemenhut approval "
            "and SRN-PPI registration."
        ),
        claim_metrics=_sanitize_json(
            {
                "aoi_summary": aoi_summary,
                "logistic_risk_diagnostic": model_summary,
                "vt0007_benchmark_emulation": bench_summary,
                "jnr_nesting_reconciliation": nesting,
                "podes_village_safeguards": podes_summary,
                "parcels": parcel_records,
            }
        ),
        assumptions=[
            nesting["note"],
            f"NOTE (Scope): VM0048 v1.0 + VMD0055 credit avoided unplanned deforestation only. Across {ctx.aoi_id}, JRC TMF shows {total_defor_hrp_ha:.1f} ha of deforestation over the 9-year HRP ({aoi_defor_ad_ha_yr:.1f} ha/yr), which is the only headline input; {total_degr_ha:.1f} ha of undisturbed-to-degraded transitions are an out-of-scope diagnostic.",
            "NOTE (Risk Models): The logistic model is a project-built diagnostic, not VT0007. Its covariates are distance to non-forest at the start of each period plus static terrain; the 2025 Kawasan Hutan map and 2024 WorldPop are excluded to avoid temporal leakage. The VT0007 benchmark and MedAE tests are emulated at AOI scale with the departures listed in vt0007_benchmark_emulation.",
            "NOTE (Synthetic Analysis Units): The four strata are hand-drawn rectangles, not real project parcels or concessions; each is treated as a hypothetical UDef PA for the leakage-belt emulation.",
            f"NOTE (Nesting): {j_prog} is a World Bank program, not a VCS JNR program; no evidence of a VCS-registered JNR program for this province was found (Verra registry not queried). The playbook standards audit reports that Verra's activity-data table lists Indonesia as one national jurisdiction (not re-read for this module).",
        ],
        stress_checks=_sanitize_json(checks),
        vvb_priority_flags=flags,
        validate=True,
    )

    report_path = out_dir / "twin_track_report.json"
    report_path.write_text(json.dumps(_sanitize_json(envelope), indent=2, allow_nan=False) + "\n", encoding="utf-8")

    parcels_out = parcels[["parcel_id", "geometry"]].merge(pd.DataFrame(parcel_records), on="parcel_id", how="left")
    parcels_out.to_parquet(out_dir / "redd_parcel_summary.parquet", compression="zstd", index=False)
    pts.to_parquet(out_dir / "redd_grid_250m.parquet", compression="zstd", index=False)

    grid_meta = {
        "crs": ctx.local_metric_crs,
        "cell_size_m": cell_size_m,
        "nx": nx,
        "ny": ny,
        "origin_x": origin_x,
        "top_y": top_y,
        "total_cells": int(len(pts)),
        "bbox_wgs84": list(ctx.bbox_wgs84),
        "bounds_wgs84": list(ctx.bbox_wgs84),
    }

    if export_web:
        web_subdir = cfg.get("data_mode", {}).get("web_export_subdir", "kaltim_jnr_vm0048")
        web_dir = REPO_ROOT / "docs" / "data" / web_subdir
        web_dir.mkdir(parents=True, exist_ok=True)

        kh_area_ha = {}
        for code, grp in kh_ea.groupby("kh_code"):
            g_u = unary_union(grp.geometry.apply(make_valid).values)
            kh_area_ha[str(code)] = round(float(aoi_ea.intersection(make_valid(g_u)).area / 10_000.0), 1)

        hist_df = hist.copy()
        hist_df["year"] = hist_df["year_month"].astype(str).str.slice(0, 4).astype(int)
        hist_df["burned_ha"] = hist_df["mcd64a1_burned_area_m2"] / 10_000.0
        # Months with < 50% MCD64A1 valid data (QA bit 1, e.g. Oct 2015 haze) are UNMAPPED, not 0 ha;
        # annual sums cover mapped months only and years with an unmapped Aug-Oct month are flagged.
        if "mcd64a1_valid_data_pct" in hist_df.columns:
            _unm = pd.to_numeric(hist_df["mcd64a1_valid_data_pct"], errors="coerce") < 50.0
        else:
            _unm = pd.Series(False, index=hist_df.index)
        hist_df["mcd64a1_unmapped"] = _unm & hist_df["burned_ha"].notna()
        hist_df.loc[hist_df["mcd64a1_unmapped"], "burned_ha"] = float("nan")
        hist_df["month"] = hist_df["year_month"].astype(str).str.slice(5, 7).astype(int)
        hist_df["fire_season_unmapped"] = hist_df["mcd64a1_unmapped"] & hist_df["month"].isin([8, 9, 10])
        ann_fire = hist_df.groupby("year").agg(
            burned_ha=("burned_ha", lambda x: x.sum(min_count=1)),
            unmapped_months=("mcd64a1_unmapped", "sum"),
            fire_season_unmapped=("fire_season_unmapped", "any"),
        ).reset_index()
        ann_fire["burned_ha"] = ann_fire["burned_ha"].fillna(0.0)
        from vcsdmrv.enso import resolve_el_nino_years

        el_nino_yrs, el_nino_src = resolve_el_nino_years(cfg.get("stress_test", {}).get("el_nino_replay_years"))

        web_summary = {
            "project_id": ctx.project_id,
            "aoi_id": ctx.aoi_id,
            "bbox_wgs84": list(ctx.bbox_wgs84),
            "twin_track": envelope,
            "grid_meta": grid_meta,
            "kh_area_ha": kh_area_ha,
            "risk_tier_counts": {str(k): int(v) for k, v in pts["redd_risk_tier"].value_counts().items()},
            "annual_fire": [
                {
                    "year": int(r["year"]),
                    "burned_ha": round(float(r["burned_ha"]), 1),
                    "mcd64a1_unmapped_months": int(r["unmapped_months"]),
                    "fire_season_unmapped_lower_bound": bool(r["fire_season_unmapped"]),
                    "is_el_nino": int(r["year"]) in el_nino_yrs,
                }
                for _, r in ann_fire.iterrows()
            ],
            "el_nino_years": el_nino_yrs,
            "el_nino_years_source": el_nino_src,
            "cmip6_rows": cckp.to_dict(orient="records"),
        }
        (web_dir / "jnr_summary.json").write_text(
            json.dumps(_sanitize_json(web_summary), allow_nan=False), encoding="utf-8"
        )

        compact_cols = [
            "row", "col", "lon", "lat", "kh_code", "elev_m", "slope_deg",
            "dist_nonforest_2023_m", "forest_2023", "logistic_risk_prob_2023", "vt0007_class_2023",
            "allocated_ad_ha_yr", "redd_risk_tier", "parcel_id",
        ]
        (web_dir / "jnr_grid_250m.json").write_text(
            json.dumps({"meta": grid_meta, "rows": _sanitize_json(pts[compact_cols].to_dict(orient="records"))}, allow_nan=False),
            encoding="utf-8",
        )

        parcels_web = parcels_out.copy()
        parcels_web["unit_id"] = parcels_web["parcel_id"].str.replace(r"^[A-Z]+-", "", regex=True)
        parcels_web.to_file(web_dir / "jnr_parcels.geojson", driver="GeoJSON")

    return {
        "project_id": ctx.project_id,
        "overall_status": envelope["stress_test"]["overall_status"],
        "selected_allocation_model": bench["selected_model"],
        "oos_roc_auc_confirmation": model_summary["oos_roc_auc_confirmation"],
        "benchmark_medae_fit_pred_ha": [bench["benchmark_distance_to_edge"]["fit_medae_ha"], bench["benchmark_distance_to_edge"]["prediction_medae_ha"]],
        "logistic_medae_fit_pred_ha": [bench["alternative_logistic"]["fit_medae_ha"], bench["alternative_logistic"]["prediction_medae_ha"]],
        "aoi_defor_ad_ha_yr": round(aoi_defor_ad_ha_yr, 2),
        "grid_cells": int(len(pts)),
        "report_path": str(report_path),
    }



def _firms_summary(catalog, hist_df):
    """NASA FIRMS VIIRS 375 m annual detections vs MCD64A1 (shared with Module 03)."""
    path = Path(__file__).resolve().parents[1] / "03_climate_risk" / "historical_forensics.py"
    spec = importlib.util.spec_from_file_location("m03_hist_firms", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.firms_summary_from_catalog(catalog, hist_df)

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Module 07: VM0048 v1.0 + VMD0055 avoided unplanned deforestation screening.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config" / "projects" / "kaltim_jnr_vm0048.yaml",
        help="Path to project YAML configuration.",
    )
    parser.add_argument("--no-web-export", action="store_true")
    args = parser.parse_args(argv)
    res = run_module_07(args.config, export_web=not args.no_web_export)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
