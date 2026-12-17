"""CLI & Python orchestrator for Module 07: Jurisdictional & Nested REDD+ (VM0048 / VMD0055 / VT0007 / JNR).

Runs 100% offline against `data/aois/kaltim_jnr_vm0048/` (Berau, East Kalimantan FCPF ER-P corridor,
`EPSG:32650` UTM Zone 50N) resolved via `config/projects/kaltim_jnr_vm0048.yaml`:
1. Builds an AOI-clipped 250 m spatial lattice (`EPSG:32650`) and samples the 10-band JRC TMF stack
   (`2014-2023`), GEM-15 DTM elevation & terrain slope, WorldPop 2024 density, Hansen GFC, and
   KLHK Kawasan Hutan 2025 (`HL`, `HPT`, `HP`, `APL`).
2. Fits an out-of-sample validated **Shadow VT0007 Deforestation Risk Model** (L2-regularized
   logistic regression calibrated on 2014-2019 JRC TMF loss and validated out-of-sample on 2020-2023
   loss using exact ROC-AUC & Top-20% capture lift).
3. Allocates the AOI's historical annual deforestation rate (`AD_J`) proportionally to pixel risk
   weights (exact mass conservation) across surviving 2023 forest, compares `VT0007` risk-weighted
   baselines against legacy uniform baselines to expose baseline inflation, and reconciles 4
   diagnostic Berau strata (`KALTIM-REDD-01`..`04`) under **JNR v4.1 Scenario 2** & **Indonesia SRN PPI**.
4. Emits strict RFC-8259 JSON Twin-Track outputs (`twin_track_report.json` validated against
   `stress_test_schema.json`) and web bundles under `docs/data/kaltim_jnr_vm0048/`.

NOTE (`screening_proxy` ONLY):
- Under Verra VM0048 v1.0 & VMD0055 v1.1, projects CANNOT self-generate jurisdiction-wide VT0007
  risk maps or activity data allocations for credit issuance. All outputs carry
  `compliance_level = "screening_proxy"` pending official Verra VT0007 data, local biomass plots,
  and written East Kalimantan FCPF / KLH-Kemenhut SRN PPI authorization (Perpres No. 110/2025).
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
    """Four deterministic Berau FCPF diagnostic strata spanning HL interior, HPT ridge, HP frontier, and APL edge."""
    minx, miny, maxx, maxy = bbox_wgs84
    # Place 4 clean 3.3 x 3.3 km (~1,100 ha) diagnostic boxes across the four quadrants of Berau AOI
    # (exact KH class composition is computed dynamically in EPSG:6933 so no label is ever assumed!)
    specs = [
        (
            "KALTIM-REDD-01",
            "Berau_NW_HPT_Production_Interior",
            "North-west Berau Limited Production Forest (HPT) interior stratum testing PBPH selective-logging scrutiny and low-threat baseline inflation under uniform vs. VT0007 allocation.",
            minx + 0.025, maxy - 0.055, minx + 0.058, maxy - 0.022,
        ),
        (
            "KALTIM-REDD-02",
            "Berau_SW_HL_HPT_Ridge_Stratum",
            "South-west Berau mixed Protection/Limited Production Forest (79% HL, 21% HPT) steep-ridge stratum testing edge risk concentration and FCPF nesting.",
            minx + 0.030, miny + 0.025, minx + 0.063, miny + 0.058,
        ),
        (
            "KALTIM-REDD-03",
            "Berau_NE_HL_Protected_Slope",
            "North-east Berau Protection Forest (HL) steep karst/ridge stratum testing VT0007 low-accessibility allocation vs. legacy uniform baseline inflation.",
            maxx - 0.065, maxy - 0.060, maxx - 0.032, maxy - 0.027,
        ),
        (
            "KALTIM-REDD-04",
            "Berau_SE_Village_APL_Frontier",
            "South-east Berau village/APL/HP frontier stratum testing active edge risk, 5 km VMD0055 leakage belt, and BPS PODES 2024 safeguards.",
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
        (f"{tag}-REDD-01", f"{tag}_NW_Stratum", "North-west diagnostic REDD+ stratum.", minx + 0.025, maxy - 0.055, minx + 0.058, maxy - 0.022),
        (f"{tag}-REDD-02", f"{tag}_SW_Stratum", "South-west diagnostic REDD+ stratum.", minx + 0.030, miny + 0.025, minx + 0.063, miny + 0.058),
        (f"{tag}-REDD-03", f"{tag}_NE_Stratum", "North-east diagnostic REDD+ stratum.", maxx - 0.065, maxy - 0.060, maxx - 0.032, maxy - 0.027),
        (f"{tag}-REDD-04", f"{tag}_SE_Stratum", "South-east diagnostic REDD+ stratum.", maxx - 0.060, miny + 0.025, maxx - 0.027, miny + 0.058),
    ]
    return gpd.GeoDataFrame(
        {"parcel_id": [s[0] for s in specs], "stratum_name": [s[1] for s in specs], "diagnostic_role": [s[2] for s in specs]},
        geometry=[box(s[3], s[4], s[5], s[6]) for s in specs],
        crs="EPSG:4326",
    )


def run_module_07(config_path: Path, export_web: bool = True) -> dict[str, Any]:
    """Execute Module 07 (East Kalimantan Berau JNR + VM0048 / VT0007 Shadow Risk) offline."""
    ctx = load_project_context(config_path, repo_root=REPO_ROOT)
    catalog = ctx.load_catalog(load_env_file=False)
    cfg = ctx.raw_config
    redd_params = cfg.get("redd_parameters", {})
    out_dir = ctx.outputs_dir / "07_redd_jnr_vm0048"
    out_dir.mkdir(parents=True, exist_ok=True)

    def _res(ds_id: str) -> Path:
        return Path(catalog.resolve(ds_id, resolution_order=["bundled"]).uri)

    kh = gpd.read_parquet(_res("klhk_kawasan_hutan_2025"))
    podes = gpd.read_parquet(_res("bps_podes_2024_desa"))
    jrc_path = _res("jrc_tmf")
    hansen_path = _res("hansen_gfc_comparison")
    gem15_path = _res("topography_gem15_copdem")
    wp_path = _res("worldpop_population_2024")
    hist = pd.read_parquet(_res("climate_historical_fire"))
    cckp = pd.read_parquet(_res("climate_cmip6_cckp"))

    aoi_wgs = box(*ctx.bbox_wgs84)
    aoi_m = gpd.GeoSeries([aoi_wgs], crs="EPSG:4326").to_crs(ctx.local_metric_crs).iloc[0]
    aoi_ea = gpd.GeoSeries([aoi_wgs], crs="EPSG:4326").to_crs(ctx.equal_area_crs).iloc[0]
    aoi_ea_ha = float(aoi_ea.area / 10_000.0)

    # 1. Build AOI-clipped 250 m spatial lattice in EPSG:32650 (UTM 50N)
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

    # 2. Aggregate native 30 m JRC TMF (Dec2014..Dec2023) per 250 m cell (never lose 30 m clearing/degradation!)
    # JRC TMF classes: 1=Undisturbed, 2=Degraded, 3=Deforested, 4=Regrowth, 5=Water, 6=Other
    from rasterio.warp import reproject, Resampling

    with rasterio.open(jrc_path) as src:
        jrc_30m = src.read()  # (10, H, W)
        src_tr, src_crs = src.transform, src.crs
        # Native 30 m indicators (exact counts before aggregation)
        undist14_30 = (jrc_30m[0] == 1).astype(np.float32)
        f14_30 = np.isin(jrc_30m[0], [1, 2]).astype(np.float32)
        f19_30 = np.isin(jrc_30m[5], [1, 2]).astype(np.float32)
        f23_30 = np.isin(jrc_30m[9], [1, 2]).astype(np.float32)
        # Forest disturbance (VM0048 covers BOTH Deforestation AND Forest Degradation!):
        # Undisturbed(1) -> Degraded(2)/Deforested(3..6), OR Degraded(2) -> Deforested(3..6)
        dist14_19_30 = (((jrc_30m[0] == 1) & (jrc_30m[5] != 1)) | ((jrc_30m[0] == 2) & (~np.isin(jrc_30m[5], [1, 2])))).astype(np.float32)
        dist20_23_30 = (((jrc_30m[5] == 1) & (jrc_30m[9] != 1)) | ((jrc_30m[5] == 2) & (~np.isin(jrc_30m[9], [1, 2])))).astype(np.float32)
        defor14_23_30 = (np.isin(jrc_30m[0], [1, 2]) & (~np.isin(jrc_30m[9], [1, 2]))).astype(np.float32)

        dst_tr = rasterio.transform.from_origin(origin_x, top_y, cell_size_m, cell_size_m)
        def _agg250(arr30: np.ndarray) -> np.ndarray:
            out2d = np.zeros((ny, nx), dtype=np.float32)
            reproject(
                source=arr30, destination=out2d,
                src_transform=src_tr, src_crs=src_crs,
                dst_transform=dst_tr, dst_crs=ctx.local_metric_crs,
                resampling=Resampling.average,
            )
            return out2d

        f14_frac_2d = _agg250(f14_30)
        f19_frac_2d = _agg250(f19_30)
        f23_frac_2d = _agg250(f23_30)
        dist14_19_frac_2d = _agg250(dist14_19_30)
        dist20_23_frac_2d = _agg250(dist20_23_30)
        defor14_23_frac_2d = _agg250(defor14_23_30)

    f14_full = f14_frac_2d.ravel() >= 0.5
    f19_full = f19_frac_2d.ravel() >= 0.5
    f23_full = f23_frac_2d.ravel() >= 0.5

    # Distance to 2014 non-forest/disturbed edge (meters) on 2D raster lattice
    intact14_2d = f14_frac_2d >= 0.90
    dist_edge_2d = distance_transform_edt(intact14_2d) * cell_size_m
    pts["dist_edge_2014_m"] = np.round(dist_edge_2d.ravel(), 1)
    pts["forest_2023_frac"] = np.round(f23_frac_2d.ravel(), 4)
    pts["disturb_2014_2019_frac"] = np.round(dist14_19_frac_2d.ravel(), 4)
    pts["disturb_2020_2023_frac"] = np.round(dist20_23_frac_2d.ravel(), 4)
    pts["pure_defor_2014_2023_frac"] = np.round(defor14_23_frac_2d.ravel(), 4)

    # Sample GEM-15 elevation & compute terrain slope (degrees) on 2D lattice
    gem_vals, gem_nd = _sample_raster_crs_safe(gem15_path, pts, indexes=[1])
    elev_1d = np.where((gem_vals[:, 0] != gem_nd) & np.isfinite(gem_vals[:, 0]), gem_vals[:, 0] * 0.1, np.nan)
    elev_2d = elev_1d.reshape((ny, nx))
    med_elev = float(np.nanmedian(elev_2d))
    elev_filled = np.where(np.isfinite(elev_2d), elev_2d, med_elev)
    gy, gx = np.gradient(elev_filled, cell_size_m)
    slope_deg_2d = np.degrees(np.arctan(np.hypot(gx, gy)))
    pts["elev_m"] = np.round(elev_1d, 1)
    pts["slope_deg"] = np.round(slope_deg_2d.ravel(), 2)

    # Sample WorldPop 2024 (persons per 100 m cell -> * 100 = ppl/km2)
    wp_vals, wp_nd = _sample_raster_crs_safe(wp_path, pts, indexes=[1])
    wp_ok = (wp_vals[:, 0] != wp_nd) & np.isfinite(wp_vals[:, 0]) & (wp_vals[:, 0] >= 0)
    pts["pop_dens_km2"] = np.where(wp_ok, np.round(wp_vals[:, 0] * 100.0, 2), 0.0)

    # Sample Hansen GFC (>=30% loss-adjusted tree cover) for plantation drift audit
    h_vals, h_nd = _sample_raster_crs_safe(hansen_path, pts, indexes=[1])
    pts["hansen_ge30"] = ((h_vals[:, 0] != h_nd) & (h_vals[:, 0] >= 30)).astype(bool)

    # Forest transition flags (cell-level disturbance event = >=1% of 250 m cell disturbed in window)
    pts["forest_2014"] = f14_full
    pts["defor_2014_2019"] = (f14_full & (pts["disturb_2014_2019_frac"].values >= 0.01)).astype(int)
    pts["forest_2019"] = f19_full
    pts["defor_2020_2023"] = (f19_full & (pts["disturb_2020_2023_frac"].values >= 0.01)).astype(int)
    pts["forest_2023"] = f23_full

    # Clip strictly to AOI box now that 2D EDT & slope are computed
    pts = pts[in_aoi].reset_index(drop=True)
    # Exact per-cell equal-area ha (scaled so sum of AOI cells equals exact EPSG:6933 AOI area)
    cell_ha_exact = aoi_ea_ha / len(pts)
    pts["area_ha"] = round(cell_ha_exact, 4)

    # Spatial join with KLHK Kawasan Hutan 2025
    kh_m = kh.to_crs(ctx.local_metric_crs)[["kh_code", "is_statutory_protected", "geometry"]]
    j_kh = gpd.sjoin(pts[["geometry"]], kh_m, how="left", predicate="within")
    first_kh = j_kh.groupby(level=0).first().reindex(pts.index)
    pts["kh_code"] = first_kh["kh_code"].fillna("OTHER").astype(str)
    pts["is_apl_or_hp"] = pts["kh_code"].isin(["APL", "HP", "HPK"]).astype(float)

    # 3. Fit & validate Shadow VT0007 Risk Model (2014-2019 calib -> 2020-2023 OOS validation)
    feature_names = ["dist_edge_2014_m", "elev_m", "slope_deg", "log1p_pop_dens", "is_apl_or_hp"]
    X_mat = np.column_stack(
        [
            pts["dist_edge_2014_m"].values,
            np.where(np.isfinite(pts["elev_m"].values), pts["elev_m"].values, med_elev),
            pts["slope_deg"].values,
            np.log1p(np.maximum(pts["pop_dens_km2"].values, 0.0)),
            pts["is_apl_or_hp"].values,
        ]
    )
    model_res = jnr.fit_shadow_vt0007_risk_model(
        X_features=X_mat,
        feature_names=feature_names,
        forest_2014_mask=pts["forest_2014"].values,
        defor_calib_2014_2019=pts["defor_2014_2019"].values,
        forest_2019_mask=pts["forest_2019"].values,
        defor_val_2020_2023=pts["defor_2020_2023"].values,
    )
    pts["vt0007_risk_prob"] = np.round(model_res["risk_probability"], 5)

    # Compute observed 9-year (2014->2023) AOI annual forest disturbance (degradation + deforestation) & pure deforestation
    pure_defor_14_23_ha = float((pts["pure_defor_2014_2023_frac"].values * cell_ha_exact).sum())
    total_disturb_14_23_ha = float(((pts["disturb_2014_2019_frac"].values + pts["disturb_2020_2023_frac"].values) * cell_ha_exact).sum())
    jurisdictional_ad_ha_yr = total_disturb_14_23_ha / 9.0

    alloc = jnr.allocate_vt0007_activity_data(
        cell_area_ha=pts["forest_2023_frac"].values * cell_ha_exact,
        forest_2023_mask=pts["forest_2023"].values,
        risk_probability=model_res["risk_probability"],
        jurisdictional_annual_ad_ha_yr=jurisdictional_ad_ha_yr,
    )
    pts["vt0007_ad_ha_yr"] = np.round(alloc["vt0007_allocated_ad_ha_yr"], 5)
    pts["naive_ad_ha_yr"] = np.round(alloc["uniform_naive_ad_ha_yr"], 5)

    # Risk stratum tier for web map visualization
    f23_risk = pts.loc[pts["forest_2023"], "vt0007_risk_prob"]
    q60, q85 = float(f23_risk.quantile(0.60)), float(f23_risk.quantile(0.85))
    r_tier = np.full(len(pts), "Non_Forest_2023", dtype=object)
    r_tier[pts["forest_2023"].values] = "Low_Risk_Interior_Forest"
    r_tier[pts["forest_2023"].values & (pts["vt0007_risk_prob"].values >= q60)] = "Moderate_Risk_Transition"
    r_tier[pts["forest_2023"].values & (pts["vt0007_risk_prob"].values >= q85)] = "High_Risk_VT0007_Frontier"
    r_tier[(pts["defor_2014_2019"].values == 1) | (pts["defor_2020_2023"].values == 1)] = "Deforested_2014_2023"
    pts["redd_risk_tier"] = r_tier

    # 4. Evaluate 4 diagnostic strata
    parcels = _build_redd_strata(cfg, kh, ctx.bbox_wgs84, ctx.aoi_id)
    p_m = parcels.to_crs(ctx.local_metric_crs)
    j_par = gpd.sjoin(pts[["geometry"]], p_m[["parcel_id", "geometry"]], how="left", predicate="within")
    pts["parcel_id"] = j_par.groupby(level=0)["parcel_id"].first().reindex(pts.index).fillna("")

    kh_ea = kh.to_crs(ctx.equal_area_crs).copy()
    ef_tco2e_ha = float(redd_params.get("default_forest_ef_tco2e_ha", 550.0))
    deg_ef_tco2e_ha = float(redd_params.get("degradation_ef_tco2e_ha", 110.0))
    pure_defor_ad_ha_yr = pure_defor_14_23_ha / 9.0
    defor_share_aoi = (pure_defor_ad_ha_yr / jurisdictional_ad_ha_yr) if jurisdictional_ad_ha_yr > 0 else 1.0
    blended_ef_tco2e_ha = defor_share_aoi * ef_tco2e_ha + (1.0 - defor_share_aoi) * deg_ef_tco2e_ha

    parcel_records: list[dict[str, Any]] = []
    for _, prow in parcels.iterrows():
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
        f23_pct = round(100.0 * float(sub["forest_2023_frac"].mean()), 1) if len(sub) else 0.0
        vt_ad = float(sub["vt0007_ad_ha_yr"].sum())
        naive_ad = float(sub["naive_ad_ha_yr"].sum())
        inflation_pct = round(100.0 * (naive_ad - vt_ad) / max(vt_ad, 1e-6), 1) if vt_ad > 0 else 0.0
        mean_risk = round(float(sub.loc[sub["forest_2023"], "vt0007_risk_prob"].mean()), 4) if sub["forest_2023"].any() else 0.0
        # Exact continuous 30 m-aggregated disturbance & pure clear-cut hectares (never binary cell overcount!)
        disturb_obs_ha = float(((sub["disturb_2014_2019_frac"] + sub["disturb_2020_2023_frac"]) * cell_ha_exact).sum())
        pure_defor_obs_ha = float((sub["pure_defor_2014_2023_frac"] * cell_ha_exact).sum())

        parcel_records.append(
            {
                "parcel_id": pid,
                "stratum_name": str(prow["stratum_name"]),
                "diagnostic_role": str(prow["diagnostic_role"]),
                "area_ha": round(p_area_ha, 2),
                "dominant_kh_code": dom_kh,
                "apl_hp_hpk_share_pct": apl_hp_pct,
                "forest_2023_ha": round(f23_ha, 1),
                "forest_2023_pct": f23_pct,
                "observed_disturbance_2014_2023_ha": round(disturb_obs_ha, 1),
                "observed_pure_defor_2014_2023_ha": round(pure_defor_obs_ha, 1),
                "observed_defor_2014_2023_ha": round(disturb_obs_ha, 1),
                "mean_vt0007_risk_prob": mean_risk,
                "mean_dist_edge_m": round(float(sub["dist_edge_2014_m"].mean()), 0) if len(sub) else 0.0,
                "mean_slope_deg": round(float(sub["slope_deg"].mean()), 2) if len(sub) else 0.0,
                "vt0007_allocated_ad_ha_yr": round(vt_ad, 2),
                "naive_uniform_ad_ha_yr": round(naive_ad, 2),
                "naive_vs_vt0007_inflation_pct": inflation_pct,
                "vt0007_aud_defor_only_tco2e_yr": round((vt_ad * defor_share_aoi) * ef_tco2e_ha, 1),
                "vt0007_gross_tco2e_yr": round(vt_ad * blended_ef_tco2e_ha, 1),
                "naive_gross_tco2e_yr": round(naive_ad * blended_ef_tco2e_ha, 1),
            }
        )

    nesting = jnr.compute_jnr_nesting_reconciliation(
        parcel_records=parcel_records,
        jurisdictional_ad_ha_yr=jurisdictional_ad_ha_yr,
        pure_defor_ad_ha_yr=pure_defor_ad_ha_yr,
        ef_tco2e_ha=ef_tco2e_ha,
        degradation_ef_tco2e_ha=deg_ef_tco2e_ha,
        jnr_buffer_pct=float(redd_params.get("jnr_buffer_pool_pct", 20.0)),
        leakage_pct=float(redd_params.get("illustrative_leakage_assumption_pct", 15.0)),
        provincial_contribution_pct=float(redd_params.get("illustrative_provincial_bsp_contribution_pct", 20.0)),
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

    model_summary = {k: v for k, v in model_res.items() if k != "risk_probability"}
    checks, flags = jnr.evaluate_jnr_vm0048_stress_tests(
        model_stats=model_summary,
        parcel_records=parcel_records,
        nesting_summary=nesting,
        podes_summary=podes_summary,
        cfg=cfg,
    )

    aoi_summary = {
        "aoi_id": ctx.aoi_id,
        "aoi_area_ha": round(aoi_ea_ha, 1),
        "forest_2014_ha": round(float(pts["forest_2014"].sum()) * cell_ha_exact, 1),
        "forest_2023_ha": round(float((pts["forest_2023_frac"].values * cell_ha_exact).sum()), 1),
        "observed_pure_defor_2014_2023_ha": round(pure_defor_14_23_ha, 1),
        "observed_disturbance_deg_plus_defor_2014_2023_ha": round(total_disturb_14_23_ha, 1),
        "jurisdictional_annual_ad_ha_yr": round(jurisdictional_ad_ha_yr, 2),
        "allocation_conservation_err_ha": alloc["allocation_conservation_err_ha"],
        "hansen_vs_jrc_2023_drift_pct": round(
            100.0 * float((pts["hansen_ge30"] & (~pts["forest_2023"])).mean()), 2
        ),
    }

    proj_name = cfg.get("project", {}).get("name", ctx.aoi_id)
    j_ctx = cfg.get("project", {}).get("jurisdictional_context", {})
    j_prog = j_ctx.get("jurisdictional_program", "Provincial Jurisdictional ER-P")
    envelope = build_twin_track_envelope(
        module_id="07_redd_jnr_vm0048",
        project_id=ctx.project_id,
        compliance_level="screening_proxy",
        verra_clauses=[
            "VCS-v5-VM0048-v1.0",
            "VMD0055-v1.1-Unplanned-Allocation",
            "VT0007-Shadow-Risk-Simulator",
            "JNR-v4.1-Scenario-2",
            "Indonesia-Perpres110-2025-SRN-PPI",
        ],
        claim_summary=(
            f"Calibrated a Shadow VT0007 forest-disturbance risk simulator on 2014-2019 JRC TMF disturbance across {aoi_ea_ha:,.0f} ha of "
            f"{proj_name} ({j_prog}; out-of-sample 2020-2023 ROC-AUC = {model_summary['oos_roc_auc_2020_2023']:.3f}, "
            f"top-20% capture lift = {model_summary['oos_top20_capture_lift_x']:.2f}x) and reconciled 4 diagnostic strata "
            f"against the AOI FREL cap ({jurisdictional_ad_ha_yr:.1f} ha/yr total disturbance = {pure_defor_ad_ha_yr:.1f} ha/yr clear-cut AUD + "
            f"{jurisdictional_ad_ha_yr - pure_defor_ad_ha_yr:.1f} ha/yr degradation, blended EF = {nesting['blended_disturbance_ef_tco2e_ha']:.1f} tCO2e/ha). "
            f"Strictly screening_proxy pending official Verra VT0007 data, sample-based Olofsson AD, local biomass plots, and written "
            f"{j_prog} / KLH-Kemenhut SRN PPI authorization (Perpres No. 110/2025)."
        ),
        claim_metrics=_sanitize_json(
            {
                "aoi_summary": aoi_summary,
                "shadow_vt0007_model": model_summary,
                "jnr_nesting_reconciliation": nesting,
                "podes_village_safeguards": podes_summary,
                "parcels": parcel_records,
            }
        ),
        assumptions=[
            nesting["note"],
            f"NOTE (Deforestation vs. Degradation EF Separation): Across {ctx.aoi_id}, 9-year JRC TMF disturbance ({total_disturb_14_23_ha:.1f} ha = {jurisdictional_ad_ha_yr:.1f} ha/yr) comprises {pure_defor_14_23_ha:.1f} ha pure clear-cut deforestation ({pure_defor_ad_ha_yr:.1f} ha/yr @ {ef_tco2e_ha:.0f} tCO2e/ha, VMD0055 AUD scope) and {total_disturb_14_23_ha - pure_defor_14_23_ha:.1f} ha canopy degradation ({jurisdictional_ad_ha_yr - pure_defor_ad_ha_yr:.1f} ha/yr @ {deg_ef_tco2e_ha:.0f} tCO2e/ha screening degradation EF). Clear-cut EFs are NEVER applied to degradation.",
            "NOTE (Planned vs Unplanned): HPT/HP/HPK/APL overlaps require verifying active PBPH (selective logging), HGU, and IUP registries to confirm forest loss is unplanned under VMD0055.",
            f"NOTE (SRN PPI): {j_prog} jurisdictional nesting requires written reconciliation (JNR v4.1 Scenario 2) and KLH/Kemenhut SRN PPI authorization under Perpres No. 110/2025 (revoking and replacing Perpres 98/2021).",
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

        # Annual MODIS burned area & rainfall series for climate longevity panel
        hist_df = hist.copy()
        hist_df["year"] = hist_df["year_month"].astype(str).str.slice(0, 4).astype(int)
        hist_df["burned_ha"] = hist_df["mcd64a1_burned_area_m2"] / 10_000.0
        ann_fire = hist_df.groupby("year")["burned_ha"].sum().reset_index()

        web_summary = {
            "project_id": ctx.project_id,
            "aoi_id": ctx.aoi_id,
            "bbox_wgs84": list(ctx.bbox_wgs84),
            "twin_track": envelope,
            "grid_meta": grid_meta,
            "kh_area_ha": kh_area_ha,
            "risk_tier_counts": {str(k): int(v) for k, v in pts["redd_risk_tier"].value_counts().items()},
            "annual_fire": [{"year": int(r["year"]), "burned_ha": round(float(r["burned_ha"]), 1)} for _, r in ann_fire.iterrows()],
            "cmip6_rows": cckp.to_dict(orient="records"),
        }
        (web_dir / "jnr_summary.json").write_text(
            json.dumps(_sanitize_json(web_summary), allow_nan=False), encoding="utf-8"
        )

        compact_cols = [
            "row", "col", "lon", "lat", "kh_code", "elev_m", "slope_deg",
            "dist_edge_2014_m", "forest_2023", "vt0007_risk_prob",
            "vt0007_ad_ha_yr", "redd_risk_tier", "parcel_id",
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
        "oos_roc_auc_2020_2023": model_summary["oos_roc_auc_2020_2023"],
        "oos_top20_capture_lift_x": model_summary["oos_top20_capture_lift_x"],
        "jurisdictional_annual_ad_ha_yr": round(jurisdictional_ad_ha_yr, 2),
        "grid_cells": int(len(pts)),
        "report_path": str(report_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Module 07: East Kalimantan JNR + VM0048/VT0007 REDD+.")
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
