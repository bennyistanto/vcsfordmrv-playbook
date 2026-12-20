"""CLI & Python orchestrator for Module 06: Tropical Peatland Rewetting (VM0007 v1.8 WRC-RWE) & CCB v3.1.

Runs 100% offline against `data/aois/kalteng_wrc_ccb/` (resolved via `config/projects/kalteng_wrc_ccb.yaml`
and `config/catalogs/kalteng_wrc_ccb.yaml`):
1. Evaluates 4 SYNTHETIC diagnostic strata: hand-drawn rectangles placed across the Pulang Pisau
   (Ex-Mega Rice Project Block C) AOI. They are not real project parcels and carry no ownership,
   permit or project-boundary meaning; they only sample contrasting peat-dome conditions.
2. Computes exact EPSG:6933 peat depth, symmetric-difference drift, and geometric `peat ∩ drained ∩ kse`
   rewetting area (zero spatial-independence approximation), separating R1.2 KSE canal blocks from
   R1.1 SBO fire boreholes.
3. Computes screening-only Hooijer (2010) CO2-only & IPCC (2014) Wetlands Supplement (Tables 2.1-2.4,
   2.6-2.7, 3.1-3.3) carbon budgets with corrected 16/12 CH4 conversion and El Nino fire payback, plus
   zonal HLS NDMI/NBR, linear-power Sentinel-1 VH, GEM-15 peat-dome elevation, JRC TMF habitat proxy,
   Kemenhut Kawasan Hutan 2025, 2000-2025 El Nino climate/fire replay, full 40-yr CCKP CMIP6 (2040-2079),
   and CCB Community (DMPG + BPS PODES 2024 + WorldPop 2024) metrics.
4. Builds a canonical 250 m WRC forensic grid (`EPSG:32750`, clipped to AOI, gated strictly on
   `PRIMS ∪ KLHK` peat so non-peat mineral cells are labeled `Non_Peat_Mineral`) and exports strict
   RFC-8259 JSON Twin-Track outputs + web-ready JSON/GeoJSON bundles under `docs/data/kalteng_wrc_ccb/`.

NOTE:
- Every remote-sensing wetness index, canal-block hydraulic radius, and IPCC/Hooijer flux estimate is
  tagged `compliance_level = "screening_proxy"`. Issuance-ready Verra VM0007 v1.8 (VMD0042 BL-PEAT v1.1 /
  VMD0046 M-PEAT v1.1) crediting requires continuous dipwell/piezometer WTD logs, ground peat-depth auger
  transects, engineering inspections of built KSE blocks, household FPIC, and CCB HCV/Red-List audits.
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
from rasterio.mask import mask as rio_mask
from shapely import make_valid
from shapely.geometry import box
from shapely.ops import unary_union

from vcsdmrv.projects import load_project_context
from vcsdmrv.schemas import build_twin_track_envelope


def _load_hydro():
    path = Path(__file__).resolve().parent / "hydrology_wrc.py"
    spec = importlib.util.spec_from_file_location("hydrology_wrc", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


hydro = _load_hydro()


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy/NaN/Inf values so RFC-8259 strict JSON never emits NaN/Infinity."""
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


def _build_default_kalteng_strata() -> gpd.GeoDataFrame:
    """Four SYNTHETIC diagnostic strata (hand-drawn boxes) along the West->East Block C peat-dome transect.

    The boxes are not project parcels. Their descriptions state only the intended test; every measured
    quantity (peat depth, KSE/SBO counts, burn share, population) is computed at run time.
    """
    specs = [
        (
            "KALTENG-WRC-01",
            "Deep_Dome_Statutory_Sebangau_Edge",
            "Synthetic box on the western deep peat dome near Sebangau / TAHURA; tests PP 57/2016 statutory-protection additionality and peat-swamp habitat.",
            114.070, -2.535, 114.100, -2.505,
        ),
        (
            "KALTENG-WRC-02",
            "BlockC_Rewetted_KSE_GWL_Core",
            "Synthetic box on the Block C settled canal core where KSE canal blocks and GWL station points cluster; tests the rewetting screen and FPIC exposure.",
            114.165, -2.565, 114.198, -2.532,
        ),
        (
            "KALTENG-WRC-03",
            "North_BlockC_BurnScar_SBO_Frontier",
            "Synthetic box on the northern Block C burn-scar and drainage frontier; tests SBO-borehole vs KSE canal-block confusion and fire payback.",
            114.155, -2.470, 114.188, -2.437,
        ),
        (
            "KALTENG-WRC-04",
            "East_BlockC_ShallowPeat_Concession_Edge",
            "Synthetic box on the eastern shallow-peat APL/HL/concession margin; tests high canal density with sparse KSE coverage.",
            114.225, -2.585, 114.258, -2.552,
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


def _build_wrc_strata(cfg: dict[str, Any], bbox_wgs84: tuple[float, float, float, float], aoi_id: str) -> gpd.GeoDataFrame:
    """Build diagnostic WRC strata from YAML config, Kalteng curated transect, or generic AOI quadrants."""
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
    if "pulang_pisau" in aoi_id or "kalteng" in aoi_id:
        return _build_default_kalteng_strata()
    minx, miny, maxx, maxy = bbox_wgs84
    tag = aoi_id.split("_")[0].upper()
    specs = [
        (f"{tag}-WRC-01", f"{tag}_NW_Peat_Stratum", "Synthetic north-west box (diagnostic peatland/upland stratum).", minx + 0.025, maxy - 0.055, minx + 0.058, maxy - 0.022),
        (f"{tag}-WRC-02", f"{tag}_NE_Peat_Stratum", "Synthetic north-east box (diagnostic peatland dome/canal stratum).", maxx - 0.060, maxy - 0.055, maxx - 0.027, maxy - 0.022),
        (f"{tag}-WRC-03", f"{tag}_SW_Peat_Stratum", "Synthetic south-west box (diagnostic transition stratum).", minx + 0.025, miny + 0.022, minx + 0.058, miny + 0.055),
        (f"{tag}-WRC-04", f"{tag}_SE_Peat_Stratum", "Synthetic south-east box (diagnostic drained peat dome stratum).", maxx - 0.060, miny + 0.022, maxx - 0.027, miny + 0.055),
    ]
    return gpd.GeoDataFrame(
        {"parcel_id": [s[0] for s in specs], "stratum_name": [s[1] for s in specs], "diagnostic_role": [s[2] for s in specs]},
        geometry=[box(s[3], s[4], s[5], s[6]) for s in specs],
        crs="EPSG:4326",
    )


def _valid_mask(arr: np.ndarray, nodata: float | int | None) -> np.ndarray:
    """Return boolean valid mask respecting dynamic `src.nodata` and finite values."""
    mask = np.isfinite(arr)
    if nodata is not None and not (isinstance(nodata, float) and math.isnan(nodata)):
        mask &= arr != nodata
    return mask


def _safe_zonal_raster_stats(
    raster_path: Path | None,
    parcel_geom_wgs84: Any,
    *,
    metric_crs: str,
) -> dict[str, float | None]:
    """Compute zonal EO/terrain/population summary inside a parcel using dynamic nodata and CRS."""
    if raster_path is None or not raster_path.exists():
        return {}
    out: dict[str, float | None] = {}
    with rasterio.open(raster_path) as src:
        geom_proj = gpd.GeoSeries([parcel_geom_wgs84], crs="EPSG:4326").to_crs(src.crs).iloc[0]
        try:
            arr, _ = rio_mask(src, [geom_proj], crop=True, filled=True)
        except ValueError:
            return {}
        nodata = src.nodata
        fname = raster_path.name.lower()

        if "hls_" in fname and arr.shape[0] >= 12:
            nir23, swir1_23 = arr[3].astype(float), arr[4].astype(float)
            nir24, swir1_24, swir2_24 = arr[9].astype(float), arr[10].astype(float), arr[11].astype(float)
            ok23 = _valid_mask(nir23, nodata) & _valid_mask(swir1_23, nodata) & (nir23 > 0) & (swir1_23 > 0)
            ok24 = _valid_mask(nir24, nodata) & _valid_mask(swir1_24, nodata) & (nir24 > 0) & (swir1_24 > 0)
            ok_nbr = _valid_mask(nir24, nodata) & _valid_mask(swir2_24, nodata) & (nir24 > 0) & (swir2_24 > 0)
            ndmi23 = np.where(ok23, np.clip((nir23 - swir1_23) / np.where(ok23, nir23 + swir1_23, 1.0), -1.0, 1.0), np.nan)
            ndmi24 = np.where(ok24, np.clip((nir24 - swir1_24) / np.where(ok24, nir24 + swir1_24, 1.0), -1.0, 1.0), np.nan)
            nbr24 = np.where(ok_nbr, np.clip((nir24 - swir2_24) / np.where(ok_nbr, nir24 + swir2_24, 1.0), -1.0, 1.0), np.nan)
            out["hls_ndmi_2023_el_nino"] = round(float(np.nanmean(ndmi23)), 4) if np.isfinite(ndmi23).any() else None
            out["hls_ndmi_2024_wet"] = round(float(np.nanmean(ndmi24)), 4) if np.isfinite(ndmi24).any() else None
            if out["hls_ndmi_2023_el_nino"] is not None and out["hls_ndmi_2024_wet"] is not None:
                out["hls_delta_ndmi_23_24"] = round(out["hls_ndmi_2024_wet"] - out["hls_ndmi_2023_el_nino"], 4)
            out["hls_nbr_2024"] = round(float(np.nanmean(nbr24)), 4) if np.isfinite(nbr24).any() else None

        elif "sentinel1" in fname and arr.shape[0] >= 4:
            # Linear-power averaging for SAR backscatter (db100 -> dB -> linear -> mean -> dB)
            for idx, key in ((1, "s1_vh_db_2023"), (3, "s1_vh_db_2024")):
                raw = arr[idx].astype(float)
                valid = raw[_valid_mask(raw, nodata)]
                if valid.size > 0:
                    lin_mean = float(np.mean(np.power(10.0, (valid * 0.01) / 10.0)))
                    out[key] = round(10.0 * math.log10(max(lin_mean, 1e-12)), 2)
                else:
                    out[key] = None
            if out.get("s1_vh_db_2023") is not None and out.get("s1_vh_db_2024") is not None:
                out["s1_delta_vh_db_23_24"] = round(float(out["s1_vh_db_2024"]) - float(out["s1_vh_db_2023"]), 2)

        elif "gem15" in fname and arr.shape[0] >= 3:
            dtm = arr[0].astype(float)
            ndsm = arr[2].astype(float)
            v_dtm = dtm[_valid_mask(dtm, nodata)] * 0.1
            v_ndsm = ndsm[_valid_mask(ndsm, nodata)] * 0.1
            out["gem15_elev_mean_m"] = round(float(np.mean(v_dtm)), 2) if v_dtm.size else None
            out["gem15_elev_p90_m"] = round(float(np.percentile(v_dtm, 90)), 2) if v_dtm.size else None
            out["gem15_ndsm_mean_m"] = round(float(np.mean(v_ndsm)), 2) if v_ndsm.size else None

        elif "jrc_tmf" in fname:
            b_last = arr[-1]
            valid = _valid_mask(b_last.astype(float), nodata) & (b_last > 0)
            if valid.any():
                out["jrc_tmf_undisturbed_2023_pct"] = round(100.0 * float(np.mean(b_last[valid] == 1)), 2)
                out["jrc_tmf_forest_2023_pct"] = round(100.0 * float(np.mean(np.isin(b_last[valid], [1, 2]))), 2)

        elif "worldpop" in fname:
            wp = arr[0].astype(float)
            valid = wp[_valid_mask(wp, nodata) & (wp >= 0)]
            out["worldpop_est_population"] = round(float(np.sum(valid)), 1) if valid.size else 0.0

    return out


def _sample_raster_crs_safe(
    raster_path: Path,
    pts_gdf: gpd.GeoDataFrame,
    indexes: list[int],
) -> tuple[np.ndarray, float | int | None]:
    """Sample a raster at `pts_gdf` points after transforming coordinates into `src.crs`."""
    with rasterio.open(raster_path) as src:
        pts_in_src = pts_gdf.to_crs(src.crs) if str(pts_gdf.crs) != str(src.crs) else pts_gdf
        coords = list(zip(pts_in_src.geometry.x.values, pts_in_src.geometry.y.values))
        vals = np.array(list(src.sample(coords, indexes=indexes)), dtype=float)
        return vals, src.nodata


def _build_wrc_250m_grid(
    *,
    bbox_wgs84: tuple[float, float, float, float],
    metric_crs: str,
    prims_peat: gpd.GeoDataFrame,
    klhk_peat: gpd.GeoDataFrame,
    canals: gpd.GeoDataFrame,
    infra: gpd.GeoDataFrame,
    kh: gpd.GeoDataFrame,
    burnscars: gpd.GeoDataFrame,
    parcels: gpd.GeoDataFrame,
    gem15_path: Path | None,
    hls_path: Path | None,
    s1_path: Path | None,
    cell_size_m: float = 250.0,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """Build a canonical 250 m forensic grid in `metric_crs` clipped strictly to `bbox_wgs84` and peat-gated."""
    aoi_wgs = box(*bbox_wgs84)
    aoi_m = gpd.GeoSeries([aoi_wgs], crs="EPSG:4326").to_crs(metric_crs).iloc[0]
    minx, miny, maxx, maxy = aoi_m.bounds
    origin_x = math.floor(minx / cell_size_m) * cell_size_m
    top_y = math.ceil(maxy / cell_size_m) * cell_size_m
    nx = int(math.ceil((maxx - origin_x) / cell_size_m))
    ny = int(math.ceil((top_y - miny) / cell_size_m))

    xs = origin_x + (np.arange(nx) + 0.5) * cell_size_m
    ys = top_y - (np.arange(ny) + 0.5) * cell_size_m
    xx, yy = np.meshgrid(xs, ys)
    rows_idx, cols_idx = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")

    pts = gpd.GeoDataFrame(
        {
            "cell_id": [f"KTG_{r:03d}_{c:03d}" for r, c in zip(rows_idx.ravel(), cols_idx.ravel())],
            "row": rows_idx.ravel().astype(int),
            "col": cols_idx.ravel().astype(int),
            "x_utm": xx.ravel(),
            "y_utm": yy.ravel(),
        },
        geometry=gpd.points_from_xy(xx.ravel(), yy.ravel()),
        crs=metric_crs,
    )
    pts_wgs = pts.to_crs("EPSG:4326")
    pts["lon"] = pts_wgs.geometry.x.round(5)
    pts["lat"] = pts_wgs.geometry.y.round(5)

    # Clip strictly to AOI WGS84 box so out-of-bounds NaN edge cells never inflate status counts
    in_aoi = pts_wgs.geometry.within(aoi_wgs)
    pts = pts[in_aoi].reset_index(drop=True)

    # 1. Peat union gate (PRIMS ∪ KLHK) + PRIMS peat depth midpoint (cm)
    peat_frames = []
    for gdf_p in (prims_peat, klhk_peat):
        if gdf_p is not None and not gdf_p.empty:
            peat_frames.append(gdf_p[["geometry"]].to_crs(metric_crs))
    if peat_frames:
        peat_all = gpd.GeoDataFrame(pd.concat(peat_frames, ignore_index=True), crs=metric_crs)
        j_pu = gpd.sjoin(pts[["geometry"]], peat_all, how="left", predicate="within")
        pts["in_peat_union"] = j_pu.groupby(level=0)["index_right"].first().reindex(pts.index).notna().astype(bool)
    else:
        pts["in_peat_union"] = False

    if prims_peat is not None and not prims_peat.empty:
        pg_m = prims_peat.to_crs(metric_crs).copy()
        pg_m["depth_cm"] = [
            hydro.parse_peat_depth_midpoint_cm(r.get("kelas_gbt"), r.get("ketebalan"))
            for _, r in pg_m.iterrows()
        ]
        joined_p = gpd.sjoin(pts[["geometry"]], pg_m[["depth_cm", "geometry"]], how="left", predicate="within")
        depth_series = joined_p.groupby(level=0)["depth_cm"].max().reindex(pts.index).fillna(0.0)
        pts["peat_depth_cm"] = depth_series.round(0).astype(int)
    else:
        pts["peat_depth_cm"] = 0

    # 2. Kawasan Hutan 2025 class
    if kh is not None and not kh.empty:
        kh_m = kh.to_crs(metric_crs)[["kh_code", "is_statutory_protected", "geometry"]]
        joined_kh = gpd.sjoin(pts[["geometry"]], kh_m, how="left", predicate="within")
        first_kh = joined_kh.groupby(level=0).first().reindex(pts.index)
        pts["kh_code"] = first_kh["kh_code"].fillna("OTHER").astype(str)
        pts["statutory_prot"] = first_kh["is_statutory_protected"].fillna(False).astype(bool)
    else:
        pts["kh_code"] = "OTHER"
        pts["statutory_prot"] = False

    # 3. Distance to nearest drainage canal & nearest built KSE canal block (meters)
    if canals is not None and not canals.empty:
        c_m = canals.to_crs(metric_crs).explode(index_parts=False)
        c_m = c_m[c_m.geometry.notna() & (~c_m.geometry.is_empty)]
        if not c_m.empty:
            _, dist_c = c_m.sindex.nearest(pts.geometry, return_all=False, return_distance=True)
            pts["dist_canal_m"] = np.round(dist_c, 0).astype(float)
        else:
            pts["dist_canal_m"] = 9999.0
    else:
        pts["dist_canal_m"] = 9999.0

    kse_m = (
        infra[
            (infra["layer_type"] == "rewet_infra_3r")
            & (infra["category"].astype(str).str.upper().str.contains("KSE|SEKAT", regex=True))
        ].to_crs(metric_crs)
        if (infra is not None and not infra.empty)
        else gpd.GeoDataFrame(geometry=[], crs=metric_crs)
    )
    if not kse_m.empty:
        _, dist_k = kse_m.sindex.nearest(pts.geometry, return_all=False, return_distance=True)
        pts["dist_kse_m"] = np.round(dist_k, 0).astype(float)
    else:
        pts["dist_kse_m"] = 9999.0

    # 4. 2015-2019 Burn scar flag
    if burnscars is not None and not burnscars.empty:
        bs_m = burnscars.to_crs(metric_crs)[["geometry"]]
        joined_bs = gpd.sjoin(pts[["geometry"]], bs_m, how="left", predicate="within")
        pts["burned_2015_2019"] = joined_bs.groupby(level=0)["index_right"].first().reindex(pts.index).notna().astype(bool)
    else:
        pts["burned_2015_2019"] = False

    # 5. CRS-safe, dynamic-nodata raster sampling for GEM-15 DTM, HLS 2024 NDMI, Sentinel-1 2024 VH
    if gem15_path and gem15_path.exists():
        vals, nd = _sample_raster_crs_safe(gem15_path, pts, indexes=[1])
        v0 = vals[:, 0]
        pts["elev_m"] = np.where(_valid_mask(v0, nd), np.round(v0 * 0.1, 2), np.nan)
    else:
        pts["elev_m"] = np.nan

    if hls_path and hls_path.exists():
        vals, nd = _sample_raster_crs_safe(hls_path, pts, indexes=[10, 11])
        ok = _valid_mask(vals[:, 0], nd) & _valid_mask(vals[:, 1], nd) & (vals[:, 0] > 0) & (vals[:, 1] > 0)
        pts["ndmi_2024"] = np.where(ok, np.round(np.clip((vals[:, 0] - vals[:, 1]) / np.where(ok, vals[:, 0] + vals[:, 1], 1.0), -1.0, 1.0), 3), np.nan)
    else:
        pts["ndmi_2024"] = np.nan

    if s1_path and s1_path.exists():
        vals, nd = _sample_raster_crs_safe(s1_path, pts, indexes=[4])
        v0 = vals[:, 0]
        pts["s1_vh_db"] = np.where(_valid_mask(v0, nd), np.round(v0 * 0.01, 2), np.nan)
    else:
        pts["s1_vh_db"] = np.nan

    # 6. Parcel membership & Peat-Gated WRC Hydrological Action Priority Tier
    p_m = parcels.to_crs(metric_crs)[["parcel_id", "geometry"]]
    joined_par = gpd.sjoin(pts[["geometry"]], p_m, how="left", predicate="within")
    pts["parcel_id"] = joined_par.groupby(level=0)["parcel_id"].first().reindex(pts.index).fillna("")

    is_peat = pts["in_peat_union"].values
    drained = is_peat & (pts["dist_canal_m"].values <= 500.0)
    blocked = pts["dist_kse_m"].values <= 750.0
    wrc_status = np.full(len(pts), "Non_Peat_Mineral", dtype=object)
    wrc_status[is_peat] = "Intact_or_Unmapped_Canal_Peat"
    wrc_status[is_peat & ((pts["peat_depth_cm"].values >= 300) | pts["statutory_prot"].values)] = "Statutory_Deep_Peat_PP57"
    wrc_status[drained & blocked] = "Drained_Near_KSE_Block"
    wrc_status[drained & (~blocked)] = "Unblocked_Drained_Peat_Gap"
    wrc_status[drained & (~blocked) & (pts["burned_2015_2019"].values)] = "Critical_Burned_Unblocked"
    pts["wrc_zone_status"] = wrc_status

    grid_meta = {
        "crs": metric_crs,
        "cell_size_m": cell_size_m,
        "nx": nx,
        "ny": ny,
        "origin_x": origin_x,
        "top_y": top_y,
        "total_cells": int(len(pts)),
        "bbox_wgs84": list(bbox_wgs84),
        "bounds_wgs84": list(bbox_wgs84),
    }
    return pts, grid_meta


def _summarize_cckp_40yr(cckp: pd.DataFrame) -> dict[str, Any]:
    """Extract 2040-2059 & 2060-2079 (covering NPRT 2065 horizon) CMIP6 deltas & p10/p90 ensemble spread."""
    if cckp is None or cckp.empty:
        raise ValueError("CCKP CMIP6 parquet is empty; refusing fail-open 0.0 longevity summary.")

    def _get(var: str, scen: str, period: str, stat: str = "median") -> float:
        s = cckp[
            (cckp["variable"] == var)
            & (cckp["scenario"] == scen)
            & (cckp["period"] == period)
            & (cckp["statistic"] == stat)
        ]["value"]
        if s.empty:
            raise KeyError(f"Missing CCKP record for ({var}, {scen}, {period}, {stat}).")
        return float(s.iloc[0])

    def _delta(var: str, scen: str, period: str) -> float:
        return round(_get(var, scen, period, "median") - _get(var, "historical", "1995-2014", "median"), 2)

    cdd_245_4059 = _delta("cdd", "ssp245", "2040-2059")
    cdd_585_4059 = _delta("cdd", "ssp585", "2040-2059")
    cdd_585_6079 = _delta("cdd", "ssp585", "2060-2079")
    hd35_245_4059 = _delta("hd35", "ssp245", "2040-2059")
    hd35_585_4059 = _delta("hd35", "ssp585", "2040-2059")
    hd35_585_6079 = _delta("hd35", "ssp585", "2060-2079")

    hd35_p10_6079 = round(_get("hd35", "ssp585", "2060-2079", "p10") - _get("hd35", "historical", "1995-2014", "median"), 2)
    hd35_p90_6079 = round(_get("hd35", "ssp585", "2060-2079", "p90") - _get("hd35", "historical", "1995-2014", "median"), 2)
    spei_585_6079 = round(_get("spei12", "ssp585", "2060-2079", "median"), 2)

    return {
        "ssp245_2040_2059_cdd_delta_days": cdd_245_4059,
        "ssp585_2040_2059_cdd_delta_days": cdd_585_4059,
        "ssp585_2060_2079_cdd_delta_days": cdd_585_6079,
        "ssp585_horizon_2040_2079_cdd_delta_days": round(max(cdd_585_4059, cdd_585_6079), 2),
        "ssp245_2040_2059_hd35_delta_days": hd35_245_4059,
        "ssp585_2040_2059_hd35_delta_days": hd35_585_4059,
        "ssp585_2060_2079_hd35_delta_days": hd35_585_6079,
        "ssp585_horizon_2040_2079_hd35_delta_days": round(max(hd35_585_4059, hd35_585_6079), 2),
        "ssp585_2060_2079_hd35_p10_p90_days": [hd35_p10_6079, hd35_p90_6079],
        "ssp585_2060_2079_spei12": spei_585_6079,
    }


def run_module_06(config_path: Path, export_web: bool = True) -> dict[str, Any]:
    """Execute Module 06 (Tropical Peatland Rewetting WRC + CCB) offline."""
    ctx = load_project_context(config_path, repo_root=REPO_ROOT)
    catalog = ctx.load_catalog(load_env_file=False)
    cfg = ctx.raw_config
    wrc_params = cfg.get("wrc_parameters", {})
    out_dir = ctx.outputs_dir / "06_peatland_wrc_ccb"
    out_dir.mkdir(parents=True, exist_ok=True)

    def _res(ds_id: str) -> Path | None:
        try:
            r = catalog.resolve(ds_id, resolution_order=["bundled"])
            p = Path(r.uri)
            return p if p.exists() else None
        except (KeyError, FileNotFoundError):
            return None

    prims_peat = gpd.read_parquet(_res("peatland_prims_brgm"))
    klhk_peat = gpd.read_parquet(_res("peatland_klhk_khg"))
    # SoilGrids 2.0: status-neutral diagnostic of whether a global soil map can stand in for the peat maps.
    soilgrids_diag = None
    _sg_path = _res("soilgrids_v2")
    if _sg_path is not None:
        from vcsdmrv.soilgrids import soilgrids_diagnostic

        _peat_union = gpd.GeoDataFrame(
            geometry=pd.concat([prims_peat.to_crs("EPSG:4326").geometry, klhk_peat.to_crs("EPSG:4326").geometry]),
            crs="EPSG:4326",
        )
        soilgrids_diag = soilgrids_diagnostic(_sg_path, peat_gdf=_peat_union)
    infra_path = _res("peat_rewetting_infra")
    if infra_path is not None:
        infra = gpd.read_parquet(infra_path)
    else:
        infra = gpd.GeoDataFrame(
            {"layer_type": pd.Series(dtype="object"), "category": pd.Series(dtype="object")},
            geometry=[],
            crs="EPSG:4326",
        )
    socio = gpd.read_parquet(_res("socio_safeguards_layers"))
    kh = gpd.read_parquet(_res("klhk_kawasan_hutan_2025"))
    # KLHK 2024 land cover sets the IPCC Table 2.1 baseline mix on the rewetted peat (audit M06-06).
    _lc_path = _res("klhk_landcover_2024")
    landcover_ea = (
        hydro.sanitize_landcover(gpd.read_parquet(_lc_path), ctx.equal_area_crs) if _lc_path is not None else None
    )
    podes = gpd.read_parquet(_res("bps_podes_2024_desa"))
    cckp = pd.read_parquet(_res("climate_cmip6_cckp"))

    hist_path = _res("climate_historical_fire")
    hist = pd.read_parquet(hist_path) if hist_path else pd.DataFrame()
    hls_path = _res("hls_optical_merged")
    s1_path = _res("sentinel1_sar_rtc")
    gem15_path = _res("topography_gem15_copdem")
    jrc_path = _res("jrc_tmf")
    wp_path = _res("worldpop_population_2024")

    canals = socio[socio["layer_type"] == "canal_network"].copy()
    burnscars = socio[socio["layer_type"] == "burnscar_2015_2019"].copy()
    concessions = socio[socio["layer_type"] == "concession"].copy()

    # Pre-build exact EPSG:6933 peat union (PRIMS ∪ KLHK/BBSDLP) once for geometric intersections
    prims_u_ea = hydro.dissolve_valid(prims_peat, ctx.equal_area_crs)
    klhk_u_ea = hydro.dissolve_valid(klhk_peat, ctx.equal_area_crs)
    peat_union_ea = unary_union([g for g in (prims_u_ea, klhk_u_ea) if g is not None])

    aoi_poly_wgs = box(*ctx.bbox_wgs84)
    aoi_ea = gpd.GeoSeries([aoi_poly_wgs], crs="EPSG:4326").to_crs(ctx.equal_area_crs).iloc[0]
    aoi_ea_ha = float(aoi_ea.area / 10_000.0)

    # AOI-wide peat & exact geometric drainage/rewetting metrics
    aoi_peat = hydro.compute_peat_depth_and_drift(aoi_poly_wgs, prims_peat, klhk_peat, equal_area_crs=ctx.equal_area_crs)
    aoi_drain = hydro.compute_drainage_and_rewetting_metrics(
        aoi_poly_wgs,
        canals,
        infra,
        peat_union_ea=peat_union_ea,
        metric_crs=ctx.local_metric_crs,
        equal_area_crs=ctx.equal_area_crs,
        drainage_radius_m=float(wrc_params.get("canal_drainage_radius_m", 500.0)),
        block_radius_m=float(wrc_params.get("canal_block_influence_radius_m", 750.0)),
        landcover_ea=landcover_ea,
    )
    aoi_budget = hydro.compute_wrc_screening_carbon_budget(
        drained_peat_ha=aoi_drain["drained_peat_ha"],
        rewetted_screened_ha=aoi_drain["rewetted_screened_ha"],
        wrc_params=wrc_params,
        rewetted_ha_by_landcover=aoi_drain.get("rewetted_ha_by_landcover"),
    )

    # Historical fire & full 40-yr CMIP6 summary
    peak_el_nino_ha = 0.0
    el_nino_yrs: list[int] = []
    _el_nino_src = ""
    annual_fire_series: list[dict[str, Any]] = []
    if not hist.empty and "mcd64a1_burned_area_m2" in hist.columns:
        h_df = hist.copy()
        h_df["year"] = h_df["year_month"].astype(str).str.slice(0, 4).astype(int)
        h_df["burned_ha"] = h_df["mcd64a1_burned_area_m2"] / 10_000.0
        # Months with < 50% MCD64A1 valid data (QA bit 1, e.g. Oct 2015 haze) are UNMAPPED, not 0 ha;
        # annual sums cover mapped months only and years with an unmapped Aug-Oct month are flagged.
        if "mcd64a1_valid_data_pct" in h_df.columns:
            _unm = pd.to_numeric(h_df["mcd64a1_valid_data_pct"], errors="coerce") < 50.0
        else:
            _unm = pd.Series(False, index=h_df.index)
        h_df["mcd64a1_unmapped"] = _unm & h_df["burned_ha"].notna()
        h_df.loc[h_df["mcd64a1_unmapped"], "burned_ha"] = float("nan")
        h_df["month"] = h_df["year_month"].astype(str).str.slice(5, 7).astype(int)
        h_df["fire_season_unmapped"] = h_df["mcd64a1_unmapped"] & h_df["month"].isin([8, 9, 10])
        ann = h_df.groupby("year").agg(
            burned_ha=("burned_ha", lambda x: x.sum(min_count=1)),
            precip_mm=("chirps_precip_mm", "sum"),
            temp_c=("era5_temp_2m_c", "mean"),
            unmapped_months=("mcd64a1_unmapped", "sum"),
            fire_season_unmapped=("fire_season_unmapped", "any"),
        ).reset_index()
        ann["burned_ha"] = ann["burned_ha"].fillna(0.0)
        from vcsdmrv.enso import resolve_el_nino_years

        el_nino_yrs, _el_nino_src = resolve_el_nino_years(cfg.get("stress_test", {}).get("el_nino_replay_years"))
        el_sub = ann[ann["year"].isin(el_nino_yrs)]
        peak_el_nino_ha = float(el_sub["burned_ha"].max()) if not el_sub.empty else float(ann["burned_ha"].max())
        annual_fire_series = [
            {
                "year": int(r["year"]),
                "burned_ha": round(float(r["burned_ha"]), 1),
                "precip_mm": round(float(r["precip_mm"]), 1),
                "temp_c": round(float(r["temp_c"]), 2),
                "is_el_nino": int(r["year"]) in el_nino_yrs,
                "mcd64a1_unmapped_months": int(r["unmapped_months"]),
                "fire_season_unmapped_lower_bound": bool(r["fire_season_unmapped"]),
            }
            for _, r in ann.iterrows()
        ]

    climate_summary = {
        "peak_el_nino_burned_ha": round(peak_el_nino_ha, 1),
        "el_nino_years": [int(y) for y in el_nino_yrs],
        "el_nino_years_source": _el_nino_src,
        "total_2000_2025_burned_ha": round(sum(r["burned_ha"] for r in annual_fire_series), 1),
        **_summarize_cckp_40yr(cckp),
    }

    # Core BPS PODES 2024 & DMPG summary
    podes_core = podes[podes.intersects(aoi_poly_wgs)].copy()
    dmpg_core = infra[(infra["layer_type"] == "dmpg_village") & (infra.intersects(aoi_poly_wgs))]
    podes_summary = {
        "core_villages_matched": int(len(podes_core)),
        "dmpg_villages_in_aoi": int(len(dmpg_core)),
        "villages_with_karhutla_2023_24": int(podes_core["karhutla_occurred_2023_2024"].fillna(False).sum()),
        "villages_with_flood_2023_24": int(podes_core["flood_occurred_2023_2024"].fillna(False).sum()),
        "villages_with_agri_burning": int(podes_core["agri_burning_practice"].fillna(False).sum()),
        "villages_with_social_forestry": int(podes_core["has_social_forestry_2023"].fillna(False).sum()),
        "villages_with_tanah_kas_or_ulayat": int(podes_core["has_tanah_kas_desa_or_ulayat"].fillna(False).sum()),
        "villages_with_mass_conflict": int(podes_core["mass_conflict_past_yr"].fillna(False).sum()),
        "total_sktm_poverty_letters_2023": int(pd.to_numeric(podes_core["sktm_poverty_letters_2023"], errors="coerce").fillna(0).sum()),
        "total_blt_poor_households_2023": int(pd.to_numeric(podes_core["blt_poor_households_2023"], errors="coerce").fillna(0).sum()),
    }

    # Evaluate the 4 diagnostic strata
    parcels = _build_wrc_strata(cfg, ctx.bbox_wgs84, ctx.aoi_id)
    kh_ea = kh.to_crs(ctx.equal_area_crs).copy()
    bs_ea = hydro.dissolve_valid(burnscars, ctx.equal_area_crs)
    conc_ea = hydro.dissolve_valid(concessions, ctx.equal_area_crs)
    stat_kh_geom = (
        hydro.dissolve_valid(kh[kh["is_statutory_protected"]], ctx.equal_area_crs)
        if (not kh.empty and kh["is_statutory_protected"].any())
        else None
    )

    parcel_records: list[dict[str, Any]] = []
    for _, row in parcels.iterrows():
        geom_wgs = row.geometry
        p_ea = gpd.GeoSeries([geom_wgs], crs="EPSG:4326").to_crs(ctx.equal_area_crs).iloc[0]
        p_area_m2 = float(p_ea.area)

        p_peat = hydro.compute_peat_depth_and_drift(geom_wgs, prims_peat, klhk_peat, equal_area_crs=ctx.equal_area_crs)
        p_drain = hydro.compute_drainage_and_rewetting_metrics(
            geom_wgs,
            canals,
            infra,
            peat_union_ea=peat_union_ea,
            metric_crs=ctx.local_metric_crs,
            equal_area_crs=ctx.equal_area_crs,
            drainage_radius_m=float(wrc_params.get("canal_drainage_radius_m", 500.0)),
            block_radius_m=float(wrc_params.get("canal_block_influence_radius_m", 750.0)),
            landcover_ea=landcover_ea,
        )
        p_budget = hydro.compute_wrc_screening_carbon_budget(
            drained_peat_ha=p_drain["drained_peat_ha"],
            rewetted_screened_ha=p_drain["rewetted_screened_ha"],
            wrc_params=wrc_params,
            rewetted_ha_by_landcover=p_drain.get("rewetted_ha_by_landcover"),
        )

        # Dominant KH 2025 class (dissolved per class) & statutory overlap
        kh_shares: dict[str, float] = {}
        for code, grp in kh_ea.groupby("kh_code"):
            g_u = unary_union(grp.geometry.apply(make_valid).values)
            inter_a = float(p_ea.intersection(make_valid(g_u)).area)
            if inter_a > 0:
                kh_shares[str(code)] = 100.0 * inter_a / p_area_m2
        dom_kh = max(kh_shares, key=kh_shares.get) if kh_shares else "OTHER"
        stat_pct = round(100.0 * float(p_ea.intersection(stat_kh_geom).area) / p_area_m2, 2) if stat_kh_geom is not None else 0.0
        bs_pct = round(100.0 * float(p_ea.intersection(bs_ea).area) / p_area_m2, 2) if bs_ea is not None else 0.0
        conc_pct = round(100.0 * float(p_ea.intersection(conc_ea).area) / p_area_m2, 2) if conc_ea is not None else 0.0

        zonal: dict[str, Any] = {}
        for rp in (hls_path, s1_path, gem15_path, jrc_path, wp_path):
            zonal.update(_safe_zonal_raster_stats(rp, geom_wgs, metric_crs=ctx.local_metric_crs))

        rec = {
            "parcel_id": str(row["parcel_id"]),
            "analysis_unit_type": "synthetic_box_not_a_project_parcel",
            "stratum_name": str(row["stratum_name"]),
            "diagnostic_role": str(row["diagnostic_role"]),
            "dominant_kh_code": dom_kh,
            "statutory_protected_kh_pct": stat_pct,
            "concession_overlap_pct": conc_pct,
            "burnscar_2015_2019_pct": bs_pct,
            **{k: v for k, v in p_peat.items() if k != "depth_breakdown_ha"},
            **p_drain,
            "hooijer_lift_35cm_tco2e_yr": p_budget["hooijer_scenarios"]["lift_35cm"]["annual_tco2e_yr"],
            "ipcc_primary_class_tco2e_yr": p_budget["ipcc_tier1_screening"]["annual_tco2e_yr"],
            **zonal,
        }
        parcel_records.append(rec)

    aoi_summary = {
        "aoi_id": ctx.aoi_id,
        "aoi_area_ha": round(aoi_ea_ha, 1),
        "aoi_peat_area_ha": aoi_peat["peat_area_ha"],
        "aoi_peat_union_pct": aoi_peat["peat_union_pct"],
        "aoi_peat_source_drift_pct": aoi_peat["peat_source_drift_pct"],
        "aoi_weighted_mean_depth_cm": aoi_peat["weighted_mean_depth_cm"],
        "aoi_deep_peat_gt300cm_pct": aoi_peat["deep_peat_gt300cm_pct"],
        "aoi_depth_breakdown_ha": aoi_peat["depth_breakdown_ha"],
        "aoi_canal_length_km": aoi_drain["canal_length_km"],
        "aoi_canal_density_km_per_km2": aoi_drain["canal_density_km_per_km2"],
        "aoi_drained_zone_share_pct": aoi_drain["drained_zone_share_pct"],
        "aoi_drained_peat_ha": aoi_drain["drained_peat_ha"],
        "aoi_drained_peat_share_pct": aoi_drain["drained_peat_share_pct"],
        "aoi_rewetted_screened_ha": aoi_drain["rewetted_screened_ha"],
        "kse_canal_blocks_total": aoi_drain["kse_canal_blocks_count"],
        "sbo_boreholes_total": aoi_drain["sbo_boreholes_count"],
        "hydro_model_blocks_total": aoi_drain["hydro_model_blocks_count"],
        "kse_covered_drained_share_pct": aoi_drain["kse_covered_drained_share_pct"],
        "unblocked_drained_share_pct": aoi_drain["unblocked_drained_share_pct"],
        "gwl_stations_total": aoi_drain["gwl_stations_in_parcel"],
        "gwl_stations_within_5km": aoi_drain["gwl_stations_within_5km"],
        "nearest_gwl_station_m": aoi_drain["nearest_gwl_station_m"],
        "kse_mapped_total": aoi_drain["kse_mapped_count"],
        "kse_field_failed_total": aoi_drain["kse_field_failed_count"],
        "kse_field_unchecked_total": aoi_drain["kse_field_unchecked_count"],
        "kse_field_checked_good_total": aoi_drain["kse_field_checked_good_count"],
        "planned_canal_blocks_total": aoi_drain["planned_canal_blocks_count"],
        "planned_boreholes_total": aoi_drain["planned_boreholes_count"],
        "aoi_rewetted_with_planned_scenario_ha": aoi_drain["rewetted_with_planned_scenario_ha"],
        "dmpg_villages_total": podes_summary["dmpg_villages_in_aoi"],
        "baseline_land_use_class": aoi_budget["baseline_land_use_class"],
        "hooijer_applicable": aoi_budget["hooijer_domain"]["applicable"],
        "hooijer_vs_ipcc_divergence_pct": aoi_budget["hooijer_vs_ipcc_divergence_pct"],
        "ipcc_table_2_1_co2_95ci_annual_tco2e_yr": aoi_budget["ipcc_tier1_screening"]["table_2_1_co2_95ci_annual_tco2e_yr"],
        "fire_single_event_tco2e_per_ha": aoi_budget["fire_reversal_payback"]["single_fire_tco2e_per_ha"],
        "fire_single_event_tco2e_per_ha_ci95": aoi_budget["fire_reversal_payback"]["single_fire_tco2e_per_ha_ci95"],
        "fire_payback_years_hooijer": aoi_budget["fire_reversal_payback"]["years_of_hooijer_lift_35cm_wiped_out"],
        "fire_payback_years_ipcc_primary": aoi_budget["fire_reversal_payback"]["years_of_ipcc_primary_wiped_out"],
        "fire_payback_years_ipcc_primary_ci95": aoi_budget["fire_reversal_payback"]["years_of_ipcc_primary_wiped_out_ci95"],
    }
    aoi_summary["firms_viirs_375m_active_fire"] = _firms_summary(catalog, hist)

    checks, flags = hydro.evaluate_wrc_ccb_stress_tests(
        parcel_records=parcel_records,
        aoi_summary=aoi_summary,
        climate_summary=climate_summary,
        podes_summary=podes_summary,
        cfg=cfg,
    )

    proj_name = cfg.get("project", {}).get("name", ctx.aoi_id)
    envelope = build_twin_track_envelope(
        module_id="06_peatland_wrc_ccb",
        project_id=ctx.project_id,
        compliance_level="screening_proxy",
        verra_clauses=[
            "VCS-v5-WRC-Eligibility",
            "VM0007-v1.8-VMD0042-v1.1-BL-PEAT",
            "VM0007-v1.8-VMD0046-v1.1-M-PEAT",
            "VM0007-v1.8-VMD0016-X-STR",
            "IPCC-2013-Wetlands-Tables-2.1-3.3",
            "NPRT-v5-PeatFire-Avoidable-Attribution",
            "CCB-v3.1-Climate-Community-Biodiversity",
            "GoI-PP57-2016-Pasal23-Lindung-Budidaya",
        ],
        claim_summary=(
            f"Screened {aoi_ea_ha:,.0f} ha of drained tropical peat dome for {proj_name} ("
            f"{aoi_peat['peat_union_pct']:.1f}% organic peat, {aoi_peat['deep_peat_gt300cm_pct']:.1f}% >=3 m deep, "
            f"{aoi_drain['drained_peat_ha']:,.0f} ha drained peat, {aoi_drain['rewetted_screened_ha']:,.0f} ha within 750 m of "
            f"{aoi_drain['kse_canal_blocks_count']} KSE canal blocks separated from {aoi_drain['sbo_boreholes_count']} SBO boreholes, "
            f"{aoi_drain['gwl_stations_in_parcel']} PRIMS GWL station point locations without readings, and {podes_summary['core_villages_matched']} matched PODES 2024 villages). "
            "All carbon flux and wetness metrics remain strictly screening_proxy pending continuous dipwell WTD logs, village FPIC, and CCB HCV surveys."
        ),
        claim_metrics=_sanitize_json(
            {
                "aoi_summary": aoi_summary,
                "aoi_screening_carbon_budget": aoi_budget,
                "vm0007_v1_8_rwe_applicability": hydro.screen_vm0007_v1_8_rwe_applicability(
                    aoi_drain.get("rewetted_ha_by_landcover")
                ),
                "climate_and_cmip6": climate_summary,
                "ccb_community_podes": podes_summary,
                **({"soilgrids_diagnostic": soilgrids_diag} if soilgrids_diag else {}),
                "parcels": parcel_records,
            }
        ),
        assumptions=[
            "NOTE (Verra Methodology Scope): VM0036 applies strictly to drained temperate peatlands; drained tropical peatland rewetting under VCS v5 anchors on VM0007 v1.8 (active since 2024-06-04) WRC-RWE modules (VMD0042 BL-PEAT v1.1, VMD0046 M-PEAT v1.1, VMD0016 X-STR). VM0027 (tropical peat rewetting) was inactivated on 2023-09-11. The VM0007 v1.8 Sect. 4.3 RWE applicability conditions are pre-screened from KLHK 2024 land cover only (claim metric vm0007_v1_8_rwe_applicability, condition wording as read in the 2026-12-19 audit); abandonment, burning practice and fertiliser use need field evidence.",
            "NOTE (Synthetic Analysis Units): The four strata are hand-drawn rectangles, not real project parcels; they only sample contrasting conditions inside the AOI.",
            f"NOTE (Baseline Class & Hooijer Domain): Baseline land use comes from {aoi_budget['baseline_land_use_class_source']}: {aoi_budget['ipcc_tier1_screening']['primary_land_cover_class']}. KLHK classes are mapped to IPCC Table 2.1 classes by a playbook table (hydrology_wrc.KLHK_TO_IPCC_T2_1); water, undrained swamp and settlement get no avoided emission. {aoi_budget['hooijer_domain']['reason']}.",
            "NOTE (GWL Points): The PRIMS GWL layer holds station point locations and labels only; no water-table readings are bundled.",
            aoi_budget["note"],
            "NOTE (3R Asset Separation): PRIMS R1.1 SBO (Sumur Bor / deep fire boreholes) are explicitly excluded from hydrological canal-blocking coverage; only R1.2 KSE (Sekat Kanal) points enter the exact EPSG:6933 `peat ∩ drained ∩ kse` screening intersection.",
            f"NOTE (Peat Source Lineage): PRIMS BRGM and KLHK/BBSDLP peat maps differ by {aoi_peat['peat_source_drift_pct']}% (symmetric difference) in this AOI; low GIS drift between maps of shared lineage does not replace ground peat-depth auger transects.",
            "NOTE (CCB Biodiversity & PODES Scope): CCB Biodiversity (HCV / IUCN Red-List species such as Sebangau Pongo pygmaeus) is NOT yet audited beyond JRC TMF habitat-extent proxy; PODES r517 agri_burning=0 carries legal under-reporting bias under Indonesian anti-burning law (UU 32/2009) and never replaces household FPIC.",
        ],
        stress_checks=_sanitize_json(checks),
        vvb_priority_flags=flags,
        validate=True,
    )

    # Save strict JSON Twin-Track report + parcel GeoParquet/GeoJSON
    report_path = out_dir / "twin_track_report.json"
    report_path.write_text(json.dumps(_sanitize_json(envelope), indent=2, allow_nan=False) + "\n", encoding="utf-8")

    parcels_out = parcels[["parcel_id", "geometry"]].merge(pd.DataFrame(parcel_records), on="parcel_id", how="left")
    parcels_out.to_parquet(out_dir / "wrc_parcel_summary.parquet", compression="zstd", index=False)
    parcels_out.to_file(out_dir / "wrc_parcel_summary.geojson", driver="GeoJSON")

    # Build AOI-clipped, peat-gated 250 m canonical forensic grid
    grid_gdf, grid_meta = _build_wrc_250m_grid(
        bbox_wgs84=ctx.bbox_wgs84,
        metric_crs=ctx.local_metric_crs,
        prims_peat=prims_peat,
        klhk_peat=klhk_peat,
        canals=canals,
        infra=infra,
        kh=kh,
        burnscars=burnscars,
        parcels=parcels,
        gem15_path=gem15_path,
        hls_path=hls_path,
        s1_path=s1_path,
    )
    grid_gdf.to_parquet(out_dir / "wrc_grid_250m.parquet", compression="zstd", index=False)

    if export_web:
        web_subdir = cfg.get("data_mode", {}).get("web_export_subdir", "kalteng_wrc_ccb")
        web_dir = REPO_ROOT / "docs" / "data" / web_subdir
        web_dir.mkdir(parents=True, exist_ok=True)
        # Dissolved equal-area KH totals inside AOI
        kh_area_ha = {}
        for code, grp in kh_ea.groupby("kh_code"):
            g_u = unary_union(grp.geometry.apply(make_valid).values)
            kh_area_ha[str(code)] = round(float(aoi_ea.intersection(make_valid(g_u)).area / 10_000.0), 1)

        web_summary = {
            "project_id": ctx.project_id,
            "aoi_id": ctx.aoi_id,
            "bbox_wgs84": list(ctx.bbox_wgs84),
            "twin_track": envelope,
            "annual_climate_fire": annual_fire_series,
            "cmip6_rows": cckp.to_dict(orient="records"),
            "grid_meta": grid_meta,
            "wrc_status_counts": {str(k): int(v) for k, v in grid_gdf["wrc_zone_status"].value_counts().items()},
            "kh_area_ha": kh_area_ha,
        }
        (web_dir / "wrc_summary.json").write_text(
            json.dumps(_sanitize_json(web_summary), allow_nan=False), encoding="utf-8"
        )

        compact_cols = [
            "row", "col", "lon", "lat", "in_peat_union", "peat_depth_cm", "kh_code",
            "dist_canal_m", "dist_kse_m", "burned_2015_2019",
            "elev_m", "ndmi_2024", "s1_vh_db", "wrc_zone_status", "parcel_id",
        ]
        grid_records = _sanitize_json(grid_gdf[compact_cols].to_dict(orient="records"))
        (web_dir / "wrc_grid_250m.json").write_text(
            json.dumps({"meta": grid_meta, "rows": grid_records}, allow_nan=False), encoding="utf-8"
        )

        parcels_web = parcels_out.copy()
        parcels_web["unit_id"] = parcels_web["parcel_id"].str.replace(r"^[A-Z]+-", "", regex=True)
        parcels_web.to_file(web_dir / "wrc_parcels.geojson", driver="GeoJSON")

        if not infra.empty and "layer_type" in infra.columns:
            pts_web = infra[
                (infra["layer_type"].isin(["gwl_station", "rewet_infra_3r"]))
                & (infra.intersects(aoi_poly_wgs))
            ].copy()
            pts_web = pts_web[
                (pts_web["layer_type"] == "gwl_station")
                | (pts_web["category"].astype(str).str.upper().str.contains("KSE|SEKAT", regex=True))
            ]
            keep_cols = [c for c in ("layer_type", "category", "label", "year", "village", "field_status", "geometry") if c in pts_web.columns]
            if len(pts_web):
                pts_web[keep_cols].to_file(web_dir / "wrc_kse_gwl_points.geojson", driver="GeoJSON")
            else:
                (web_dir / "wrc_kse_gwl_points.geojson").write_text('{"type":"FeatureCollection","features":[]}\n', encoding="utf-8")
        else:
            (web_dir / "wrc_kse_gwl_points.geojson").write_text('{"type":"FeatureCollection","features":[]}\n', encoding="utf-8")

        canals_web = gpd.clip(canals[["layer_type", "geometry"]], gpd.GeoDataFrame(geometry=[aoi_poly_wgs], crs="EPSG:4326"))
        canals_web["geometry"] = canals_web.geometry.simplify(0.00025, preserve_topology=True)
        canals_web.to_file(web_dir / "wrc_canals.geojson", driver="GeoJSON")

    return {
        "project_id": ctx.project_id,
        "overall_status": envelope["stress_test"]["overall_status"],
        "aoi_peat_union_pct": aoi_peat["peat_union_pct"],
        "aoi_drained_peat_ha": aoi_drain["drained_peat_ha"],
        "aoi_rewetted_screened_ha": aoi_drain["rewetted_screened_ha"],
        "kse_canal_blocks_total": aoi_drain["kse_canal_blocks_count"],
        "kse_field_failed_total": aoi_drain["kse_field_failed_count"],
        "planned_canal_blocks_total": aoi_drain["planned_canal_blocks_count"],
        "sbo_boreholes_total": aoi_drain["sbo_boreholes_count"],
        "gwl_stations_total": aoi_drain["gwl_stations_in_parcel"],
        "grid_cells": int(len(grid_gdf)),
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
    parser = argparse.ArgumentParser(description="Run Module 06: Tropical Peatland Rewetting (VM0007 WRC-RWE) & CCB v3.1.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config" / "projects" / "kalteng_wrc_ccb.yaml",
        help="Path to project YAML configuration.",
    )
    parser.add_argument("--no-web-export", action="store_true", help="Skip exporting compact web JSONs under docs/data/.")
    args = parser.parse_args(argv)
    res = run_module_06(args.config, export_web=not args.no_web_export)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
