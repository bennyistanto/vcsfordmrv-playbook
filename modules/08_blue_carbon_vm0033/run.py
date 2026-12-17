"""CLI & Python orchestrator for Module 08: Coastal Blue Carbon (VM0033 v2.1) + CCB Gold + SD VISta.

Runs 100% offline against `data/aois/kenya_vm0033_ccb/` (Kwale / Gazi Bay — Mikoko Pamoja Corridor,
Kenya, `EPSG:32737` UTM Zone 37S) using 100% open global datasets (`GlobalFallback` mode — zero
Indonesian national files required, proving true cross-continent portability!):
1. Builds an AOI-clipped 250 m coastal lattice (`EPSG:32737`) sampling ESA WorldCover v200 (class 95
   Mangroves, 80 Water, 50 Built-up), USGS Global Mangrove 2000, JRC Global Surface Water occurrence,
   HLS optical Combined Mangrove Recognition Index (`CMRI = NDVI - NDWI`), linear-power Sentinel-1 VH,
   Google GEM-15 + COPDEM (`EGM2008`) coastal elevation & inland slope, and WorldPop 2024 Kenya density.
2. Evaluates 4 Kwale coastal diagnostic strata (`KENYA-BC-01`..`04`) spanning Gazi Bay (Mikoko Pamoja),
   Kinondo / Msambweni coastal settlement edge, Funzi Bay estuarine mangroves, and inland accommodation zone.
3. Computes screening-only VM0033 v2.1 & IPCC Ch. 4 Coastal Wetlands carbon budgets (enforcing mandatory
   25% allochthonous deduction + comparing saline >18 ppt vs brackish <18 ppt CH4), coastal squeeze
   vulnerability under +0.48 m 2065 sea-level rise, and 2040-2079 CCKP CMIP6 Kenya extremes.
4. Emits strict RFC-8259 JSON Twin-Track outputs (`twin_track_report.json` validated against
   `stress_test_schema.json`) and web bundles under `docs/data/kenya_vm0033_ccb/`.

NOTE (`screening_proxy` ONLY):
- Satellite mangrove extent & IPCC Ch. 4 defaults NEVER substitute for 1 m field soil cores,
  allochthonous mineral-sediment testing, porewater salinity logs, local allometric plots, KFS CFA
  co-management agreements, or verified SD VISta household impact surveys.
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
from shapely.geometry import box

from vcsdmrv.projects import load_project_context
from vcsdmrv.schemas import build_twin_track_envelope


def _load_bc():
    path = Path(__file__).resolve().parent / "blue_carbon_vm0033.py"
    spec = importlib.util.spec_from_file_location("blue_carbon_vm0033", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


bc = _load_bc()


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


def _build_default_kwale_strata() -> gpd.GeoDataFrame:
    """Four Kwale / Gazi Bay diagnostic strata across Kenya's Mikoko Pamoja & Funzi Bay Blue Carbon corridor."""
    specs = [
        (
            "KENYA-BC-01",
            "Gazi_Bay_Mikoko_Pamoja_Core",
            "Gazi Bay intertidal mangrove creek & Kidogoweni estuary (Mikoko Pamoja pioneer Blue Carbon zone); tests brackish salinity CH4 & tidal aliasing.",
            39.495, -4.448, 39.535, -4.408,
        ),
        (
            "KENYA-BC-02",
            "Kinondo_Msambweni_Coastal_Squeeze",
            "Msambweni / Kinondo coastal fringe with dense settlements & coral-rag elevation; tests 2065 sea-level rise coastal squeeze & SD VISta community reach.",
            39.465, -4.495, 39.505, -4.455,
        ),
        (
            "KENYA-BC-03",
            "Funzi_Bay_Southern_Mangrove_Delta",
            "Funzi Bay southern intertidal mangrove basin & mudflats; tests VM0033 restorable tidal-flat potential & allochthonous sediment deduction.",
            39.425, -4.545, 39.468, -4.502,
        ),
        (
            "KENYA-BC-04",
            "Ukunda_Diani_Northern_Edge",
            "Northern coastal urban/tourism edge near Ukunda/Diani; tests GlobalFallback tenure blind spots & built-up landward barrier.",
            39.535, -4.405, 39.575, -4.365,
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


def _summarize_cckp_kenya(cckp: pd.DataFrame) -> dict[str, Any]:
    """Extract 2040-2059 & 2060-2079 World Bank CCKP CMIP6 deltas for Kwale County, Kenya."""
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

    hd35_4059 = _delta("hd35", "ssp585", "2040-2059")
    hd35_6079 = _delta("hd35", "ssp585", "2060-2079")
    cdd_4059 = _delta("cdd", "ssp585", "2040-2059")
    cdd_6079 = _delta("cdd", "ssp585", "2060-2079")
    tas_4059 = _delta("tas", "ssp585", "2040-2059")
    tas_6079 = _delta("tas", "ssp585", "2060-2079")
    rx5_6079 = _delta("rx5day", "ssp585", "2060-2079")
    return {
        "ssp245_2040_2059_hd35_delta_days": _delta("hd35", "ssp245", "2040-2059"),
        "ssp585_2040_2059_hd35_delta_days": hd35_4059,
        "ssp585_2060_2079_hd35_delta_days": hd35_6079,
        "ssp585_horizon_2040_2079_hd35_delta_days": round(max(hd35_4059, hd35_6079), 2),
        "ssp585_2040_2059_tas_delta_c": tas_4059,
        "ssp585_2060_2079_tas_delta_c": tas_6079,
        "ssp585_2040_2059_cdd_delta_days": cdd_4059,
        "ssp585_2060_2079_cdd_delta_days": cdd_6079,
        "ssp585_horizon_2040_2079_cdd_delta_days": round(max(cdd_4059, cdd_6079), 2),
        "ssp585_2060_2079_rx5day_delta_mm": rx5_6079,
    }


def run_module_08(config_path: Path, export_web: bool = True) -> dict[str, Any]:
    """Execute Module 08 (Kwale / Gazi Bay, Kenya Coastal Blue Carbon VM0033 + CCB + SD VISta) offline."""
    ctx = load_project_context(config_path, repo_root=REPO_ROOT)
    catalog = ctx.load_catalog(load_env_file=False)
    cfg = ctx.raw_config
    bc_params = cfg.get("blue_carbon_parameters", {})
    out_dir = ctx.outputs_dir / "08_blue_carbon_vm0033"
    out_dir.mkdir(parents=True, exist_ok=True)

    def _res(ds_id: str) -> Path:
        return Path(catalog.resolve(ds_id, resolution_order=["bundled"]).uri)

    mw_path = _res("mangrove_extent_and_water")
    hls_path = _res("hls_optical_merged")
    s1_path = _res("sentinel1_sar_rtc")
    gem15_path = _res("topography_gem15_copdem")
    wp_path = _res("worldpop_population_2024")
    hist = pd.read_parquet(_res("climate_historical_fire"))
    cckp = pd.read_parquet(_res("climate_cmip6_cckp"))

    aoi_wgs = box(*ctx.bbox_wgs84)
    aoi_m = gpd.GeoSeries([aoi_wgs], crs="EPSG:4326").to_crs(ctx.local_metric_crs).iloc[0]
    aoi_ea = gpd.GeoSeries([aoi_wgs], crs="EPSG:4326").to_crs(ctx.equal_area_crs).iloc[0]
    aoi_ea_ha = float(aoi_ea.area / 10_000.0)

    # 1. Compute exact 30 m mangrove extent & 2000->2021 change directly from native 30 m mangrove_water_stack.tif
    with rasterio.open(mw_path) as src:
        wc = src.read(1)
        m2000 = src.read(2)
        gsw = src.read(3)
        px_ha = abs(src.res[0] * src.res[1]) / 10_000.0
        # Normalize 30 m pixel area to exact EPSG:6933 AOI area
        scale_ea = aoi_ea_ha / max(wc.size * px_ha, 1e-6)
        px_ha_ea = px_ha * scale_ea

        is_m21 = wc == 95
        is_m00 = m2000 == 1
        is_water = (wc == 80) | (gsw >= 75)
        is_built = wc == 50
        # Intertidal restorable zone: historical 2000 mangrove lost by 2021 OR herbaceous wetland (90) / bare mudflat (60) adjacent to tide
        is_lost_00_21 = is_m00 & (~is_m21) & (~is_built)
        is_wetland_90 = wc == 90

        mangrove_2021_ha = float(is_m21.sum()) * px_ha_ea
        mangrove_2000_ha = float(is_m00.sum()) * px_ha_ea
        mangrove_lost_ha = float(is_lost_00_21.sum()) * px_ha_ea
        wetland_restorable_ha = float((is_lost_00_21 | is_wetland_90).sum()) * px_ha_ea
        built_up_ha = float(is_built.sum()) * px_ha_ea

    # 2. Build AOI-clipped 250 m coastal lattice (`EPSG:32737`, UTM 37S) for coastal squeeze, SLR & web X-Ray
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
            "cell_id": [f"KEN_{r:03d}_{c:03d}" for r, c in zip(r_idx.ravel(), c_idx.ravel())],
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

    # Sample mangrove/water stack, GEM-15 DTM, HLS CMRI, Sentinel-1 VH, WorldPop Kenya
    mw_vals, _ = _sample_raster_crs_safe(mw_path, pts, indexes=[1, 2, 3])
    wc_c, m00_c, gsw_c = mw_vals[:, 0].astype(int), mw_vals[:, 1].astype(int), mw_vals[:, 2]

    gem_vals, gem_nd = _sample_raster_crs_safe(gem15_path, pts, indexes=[1])
    elev_1d = np.where((gem_vals[:, 0] != gem_nd) & np.isfinite(gem_vals[:, 0]), gem_vals[:, 0] * 0.1, np.nan)
    elev_2d = elev_1d.reshape((ny, nx))
    elev_filled = np.where(np.isfinite(elev_2d), elev_2d, 0.0)
    gy, gx = np.gradient(elev_filled, cell_size_m)
    slope_2d = np.degrees(np.arctan(np.hypot(gx, gy)))

    # Distance from current mangrove to nearest inland cell for coastal squeeze screening
    m21_2d = (wc_c == 95).reshape((ny, nx))
    dist_mangrove_m = distance_transform_edt(~m21_2d) * cell_size_m

    hls_vals, hls_nd = _sample_raster_crs_safe(hls_path, pts, indexes=[8, 9, 10])  # Green_2024, Red_2024, NIR_2024
    ok_h = (hls_vals[:, 0] != hls_nd) & (hls_vals[:, 1] != hls_nd) & (hls_vals[:, 2] != hls_nd) & (hls_vals[:, 2] > 0)
    den_ndvi = hls_vals[:, 2] + hls_vals[:, 1]
    den_ndwi = hls_vals[:, 0] + hls_vals[:, 2]
    ndvi = np.where(ok_h & (den_ndvi > 0), (hls_vals[:, 2] - hls_vals[:, 1]) / np.where(den_ndvi > 0, den_ndvi, 1.0), np.nan)
    ndwi = np.where(ok_h & (den_ndwi > 0), (hls_vals[:, 0] - hls_vals[:, 2]) / np.where(den_ndwi > 0, den_ndwi, 1.0), np.nan)
    cmri = np.round(np.clip(ndvi - ndwi, -2.0, 2.0), 3)

    s1_vals, s1_nd = _sample_raster_crs_safe(s1_path, pts, indexes=[4])
    vh_db = np.where((s1_vals[:, 0] != s1_nd) & np.isfinite(s1_vals[:, 0]), np.round(s1_vals[:, 0] * 0.01, 2), np.nan)

    wp_vals, wp_nd = _sample_raster_crs_safe(wp_path, pts, indexes=[1])
    wp_ok = (wp_vals[:, 0] != wp_nd) & np.isfinite(wp_vals[:, 0]) & (wp_vals[:, 0] >= 0)
    pop_dens = np.where(wp_ok, np.round(wp_vals[:, 0] * 100.0, 2), 0.0)

    pts["wc_class"] = wc_c
    pts["mangrove_2000"] = m00_c == 1
    pts["gsw_pct"] = np.round(gsw_c, 0)
    pts["elev_m"] = np.round(elev_1d, 2)
    pts["slope_deg"] = np.round(slope_2d.ravel(), 2)
    pts["dist_mangrove_m"] = np.round(dist_mangrove_m.ravel(), 0)
    pts["cmri_2024"] = cmri
    pts["s1_vh_db"] = vh_db
    pts["pop_dens_km2"] = pop_dens

    pts = pts[in_aoi].reset_index(drop=True)
    cell_ha_exact = aoi_ea_ha / len(pts)

    # Classify coastal blue carbon zones
    squeeze_slope = float(bc_params.get("coastal_squeeze_inland_slope_deg", 5.0))
    zone = np.full(len(pts), "Upland_Inland", dtype=object)
    is_ocean = (pts["wc_class"].values == 80) | (pts["gsw_pct"].values >= 75)
    is_m21_c = pts["wc_class"].values == 95
    is_m_lost = pts["mangrove_2000"].values & (~is_m21_c) & (~is_ocean)
    near_m = (pts["dist_mangrove_m"].values > 0) & (pts["dist_mangrove_m"].values <= 500.0) & (~is_ocean) & (~is_m21_c)
    is_squeeze = near_m & ((pts["wc_class"].values == 50) | (pts["slope_deg"].values >= squeeze_slope) | (pts["elev_m"].values >= 5.0))
    is_accomm = near_m & (~is_squeeze) & (pts["elev_m"].values < 5.0)

    zone[is_ocean] = "Indian_Ocean_Lagoon"
    zone[is_accomm] = "SLR_Accommodation_Space"
    zone[is_squeeze] = "Coastal_Squeeze_Barrier"
    zone[is_m_lost] = "Restorable_Degraded_Intertidal"
    zone[is_m21_c] = "Active_Mangrove_Forest"
    pts["blue_carbon_zone"] = zone

    near_total = int(near_m.sum())
    squeeze_pct = round(100.0 * float(is_squeeze.sum()) / max(near_total, 1), 1)
    accomm_ha = round(float(is_accomm.sum()) * cell_ha_exact, 1)

    # Total WorldPop Kenya coastal population inside AOI
    with rasterio.open(wp_path) as src:
        wp_full = src.read(1).astype(float)
        wp_valid = wp_full[(wp_full != src.nodata) & np.isfinite(wp_full) & (wp_full >= 0)]
        # Approximate AOI-only population from 250 m lattice density * cell area km2
        aoi_pop = float(np.sum(pts["pop_dens_km2"].values * (cell_ha_exact / 100.0)))

    # 3. Evaluate 4 Kwale coastal diagnostic strata
    parcels = _build_default_kwale_strata()
    p_m = parcels.to_crs(ctx.local_metric_crs)
    j_par = gpd.sjoin(pts[["geometry"]], p_m[["parcel_id", "geometry"]], how="left", predicate="within")
    pts["parcel_id"] = j_par.groupby(level=0)["parcel_id"].first().reindex(pts.index).fillna("")

    parcel_records: list[dict[str, Any]] = []
    for _, prow in parcels.iterrows():
        pid = str(prow["parcel_id"])
        sub = pts[pts["parcel_id"] == pid]
        m_ha = round(float((sub["wc_class"] == 95).sum()) * cell_ha_exact, 1)
        rest_ha = round(
            float(((sub["blue_carbon_zone"] == "Restorable_Degraded_Intertidal") | (sub["wc_class"] == 90)).sum()) * cell_ha_exact,
            1,
        )
        sq_ha = round(float((sub["blue_carbon_zone"] == "Coastal_Squeeze_Barrier").sum()) * cell_ha_exact, 1)
        acc_ha = round(float((sub["blue_carbon_zone"] == "SLR_Accommodation_Space").sum()) * cell_ha_exact, 1)
        pop_p = round(float(np.sum(sub["pop_dens_km2"].values * (cell_ha_exact / 100.0))), 0)
        p_bud = bc.compute_vm0033_screening_carbon_budget(
            mangrove_area_ha=m_ha,
            restorable_intertidal_ha=rest_ha,
            bc_params=bc_params,
        )
        parcel_records.append(
            {
                "parcel_id": pid,
                "stratum_name": str(prow["stratum_name"]),
                "diagnostic_role": str(prow["diagnostic_role"]),
                "mangrove_ha": m_ha,
                "restorable_intertidal_ha": rest_ha,
                "accommodation_space_ha": acc_ha,
                "coastal_squeeze_ha": sq_ha,
                "coastal_population_2024": pop_p,
                "mean_cmri_2024": round(float(np.nanmean(sub["cmri_2024"])), 3) if sub["cmri_2024"].notna().any() else None,
                "annual_saline_tco2e_yr": p_bud["annual_saline_tco2e_yr"],
                "annual_brackish_tco2e_yr": p_bud["annual_brackish_tco2e_yr"],
            }
        )

    aoi_budget = bc.compute_vm0033_screening_carbon_budget(
        mangrove_area_ha=mangrove_2021_ha,
        restorable_intertidal_ha=wetland_restorable_ha,
        bc_params=bc_params,
    )
    climate_summary = _summarize_cckp_kenya(cckp)

    aoi_summary = {
        "aoi_id": ctx.aoi_id,
        "aoi_area_ha": round(aoi_ea_ha, 1),
        "mangrove_2000_ha": round(mangrove_2000_ha, 1),
        "mangrove_2021_ha": round(mangrove_2021_ha, 1),
        "mangrove_2000_2021_lost_ha": round(mangrove_lost_ha, 1),
        "restorable_intertidal_ha": round(wetland_restorable_ha, 1),
        "built_up_ha": round(built_up_ha, 1),
        "accommodation_space_ha": accomm_ha,
        "coastal_squeeze_risk_pct": squeeze_pct,
        "coastal_population_2024": round(aoi_pop, 0),
        "adapter_mode": "global_fallback_kenya_open_data",
    }

    checks, flags = bc.evaluate_blue_carbon_stress_tests(
        aoi_summary=aoi_summary,
        budget=aoi_budget,
        climate_summary=climate_summary,
        cfg=cfg,
    )

    envelope = build_twin_track_envelope(
        module_id="08_blue_carbon_vm0033",
        project_id=ctx.project_id,
        compliance_level="screening_proxy",
        verra_clauses=[
            "VCS-v5-VM0033-v2.1-Restoration-Only",
            "VM0033-Allochthonous-Deduction",
            "IPCC-2013-Wetlands-Ch4-Tables-4.2-4.4-4.12-4.14",
            "NPRT-v5-SLR-Coastal-Squeeze",
            "CCB-v3.1-Gold-Target-Unverified",
            "SD-VISta-v1.0-Target-Unverified",
        ],
        claim_summary=(
            f"Demonstrated 100% non-Indonesia cross-continent portability across {aoi_ea_ha:,.0f} ha of Kwale / Gazi Bay, Kenya "
            f"(EPSG:32737, open global data only): mapped {mangrove_2021_ha:,.0f} ha of intact mangroves (non-additional baseline stock "
            f"under VM0033 v2.1) and {wetland_restorable_ha:,.0f} ha of restorable degraded intertidal/wetland zones serving ~{aoi_pop:,.0f} "
            f"coastal residents. On VM0033 v2.1 restoration-only scope ({wetland_restorable_ha:,.0f} ha), Tropical Wet screening net removals "
            f"are {aoi_budget['annual_saline_tco2e_yr']:,.0f} tCO2e/yr (saline >18 ppt) vs {aoi_budget['annual_brackish_tco2e_yr']:,.0f} tCO2e/yr "
            f"(brackish <18 ppt, -{aoi_budget['brackish_salinity_haircut_pct']}% CH4 haircut; Tropical Dry saline = "
            f"{aoi_budget['annual_dry_climate_saline_tco2e_yr']:,.0f} tCO2e/yr). Strictly screening_proxy pending 1 m soil cores, "
            "salinity logs, KFS CFA tenure, Kenya Carbon Markets Regulations 2024 Reg. 29 compliance, and verified SD VISta / CCB Gold surveys."
        ),
        claim_metrics=_sanitize_json(
            {
                "aoi_summary": aoi_summary,
                "vm0033_screening_carbon_budget": aoi_budget,
                "climate_and_slr": {
                    **climate_summary,
                    "slr_ssp245_2065_m": bc_params.get("slr_ssp245_2065_m", 0.34),
                    "slr_ssp585_2065_m": bc_params.get("slr_ssp585_2065_m", 0.48),
                },
                "parcels": parcel_records,
            }
        ),
        assumptions=[
            aoi_budget["note"],
            f"NOTE (Cross-Sensor & Non-Olofsson Area Caveat): Restorable intertidal area ({wetland_restorable_ha:.1f} ha) is screened by differencing USGS Global Mangrove 2000 (30 m Landsat) against ESA WorldCover 2021 (10 m Sentinel-1/2) plus class 90 herbaceous wetlands—a pixel-counted cross-sensor proxy, NOT an Olofsson et al. (2014) sample-based area estimate. Field restoration feasibility & tide-level verification are mandatory.",
            "NOTE (Cross-Continent GlobalFallback): Zero local Kenyan shapefiles were required to execute the full dMRV screening pipeline, proving engine portability—while ST-08-GLOBAL-FALLBACK-CFA-AND-SDVISTA transparently flags every national tenure (KFS CFA), benefit-sharing (Kenya Climate Change Amendment Act 2023 & Carbon Markets Regulations 2024 Reg. 29 >=40%), CCB Gold biodiversity, and SD VISta household survey gap.",
        ],
        stress_checks=_sanitize_json(checks),
        vvb_priority_flags=flags,
        validate=True,
    )

    report_path = out_dir / "twin_track_report.json"
    report_path.write_text(json.dumps(_sanitize_json(envelope), indent=2, allow_nan=False) + "\n", encoding="utf-8")

    parcels_out = parcels[["parcel_id", "geometry"]].merge(pd.DataFrame(parcel_records), on="parcel_id", how="left")
    parcels_out.to_parquet(out_dir / "blue_carbon_parcel_summary.parquet", compression="zstd", index=False)
    pts.to_parquet(out_dir / "blue_carbon_grid_250m.parquet", compression="zstd", index=False)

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
        web_dir = REPO_ROOT / "docs" / "data" / "kenya_vm0033_ccb"
        web_dir.mkdir(parents=True, exist_ok=True)

        hist_df = hist.copy()
        hist_df["year"] = hist_df["year_month"].astype(str).str.slice(0, 4).astype(int)
        ann_clim = hist_df.groupby("year").agg(
            precip_mm=("chirps_precip_mm", "sum"),
            temp_c=("era5_temp_2m_c", "mean"),
        ).reset_index()

        web_summary = {
            "project_id": ctx.project_id,
            "aoi_id": ctx.aoi_id,
            "bbox_wgs84": list(ctx.bbox_wgs84),
            "twin_track": envelope,
            "grid_meta": grid_meta,
            "zone_counts": {str(k): int(v) for k, v in pts["blue_carbon_zone"].value_counts().items()},
            "annual_climate": [
                {"year": int(r["year"]), "precip_mm": round(float(r["precip_mm"]), 1), "temp_c": round(float(r["temp_c"]), 2)}
                for _, r in ann_clim.iterrows()
            ],
            "cmip6_rows": cckp.to_dict(orient="records"),
        }
        (web_dir / "bc_summary.json").write_text(
            json.dumps(_sanitize_json(web_summary), allow_nan=False), encoding="utf-8"
        )

        compact_cols = [
            "row", "col", "lon", "lat", "wc_class", "elev_m", "slope_deg",
            "cmri_2024", "s1_vh_db", "pop_dens_km2", "blue_carbon_zone", "parcel_id",
        ]
        (web_dir / "bc_grid_250m.json").write_text(
            json.dumps({"meta": grid_meta, "rows": _sanitize_json(pts[compact_cols].to_dict(orient="records"))}, allow_nan=False),
            encoding="utf-8",
        )

        parcels_web = parcels_out.copy()
        parcels_web["unit_id"] = parcels_web["parcel_id"].str.replace("KENYA-", "", regex=False)
        parcels_web.to_file(web_dir / "bc_parcels.geojson", driver="GeoJSON")

    return {
        "project_id": ctx.project_id,
        "overall_status": envelope["stress_test"]["overall_status"],
        "mangrove_2021_ha": round(mangrove_2021_ha, 1),
        "restorable_intertidal_ha": round(wetland_restorable_ha, 1),
        "coastal_squeeze_risk_pct": squeeze_pct,
        "coastal_population_2024": round(aoi_pop, 0),
        "grid_cells": int(len(pts)),
        "report_path": str(report_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Module 08: Kwale / Gazi Bay, Kenya Blue Carbon (VM0033 + CCB + SD VISta).")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config" / "projects" / "kenya_vm0033_ccb.yaml",
        help="Path to project YAML configuration.",
    )
    parser.add_argument("--no-web-export", action="store_true")
    args = parser.parse_args(argv)
    res = run_module_08(args.config, export_web=not args.no_web_export)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
