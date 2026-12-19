"""Geophysical, hydrological, carbon-flux screening, and CCB safeguards math for Module 06.

Anchors on Verra VCS Version 5 + VM0007 REDD+ Methodology Framework v1.8 (active since
2024-06-04; https://verra.org/methodologies/vm0007-redd-methodology-framework-redd-mf-v1-8/,
read 2026-12-19) with its peat modules VMD0042 BL-PEAT v1.1 and VMD0046 M-PEAT v1.1 (versions as
listed on that page per the 2026-12-19 audit, SC-16) and VMD0016 X-STR (version not checked here),
IPCC (2014) 2013 Wetlands Supplement (Tables 2.1-2.4, 2.6-2.7, 3.1-3.3), Government of Indonesia
PP 57/2016 (Pasal 9(4) fungsi lindung designation criteria; Pasal 23 damage criteria), and Verra
CCB Standards Third Edition (v3.1).

NOTE:
- VM0036 applies strictly to drained TEMPERATE peatlands; drained TROPICAL peatland rewetting
  under VCS uses VM0007 v1.8 (WRC-RWE: VMD0042 BL-PEAT / VMD0046 M-PEAT / VMD0016 X-STR).
  VM0027 (Rewetting Drained Tropical Peatlands) was inactivated on 2023-09-11.
- Every remote-sensing wetness index (HLS NDMI, Sentinel-1 SAR VH), canal-block influence
  radius, and Hooijer (2010) / IPCC Tier-1 flux estimate computed here is strictly a
  ``screening_proxy`` or ``forensic_signal``. Issuance-ready VM0007 M-PEAT crediting requires
  continuous field dipwell/piezometer water-table depth (WTD) time series, peat-depth auger
  transects, canal-block engineering audits, and household-level FPIC documentation.
- The Hooijer et al. (2010) slope (91 tCO2/ha/yr per m of groundwater depth, R2 = 0.71, n = 8)
  was fitted only on agricultural sites on peat (incl. oil palm) with average water depth deeper
  than 0.3 m (Biogeosciences 7:1505-1514, Sect. 2.1.5 and Fig. 4 caption). It is applied here only
  when the assumed baseline land use is in that domain; otherwise it is reported as out of range.
"""

from __future__ import annotations

import re
from typing import Any

import geopandas as gpd
from shapely import make_valid
from shapely.ops import unary_union


PEAT_DEPTH_CLASS_MIDPOINTS_CM: dict[str, float] = {
    "<50 cm": 25.0,
    "50-<100 cm": 75.0,
    "100-<200 cm": 150.0,
    "200-<300 cm": 250.0,
    "300-<500 cm": 400.0,
    "500-<700 cm": 600.0,
    ">700 cm": 750.0,
}

KETEBALAN_FALLBACK_CM: dict[str, float] = {
    "sangat dangkal": 25.0,
    "dangkal": 75.0,
    "sedang": 150.0,
    "dalam": 250.0,
    "sangat dalam": 400.0,
    "sangat dalam sekali": 600.0,
}


def parse_peat_depth_midpoint_cm(kelas_gbt: str | None, ketebalan: str | None = None) -> float:
    """Parse PRIMS/BBSDLP Indonesian peat-depth class string into a conservative midpoint (cm)."""
    raw = (kelas_gbt or "").strip().lower()
    for key, val in PEAT_DEPTH_CLASS_MIDPOINTS_CM.items():
        if key in raw:
            return val
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", raw)]
    if len(nums) >= 2:
        return 0.5 * (nums[0] + nums[1])
    if len(nums) == 1:
        if "<" in raw and ">" not in raw:
            return 0.5 * nums[0]
        return nums[0]

    ket = (ketebalan or "").strip().lower()
    if ket in KETEBALAN_FALLBACK_CM:
        return KETEBALAN_FALLBACK_CM[ket]
    return 0.0


def dissolve_valid(gdf: gpd.GeoDataFrame | None, target_crs: str) -> Any | None:
    """Reproject to `target_crs`, repair invalid geometries, and return dissolved union (or None)."""
    if gdf is None or gdf.empty:
        return None
    sub = gdf[gdf.geometry.notna() & (~gdf.geometry.is_empty)].copy()
    if sub.empty:
        return None
    if sub.crs is None:
        raise ValueError("Input GeoDataFrame has no CRS metadata.")
    sub = sub.to_crs(target_crs)
    invalid = ~sub.geometry.is_valid
    if invalid.any():
        sub.loc[invalid, "geometry"] = sub.loc[invalid, "geometry"].apply(make_valid)
    geom = unary_union(sub.geometry.values)
    if geom.is_empty:
        return None
    return make_valid(geom) if not geom.is_valid else geom


def compute_peat_depth_and_drift(
    parcel_geom_wgs84: Any,
    prims_peat_gdf: gpd.GeoDataFrame,
    klhk_peat_gdf: gpd.GeoDataFrame,
    equal_area_crs: str = "EPSG:6933",
) -> dict[str, Any]:
    """Compute exact equal-area peat overlap, symmetric-difference drift, and depth stratification.

    Notes:
    - `peat_source_drift_pct` uses exact spatial symmetric difference `Area((P Δ K) ∩ parcel) / Area(parcel)`
      so disjoint equal-area maps can never report 0% drift.
    - `weighted_mean_depth_cm` averages over mapped peat area only, whereas `deep_peat_gt300cm_pct`
      divides deep-peat (>=300 cm) area by total parcel area.
    """
    p_ea = gpd.GeoSeries([parcel_geom_wgs84], crs="EPSG:4326").to_crs(equal_area_crs).iloc[0]
    p_ea = make_valid(p_ea) if not p_ea.is_valid else p_ea
    area_m2 = float(p_ea.area)
    area_ha = area_m2 / 10_000.0
    if area_m2 <= 0.0:
        raise ValueError("Parcel geometry has zero equal-area footprint.")

    prims_union = dissolve_valid(prims_peat_gdf, equal_area_crs)
    klhk_union = dissolve_valid(klhk_peat_gdf, equal_area_crs)

    prims_in = p_ea.intersection(prims_union) if prims_union is not None else None
    klhk_in = p_ea.intersection(klhk_union) if klhk_union is not None else None

    prims_area_m2 = float(prims_in.area) if (prims_in is not None and not prims_in.is_empty) else 0.0
    klhk_area_m2 = float(klhk_in.area) if (klhk_in is not None and not klhk_in.is_empty) else 0.0

    if prims_in is not None and not prims_in.is_empty and klhk_in is not None and not klhk_in.is_empty:
        both_union = unary_union([prims_in, klhk_in])
        union_area_m2 = float(both_union.area)
        sym_diff_m2 = float(prims_in.symmetric_difference(klhk_in).area)
    else:
        union_area_m2 = max(prims_area_m2, klhk_area_m2)
        sym_diff_m2 = abs(prims_area_m2 - klhk_area_m2)

    prims_pct = round(100.0 * prims_area_m2 / area_m2, 2)
    klhk_pct = round(100.0 * klhk_area_m2 / area_m2, 2)
    union_pct = round(100.0 * union_area_m2 / area_m2, 2)
    drift_pct = round(100.0 * sym_diff_m2 / area_m2, 2)

    # Dissolve intra-PRIMS polygons by depth class before summing to prevent overlap double-counting
    depth_breakdown_ha: dict[str, float] = {}
    weighted_depth_num = 0.0
    weighted_depth_den = 0.0
    deep_peat_geoms = []
    if prims_peat_gdf is not None and not prims_peat_gdf.empty:
        prims_ea = prims_peat_gdf[prims_peat_gdf.geometry.notna() & (~prims_peat_gdf.geometry.is_empty)].to_crs(equal_area_crs).copy()
        prims_ea["_kelas"] = prims_ea["kelas_gbt"].fillna("").astype(str) if "kelas_gbt" in prims_ea.columns else ""
        prims_ea["_keteb"] = prims_ea["ketebalan"].fillna("").astype(str) if "ketebalan" in prims_ea.columns else ""
        for (kls, ket), grp in prims_ea.groupby(["_kelas", "_keteb"], sort=True):
            cls_geom = unary_union(grp.geometry.apply(make_valid).values)
            inter = p_ea.intersection(make_valid(cls_geom))
            if inter.is_empty or inter.area <= 0.0:
                continue
            cls_label = kls or ket or "unclassified"
            mid_cm = parse_peat_depth_midpoint_cm(kls, ket)
            ha_i = float(inter.area) / 10_000.0
            depth_breakdown_ha[cls_label] = round(depth_breakdown_ha.get(cls_label, 0.0) + ha_i, 2)
            if mid_cm > 0.0:
                weighted_depth_num += mid_cm * float(inter.area)
                weighted_depth_den += float(inter.area)
                if mid_cm >= 300.0:
                    deep_peat_geoms.append(inter)

    deep_peat_m2 = float(unary_union(deep_peat_geoms).area) if deep_peat_geoms else 0.0
    weighted_mean_depth_cm = (
        round(weighted_depth_num / weighted_depth_den, 1) if weighted_depth_den > 0.0 else 0.0
    )
    deep_peat_gt300cm_pct = round(100.0 * min(deep_peat_m2, area_m2) / area_m2, 2)

    return {
        "area_ha": round(area_ha, 2),
        "prims_peat_pct": prims_pct,
        "klhk_peat_pct": klhk_pct,
        "peat_union_pct": union_pct,
        "peat_area_ha": round(union_area_m2 / 10_000.0, 2),
        "peat_source_drift_pct": drift_pct,
        "weighted_mean_depth_cm": weighted_mean_depth_cm,
        "deep_peat_gt300cm_pct": deep_peat_gt300cm_pct,
        "depth_breakdown_ha": depth_breakdown_ha,
    }


def compute_drainage_and_rewetting_metrics(
    parcel_geom_wgs84: Any,
    canals_gdf: gpd.GeoDataFrame,
    infra_gdf: gpd.GeoDataFrame,
    *,
    peat_union_ea: Any | None = None,
    metric_crs: str = "EPSG:32750",
    equal_area_crs: str = "EPSG:6933",
    drainage_radius_m: float = 500.0,
    block_radius_m: float = 750.0,
) -> dict[str, Any]:
    """Quantify exact equal-area peat drainage, KSE canal blocks vs SBO boreholes, and GWL reach.

    All Euclidean buffers and linear lengths run in `metric_crs`, then all areal intersections
    (`parcel ∩ peat ∩ drained ∩ kse`) are computed strictly in `equal_area_crs` (`EPSG:6933`)
    so mineral-soil canals or blocks are NEVER counted as drained or rewetted peat.
    """
    p_m = gpd.GeoSeries([parcel_geom_wgs84], crs="EPSG:4326").to_crs(metric_crs).iloc[0]
    p_m = make_valid(p_m) if not p_m.is_valid else p_m
    p_ea = gpd.GeoSeries([parcel_geom_wgs84], crs="EPSG:4326").to_crs(equal_area_crs).iloc[0]
    p_ea = make_valid(p_ea) if not p_ea.is_valid else p_ea

    area_ea_m2 = float(p_ea.area)
    area_km2 = area_ea_m2 / 1_000_000.0

    # Peat footprint inside parcel in EPSG:6933 (if peat_union_ea omitted, treat full parcel as peat for unit-test compat)
    if peat_union_ea is not None:
        peat_in_parcel_ea = p_ea.intersection(peat_union_ea)
    else:
        peat_in_parcel_ea = p_ea
    peat_area_m2 = float(peat_in_parcel_ea.area) if (peat_in_parcel_ea is not None and not peat_in_parcel_ea.is_empty) else 0.0

    # 1. Drainage canal length (metric_crs) & exact equal-area drained peat intersection (EPSG:6933)
    canal_len_km = 0.0
    drained_zone_ea = None
    nearest_canal_m: float | None = None
    if canals_gdf is not None and not canals_gdf.empty:
        c_m = canals_gdf[canals_gdf.geometry.notna() & (~canals_gdf.geometry.is_empty)].to_crs(metric_crs)
        if not c_m.empty:
            search_env = p_m.buffer(max(drainage_radius_m, 5000.0))
            nearby = c_m[c_m.intersects(search_env)]
            if not nearby.empty:
                dists = [float(p_m.distance(g)) for g in nearby.geometry]
                nearest_canal_m = round(min(dists), 1)
                clipped_inside = [p_m.intersection(g) for g in nearby.geometry]
                canal_len_km = sum(float(g.length) for g in clipped_inside if not g.is_empty) / 1000.0

                near_drain = [
                    g.intersection(p_m.buffer(drainage_radius_m + 50.0))
                    for g in nearby.geometry
                    if g.intersects(p_m.buffer(drainage_radius_m))
                ]
                near_drain = [g for g in near_drain if not g.is_empty]
                if near_drain:
                    drained_buf_m = unary_union([g.buffer(drainage_radius_m) for g in near_drain])
                    drained_buf_ea = gpd.GeoSeries([drained_buf_m], crs=metric_crs).to_crs(equal_area_crs).iloc[0]
                    drained_zone_ea = p_ea.intersection(make_valid(drained_buf_ea))

    drained_parcel_m2 = float(drained_zone_ea.area) if (drained_zone_ea is not None and not drained_zone_ea.is_empty) else 0.0
    drained_peat_geom_ea = (
        peat_in_parcel_ea.intersection(drained_zone_ea)
        if (drained_zone_ea is not None and not drained_zone_ea.is_empty and peat_area_m2 > 0.0)
        else None
    )
    drained_peat_m2 = float(drained_peat_geom_ea.area) if (drained_peat_geom_ea is not None and not drained_peat_geom_ea.is_empty) else 0.0

    drained_zone_share_pct = round(100.0 * drained_parcel_m2 / area_ea_m2, 2) if area_ea_m2 > 0 else 0.0
    drained_peat_share_pct = round(100.0 * drained_peat_m2 / peat_area_m2, 2) if peat_area_m2 > 0 else 0.0
    canal_density_km_per_km2 = round(canal_len_km / area_km2, 3) if area_km2 > 0 else 0.0

    # 2. Separate PRIMS 3R infrastructure: KSE canal blocks vs SBO boreholes vs Hydro-Model vs GWL
    kse_in_parcel = 0
    kse_within_radius = 0
    sbo_in_parcel = 0
    hydro_model_blocks = 0
    gwl_in_parcel = 0
    gwl_within_5km = 0
    nearest_gwl_m: float | None = None
    rewetted_peat_m2 = 0.0

    if infra_gdf is not None and not infra_gdf.empty:
        inf_m = infra_gdf[infra_gdf.geometry.notna() & (~infra_gdf.geometry.is_empty)].to_crs(metric_crs)
        lt = inf_m["layer_type"].astype(str)

        rewet_3r = inf_m[lt == "rewet_infra_3r"]
        cat_3r = rewet_3r["category"].astype(str).str.upper()
        kse_pts = rewet_3r[cat_3r.str.contains("KSE|SEKAT", regex=True)]
        sbo_pts = rewet_3r[cat_3r.str.contains("SBO|SUMUR", regex=True)]
        hydro_pts = inf_m[lt == "hydro_block_model"]
        gwl_pts = inf_m[lt == "gwl_station"]

        if not kse_pts.empty:
            kse_in_parcel = int(kse_pts.intersects(p_m).sum())
            near_kse = kse_pts[kse_pts.intersects(p_m.buffer(block_radius_m))]
            kse_within_radius = int(len(near_kse))
            if not near_kse.empty and drained_peat_m2 > 0.0 and drained_peat_geom_ea is not None:
                kse_buf_m = unary_union([g.buffer(block_radius_m) for g in near_kse.geometry])
                kse_buf_ea = gpd.GeoSeries([kse_buf_m], crs=metric_crs).to_crs(equal_area_crs).iloc[0]
                rewetted_peat_geom = drained_peat_geom_ea.intersection(make_valid(kse_buf_ea))
                rewetted_peat_m2 = float(rewetted_peat_geom.area) if not rewetted_peat_geom.is_empty else 0.0

        if not sbo_pts.empty:
            sbo_in_parcel = int(sbo_pts.intersects(p_m).sum())
        if not hydro_pts.empty:
            hydro_model_blocks = int(hydro_pts.intersects(p_m).sum())
        if not gwl_pts.empty:
            gwl_in_parcel = int(gwl_pts.intersects(p_m).sum())
            gwl_within_5km = int(gwl_pts.intersects(p_m.buffer(5000.0)).sum())
            nearest_gwl_m = round(float(min(p_m.distance(g) for g in gwl_pts.geometry)), 1)

    kse_covered_drained_peat_pct = round(100.0 * rewetted_peat_m2 / drained_peat_m2, 2) if drained_peat_m2 > 0 else 0.0
    unblocked_drained_peat_pct = round(max(0.0, 100.0 - kse_covered_drained_peat_pct), 2) if drained_peat_m2 > 0 else 0.0

    return {
        "canal_length_km": round(canal_len_km, 2),
        "canal_density_km_per_km2": canal_density_km_per_km2,
        "nearest_canal_m": nearest_canal_m,
        "drained_zone_share_pct": drained_zone_share_pct,
        "drained_peat_ha": round(drained_peat_m2 / 10_000.0, 2),
        "drained_peat_share_pct": drained_peat_share_pct,
        "rewetted_screened_ha": round(rewetted_peat_m2 / 10_000.0, 2),
        "kse_canal_blocks_count": kse_in_parcel,
        "kse_within_radius_count": kse_within_radius,
        "sbo_boreholes_count": sbo_in_parcel,
        "hydro_model_blocks_count": hydro_model_blocks,
        "kse_covered_drained_share_pct": kse_covered_drained_peat_pct,
        "unblocked_drained_share_pct": unblocked_drained_peat_pct,
        "gwl_stations_in_parcel": gwl_in_parcel,
        "gwl_stations_within_5km": gwl_within_5km,
        "nearest_gwl_station_m": nearest_gwl_m,
    }


# IPCC (2014) 2013 Supplement to the 2006 IPCC Guidelines: Wetlands, Ch. 2 Table 2.1 (tropical drained
# organic soils, on-site CO2 EF in t CO2-C/ha/yr). Values and the shrubland 95% CI as read from the
# official chapter PDF in the 2026-12-19 audit (temp/audit/methods-auditor-06-08.md, M06-04 and M06-06).
# Tuple = (central, ci95_low, ci95_high); None where the CI was not read for this playbook.
IPCC_T2_1_TROPICAL_CO2_C: dict[str, tuple[float, float | None, float | None]] = {
    "shrubland": (5.3, -0.7, 9.5),  # "Forest Land and cleared Forest Land (shrubland), drained", n = 21
    "grassland": (9.6, None, None),
    "cropland": (14.0, None, None),  # cropland only; plantations are listed separately in Table 2.1
    "oil_palm_plantation": (11.0, None, None),
    "acacia_plantation": (20.0, None, None),  # acacia short rotation
}
IPCC_CLASS_LABELS: dict[str, str] = {
    "shrubland": "Drained tropical forest land / cleared forest (shrubland), IPCC Table 2.1",
    "grassland": "Drained tropical grassland, IPCC Table 2.1",
    "cropland": "Drained tropical cropland, IPCC Table 2.1",
    "oil_palm_plantation": "Drained tropical oil palm plantation, IPCC Table 2.1",
    "acacia_plantation": "Drained tropical acacia (short rotation) plantation, IPCC Table 2.1",
}
# Hooijer et al. (2010) Fig. 4: regression fitted on agricultural sites on peat (incl. oil palm);
# forest, degraded/unproductive land and sites with average water depth within 0.3 m were excluded.
HOOIJER_FITTED_DOMAIN_CLASSES = {"cropland", "oil_palm_plantation", "acacia_plantation"}
HOOIJER_MIN_FITTED_WTD_M = 0.30
C_TO_CO2 = 44.0 / 12.0


def compute_wrc_screening_carbon_budget(
    *,
    drained_peat_ha: float,
    rewetted_screened_ha: float,
    wrc_params: dict[str, Any],
) -> dict[str, Any]:
    """Compute screening-only VM0007 v1.8 (VMD0042/VMD0046) & IPCC (2014) Wetlands flux estimates + fire payback.

    IPCC (2014) 2013 Wetlands Supplement, tropical organic soils, AR5 GWP100 CH4 = 28 (VCS v5.0 Sect. 3.14.4):
    - Table 2.1 on-site CO2 (t CO2-C/ha/yr): shrubland 5.3 (95% CI -0.7 to 9.5), grassland 9.6, cropland 14,
      oil palm 11, acacia 20. Converted with 44/12.
    - Table 3.1 rewetted tropical organic soil CO2: 0 (the Ch. 3 text says data for rewetted tropical organic
      soils are lacking; the value is taken from undrained/natural sites, so it is not a measured rewetted rate).
    - Table 2.2 DOC drained 0.82 and Table 3.2 DOC rewetted 0.51 t CO2-C/ha/yr: delta 0.31 * 44/12 = 1.14 tCO2/ha/yr.
    - Table 2.4 ditch CH4 2,259 kg CH4/ha_ditch/yr * Frac_ditch 0.02 * 28 / 1000 = 1.27 tCO2e/ha/yr.
    - Table 2.3 drained land-surface CH4 (forest/shrubland) 4.9 kg CH4/ha/yr * 28 / 1000 = 0.14 tCO2e/ha/yr.
    - Table 3.3 rewetted CH4 41 kg CH4-C/ha/yr * 16/12 * 28 / 1000 = 1.53 tCO2e/ha/yr.
    - Table 2.5 N2O omitted conservatively.
    - Tables 2.6 & 2.7 wildfire: tropical drained peat fuel consumption 353 t d.m./ha (95% CI 170-536) with
      Table 2.7 tropical EFs CO2-C 464 and CH4 21 g/kg d.m. (Eq. 2.8, combustion factor taken as 1.0; CO not counted).

    The avoided emission for any class is capped at that class's baseline emission (it can never exceed it).
    """
    gwp_ch4 = float(wrc_params.get("gwp100_ch4", 28.0))
    slope = float(wrc_params.get("hooijer_co2_slope_tco2_per_ha_yr_per_m", 91.0))
    primary_class = str(wrc_params.get("baseline_land_use_class", "shrubland"))
    if primary_class not in IPCC_T2_1_TROPICAL_CO2_C:
        raise ValueError(f"Unknown baseline_land_use_class '{primary_class}'; expected one of {sorted(IPCC_T2_1_TROPICAL_CO2_C)}.")
    baseline_wtd_m = float(wrc_params.get("hooijer_assumed_baseline_wtd_m", 0.33))
    ipcc_rewet_co2 = float(wrc_params.get("ipcc_rewetted_co2_tco2_ha_yr", 0.0))
    ipcc_ditch_ch4 = float(wrc_params.get("ipcc_drained_ch4_ditch_tco2e_ha_yr", 1.27))
    ipcc_land_ch4 = float(wrc_params.get("ipcc_drained_ch4_land_tco2e_ha_yr", 0.14))
    ipcc_rewet_ch4 = float(wrc_params.get("ipcc_rewetted_ch4_tco2e_ha_yr", 1.53))
    doc_drained_c = float(wrc_params.get("ipcc_doc_drained_tc_ha_yr", 0.82))  # Table 2.2 tropical
    doc_rewet_c = float(wrc_params.get("ipcc_doc_rewetted_tc_ha_yr", 0.51))  # Table 3.2 tropical EF_DOC_REWETTED
    doc_drained = doc_drained_c * C_TO_CO2
    doc_rewet = doc_rewet_c * C_TO_CO2
    ipcc_doc_delta = doc_drained - doc_rewet

    # Fire: IPCC Wetlands Supplement Table 2.6 (fuel consumed) x Table 2.7 (emission factors)
    fire_fuel_t_dm = float(wrc_params.get("fire_fuel_consumed_t_dm_ha", 353.0))
    fire_fuel_ci = wrc_params.get("fire_fuel_consumed_ci95_t_dm_ha", [170.0, 536.0])
    ef_co2c_g_kg = float(wrc_params.get("fire_ef_co2_c_g_per_kg_dm", 464.0))
    ef_ch4_g_kg = float(wrc_params.get("fire_ef_ch4_g_per_kg_dm", 21.0))

    def _fire_tco2e(fuel_t_dm: float) -> float:
        return fuel_t_dm * ef_co2c_g_kg / 1000.0 * C_TO_CO2 + fuel_t_dm * ef_ch4_g_kg / 1000.0 * gwp_ch4

    fire_tco2e_ha = _fire_tco2e(fire_fuel_t_dm)
    fire_ci = [_fire_tco2e(float(fire_fuel_ci[0])), _fire_tco2e(float(fire_fuel_ci[1]))]
    # Alternative assumption kept for comparison only: burn depth x 0.1 g/cm3 bulk density (Table 2.6 note).
    alt_depth_cm = float(wrc_params.get("fire_alt_burn_depth_cm", 25.0))
    alt_fuel = alt_depth_cm * 10.0  # 1 cm over 1 ha at 0.1 g/cm3 = 10 t d.m.
    fire_alt_tco2e_ha = _fire_tco2e(alt_fuel)

    # Net CH4 balance for full rewetting (drained ditch + land CH4 minus rewetted surface CH4 => small penalty)
    ipcc_drained_ch4_total = ipcc_ditch_ch4 + ipcc_land_ch4
    ipcc_net_ch4_delta = ipcc_drained_ch4_total - ipcc_rewet_ch4

    def _class_rates(co2_c: float) -> dict[str, float]:
        drained_co2 = co2_c * C_TO_CO2
        baseline = drained_co2 + doc_drained + ipcc_drained_ch4_total
        project = ipcc_rewet_co2 + doc_rewet + ipcc_rewet_ch4
        avoided = min(baseline - project, baseline)
        return {
            "drained_co2_tco2_ha_yr": drained_co2,
            "baseline_emission_tco2e_ha_yr": baseline,
            "project_emission_tco2e_ha_yr": project,
            "avoided_tco2e_ha_yr": avoided,
        }

    class_rates = {k: _class_rates(v[0]) for k, v in IPCC_T2_1_TROPICAL_CO2_C.items()}
    primary = class_rates[primary_class]
    primary_net = max(0.0, primary["avoided_tco2e_ha_yr"])
    ipcc_annual_primary = rewetted_screened_ha * primary_net

    # 95% CI on the dominant term only (Table 2.1 CO2), other terms held at central values.
    _, ci_lo_c, ci_hi_c = IPCC_T2_1_TROPICAL_CO2_C[primary_class]
    if ci_lo_c is not None and ci_hi_c is not None:
        rate_lo = _class_rates(ci_lo_c)["avoided_tco2e_ha_yr"]
        rate_hi = _class_rates(ci_hi_c)["avoided_tco2e_ha_yr"]
        ci_rate = [round(rate_lo, 2), round(rate_hi, 2)]
        ci_annual = [round(rewetted_screened_ha * rate_lo, 1), round(rewetted_screened_ha * rate_hi, 1)]
        ci_note = (
            f"IPCC Table 2.1 95% CI for the {primary_class} CO2 EF ({ci_lo_c} to {ci_hi_c} t CO2-C/ha/yr) applied to the CO2 "
            "term only; DOC and CH4 held at central values. This is not a full uncertainty propagation. A negative lower "
            "bound means rewetting could avoid nothing or add emissions at the low end of the CI."
        )
    else:
        ci_rate, ci_annual = None, None
        ci_note = f"No IPCC 95% CI was loaded for class '{primary_class}'; no interval is reported."

    # Hooijer (2010) screening, only inside its fitted domain. Effective lift cannot take the water table
    # above the 0.3 m fitting floor, so avoided CO2 <= slope * (baseline WTD - 0.3) <= baseline Hooijer emission.
    hooijer_applicable = primary_class in HOOIJER_FITTED_DOMAIN_CLASSES and baseline_wtd_m > HOOIJER_MIN_FITTED_WTD_M
    hooijer_scenarios: dict[str, Any] = {}
    for label, delta_wtd_m in (("lift_20cm", 0.20), ("lift_35cm", 0.35), ("lift_50cm", 0.50)):
        eff_lift = max(0.0, min(delta_wtd_m, baseline_wtd_m - HOOIJER_MIN_FITTED_WTD_M))
        co2_only = min(slope * eff_lift, slope * baseline_wtd_m)
        net_ha_yr = max(0.0, co2_only + min(0.0, ipcc_net_ch4_delta))
        hooijer_scenarios[label] = {
            "assumed_wtd_lift_m": delta_wtd_m,
            "assumed_baseline_wtd_m": baseline_wtd_m,
            "effective_lift_within_fitted_domain_m": round(eff_lift, 3),
            "hooijer_applicable": hooijer_applicable,
            "co2_only_tco2_per_ha_yr": round(co2_only, 2) if hooijer_applicable else None,
            "net_tco2e_per_ha_yr": round(net_ha_yr, 2) if hooijer_applicable else None,
            "annual_tco2e_yr": round(rewetted_screened_ha * net_ha_yr, 1) if hooijer_applicable else None,
            "unbounded_extrapolation_not_used_tco2_per_ha_yr": round(slope * delta_wtd_m, 2),
        }
    hooijer_mid = hooijer_scenarios["lift_35cm"]
    model_divergence_pct = (
        round(100.0 * abs(hooijer_mid["annual_tco2e_yr"] - ipcc_annual_primary) / ipcc_annual_primary, 1)
        if (hooijer_applicable and ipcc_annual_primary > 0)
        else None
    )

    fire_payback_ipcc = round(fire_tco2e_ha / primary_net, 1) if primary_net > 0 else None
    fire_payback_ipcc_range = (
        [round(fire_ci[0] / primary_net, 1), round(fire_ci[1] / primary_net, 1)] if primary_net > 0 else None
    )
    hooijer_rate = hooijer_mid["net_tco2e_per_ha_yr"]
    fire_payback_hooijer = round(fire_tco2e_ha / hooijer_rate, 1) if (hooijer_applicable and hooijer_rate) else None

    sensitivity = {}
    for k, v in IPCC_T2_1_TROPICAL_CO2_C.items():
        r = max(0.0, class_rates[k]["avoided_tco2e_ha_yr"])
        sensitivity[k] = {
            "table_2_1_co2_c_t_ha_yr": v[0],
            "drained_co2_tco2_ha_yr": round(class_rates[k]["drained_co2_tco2_ha_yr"], 2),
            "net_tco2e_per_ha_yr": round(r, 2),
            "annual_tco2e_yr": round(rewetted_screened_ha * r, 1),
        }

    return {
        "compliance_level": "screening_proxy",
        "drained_peat_ha": round(drained_peat_ha, 2),
        "rewetted_screened_ha": round(rewetted_screened_ha, 2),
        "baseline_land_use_class": primary_class,
        "baseline_land_use_class_source": "assumption in project config (not mapped per stratum)",
        "hooijer_domain": {
            "applicable": hooijer_applicable,
            "fitted_domain": "agricultural land on peat (incl. oil palm), average water depth > 0.3 m; n = 8, R2 = 0.71 (Hooijer et al. 2010, Fig. 4)",
            "assumed_baseline_wtd_m": baseline_wtd_m,
            "reason": (
                "baseline land use is inside the fitted domain"
                if hooijer_applicable
                else f"baseline land use '{primary_class}' is outside the agricultural sites the slope was fitted on; Hooijer not applied"
            ),
        },
        "hooijer_scenarios": hooijer_scenarios,
        "ipcc_tier1_screening": {
            "primary_land_cover_class": IPCC_CLASS_LABELS[primary_class],
            "avoided_co2_tco2_ha_yr": round(primary["drained_co2_tco2_ha_yr"] - ipcc_rewet_co2, 2),
            "avoided_doc_tco2_ha_yr": round(ipcc_doc_delta, 2),
            "drained_ch4_total_tco2e_ha_yr": round(ipcc_drained_ch4_total, 2),
            "rewetted_ch4_penalty_tco2e_ha_yr": round(ipcc_rewet_ch4, 2),
            "net_ch4_delta_tco2e_ha_yr": round(ipcc_net_ch4_delta, 2),
            "baseline_emission_tco2e_ha_yr": round(primary["baseline_emission_tco2e_ha_yr"], 2),
            "net_tco2e_per_ha_yr": round(primary_net, 2),
            "annual_tco2e_yr": round(ipcc_annual_primary, 1),
            "table_2_1_co2_95ci_net_tco2e_ha_yr": ci_rate,
            "table_2_1_co2_95ci_annual_tco2e_yr": ci_annual,
            "ci_note": ci_note,
            "land_cover_ef_sensitivity": sensitivity,
            "table_3_1_note": (
                "IPCC Table 3.1 rewetted tropical organic soil CO2 = 0 t C/ha/yr: the Wetlands Supplement Ch. 3 states that data "
                "for rewetted tropical organic soils are lacking and the value rests on undrained (natural) sites, so it is not a "
                "measured rewetted rate. CH4 terms use the forest/shrubland Table 2.3 value for every class. Table 2.5 N2O omitted conservatively."
            ),
        },
        "hooijer_vs_ipcc_divergence_pct": model_divergence_pct,
        "fire_reversal_payback": {
            "fire_fuel_consumed_t_dm_ha": fire_fuel_t_dm,
            "fire_fuel_consumed_ci95_t_dm_ha": [float(fire_fuel_ci[0]), float(fire_fuel_ci[1])],
            "single_fire_tco2e_per_ha": round(fire_tco2e_ha, 1),
            "single_fire_tco2e_per_ha_ci95": [round(fire_ci[0], 1), round(fire_ci[1], 1)],
            "source": "IPCC Wetlands Supplement Table 2.6 (tropical, wildfire drained peat) x Table 2.7 (tropical CO2-C 464, CH4 21 g/kg d.m.), GWP CH4 = 28",
            "alt_assumption_burn_depth_cm": alt_depth_cm,
            "alt_assumption_single_fire_tco2e_per_ha": round(fire_alt_tco2e_ha, 1),
            "years_of_ipcc_primary_wiped_out": fire_payback_ipcc,
            "years_of_ipcc_primary_wiped_out_ci95": fire_payback_ipcc_range,
            "years_of_hooijer_lift_35cm_wiped_out": fire_payback_hooijer,
            "nprt_reversal_attribution_note": (
                "Under VCS v5 / AFOLU NPRT, Indonesian El Nino peat fires are predominantly anthropogenic ignitions "
                "amplified by drainage and drought, risking classification as AVOIDABLE reversals (proponent liability) "
                "rather than unavoidable natural reversals covered by the pooled buffer."
            ),
        },
        "note": (
            "NOTE (screening_proxy): Canal-block proximity and IPCC/Hooijer default emission factors "
            "cannot be used for VM0007 v1.8 (VMD0046 M-PEAT) credit issuance without continuous dipwell/piezometer "
            "WTD time series demonstrating sustained water-table lift across dry and wet seasons."
        ),
    }


def evaluate_wrc_ccb_stress_tests(
    *,
    parcel_records: list[dict[str, Any]],
    aoi_summary: dict[str, Any],
    climate_summary: dict[str, Any],
    podes_summary: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build all 7 Adversarial Twin-Track Red-Team Stress-Tests (`ST-06-*`) for WRC + CCB."""
    st_cfg = cfg.get("stress_test", {})
    max_unblocked_pct = float(st_cfg.get("max_unblocked_canal_share_pct", 50.0))
    min_gwl_per_10k = float(st_cfg.get("min_gwl_stations_per_10k_ha", 1.0))

    checks: list[dict[str, Any]] = []
    flags: list[str] = []

    # 1. Mandatory Methodological Honesty Gate: No In-Situ WTD Time Series
    gwl_count = int(aoi_summary.get("gwl_stations_total", 0))
    aoi_area_ha = float(aoi_summary.get("aoi_area_ha", 1.0))
    gwl_per_10k = round(10_000.0 * gwl_count / max(aoi_area_ha, 1.0), 2)
    checks.append(
        {
            "check_id": "ST-06-NO-IN-SITU-WTD-TIME-SERIES",
            "attack_vector": "Attempting VM0007 (VMD0046 M-PEAT) crediting from GIS canal-block symbols and SAR/NDMI proxies without continuous dipwell/piezometer WTD logs",
            "status": "FAIL",
            "observed_value": {
                "prims_gwl_station_locations": gwl_count,
                "gwl_stations_per_10k_ha": gwl_per_10k,
                "continuous_wtd_timeseries_available": False,
            },
            "threshold": {
                "min_gwl_stations_per_10k_ha": min_gwl_per_10k,
                "continuous_wtd_timeseries_required": True,
            },
            "interpretation": (
                f"The bundled PRIMS layer holds {gwl_count} groundwater-level (GWL) station point locations ({gwl_per_10k}/10,000 ha) "
                "with a station label only: it carries no water-table readings of any kind. Until continuous "
                "pre-/post-rewetting dipwell or piezometer logs are obtained and audited, all flux estimates remain screening_proxy."
            ),
        }
    )
    flags.append(
        "[ST-06-NO-IN-SITU-WTD-TIME-SERIES] Obtain raw BRGM/project dipwell WTD logs & calibration records before VM0007 VMD0046 M-PEAT issuance."
    )

    # 2. Statutory Additionality Attack: GoI PP 57/2016. Pasal 9(4)a lists peat >= 3 m as a ground for the Minister to
    #    DESIGNATE fungsi lindung; Pasal 23(2)a makes artificial drainage a damage criterion in DESIGNATED fungsi lindung;
    #    Pasal 23(3)a sets a 0.4 m maximum water-table depth at compliance points in fungsi budidaya. This screen uses
    #    KH protected status or >= 3 m peat as a proxy because the KHG function (designation) map is not bundled.
    statutory_parcels = [
        r["parcel_id"]
        for r in parcel_records
        if float(r.get("statutory_protected_kh_pct", 0.0)) >= 25.0 or float(r.get("deep_peat_gt300cm_pct", 0.0)) >= 25.0
    ]
    st2_status = "FAIL" if statutory_parcels else "PASS"
    checks.append(
        {
            "check_id": "ST-06-PP57-REGULATORY-ADDITIONALITY",
            "attack_vector": "Regulatory surplus & GoI PP 57/2016 additionality: artificial drainage is a damage criterion in designated Fungsi Lindung (Pasal 23(2)a; >=3 m peat is a designation ground under Pasal 9(4)a) vs. a 0.4 m maximum water-table depth at compliance points in Fungsi Budidaya (Pasal 23(3)a)",
            "status": st2_status,
            "observed_value": {
                "parcels_in_fungsi_lindung_or_deep_peat": statutory_parcels,
                "aoi_deep_peat_gt300cm_pct": aoi_summary.get("aoi_deep_peat_gt300cm_pct", 0.0),
            },
            "threshold": {"max_statutory_or_deep_peat_without_surplus_proof_pct": 25.0},
            "interpretation": (
                f"{len(statutory_parcels)} of {len(parcel_records)} synthetic test strata ({', '.join(statutory_parcels) or 'none'}) "
                "overlap statutory TN/HL/TAHURA or >=3 m deep peat. Deep peat is a ground for designating Fungsi Lindung (PP 57/2016 Pasal 9(4)a), "
                "not an automatic designation, so the official KHG function map must be checked. Where designated, artificial drainage is a damage "
                "criterion (Pasal 23(2)a); in Fungsi Budidaya the criterion is a water table deeper than 0.4 m at compliance points (Pasal 23(3)a). "
                "VVB must verify enforcement gaps and VCS v5 regulatory surplus."
            ),
        }
    )
    if st2_status != "PASS":
        flags.append(
            f"[ST-06-PP57-REGULATORY-ADDITIONALITY] Check the KHG function (lindung / budidaya) designation map and audit VCS v5 regulatory surplus under PP 57/2016 Pasal 9 and 23 on {', '.join(statutory_parcels)}."
        )

    # 3. Canal-Block Coverage Gap (Separating KSE blocks from SBO boreholes over exact peat intersection!)
    high_unblocked = [
        r["parcel_id"]
        for r in parcel_records
        if float(r.get("drained_peat_share_pct", 0.0)) >= 20.0
        and float(r.get("unblocked_drained_share_pct", 0.0)) > max_unblocked_pct
    ]
    total_kse = int(aoi_summary.get("kse_canal_blocks_total", 0))
    total_sbo = int(aoi_summary.get("sbo_boreholes_total", 0))
    st3_status = "FAIL" if len(high_unblocked) >= 2 else ("WARN" if high_unblocked else "PASS")
    checks.append(
        {
            "check_id": "ST-06-CANAL-BLOCK-COVERAGE-GAP",
            "attack_vector": "Counting fire-suppression boreholes (R1.1 SBO) as rewetting structures while drained peat canal corridors remain unblocked (lacking R1.2 KSE)",
            "status": st3_status,
            "observed_value": {
                "aoi_kse_canal_blocks": total_kse,
                "aoi_sbo_boreholes_excluded_from_rewetting": total_sbo,
                "aoi_unblocked_drained_peat_pct": aoi_summary.get("unblocked_drained_share_pct", 0.0),
                "parcels_exceeding_unblocked_threshold": high_unblocked,
            },
            "threshold": {"max_unblocked_drained_share_pct": max_unblocked_pct},
            "interpretation": (
                f"Of {total_kse + total_sbo} mapped PRIMS 3R assets, {total_sbo} ({round(100.0 * total_sbo / max(total_kse + total_sbo, 1), 1)}%) "
                f"are R1.1 SBO fire boreholes, NOT hydrological canal blocks. Only {total_kse} are R1.2 KSE canal blocks, leaving "
                f"{aoi_summary.get('unblocked_drained_share_pct', 0.0):.1f}% of AOI drained peat unblocked and "
                f"{len(high_unblocked)} stratum/strata ({', '.join(high_unblocked) or 'none'}) >{max_unblocked_pct:.0f}% unblocked."
            ),
        }
    )
    if st3_status != "PASS":
        flags.append(
            f"[ST-06-CANAL-BLOCK-COVERAGE-GAP] Verify physical integrity of R1.2 KSE blocks and close peat drainage gaps on {', '.join(high_unblocked)}."
        )

    # 4. El Nino Peat-Fire Reversal Payback & Avoidable vs Unavoidable Attribution
    burn_scars_parcels = [
        r["parcel_id"] for r in parcel_records if float(r.get("burnscar_2015_2019_pct", 0.0)) >= 5.0
    ]
    peak_fire_ha = float(climate_summary.get("peak_el_nino_burned_ha", 0.0))
    fire_tco2e_ha = aoi_summary.get("fire_single_event_tco2e_per_ha")
    fire_ci = aoi_summary.get("fire_single_event_tco2e_per_ha_ci95")
    payback_hooijer = aoi_summary.get("fire_payback_years_hooijer")
    payback_ipcc = aoi_summary.get("fire_payback_years_ipcc_primary")
    payback_ipcc_ci = aoi_summary.get("fire_payback_years_ipcc_primary_ci95")
    st4_status = "FAIL" if (burn_scars_parcels or peak_fire_ha >= 1000.0) else "WARN"
    payback_txt = f"~{payback_ipcc:.1f} yr" if payback_ipcc is not None else "an undefined number of years (zero net rate)"
    if payback_ipcc_ci:
        payback_txt += f" (fuel-consumption 95% CI: {payback_ipcc_ci[0]:.1f}-{payback_ipcc_ci[1]:.1f} yr)"
    fire_txt = f"~{fire_tco2e_ha:,.0f} tCO2e/ha" if fire_tco2e_ha is not None else "an unquantified emission"
    if fire_ci:
        fire_txt += f" (95% CI {fire_ci[0]:,.0f}-{fire_ci[1]:,.0f})"
    hooijer_txt = (
        f"; Hooijer +0.35 m lift equivalent: ~{payback_hooijer:.1f} yr"
        if payback_hooijer is not None
        else "; Hooijer not applied (baseline class outside its fitted domain)"
    )
    checks.append(
        {
            "check_id": "ST-06-EL-NINO-PEAT-FIRE-REVERSAL",
            "attack_vector": "Historical 2015/2019/2023 El Nino peat-fire replay vs. single-fire carbon payback & VCS v5 avoidable-reversal liability",
            "status": st4_status,
            "observed_value": {
                "parcels_with_ge5pct_burnscar_2015_2019": burn_scars_parcels,
                "peak_el_nino_year_modis_burned_ha": round(peak_fire_ha, 1),
                "single_fire_tco2e_per_ha": fire_tco2e_ha,
                "single_fire_tco2e_per_ha_ci95": fire_ci,
                "years_of_ipcc_primary_wiped_by_one_fire": payback_ipcc,
                "years_of_ipcc_primary_wiped_by_one_fire_ci95": payback_ipcc_ci,
                "years_of_hooijer_lift_35cm_wiped_by_one_fire": payback_hooijer,
            },
            "threshold": {"max_burnscar_overlap_pct": 5.0, "single_fire_payback_risk_years": 10.0},
            "interpretation": (
                f"One wildfire on drained tropical peat at the IPCC Tier 1 default fuel consumption (353 t d.m./ha, Wetlands Supplement "
                f"Table 2.6, with Table 2.7 emission factors) releases {fire_txt}, wiping out {payback_txt} of IPCC Tier 1 avoided "
                f"emissions for the assumed baseline class{hooijer_txt}. {len(burn_scars_parcels)} synthetic stratum/strata carry >=5% "
                f"mapped 2015-2019 burn scars; the AOI MODIS maximum in the listed El Nino replay years was {peak_fire_ha:.0f} ha. "
                "Because Indonesian peat fires are mostly anthropogenic ignitions amplified by drought, reversals risk AVOIDABLE "
                "classification (proponent liability) under NPRT v5."
            ),
        }
    )
    flags.append(
        "[ST-06-EL-NINO-PEAT-FIRE-REVERSAL] Conduct ignition forensics (avoidable vs. unavoidable NPRT v5 liability) and maintain elevated fire-patrol & buffer reserves."
    )

    # 5. CH4 Trade-Off, IPCC Table 2.1 CI width, Hooijer domain & C-Band SAR Saturation
    div_pct = aoi_summary.get("hooijer_vs_ipcc_divergence_pct")
    ci_annual = aoi_summary.get("ipcc_table_2_1_co2_95ci_annual_tco2e_yr")
    hooijer_ok = bool(aoi_summary.get("hooijer_applicable", False))
    ci_crosses_zero = bool(ci_annual) and float(ci_annual[0]) <= 0.0
    st5_status = "WARN" if (ci_crosses_zero or (div_pct is not None and float(div_pct) >= 20.0) or not hooijer_ok) else "PASS"
    ci_txt = (
        f"the IPCC Table 2.1 95% CI on the CO2 term alone spans {ci_annual[0]:,.0f} to {ci_annual[1]:,.0f} tCO2e/yr"
        if ci_annual
        else "no IPCC 95% CI is loaded for the assumed class"
    )
    model_txt = (
        f"Hooijer (+0.35 m lift) and IPCC Tier 1 diverge by {float(div_pct):.1f}%"
        if div_pct is not None
        else "Hooijer et al. (2010) is not applied because the assumed baseline class is outside the 8 agricultural sites its slope was fitted on"
    )
    checks.append(
        {
            "check_id": "ST-06-CH4-AND-MODEL-UNCERTAINTY",
            "attack_vector": "Rewetted CH4 penalty (-0.12 tCO2e/ha/yr net under IPCC Tables 2.3/2.4/3.3), IPCC Table 2.1 confidence interval, Hooijer applicability, and C-band SAR saturation",
            "status": st5_status,
            "observed_value": {
                "hooijer_applicable": hooijer_ok,
                "hooijer_vs_ipcc_divergence_pct": div_pct,
                "ipcc_table_2_1_co2_95ci_annual_tco2e_yr": ci_annual,
                "rewetted_ch4_penalty_tco2e_ha_yr": float(
                    cfg.get("wrc_parameters", {}).get("ipcc_rewetted_ch4_tco2e_ha_yr", 1.53)
                ),
                "sar_saturation_caveat": "C-band Sentinel-1 VH saturates in closed canopy peat swamp forest (GEE S1_GRD, not RTC)",
            },
            "threshold": {"max_ef_model_divergence_pct": 20.0, "warn_if_ci_lower_bound_le_zero": True},
            "interpretation": (
                f"{model_txt}; {ci_txt}. Rewetted CH4 (1.53 tCO2e/ha/yr, Table 3.3 with 16/12 C->CH4 conversion) slightly "
                "exceeds drained ditch+land CH4 (1.41 tCO2e/ha/yr)."
            ),
        }
    )

    # 6. CCB Community Safeguards: Canal-Blocking Flood Trade-off, PODES Bias & CCB Biodiversity Scope
    podes_fire_v = int(podes_summary.get("villages_with_karhutla_2023_24", 0))
    podes_flood_v = int(podes_summary.get("villages_with_flood_2023_24", 0))
    podes_burn_v = int(podes_summary.get("villages_with_agri_burning", 0))
    podes_total_v = int(podes_summary.get("core_villages_matched", 0))
    st6_status = "FAIL" if (podes_flood_v > 0 and podes_fire_v > 0) else ("WARN" if (podes_flood_v > 0 or podes_burn_v > 0) else "PASS")
    checks.append(
        {
            "check_id": "ST-06-CCB-COMMUNITY-FLOOD-AND-PODES",
            "attack_vector": "Unilateral canal blocking flooding smallholder farms (APL/DMPG), BPS PODES self-reporting bias on agri burning (UU 32/2009), and unaudited CCB Biodiversity",
            "status": st6_status,
            "observed_value": {
                "core_podes_villages_matched": podes_total_v,
                "villages_with_2023_24_floods": podes_flood_v,
                "villages_with_2023_24_karhutla": podes_fire_v,
                "villages_with_agri_burning_r517": podes_burn_v,
                "prims_dmpg_villages_in_aoi": int(aoi_summary.get("dmpg_villages_total", 0)),
                "ccb_biodiversity_hcv_audited": False,
            },
            "threshold": {"require_fpic_paludiculture_and_hcv_audit": True},
            "interpretation": (
                f"Across {podes_total_v} matched core DMPG/PODES villages, 2023-2024 floods occurred in {podes_flood_v} and karhutla in {podes_fire_v} "
                f"(note: r517 agri_burning={podes_burn_v} carries legal under-reporting bias under UU 32/2009). Blocking canals without village FPIC "
                "and paludiculture agreements risks CCB Community harm; CCB Biodiversity (HCV / IUCN Red-List species) is not yet audited beyond JRC TMF habitat proxy."
            ),
        }
    )
    if st6_status != "PASS":
        flags.append(
            "[ST-06-CCB-COMMUNITY-FLOOD-AND-PODES] Conduct village FPIC, wet-season flood modeling, paludiculture benefit-sharing, and formal CCB Biodiversity HCV/Red-List surveys."
        )

    # 7. CMIP6 40-Year Peat-Dome Drying Longevity (Full 2040-2079 Horizon covering 2065 + Ensemble Spread)
    cdd_delta_max = float(climate_summary.get("ssp585_horizon_2040_2079_cdd_delta_days", climate_summary.get("ssp585_cdd_delta_days", 0.0)))
    hd35_delta_max = float(climate_summary.get("ssp585_horizon_2040_2079_hd35_delta_days", climate_summary.get("ssp585_hd35_delta_days", 0.0)))
    st7_status = "FAIL" if (cdd_delta_max >= 8.0 or hd35_delta_max >= 40.0) else ("WARN" if (cdd_delta_max >= 3.0 or hd35_delta_max >= 15.0) else "PASS")
    checks.append(
        {
            "check_id": "ST-06-CMIP6-40YR-PEAT-DRYING",
            "attack_vector": "Full 40-year CMIP6 dry-spell (CDD) and extreme-heat (HD35) intensification across 2040-2059 & 2060-2079 (spanning NPRT horizon 2065)",
            "status": st7_status,
            "observed_value": {
                "ssp585_2040_2059_cdd_delta_days": climate_summary.get("ssp585_2040_2059_cdd_delta_days"),
                "ssp585_2060_2079_cdd_delta_days": climate_summary.get("ssp585_2060_2079_cdd_delta_days"),
                "ssp585_2040_2059_hd35_delta_days": climate_summary.get("ssp585_2040_2059_hd35_delta_days"),
                "ssp585_2060_2079_hd35_delta_days": climate_summary.get("ssp585_2060_2079_hd35_delta_days"),
                "ssp585_2060_2079_hd35_p10_p90_days": climate_summary.get("ssp585_2060_2079_hd35_p10_p90_days"),
                "ssp585_horizon_max_cdd_delta_days": round(cdd_delta_max, 2),
                "ssp585_horizon_max_hd35_delta_days": round(hd35_delta_max, 2),
            },
            "threshold": {"warn_cdd_delta_days": 3.0, "fail_cdd_delta_days": 8.0, "fail_hd35_delta_days": 40.0},
            "interpretation": (
                f"Over the full 40-yr NPRT longevity window (through 2065, spanning 2040-2059 & 2060-2079), World Bank CCKP SSP5-8.5 "
                f"projects up to {cdd_delta_max:+.1f} consecutive dry days and {hd35_delta_max:+.1f} extreme-heat days (>35C). "
                "Static timber canal blocks require adaptive crest maintenance and NPRT v5 longevity buffering."
            ),
        }
    )
    if st7_status != "PASS":
        flags.append(
            f"[ST-06-CMIP6-40YR-PEAT-DRYING] Stress-test canal-block water retention under SSP5-8.5 2040-2079 extreme heat ({hd35_delta_max:+.0f} days >35C) & multi-week dry spells."
        )

    return checks, flags
