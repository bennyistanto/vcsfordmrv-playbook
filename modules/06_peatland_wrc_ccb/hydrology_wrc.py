"""Geophysical, hydrological, carbon-flux screening, and CCB safeguards math for Module 06.

Anchors on Verra VCS Version 5 + VM0007 REDD+ Methodology Framework v1.8 (active since
2024-06-04; https://verra.org/methodologies/vm0007-redd-methodology-framework-redd-mf-v1-8/,
read 2026-12-19) with its peat modules VMD0042 BL-PEAT v1.1 and VMD0046 M-PEAT v1.1 (versions as
listed on that page per the 2026-12-19 audit, SC-16) and VMD0016 X-STR v1.3 (active since 2023-11-27),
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


# SISFO field statuses (staged by `scripts/stage_aoi_data.py`) that disqualify a mapped KSE point from
# rewetting coverage: the field check found no block, or a block that does not hold water.
KSE_FIELD_FAILED_STATUSES = frozenset({"no_block_found", "not_holding_water"})


def sanitize_landcover(lc_gdf: gpd.GeoDataFrame, equal_area_crs: str) -> gpd.GeoDataFrame | None:
    """KLHK land cover reduced to valid ``KELAS_PL`` polygons in ``equal_area_crs`` (None if unusable)."""
    if lc_gdf is None or lc_gdf.empty or "KELAS_PL" not in lc_gdf.columns:
        return None
    g = lc_gdf[["KELAS_PL", "geometry"]].copy()
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    g["geometry"] = g.geometry.apply(lambda x: make_valid(x) if not x.is_valid else x)
    return g.to_crs(equal_area_crs)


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
    landcover_ea: gpd.GeoDataFrame | None = None,
) -> dict[str, Any]:
    """Quantify exact equal-area peat drainage, KSE canal blocks vs SBO boreholes, and GWL reach.

    With ``landcover_ea`` (KLHK land cover with ``KELAS_PL``, already in ``equal_area_crs``), the
    rewetted peat area is also split by land-cover class (``rewetted_ha_by_landcover``), which sets the
    IPCC Table 2.1 baseline mix in :func:`compute_wrc_screening_carbon_budget` (audit M06-06).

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
    rewetted_peat_geom = None
    kse_mapped_in_parcel = 0
    kse_field_failed: int | None = None  # None = no SISFO field-check attributes staged for this AOI
    kse_field_unchecked: int | None = None
    kse_field_good: int | None = None
    planned_kse_in_parcel = 0
    planned_sbo_in_parcel = 0
    rewetted_with_planned_m2: float | None = None

    if infra_gdf is not None and not infra_gdf.empty:
        inf_m = infra_gdf[infra_gdf.geometry.notna() & (~infra_gdf.geometry.is_empty)].to_crs(metric_crs)
        lt = inf_m["layer_type"].astype(str)

        rewet_3r = inf_m[lt == "rewet_infra_3r"]
        cat_3r = rewet_3r["category"].astype(str).str.upper()
        kse_mapped = rewet_3r[cat_3r.str.contains("KSE|SEKAT", regex=True)]
        sbo_pts = rewet_3r[cat_3r.str.contains("SBO|SUMUR", regex=True)]
        # Field-check gate: drop KSE points whose SISFO field check found no block or a leaking block.
        if "field_status" in kse_mapped.columns:
            fs = kse_mapped["field_status"].fillna("").astype(str)
            in_p = kse_mapped.intersects(p_m)
            kse_mapped_in_parcel = int(in_p.sum())
            kse_field_failed = int((in_p & fs.isin(KSE_FIELD_FAILED_STATUSES)).sum())
            kse_field_unchecked = int((in_p & (fs == "unchecked")).sum())
            kse_field_good = int((in_p & (fs == "checked_good")).sum())
            kse_pts = kse_mapped[~fs.isin(KSE_FIELD_FAILED_STATUSES)]
        else:
            kse_pts = kse_mapped
            kse_mapped_in_parcel = int(kse_mapped.intersects(p_m).sum()) if not kse_mapped.empty else 0
        planned_kse = inf_m[lt == "planned_canal_block"]
        planned_sbo = inf_m[lt == "planned_borehole"]
        if not planned_kse.empty:
            planned_kse_in_parcel = int(planned_kse.intersects(p_m).sum())
        if not planned_sbo.empty:
            planned_sbo_in_parcel = int(planned_sbo.intersects(p_m).sum())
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

        # Scenario only: drained peat within reach of working built blocks PLUS all planned blocks.
        if not planned_kse.empty and drained_peat_m2 > 0.0 and drained_peat_geom_ea is not None:
            reach = p_m.buffer(block_radius_m)
            scen = [g for g in list(kse_pts.geometry) + list(planned_kse.geometry) if g.intersects(reach)]
            if scen:
                scen_buf_m = unary_union([g.buffer(block_radius_m) for g in scen])
                scen_buf_ea = gpd.GeoSeries([scen_buf_m], crs=metric_crs).to_crs(equal_area_crs).iloc[0]
                scen_geom = drained_peat_geom_ea.intersection(make_valid(scen_buf_ea))
                rewetted_with_planned_m2 = float(scen_geom.area) if not scen_geom.is_empty else 0.0
            else:
                rewetted_with_planned_m2 = rewetted_peat_m2

        if not sbo_pts.empty:
            sbo_in_parcel = int(sbo_pts.intersects(p_m).sum())
        if not hydro_pts.empty:
            hydro_model_blocks = int(hydro_pts.intersects(p_m).sum())
        if not gwl_pts.empty:
            gwl_in_parcel = int(gwl_pts.intersects(p_m).sum())
            gwl_within_5km = int(gwl_pts.intersects(p_m.buffer(5000.0)).sum())
            nearest_gwl_m = round(float(min(p_m.distance(g) for g in gwl_pts.geometry)), 1)

    rewetted_by_lc: dict[str, float] | None = None
    if landcover_ea is not None and "KELAS_PL" in landcover_ea.columns:
        rewetted_by_lc = {}
        if rewetted_peat_geom is not None and not rewetted_peat_geom.is_empty and rewetted_peat_m2 > 0.0:
            rw = make_valid(rewetted_peat_geom)
            cand = landcover_ea[landcover_ea.intersects(rw)]
            for cls, grp in cand.groupby("KELAS_PL"):
                inter = unary_union([make_valid(g) for g in grp.geometry]).intersection(rw)
                if not inter.is_empty and inter.area > 0.0:
                    rewetted_by_lc[str(cls)] = round(float(inter.area) / 10_000.0, 2)
            mapped = sum(rewetted_by_lc.values())
            gap = rewetted_peat_m2 / 10_000.0 - mapped
            if gap > 0.01:
                rewetted_by_lc["(not mapped)"] = round(gap, 2)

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
        "rewetted_ha_by_landcover": rewetted_by_lc,
        "kse_canal_blocks_count": kse_in_parcel,
        "kse_within_radius_count": kse_within_radius,
        "sbo_boreholes_count": sbo_in_parcel,
        "hydro_model_blocks_count": hydro_model_blocks,
        "kse_covered_drained_share_pct": kse_covered_drained_peat_pct,
        "unblocked_drained_share_pct": unblocked_drained_peat_pct,
        "gwl_stations_in_parcel": gwl_in_parcel,
        "gwl_stations_within_5km": gwl_within_5km,
        "nearest_gwl_station_m": nearest_gwl_m,
        "kse_mapped_count": kse_mapped_in_parcel,
        "kse_field_failed_count": kse_field_failed,
        "kse_field_unchecked_count": kse_field_unchecked,
        "kse_field_checked_good_count": kse_field_good,
        "planned_canal_blocks_count": planned_kse_in_parcel,
        "planned_boreholes_count": planned_sbo_in_parcel,
        "rewetted_with_planned_scenario_ha": (
            round(rewetted_with_planned_m2 / 10_000.0, 2) if rewetted_with_planned_m2 is not None else None
        ),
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

# KLHK 2024 land-cover class (KELAS_PL) -> IPCC Table 2.1 drained-soil class (audit M06-06). Playbook mapping:
# - Secondary/primary forest, shrub and bare land on drained peat -> "Forest Land and cleared Forest Land (shrubland)".
# - Dryland farming, mixed farming-shrub and rice fields -> cropland (Table 2.1 rice entry not separated here).
# - Hutan Tanaman (industrial plantation forest) -> acacia short rotation, the usual HTI species on peat (assumption).
# - Perkebunan (estate crops) -> oil palm, the lowest plantation EF loaded (11), so the conservative choice when the
#   crop is not mapped.
# - None: water, undrained swamp, settlement, fish ponds, mining, ports. These get no drained-soil emission and so
#   no avoided emission (conservative). Classes not listed fall back to the configured baseline class.
KLHK_TO_IPCC_T2_1: dict[str, str | None] = {
    "Hutan Rawa Primer": "shrubland",
    "Hutan Rawa Sekunder": "shrubland",
    "Hutan Lahan Kering Primer": "shrubland",
    "Hutan Lahan Kering Sekunder": "shrubland",
    "Semak/Belukar Rawa": "shrubland",
    "Semak/Belukar": "shrubland",
    "Tanah Terbuka": "shrubland",
    "Pertanian Lahan Kering": "cropland",
    "Pertanian Lahan Kering Bercampur dgn Semak": "cropland",
    "Sawah": "cropland",
    "Hutan Tanaman": "acacia_plantation",
    "Perkebunan": "oil_palm_plantation",
    "Tubuh Air": None,
    "rawa": None,
    "Rawa": None,
    "Permukiman": None,
    "Tambak": None,
    "Pertambangan": None,
    "Bandara/Pelabuhan": None,
    "Transmigrasi": None,
}
NO_IPCC_CLASS = "no_drained_soil_class"
HOOIJER_MIN_FITTED_WTD_M = 0.30
C_TO_CO2 = 44.0 / 12.0


# Forest classes in KLHK land cover: rewetting under forest is not stand-alone RWE on non-forest land.
KLHK_FOREST_CLASSES = {"Hutan Rawa Primer", "Hutan Rawa Sekunder", "Hutan Lahan Kering Primer", "Hutan Lahan Kering Sekunder", "Hutan Tanaman"}
KLHK_ACTIVE_LAND_USE_CLASSES = {
    "Pertanian Lahan Kering", "Pertanian Lahan Kering Bercampur dgn Semak", "Sawah", "Perkebunan", "Hutan Tanaman", "Tambak",
}


def screen_vm0007_v1_8_rwe_applicability(rewetted_ha_by_landcover: dict[str, float] | None) -> dict[str, Any]:
    """GIS pre-screen of VM0007 v1.8 Sect. 4.3 conditions for stand-alone RWE (rewetting of drained peatland).

    Condition wording is as read from the v1.8 PDF in the 2026-12-19 audit (temp/audit/standards-currency-auditor.md,
    SC-16); verra.org could not be reached again to re-check it. The audit recorded:
    - Sect. 4.3.2(14) and Table 2: stand-alone RWE on NON-FOREST drained peatland remains applicable.
    - Sect. 4.3.2(13): land-use conditions that avoid leakage (for example abandonment for 2+ years, or a land use
      that cannot be displaced).
    - Sect. 4.3.1 exclusions include burning of organic soil and nitrogen fertiliser use.
    Land cover can show where these need evidence; it cannot show abandonment, burning practice or fertiliser use.
    """
    if not rewetted_ha_by_landcover:
        return {"evaluated": False, "reason": "No land cover on the rewetted peat."}
    total = sum(float(v) for v in rewetted_ha_by_landcover.values())
    if total <= 0:
        return {"evaluated": False, "reason": "No rewetted peat area."}
    forest = sum(float(v) for k, v in rewetted_ha_by_landcover.items() if k in KLHK_FOREST_CLASSES)
    active = sum(float(v) for k, v in rewetted_ha_by_landcover.items() if k in KLHK_ACTIVE_LAND_USE_CLASSES)
    return {
        "evaluated": True,
        "source": "VM0007 v1.8 Sect. 4.3 as read in the 2026-12-19 audit (SC-16); not re-checked against verra.org",
        "rewetted_ha": round(total, 2),
        "forest_cover_pct": round(100.0 * forest / total, 1),
        "active_land_use_pct": round(100.0 * active / total, 1),
        "conditions": [
            {
                "ref": "Sect. 4.3.2(14), Table 2",
                "condition": "Stand-alone RWE applies to non-forest drained peatland",
                "gis_screen": f"{100.0 * forest / total:.1f}% of the rewetted peat is mapped forest (KLHK 2024), which needs a REDD+ or combined category instead",
                "status": "needs_evidence" if forest > 0 else "consistent_with_map",
            },
            {
                "ref": "Sect. 4.3.2(13)",
                "condition": "Land use must not be displaced (e.g. abandoned 2+ years, or a non-displaceable use)",
                "gis_screen": f"{100.0 * active / total:.1f}% is mapped as active farming, estate crops, plantation forest or ponds in 2024; abandonment or non-displacement must be shown",
                "status": "needs_evidence" if active > 0 else "consistent_with_map",
            },
            {
                "ref": "Sect. 4.3.1",
                "condition": "Exclusions include burning of organic soil and nitrogen fertiliser use",
                "gis_screen": "Not observable from land cover; burn-scar history is reported separately (ST-06-EL-NINO-PEAT-FIRE-REVERSAL)",
                "status": "not_screened",
            },
        ],
    }


def compute_wrc_screening_carbon_budget(
    *,
    drained_peat_ha: float,
    rewetted_screened_ha: float,
    wrc_params: dict[str, Any],
    rewetted_ha_by_landcover: dict[str, float] | None = None,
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

    Baseline class (audit M06-06): with ``rewetted_ha_by_landcover`` (KLHK class -> ha of rewetted peat), the
    per-ha rates are area-weighted over the IPCC classes of :data:`KLHK_TO_IPCC_T2_1`; water, swamp, settlement
    and similar classes contribute zero, and unlisted or unmapped land uses the configured class. Without it,
    the configured ``baseline_land_use_class`` applies to the whole area, as before.
    Land-surface CH4 applies to the non-ditch share, (1 - Frac_ditch), per IPCC (2014) Eq. 2.6.
    """
    gwp_ch4 = float(wrc_params.get("gwp100_ch4", 28.0))
    slope = float(wrc_params.get("hooijer_co2_slope_tco2_per_ha_yr_per_m", 91.0))
    primary_class = str(wrc_params.get("baseline_land_use_class", "shrubland"))
    if primary_class not in IPCC_T2_1_TROPICAL_CO2_C:
        raise ValueError(f"Unknown baseline_land_use_class '{primary_class}'; expected one of {sorted(IPCC_T2_1_TROPICAL_CO2_C)}.")
    baseline_wtd_m = float(wrc_params.get("hooijer_assumed_baseline_wtd_m", 0.33))
    ipcc_rewet_co2 = float(wrc_params.get("ipcc_rewetted_co2_tco2_ha_yr", 0.0))
    ipcc_ditch_ch4 = float(wrc_params.get("ipcc_drained_ch4_ditch_tco2e_ha_yr", 1.27))
    frac_ditch = float(wrc_params.get("ipcc_frac_ditch", 0.02))  # Table 2.4 tropical Frac_ditch (indicative)
    ipcc_land_ch4 = float(wrc_params.get("ipcc_drained_ch4_land_tco2e_ha_yr", 0.14)) * (1.0 - frac_ditch)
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

    # Baseline class mix: area shares of IPCC classes on the rewetted peat (or the configured class alone).
    mix_ha: dict[str, float] = {}
    klhk_unlisted: list[str] = []
    if rewetted_ha_by_landcover:
        for klhk_cls, ha in rewetted_ha_by_landcover.items():
            if klhk_cls in KLHK_TO_IPCC_T2_1:
                key = KLHK_TO_IPCC_T2_1[klhk_cls] or NO_IPCC_CLASS
            else:
                key = primary_class
                if klhk_cls != "(not mapped)":
                    klhk_unlisted.append(klhk_cls)
            mix_ha[key] = mix_ha.get(key, 0.0) + float(ha)
    mix_total = sum(mix_ha.values())
    mapped_mix = mix_total > 0.0
    shares = {k: v / mix_total for k, v in mix_ha.items()} if mapped_mix else {primary_class: 1.0}
    zero_rates = {"drained_co2_tco2_ha_yr": 0.0, "baseline_emission_tco2e_ha_yr": 0.0, "project_emission_tco2e_ha_yr": 0.0, "avoided_tco2e_ha_yr": 0.0}

    def _mix(rates_by_class: dict[str, dict[str, float]], key: str, clip0: bool = False) -> float:
        tot = 0.0
        for k, sh in shares.items():
            r = zero_rates if k == NO_IPCC_CLASS else rates_by_class[k]
            v = r[key]
            tot += sh * (max(0.0, v) if clip0 else v)
        return tot

    if mapped_mix:
        dominant_class = max((k for k in shares if k != NO_IPCC_CLASS), key=lambda k: shares[k], default=primary_class)
    else:
        dominant_class = primary_class
    primary = {k: _mix(class_rates, k) for k in zero_rates}
    primary_net = _mix(class_rates, "avoided_tco2e_ha_yr", clip0=True)
    ipcc_annual_primary = rewetted_screened_ha * primary_net

    # 95% CI on the CO2 term of classes with a loaded Table 2.1 CI, other terms and classes held at central values.
    ci_classes = [k for k in shares if k != NO_IPCC_CLASS and IPCC_T2_1_TROPICAL_CO2_C[k][1] is not None]
    if ci_classes:
        def _ci_rate(idx: int) -> float:
            rates = dict(class_rates)
            for k in ci_classes:
                rates[k] = _class_rates(float(IPCC_T2_1_TROPICAL_CO2_C[k][idx]))
            return _mix(rates, "avoided_tco2e_ha_yr")

        rate_lo, rate_hi = _ci_rate(1), _ci_rate(2)
        ci_lo_c = ", ".join(f"{k} {IPCC_T2_1_TROPICAL_CO2_C[k][1]}" for k in ci_classes)
        ci_hi_c = ", ".join(f"{k} {IPCC_T2_1_TROPICAL_CO2_C[k][2]}" for k in ci_classes)
        ci_rate = [round(rate_lo, 2), round(rate_hi, 2)]
        ci_annual = [round(rewetted_screened_ha * rate_lo, 1), round(rewetted_screened_ha * rate_hi, 1)]
        ci_note = (
            f"IPCC Table 2.1 95% CI for the CO2 EF of {', '.join(ci_classes)} (low {ci_lo_c}; high {ci_hi_c} t CO2-C/ha/yr) "
            "applied to that CO2 term only; DOC, CH4 and other classes held at central values. This is not a full "
            "uncertainty propagation. A negative lower "
            "bound means rewetting could avoid nothing or add emissions at the low end of the CI."
        )
    else:
        ci_rate, ci_annual = None, None
        ci_note = f"No IPCC 95% CI was loaded for the baseline classes {sorted(shares)}; no interval is reported."

    # Hooijer (2010) screening, only inside its fitted domain. Effective lift cannot take the water table
    # above the 0.3 m fitting floor, so avoided CO2 <= slope * (baseline WTD - 0.3) <= baseline Hooijer emission.
    hooijer_domain_share = sum(sh for k, sh in shares.items() if k in HOOIJER_FITTED_DOMAIN_CLASSES)
    # Hooijer is applied only to the rewetted hectares whose class lies in its fitted domain.
    hooijer_ha = rewetted_screened_ha * hooijer_domain_share
    ipcc_annual_in_domain = rewetted_screened_ha * sum(
        sh * max(0.0, class_rates[k]["avoided_tco2e_ha_yr"]) for k, sh in shares.items() if k in HOOIJER_FITTED_DOMAIN_CLASSES
    )
    hooijer_applicable = dominant_class in HOOIJER_FITTED_DOMAIN_CLASSES and baseline_wtd_m > HOOIJER_MIN_FITTED_WTD_M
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
            "applied_to_ha": round(hooijer_ha, 2) if hooijer_applicable else None,
            "annual_tco2e_yr": round(hooijer_ha * net_ha_yr, 1) if hooijer_applicable else None,
            "unbounded_extrapolation_not_used_tco2_per_ha_yr": round(slope * delta_wtd_m, 2),
        }
    hooijer_mid = hooijer_scenarios["lift_35cm"]
    model_divergence_pct = (
        round(100.0 * abs(hooijer_mid["annual_tco2e_yr"] - ipcc_annual_in_domain) / ipcc_annual_in_domain, 1)
        if (hooijer_applicable and ipcc_annual_in_domain > 0)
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
        "baseline_land_use_class": dominant_class,
        "baseline_land_use_class_source": (
            "KLHK 2024 land cover on the rewetted peat (area-weighted IPCC Table 2.1 mix; dominant class shown)"
            if mapped_mix
            else "assumption in project config (no land cover on the rewetted area)"
        ),
        "baseline_class_mix_pct": {k: round(100.0 * v, 1) for k, v in sorted(shares.items(), key=lambda kv: -kv[1])},
        "baseline_class_mix_ha": {k: round(v, 2) for k, v in mix_ha.items()} if mapped_mix else None,
        "rewetted_ha_by_klhk_landcover": rewetted_ha_by_landcover,
        "klhk_classes_without_mapping": sorted(klhk_unlisted),
        "configured_fallback_class": primary_class,
        "hooijer_domain": {
            "applicable": hooijer_applicable,
            "rewetted_share_in_fitted_domain_pct": round(100.0 * hooijer_domain_share, 1),
            "fitted_domain": "agricultural land on peat (incl. oil palm), average water depth > 0.3 m; n = 8, R2 = 0.71 (Hooijer et al. 2010, Fig. 4)",
            "assumed_baseline_wtd_m": baseline_wtd_m,
            "reason": (
                f"dominant baseline land use is inside the fitted domain ({100.0 * hooijer_domain_share:.0f}% of the rewetted area, the "
                f"only part Hooijer is applied to); the assumed baseline water table ({baseline_wtd_m} m) is Hooijer Table 1's "
                "shrubland value and was not re-chosen for cropland or plantation, so the lift left inside the fitted domain is small"
                if hooijer_applicable
                else f"dominant baseline land use '{dominant_class}' is outside the agricultural sites the slope was fitted on; Hooijer not applied"
            ),
        },
        "hooijer_scenarios": hooijer_scenarios,
        "ipcc_tier1_screening": {
            "primary_land_cover_class": (
                "Area-weighted mix: " + ", ".join(
                    f"{k} {100.0 * v:.0f}%" for k, v in sorted(shares.items(), key=lambda kv: -kv[1])
                )
                if mapped_mix
                else IPCC_CLASS_LABELS[primary_class]
            ),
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
                "measured rewetted rate. CH4 terms use the forest/shrubland Table 2.3 value for every class, applied to the "
                f"non-ditch share (1 - Frac_ditch = {1.0 - frac_ditch:.2f}). Table 2.5 N2O omitted conservatively."
            ),
        },
        "hooijer_vs_ipcc_divergence_pct": model_divergence_pct,
        "hooijer_vs_ipcc_compared_on": "rewetted hectares in the Hooijer fitted domain (cropland and plantation classes)",
        "ipcc_annual_in_hooijer_domain_tco2e_yr": round(ipcc_annual_in_domain, 1),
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
    """Build the 7 stress tests (`ST-06-*`) for WRC + CCB."""
    st_cfg = cfg.get("stress_test", {})
    max_unblocked_pct = float(st_cfg.get("max_unblocked_canal_share_pct", 50.0))
    min_gwl_per_10k = float(st_cfg.get("min_gwl_stations_per_10k_ha", 1.0))
    # Playbook rule (not a Verra threshold): share of mapped KSE blocks that SISFO field checks found
    # missing or not holding water, above which the coverage check fails.
    max_kse_failed_pct = float(st_cfg.get("max_kse_field_failed_share_pct", 10.0))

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
                "with a station label only: it carries no water-table readings. Until continuous "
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
    kse_mapped = int(aoi_summary.get("kse_mapped_total", total_kse) or 0)
    kse_failed = int(aoi_summary.get("kse_field_failed_total", 0) or 0)
    kse_unchecked = int(aoi_summary.get("kse_field_unchecked_total", 0) or 0)
    kse_failed_pct = round(100.0 * kse_failed / kse_mapped, 1) if kse_mapped else 0.0
    planned_kse = aoi_summary.get("planned_canal_blocks_total")
    st3_status = "FAIL" if len(high_unblocked) >= 2 else ("WARN" if high_unblocked else "PASS")
    if kse_failed_pct > max_kse_failed_pct:
        st3_status = "FAIL"
    elif (kse_failed or kse_unchecked) and st3_status == "PASS":
        st3_status = "WARN"
    field_txt = (
        f" Field checks (PRIMS SISFO): {kse_failed} of {kse_mapped} mapped KSE blocks ({kse_failed_pct:.1f}%) were found missing "
        f"or not holding water and are excluded from coverage; {kse_unchecked} were never field-checked."
        if kse_mapped and aoi_summary.get("kse_field_failed_total") is not None
        else ""
    )
    planned_txt = (
        f" A further {int(planned_kse):,} planned blocks (BRGM plan) are a scenario only, not rewetting evidence."
        if planned_kse
        else ""
    )
    checks.append(
        {
            "check_id": "ST-06-CANAL-BLOCK-COVERAGE-GAP",
            "attack_vector": "Counting fire-suppression boreholes (R1.1 SBO), planned blocks, or mapped KSE blocks that field checks found missing or leaking as rewetting structures while drained peat canal corridors remain unblocked",
            "status": st3_status,
            "observed_value": {
                "aoi_kse_canal_blocks": total_kse,
                "aoi_sbo_boreholes_excluded_from_rewetting": total_sbo,
                "aoi_unblocked_drained_peat_pct": aoi_summary.get("unblocked_drained_share_pct", 0.0),
                "parcels_exceeding_unblocked_threshold": high_unblocked,
                "aoi_kse_mapped": kse_mapped,
                "aoi_kse_field_failed_excluded": kse_failed,
                "aoi_kse_field_failed_pct": kse_failed_pct,
                "aoi_kse_field_unchecked": kse_unchecked,
                "aoi_planned_canal_blocks_scenario_only": planned_kse,
            },
            "threshold": {
                "max_unblocked_drained_share_pct": max_unblocked_pct,
                "max_kse_field_failed_share_pct": max_kse_failed_pct,
            },
            "interpretation": (
                f"Of {total_kse + total_sbo} PRIMS 3R assets counted (after field checks), {total_sbo} ({round(100.0 * total_sbo / max(total_kse + total_sbo, 1), 1)}%) "
                f"are R1.1 SBO fire boreholes, not canal blocks. Only {total_kse} are R1.2 KSE canal blocks, leaving "
                f"{aoi_summary.get('unblocked_drained_share_pct', 0.0):.1f}% of AOI drained peat unblocked and "
                f"{len(high_unblocked)} stratum/strata ({', '.join(high_unblocked) or 'none'}) >{max_unblocked_pct:.0f}% unblocked."
                + field_txt
                + planned_txt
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
    payback_txt = f"~{payback_ipcc:.1f} yr" if payback_ipcc is not None else "an undefined number of years (net rate is zero)"
    if payback_ipcc_ci:
        payback_txt += f" (fuel-consumption 95% CI: {payback_ipcc_ci[0]:.1f}-{payback_ipcc_ci[1]:.1f} yr)"
    fire_txt = f"~{fire_tco2e_ha:,.0f} tCO2e/ha" if fire_tco2e_ha is not None else "an unquantified emission"
    if fire_ci:
        fire_txt += f" (95% CI {fire_ci[0]:,.0f}-{fire_ci[1]:,.0f})"
    hooijer_txt = (
        f"; with the Hooijer slope and a +0.35 m lift, capped at its fitted water-table range, ~{payback_hooijer:.1f} yr"
        if payback_hooijer is not None
        else "; Hooijer not applied (baseline class outside its fitted domain)"
    )
    checks.append(
        {
            "check_id": "ST-06-EL-NINO-PEAT-FIRE-REVERSAL",
            "attack_vector": "Peat fire in El Nino years: emissions of one fire compared with yearly avoided emissions, and VCS v5 avoidable-reversal liability",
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
                f"Table 2.6, with Table 2.7 emission factors) releases {fire_txt}, equal to {payback_txt} of IPCC Tier 1 avoided "
                f"emissions for the assumed baseline class{hooijer_txt}. {len(burn_scars_parcels)} synthetic stratum/strata carry >=5% "
                f"mapped 2015-2019 burn scars; the AOI MODIS maximum in El Nino years was {peak_fire_ha:.0f} ha. "
                "Because Indonesian peat fires are mostly anthropogenic ignitions amplified by drought, reversals risk an avoidable "
                "classification (proponent liability) under NPRT v5."
            ),
        }
    )
    flags.append(
        "[ST-06-EL-NINO-PEAT-FIRE-REVERSAL] Check the ignition (avoidable vs. unavoidable NPRT v5 liability) and maintain elevated fire-patrol & buffer reserves."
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
        f"Hooijer (+0.35 m lift, capped at its fitted water-table range) and IPCC Tier 1 differ by {float(div_pct):.1f}%"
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
                f"Across {podes_total_v} PODES 2024 villages in the AOI, 2023-2024 floods occurred in {podes_flood_v} and karhutla in {podes_fire_v} "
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
