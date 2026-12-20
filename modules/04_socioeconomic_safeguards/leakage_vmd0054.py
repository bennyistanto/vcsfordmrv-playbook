"""Module 04 Core Engine: VMD0054 Foregone-Production Screening, Surrounding-Frontier Belts, MAUP & Safeguards.

NOTE (Verra VCS v5 / VMD0054 / Safeguards Honesty):
- All Module 04 outputs carry ``compliance_level = "forensic_signal"``.
- Under Verra **VMD0054** (v1.0 *Module for Estimating Leakage from ARR Activities*,
  scheduled inactivation Feb 1, 2027; v1.1 *Estimating Leakage from the Displacement of
  Agricultural Activities*), official leakage deductions quantify **both activity-shifting
  and market leakage** from ground-surveyed **foregone production** ($FP_{j,t}$) of
  displaced agriculture, grazing, and fuelwood inside the project area, NOT from fixed
  GIS concentric buffer radii.
- The concentric `2 / 5 / 10 km` surrounding-frontier buffers computed here serve as a
  **spatial forensic proxy** of surrounding demographic/accessibility/receiving-ecosystem
  pressure (and a forward readiness hook for v2 **VMD0055** REDD+ leakage belts).
- Under **VCS v5 Safeguards** (Right-to-Operate / IPLC FPIC) and **AFOLU NPRT External
  Risk** (NPRT Procedure v5.0, 2025-12-16, scored in Verra's Project Hub; category
  maximum External 20, minimum overall rating 12, overall rating above 60 fails), absence of mapped GIS overlaps NEVER proves clear BPN cadastral title,
  absence of customary (``adat`` / BRWA) land claims, or FPIC.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box
from shapely.ops import unary_union

from adapters.base import (
    SocioSafeguardsAdapter,
    compute_leakage_pressure_index,
    dissolved_overlap_pct,
    extract_homogeneous_geometries,
    sanitize_geometries,
    zonal_population_stats,
)
from adapters.indonesia.adapter import (
    KLHK_ANTHROPOGENIC_CODES,
    KLHK_LIVELIHOOD_DISPLACEMENT_CODES,
    KLHK_NATURAL_FOREST_CODES,
    STATUTORY_PROTECTED_KH_CODES,
    extract_klhk_landcover_codes,
)


def _normalize_admin_name(val: Any) -> str:
    """Collapse repeated whitespace in Indonesian BIG administrative names."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "UNKNOWN"
    return re.sub(r"\s+", " ", str(val)).strip() or "UNKNOWN"


def _deduplicated_line_density_km_per_km2(
    belt_geom_metric: Any,
    belt_area_km2: float,
    lines_gdf_metric: gpd.GeoDataFrame | None,
) -> float:
    """Compute deduplicated network length density (km / km^2) clipped to a projected polygon."""
    if belt_area_km2 <= 0.0 or lines_gdf_metric is None or lines_gdf_metric.empty:
        return 0.0
    hits = lines_gdf_metric[lines_gdf_metric.intersects(belt_geom_metric)]
    if hits.empty:
        return 0.0
    clipped = hits.geometry.intersection(belt_geom_metric)
    clipped = clipped[~clipped.is_empty]
    if clipped.empty:
        return 0.0
    # unary_union deduplicates overlapping OSM/PRIMS linear segments before computing total length
    merged = unary_union(clipped.values)
    return round((float(merged.length) / 1000.0) / belt_area_km2, 4)


def _common_layer_extent_metric(
    coverage_extent_gdf: gpd.GeoDataFrame | None,
    layer_gdfs: list[gpd.GeoDataFrame | None],
    metric_crs: str,
) -> Any | None:
    """Intersect explicit coverage extent with positive-area bounding boxes of full-coverage layers."""
    boxes_m: list[Any] = []
    if coverage_extent_gdf is not None and not coverage_extent_gdf.empty:
        ext_m = sanitize_geometries(coverage_extent_gdf).to_crs(metric_crs)
        ext_u = unary_union(ext_m.geometry.values)
        if ext_u.area > 0.0:
            boxes_m.append(ext_u)
    for gdf in layer_gdfs:
        if gdf is not None and not gdf.empty:
            g_m = sanitize_geometries(gdf).to_crs(metric_crs)
            minx, miny, maxx, maxy = g_m.total_bounds
            if (maxx - minx) > 0.0 and (maxy - miny) > 0.0:
                boxes_m.append(box(minx, miny, maxx, maxy))
    if not boxes_m:
        return None
    common = boxes_m[0]
    for b in boxes_m[1:]:
        inter = common.intersection(b)
        if not inter.is_empty and inter.area > 0.0:
            common = inter
    return common if not common.is_empty and common.area > 0.0 else None


def evaluate_leakage_belt_sensitivity(
    project_parcels_gdf: gpd.GeoDataFrame,
    *,
    radii_m: list[float] | tuple[float, ...] = (2000.0, 5000.0, 10000.0),
    nominal_radius_m: float = 5000.0,
    coverage_extent_gdf: gpd.GeoDataFrame | None = None,
    kawasan_hutan_gdf: gpd.GeoDataFrame | None = None,
    prims_socio_gdf: gpd.GeoDataFrame | None = None,
    klhk_landcover_gdf: gpd.GeoDataFrame | None = None,
    peatland_union_gdf: gpd.GeoDataFrame | None = None,
    osm_network_gdf: gpd.GeoDataFrame | None = None,
    worldpop_raster_path: Path | None = None,
    equal_area_crs: str = "EPSG:6933",
    metric_crs: str = "EPSG:32748",
) -> dict[str, Any]:
    """Evaluate surrounding-frontier spatial forensic sensitivity across multiple external buffer radii.

    NOTE: Official VMD0054 quantifies ARR leakage from foregone production inside the project
    area; these concentric external rings (`2 / 5 / 10 km`) serve as a surrounding-frontier
    forensic proxy (and v2 VMD0055 REDD+ leakage-belt readiness hook), including receiving
    natural/secondary forest and peatland carbon stocks.

    Each concentric external ring excludes the project footprint and is clipped to the common
    spatial extent of supplied layers so exterior unmapped areas never distort denominators.
    """
    parcels = sanitize_geometries(project_parcels_gdf).to_crs("EPSG:4326")
    if parcels.empty:
        raise ValueError("project_parcels_gdf cannot be empty.")

    radii_set = {float(r) for r in radii_m if float(r) > 0.0}
    if nominal_radius_m > 0.0:
        radii_set.add(float(nominal_radius_m))
    radii_sorted = sorted(radii_set)
    if not radii_sorted:
        raise ValueError("radii_m must contain at least one positive radius in meters.")

    parcels_m = parcels.to_crs(metric_crs)
    project_union_m = unary_union(parcels_m.geometry.values)

    # Intersect explicit coverage extent with full-partition layers (never sparse feature layers)
    extent_union_m = _common_layer_extent_metric(
        coverage_extent_gdf,
        [kawasan_hutan_gdf],
        metric_crs,
    )

    # Pre-project overlays once with homogeneous geometry dimension extraction
    kh_prot_ea = None
    if kawasan_hutan_gdf is not None and not kawasan_hutan_gdf.empty:
        kh = extract_homogeneous_geometries(sanitize_geometries(kawasan_hutan_gdf).to_crs(equal_area_crs), "polygon")
        if kh is not None and not kh.empty:
            if "is_statutory_protected" in kh.columns:
                kh_prot_ea = kh[kh["is_statutory_protected"].fillna(False).astype(bool)]
            elif "kh_code" in kh.columns:
                kh_prot_ea = kh[kh["kh_code"].isin(STATUTORY_PROTECTED_KH_CODES)]

    conc_ea = None
    canals_m = None
    if prims_socio_gdf is not None and not prims_socio_gdf.empty and "layer_type" in prims_socio_gdf.columns:
        ps = sanitize_geometries(prims_socio_gdf)
        conc = ps[ps["layer_type"] == "concession"]
        if not conc.empty:
            conc_ea = extract_homogeneous_geometries(conc.to_crs(equal_area_crs), "polygon")
        canals = ps[ps["layer_type"] == "canal_network"]
        if not canals.empty:
            canals_m = extract_homogeneous_geometries(canals.to_crs(metric_crs), "line")

    peat_ea = None
    if peatland_union_gdf is not None and not peatland_union_gdf.empty:
        peat_ea = extract_homogeneous_geometries(sanitize_geometries(peatland_union_gdf).to_crs(equal_area_crs), "polygon")

    klhk_anthro_ea = None
    klhk_live_ea = None
    klhk_nat_forest_ea = None
    if klhk_landcover_gdf is not None and not klhk_landcover_gdf.empty:
        lc = extract_homogeneous_geometries(sanitize_geometries(klhk_landcover_gdf).to_crs(equal_area_crs), "polygon")
        if lc is not None and not lc.empty:
            nums = extract_klhk_landcover_codes(lc)
            klhk_anthro_ea = lc[nums.isin(KLHK_ANTHROPOGENIC_CODES.keys())]
            klhk_live_ea = lc[nums.isin(KLHK_LIVELIHOOD_DISPLACEMENT_CODES)]
            klhk_nat_forest_ea = lc[nums.isin(KLHK_NATURAL_FOREST_CODES)]

    roads_m = None
    water_m = None
    if osm_network_gdf is not None and not osm_network_gdf.empty and "network_type" in osm_network_gdf.columns:
        osm_m = sanitize_geometries(osm_network_gdf).to_crs(metric_crs)
        roads_m = extract_homogeneous_geometries(osm_m[osm_m["network_type"] == "road"], "line")
        water_m = extract_homogeneous_geometries(osm_m[osm_m["network_type"] == "waterway"], "line")
    if canals_m is not None and not canals_m.empty:
        water_m = (
            gpd.GeoDataFrame(
                pd.concat([water_m[["geometry"]], canals_m[["geometry"]]], ignore_index=True),
                crs=metric_crs,
            )
            if water_m is not None
            else canals_m[["geometry"]].copy()
        )

    belt_rows: list[dict[str, Any]] = []
    for radius in radii_sorted:
        ring_m = project_union_m.buffer(radius).difference(project_union_m)
        unclipped_area_m2 = float(ring_m.area)
        if extent_union_m is not None:
            ring_m = ring_m.intersection(extent_union_m)
        clipped_frac = float(ring_m.area) / unclipped_area_m2 if unclipped_area_m2 > 0 else 0.0

        ring_gdf_wgs = gpd.GeoDataFrame({"radius_m": [radius]}, geometry=[ring_m], crs=metric_crs).to_crs("EPSG:4326")
        ring_ea = ring_gdf_wgs.to_crs(equal_area_crs).geometry.iloc[0]
        belt_area_ha = float(ring_ea.area) / 10_000.0
        belt_area_km2 = belt_area_ha / 100.0

        pop_stat = zonal_population_stats(ring_gdf_wgs, worldpop_raster_path, equal_area_crs=equal_area_crs)[0]
        pop_dens = float(pop_stat["population_density_km2"])
        pop_est = float(pop_stat["estimated_population"])

        anthro_pct = dissolved_overlap_pct(ring_ea, klhk_anthro_ea)
        live_pct = dissolved_overlap_pct(ring_ea, klhk_live_ea)
        nat_forest_pct = dissolved_overlap_pct(ring_ea, klhk_nat_forest_ea)
        peat_pct = dissolved_overlap_pct(ring_ea, peat_ea) if peat_ea is not None else None
        prot_pct = dissolved_overlap_pct(ring_ea, kh_prot_ea)
        conc_pct = dissolved_overlap_pct(ring_ea, conc_ea)
        road_dens = _deduplicated_line_density_km_per_km2(ring_m, belt_area_km2, roads_m)
        water_dens = _deduplicated_line_density_km_per_km2(ring_m, belt_area_km2, water_m)

        # Crofton / Poisson-line-process mean-distance proxy: E[d] ~ 1 / (2 * density_km_per_km2) in meters
        eff_road_dist_m = min(25_000.0, 500.0 / road_dens) if road_dens > 0.0 else 25_000.0
        eff_water_dist_m = min(25_000.0, 500.0 / water_dens) if water_dens > 0.0 else 25_000.0
        belt_lpi = compute_leakage_pressure_index(
            dist_to_road_m=eff_road_dist_m,
            dist_to_river_or_canal_m=eff_water_dist_m,
            population_density_km2=pop_dens,
            ag_frontier_pct=anthro_pct,
        )

        belt_rows.append(
            {
                "radius_m": int(round(radius)),
                "is_nominal": bool(np.isclose(radius, nominal_radius_m)),
                "belt_area_ha": round(belt_area_ha, 2),
                "within_data_extent_pct": round(100.0 * clipped_frac, 2),
                "population_density_km2": round(pop_dens, 2),
                "estimated_population_exposed": round(pop_est, 1),
                "anthropogenic_frontier_pct": anthro_pct,
                "anthropogenic_frontier_ha": round(belt_area_ha * anthro_pct / 100.0, 2),
                "ag_plantation_livelihood_pct": live_pct,
                "receiving_natural_forest_pct": nat_forest_pct,
                "receiving_natural_forest_ha": round(belt_area_ha * nat_forest_pct / 100.0, 2),
                "receiving_peatland_pct": peat_pct,
                "protected_area_share_pct": prot_pct,
                "concession_share_pct": conc_pct,
                "road_density_km_per_km2": road_dens,
                "waterway_canal_density_km_per_km2": water_dens,
                "belt_leakage_pressure_index": belt_lpi,
            }
        )

    def _rel_spread_pct(vals: list[float]) -> float:
        if not vals:
            return 0.0
        mean_v = float(np.mean(vals))
        if mean_v <= 1e-9:
            return 0.0
        return round(100.0 * (float(np.max(vals)) - float(np.min(vals))) / mean_v, 2)

    pop_spread_pct = _rel_spread_pct([r["population_density_km2"] for r in belt_rows])
    anthro_spread_pct = _rel_spread_pct([r["anthropogenic_frontier_pct"] for r in belt_rows])
    lpi_spread_pct = _rel_spread_pct([r["belt_leakage_pressure_index"] for r in belt_rows])
    nominal_row = next(r for r in belt_rows if r["is_nominal"])

    return {
        "methodology_framing": (
            "Surrounding-frontier spatial forensic proxy (and v2 VMD0055 REDD+ leakage-belt hook); "
            "does NOT replace VMD0054 foregone-production household surveys inside the project area."
        ),
        "distance_proxy_note": (
            "Belt road/waterway distances use the Crofton/Poisson-line-process mean-distance proxy "
            "(500 m / density_km_per_km2, capped at 25 km)."
        ),
        "nominal_radius_m": int(round(nominal_radius_m)),
        "nominal_belt": nominal_row,
        "by_radius": belt_rows,
        "sensitivity_spread_pct": {
            "population_density_rel_spread_pct": pop_spread_pct,
            "anthropogenic_frontier_rel_spread_pct": anthro_spread_pct,
            "leakage_pressure_rel_spread_pct": lpi_spread_pct,
            "max_metric_rel_spread_pct": round(max(pop_spread_pct, anthro_spread_pct, lpi_spread_pct), 2),
        },
    }


def run_maup_aggregation_audit(
    parcel_diag_df: pd.DataFrame,
    parcel_gdf: gpd.GeoDataFrame,
    admin_boundaries_gdf: gpd.GeoDataFrame,
    adapter: SocioSafeguardsAdapter,
    *,
    parcel_id_col: str = "parcel_id",
    subdistrict_col: str = "a3name",
    district_col: str = "a2name",
    common_extent_gdf: gpd.GeoDataFrame | None = None,
    equal_area_crs: str = "EPSG:6933",
    metric_crs: str = "EPSG:32748",
) -> dict[str, Any]:
    """Quantify Modifiable Areal Unit Problem (MAUP) paired ecological fallacy across scales.

    Compares parcel-level socio-economic, livelihood, and tenure-conflict metrics against values
    each parcel would inherit if naively summarized at subdistrict (``kecamatan``) or district
    (``kabupaten``) administrative boundaries. Evaluates **paired per-parcel** hotspot masking
    (`parcel_i - coarse_i`), false imputation (`coarse_i - parcel_i`), paired MAE, and
    materiality-gated peak attenuation (avoiding `0.0%` vs `0.01%` 100% singularities).
    """
    admin_clean = sanitize_geometries(admin_boundaries_gdf).to_crs("EPSG:4326")
    parcels_clean = sanitize_geometries(parcel_gdf).to_crs("EPSG:4326")

    if common_extent_gdf is not None and not common_extent_gdf.empty:
        ext_wgs = sanitize_geometries(common_extent_gdf).to_crs("EPSG:4326")
        admin_clean = gpd.clip(admin_clean, ext_wgs)
        admin_clean = extract_homogeneous_geometries(admin_clean, "polygon")
        if admin_clean is None or admin_clean.empty:
            return {"evaluated": False, "reason": "No admin polygons remained inside common data extent."}

    sub_col = next(
        (c for c in (subdistrict_col, "WADMKC", "NAMOBJ") if c in admin_clean.columns),
        None,
    )
    dist_col = next(
        (c for c in (district_col, "WADMKK") if c in admin_clean.columns),
        None,
    )
    if sub_col is None or dist_col is None:
        raise ValueError(
            f"admin_boundaries_gdf missing subdistrict/district columns; found {list(admin_clean.columns)}"
        )

    admin_clean = admin_clean.copy()
    admin_clean["_sub_id"] = admin_clean[sub_col].apply(_normalize_admin_name)
    admin_clean["_dist_id"] = admin_clean[dist_col].apply(_normalize_admin_name)

    sub_gdf = admin_clean.dissolve(by="_sub_id", as_index=False)[["_sub_id", "geometry"]]
    dist_gdf = admin_clean.dissolve(by="_dist_id", as_index=False)[["_dist_id", "geometry"]]

    parcel_union = unary_union(parcels_clean.geometry.values)
    sub_hit = sub_gdf[sub_gdf.intersects(parcel_union)].copy().reset_index(drop=True)
    dist_hit = dist_gdf[dist_gdf.intersects(parcel_union)].copy().reset_index(drop=True)

    if sub_hit.empty or dist_hit.empty:
        return {
            "evaluated": False,
            "reason": "No administrative polygons intersected the project parcels.",
        }

    _, sub_diag = adapter.build_adapter_payload(
        sub_hit,
        unit_id_col="_sub_id",
        unit_level="subdistrict",
        equal_area_crs=equal_area_crs,
        metric_crs=metric_crs,
    )
    _, dist_diag = adapter.build_adapter_payload(
        dist_hit,
        unit_id_col="_dist_id",
        unit_level="district",
        equal_area_crs=equal_area_crs,
        metric_crs=metric_crs,
    )

    parcels_ea = parcels_clean.to_crs(equal_area_crs)
    sub_ea = sub_hit.to_crs(equal_area_crs)
    dist_ea = dist_hit.to_crs(equal_area_crs)

    def _majority_admin_id(unit_ea_geom: Any, admin_ea: gpd.GeoDataFrame, id_col: str) -> str | None:
        best_id: str | None = None
        best_area = 0.0
        for _, arow in admin_ea.iterrows():
            ov = float(unit_ea_geom.intersection(arow.geometry).area)
            if ov > best_area:
                best_area = ov
                best_id = str(arow[id_col])
        return best_id

    sub_lookup = sub_diag.set_index("unit_id").to_dict(orient="index")
    dist_lookup = dist_diag.set_index("unit_id").to_dict(orient="index")

    parcel_sub_rows: list[dict[str, Any]] = []
    parcel_dist_rows: list[dict[str, Any]] = []
    unmatched_parcels: list[str] = []

    for idx, (_, prow) in enumerate(parcels_clean.iterrows()):
        uid = str(prow[parcel_id_col])
        p_geom_ea = parcels_ea.geometry.iloc[idx]
        s_id = _majority_admin_id(p_geom_ea, sub_ea, "_sub_id")
        d_id = _majority_admin_id(p_geom_ea, dist_ea, "_dist_id")
        if s_id is None or d_id is None:
            unmatched_parcels.append(uid)
            continue
        parcel_sub_rows.append({"unit_id": uid, "admin_unit": s_id, **sub_lookup[s_id]})
        parcel_dist_rows.append({"unit_id": uid, "admin_unit": d_id, **dist_lookup[d_id]})

    if not parcel_sub_rows:
        return {
            "evaluated": False,
            "reason": "No parcels had positive area overlap with administrative polygons.",
            "unmatched_parcels": unmatched_parcels,
        }

    p_indexed = parcel_diag_df.set_index("unit_id")
    p_sub_df = pd.DataFrame(parcel_sub_rows).set_index("unit_id")
    p_dist_df = pd.DataFrame(parcel_dist_rows).set_index("unit_id")
    common_ids = [uid for uid in p_sub_df.index if uid in p_indexed.index and uid in p_dist_df.index]
    p_aligned = p_indexed.loc[common_ids]
    p_sub_aligned = p_sub_df.loc[common_ids]
    p_dist_aligned = p_dist_df.loc[common_ids]

    # Metrics evaluated (name, materiality_floor_for_rel_shift, is_percentage_unit)
    metric_specs: list[tuple[str, float, bool]] = [
        ("population_density_km2", 5.0, False),
        ("concession_overlap_pct", 5.0, True),
        ("protected_area_overlap_pct", 5.0, True),
        ("state_production_forest_overlap_pct", 5.0, True),
        ("klhk_livelihood_displacement_pct", 5.0, True),
        ("leakage_pressure_index", 0.05, False),
    ]

    def _paired_maup_stats(
        p_vals: np.ndarray,
        c_vals: np.ndarray,
        materiality_floor: float,
    ) -> dict[str, float]:
        diff = p_vals - c_vals  # >0 means coarse unit masks/dilutes parcel hotspot; <0 means false imputation
        p_max = float(np.max(p_vals)) if p_vals.size else 0.0
        c_max = float(np.max(c_vals)) if c_vals.size else 0.0
        max_masking = float(np.max(np.maximum(diff, 0.0))) if diff.size else 0.0
        max_false_imp = float(np.max(np.maximum(-diff, 0.0))) if diff.size else 0.0
        paired_mae = float(np.mean(np.abs(diff))) if diff.size else 0.0

        # Materiality-gated relative peak attenuation (positive = coarse aggregation dilutes parcel peak)
        peak_atten_pct = (
            round(100.0 * (p_max - c_max) / p_max, 2)
            if (p_max >= materiality_floor and abs(p_max - c_max) >= materiality_floor)
            else 0.0
        )
        # Materiality-gated max paired distortion % relative to parcel scale (prevents 0 vs 0.01 => 100% artifact)
        denom = max(p_max, c_max, materiality_floor)
        max_paired_abs_err = max(max_masking, max_false_imp)
        paired_rel_distortion_pct = (
            round(100.0 * max_paired_abs_err / denom, 2)
            if max_paired_abs_err >= materiality_floor
            else 0.0
        )
        return {
            "parcel_max": round(p_max, 4),
            "coarse_assigned_max": round(c_max, 4),
            "max_hotspot_masking": round(max_masking, 4),
            "max_false_imputation": round(max_false_imp, 4),
            "paired_mae": round(paired_mae, 4),
            "peak_attenuation_pct": peak_atten_pct,
            "paired_rel_distortion_pct": paired_rel_distortion_pct,
        }

    sub_comparison: dict[str, dict[str, float]] = {}
    dist_comparison: dict[str, dict[str, float]] = {}
    for col, floor, _ in metric_specs:
        if col not in p_aligned.columns or col not in p_sub_aligned.columns:
            continue
        p_arr = pd.to_numeric(p_aligned[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        s_arr = pd.to_numeric(p_sub_aligned[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        d_arr = pd.to_numeric(p_dist_aligned[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        sub_comparison[col] = _paired_maup_stats(p_arr, s_arr, floor)
        dist_comparison[col] = _paired_maup_stats(p_arr, d_arr, floor)

    max_sub_atten = max((v["peak_attenuation_pct"] for v in sub_comparison.values()), default=0.0)
    max_dist_atten = max((v["peak_attenuation_pct"] for v in dist_comparison.values()), default=0.0)
    max_paired_distort = max(
        max((v["paired_rel_distortion_pct"] for v in sub_comparison.values()), default=0.0),
        max((v["paired_rel_distortion_pct"] for v in dist_comparison.values()), default=0.0),
    )

    summary_cols = [
        c
        for c in (
            "unit_id",
            "area_ha",
            "population_density_km2",
            "forest_estate_class",
            "protected_area_overlap_pct",
            "state_production_forest_overlap_pct",
            "concession_overlap_pct",
            "klhk_livelihood_displacement_pct",
            "leakage_pressure_index",
        )
        if c in sub_diag.columns
    ]

    return {
        "evaluated": True,
        "admin_units_are_aoi_clipped_fragments": True,
        "scale_invariance_caveat": (
            "Large administrative polygons almost always contain a road/waterway (min_distance=0 m), "
            "so coarse leakage_pressure_index is structurally biased upward relative to remote parcels."
        ),
        "unmatched_parcels": unmatched_parcels,
        "scales": {
            "parcel_count": int(len(common_ids)),
            "intersecting_subdistricts": sorted(sub_hit["_sub_id"].tolist()),
            "intersecting_districts": sorted(dist_hit["_dist_id"].tolist()),
        },
        "parcel_vs_subdistrict": sub_comparison,
        "parcel_vs_district": dist_comparison,
        "max_peak_attenuation_subdistrict_pct": round(float(max_sub_atten), 2),
        "max_peak_attenuation_district_pct": round(float(max_dist_atten), 2),
        "max_paired_rel_distortion_pct": round(float(max_paired_distort), 2),
        "subdistrict_summary": sub_diag[summary_cols].to_dict(orient="records"),
        "district_summary": dist_diag[summary_cols].to_dict(orient="records"),
    }


# JRC TMF AnnualChanges classes (JRC TMF Data Users Guide v2025, "Annual change collection"):
# 1 undisturbed TMF, 2 degraded TMF, 3 deforested land, 4 forest regrowth, 5 water, 6 other land cover.
JRC_TMF_FOREST_CLASSES = (1, 2, 4)
JRC_TMF_NONFOREST_LAND_CLASSES = (3, 6)
PREPROJECT_HISTORY_YEARS = 10


def screen_preproject_landuse_history(
    parcels_gdf: gpd.GeoDataFrame,
    *,
    parcel_id_col: str,
    project_start_year: int,
    jrc_tmf_path: Path | str | None,
    oil_palm_path: Path | str | None = None,
    history_years: int = PREPROJECT_HISTORY_YEARS,
) -> pd.DataFrame:
    """Per-parcel remote-sensing screen of land use in the ``history_years`` before the project start.

    A secondary summary of VMD0054 v1.1 (feasibility.earth; the Verra text could not be fetched, so the
    wording is unverified) treats leakage as de minimis only where the project area had no agricultural
    or fuelwood use in the 10 years before the start date. Remote sensing cannot show agriculture or
    fuelwood use directly. It can show where the land was NOT continuously tree-covered, which is where
    the household survey must look. Reported per parcel, as a share of valid pixels:

    - ``hist_nonforest_any_pct``: JRC TMF class 3 (deforested) or 6 (other land) in any year of the window.
    - ``hist_cleared_in_window_pct``: forest (1/2/4) in one year and class 3/6 in a later year of the window.
    - ``hist_oil_palm_pre_start_pct``: Descals v1_2 oil palm (industrial or smallholder) with a detected
      planting year before the start year.

    Pixel shares are unweighted counts on the rasters' own grids (geographic for JRC TMF, about 30 m).
    Missing layers give ``None`` columns and ``hist_years_covered = 0``.
    """
    import rasterio
    from rasterio.mask import mask as rio_mask
    from rasterio.mask import raster_geometry_mask

    first_year = int(project_start_year) - int(history_years)
    last_year = int(project_start_year) - 1
    out = pd.DataFrame({parcel_id_col: parcels_gdf[parcel_id_col].astype(str).values})
    for col in ("hist_nonforest_any_pct", "hist_cleared_in_window_pct", "hist_oil_palm_pre_start_pct"):
        out[col] = None
    out["hist_years_covered"] = 0
    out["hist_window"] = f"{first_year}-{last_year}"

    if jrc_tmf_path is not None and Path(jrc_tmf_path).exists():
        with rasterio.open(jrc_tmf_path) as src:
            band_years = {}
            for i, d in enumerate(src.descriptions, start=1):
                m = re.search(r"(19|20)\d{2}", str(d or ""))
                if m and first_year <= int(m.group(0)) <= last_year:
                    band_years[int(m.group(0))] = i
            bands = [band_years[y] for y in sorted(band_years)]
            out["hist_years_covered"] = len(bands)
            geoms = parcels_gdf.to_crs(src.crs).geometry
            nf_vals, cl_vals = [], []
            for g in geoms:
                if not bands or g is None or g.is_empty:
                    nf_vals.append(None)
                    cl_vals.append(None)
                    continue
                arr, _ = rio_mask(src, [g.__geo_interface__], crop=True, filled=True, nodata=0, indexes=bands)
                valid = np.all(arr > 0, axis=0)
                n = int(valid.sum())
                if n == 0:
                    nf_vals.append(None)
                    cl_vals.append(None)
                    continue
                nonforest = np.isin(arr, JRC_TMF_NONFOREST_LAND_CLASSES)
                forest = np.isin(arr, JRC_TMF_FOREST_CLASSES)
                # forest at some year, non-forest land at a later year
                seen_forest = np.maximum.accumulate(forest, axis=0)
                cleared = np.any(nonforest[1:] & seen_forest[:-1], axis=0)
                nf_vals.append(round(100.0 * float((nonforest.any(axis=0) & valid).sum()) / n, 2))
                cl_vals.append(round(100.0 * float((cleared & valid).sum()) / n, 2))
            out["hist_nonforest_any_pct"] = nf_vals
            out["hist_cleared_in_window_pct"] = cl_vals

    if oil_palm_path is not None and Path(oil_palm_path).exists():
        with rasterio.open(oil_palm_path) as src:
            names = list(src.descriptions)
            ci = names.index("oil_palm_class") + 1 if "oil_palm_class" in names else 1
            yi = names.index("planting_year") + 1 if "planting_year" in names else 2
            vals = []
            for g in parcels_gdf.to_crs(src.crs).geometry:
                if g is None or g.is_empty:
                    vals.append(None)
                    continue
                # Geometry-only mask: the file declares nodata=0, which is also class 0 "other", so a
                # nodata-aware mask would drop every non-palm pixel and inflate the share.
                outside, _, win = raster_geometry_mask(src, [g.__geo_interface__], crop=True)
                arr = src.read([ci, yi], window=win)
                inside = ~outside
                n = int(inside.sum())
                if n == 0:
                    vals.append(None)
                    continue
                pre = inside & np.isin(arr[0], (1, 2)) & (arr[1] > 0) & (arr[1] < int(project_start_year))
                vals.append(round(100.0 * float(pre.sum()) / n, 2))
            out["hist_oil_palm_pre_start_pct"] = vals
    return out


def evaluate_socio_stress_tests(
    *,
    national_payload: dict[str, Any],
    national_diag_df: pd.DataFrame,
    global_payload: dict[str, Any],
    global_diag_df: pd.DataFrame,
    leakage_belt_summary: dict[str, Any],
    maup_summary: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Run all 7 fail-closed adversarial VVB Red-Team Stress-Tests for Module 04."""
    checks: list[dict[str, Any]] = []
    flags: list[str] = []

    def _add_check(
        check_id: str,
        attack_vector: str,
        status: str,
        observed: Any,
        threshold: Any,
        interpretation: str,
    ) -> None:
        checks.append(
            {
                "check_id": check_id,
                "attack_vector": attack_vector,
                "status": status,
                "observed_value": observed,
                "threshold": threshold,
                "interpretation": interpretation,
            }
        )
        if status in ("WARN", "FAIL"):
            flags.append(f"[{check_id}] {interpretation}")

    # 1. ST-04-ADAPTER-COVERAGE-GAP: Global fallback vs Indonesia national adapter
    nat_flagged = int((national_diag_df["tenure_conflict_flag"] == "overlap_flagged").sum())
    glob_flagged = int((global_diag_df["tenure_conflict_flag"] == "overlap_flagged").sum())
    hidden_conflicts = max(0, nat_flagged - glob_flagged)
    nat_prot_parcels = int((national_diag_df["protected_area_overlap_pct"].fillna(0.0) > 0.0).sum())
    nat_prod_parcels = int((national_diag_df["state_production_forest_overlap_pct"].fillna(0.0) > 0.0).sum())
    nat_conc_parcels = int((national_diag_df["concession_overlap_pct"].fillna(0.0) > 0.0).sum())
    nat_sk_parcels = int((national_diag_df["sk_pelepasan_overlap_pct"].fillna(0.0) > 0.0).sum())
    remaining_gaps = len(national_payload.get("coverage_gaps", []))

    if hidden_conflicts > 0:
        gap_status = "FAIL"
        gap_msg = (
            f"Global fallback missed {hidden_conflicts}/{len(national_diag_df)} parcel tenure/legal conflicts "
            f"caught by the Indonesia KLHK+PRIMS adapter ({nat_prot_parcels} protected HL/TAHURA/HK, "
            f"{nat_prod_parcels} state HP/HPT/HPK, {nat_conc_parcels} PRIMS concession, "
            f"{nat_sk_parcels} KLHK SK Pelepasan KH overlap); global-only screening is insufficient for Indonesia."
        )
    elif remaining_gaps > 0:
        gap_status = "WARN"
        gap_msg = (
            f"No additional GIS tenure conflicts were hidden by the global fallback in this AOI, "
            f"but the national adapter still records {remaining_gaps} remaining coverage gap(s) "
            "(e.g., BRWA customary boundaries, BPN cadastral titles, and household FPIC surveys)."
        )
    else:
        gap_status = "PASS"
        gap_msg = "Zero hidden conflicts and zero remaining national safeguard coverage gaps."
    _add_check(
        "ST-04-ADAPTER-COVERAGE-GAP",
        "Global-only fallback blind spots vs national Kemenhut Kawasan Hutan 2025 + PRIMS registry",
        gap_status,
        {
            "global_data_tier": global_payload["data_tier"],
            "national_data_tier": national_payload["data_tier"],
            "global_conflicts_detected": glob_flagged,
            "national_conflicts_detected": nat_flagged,
            "conflicts_hidden_by_global_fallback": hidden_conflicts,
            "national_remaining_coverage_gaps": remaining_gaps,
        },
        {
            "fail_hidden_conflicts_gt": 0,
            "warn_remaining_coverage_gaps_gt": 0,
        },
        gap_msg,
    )

    # 2. ST-04-TENURE-CONCESSION-CONFLICT: Fail-closed statutory forest / HPK / SK Pelepasan / concession check
    unverified_count = int((national_diag_df["tenure_conflict_flag"] == "unverified_global_fallback").sum())
    conc_missing = bool(national_diag_df["concession_overlap_pct"].isna().any())
    prot_missing = bool(national_diag_df["protected_area_overlap_pct"].isna().any())
    non_apl_count = int((national_diag_df["apl_share_pct"].fillna(0.0) < 99.5).sum())

    max_prot = float(national_diag_df["protected_area_overlap_pct"].fillna(0.0).max())
    max_hpk = float(national_diag_df.get("hpk_convertible_forest_overlap_pct", pd.Series([0.0])).fillna(0.0).max())
    max_hp_hpt = float(national_diag_df.get("hp_hpt_production_forest_overlap_pct", pd.Series([0.0])).fillna(0.0).max())
    max_prod = float(national_diag_df["state_production_forest_overlap_pct"].fillna(0.0).max())
    max_conc = float(national_diag_df["concession_overlap_pct"].fillna(0.0).max())
    max_sk = float(national_diag_df["sk_pelepasan_overlap_pct"].fillna(0.0).max())

    if max_prot > 1.0 or max_conc > 1.0 or max_sk > 1.0 or max_hpk > 1.0:
        ten_status = "FAIL"
        ten_msg = (
            f"Project parcels overlap restricted/contested/convertible tenure layers (max statutory protected={max_prot:.1f}%, "
            f"max HPK convertible={max_hpk:.1f}%, max PRIMS concession={max_conc:.1f}%, "
            f"max KLHK SK Pelepasan conflict={max_sk:.1f}%, max HP/HPT={max_hp_hpt:.1f}%); "
            "legal exclusion or verifiable Kemenhut/licensee consent required."
        )
    elif unverified_count > 0 or conc_missing or prot_missing:
        ten_status = "WARN"
        ten_msg = (
            f"Fail-closed tenure check: national forest-estate or concession registry incomplete "
            f"({unverified_count} unverified parcel(s), prot_missing={prot_missing}, conc_missing={conc_missing}); "
            "cannot verify conflict-free tenure."
        )
    elif max_prod > 0.0 or max_prot > 0.0 or max_conc > 0.0 or max_sk > 0.0 or non_apl_count > 0:
        ten_status = "WARN"
        ten_msg = (
            f"Project parcels intersect state production forest (max HP/HPT={max_hp_hpt:.1f}%), boundary slivers, "
            f"or non-APL/unmapped zones ({non_apl_count} parcel(s) <99.5% APL); verify PBPH/Perhutanan Sosial permits & SRN PPI alignment."
        )
    else:
        ten_status = "PASS"
        ten_msg = (
            "All parcels verified >=99.5% APL with 0% mapped PRIMS concession or KLHK SK Pelepasan overlap "
            "(still subject to BPN cadastral SHM/HGU/HGB verification & BRWA customary checks)."
        )
    _add_check(
        "ST-04-TENURE-CONCESSION-CONFLICT",
        "Legal tenure overlap with Kemenhut Kawasan Hutan (HL/TAHURA/HK/HPK/HP/HPT), SK Pelepasan KH, or PRIMS concessions",
        ten_status,
        {
            "max_protected_area_overlap_pct": round(max_prot, 2),
            "max_hpk_convertible_forest_overlap_pct": round(max_hpk, 2),
            "max_hp_hpt_production_forest_overlap_pct": round(max_hp_hpt, 2),
            "max_concession_overlap_pct": None if conc_missing else round(max_conc, 2),
            "max_sk_pelepasan_overlap_pct": round(max_sk, 2),
            "unverified_parcels": unverified_count,
            "parcels_with_overlap_flagged": nat_flagged,
        },
        {
            "fail_protected_or_hpk_or_concession_or_sk_pct_gt": 1.0,
            "warn_any_state_forest_or_non_apl_or_missing_layer": True,
        },
        ten_msg,
    )

    # 3. ST-04-LEAKAGE-BELT-SENSITIVITY: Surrounding-frontier 2/5/10 km spatial forensic proxy
    spread = leakage_belt_summary["sensitivity_spread_pct"]
    max_spread = float(spread["max_metric_rel_spread_pct"])
    nom = leakage_belt_summary["nominal_belt"]
    nom_lpi = float(nom["belt_leakage_pressure_index"])
    nom_anthro = float(nom["anthropogenic_frontier_pct"])
    nom_forest = float(nom["receiving_natural_forest_pct"])

    if max_spread >= 50.0 or (nom_lpi >= 0.70 and nom_anthro >= 40.0):
        belt_status = "FAIL"
        belt_msg = (
            f"High surrounding-frontier buffer sensitivity or intense anthropogenic pressure "
            f"(max radius spread={max_spread:.1f}%, nominal {nom['radius_m']} m belt LPI={nom_lpi:.3f}, "
            f"anthropogenic/ag/plantation/cleared cover={nom_anthro:.1f}%, receiving natural forest={nom_forest:.1f}%, "
            f"est. pop={nom['estimated_population_exposed']:.0f}); run VMD0054 foregone-production household survey."
        )
    elif max_spread >= 20.0 or nom_lpi >= 0.50:
        belt_status = "WARN"
        belt_msg = (
            f"Moderate surrounding-frontier sensitivity across 2/5/10 km proxy buffers "
            f"(max metric spread={max_spread:.1f}%, nominal {nom['radius_m']} m belt LPI={nom_lpi:.3f}, "
            f"anthropogenic cover={nom_anthro:.1f}%, receiving natural forest={nom_forest:.1f}%); "
            "pair with ground-based VMD0054 foregone-production survey."
        )
    else:
        belt_status = "PASS"
        belt_msg = (
            f"Surrounding-frontier screening metrics are stable across 2/5/10 km proxy buffers "
            f"(max spread={max_spread:.1f}%, nominal LPI={nom_lpi:.3f})."
        )
    _add_check(
        "ST-04-LEAKAGE-BELT-SENSITIVITY",
        "Surrounding-frontier spatial forensic sensitivity (2/5/10 km proxy rings; v2 VMD0055 hook)",
        belt_status,
        {
            "nominal_radius_m": nom["radius_m"],
            "nominal_belt_lpi": nom_lpi,
            "nominal_anthropogenic_frontier_pct": nom_anthro,
            "nominal_receiving_natural_forest_pct": nom_forest,
            "nominal_pop_exposed": nom["estimated_population_exposed"],
            "max_metric_rel_spread_pct": max_spread,
        },
        {
            "warn_rel_spread_pct": 20.0,
            "fail_rel_spread_pct": 50.0,
            "warn_nominal_lpi": 0.50,
            "fail_nominal_lpi_with_high_anthropogenic": {"lpi": 0.70, "anthropogenic_frontier_pct": 40.0},
        },
        belt_msg,
    )

    # 4. ST-04-MAUP-AGGREGATION-BIAS: Paired parcel vs kecamatan vs kabupaten ecological-fallacy audit
    if not maup_summary.get("evaluated", False):
        maup_status = "WARN"
        maup_obs: dict[str, Any] = {"evaluated": False}
        maup_msg = "MAUP check could not be evaluated because no admin boundaries overlapped project parcels."
    else:
        sub_att = float(maup_summary["max_peak_attenuation_subdistrict_pct"])
        dist_att = float(maup_summary["max_peak_attenuation_district_pct"])
        max_att = max(sub_att, dist_att)
        max_paired_distort = float(maup_summary["max_paired_rel_distortion_pct"])
        maup_obs = {
            "max_peak_attenuation_subdistrict_pct": sub_att,
            "max_peak_attenuation_district_pct": dist_att,
            "max_paired_rel_distortion_pct": max_paired_distort,
            "admin_units_are_aoi_clipped_fragments": bool(
                maup_summary.get("admin_units_are_aoi_clipped_fragments", True)
            ),
        }
        if max_att >= 40.0 or max_paired_distort >= 50.0:
            maup_status = "FAIL"
            maup_msg = (
                f"Severe MAUP ecological-fallacy distortion: coarse kecamatan/kabupaten averaging masks or "
                f"falsely imputes parcel-level safeguard risks by up to {max(max_att, max_paired_distort):.1f}% "
                f"(subdistrict peak attenuation={sub_att:.1f}%, district={dist_att:.1f}%, "
                f"max paired distortion={max_paired_distort:.1f}%); retain parcel-level resolution."
            )
        elif max_att >= 20.0 or max_paired_distort >= 25.0:
            maup_status = "WARN"
            maup_msg = (
                f"Moderate MAUP scale sensitivity detected (subdistrict peak attenuation={sub_att:.1f}%, "
                f"district={dist_att:.1f}%, max paired distortion={max_paired_distort:.1f}%); retain parcel-level resolution."
            )
        else:
            maup_status = "PASS"
            maup_msg = (
                f"Parcel-level and administrative aggregates align within {max(max_att, max_paired_distort):.1f}% "
                "(materiality-gated across all evaluated safeguard metrics)."
            )
    _add_check(
        "ST-04-MAUP-AGGREGATION-BIAS",
        "Modifiable Areal Unit Problem (MAUP): paired parcel-level risk masked or distorted by kecamatan/kabupaten aggregation",
        maup_status,
        maup_obs,
        {
            "warn_peak_attenuation_pct": 20.0,
            "fail_peak_attenuation_pct": 40.0,
            "warn_paired_rel_distortion_pct": 25.0,
            "fail_paired_rel_distortion_pct": 50.0,
            "materiality_floor_pct_points": 5.0,
        },
        maup_msg,
    )

    # 5. ST-04-PREPROJECT-LIVELIHOOD-DISPLACEMENT: Fail-closed VMD0054 foregone-production check.
    # The 5% / 25% cut-offs are playbook screening heuristics, not VMD0054 values (audit M35-18).
    lc_missing = bool(national_diag_df["klhk_livelihood_displacement_pct"].isna().any())
    if lc_missing:
        live_status = "WARN"
        live_obs: dict[str, Any] = {
            "klhk_landcover_available": False,
            "max_parcel_livelihood_cover_pct": None,
            "mean_parcel_livelihood_cover_pct": None,
            "parcels_ge_25pct_livelihood_cover": None,
        }
        live_msg = (
            "Fail-closed VMD0054 check: KLHK 2024 land-cover layer unavailable; cannot screen pre-project "
            "agricultural/plantation/settlement displacement via GIS - ground household survey mandatory."
        )
    else:
        live_series = national_diag_df["klhk_livelihood_displacement_pct"].astype(float)
        max_live = float(live_series.max())
        mean_live = float(live_series.mean())
        parcels_gt25 = int((live_series >= 25.0).sum())
        max_swidden = float(
            national_diag_df.get("klhk_swidden_fallow_grazing_pct", pd.Series([0.0])).fillna(0.0).max()
        )
        live_obs = {
            "klhk_landcover_available": True,
            "max_parcel_livelihood_cover_pct": round(max_live, 2),
            "mean_parcel_livelihood_cover_pct": round(mean_live, 2),
            "max_parcel_swidden_fallow_cleared_pct": round(max_swidden, 2),
            "parcels_ge_25pct_livelihood_cover": parcels_gt25,
        }
        if max_live >= 25.0:
            live_status = "FAIL"
            live_msg = (
                f"{parcels_gt25}/{len(national_diag_df)} project parcel(s) contain >=25% KLHK 2024 active agriculture, "
                f"plantation, or settlement cover (max={max_live:.1f}%, mean={mean_live:.1f}%, "
                f"max secondary swidden/fallow/bare={max_swidden:.1f}%); high VMD0054 foregone-production "
                "activity-shifting & market leakage risk - mandatory household survey & FPIC mitigation."
            )
        elif max_live >= 5.0 or max_swidden >= 25.0:
            live_status = "WARN"
            live_msg = (
                f"Project parcels contain localized KLHK 2024 smallholder/agricultural or swidden/fallow cover "
                f"(max active livelihood={max_live:.1f}%, max swidden/fallow/bare={max_swidden:.1f}%); "
                "verify pre-project foregone production under VMD0054 and exclude active crop/settlement enclaves."
            )
        else:
            live_status = "PASS"
            live_msg = (
                f"Low mapped KLHK 2024 agricultural/settlement cover inside parcels (max={max_live:.1f}%); "
                "still confirm informal smallholder use via field survey."
            )
    # 10-year pre-start history (audit M35-18): raises PASS to WARN, never lowers a status.
    hist_cols = ("hist_nonforest_any_pct", "hist_cleared_in_window_pct", "hist_oil_palm_pre_start_pct")
    hist_df = national_diag_df if "hist_nonforest_any_pct" in national_diag_df.columns else None
    hist_years = int(national_diag_df["hist_years_covered"].max()) if hist_df is not None and "hist_years_covered" in national_diag_df.columns else 0
    if hist_df is None or hist_years == 0:
        live_obs["preproject_history_10yr"] = {"evaluated": False, "reason": "JRC TMF annual stack unavailable for the window."}
        live_msg += " 10-year pre-start land-use history not screened (no annual land-cover stack)."
    else:
        def _max(col: str) -> float | None:
            v = pd.to_numeric(hist_df[col], errors="coerce").dropna()
            return round(float(v.max()), 2) if not v.empty else None

        h_nf, h_cl, h_op = (_max(c) for c in hist_cols)
        n_hist = int((pd.to_numeric(hist_df["hist_nonforest_any_pct"], errors="coerce").fillna(0.0) >= 5.0).sum())
        live_obs["preproject_history_10yr"] = {
            "evaluated": True,
            "window": str(hist_df["hist_window"].iloc[0]),
            "years_covered": hist_years,
            "max_parcel_nonforest_any_year_pct": h_nf,
            "max_parcel_cleared_in_window_pct": h_cl,
            "max_parcel_oil_palm_planted_pre_start_pct": h_op,
            "parcels_ge_5pct_nonforest_any_year": n_hist,
            "sources": "JRC TMF AnnualChanges (classes 3/6 = non-forest land); Descals oil palm v1_2 planting year",
        }
        hist_signal = (h_nf or 0.0) >= 5.0 or (h_op or 0.0) > 0.0
        live_msg += (
            f" 10-year pre-start history ({hist_df['hist_window'].iloc[0]}, {hist_years} annual JRC TMF maps): "
            f"{n_hist}/{len(hist_df)} parcel(s) were non-forest land in some year on >=5% of their area "
            f"(max {h_nf}%; cleared within the window max {h_cl}%; oil palm planted before the start max {h_op}%). "
            + (
                "Leakage cannot be treated as de minimis on remote sensing alone; the survey must cover these years."
                if hist_signal
                else "Continuous tree cover is consistent with a de minimis case, but fuelwood and understorey use are invisible to these maps."
            )
        )
        if live_status == "PASS" and hist_signal:
            live_status = "WARN"
    _add_check(
        "ST-04-PREPROJECT-LIVELIHOOD-DISPLACEMENT",
        "VMD0054 pre-project smallholder agriculture, plantation, settlement, or fallow displacement inside project parcels",
        live_status,
        live_obs,
        {
            "warn_max_livelihood_pct": 5.0,
            "fail_max_livelihood_pct": 25.0,
            "warn_max_swidden_fallow_pct": 25.0,
            "warn_history_nonforest_any_year_pct": 5.0,
            "warn_history_oil_palm_pre_start_pct": 0.0,
            "history_years": PREPROJECT_HISTORY_YEARS,
            "basis": (
                "Percent cut-offs are playbook screening heuristics, not VMD0054 values. The 10-year window follows "
                "a secondary summary of the VMD0054 v1.1 de minimis condition (primary text not checked)."
            ),
        },
        live_msg,
    )

    # 6. ST-04-CUSTOMARY-FPIC-BLIND-SPOT: Ethical safeguard guardrail + parcel prioritization for Module 05
    gaps = set(national_payload.get("coverage_gaps", []))
    missing_fpic_layers = [
        g
        for g in (
            "missing_indigenous_customary_territory_brwa_and_sk_hutan_adat",
            "missing_bpn_cadastral_land_titles_shm_hgu_hgb",
            "missing_bps_podes_village_livelihood_and_poverty_data",
            "fpic_and_vmd0054_foregone_production_surveys_cannot_be_verified_by_gis_alone",
        )
        if g in gaps
    ]
    priority_fpic_ids = [
        str(row["unit_id"])
        for _, row in national_diag_df.iterrows()
        if (
            float(row.get("estimated_population") or 0.0) >= 10.0
            or float(row.get("klhk_livelihood_displacement_pct") or 0.0) >= 5.0
            or str(row.get("tenure_conflict_flag")) == "overlap_flagged"
        )
    ]
    fpic_status = "WARN" if missing_fpic_layers else "PASS"
    podes_present = "missing_bps_podes_village_livelihood_and_poverty_data" not in gaps
    missing_label = (
        "BRWA/SK Hutan Adat, BPN cadastral titles, and documented household FPIC/grievance records (BPS PODES 2024 village census loaded as screening proxy)"
        if podes_present
        else "BRWA/SK Hutan Adat, BPN cadastral titles, BPS PODES village data, and documented FPIC/grievance records"
    )
    fpic_msg = (
        f"GIS screening lacks {len(missing_fpic_layers)} ground/customary safeguard pillar(s) "
        f"({missing_label}); prioritize field FPIC & legal due diligence on {len(priority_fpic_ids)} parcel(s) {priority_fpic_ids} in Module 05."
    )
    _add_check(
        "ST-04-CUSTOMARY-FPIC-BLIND-SPOT",
        "Ethical safeguards guardrail: customary (adat/BRWA) claims, BPN title & FPIC invisible to GIS-only screening",
        fpic_status,
        {
            "missing_safeguard_pillars_count": len(missing_fpic_layers),
            "missing_safeguard_pillars": missing_fpic_layers,
            "bps_podes_2024_loaded": podes_present,
            "priority_fpic_parcel_ids": priority_fpic_ids,
        },
        {
            "required_missing_pillars_for_pass": 0,
        },
        fpic_msg,
    )

    # 7. ST-04-PODES-VILLAGE-SAFEGUARDS: Unconditional fail-closed BPS PODES 2024 village safeguards check
    has_podes_cols = (
        "podes_available" in national_diag_df.columns
        and bool(national_diag_df["podes_available"].fillna(False).astype(bool).any())
    )
    unmatched_podes = (
        int((pd.to_numeric(national_diag_df.get("podes_desa_count", 0), errors="coerce").fillna(0) == 0).sum())
        if has_podes_cols
        else int(len(national_diag_df))
    )
    if not has_podes_cols:
        _add_check(
            "ST-04-PODES-VILLAGE-SAFEGUARDS",
            "BPS PODES 2024 village-level boundary clarity, Hutan Adat, agri burning, fuelwood, karhutla & social conflict",
            "WARN",
            {"bps_podes_2024_available": False, "unmatched_parcels": unmatched_podes},
            {
                "require_bps_podes_2024_coverage": True,
                "fail_hutan_adat_or_mass_conflict_gt_pct": 1.0,
                "warn_hutan_adat_or_conflict_or_map_or_burning_or_fuelwood_or_karhutla_gt_pct": 0.0,
            },
            "BPS PODES 2024 village layer unavailable; village-level boundary decrees, Hutan Adat, agricultural burning, fuelwood, and social conflict could not be screened (fail-closed WARN).",
        )
    else:
        max_no_map = float(national_diag_df.get("podes_no_official_map_pct", pd.Series([0.0])).fillna(0.0).max())
        max_adat = float(national_diag_df.get("podes_hutan_adat_pct", pd.Series([0.0])).fillna(0.0).max())
        max_burn = float(national_diag_df.get("podes_agri_burning_pct", pd.Series([0.0])).fillna(0.0).max())
        max_fuel = float(national_diag_df.get("podes_fuelwood_forest_pct", pd.Series([0.0])).fillna(0.0).max())
        max_conflict = float(national_diag_df.get("podes_mass_conflict_pct", pd.Series([0.0])).fillna(0.0).max())
        max_flood = float(national_diag_df.get("podes_flood_2023_24_pct", pd.Series([0.0])).fillna(0.0).max())
        max_karhutla = float(national_diag_df.get("podes_karhutla_2023_24_pct", pd.Series([0.0])).fillna(0.0).max())
        lembaga_cnt = int(
            national_diag_df.get("podes_lembaga_adat_present", pd.Series([False])).fillna(False).astype(bool).sum()
        )
        tkd_cnt = int(
            national_diag_df.get("podes_tanah_kas_desa_or_ulayat_present", pd.Series([False]))
            .fillna(False)
            .astype(bool)
            .sum()
        )

        if max_adat > 1.0 or max_conflict > 1.0:
            podes_status = "FAIL"
            podes_msg = (
                f"BPS PODES 2024 flags material (>1% overlap) high-sensitivity village safeguards on project parcels "
                f"(max Hutan Adat village overlap={max_adat:.1f}%, mass conflict={max_conflict:.1f}%, "
                f"no official village boundary map={max_no_map:.1f}%, agri burning={max_burn:.1f}%, "
                f"forest fuelwood={max_fuel:.1f}%, karhutla={max_karhutla:.1f}%, 2023-2024 flood={max_flood:.1f}%; "
                f"Lembaga Adat={lembaga_cnt}/{len(national_diag_df)}, Tanah Kas Desa/ulayat={tkd_cnt}/{len(national_diag_df)}); "
                "mandatory customary/conflict FPIC & boundary verification required before validation."
            )
        elif (
            unmatched_podes > 0
            or max_adat > 0.0
            or max_conflict > 0.0
            or max_no_map > 0.0
            or max_burn > 0.0
            or max_fuel > 0.0
            or max_karhutla > 0.0
        ):
            podes_status = "WARN"
            podes_msg = (
                f"BPS PODES 2024 village screening flags active governance/leakage/hazard indicators or coverage gaps "
                f"(unmatched parcels={unmatched_podes}, missing official village map={max_no_map:.1f}%, "
                f"Hutan Adat={max_adat:.1f}%, mass conflict={max_conflict:.1f}%, agri burning={max_burn:.1f}%, "
                f"forest fuelwood={max_fuel:.1f}%, karhutla={max_karhutla:.1f}%, flood={max_flood:.1f}%)."
            )
        else:
            podes_status = "PASS"
            podes_msg = (
                "BPS PODES 2024 village screening matched all parcels with no reported village-map, Hutan Adat, "
                "agri-burning, forest-fuelwood, karhutla, or mass-conflict flags (still confirm via household FPIC)."
            )

        _add_check(
            "ST-04-PODES-VILLAGE-SAFEGUARDS",
            "BPS PODES 2024 village-level boundary clarity, Hutan Adat, agri burning, fuelwood, karhutla & social conflict",
            podes_status,
            {
                "bps_podes_2024_available": True,
                "unmatched_parcels": unmatched_podes,
                "max_no_official_village_map_pct": round(max_no_map, 2),
                "max_hutan_adat_village_pct": round(max_adat, 2),
                "max_agri_burning_village_pct": round(max_burn, 2),
                "max_fuelwood_from_forest_pct": round(max_fuel, 2),
                "max_flood_2023_24_pct": round(max_flood, 2),
                "max_karhutla_2023_24_pct": round(max_karhutla, 2),
                "max_mass_conflict_pct": round(max_conflict, 2),
                "parcels_with_lembaga_adat_ge_1pct_overlap": lembaga_cnt,
                "parcels_with_tanah_kas_desa_or_ulayat_ge_1pct_overlap": tkd_cnt,
            },
            {
                "require_bps_podes_2024_coverage": True,
                "fail_hutan_adat_or_mass_conflict_gt_pct": 1.0,
                "warn_hutan_adat_or_conflict_or_map_or_burning_or_fuelwood_or_karhutla_gt_pct": 0.0,
            },
            podes_msg,
        )

    return checks, flags
