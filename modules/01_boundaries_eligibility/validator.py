"""Module 01 core engine: VCS v5 Geolocation Validation, Peatland Screening Gate & VM0047 Eligibility.

Implements the Adversarial Twin-Track contract for Module 01:
1. Claim Artifact:
   - Internal parcel topology & equal-area CRS validation (`EPSG:6933` for area, `EPSG:32748`
     for local metric distances/compactness, `EPSG:4326` for VCS v5 export).
   - Strict Indonesia Mineral-Soil Peatland Screening Gate using PRIMS BRGM + KLHK KHG.
   - Optional pre-project forest-history eligibility screen. Default rule follows VM0047 v1.1
     (2025-05-14) Sec 4.4.1(1): exclude area-based land that was managed forest (for wood products)
     in the prior 10 years (managed-forest proxy layer); JRC TMF forest presence (classes 1/2/4)
     is reported and flagged for verification. A stricter `conservative_non_forest` playbook rule
     is available but is not a VM0047 v1.1 area-based requirement.
2. VVB Red-Team Stress-Test Artifact:
   - `ST-01-TOPOLOGY`: Invalid geometries, duplicates, overlaps, and slivers audit.
   - `ST-01-PEAT-EDGE`: Metric distance from eligible mineral parcels to nearest peat boundary.
   - `ST-01-PEAT-SOURCE-DRIFT`: Symmetric-difference disagreement between PRIMS BRGM and KLHK KHG.
   - `ST-01-FOREST-DEF-DRIFT`: Indonesia forest-definition drift (JRC TMF vs. loss-adjusted Hansen 30%).
   - `ST-01-FOREST-PRESENT-VERIFY-MANAGEMENT`: forest present in the window whose management
     history (wood products or not) must be verified.

NOTE:
- Internal topology checks + authoritative PRIMS BRGM / KLHK peatland screening are tagged
  `audit_ready` strictly for *internal parcel geometry & national peatland screening*; formal
  VCS v5 Registry submission still requires Registry cross-project overlap checks. The KML/KMZ
  geolocation file (folders, names and attribute tables of the Geolocation File Requirements v5.0)
  is built from Module 01 and 02 outputs by `scripts/export_geolocation_kml.py`.
- Whenever `GLOBAL_PEATMAP_FALLBACK` is used instead of PRIMS BRGM / KLHK KHG, OR whenever
  historical forest eligibility relies on medium-resolution satellite maps (JRC TMF / Hansen)
  without independent high-resolution visual interpretation or field evidence, `compliance_level`
  is automatically downgraded to `screening_proxy`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import CRS
from rasterio.mask import mask as rio_mask
from shapely import make_valid, remove_repeated_points
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.ops import unary_union

from vcsdmrv.schemas import build_twin_track_envelope, validate_against_schema

AREA_EPSILON_HA = 1e-4  # 1 m^2 tolerance to ignore touching edges

# JRC TMF AnnualChanges forest classes (JRC TMF Data Users Guide v2025, "Annual change collection"):
# 1 undisturbed TMF, 2 degraded TMF, 4 forest regrowth. Class 3 is "deforested land" (non-forest),
# 5 water, 6 other land cover.
JRC_TMF_FOREST_CLASSES: tuple[int, ...] = (1, 2, 4)

# KLHK national land-cover class used as a managed-forest (wood production) proxy.
KLHK_MANAGED_FOREST_CLASSES: tuple[str, ...] = ("Hutan Tanaman",)


@dataclass(frozen=True)
class TopologyAudit:
    """Results of VCS v5 boundary topology and geometry integrity audit."""

    cleaned_gdf_wgs84: gpd.GeoDataFrame
    all_valid_initially: bool
    self_intersections_count: int
    repaired_parcel_ids: list[str]
    duplicate_count: int
    overlap_count: int
    overlap_area_ha: float
    sliver_parcel_ids: list[str]
    total_area_ha: float


def _require_projected_crs(crs_str: str, param_name: str) -> None:
    """Assert that `crs_str` is a projected CRS (never geographic degrees)."""
    crs_obj = CRS.from_user_input(crs_str)
    if not crs_obj.is_projected:
        raise ValueError(
            f"{param_name}='{crs_str}' is not a projected CRS. "
            "Never compute polygon areas or metric distances in geographic degrees."
        )


def _extract_polygonal(geom: Any) -> Polygon | MultiPolygon:
    """Extract only polygonal parts from a GeometryCollection after make_valid()."""
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    if isinstance(geom, GeometryCollection):
        polys = [g for g in geom.geoms if isinstance(g, (Polygon, MultiPolygon)) and not g.is_empty]
        if len(polys) == 1:
            return polys[0]
        if len(polys) > 1:
            return unary_union(polys)
    raise ValueError(f"Non-polygonal geometry encountered: {getattr(geom, 'geom_type', type(geom))}")


def _sanitize_polygonal_series(geoms: gpd.GeoSeries) -> list[Polygon | MultiPolygon]:
    """Repair invalid reference/mask geometries safely via make_valid, keeping only polygonal parts.

    Degenerate LineString/Point artifacts created when external peat polygons touch an AOI
    clip boundary are dropped safely.
    """
    cleaned: list[Polygon | MultiPolygon] = []
    for geom in geoms:
        if geom is None or geom.is_empty:
            continue
        fixed = geom if geom.is_valid else make_valid(geom)
        if isinstance(fixed, (Polygon, MultiPolygon)):
            cleaned.append(fixed)
        elif isinstance(fixed, GeometryCollection):
            polys = [
                g for g in fixed.geoms if isinstance(g, (Polygon, MultiPolygon)) and not g.is_empty
            ]
            if polys:
                cleaned.append(polys[0] if len(polys) == 1 else unary_union(polys))
    return cleaned


def validate_vcs_boundaries(
    parcels_gdf: gpd.GeoDataFrame,
    *,
    parcel_id_col: str = "parcel_id",
    role_col: str = "role",
    equal_area_crs: str = "EPSG:6933",
    local_metric_crs: str = "EPSG:32748",
    submission_crs: str = "EPSG:4326",
    repair_topology: bool = True,
    sliver_area_ha: float = 0.25,
    sliver_compactness_threshold: float = 0.05,
) -> TopologyAudit:
    """Validate parcel geometries against internal VCS v5 geolocation checks.

    - Area & overlap math runs strictly in `equal_area_crs` (`EPSG:6933`).
    - Perimeter & Polsby-Popper compactness runs in `local_metric_crs` (`EPSG:32748`) to
      avoid cylindrical equal-area perimeter distortion near the equator.
    - Exported submission geometries are reprojected to `submission_crs` (`EPSG:4326`) and
      re-checked for validity.
    """
    _require_projected_crs(equal_area_crs, "equal_area_crs")
    _require_projected_crs(local_metric_crs, "local_metric_crs")

    if parcels_gdf.crs is None:
        raise ValueError("Input parcels GeoDataFrame has no CRS; cannot perform VCS v5 validation.")
    if parcels_gdf.empty:
        raise ValueError("Input parcels GeoDataFrame is empty.")
    if parcel_id_col not in parcels_gdf.columns:
        raise ValueError(f"Missing required parcel identifier column '{parcel_id_col}'.")
    if parcels_gdf[parcel_id_col].astype(str).duplicated().any():
        raise ValueError(f"Duplicate values detected in '{parcel_id_col}'; parcel IDs must be unique.")

    gdf = parcels_gdf.reset_index(drop=True).copy()
    if role_col not in gdf.columns:
        gdf[role_col] = "project_area"

    if gdf.geometry.isna().any() or gdf.geometry.is_empty.any():
        raise ValueError("Input parcels contain null or empty geometries.")

    # Strip consecutive repeated vertices for clean VCS v5 vertex hygiene
    gdf["geometry"] = [remove_repeated_points(g, tolerance=0.0) for g in gdf.geometry]

    invalid_mask = ~gdf.geometry.is_valid
    self_intersections_count = int(invalid_mask.sum())
    all_valid_initially = self_intersections_count == 0
    repaired_parcel_ids: list[str] = []

    if self_intersections_count > 0 and repair_topology:
        repaired_geoms = []
        for pid, geom, is_inv in zip(gdf[parcel_id_col], gdf.geometry, invalid_mask):
            if is_inv:
                repaired_geoms.append(_extract_polygonal(make_valid(geom)))
                repaired_parcel_ids.append(str(pid))
            else:
                repaired_geoms.append(_extract_polygonal(geom))
        gdf["geometry"] = repaired_geoms
    else:
        for geom in gdf.geometry:
            _extract_polygonal(geom if geom.is_valid else make_valid(geom))

    # Project strictly to equal-area CRS for area/overlap and local metric CRS for perimeter/compactness
    gdf_ea = gdf.to_crs(equal_area_crs)
    gdf_metric = gdf.to_crs(local_metric_crs)

    areas_m2 = gdf_ea.geometry.area
    perims_m = gdf_metric.geometry.length
    gdf_ea["area_ha"] = areas_m2 / 10000.0

    # Polsby-Popper compactness = 4 * pi * A / P^2 (using metric perimeter + equal-area A)
    compactness = [
        (4.0 * math.pi * a / (p * p)) if p > 0 else 0.0
        for a, p in zip(areas_m2, perims_m)
    ]
    gdf_ea["compactness"] = compactness

    sliver_mask = (gdf_ea["area_ha"] < sliver_area_ha) | (
        gdf_ea["compactness"] < sliver_compactness_threshold
    )
    sliver_parcel_ids = [str(pid) for pid in gdf_ea.loc[sliver_mask, parcel_id_col].tolist()]

    # Duplicate geometry detection (normalized WKB in equal-area CRS)
    normalized_wkb = [g.normalize().wkb for g in gdf_ea.geometry]
    duplicate_count = len(normalized_wkb) - len(set(normalized_wkb))

    # Pairwise inter-parcel overlap detection (unionized overlap area avoids triple-counting)
    overlap_count = 0
    overlap_geoms = []
    geoms_safe = [g if g.is_valid else _extract_polygonal(make_valid(g)) for g in gdf_ea.geometry]
    n = len(geoms_safe)
    for i in range(n):
        for j in range(i + 1, n):
            if not geoms_safe[i].intersects(geoms_safe[j]):
                continue
            inter = geoms_safe[i].intersection(geoms_safe[j])
            if (inter.area / 10000.0) > AREA_EPSILON_HA:
                overlap_count += 1
                overlap_geoms.append(inter)

    overlap_area_ha = (unary_union(overlap_geoms).area / 10000.0) if overlap_geoms else 0.0
    total_area_ha = float(gdf_ea["area_ha"].sum())

    cleaned_wgs84 = gdf_ea.to_crs(submission_crs)
    if repair_topology:
        reproj_invalid = ~cleaned_wgs84.geometry.is_valid
        if reproj_invalid.any():
            cleaned_wgs84["geometry"] = [
                _extract_polygonal(make_valid(g)) if inv else g
                for g, inv in zip(cleaned_wgs84.geometry, reproj_invalid)
            ]

    return TopologyAudit(
        cleaned_gdf_wgs84=cleaned_wgs84,
        all_valid_initially=all_valid_initially,
        self_intersections_count=self_intersections_count,
        repaired_parcel_ids=repaired_parcel_ids,
        duplicate_count=duplicate_count,
        overlap_count=overlap_count,
        overlap_area_ha=round(overlap_area_ha, 4),
        sliver_parcel_ids=sliver_parcel_ids,
        total_area_ha=round(total_area_ha, 4),
    )


def run_peatland_screening_gate(
    parcels_wgs84: gpd.GeoDataFrame,
    *,
    prims_brgm_gdf: gpd.GeoDataFrame | None = None,
    klhk_khg_gdf: gpd.GeoDataFrame | None = None,
    global_peat_fallback_gdf: gpd.GeoDataFrame | None = None,
    parcel_id_col: str = "parcel_id",
    role_col: str = "role",
    equal_area_crs: str = "EPSG:6933",
    local_metric_crs: str = "EPSG:32748",
    max_peat_overlap_pct: float = 0.0,
    peat_edge_buffer_m: float = 250.0,
) -> tuple[gpd.GeoDataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Run the mandatory Indonesia Mineral-Soil Peatland Screening Gate.

    Sanitizes peatland source polygons, intersects in `equal_area_crs`, computes nearest-peat
    edge distances in `local_metric_crs`, excludes peat-overlapping parcels from mineral-soil
    ARR eligibility, and tests both edge proximity and PRIMS-vs-KLHK symmetric-difference drift.

    NOTE: If only `GLOBAL_PEATMAP_FALLBACK` is supplied without PRIMS BRGM / KLHK KHG, the
    caller MUST tag module output as `screening_proxy` (non-authoritative global fallback).
    """
    _require_projected_crs(equal_area_crs, "equal_area_crs")
    _require_projected_crs(local_metric_crs, "local_metric_crs")

    sources: dict[str, gpd.GeoDataFrame] = {}
    if prims_brgm_gdf is not None and not prims_brgm_gdf.empty:
        sources["PRIMS_BRGM"] = prims_brgm_gdf
    if klhk_khg_gdf is not None and not klhk_khg_gdf.empty:
        sources["KLHK_KHG"] = klhk_khg_gdf
    if not sources and global_peat_fallback_gdf is not None and not global_peat_fallback_gdf.empty:
        sources["GLOBAL_PEATMAP_FALLBACK"] = global_peat_fallback_gdf

    if not sources:
        raise ValueError(
            "Peatland Screening Gate requires at least one non-empty peatland dataset "
            "(PRIMS BRGM, KLHK KHG, or global peatland fallback)."
        )

    base_gdf = parcels_wgs84.reset_index(drop=True).copy()
    parcels_ea = base_gdf.to_crs(equal_area_crs)
    parcels_metric = base_gdf.to_crs(local_metric_crs)
    raw_areas_ha = (parcels_ea.geometry.area / 10000.0).to_numpy(dtype=float)

    source_unions_ea: dict[str, Any] = {}
    source_unions_metric: dict[str, Any] = {}
    for name, src_gdf in sources.items():
        if src_gdf.crs is None:
            raise ValueError(f"Peatland source '{name}' has no CRS defined.")
        cleaned_ea = _sanitize_polygonal_series(src_gdf.to_crs(equal_area_crs).geometry)
        cleaned_m = _sanitize_polygonal_series(src_gdf.to_crs(local_metric_crs).geometry)
        source_unions_ea[name] = unary_union(cleaned_ea)
        source_unions_metric[name] = unary_union(cleaned_m)

    combined_peat_ea = unary_union(list(source_unions_ea.values()))
    combined_peat_metric = unary_union(list(source_unions_metric.values()))
    sym_diff_ea = (
        source_unions_ea["PRIMS_BRGM"].symmetric_difference(source_unions_ea["KLHK_KHG"])
        if ("PRIMS_BRGM" in source_unions_ea and "KLHK_KHG" in source_unions_ea)
        else None
    )

    peat_overlap_ha_raw: list[float] = []
    peat_overlap_pct_list: list[float] = []
    dist_to_peat_m_list: list[float] = []
    eligible_list: list[bool] = []
    original_roles: list[str] = []
    new_roles: list[str] = []
    exclusion_reasons: list[str | None] = []
    excluded_ids: list[str] = []
    source_disagreement_ha = 0.0

    for geom_ea, geom_m, pid, role, area_ha in zip(
        parcels_ea.geometry,
        parcels_metric.geometry,
        base_gdf[parcel_id_col].astype(str),
        base_gdf[role_col].astype(str),
        raw_areas_ha,
    ):
        safe_ea = geom_ea if geom_ea.is_valid else _extract_polygonal(make_valid(geom_ea))
        safe_m = geom_m if geom_m.is_valid else _extract_polygonal(make_valid(geom_m))

        ov_ha = safe_ea.intersection(combined_peat_ea).area / 10000.0
        if ov_ha <= AREA_EPSILON_HA:
            ov_ha = 0.0
        ov_pct = min(100.0, (100.0 * ov_ha / area_ha)) if area_ha > 0 else 0.0
        dist_m = float(safe_m.distance(combined_peat_metric))

        if sym_diff_ea is not None:
            source_disagreement_ha += safe_ea.intersection(sym_diff_ea).area / 10000.0

        original_roles.append(role)
        if ov_pct > max_peat_overlap_pct:
            eligible_list.append(False)
            new_roles.append("excluded_peat")
            exclusion_reasons.append(
                f"Peatland Screening Gate overlap ({ov_pct:.2f}% / {ov_ha:.2f} ha) via {', '.join(sources)}"
            )
            excluded_ids.append(pid)
        else:
            eligible_list.append(True)
            new_roles.append(role)
            exclusion_reasons.append(None)

        peat_overlap_ha_raw.append(ov_ha)
        peat_overlap_pct_list.append(round(ov_pct, 4))
        dist_to_peat_m_list.append(round(dist_m, 2))

    out_gdf = base_gdf.copy()
    out_gdf["area_ha"] = np.round(raw_areas_ha, 4)
    out_gdf["original_role"] = original_roles
    out_gdf[role_col] = new_roles
    out_gdf["peat_overlap_ha"] = [round(v, 4) for v in peat_overlap_ha_raw]
    out_gdf["peat_overlap_pct"] = peat_overlap_pct_list
    out_gdf["dist_to_peat_m"] = dist_to_peat_m_list
    out_gdf["eligible_mineral_arr"] = eligible_list
    out_gdf["exclusion_reason"] = exclusion_reasons

    # Unrounded totals clamped cleanly to [0, 100] to avoid schema overflow on 100%-peat AOIs
    total_area_ha_raw = float(np.sum(raw_areas_ha))
    total_peat_ov_ha_raw = float(sum(peat_overlap_ha_raw))
    total_peat_ov_pct = (
        round(min(100.0, 100.0 * total_peat_ov_ha_raw / total_area_ha_raw), 4)
        if total_area_ha_raw > 0
        else 0.0
    )

    gate_summary = {
        "sources_checked": list(sources.keys()),
        "peat_overlap_detected": total_peat_ov_ha_raw > 0.0,
        "peat_overlap_area_ha": round(total_peat_ov_ha_raw, 4),
        "peat_overlap_pct": total_peat_ov_pct,
        "excluded_parcel_ids": excluded_ids,
    }

    eligible_dists = [d for d, elig in zip(dist_to_peat_m_list, eligible_list) if elig]
    if not eligible_dists:
        edge_check = {
            "check_id": "ST-01-PEAT-EDGE",
            "attack_vector": f"Peatland hydrological edge/subsidence proximity (< {peat_edge_buffer_m:.0f} m)",
            "status": "FAIL",
            "observed_value": None,
            "threshold": peat_edge_buffer_m,
            "interpretation": (
                "Zero eligible mineral parcels remain after Peatland Screening Gate; "
                "mineral-soil VM0047 ARR is inapplicable to this AOI."
            ),
        }
    else:
        min_eligible_dist_m = min(eligible_dists)
        edge_status = "PASS" if min_eligible_dist_m >= peat_edge_buffer_m else "WARN"
        edge_check = {
            "check_id": "ST-01-PEAT-EDGE",
            "attack_vector": f"Peatland hydrological edge/subsidence proximity (< {peat_edge_buffer_m:.0f} m)",
            "status": edge_status,
            "observed_value": round(min_eligible_dist_m, 2),
            "threshold": peat_edge_buffer_m,
            "interpretation": (
                "All eligible mineral parcels lie beyond the peatland proximity warning buffer."
                if edge_status == "PASS"
                else f"Nearest eligible mineral parcel is {min_eligible_dist_m:.1f} m from peatland; "
                "flag for VVB soil-auger verification of mineral-vs-organic boundary."
            ),
        }

    stress_checks = [edge_check]

    if sym_diff_ea is not None:
        disagreement_pct = (
            100.0 * source_disagreement_ha / total_area_ha_raw if total_area_ha_raw > 0 else 0.0
        )
        drift_status = "PASS" if disagreement_pct <= 2.0 else "WARN"
        stress_checks.append(
            {
                "check_id": "ST-01-PEAT-SOURCE-DRIFT",
                "attack_vector": "PRIMS BRGM vs. KLHK KHG symmetric-difference peatland footprint disagreement",
                "status": drift_status,
                "observed_value": round(disagreement_pct, 3),
                "threshold": 2.0,
                "interpretation": (
                    "PRIMS BRGM and KLHK KHG peatland footprints agree within 2% of total AOI area."
                    if drift_status == "PASS"
                    else f"PRIMS BRGM and KLHK KHG diverge across {disagreement_pct:.2f}% ({source_disagreement_ha:.2f} ha) "
                    "symmetric difference; conservative union exclusion applied, flag boundary for VVB ground check."
                ),
            }
        )

    return out_gdf, gate_summary, stress_checks


def screen_historical_forest_eligibility(
    parcels_wgs84: gpd.GeoDataFrame,
    *,
    jrc_tmf_raster_path: Path,
    hansen_comparison_raster_path: Path | None = None,
    jrc_forest_classes: tuple[int, ...] = JRC_TMF_FOREST_CLASSES,
    hansen_forest_threshold: int = 30,
    max_historical_forest_pct: float = 10.0,
    max_peat_overlap_pct: float = 0.0,
    managed_forest_gdf: gpd.GeoDataFrame | None = None,
    max_managed_forest_pct: float = 0.0,
    eligibility_rule: str = "vm0047_v1_1_area_based",
    equal_area_crs: str = "EPSG:6933",
) -> tuple[gpd.GeoDataFrame, list[dict[str, Any]]]:
    """Screen pre-project forest history for VM0047 eligibility and test forest-definition drift.

    Two rules are available (`eligibility_rule`):

    * ``"vm0047_v1_1_area_based"`` (default). VM0047 v1.1 (2025-05-14) Section 4.4.1(1) excludes
      area-based project land that "met the definition of managed forest at any point in the
      10-year period" before the start date; "managed forest" (Section 3) is forest land managed
      for wood products. Forest that was NOT so managed is not excluded (v1.1 allows enhancement of
      existing forest). The parcel is excluded when it overlaps `managed_forest_gdf` by more than
      `max_managed_forest_pct`. JRC TMF forest presence is reported, and flagged for verification,
      but does not by itself exclude the parcel.
    * ``"conservative_non_forest"``. A stricter PLAYBOOK choice, not a VM0047 v1.1 area-based
      requirement: exclude parcels whose JRC TMF ever-forest share exceeds
      `max_historical_forest_pct`. (The "<10% pre-existing woody cover" test in VM0047 applies to
      the census-based approach, Section 4.3(8).)

    JRC TMF `AnnualChanges` classes (JRC TMF Data Users Guide v2025, "Annual change collection"):
    1 undisturbed TMF, 2 degraded TMF, 3 deforested land, 4 forest regrowth, 5 water, 6 other land
    cover. Class 3 is NON-forest, so the forest set is (1, 2, 4). A pixel counts as forested in the
    window if ANY valid annual band is in `jrc_forest_classes`.

    NOTE:
    - Raster-only screening is `screening_proxy` and MUST NOT be claimed as issuance-ready
      compliance without high-resolution visual interpretation (e.g., Planet NICFI) or field plots.
    - `managed_forest_gdf` is a proxy: national land cover such as KLHK `Hutan Tanaman` is a single
      snapshot, not 10-year management records. Management history must be verified from
      concession, harvest and land-use records.
    - Parcels with 0 valid pixels or outside the raster extent are marked conservatively as
      `NaN` / ineligible (never silently treated as 0% forest).
    - `hansen_comparison_raster_path` should represent loss-adjusted pre-project tree cover so
      pre-2014 clearing is not conflated with monoculture plantation drift.
    """
    if eligibility_rule not in ("vm0047_v1_1_area_based", "conservative_non_forest"):
        raise ValueError(f"Unknown eligibility_rule: {eligibility_rule!r}")
    out_gdf = parcels_wgs84.reset_index(drop=True).copy()
    jrc_pcts: list[float] = []
    hansen_pcts: list[float | None] = []
    nodata_parcel_ids: list[str] = []

    with rasterio.open(jrc_tmf_raster_path) as jrc_src:
        if jrc_src.crs is None:
            raise ValueError("JRC TMF raster has no CRS defined.")
        parcels_jrc = out_gdf.to_crs(jrc_src.crs)
        for pid, geom in zip(out_gdf["parcel_id"].astype(str), parcels_jrc.geometry):
            try:
                arr, _ = rio_mask(jrc_src, [geom], crop=True, filled=False)
            except ValueError:
                jrc_pcts.append(float("nan"))
                nodata_parcel_ids.append(pid)
                continue

            # MaskedArray shape: (bands, H, W). Reduce conservatively across all annual bands.
            valid_mask = ~np.ma.getmaskarray(arr)
            if jrc_src.nodata is not None:
                valid_mask = valid_mask & (arr.data != jrc_src.nodata)
            any_valid_px = np.any(valid_mask, axis=0)
            total_valid_px = int(any_valid_px.sum())
            if total_valid_px == 0:
                jrc_pcts.append(float("nan"))
                nodata_parcel_ids.append(pid)
            else:
                in_forest = np.isin(arr.data, jrc_forest_classes) & valid_mask
                ever_forest_px = np.any(in_forest, axis=0) & any_valid_px
                jrc_pcts.append(round(100.0 * float(ever_forest_px.sum()) / float(total_valid_px), 2))

    if hansen_comparison_raster_path is not None:
        with rasterio.open(hansen_comparison_raster_path) as han_src:
            if han_src.crs is None:
                raise ValueError("Hansen comparison raster has no CRS defined.")
            parcels_han = out_gdf.to_crs(han_src.crs)
            for geom in parcels_han.geometry:
                try:
                    arr, _ = rio_mask(han_src, [geom], crop=True, filled=False)
                except ValueError:
                    hansen_pcts.append(float("nan"))
                    continue
                valid_mask = ~np.ma.getmaskarray(arr)
                if han_src.nodata is not None:
                    valid_mask = valid_mask & (arr.data != han_src.nodata)
                any_valid_px = np.any(valid_mask, axis=0)
                total_valid_px = int(any_valid_px.sum())
                if total_valid_px == 0:
                    hansen_pcts.append(float("nan"))
                else:
                    tree_px = np.any((arr.data >= hansen_forest_threshold) & valid_mask, axis=0) & any_valid_px
                    hansen_pcts.append(round(100.0 * float(tree_px.sum()) / float(total_valid_px), 2))
    else:
        hansen_pcts = [None] * len(out_gdf)

    out_gdf["jrc_tmf_forest_pct"] = jrc_pcts
    if hansen_comparison_raster_path is not None:
        out_gdf["hansen_tree_cover_pct"] = hansen_pcts

    # Managed-forest overlap (VM0047 v1.1 Section 4.4.1(1) proxy), computed in equal-area CRS.
    managed_pcts: list[float | None]
    if managed_forest_gdf is not None and len(managed_forest_gdf):
        mf = managed_forest_gdf.to_crs(equal_area_crs)
        mf_union = mf.geometry.union_all() if hasattr(mf.geometry, "union_all") else mf.geometry.unary_union
        parcels_ea = out_gdf.to_crs(equal_area_crs)
        managed_pcts = [
            round(100.0 * float(g.intersection(mf_union).area) / float(g.area), 2) if g.area > 0 else 0.0
            for g in parcels_ea.geometry
        ]
    else:
        managed_pcts = [None] * len(out_gdf)
    out_gdf["managed_forest_proxy_pct"] = managed_pcts

    eligible = list(out_gdf["eligible_mineral_arr"])
    reasons = list(out_gdf["exclusion_reason"])
    forest_present_ids: list[str] = []
    for idx, pct in enumerate(jrc_pcts):
        if not eligible[idx]:
            continue
        pid = str(out_gdf.loc[idx, "parcel_id"])
        if math.isnan(pct):
            eligible[idx] = False
            reasons[idx] = (
                "JRC TMF historical eligibility indeterminate (all-NoData or outside raster extent); "
                "conservatively marked ineligible pending high-res verification."
            )
            continue
        mpct = managed_pcts[idx]
        if mpct is not None and mpct > max_managed_forest_pct:
            eligible[idx] = False
            reasons[idx] = (
                f"Overlaps a managed-forest proxy ({mpct:.2f}% of parcel); VM0047 v1.1 Sec 4.4.1(1) "
                "excludes land that was managed forest (for wood products) in the prior 10 years. "
                "Verify management records."
            )
            continue
        if pct > max_historical_forest_pct:
            if eligibility_rule == "conservative_non_forest":
                eligible[idx] = False
                reasons[idx] = (
                    f"JRC TMF forest presence ({pct:.2f}%, classes {jrc_forest_classes}) exceeds the "
                    f"playbook's conservative non-forest screen ({max_historical_forest_pct:.1f}%); "
                    "this is stricter than VM0047 v1.1 for the area-based approach."
                )
            else:
                forest_present_ids.append(pid)

    out_gdf["eligible_mineral_arr"] = eligible
    out_gdf["exclusion_reason"] = reasons

    stress_checks: list[dict[str, Any]] = []
    if eligibility_rule == "vm0047_v1_1_area_based":
        stress_checks.append(
            {
                "check_id": "ST-01-FOREST-PRESENT-VERIFY-MANAGEMENT",
                "attack_vector": (
                    "Forest present in the 10-year window: was it managed for wood products "
                    "(VM0047 v1.1 Sec 4.4.1(1))?"
                ),
                "status": "WARN" if forest_present_ids else "PASS",
                "observed_value": forest_present_ids,
                "threshold": max_historical_forest_pct,
                "interpretation": (
                    f"{len(forest_present_ids)} eligible parcel(s) have >{max_historical_forest_pct:.0f}% JRC TMF "
                    "forest (classes 1/2/4) in the window. Under VM0047 v1.1 this does not exclude them unless "
                    "the forest was managed for wood products; VVB will ask for management records. "
                    + (
                        "No managed-forest layer was supplied, so management could not be screened."
                        if managed_forest_gdf is None
                        else "The managed-forest proxy is a single land-cover snapshot, not 10-year records."
                    )
                    if forest_present_ids
                    else "No eligible parcel has material JRC TMF forest presence in the window."
                ),
            }
        )
    if nodata_parcel_ids:
        stress_checks.append(
            {
                "check_id": "ST-01-FOREST-NODATA",
                "attack_vector": "Missing or out-of-extent historical forest raster coverage",
                "status": "WARN",
                "observed_value": nodata_parcel_ids,
                "threshold": [],
                "interpretation": (
                    f"{len(nodata_parcel_ids)} parcel(s) had zero valid JRC TMF pixels "
                    f"({nodata_parcel_ids}) and were conservatively excluded pending verification."
                ),
            }
        )

    if hansen_comparison_raster_path is not None:
        # Compare the two forest maps directly (independent of the eligibility rule): area of
        # non-peat parcels each map calls non-forest (forest share <= max_historical_forest_pct).
        non_peat = out_gdf["peat_overlap_pct"] <= max_peat_overlap_pct
        jrc_nonforest_mask = (
            non_peat
            & out_gdf["jrc_tmf_forest_pct"].notna()
            & (out_gdf["jrc_tmf_forest_pct"] <= max_historical_forest_pct)
        )
        jrc_elig_ha = float(out_gdf.loc[jrc_nonforest_mask, "area_ha"].sum())
        hansen_elig_mask = (
            non_peat
            & out_gdf["hansen_tree_cover_pct"].notna()
            & (out_gdf["hansen_tree_cover_pct"] <= max_historical_forest_pct)
        )
        hansen_elig_ha = float(out_gdf.loc[hansen_elig_mask, "area_ha"].sum())
        denom = max(jrc_elig_ha, hansen_elig_ha, 1e-6)
        drift_pct = round(100.0 * abs(jrc_elig_ha - hansen_elig_ha) / denom, 2)
        status = "PASS" if drift_pct <= 10.0 else "WARN"
        stress_checks.append(
            {
                "check_id": "ST-01-FOREST-DEF-DRIFT",
                "attack_vector": "Indonesia forest-definition drift (JRC TMF vs. Hansen 30% tree cover monoculture trap)",
                "status": status,
                "observed_value": drift_pct,
                "threshold": 10.0,
                "interpretation": (
                    f"JRC TMF ({jrc_elig_ha:.1f} ha) and Hansen ({hansen_elig_ha:.1f} ha) agree within {drift_pct:.1f}%."
                    if status == "PASS"
                    else f"Non-forest (non-peat) parcel area diverges by {drift_pct:.1f}% (JRC TMF={jrc_elig_ha:.1f} ha vs. "
                    f"Hansen={hansen_elig_ha:.1f} ha), indicating likely oil palm/rubber/pulpwood monoculture "
                    "confusion; verify against KLHK land cover and high-res Planet NICFI."
                ),
            }
        )

    return out_gdf, stress_checks


def run_module_01(
    parcels_gdf: gpd.GeoDataFrame,
    *,
    project_id: str,
    prims_brgm_gdf: gpd.GeoDataFrame | None = None,
    klhk_khg_gdf: gpd.GeoDataFrame | None = None,
    global_peat_fallback_gdf: gpd.GeoDataFrame | None = None,
    jrc_tmf_raster_path: Path | None = None,
    hansen_comparison_raster_path: Path | None = None,
    equal_area_crs: str = "EPSG:6933",
    local_metric_crs: str = "EPSG:32748",
    submission_crs: str = "EPSG:4326",
    peat_edge_buffer_m: float = 250.0,
    max_peat_overlap_pct: float = 0.0,
    repair_topology: bool = True,
    output_dir: Path | None = None,
    managed_forest_gdf: gpd.GeoDataFrame | None = None,
    eligibility_rule: str = "vm0047_v1_1_area_based",
    soilgrids_raster_path: Path | None = None,
) -> dict[str, Any]:
    """Execute full Module 01 Twin-Track pipeline and optionally write validated outputs.

    `soilgrids_raster_path` (optional) adds a status-neutral SoilGrids 2.0 diagnostic to the claim metrics:
    whether the global soil map separates the mapped PRIMS/KLHK peat from mineral soil, and whether its
    0-30 cm stock agrees with the stock rebuilt from its own layers. It never changes eligibility.
    """
    topo = validate_vcs_boundaries(
        parcels_gdf,
        equal_area_crs=equal_area_crs,
        local_metric_crs=local_metric_crs,
        submission_crs=submission_crs,
        repair_topology=repair_topology,
    )

    gated_gdf, gate_summary, peat_checks = run_peatland_screening_gate(
        topo.cleaned_gdf_wgs84,
        prims_brgm_gdf=prims_brgm_gdf,
        klhk_khg_gdf=klhk_khg_gdf,
        global_peat_fallback_gdf=global_peat_fallback_gdf,
        equal_area_crs=equal_area_crs,
        local_metric_crs=local_metric_crs,
        max_peat_overlap_pct=max_peat_overlap_pct,
        peat_edge_buffer_m=peat_edge_buffer_m,
    )

    forest_checks: list[dict[str, Any]] = []
    used_raster_proxy = False
    if jrc_tmf_raster_path is not None:
        used_raster_proxy = True
        gated_gdf, forest_checks = screen_historical_forest_eligibility(
            gated_gdf,
            jrc_tmf_raster_path=jrc_tmf_raster_path,
            hansen_comparison_raster_path=hansen_comparison_raster_path,
            max_peat_overlap_pct=max_peat_overlap_pct,
            managed_forest_gdf=managed_forest_gdf,
            eligibility_rule=eligibility_rule,
            equal_area_crs=equal_area_crs,
        )

    used_global_peat_fallback = "GLOBAL_PEATMAP_FALLBACK" in gate_summary["sources_checked"]

    topo_clean = (
        topo.all_valid_initially
        and topo.overlap_count == 0
        and topo.duplicate_count == 0
        and len(topo.sliver_parcel_ids) == 0
    )
    topo_status = (
        "PASS"
        if topo_clean
        else ("FAIL" if (topo.overlap_count > 0 or topo.duplicate_count > 0) else "WARN")
    )
    topo_check = {
        "check_id": "ST-01-TOPOLOGY",
        "attack_vector": "VCS v5 geolocation integrity (self-intersections, duplicates, overlaps, slivers)",
        "status": topo_status,
        "observed_value": {
            "self_intersections": topo.self_intersections_count,
            "overlaps": topo.overlap_count,
            "slivers": len(topo.sliver_parcel_ids),
            "duplicates": topo.duplicate_count,
        },
        "threshold": {"self_intersections": 0, "overlaps": 0, "slivers": 0, "duplicates": 0},
        "interpretation": (
            "All input parcels passed internal VCS v5 topology validation with zero repairs needed."
            if topo_status == "PASS"
            else f"Detected {topo.self_intersections_count} invalid geometries (repaired={topo.repaired_parcel_ids}), "
            f"{topo.duplicate_count} duplicates, {topo.overlap_count} overlaps ({topo.overlap_area_ha} ha), "
            f"and {len(topo.sliver_parcel_ids)} slivers."
        ),
    }

    # Verra compliance honesty: never claim audit_ready when using global proxies, raster-only
    # forest screens, or when topology has blocking FAILs; only cite VM0047-Applicability-NonForest
    # when historical forest screening actually ran.
    compliance_level = (
        "screening_proxy"
        if (used_raster_proxy or used_global_peat_fallback or topo_status == "FAIL")
        else "audit_ready"
    )
    verra_clauses = ["VCS-v5-GeoReq-CRS", "VCS-v5-GeoReq-Topology"]
    if used_raster_proxy:
        verra_clauses.append(
            "VM0047-v1.1-4.4.1(1)-ManagedForest"
            if eligibility_rule == "vm0047_v1_1_area_based"
            else "Playbook-Conservative-NonForest-Screen"
        )

    all_stress_checks = [topo_check, *peat_checks, *forest_checks]
    vvb_flags = [
        f"[{c['check_id']}] {c['interpretation']}"
        for c in all_stress_checks
        if c["status"] in ("WARN", "FAIL")
    ]

    parcel_records = [
        {
            "parcel_id": str(row["parcel_id"]),
            "role": str(row["role"]),
            "area_ha": float(row["area_ha"]),
            "eligible_mineral_arr": bool(row["eligible_mineral_arr"]),
            "exclusion_reason": (
                None if pd.isna(row["exclusion_reason"]) else str(row["exclusion_reason"])
            ),
        }
        for _, row in gated_gdf.iterrows()
    ]

    boundary_claim = {
        "project_id": project_id,
        "submission_crs": submission_crs,
        "equal_area_crs": equal_area_crs,
        "compliance_level": compliance_level,
        "verra_clauses": verra_clauses,
        "topology_validation": {
            "all_valid": topo.all_valid_initially,
            "self_intersections_count": topo.self_intersections_count,
            "overlap_count": topo.overlap_count,
            "sliver_count": len(topo.sliver_parcel_ids),
            "total_area_ha": topo.total_area_ha,
        },
        "peatland_screening_gate": gate_summary,
        "parcels": parcel_records,
    }
    validate_against_schema(boundary_claim, "boundary_schema.json")

    eligible_area_ha = round(
        float(gated_gdf.loc[gated_gdf["eligible_mineral_arr"], "area_ha"].sum()), 4
    )
    excluded_peat_count = len(gate_summary["excluded_parcel_ids"])
    excluded_forest_count = int(
        ((~gated_gdf["eligible_mineral_arr"]) & (gated_gdf["role"] != "excluded_peat")).sum()
    )
    area_by_role = {
        str(k): round(float(v), 4)
        for k, v in gated_gdf.groupby("role")["area_ha"].sum().items()
    }

    assumptions = [
        f"Area math computed strictly in {equal_area_crs}; edge distances & compactness computed in {local_metric_crs}.",
        f"Peatland Screening Gate applied strictly (max_peat_overlap_pct={max_peat_overlap_pct}%) using {gate_summary['sources_checked']}.",
        "NOTE: Internal parcel topology checks do not replace Verra Registry cross-project overlap verification. The VCS v5 KML/KMZ geolocation file is written by scripts/export_geolocation_kml.py after Modules 01 and 02 run.",
    ]
    if used_global_peat_fallback:
        assumptions.append(
            "NOTE: GLOBAL_PEATMAP_FALLBACK was used instead of authoritative PRIMS BRGM / KLHK KHG; "
            "compliance_level downgraded to screening_proxy."
        )
    if used_raster_proxy:
        assumptions.append(
            f"NOTE: Forest-history screening (rule={eligibility_rule}) uses medium-resolution JRC TMF "
            "(forest = classes 1/2/4) and, if supplied, a land-cover managed-forest proxy; management "
            "records plus high-resolution interpretation (e.g., Planet NICFI) or field evidence are "
            "required for issuance-ready VM0047 audit."
        )

    summary_parts = [
        f"Validated {len(gated_gdf)} parcels ({topo.total_area_ha:.2f} ha total); "
        f"{eligible_area_ha:.2f} ha eligible for mineral-soil VM0047 ARR",
        f"excluded {excluded_peat_count} peatland parcel(s)",
    ]
    if used_raster_proxy:
        summary_parts.append(f"excluded {excluded_forest_count} managed-forest/forest-history/NoData parcel(s)")

    soilgrids_diag = None
    if soilgrids_raster_path is not None and Path(soilgrids_raster_path).exists():
        from vcsdmrv.soilgrids import soilgrids_diagnostic

        peat_parts = [g.to_crs("EPSG:4326") for g in (prims_brgm_gdf, klhk_khg_gdf) if g is not None and not g.empty]
        peat_union = gpd.GeoDataFrame(geometry=pd.concat([g.geometry for g in peat_parts]), crs="EPSG:4326") if peat_parts else None
        soilgrids_diag = soilgrids_diagnostic(Path(soilgrids_raster_path), peat_gdf=peat_union)

    twin_track = build_twin_track_envelope(
        module_id="01_boundaries_eligibility",
        project_id=project_id,
        compliance_level=compliance_level,
        verra_clauses=verra_clauses,
        claim_summary="; ".join(summary_parts) + ".",
        claim_metrics={
            "total_area_ha": topo.total_area_ha,
            "eligible_mineral_arr_ha": eligible_area_ha,
            "area_by_role_ha": area_by_role,
            "peat_overlap_area_ha": gate_summary["peat_overlap_area_ha"],
            "excluded_peat_count": excluded_peat_count,
            "excluded_forest_count": excluded_forest_count,
            "repaired_topology_count": len(topo.repaired_parcel_ids),
            **({"soilgrids_diagnostic": soilgrids_diag} if soilgrids_diag else {}),
        },
        assumptions=assumptions,
        stress_checks=all_stress_checks,
        vvb_priority_flags=vvb_flags,
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        gated_gdf.to_file(output_dir / "validated_boundaries_wgs84.geojson", driver="GeoJSON")
        gated_gdf.to_parquet(output_dir / "validated_boundaries.parquet", compression="zstd", index=False)
        (output_dir / "claim_boundary_summary.json").write_text(
            json.dumps(boundary_claim, indent=2) + "\n", encoding="utf-8"
        )
        (output_dir / "twin_track_report.json").write_text(
            json.dumps(twin_track, indent=2) + "\n", encoding="utf-8"
        )

    return {
        "validated_gdf": gated_gdf,
        "boundary_claim": boundary_claim,
        "twin_track": twin_track,
    }
