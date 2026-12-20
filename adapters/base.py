"""Country-agnostic Socio-Economic & Safeguards Adapter base contract and global fallback.

NOTE (Verra VCS v5 / VMD0054 / Safeguards Honesty):
GIS socio-economic adapters emit ``forensic_signal`` screening records conforming to
``config/schemas/socio_adapter_schema.json``. They NEVER substitute for ground-based
VMD0054 pre-project land-use / foregone-production surveys, legal title/BPN due
diligence, or Free, Prior, and Informed Consent (FPIC) documentation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.windows
from rasterio.mask import mask as rasterio_mask
from shapely.geometry import GeometryCollection, MultiLineString, MultiPolygon, box
from shapely.ops import unary_union
from shapely.validation import make_valid


def sanitize_geometries(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Repair invalid geometries and drop empty/null rows; fail closed on missing CRS."""
    if gdf is None or gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    out = gdf.copy()
    if out.crs is None:
        raise ValueError(
            "Input GeoDataFrame has no CRS metadata; refusing silent EPSG:4326 assumption."
        )
    out = out[out.geometry.notna() & (~out.geometry.is_empty)].copy()
    if out.empty:
        return out
    invalid = ~out.geometry.is_valid
    if invalid.any():
        out.loc[invalid, "geometry"] = out.loc[invalid, "geometry"].apply(make_valid)
    return out[out.geometry.notna() & (~out.geometry.is_empty)].copy()


def extract_homogeneous_geometries(
    gdf: gpd.GeoDataFrame | None,
    target_dim: str,
) -> gpd.GeoDataFrame | None:
    """Extract strictly polygonal (`'polygon'`) or lineal (`'line'`) members from mixed geometries."""
    if gdf is None or gdf.empty:
        return None
    if target_dim not in ("polygon", "line"):
        raise ValueError(f"target_dim must be 'polygon' or 'line', got '{target_dim}'.")
    target_types = ("Polygon", "MultiPolygon") if target_dim == "polygon" else ("LineString", "MultiLineString")

    def _extract(geom: Any) -> Any | None:
        if geom is None or geom.is_empty:
            return None
        if geom.geom_type in target_types:
            return geom
        if isinstance(geom, GeometryCollection):
            parts = [g for g in geom.geoms if g.geom_type in target_types and not g.is_empty]
            if not parts:
                return None
            if len(parts) == 1:
                return parts[0]
            if target_dim == "polygon":
                flat = [p for g in parts for p in (g.geoms if g.geom_type == "MultiPolygon" else [g])]
                return MultiPolygon(flat)
            flat_l = [l for g in parts for l in (g.geoms if g.geom_type == "MultiLineString" else [g])]
            return MultiLineString(flat_l)
        return None

    out = gdf.copy()
    out["geometry"] = out.geometry.apply(_extract)
    out = out[out.geometry.notna() & (~out.geometry.is_empty)].copy()
    return out if not out.empty else None


def dissolved_overlap_pct(
    unit_geom_ea: Any,
    overlay_gdf_ea: gpd.GeoDataFrame | None,
) -> float:
    """Compute exact percentage [0, 100] of `unit_geom_ea` covered by union of `overlay_gdf_ea`.

    Requires `overlay_gdf_ea` to be in a projected (non-geographic) equal-area CRS and uses
    dissolved polygonal unions so overlapping registry polygons never double-count above 100%.
    """
    if unit_geom_ea is None or unit_geom_ea.is_empty or unit_geom_ea.area <= 0.0:
        return 0.0
    if overlay_gdf_ea is None or overlay_gdf_ea.empty:
        return 0.0
    if overlay_gdf_ea.crs is None or overlay_gdf_ea.crs.is_geographic:
        raise ValueError(
            f"dissolved_overlap_pct requires a projected equal-area CRS, got {overlay_gdf_ea.crs}."
        )
    poly_overlay = extract_homogeneous_geometries(overlay_gdf_ea, "polygon")
    if poly_overlay is None or poly_overlay.empty:
        return 0.0
    candidates = poly_overlay[poly_overlay.intersects(unit_geom_ea)]
    if candidates.empty:
        return 0.0
    union_geom = unary_union(candidates.geometry.values)
    inter = unit_geom_ea.intersection(union_geom)
    pct = 100.0 * float(inter.area) / float(unit_geom_ea.area)
    return round(float(np.clip(pct, 0.0, 100.0)), 2)


def min_distance_to_network_m(
    unit_geom_metric: Any,
    network_union_metric: Any | None,
) -> float | None:
    """Minimum Euclidean distance (meters) in metric CRS from a polygon to a line network."""
    if unit_geom_metric is None or unit_geom_metric.is_empty or network_union_metric is None:
        return None
    if getattr(network_union_metric, "is_empty", True):
        return None
    dist = float(unit_geom_metric.distance(network_union_metric))
    return round(max(0.0, dist), 1)


def zonal_population_stats(
    units_gdf: gpd.GeoDataFrame,
    worldpop_raster_path: Path | None,
    *,
    equal_area_crs: str = "EPSG:6933",
) -> list[dict[str, float]]:
    """Compute area-weighted WorldPop population count and polygon density (persons / km^2).

    Handles both unconstrained and settlement-constrained WorldPop rasters (where uninhabited
    forest/agricultural cells may be encoded as `0.0` or `nodata`):
    - Population is the coverage-weighted sum: each touched pixel contributes its value times the
      fraction of the pixel lying inside the polygon, estimated on a supersampled grid
      (``_pixel_coverage_fraction``). Polygons tiling the raster therefore sum to the raster total
      within the supersampling error (audit M35-17; whole-pixel centre inclusion did not conserve it).
    - Denominator is the equal-area (`equal_area_crs`) polygon area overlapping the raster's spatial
      footprint (`covered_area_km2`), never `valid_pixel_count * pixel_area_km2`, which would
      compute built-pixel density and extrapolate settlements across uninhabited forest.
    """
    if worldpop_raster_path is None or not worldpop_raster_path.exists():
        return [
            {"population_density_km2": 0.0, "estimated_population": 0.0, "raster_coverage_pct": 0.0}
            for _ in range(len(units_gdf))
        ]

    results: list[dict[str, float]] = []
    with rasterio.open(worldpop_raster_path) as src:
        if src.crs is None or src.crs.is_geographic:
            raise ValueError(
                f"WorldPop raster '{worldpop_raster_path}' must be in a projected metric CRS, got {src.crs}."
            )
        pixel_area_km2 = abs(float(src.transform.a) * float(src.transform.e)) / 1_000_000.0
        nodata = src.nodata
        raster_footprint_ea = (
            gpd.GeoSeries([box(*src.bounds)], crs=src.crs).to_crs(equal_area_crs).iloc[0]
        )

        units_proj = units_gdf.to_crs(src.crs)
        units_ea = units_gdf.to_crs(equal_area_crs)

        for idx in range(len(units_gdf)):
            geom_proj = units_proj.geometry.iloc[idx]
            geom_ea = units_ea.geometry.iloc[idx]
            if geom_proj is None or geom_proj.is_empty or geom_ea is None or geom_ea.area <= 0.0:
                results.append(
                    {"population_density_km2": 0.0, "estimated_population": 0.0, "raster_coverage_pct": 0.0}
                )
                continue

            total_area_km2 = float(geom_ea.area) / 1_000_000.0
            covered_area_km2 = float(geom_ea.intersection(raster_footprint_ea).area) / 1_000_000.0
            cov_pct = round(min(100.0, 100.0 * covered_area_km2 / total_area_km2), 2) if total_area_km2 > 0 else 0.0

            if covered_area_km2 <= 0.0 or pixel_area_km2 <= 0.0:
                results.append(
                    {"population_density_km2": 0.0, "estimated_population": 0.0, "raster_coverage_pct": 0.0}
                )
                continue

            fw = rasterio.windows.from_bounds(*geom_proj.bounds, transform=src.transform)
            c0, r0 = max(0, int(np.floor(fw.col_off))), max(0, int(np.floor(fw.row_off)))
            c1 = min(src.width, int(np.ceil(fw.col_off + fw.width)))
            r1 = min(src.height, int(np.ceil(fw.row_off + fw.height)))
            win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0) if (c1 > c0 and r1 > r0) else None
            if win is None:
                results.append(
                    {"population_density_km2": 0.0, "estimated_population": 0.0, "raster_coverage_pct": cov_pct}
                )
                continue
            band = src.read(1, window=win).astype(np.float64)
            frac = _pixel_coverage_fraction(geom_proj, src.window_transform(win), band.shape)
            valid = np.isfinite(band) & (band >= 0.0)
            if nodata is not None and np.isfinite(nodata):
                valid &= ~np.isclose(band, float(nodata))
            est_pop = float(np.sum(np.where(valid, band, 0.0) * frac))
            density = est_pop / covered_area_km2

            results.append(
                {
                    "population_density_km2": round(max(0.0, density), 2),
                    "estimated_population": round(max(0.0, est_pop), 1),
                    "raster_coverage_pct": cov_pct,
                }
            )
    return results


def _pixel_coverage_fraction(
    geom: Any,
    window_transform: Any,
    shape: tuple[int, int],
    *,
    max_fine_cells: int = 16_000_000,
) -> np.ndarray:
    """Fraction (0-1) of each pixel in ``shape`` covered by ``geom``, from a supersampled rasterization.

    The supersampling factor is 10 (1% area resolution) unless the window is large, where it drops
    (minimum 4) to keep the fine grid under ``max_fine_cells``. Large windows belong to large polygons,
    whose boundary pixels are a small share of the total, so the coarser factor costs little accuracy.
    """
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    ny, nx = shape
    factor = 10
    while factor > 4 and ny * nx * factor * factor > max_fine_cells:
        factor -= 1
    fine_t = window_transform * Affine.scale(1.0 / factor)
    fine = rasterize(
        [(geom, 1)], out_shape=(ny * factor, nx * factor), transform=fine_t, fill=0, dtype=np.uint8, all_touched=False
    )
    return fine.reshape(ny, factor, nx, factor).mean(axis=(1, 3))


def zonal_population_density_km2(
    units_gdf: gpd.GeoDataFrame,
    worldpop_raster_path: Path | None,
    *,
    equal_area_crs: str = "EPSG:6933",
) -> list[float]:
    """Convenience wrapper returning per-polygon population density (persons / km^2)."""
    return [
        r["population_density_km2"]
        for r in zonal_population_stats(units_gdf, worldpop_raster_path, equal_area_crs=equal_area_crs)
    ]


def compute_leakage_pressure_index(
    *,
    dist_to_road_m: float,
    dist_to_river_or_canal_m: float | None,
    population_density_km2: float,
    ag_frontier_pct: float | None = None,
) -> float:
    """Compute bounded [0, 1] heuristic screening index of surrounding-frontier leakage pressure.

    Uses a 2,500 persons/km^2 log-saturation ceiling so rural, peri-urban, and urban-fringe
    Jambi strata remain cleanly discriminated.

    NOTE: This is a relative spatial screening score (``forensic_signal``), NOT an official
    Verra VMD0054 leakage deduction percentage. Official VMD0054 (v1.0/v1.1) deductions
    quantify activity-shifting and market leakage from ground-surveyed foregone production.
    """
    road_score = float(np.exp(-max(0.0, dist_to_road_m) / 2000.0))
    water_score = (
        float(np.exp(-max(0.0, dist_to_river_or_canal_m) / 1500.0))
        if dist_to_river_or_canal_m is not None
        else 0.0
    )
    pop_score = min(1.0, float(np.log1p(max(0.0, population_density_km2)) / np.log1p(2500.0)))

    if ag_frontier_pct is not None and np.isfinite(ag_frontier_pct):
        ag_score = float(np.clip(ag_frontier_pct / 100.0, 0.0, 1.0))
        idx = 0.35 * road_score + 0.20 * water_score + 0.25 * pop_score + 0.20 * ag_score
    else:
        idx = 0.45 * road_score + 0.20 * water_score + 0.35 * pop_score

    return round(float(np.clip(idx, 0.0, 1.0)), 4)


class SocioSafeguardsAdapter(ABC):
    """Abstract country-agnostic contract for Module 04 socio-economic & safeguard ingestion."""

    adapter_name: str
    country_iso3: str
    data_tier: str

    @abstractmethod
    def build_adapter_payload(
        self,
        units_gdf: gpd.GeoDataFrame,
        *,
        unit_id_col: str,
        unit_level: str,
        equal_area_crs: str = "EPSG:6933",
        metric_crs: str = "EPSG:32748",
    ) -> tuple[dict[str, Any], pd.DataFrame]:
        """Return (schema-compliant JSON payload, rich per-unit diagnostics DataFrame)."""


class GlobalFallbackSocioAdapter(SocioSafeguardsAdapter):
    """Global-only open fallback adapter (OSM + WorldPop + optional runtime WDPA).

    Used both when a country lacks a dedicated national adapter and as the baseline control
    for ``ST-04-ADAPTER-COVERAGE-GAP`` to demonstrate what global-only dMRV misses.
    When no protected-area layer is supplied, emits ``protected_area_overlap_pct: null``
    (never false ``0.0``).
    """

    adapter_name = "global_fallback_open_v1"
    data_tier = "global_fallback"

    def __init__(
        self,
        *,
        country_iso3: str = "IDN",
        osm_network_gdf: gpd.GeoDataFrame | None = None,
        worldpop_raster_path: Path | None = None,
        protected_areas_gdf: gpd.GeoDataFrame | None = None,
    ) -> None:
        self.country_iso3 = country_iso3.upper()
        self.osm_network_gdf = (
            sanitize_geometries(osm_network_gdf)
            if osm_network_gdf is not None and not osm_network_gdf.empty
            else gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
        )
        self.worldpop_raster_path = worldpop_raster_path
        self.protected_areas_gdf = (
            sanitize_geometries(protected_areas_gdf)
            if protected_areas_gdf is not None and not protected_areas_gdf.empty
            else None
        )

    def build_adapter_payload(
        self,
        units_gdf: gpd.GeoDataFrame,
        *,
        unit_id_col: str,
        unit_level: str,
        equal_area_crs: str = "EPSG:6933",
        metric_crs: str = "EPSG:32748",
    ) -> tuple[dict[str, Any], pd.DataFrame]:
        units_clean = sanitize_geometries(units_gdf).to_crs("EPSG:4326")
        if units_clean.empty:
            raise ValueError("units_gdf must contain at least one valid geometry.")

        units_metric = units_clean.to_crs(metric_crs)
        units_ea = units_clean.to_crs(equal_area_crs)
        pop_stats = zonal_population_stats(units_clean, self.worldpop_raster_path, equal_area_crs=equal_area_crs)

        prot_ea = (
            extract_homogeneous_geometries(self.protected_areas_gdf.to_crs(equal_area_crs), "polygon")
            if self.protected_areas_gdf is not None and not self.protected_areas_gdf.empty
            else None
        )

        roads_union = None
        water_union = None
        if not self.osm_network_gdf.empty and "network_type" in self.osm_network_gdf.columns:
            net_metric = self.osm_network_gdf.to_crs(metric_crs)
            roads = extract_homogeneous_geometries(net_metric[net_metric["network_type"] == "road"], "line")
            water = extract_homogeneous_geometries(net_metric[net_metric["network_type"] == "waterway"], "line")
            if roads is not None and not roads.empty:
                roads_union = unary_union(roads.geometry.values)
            if water is not None and not water.empty:
                water_union = unary_union(water.geometry.values)

        records: list[dict[str, Any]] = []
        diag_rows: list[dict[str, Any]] = []

        for idx, (_, row) in enumerate(units_clean.iterrows()):
            uid = str(row[unit_id_col])
            geom_m = units_metric.geometry.iloc[idx]
            geom_ea = units_ea.geometry.iloc[idx]
            area_ha = float(geom_ea.area) / 10_000.0

            d_road = min_distance_to_network_m(geom_m, roads_union)
            d_road_val = d_road if d_road is not None else 25_000.0
            d_water = min_distance_to_network_m(geom_m, water_union)
            pop_dens = float(pop_stats[idx]["population_density_km2"])
            est_pop = float(pop_stats[idx]["estimated_population"])

            prot_pct = dissolved_overlap_pct(geom_ea, prot_ea) if prot_ea is not None else None
            tenure_flag = (
                "overlap_flagged"
                if (prot_pct is not None and prot_pct > 0.0)
                else "unverified_global_fallback"
            )

            lpi = compute_leakage_pressure_index(
                dist_to_road_m=d_road_val,
                dist_to_river_or_canal_m=d_water,
                population_density_km2=pop_dens,
                ag_frontier_pct=None,
            )

            rec = {
                "unit_id": uid,
                "unit_level": unit_level,
                "dist_to_road_m": d_road_val,
                "dist_to_river_or_canal_m": d_water,
                "population_density_km2": pop_dens,
                "relative_wealth_index": None,
                "protected_area_overlap_pct": prot_pct,
                "concession_overlap_pct": None,
                "forest_estate_class": None,
                "tenure_conflict_flag": tenure_flag,
                "leakage_pressure_index": lpi,
            }
            records.append(rec)
            diag_rows.append(
                {
                    **rec,
                    "area_ha": round(area_ha, 2),
                    "estimated_population": est_pop,
                    "worldpop_coverage_pct": pop_stats[idx]["raster_coverage_pct"],
                    "osm_road_available": d_road is not None,
                }
            )

        coverage_gaps = [
            "missing_national_forest_estate_kawasan_hutan",
            "missing_national_concession_registry",
            "missing_indigenous_customary_territory_brwa",
            "missing_village_livelihood_survey_podes",
            "missing_relative_wealth_index_meta_rwi",
            "fpic_cannot_be_verified_by_gis_alone",
        ]
        if prot_ea is None:
            coverage_gaps.insert(2, "wdpa_excluded_from_open_bundle_noncommercial_license")
        if self.worldpop_raster_path is None or not self.worldpop_raster_path.exists():
            coverage_gaps.append("missing_worldpop_population_raster")
        if roads_union is None:
            coverage_gaps.append("missing_osm_road_network")

        payload = {
            "adapter_name": self.adapter_name,
            "country_iso3": self.country_iso3,
            "data_tier": self.data_tier,
            "crs": "EPSG:4326",
            "coverage_gaps": coverage_gaps,
            "records": records,
        }
        return payload, pd.DataFrame(diag_rows)
