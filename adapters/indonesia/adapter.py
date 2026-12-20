"""Indonesia National-Global Hybrid Socio-Economic & Safeguards Adapter.

Integrates official KLHK/Kemenhut 2025 Forest Estate (``Kawasan Hutan``: APL, HP, HPT,
HPK, HL, TAHURA, HK, plus ``SK Pelepasan KH`` gazettement overlap remarks), PRIMS BRGM
concessions and peat drainage canals, KLHK 2024 anthropogenic & natural-forest land cover,
and open global accessibility/demographic layers (OSM roads/waterways, WorldPop 2024 100 m).

NOTE (Indonesian Forestry Law, Safeguards & FPIC Ethics):
1. ``HPK`` (*Hutan Produksi yang dapat Dikonversi*) is legally zoned for forest-estate
   release (``SK Pelepasan KH`` -> APL) under UU 41/1999 & PP 23/2021, creating severe
   VCS v5 NPRT conversion/non-permanence risk distinct from ``HP``/``HPT``.
2. ``HL`` (*Hutan Lindung*) allows *PBPH Jasa Lingkungan* carbon and *Perhutanan Sosial*
   (``HD``/``HKm``, not ``HTR``) under PP 23/2021 (amended by PP 8/2026) & Permenhut 6/2026 (revoked PermenLHK 7/2023), whereas ``HK`` and
   provincially managed ``TAHURA`` (UU 5/1990 & PP 28/2011) strictly restrict third-party
   commercial carbon projects and raise VM0047 regulatory-surplus barriers.
3. BPN cadastral land titles (``SHM``/``HGU``/``HGB``/``Hak Pakai``/``HPL``) are distinct
   from village/camat possession letters (``SKT``), which carry weaker legal certainty under
   AFOLU NPRT External Risk.
4. ``tenure_conflict_flag == "none_detected_in_layer"`` NEVER proves clear BPN title,
   absence of customary (``adat`` / BRWA / ``Hutan Adat`` per MK 35/2012) claims, or FPIC.
5. PRIMS BRGM concessions are peat-focused and carry anonymized IDs (not an exhaustive
   mineral-soil BPN HGU / ESDM IUP / Kemenhut PS registry).
6. BPS PODES 2024 (Desa) disseminated village aggregates are ``screening_proxy`` context
   only: ``r1403b`` combines *Tanah Kas Desa* (village treasury land) and *ulayat* land,
   village-wide SKTM/BLT sums are subject to MAUP (not parcel resident counts), and village
   census indicators NEVER substitute for household-level FPIC or BPN legal land titles.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.ops import unary_union

from adapters.base import (
    SocioSafeguardsAdapter,
    compute_leakage_pressure_index,
    dissolved_overlap_pct,
    extract_homogeneous_geometries,
    min_distance_to_network_m,
    sanitize_geometries,
    zonal_population_stats,
)

# KLHK 2024 land-cover class groupings
KLHK_ANTHROPOGENIC_CODES = {
    2006: "Hutan Tanaman (Industrial Pulpwood/Timber)",
    20091: "Pertanian Lahan Kering (Dryland Agriculture)",
    20092: "Pertanian Lahan Kering Campur Semak (Mixed Dryland Ag/Shrub)",
    20093: "Sawah (Paddy Rice)",
    2010: "Perkebunan (Oil Palm / Rubber Plantation)",
    2012: "Permukiman (Settlement)",
    20122: "Transmigrasi (Transmigration Settlement)",
    2014: "Tanah Terbuka (Bare Land / Cleared)",
    20141: "Pertambangan (Mining)",
}

# Primary active smallholder/agricultural/plantation/settlement displacement classes (VMD0054)
KLHK_LIVELIHOOD_DISPLACEMENT_CODES = {20091, 20092, 20093, 2010, 2012, 20122}
# Secondary VMD0054 swidden fallow, fuelwood, grazing, and newly cleared classes
KLHK_SWIDDEN_FALLOW_GRAZING_CODES = {2007, 20071, 2014, 3000}
# Industrial timber plantation (distinct from smallholder livelihoods)
KLHK_INDUSTRIAL_TIMBER_CODES = {2006}
# Remaining natural / secondary forest ecosystems (receiving carbon stocks in surrounding frontier)
KLHK_NATURAL_FOREST_CODES = {2001, 2002, 2004, 20041, 2005, 20051}

PERMANENT_PRODUCTION_FOREST_CODES = {"HP", "HPT"}
CONVERTIBLE_PRODUCTION_FOREST_CODES = {"HPK"}
PROTECTION_FOREST_CODES = {"HL"}
CONSERVATION_FOREST_CODES = {"TAHURA", "HK", "KSA", "KPA", "TN", "CA", "SM", "TWA", "TB"}
STATUTORY_PROTECTED_KH_CODES = PROTECTION_FOREST_CODES | CONSERVATION_FOREST_CODES

KLHK_CODE_COLUMN_CANDIDATES = (
    "ID_Penutu4",
    "ID_Penutu3",
    "pl2024_id",
    "PL2024_ID",
    "kode",
    "KODE",
    "id_pl",
    "class_code",
)


def extract_klhk_landcover_codes(lc_gdf: gpd.GeoDataFrame) -> pd.Series:
    """Resolve KLHK land-cover integer class codes fail-closed (no silent 0% on schema mismatch)."""
    code_col = next((c for c in KLHK_CODE_COLUMN_CANDIDATES if c in lc_gdf.columns), None)
    if code_col is None:
        raise ValueError(
            f"KLHK land-cover GeoDataFrame missing recognized code column "
            f"{KLHK_CODE_COLUMN_CANDIDATES}; found {list(lc_gdf.columns)}."
        )
    return pd.to_numeric(lc_gdf[code_col], errors="coerce")


def _dominant_forest_estate_class(
    unit_geom_ea: Any,
    kh_gdf_ea: gpd.GeoDataFrame | None,
) -> tuple[str | None, dict[str, float]]:
    """Return dominant Kemenhut (formerly KLHK) Kawasan Hutan class and full % area composition per class."""
    if unit_geom_ea is None or unit_geom_ea.is_empty or unit_geom_ea.area <= 0.0:
        return None, {}
    if kh_gdf_ea is None or kh_gdf_ea.empty or "kh_code" not in kh_gdf_ea.columns:
        return None, {}

    hits = kh_gdf_ea[kh_gdf_ea.intersects(unit_geom_ea)]
    if hits.empty:
        return None, {}

    shares: dict[str, float] = {}
    for code, grp in hits.groupby("kh_code"):
        union_geom = unary_union(grp.geometry.values)
        area_pct = 100.0 * float(unit_geom_ea.intersection(union_geom).area) / float(unit_geom_ea.area)
        if area_pct > 0.0:
            shares[str(code)] = round(float(np.clip(area_pct, 0.0, 100.0)), 2)

    if not shares:
        return None, {}
    dominant = max(shares.items(), key=lambda kv: kv[1])[0]
    return dominant, shares


def _indonesia_legal_pathway_note(
    dominant_kh: str | None,
    kh_shares: dict[str, float],
    hl_pct: float,
    hk_tahura_pct: float,
    hp_hpt_pct: float,
    hpk_pct: float,
    concession_pct: float | None,
    sk_overlap_pct: float,
) -> str:
    """Summarize Indonesian regulatory, BPN/Kemenhut/KLH, and SRN PPI tenure prerequisites."""
    notes: list[str] = []
    if hk_tahura_pct > 0.0:
        notes.append(
            f"Conservation forest / TAHURA overlap ({hk_tahura_pct:.1f}%): under UU 5/1990 & PP 28/2011 "
            "(provincial UPTD for TAHURA / Kemenhut for HK), third-party commercial carbon projects face "
            "strict legal restrictions and high VM0047 regulatory-surplus barriers."
        )
    if hl_pct > 0.0:
        notes.append(
            f"Protection Forest (HL) overlap ({hl_pct:.1f}%): permits PBPH Jasa Lingkungan carbon or "
            "Perhutanan Sosial (HD/HKm, not HTR) under PP 23/2021 (amended by PP 8/2026) & Permenhut 6/2026 (revoked PermenLHK 7/2023); verify regulatory surplus."
        )
    if hpk_pct > 0.0:
        notes.append(
            f"Convertible Production Forest (HPK) overlap ({hpk_pct:.1f}%): zoned for forest-estate release "
            "(SK Pelepasan KH -> APL) under PP 23/2021, creating elevated VCS v5 NPRT conversion/non-permanence risk."
        )
    if hp_hpt_pct > 0.0:
        notes.append(
            f"Permanent/Limited Production Forest (HP/HPT) overlap ({hp_hpt_pct:.1f}%): requires valid PBPH "
            "or Perhutanan Sosial (HD/HKm/HTR/Kemitraan Kehutanan/Hutan Adat per MK 35/2012) and Kemenhut/KLH SRN PPI alignment."
        )
    if sk_overlap_pct > 0.0:
        notes.append(
            f"KLHK SK Pelepasan KH gazettement overlap flagged ({sk_overlap_pct:.1f}%): "
            "unresolved boundary legal status under KLHK technical verification."
        )
    if concession_pct is None:
        notes.append("PRIMS concession registry unavailable; third-party license overlap unverified.")
    elif concession_pct > 0.0:
        notes.append(
            f"PRIMS third-party concession overlap ({concession_pct:.1f}%): "
            "requires non-overlapping legal right-to-carbon proof and licensee consent (note: PRIMS is peat-focused & anonymized)."
        )

    if not notes:
        apl_pct = float(kh_shares.get("APL", 0.0))
        if dominant_kh == "APL" and apl_pct >= 99.5:
            return (
                f"{apl_pct:.1f}% APL (Non-Forest Estate) with 0% mapped PRIMS concession overlap; "
                "still requires BPN cadastral title verification (SHM/HGU/HGB; note village/camat SKT carries weaker "
                "legal certainty), mineral-soil HGU/IUP check, BRWA customary check, and FPIC."
            )
        if dominant_kh == "APL":
            unmapped_pct = max(0.0, round(100.0 - sum(kh_shares.values()), 2))
            return (
                f"Partial APL ({apl_pct:.1f}% APL; non-APL/unclassified residual={unmapped_pct:.1f}%): "
                "verify exact Tata Batas legal status, BPN cadastral titles (SHM/HGU/HGB), BRWA customary claims, and FPIC."
            )
        return "Unclassified or non-APL in Kawasan Hutan layer; verify legal status with Kemenhut/KLH and BPN."
    return " ".join(notes)


class IndonesiaSocioAdapter(SocioSafeguardsAdapter):
    """Indonesia hybrid national + global socio-economic & safeguards adapter."""

    adapter_name = "indonesia_klhk_prims_hybrid_v1"
    country_iso3 = "IDN"
    data_tier = "hybrid_national_global"

    def __init__(
        self,
        *,
        kawasan_hutan_gdf: gpd.GeoDataFrame | None = None,
        prims_socio_gdf: gpd.GeoDataFrame | None = None,
        klhk_landcover_gdf: gpd.GeoDataFrame | None = None,
        osm_network_gdf: gpd.GeoDataFrame | None = None,
        worldpop_raster_path: Path | None = None,
        podes_desa_gdf: gpd.GeoDataFrame | None = None,
    ) -> None:
        self.kawasan_hutan_gdf = (
            sanitize_geometries(kawasan_hutan_gdf)
            if kawasan_hutan_gdf is not None and not kawasan_hutan_gdf.empty
            else gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
        )
        self.prims_socio_gdf = (
            sanitize_geometries(prims_socio_gdf)
            if prims_socio_gdf is not None and not prims_socio_gdf.empty
            else gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
        )
        self.klhk_landcover_gdf = (
            sanitize_geometries(klhk_landcover_gdf)
            if klhk_landcover_gdf is not None and not klhk_landcover_gdf.empty
            else gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
        )
        self.osm_network_gdf = (
            sanitize_geometries(osm_network_gdf)
            if osm_network_gdf is not None and not osm_network_gdf.empty
            else gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
        )
        self.podes_desa_gdf = (
            sanitize_geometries(podes_desa_gdf)
            if podes_desa_gdf is not None and not podes_desa_gdf.empty
            else gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
        )
        self.worldpop_raster_path = worldpop_raster_path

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

        # Prepare Kawasan Hutan 2025 subsets in equal-area CRS
        kh_available = not self.kawasan_hutan_gdf.empty
        kh_ea = (
            extract_homogeneous_geometries(self.kawasan_hutan_gdf.to_crs(equal_area_crs), "polygon")
            if kh_available
            else None
        )
        kh_available = kh_ea is not None and not kh_ea.empty

        kh_prot_ea = None
        kh_hl_ea = None
        kh_hk_tahura_ea = None
        kh_hp_hpt_ea = None
        kh_hpk_ea = None
        kh_sk_overlap_ea = None
        if kh_available and kh_ea is not None:
            if "is_statutory_protected" in kh_ea.columns:
                kh_prot_ea = kh_ea[kh_ea["is_statutory_protected"].fillna(False).astype(bool)]
            elif "kh_code" in kh_ea.columns:
                kh_prot_ea = kh_ea[kh_ea["kh_code"].isin(STATUTORY_PROTECTED_KH_CODES)]
            if "kh_code" in kh_ea.columns:
                kh_hl_ea = kh_ea[kh_ea["kh_code"].isin(PROTECTION_FOREST_CODES)]
                kh_hk_tahura_ea = kh_ea[kh_ea["kh_code"].isin(CONSERVATION_FOREST_CODES)]
                kh_hp_hpt_ea = kh_ea[kh_ea["kh_code"].isin(PERMANENT_PRODUCTION_FOREST_CODES)]
                kh_hpk_ea = kh_ea[kh_ea["kh_code"].isin(CONVERTIBLE_PRODUCTION_FOREST_CODES)]
            if "sk_overlap_flag" in kh_ea.columns:
                kh_sk_overlap_ea = kh_ea[kh_ea["sk_overlap_flag"].fillna(False).astype(bool)]

        # Prepare PRIMS concessions (polygonal) & drainage canals (lineal)
        concessions_available = False
        concessions_ea = None
        canals_metric = None
        if not self.prims_socio_gdf.empty and "layer_type" in self.prims_socio_gdf.columns:
            conc = self.prims_socio_gdf[self.prims_socio_gdf["layer_type"] == "concession"]
            if not conc.empty:
                concessions_ea = extract_homogeneous_geometries(conc.to_crs(equal_area_crs), "polygon")
                concessions_available = concessions_ea is not None and not concessions_ea.empty
            canals = self.prims_socio_gdf[self.prims_socio_gdf["layer_type"] == "canal_network"]
            if not canals.empty:
                canals_metric = extract_homogeneous_geometries(canals.to_crs(metric_crs), "line")

        # Prepare KLHK 2024 anthropogenic, livelihood, fallow/grazing, timber, and natural-forest polygons
        klhk_lc_available = not self.klhk_landcover_gdf.empty
        klhk_ag_ea = None
        klhk_livelihood_ea = None
        klhk_swidden_ea = None
        klhk_timber_ea = None
        klhk_nat_forest_ea = None
        if klhk_lc_available:
            lc_ea = extract_homogeneous_geometries(self.klhk_landcover_gdf.to_crs(equal_area_crs), "polygon")
            if lc_ea is not None and not lc_ea.empty:
                codes_num = extract_klhk_landcover_codes(lc_ea)
                klhk_ag_ea = lc_ea[codes_num.isin(KLHK_ANTHROPOGENIC_CODES.keys())]
                klhk_livelihood_ea = lc_ea[codes_num.isin(KLHK_LIVELIHOOD_DISPLACEMENT_CODES)]
                klhk_swidden_ea = lc_ea[codes_num.isin(KLHK_SWIDDEN_FALLOW_GRAZING_CODES)]
                klhk_timber_ea = lc_ea[codes_num.isin(KLHK_INDUSTRIAL_TIMBER_CODES)]
                klhk_nat_forest_ea = lc_ea[codes_num.isin(KLHK_NATURAL_FOREST_CODES)]
            else:
                klhk_lc_available = False

        # Prepare combined accessibility networks in metric CRS (OSM roads; OSM waterways + PRIMS canals)
        roads_union = None
        water_parts: list[Any] = []
        if not self.osm_network_gdf.empty and "network_type" in self.osm_network_gdf.columns:
            net_metric = self.osm_network_gdf.to_crs(metric_crs)
            roads = extract_homogeneous_geometries(net_metric[net_metric["network_type"] == "road"], "line")
            water = extract_homogeneous_geometries(net_metric[net_metric["network_type"] == "waterway"], "line")
            if roads is not None and not roads.empty:
                roads_union = unary_union(roads.geometry.values)
            if water is not None and not water.empty:
                water_parts.extend(list(water.geometry.values))
        if canals_metric is not None and not canals_metric.empty:
            water_parts.extend(list(canals_metric.geometry.values))
        water_union = unary_union(water_parts) if water_parts else None

        # Prepare BPS PODES 2024 village polygons in equal-area CRS (optional national village layer)
        podes_available = not self.podes_desa_gdf.empty
        podes_ea = None
        if podes_available:
            podes_ea = extract_homogeneous_geometries(self.podes_desa_gdf.to_crs(equal_area_crs), "polygon")
            podes_available = podes_ea is not None and not podes_ea.empty

        def _podes_unit_metrics(geom_ea_unit: Any, materiality_pct: float = 1.0) -> dict[str, Any]:
            if not podes_available or podes_ea is None:
                return {"podes_available": False}
            hits = podes_ea[podes_ea.intersects(geom_ea_unit)]
            if hits.empty:
                return {"podes_available": True, "podes_desa_count": 0, "podes_desa_names": ""}
            u_area = max(float(geom_ea_unit.area), 1e-9)
            weights = np.array([float(g.intersection(geom_ea_unit).area) for g in hits.geometry], dtype=float)
            shares_pct = 100.0 * weights / u_area
            keep = weights > 0.0
            if not np.any(keep):
                return {"podes_available": True, "podes_desa_count": 0, "podes_desa_names": ""}
            hits = hits.iloc[np.where(keep)[0]]
            weights = weights[keep]
            shares_pct = shares_pct[keep]
            # Materiality floor (>=1.0% parcel overlap) prevents tiny boundary slivers from inflating village counts/flags
            mat_mask = shares_pct >= materiality_pct
            hits_mat = hits.iloc[np.where(mat_mask)[0]] if np.any(mat_mask) else hits.iloc[[int(np.argmax(weights))]]
            pct = lambda mask: round(min(100.0, 100.0 * float(weights[mask].sum()) / u_area), 2)

            def _bool_col(frame: gpd.GeoDataFrame, col: str) -> np.ndarray:
                if col not in frame.columns:
                    return np.zeros(len(frame), dtype=bool)
                return frame[col].fillna(False).astype(bool).to_numpy()

            names = (
                sorted({str(v) for v in hits_mat["desa_name"].dropna().tolist()})
                if "desa_name" in hits_mat.columns
                else []
            )
            hutan_adat_mask = (
                (hits["forest_tenure_status"].astype(str) == "customary_hutan_adat").to_numpy()
                if "forest_tenure_status" in hits.columns
                else np.zeros(len(hits), dtype=bool)
            )
            forest_edge_mask = (
                hits["forest_edge_status"].astype(str).isin(["inside_forest", "edge_forest"]).to_numpy()
                if "forest_edge_status" in hits.columns
                else np.zeros(len(hits), dtype=bool)
            )
            lembaga_adat_any = (
                bool((pd.to_numeric(hits_mat["lembaga_adat_count"], errors="coerce").fillna(0) > 0).any())
                if "lembaga_adat_count" in hits_mat.columns
                else False
            )
            tkd_col = (
                "has_tanah_kas_desa_or_ulayat"
                if "has_tanah_kas_desa_or_ulayat" in hits_mat.columns
                else "has_communal_ulayat_land"
            )
            sktm_sum = (
                int(pd.to_numeric(hits_mat["sktm_poverty_letters_2023"], errors="coerce").fillna(0).sum())
                if "sktm_poverty_letters_2023" in hits_mat.columns
                else 0
            )
            blt_sum = (
                int(pd.to_numeric(hits_mat["blt_poor_households_2023"], errors="coerce").fillna(0).sum())
                if "blt_poor_households_2023" in hits_mat.columns
                else 0
            )
            return {
                "podes_available": True,
                "podes_desa_count": int(len(hits_mat)),
                "podes_desa_names": ", ".join(names),
                "podes_no_official_map_pct": pct(~_bool_col(hits, "has_official_village_map")),
                "podes_forest_edge_pct": pct(forest_edge_mask),
                "podes_hutan_adat_pct": pct(hutan_adat_mask),
                "podes_agri_burning_pct": pct(_bool_col(hits, "agri_burning_practice")),
                "podes_fuelwood_forest_pct": pct(_bool_col(hits, "fuelwood_from_forest_estate")),
                "podes_flood_2023_24_pct": pct(_bool_col(hits, "flood_occurred_2023_2024")),
                "podes_karhutla_2023_24_pct": pct(_bool_col(hits, "karhutla_occurred_2023_2024")),
                "podes_mass_conflict_pct": pct(_bool_col(hits, "mass_conflict_past_yr")),
                "podes_road_4wd_restricted_pct": pct(~_bool_col(hits, "road_4wd_passable_all_year")),
                "podes_4g_5g_pct": pct(_bool_col(hits, "has_4g_5g_internet")),
                "podes_lembaga_adat_present": lembaga_adat_any,
                "podes_tanah_kas_desa_or_ulayat_present": bool(_bool_col(hits_mat, tkd_col).any()),
                "podes_social_forestry_present": bool(_bool_col(hits_mat, "has_social_forestry_2023").any()),
                "podes_proklim_present": bool(_bool_col(hits_mat, "is_proklim").any()),
                "podes_village_sktm_letters_sum": sktm_sum,
                "podes_village_blt_households_sum": blt_sum,
            }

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

            dom_kh, kh_shares = _dominant_forest_estate_class(geom_ea, kh_ea)
            prot_pct = dissolved_overlap_pct(geom_ea, kh_prot_ea) if kh_available else None
            hl_pct = dissolved_overlap_pct(geom_ea, kh_hl_ea) if kh_available else 0.0
            hk_tahura_pct = dissolved_overlap_pct(geom_ea, kh_hk_tahura_ea) if kh_available else 0.0
            hp_hpt_pct = dissolved_overlap_pct(geom_ea, kh_hp_hpt_ea) if kh_available else 0.0
            hpk_pct = dissolved_overlap_pct(geom_ea, kh_hpk_ea) if kh_available else 0.0
            prod_total_pct = round(min(100.0, hp_hpt_pct + hpk_pct), 2)
            sk_ov_pct = dissolved_overlap_pct(geom_ea, kh_sk_overlap_ea) if kh_available else 0.0
            conc_pct = dissolved_overlap_pct(geom_ea, concessions_ea) if concessions_available else None

            ag_pct = dissolved_overlap_pct(geom_ea, klhk_ag_ea) if klhk_lc_available else None
            livelihood_pct = dissolved_overlap_pct(geom_ea, klhk_livelihood_ea) if klhk_lc_available else None
            swidden_pct = dissolved_overlap_pct(geom_ea, klhk_swidden_ea) if klhk_lc_available else None
            timber_pct = dissolved_overlap_pct(geom_ea, klhk_timber_ea) if klhk_lc_available else None
            nat_forest_pct = dissolved_overlap_pct(geom_ea, klhk_nat_forest_ea) if klhk_lc_available else None

            has_conflict = (
                (prot_pct is not None and prot_pct > 0.0)
                or prod_total_pct > 0.0
                or (conc_pct is not None and conc_pct > 0.0)
                or sk_ov_pct > 0.0
            )
            if has_conflict:
                tenure_flag = "overlap_flagged"
            elif (not kh_available) or (not concessions_available):
                tenure_flag = "unverified_global_fallback"
            else:
                tenure_flag = "none_detected_in_layer"

            lpi = compute_leakage_pressure_index(
                dist_to_road_m=d_road_val,
                dist_to_river_or_canal_m=d_water,
                population_density_km2=pop_dens,
                ag_frontier_pct=ag_pct,
            )

            rec = {
                "unit_id": uid,
                "unit_level": unit_level,
                "dist_to_road_m": d_road_val,
                "dist_to_river_or_canal_m": d_water,
                "population_density_km2": pop_dens,
                "relative_wealth_index": None,
                "protected_area_overlap_pct": prot_pct,
                "concession_overlap_pct": conc_pct,
                "forest_estate_class": dom_kh,
                "tenure_conflict_flag": tenure_flag,
                "leakage_pressure_index": lpi,
            }
            records.append(rec)
            podes_metrics = _podes_unit_metrics(geom_ea)
            diag_rows.append(
                {
                    **rec,
                    "area_ha": round(area_ha, 2),
                    "estimated_population": est_pop,
                    "worldpop_coverage_pct": pop_stats[idx]["raster_coverage_pct"],
                    "hl_protection_forest_overlap_pct": hl_pct,
                    "hk_tahura_conservation_overlap_pct": hk_tahura_pct,
                    "hp_hpt_production_forest_overlap_pct": hp_hpt_pct,
                    "hpk_convertible_forest_overlap_pct": hpk_pct,
                    "state_production_forest_overlap_pct": prod_total_pct,
                    "sk_pelepasan_overlap_pct": sk_ov_pct,
                    "apl_share_pct": float(kh_shares.get("APL", 0.0)),
                    "klhk_anthropogenic_pct": ag_pct,
                    "klhk_livelihood_displacement_pct": livelihood_pct,
                    "klhk_swidden_fallow_grazing_pct": swidden_pct,
                    "klhk_industrial_timber_pct": timber_pct,
                    "klhk_natural_forest_pct": nat_forest_pct,
                    "kh_composition_pct": kh_shares,
                    **podes_metrics,
                    "legal_pathway_note": _indonesia_legal_pathway_note(
                        dom_kh,
                        kh_shares,
                        hl_pct,
                        hk_tahura_pct,
                        hp_hpt_pct,
                        hpk_pct,
                        conc_pct,
                        sk_ov_pct,
                    ),
                }
            )

        coverage_gaps = [
            "missing_indigenous_customary_territory_brwa_and_sk_hutan_adat",
            "missing_bpn_cadastral_land_titles_shm_hgu_hgb",
            "missing_relative_wealth_index_meta_rwi",
            "prims_concession_registry_peat_focused_and_anonymized",
            "wdpa_excluded_from_open_bundle_using_klhk_hl_tahura_hk_statutory_proxy",
            "fpic_and_vmd0054_foregone_production_surveys_cannot_be_verified_by_gis_alone",
        ]
        if podes_available:
            coverage_gaps.append("bps_podes_2024_village_level_only_requires_household_fpic_survey")
        else:
            coverage_gaps.append("missing_bps_podes_village_livelihood_and_poverty_data")
        if not kh_available:
            coverage_gaps.insert(0, "missing_national_forest_estate_kawasan_hutan_2025")
        if not concessions_available:
            coverage_gaps.insert(0, "missing_national_concession_registry")
        if not klhk_lc_available:
            coverage_gaps.append("missing_klhk_landcover_2024")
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
