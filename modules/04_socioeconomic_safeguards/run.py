"""CLI & Python orchestrator for Module 04: Socio-Economic, VMD0054 Leakage & Safeguards.

Runs 100% offline against the bundled Jambi `data/` archive by default:
1. Loads candidate project parcels (custom `--parcels`, Module 01 `validated_boundaries_wgs84.geojson`,
   or deterministic Jambi pilot parcels spanning APL, concession mosaic, and HP/SK-overlap edges),
   sanitizing geometries once upfront and screening them against the PRIMS BRGM + KLHK Peatland Gate.
2. Runs BOTH the authoritative Indonesia hybrid adapter (`IndonesiaSocioAdapter`: KLHK Kawasan
   Hutan 2025 + PRIMS concessions/canals + KLHK 2024 land cover + OSM + WorldPop 2024 zero-filled, area-weighted
   100 m density) AND the `GlobalFallbackSocioAdapter` (OSM + WorldPop only), validating both
   against `config/schemas/socio_adapter_schema.json`.
3. Runs multi-radius surrounding-frontier sensitivity (`2 km`, `5 km`, `10 km` forensic proxy & v2
   VMD0055 hook) including receiving natural forest & peatland shares, and paired Modifiable Areal
   Unit Problem (`MAUP`) audits across parcel, BIG kecamatan (subdistrict), and kabupaten (district) units.
4. Emits RFC-8259 strict JSON Twin-Track outputs (`twin_track_report.json` validated against
   `stress_test_schema.json`), `parcel_safeguards_summary.parquet` (clean EPSG:4326 for Module 05),
   and `leakage_and_maup_summary.json`.

NOTE:
- Module 04 outputs carry ``compliance_level = "forensic_signal"``; GIS socio-economic
  indicators do NOT replace ground-based VMD0054 foregone-production surveys, BPN cadastral
  title due diligence, BRWA customary consultations, Verra Project Hub NPRT External Risk
  scoring, or Free, Prior, and Informed Consent (FPIC).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for extra_path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

import geopandas as gpd
import pandas as pd
import yaml
from shapely.geometry import box

from adapters.base import (
    GlobalFallbackSocioAdapter,
    dissolved_overlap_pct,
    extract_homogeneous_geometries,
    sanitize_geometries,
)
from adapters.indonesia.adapter import IndonesiaSocioAdapter
from vcsdmrv.catalog import DataCatalog
from vcsdmrv.schemas import build_twin_track_envelope, validate_against_schema


def _load_sibling(name: str, filename: str):
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _resolve_local_dataset(
    catalog: DataCatalog,
    dataset_id: str,
    resolution_order: list[str],
) -> Path | None:
    """Resolve dataset using config resolution order (`bundled`/`local_env` disk paths only)."""
    disk_modes = [m for m in resolution_order if m in ("bundled", "local_env")]
    if not disk_modes:
        disk_modes = ["bundled"]
    try:
        resolved = catalog.resolve(dataset_id, resolution_order=disk_modes)
        p = Path(resolved.uri)
        return p if p.exists() and p.is_file() else None
    except FileNotFoundError:
        return None


def _build_default_jambi_pilot_parcels() -> gpd.GeoDataFrame:
    """Deterministic Jambi pilot parcels spanning APL settled road, APL concession mosaic, HP, and SK-overlap edges.

    Note: Every parcel is screened at runtime against PRIMS BRGM + KLHK peatland layers so
    peatland overlap and canal proximity are measured explicitly rather than assumed.
    """
    specs = [
        # (parcel_id, stratum_name, minx, miny, maxx, maxy)
        ("JAMBI-ARR-01", "APL_Settled_Smallholder_Road", 103.692, -1.495, 103.707, -1.480),
        ("JAMBI-ARR-02", "APL_Concession_Mosaic", 103.695, -1.530, 103.710, -1.515),
        ("JAMBI-ARR-03", "HP_State_Forest_Mineral", 103.735, -1.410, 103.750, -1.395),
        ("JAMBI-ARR-04", "HP_SK_Overlap_Edge", 103.718, -1.358, 103.733, -1.343),
    ]
    rows = []
    geoms = []
    for pid, stratum, minx, miny, maxx, maxy in specs:
        rows.append({"parcel_id": pid, "stratum": stratum, "parcel_source": "default_jambi_demo_parcels"})
        geoms.append(box(minx, miny, maxx, maxy))
    return gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:4326")


def _load_or_build_parcels(
    parcels_arg: Path | None,
    outputs_root: Path,
) -> tuple[gpd.GeoDataFrame, str, str]:
    """Load custom parcels, Module 01 validated boundaries, or deterministic Jambi demo parcels.

    PII Hygiene: Never auto-selects a ``"name"`` column as ``unit_id`` so farmer/smallholder
    personal names in user-supplied shapefiles cannot leak into public audit outputs.
    """
    safe_id_cols = ("parcel_id", "unit_id", "stratum_id", "id")

    if parcels_arg is not None:
        gdf = gpd.read_parquet(parcels_arg) if parcels_arg.suffix.lower() == ".parquet" else gpd.read_file(parcels_arg)
        id_col = next((c for c in safe_id_cols if c in gdf.columns), None)
        if id_col is None:
            gdf = gdf.copy()
            gdf["parcel_id"] = [f"PARCEL-{i + 1:02d}" for i in range(len(gdf))]
            id_col = "parcel_id"
        return gdf, id_col, f"user_supplied:{parcels_arg.name}"

    m01_candidates = [
        outputs_root / "01_boundaries_eligibility" / "validated_boundaries_wgs84.geojson",
        outputs_root / "01_boundaries_eligibility" / "validated_boundaries_wgs84.parquet",
        outputs_root / "01_boundaries_eligibility" / "project_boundaries_v5.parquet",
        outputs_root / "01_boundaries_eligibility" / "project_boundaries_v5.geojson",
    ]
    for cand in m01_candidates:
        if cand.exists():
            gdf = gpd.read_parquet(cand) if cand.suffix.lower() == ".parquet" else gpd.read_file(cand)
            if "role" in gdf.columns:
                proj = gdf[gdf["role"].astype(str).str.lower() == "project"].copy()
                if not proj.empty:
                    gdf = proj
            id_col = next((c for c in safe_id_cols if c in gdf.columns), None)
            if id_col is None:
                gdf = gdf.copy()
                gdf["parcel_id"] = [f"PARCEL-{i + 1:02d}" for i in range(len(gdf))]
                id_col = "parcel_id"
            return gdf, id_col, f"module_01_output:{cand.name}"

    return _build_default_jambi_pilot_parcels(), "parcel_id", "deterministic_jambi_demo_parcels"


def run_module_04(
    config_path: Path,
    *,
    parcels_path: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Module 04 end-to-end and write validated Twin-Track & adapter outputs."""
    cfg: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    project_id = str(cfg["project"]["id"])
    country_iso3 = str(cfg["project"]["jurisdictional_context"]["country_iso3"]).upper()
    equal_area_crs = str(cfg["aoi"]["equal_area_crs"])
    metric_crs = str(cfg["aoi"]["local_metric_crs"])
    nominal_leakage_m = float(cfg["aoi"].get("leakage_belt_buffer_m", 5000.0))
    outer_buffer_m = float(cfg["aoi"].get("control_pool_outer_buffer_m", 10000.0))
    bbox = list(cfg["aoi"]["bbox_wgs84"])
    res_order = list(cfg["data_mode"].get("resolution_order", ["bundled"]))

    catalog = DataCatalog(REPO_ROOT / cfg["data_mode"]["catalog_path"], repo_root=REPO_ROOT)
    outputs_root = REPO_ROOT / cfg["data_mode"]["outputs_dir"]
    out_dir = output_dir or (outputs_root / "04_socioeconomic_safeguards")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve bundled/local socio-economic, governance, and peatland screening layers
    kh_path = _resolve_local_dataset(catalog, "klhk_kawasan_hutan_2025", res_order)
    prims_path = _resolve_local_dataset(catalog, "socio_safeguards_layers", res_order)
    klhk_lc_path = _resolve_local_dataset(catalog, "klhk_landcover_2024", res_order)
    osm_path = _resolve_local_dataset(catalog, "osm_accessibility_network", res_order)
    worldpop_path = _resolve_local_dataset(catalog, "worldpop_population_2024", res_order)
    podes_path = _resolve_local_dataset(catalog, "bps_podes_2024_desa", res_order)
    admin_path = _resolve_local_dataset(catalog, "admin_boundaries", res_order)
    prims_peat_path = _resolve_local_dataset(catalog, "peatland_prims_brgm", res_order)
    klhk_peat_path = _resolve_local_dataset(catalog, "peatland_klhk_khg", res_order)

    kh_gdf = gpd.read_parquet(kh_path) if kh_path else None
    prims_gdf = gpd.read_parquet(prims_path) if prims_path else None
    klhk_lc_gdf = gpd.read_parquet(klhk_lc_path) if klhk_lc_path else None
    osm_gdf = gpd.read_parquet(osm_path) if osm_path else None
    podes_gdf = gpd.read_parquet(podes_path) if podes_path else None
    admin_gdf = gpd.read_parquet(admin_path) if admin_path else None

    peat_frames = []
    for p_path in (prims_peat_path, klhk_peat_path):
        if p_path is not None:
            pg = extract_homogeneous_geometries(sanitize_geometries(gpd.read_parquet(p_path)).to_crs("EPSG:4326"), "polygon")
            if pg is not None and not pg.empty:
                peat_frames.append(pg[["geometry"]])
    peat_union_gdf = (
        gpd.GeoDataFrame(pd.concat(peat_frames, ignore_index=True), crs="EPSG:4326")
        if peat_frames
        else None
    )

    # Load & sanitize parcels ONCE upfront (prevents raw/invalid geometry leakage or length mismatch)
    raw_parcels_gdf, parcel_id_col, parcel_source = _load_or_build_parcels(parcels_path, outputs_root)
    parcels_gdf = sanitize_geometries(raw_parcels_gdf).to_crs("EPSG:4326").reset_index(drop=True)
    if parcels_gdf.empty:
        raise ValueError("No valid parcel geometries remained after sanitization.")

    # Measure exact PRIMS+KLHK peatland overlap on parcels (zero unverified mineral-soil claims)
    peat_ea = peat_union_gdf.to_crs(equal_area_crs) if peat_union_gdf is not None else None
    parcels_ea = parcels_gdf.to_crs(equal_area_crs)
    parcel_peat_overlaps = [
        dissolved_overlap_pct(g, peat_ea) if peat_ea is not None else None
        for g in parcels_ea.geometry
    ]

    # 1. Run Indonesia hybrid adapter & Global fallback adapter
    idn_adapter = IndonesiaSocioAdapter(
        kawasan_hutan_gdf=kh_gdf,
        prims_socio_gdf=prims_gdf,
        klhk_landcover_gdf=klhk_lc_gdf,
        osm_network_gdf=osm_gdf,
        worldpop_raster_path=worldpop_path,
        podes_desa_gdf=podes_gdf,
    )
    global_adapter = GlobalFallbackSocioAdapter(
        country_iso3=country_iso3,
        osm_network_gdf=osm_gdf,
        worldpop_raster_path=worldpop_path,
    )

    national_payload, national_diag = idn_adapter.build_adapter_payload(
        parcels_gdf,
        unit_id_col=parcel_id_col,
        unit_level="parcel",
        equal_area_crs=equal_area_crs,
        metric_crs=metric_crs,
    )
    national_diag["peatland_overlap_pct"] = parcel_peat_overlaps

    # 10-year pre-start land-use history (VMD0054 de minimis screen, audit M35-18)
    jrc_tmf_path = _resolve_local_dataset(catalog, "jrc_tmf", res_order)
    oil_palm_path = _resolve_local_dataset(catalog, "oil_palm_descals_v1_2", res_order)
    start_year = int(str((cfg.get("time_windows") or {}).get("project_start_date", "2024-01-01"))[:4])
    eng_hist = _load_sibling("m04_leakage_vmd0054", "leakage_vmd0054.py")
    hist_df = eng_hist.screen_preproject_landuse_history(
        parcels_gdf,
        parcel_id_col=parcel_id_col,
        project_start_year=start_year,
        jrc_tmf_path=jrc_tmf_path,
        oil_palm_path=oil_palm_path,
    )
    for col in hist_df.columns:
        if col != parcel_id_col:
            national_diag[col] = pd.Series(hist_df[col].values, index=national_diag.index, dtype=object)

    global_payload, global_diag = global_adapter.build_adapter_payload(
        parcels_gdf,
        unit_id_col=parcel_id_col,
        unit_level="parcel",
        equal_area_crs=equal_area_crs,
        metric_crs=metric_crs,
    )

    # Validate both adapter payloads against socio_adapter_schema.json
    socio_schema = REPO_ROOT / "config" / "schemas" / "socio_adapter_schema.json"
    validate_against_schema(national_payload, socio_schema)
    validate_against_schema(global_payload, socio_schema)

    # 2. Surrounding-frontier multi-radius sensitivity (`2 km`, `5 km`, `10 km` forensic proxy)
    eng = _load_sibling("m04_leakage_vmd0054", "leakage_vmd0054.py")
    aoi_extent = (
        gpd.GeoDataFrame(geometry=[box(*bbox)], crs="EPSG:4326")
        .to_crs(metric_crs)
        .buffer(outer_buffer_m)
    )
    extent_gdf = gpd.GeoDataFrame(geometry=aoi_extent, crs=metric_crs).to_crs("EPSG:4326")

    leakage_radii = sorted({2000.0, nominal_leakage_m, max(10000.0, nominal_leakage_m)})
    leakage_summary = eng.evaluate_leakage_belt_sensitivity(
        parcels_gdf,
        radii_m=leakage_radii,
        nominal_radius_m=nominal_leakage_m,
        coverage_extent_gdf=extent_gdf,
        kawasan_hutan_gdf=kh_gdf,
        prims_socio_gdf=prims_gdf,
        klhk_landcover_gdf=klhk_lc_gdf,
        peatland_union_gdf=peat_union_gdf,
        osm_network_gdf=osm_gdf,
        worldpop_raster_path=worldpop_path,
        equal_area_crs=equal_area_crs,
        metric_crs=metric_crs,
    )

    # 3. Paired MAUP Spatial-Aggregation Audit (Parcel vs BIG Kecamatan vs Kabupaten, clipped to common extent)
    common_ext_m = eng._common_layer_extent_metric(
        extent_gdf, [kh_gdf], metric_crs
    )
    common_ext_gdf = (
        gpd.GeoDataFrame(geometry=[common_ext_m], crs=metric_crs).to_crs("EPSG:4326")
        if common_ext_m is not None
        else extent_gdf
    )
    if admin_gdf is not None and not admin_gdf.empty:
        maup_summary = eng.run_maup_aggregation_audit(
            national_diag,
            parcels_gdf,
            admin_gdf,
            idn_adapter,
            parcel_id_col=parcel_id_col,
            common_extent_gdf=common_ext_gdf,
            equal_area_crs=equal_area_crs,
            metric_crs=metric_crs,
        )
    else:
        maup_summary = {"evaluated": False, "reason": "admin_boundaries layer unavailable."}

    # 4. Run all 7 Fail-Closed Adversarial VVB Stress-Tests
    checks, flags = eng.evaluate_socio_stress_tests(
        national_payload=national_payload,
        national_diag_df=national_diag,
        global_payload=global_payload,
        global_diag_df=global_diag,
        leakage_belt_summary=leakage_summary,
        maup_summary=maup_summary,
    )

    # 5. Assemble Claim Metrics & Twin-Track Envelope
    nom_belt = leakage_summary["nominal_belt"]
    flagged_count = int((national_diag["tenure_conflict_flag"] == "overlap_flagged").sum())
    mean_lpi = round(float(national_diag["leakage_pressure_index"].mean()), 4)
    max_lpi = round(float(national_diag["leakage_pressure_index"].max()), 4)
    total_area_ha = float(national_diag["area_ha"].sum())
    total_pop = float(national_diag["estimated_population"].sum())
    portfolio_pop_dens = round(total_pop / (total_area_ha / 100.0), 2) if total_area_ha > 0 else 0.0
    max_peat_ov = (
        round(float(max(v for v in parcel_peat_overlaps if v is not None)), 2)
        if any(v is not None for v in parcel_peat_overlaps)
        else None
    )
    live_vals = national_diag["klhk_livelihood_displacement_pct"].dropna()
    max_live_pct = round(float(live_vals.max()), 2) if not live_vals.empty else None

    claim_summary = (
        f"Indonesia hybrid socio-economic, VMD0054 & safeguards screening evaluated {len(national_diag)} parcel(s) "
        f"({parcel_source}; max peat overlap={max_peat_ov}%): {flagged_count}/{len(national_diag)} flagged for "
        f"Kemenhut Kawasan Hutan / SK Pelepasan / PRIMS concession overlap; portfolio pop density={portfolio_pop_dens:.1f}/km2 "
        f"(total ~{total_pop:.0f}); mean parcel LPI={mean_lpi:.3f} (max={max_lpi:.3f}); nominal {nom_belt['radius_m']} m "
        f"surrounding-frontier proxy ring exposes ~{nom_belt['estimated_population_exposed']:.0f} people across "
        f"{nom_belt['anthropogenic_frontier_pct']:.1f}% anthropogenic/ag/plantation/cleared cover and "
        f"{nom_belt['receiving_natural_forest_pct']:.1f}% receiving natural forest."
    )

    # Build AOI-level BPS PODES 2024 village summary (core AOI villages intersecting bbox)
    podes_aoi_summary: dict[str, Any] = {"available": False}
    if podes_gdf is not None and not podes_gdf.empty:
        aoi_poly = box(*bbox)
        p_core = podes_gdf[podes_gdf.intersects(aoi_poly)].copy()
        n_core = int(len(p_core))
        if n_core > 0:
            podes_aoi_summary = {
                "available": True,
                "source": "BPS PODES 2024 (Desa) joined 1:1 to BIG Desa 2026 (disseminated village aggregates; zero PII)",
                "core_aoi_village_count": n_core,
                "buffered_10km_village_count": int(len(podes_gdf)),
                "lacking_official_village_map": int((~p_core["has_official_village_map"].fillna(False)).sum()),
                "bordering_or_inside_forest_estate": int(
                    p_core["forest_edge_status"].isin(["inside_forest", "edge_forest"]).sum()
                ),
                "reporting_hutan_adat": int((p_core["forest_tenure_status"] == "customary_hutan_adat").sum()),
                "with_social_forestry_2023": int(p_core["has_social_forestry_2023"].fillna(False).sum()),
                "with_lembaga_adat": int((p_core["lembaga_adat_count"].fillna(0) > 0).sum()),
                "with_tanah_kas_desa_or_ulayat": int(
                    p_core["has_tanah_kas_desa_or_ulayat"].fillna(False).sum()
                    if "has_tanah_kas_desa_or_ulayat" in p_core.columns
                    else p_core.get("has_communal_ulayat_land", pd.Series([False] * n_core)).fillna(False).sum()
                ),
                "with_village_forest": int(p_core["has_village_forest"].fillna(False).sum()),
                "with_bpd_women_representation": int(p_core["has_bpd_women"].fillna(False).sum()),
                "with_bumdes": int((p_core["bumdes_units"].fillna(0) > 0).sum()),
                "primary_livelihood_agriculture": int(p_core["primary_livelihood_agri"].fillna(False).sum()),
                "primary_subsector_plantation": int((p_core["agri_subsector"] == "plantation").sum()),
                "collecting_fuelwood_from_forest": int(p_core["fuelwood_from_forest_estate"].fillna(False).sum()),
                "reporting_agri_burning_practice": int(p_core["agri_burning_practice"].fillna(False).sum()),
                "flood_affected_2023_2024": int(p_core["flood_occurred_2023_2024"].fillna(False).sum()),
                "karhutla_affected_2023_2024": int(p_core["karhutla_occurred_2023_2024"].fillna(False).sum()),
                "with_disaster_ews": int(p_core["has_disaster_ews"].fillna(False).sum()),
                "proklim_villages": int(p_core["is_proklim"].fillna(False).sum()),
                "destana_villages": int(p_core["is_destana"].fillna(False).sum()),
                "reporting_mass_conflict_past_yr": int(p_core["mass_conflict_past_yr"].fillna(False).sum()),
                "road_4wd_restricted_or_impassable": int((~p_core["road_4wd_passable_all_year"].fillna(True)).sum()),
                "with_4g_5g_internet": int(p_core["has_4g_5g_internet"].fillna(False).sum()),
                "total_sktm_poverty_letters_2023": int(p_core["sktm_poverty_letters_2023"].fillna(0).sum()),
                "total_blt_poor_households_2023": int(p_core["blt_poor_households_2023"].fillna(0).sum()),
            }

    claim_metrics: dict[str, Any] = {
        "parcel_source": parcel_source,
        "parcel_count": int(len(national_diag)),
        "total_parcel_area_ha": round(total_area_ha, 2),
        "total_parcel_estimated_population": round(total_pop, 1),
        "portfolio_population_density_km2": portfolio_pop_dens,
        "max_parcel_peatland_overlap_pct": max_peat_ov,
        "podes_2024_aoi_summary": podes_aoi_summary,
        "national_adapter": {
            "adapter_name": national_payload["adapter_name"],
            "data_tier": national_payload["data_tier"],
            "parcels_overlap_flagged": flagged_count,
            "parcels_none_detected_in_layer": int(
                (national_diag["tenure_conflict_flag"] == "none_detected_in_layer").sum()
            ),
            "forest_estate_distribution": {
                str(k): int(v) for k, v in national_diag["forest_estate_class"].fillna("UNCLASSIFIED").value_counts().items()
            },
            "mean_dist_to_road_m": round(float(national_diag["dist_to_road_m"].mean()), 1),
            "mean_parcel_population_density_km2": round(float(national_diag["population_density_km2"].mean()), 2),
            "mean_leakage_pressure_index": mean_lpi,
            "max_leakage_pressure_index": max_lpi,
            "max_livelihood_displacement_pct": max_live_pct,
            "coverage_gaps": national_payload["coverage_gaps"],
        },
        "global_fallback_comparison": {
            "adapter_name": global_payload["adapter_name"],
            "data_tier": global_payload["data_tier"],
            "parcels_overlap_flagged": int((global_diag["tenure_conflict_flag"] == "overlap_flagged").sum()),
            "conflicts_hidden_vs_national": max(
                0,
                flagged_count - int((global_diag["tenure_conflict_flag"] == "overlap_flagged").sum()),
            ),
        },
        "surrounding_frontier_nominal": nom_belt,
        "surrounding_frontier_sensitivity_spread_pct": leakage_summary["sensitivity_spread_pct"],
        "maup_audit_headlines": {
            "evaluated": bool(maup_summary.get("evaluated", False)),
            "admin_units_are_aoi_clipped_fragments": maup_summary.get("admin_units_are_aoi_clipped_fragments"),
            "max_peak_attenuation_subdistrict_pct": maup_summary.get("max_peak_attenuation_subdistrict_pct"),
            "max_peak_attenuation_district_pct": maup_summary.get("max_peak_attenuation_district_pct"),
            "max_paired_rel_distortion_pct": maup_summary.get("max_paired_rel_distortion_pct"),
        },
        "parcel_table": national_diag.drop(columns=["kh_composition_pct"]).where(
            pd.notna(national_diag.drop(columns=["kh_composition_pct"])), None
        ).to_dict(orient="records"),
    }

    assumptions = [
        "All spatial overlap percentages computed via dissolved polygonal unions in equal-area CRS (EPSG:6933); road and waterway/canal distances computed in local UTM metric CRS (EPSG:32748).",
        "Population counts and densities from WorldPop 2024 100 m settlement-constrained density (uninhabited cells unmasked to 0.0; each pixel weighted by the fraction inside the polygon; sums divided by the equal-area polygon-raster intersection area in km^2); does not substitute for household-level censuses or FPIC surveys.",
        "NOTE (BPS PODES 2024 Village Proxy): Disseminated BPS PODES 2024 (Desa) village aggregates joined 1:1 to BIG Desa 2026 provide village-scale screening indicators (compliance_level='screening_proxy'; >=1.0% parcel-overlap materiality floor applied to village boolean/SKTM/BLT context counts to prevent boundary-sliver inflation). SKTM/BLT sums represent full intersecting-village totals (not parcel-resident counts; subject to MAUP), r1403b combines Tanah Kas Desa (village treasury land) and ulayat land, and village census data NEVER substitutes for household-level FPIC documentation, BRWA customary mapping, or BPN cadastral land titles.",
        "NOTE (VMD0054 Scope): Official Verra VMD0054 v1.1 (2026-01-13; v1.0 inactive from 2027-02-01) quantifies activity-shifting and market leakage from ground-surveyed foregone production (FP) inside the project area—NOT fixed GIS concentric buffer radii. The 2/5/10 km rings and heuristic leakage_pressure_index [0, 1] are surrounding-frontier spatial forensic proxies (and v2 VMD0055 hooks).",
        "NOTE (Peatland Screening Gate): v1 mineral-soil ARR accounting excludes mapped PRIMS BRGM + KLHK peatlands (Module 01); surrounding 5/10 km rings span KHG peatlands/canals representing external receiving-ecosystem and contagion risk.",
        "NOTE (NPRT External Risk & VCS v5 Safeguards): Outputs carry compliance_level='forensic_signal' and provide non-binding screening inputs to the live Verra Project Hub AFOLU NPRT External Risk Calculator (fail caps: External >20, Overall >60) and VCS v5 Right-to-Operate / IPLC FPIC mandates. tenure_conflict_flag='none_detected_in_layer' NEVER proves clear BPN title (SHM/HGU/HGB), absence of customary (adat/BRWA) claims, or FPIC.",
        "NOTE (MAUP Fragments & WDPA): BIG administrative polygons in the MAUP audit are AOI-clipped jurisdictional fragments rather than full regencies; raw UNEP-WCMC WDPA polygons are excluded from tracked open data/ due to non-commercial licensing (KLHK HL/TAHURA/HK provides national statutory protection screening).",
    ]

    envelope = build_twin_track_envelope(
        module_id="04_socioeconomic_safeguards",
        project_id=project_id,
        compliance_level="forensic_signal",
        verra_clauses=[
            "VMD0054-Leakage",
            "NPRT-v5-Categories",
            "VCS-v5-dMRV-Lineage",
            "Indonesia-Dual-Context",
        ],
        claim_summary=claim_summary,
        claim_metrics=claim_metrics,
        assumptions=assumptions,
        stress_checks=checks,
        vvb_priority_flags=flags,
    )
    validate_against_schema(envelope, REPO_ROOT / "config" / "schemas" / "stress_test_schema.json")

    # 6. Write all Module 04 artifacts (strict RFC-8259 JSON, no NaN/Infinity)
    (out_dir / "socio_adapter_indonesia.json").write_text(
        json.dumps(national_payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "socio_adapter_global_fallback.json").write_text(
        json.dumps(global_payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "leakage_and_maup_summary.json").write_text(
        json.dumps(
            {
                "project_id": project_id,
                "compliance_level": "forensic_signal",
                "surrounding_frontier_sensitivity": leakage_summary,
                "maup_aggregation_audit": maup_summary,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "twin_track_report.json").write_text(
        json.dumps(envelope, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # Export clean sanitized parcel-level GeoParquet in EPSG:4326 for Module 05 Triangulation Engine
    diag_export = national_diag.copy()
    diag_export["kh_composition_json"] = diag_export["kh_composition_pct"].apply(
        lambda d: json.dumps(d, sort_keys=True)
    )
    diag_export = diag_export.drop(columns=["kh_composition_pct"])
    merged_geo = gpd.GeoDataFrame(
        diag_export,
        geometry=parcels_gdf.geometry.values,
        crs="EPSG:4326",
    )
    merged_geo.to_parquet(out_dir / "parcel_safeguards_summary.parquet", compression="zstd", index=False)

    return envelope


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Module 04: Socio-Economic, VMD0054 Leakage & Safeguards (Indonesia Adapter + Twin-Track)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config" / "project_template.yaml",
        help="Path to project configuration YAML.",
    )
    parser.add_argument(
        "--parcels",
        type=Path,
        default=None,
        help="Optional candidate project parcels GeoParquet/GeoJSON (defaults to Module 01 output or Jambi demo parcels).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to outputs/04_socioeconomic_safeguards).",
    )
    args = parser.parse_args(argv)

    envelope = run_module_04(
        args.config,
        parcels_path=args.parcels,
        output_dir=args.output_dir,
    )
    print(json.dumps(envelope, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
