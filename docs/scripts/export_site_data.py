"""Export compact, committed web-ready datasets into `docs/data/` for zero-compute Quarto + Observable JS pages.

Reads the real Jambi outputs from `outputs/01_*` .. `05_*` and bundled `data/` layers,
simplifies vector overlays for crisp browser SVG rendering, and writes lightweight JSON/CSV/GeoJSON
files so the Quarto website renders with zero Python execution on GitHub Pages while every chart,
KPI card, threshold slider, and zoomable 250 m map stays 100% driven by real pipeline outputs.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from shapely.geometry import box

DOCS_DATA_DIR = REPO_ROOT / "docs" / "data"


def _simplify_to_geojson(
    gdf: gpd.GeoDataFrame,
    out_path: Path,
    *,
    keep_cols: list[str],
    clip_bbox: list[float] | None = None,
    simplify_tol_deg: float = 0.0004,
) -> dict[str, Any]:
    """Clip, simplify, and write compact EPSG:4326 GeoJSON for crisp SVG overlay rendering."""
    g = gdf.to_crs("EPSG:4326").copy()
    if clip_bbox is not None:
        clip_df = gpd.GeoDataFrame(geometry=[box(*clip_bbox)], crs="EPSG:4326")
        g = gpd.clip(g, clip_df)
    g = g[g.geometry.notna() & (~g.geometry.is_empty)].copy()
    if simplify_tol_deg > 0.0 and not g.empty:
        g["geometry"] = g.geometry.simplify(simplify_tol_deg, preserve_topology=True)
    cols = [c for c in keep_cols if c in g.columns] + ["geometry"]
    g = g[cols].copy()
    # Convert any NaN to None so GeoJSON is strict RFC-8259
    for c in cols:
        if c != "geometry":
            g[c] = g[c].where(pd.notna(g[c]), None)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    g.to_file(out_path, driver="GeoJSON")
    return {"features": int(len(g)), "size_kb": round(out_path.stat().st_size / 1024.0, 1)}


def export_site_data() -> dict[str, Any]:
    DOCS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((REPO_ROOT / "config" / "project_template.yaml").read_text(encoding="utf-8"))
    catalog_raw = yaml.safe_load((REPO_ROOT / "config" / "catalog.yaml").read_text(encoding="utf-8"))
    manifest = json.loads((REPO_ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    bbox = list(cfg["aoi"]["bbox_wgs84"])
    outputs_root = REPO_ROOT / cfg["data_mode"]["outputs_dir"]

    report_map: dict[str, Any] = {}
    for mod_id in (
        "01_boundaries_eligibility",
        "02_eo_biophysical",
        "03_climate_risk",
        "04_socioeconomic_safeguards",
        "05_triangulation_audit",
    ):
        p = outputs_root / mod_id / "twin_track_report.json"
        if p.exists():
            report_map[mod_id] = json.loads(p.read_text(encoding="utf-8"))

    stats: dict[str, Any] = {}

    # 1. Canonical 250 m Jambi multi-attribute grid -> compact CSV + grid_meta.json
    grid_pq = outputs_root / "05_triangulation_audit" / "triangulation_grid_250m.parquet"
    grid_gdf = gpd.read_parquet(grid_pq)
    grid_cols = [
        "cell_id",
        "row",
        "col",
        "lon",
        "lat",
        "in_project_parcel",
        "parcel_id",
        "peat_prims_pct",
        "peat_klhk_pct",
        "peat_union_pct",
        "dist_to_peat_m",
        "near_peat_edge_250m",
        "jrc_forest_pct",
        "hansen_tc_pct",
        "forest_def_drift_pct",
        "klhk_2024_code",
        "monoculture_pct",
        "managed_forest_proxy_pct",
        "si_2023",
        "si_2024",
        "delta_si",
        "s1_vh_db",
        "gem15_elev_m",
        "gem15_ndsm_m",
        "meta_ch_m",
        "burnscar_pct",
        "dist_to_canal_m",
        "kh_code",
        "sk_overlap_pct",
        "concession_pct",
        "pop_dens_km2",
        "dist_to_road_m",
        "livelihood_pct",
        "swidden_fallow_pct",
        "leakage_pressure_index",
        "eo_conflict_score",
        "climate_fire_conflict_score",
        "socio_safeguard_conflict_score",
        "cross_domain_disagreement_flag",
        "single_domain_redline_flag",
        "composite_risk_score",
        "vvb_priority_tier",
        "primary_conflict_driver",
        "desa_name",
        "podes_matched",
        "podes_forest_edge",
        "podes_has_official_map",
        "podes_hutan_adat",
        "podes_agri_burning",
        "podes_fuelwood_forest",
        "podes_flood_2023_24",
        "podes_karhutla_2023_24",
        "podes_lembaga_adat",
        "podes_tanah_kas_desa_or_ulayat",
        "podes_road_4wd_restricted",
        "podes_has_4g_5g",
        "podes_sktm_letters",
        "podes_mass_conflict",
    ]
    grid_df = grid_gdf[[c for c in grid_cols if c in grid_gdf.columns]].copy()
    # Compact bools as 0/1 to shrink CSV payload ~30%
    for bcol in (
        "in_project_parcel",
        "near_peat_edge_250m",
        "cross_domain_disagreement_flag",
        "single_domain_redline_flag",
        "podes_matched",
        "podes_has_official_map",
        "podes_hutan_adat",
        "podes_agri_burning",
        "podes_fuelwood_forest",
        "podes_flood_2023_24",
        "podes_karhutla_2023_24",
        "podes_lembaga_adat",
        "podes_tanah_kas_desa_or_ulayat",
        "podes_road_4wd_restricted",
        "podes_has_4g_5g",
        "podes_mass_conflict",
    ):
        if bcol in grid_df.columns:
            grid_df[bcol] = grid_df[bcol].astype(int)
    # Round floats aggressively where appropriate for compact browser CSV
    for fcol, nd in [
        ("lon", 5),
        ("lat", 5),
        ("si_2023", 3),
        ("si_2024", 3),
        ("delta_si", 3),
        ("s1_vh_db", 1),
        ("gem15_elev_m", 1),
        ("gem15_ndsm_m", 1),
        ("meta_ch_m", 1),
        ("pop_dens_km2", 1),
        ("dist_to_peat_m", 0),
        ("dist_to_canal_m", 0),
        ("dist_to_road_m", 0),
        ("leakage_pressure_index", 3),
        ("eo_conflict_score", 3),
        ("climate_fire_conflict_score", 3),
        ("socio_safeguard_conflict_score", 3),
        ("composite_risk_score", 3),
    ]:
        if fcol in grid_df.columns:
            grid_df[fcol] = pd.to_numeric(grid_df[fcol], errors="coerce").round(nd)

    grid_csv = DOCS_DATA_DIR / "grid_250m.csv"
    grid_df.to_csv(grid_csv, index=False)
    stats["grid_250m.csv"] = {"rows": int(len(grid_df)), "size_kb": round(grid_csv.stat().st_size / 1024.0, 1)}

    audit_manifest = json.loads((outputs_root / "05_triangulation_audit" / "audit_manifest.json").read_text(encoding="utf-8"))
    grid_meta = audit_manifest["triangulation_grid_spec"]
    (DOCS_DATA_DIR / "grid_meta.json").write_text(json.dumps(grid_meta, indent=2) + "\n", encoding="utf-8")

    # 2. Vector overlays for crisp SVG rendering on top of the zoomable 250 m canvas map
    parcels_pq = outputs_root / "04_socioeconomic_safeguards" / "parcel_safeguards_summary.parquet"
    if parcels_pq.exists():
        stats["parcels.geojson"] = _simplify_to_geojson(
            gpd.read_parquet(parcels_pq),
            DOCS_DATA_DIR / "parcels.geojson",
            keep_cols=[
                "unit_id",
                "area_ha",
                "forest_estate_class",
                "tenure_conflict_flag",
                "protected_area_overlap_pct",
                "concession_overlap_pct",
                "sk_pelepasan_overlap_pct",
                "klhk_livelihood_displacement_pct",
                "peatland_overlap_pct",
                "population_density_km2",
                "estimated_population",
                "leakage_pressure_index",
            ],
            simplify_tol_deg=0.0,
        )

    admin_pq = REPO_ROOT / "data" / "boundaries" / "admin_boundaries.parquet"
    if admin_pq.exists():
        adm = gpd.read_parquet(admin_pq)
        adm["kecamatan"] = adm["a3name"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
        adm["kabupaten"] = adm["a2name"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
        stats["admin_kecamatan.geojson"] = _simplify_to_geojson(
            adm,
            DOCS_DATA_DIR / "admin_kecamatan.geojson",
            keep_cols=["kecamatan", "kabupaten"],
            clip_bbox=bbox,
            simplify_tol_deg=0.0005,
        )

    kh_pq = REPO_ROOT / "data" / "socio" / "kawasan_hutan_2025.parquet"
    if kh_pq.exists():
        stats["kawasan_hutan.geojson"] = _simplify_to_geojson(
            gpd.read_parquet(kh_pq),
            DOCS_DATA_DIR / "kawasan_hutan.geojson",
            keep_cols=["kh_code", "ket", "sk_overlap_flag"],
            clip_bbox=bbox,
            simplify_tol_deg=0.0005,
        )

    peat_parts = []
    for p_rel in ("data/peatland/peatland_prims_brgm.parquet", "data/peatland/peatland_klhk_khg.parquet"):
        pp = REPO_ROOT / p_rel
        if pp.exists():
            peat_parts.append(gpd.read_parquet(pp)[["geometry"]])
    if peat_parts:
        peat_all = gpd.GeoDataFrame(pd.concat(peat_parts, ignore_index=True), crs="EPSG:4326").dissolve()
        peat_all["layer"] = "peat_union"
        stats["peatland_union.geojson"] = _simplify_to_geojson(
            peat_all,
            DOCS_DATA_DIR / "peatland_union.geojson",
            keep_cols=["layer"],
            clip_bbox=bbox,
            simplify_tol_deg=0.0006,
        )

    # 2b. Optional Jambi Province / Sumatra locator GeoJSONs (from VCS_LOCAL_IDN_BND_DIR via .env if available)
    import os
    from dotenv import load_dotenv

    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)
    bnd_dir_val = os.environ.get("VCS_LOCAL_IDN_BND_DIR", "").strip()
    if bnd_dir_val and Path(bnd_dir_val).is_dir():
        bnd_dir = Path(bnd_dir_val)
        kab_files = sorted(bnd_dir.glob("*kabkota*.parquet"))
        prov_files = sorted(bnd_dir.glob("*provinsi*.parquet"))
        if kab_files:
            kab = gpd.read_parquet(kab_files[0])
            jambi_kab = kab[kab["a1bps"].astype(str).str.strip() == "15"].copy()
            if not jambi_kab.empty:
                jambi_kab["kabupaten"] = jambi_kab["a2name"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
                jambi_kab["is_aoi_regency"] = jambi_kab.intersects(box(*bbox))
                stats["jambi_kabkota.geojson"] = _simplify_to_geojson(
                    jambi_kab,
                    DOCS_DATA_DIR / "jambi_kabkota.geojson",
                    keep_cols=["kabupaten", "a2bps", "is_aoi_regency"],
                    clip_bbox=None,
                    simplify_tol_deg=0.012,
                )
            # Extension A locator: Central Kalimantan (BPS province code 62) regencies, same BIG source.
            kalteng_kab = kab[kab["a1bps"].astype(str).str.strip() == "62"].copy()
            if not kalteng_kab.empty:
                kalteng_kab["name"] = kalteng_kab["a2name"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
                stats["kalteng_wrc_ccb/kalteng_kabkota.geojson"] = _simplify_to_geojson(
                    kalteng_kab,
                    DOCS_DATA_DIR / "kalteng_wrc_ccb" / "kalteng_kabkota.geojson",
                    keep_cols=["name", "a2bps"],
                    clip_bbox=None,
                    simplify_tol_deg=0.012,
                )
        if prov_files:
            prov = gpd.read_parquet(prov_files[0])
            sumatra_codes = {"11", "12", "13", "14", "15", "16", "17", "18", "19", "21"}
            sum_p = prov[prov["a1bps"].astype(str).str.strip().isin(sumatra_codes)].copy()
            if not sum_p.empty:
                # Keep mainland & major islands (>0.015 deg^2) so Sumatra locator stays <60 KB
                from shapely.geometry import MultiPolygon, Polygon

                def _drop_tiny_islands(geom, min_area_deg2=0.015):
                    if isinstance(geom, Polygon):
                        return geom
                    if isinstance(geom, MultiPolygon):
                        kept = [p for p in geom.geoms if p.area >= min_area_deg2]
                        if not kept:
                            kept = [max(geom.geoms, key=lambda p: p.area)]
                        return MultiPolygon(kept) if len(kept) > 1 else kept[0]
                    return geom

                sum_p["geometry"] = sum_p.geometry.apply(_drop_tiny_islands)
                sum_p["provinsi"] = sum_p["a1name"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
                sum_p["is_jambi"] = sum_p["a1bps"].astype(str).str.strip() == "15"
                stats["sumatra_provinces.geojson"] = _simplify_to_geojson(
                    sum_p,
                    DOCS_DATA_DIR / "sumatra_provinces.geojson",
                    keep_cols=["provinsi", "a1bps", "is_jambi"],
                    clip_bbox=None,
                    simplify_tol_deg=0.04,
                )

    # 3. Tabular module artifacts (VVB samples, Module 02 plots, Module 03 climate & CMIP6, Module 04 adapters/MAUP)
    vvb_csv_src = outputs_root / "05_triangulation_audit" / "vvb_field_sampling_plan.csv"
    if vvb_csv_src.exists():
        vvb_df = pd.read_csv(vvb_csv_src)
        vvb_out = DOCS_DATA_DIR / "vvb_samples.csv"
        vvb_df.to_csv(vvb_out, index=False)
        stats["vvb_samples.csv"] = {"rows": int(len(vvb_df)), "size_kb": round(vvb_out.stat().st_size / 1024.0, 1)}

    m02_plots_pq = outputs_root / "02_eo_biophysical" / "matched_plots_diagnostics.parquet"
    if m02_plots_pq.exists():
        mp_df = pd.read_parquet(m02_plots_pq)
        mp_out = DOCS_DATA_DIR / "matched_plots.csv"
        mp_df.to_csv(mp_out, index=False)
        stats["matched_plots.csv"] = {"rows": int(len(mp_df)), "size_kb": round(mp_out.stat().st_size / 1024.0, 1)}

    m03_clim_pq = outputs_root / "03_climate_risk" / "climate_anomalies_monthly.parquet"
    if m03_clim_pq.exists():
        cm_df = pd.read_parquet(m03_clim_pq)
        cm_out = DOCS_DATA_DIR / "climate_monthly.csv"
        cm_df.to_csv(cm_out, index=False)
        stats["climate_monthly.csv"] = {"rows": int(len(cm_df)), "size_kb": round(cm_out.stat().st_size / 1024.0, 1)}

    cmip_pq = REPO_ROOT / "data" / "climate" / "cmip6_cckp_nprt.parquet"
    if cmip_pq.exists():
        cp_df = pd.read_parquet(cmip_pq)
        cp_out = DOCS_DATA_DIR / "cmip6_nprt.csv"
        cp_df.to_csv(cp_out, index=False)
        stats["cmip6_nprt.csv"] = {"rows": int(len(cp_df)), "size_kb": round(cp_out.stat().st_size / 1024.0, 1)}

    podes_pq = REPO_ROOT / "data" / "socio" / "bps_podes_2024_desa.parquet"
    if podes_pq.exists():
        podes_gdf = gpd.read_parquet(podes_pq)
        podes_core = podes_gdf[podes_gdf.intersects(box(*bbox))].drop(columns=["geometry"]).copy()
        podes_out = DOCS_DATA_DIR / "podes_villages.csv"
        podes_core.sort_values(["kab_name", "kec_name", "desa_name"]).to_csv(podes_out, index=False)
        stats["podes_villages.csv"] = {
            "rows": int(len(podes_core)),
            "size_kb": round(podes_out.stat().st_size / 1024.0, 1),
        }

    # Module 04 adapters + surrounding-frontier + MAUP bundle
    socio_bundle = {
        "indonesia": json.loads((outputs_root / "04_socioeconomic_safeguards" / "socio_adapter_indonesia.json").read_text(encoding="utf-8")),
        "global_fallback": json.loads((outputs_root / "04_socioeconomic_safeguards" / "socio_adapter_global_fallback.json").read_text(encoding="utf-8")),
        "leakage_and_maup": json.loads((outputs_root / "04_socioeconomic_safeguards" / "leakage_and_maup_summary.json").read_text(encoding="utf-8")),
    }
    (DOCS_DATA_DIR / "socio_adapters.json").write_text(
        json.dumps(socio_bundle, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    # 4. Catalog + Manifest provenance table for Guide -> Data page
    manifest_by_id = {f["dataset_id"]: f for f in manifest.get("files", [])}
    catalog_rows = []
    for ds_id, meta in catalog_raw.get("datasets", {}).items():
        mf = manifest_by_id.get(ds_id, {})
        catalog_rows.append(
            {
                "dataset_id": ds_id,
                "domain": meta.get("domain"),
                "description": meta.get("description"),
                "format": meta.get("format"),
                "crs": meta.get("crs"),
                "temporal_coverage": meta.get("temporal_coverage"),
                "license": meta.get("license"),
                "compliance_level": meta.get("compliance_level"),
                "local_env_var": meta.get("local_env_var"),
                "cloud_fallback": meta.get("cloud_fallback"),
                "modules": ", ".join(meta.get("modules", [])),
                "size_mb": mf.get("size_mb"),
                "sha256_short": str(mf.get("sha256", ""))[:12],
                "source_provenance": mf.get("source_provenance"),
                "note": meta.get("note"),
            }
        )
    (DOCS_DATA_DIR / "catalog_summary.json").write_text(
        json.dumps(
            {
                "total_size_mb": manifest.get("total_size_mb"),
                "size_budget_mb": manifest.get("size_budget_mb"),
                "file_count": len(manifest.get("files", [])),
                "aoi_id": manifest.get("aoi_id"),
                "bbox_wgs84": manifest.get("bbox_wgs84"),
                "datasets": catalog_rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    # 5. Master summary.json combining all 5 modules, Olofsson summary, NPRT summary, Finding Register & Lineage
    finding_reg = json.loads((outputs_root / "05_triangulation_audit" / "vvb_finding_register.json").read_text(encoding="utf-8"))
    olofsson = json.loads((outputs_root / "02_eo_biophysical" / "olofsson_accuracy_summary.json").read_text(encoding="utf-8"))
    nprt_sum = json.loads((outputs_root / "03_climate_risk" / "nprt_longevity_summary.json").read_text(encoding="utf-8"))

    summary = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "project": cfg["project"],
        "aoi": cfg["aoi"],
        "time_windows": cfg["time_windows"],
        "data_bundle": {
            "total_size_mb": manifest.get("total_size_mb"),
            "size_budget_mb": manifest.get("size_budget_mb"),
            "file_count": len(manifest.get("files", [])),
        },
        "modules": report_map,
        "olofsson": olofsson,
        "nprt_summary": nprt_sum,
        "finding_register": finding_reg,
        "audit_manifest": audit_manifest,
    }
    sum_path = DOCS_DATA_DIR / "summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    stats["summary.json"] = {"size_kb": round(sum_path.stat().st_size / 1024.0, 1)}

    # 6. SYNTHETIC DEMO (evidence class `synthetic_demo`): kept in its own folder, never merged into summary.json,
    # so it cannot enter check totals or Decision Brief headline numbers.
    synth_report = REPO_ROOT / "outputs" / "synthetic_demo" / "02_eo_biophysical" / "twin_track_report.json"
    synth_csv = REPO_ROOT / "synthetic_demo" / "jambi_vm0047_field_plots_synthetic.csv"
    if synth_report.exists() and synth_csv.exists():
        synth_dir = DOCS_DATA_DIR / "jambi_vm0047_synthetic_demo"
        synth_dir.mkdir(parents=True, exist_ok=True)
        rep = json.loads(synth_report.read_text(encoding="utf-8"))
        eq28_check = next(c for c in rep["stress_test"]["checks"] if c["check_id"] == "ST-02-VM0047-UNCERTAINTY-EQ28")
        meta = json.loads(synth_csv.with_suffix(".json").read_text(encoding="utf-8"))
        meta.pop("generated_at_utc", None)
        demo = {
            "evidence_class": "synthetic_demo",
            "warning": meta["warning"],
            "eq28": rep["claim"]["metrics"]["vm0047_uncertainty_eq28"],
            "eq28_check": eq28_check,
            "generation": meta,
        }
        (synth_dir / "eq28_demo.json").write_text(json.dumps(demo, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        pd.read_csv(synth_csv).to_csv(synth_dir / "field_plots_synthetic.csv", index=False)
        stats["jambi_vm0047_synthetic_demo"] = {"files": 2}

    total_kb = sum(p.stat().st_size for p in DOCS_DATA_DIR.glob("*") if p.is_file()) / 1024.0
    return {"exported": stats, "docs_data_total_mb": round(total_kb / 1024.0, 3)}


if __name__ == "__main__":
    print(json.dumps(export_site_data(), indent=2))
