"""CLI & Python orchestrator for Module 05: Multi-Source Triangulation & VVB Audit Package.

Runs 100% offline against bundled Jambi `data/` and upstream `outputs/01_*` .. `04_*`:
1. Builds the canonical **250 m x 250 m (6.25 ha nominal UTM)** multi-attribute Jambi
   triangulation grid (`triangulation_grid_250m.parquet`) uniting EO (properly scaled
   `db100` S1 SAR & decimeter GEM-15), Climate/Fire (burn scars, padded canal & peat-edge
   distances), and Socio-Economic layers (`Kawasan Hutan 2025`, PRIMS concessions, KLHK 2024,
   mass-conserving WorldPop 2024, padded OSM roads/waterways) while preserving native-resolution
   Verra math in Modules 01-04.
2. Rolls up upstream Twin-Track reports (`01`..`04`) into a unified VVB Finding Register
   (CAR/CL), VM0047 v1.1 Sec 8.5.1 Eq. 28 uncertainty status (strictly separated from
   AFOLU NPRT buffer pool and VMD0054 leakage), and portable SHA-256 `audit_manifest.json`
   covering direct spatial inputs and output artifacts (playbook provenance practice).
3. Designs a spatially dispersed (`>=500 m`) risk-based **VVB Field-Verification Sampling Plan**
   (`vvb_field_sampling_plan.parquet` + `.csv`) covering P1/P2/P3 strata, mineral-peat edges
   (`<250 m` soil auger), Module 02 matched control plots, and parcel audit dispositions.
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

from vcsdmrv.catalog import DataCatalog, compute_sha256
from vcsdmrv.schemas import build_twin_track_envelope, validate_against_schema


def _load_sibling(name: str, filename: str):
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _resolve_with_lineage(
    catalog: DataCatalog,
    dataset_id: str,
    res_order: list[str],
    repo_root: Path,
) -> tuple[Path | None, dict[str, Any]]:
    """Resolve disk dataset and return portable SHA-256 lineage metadata."""
    disk_modes = [m for m in res_order if m in ("bundled", "local_env")] or ["bundled"]
    try:
        r = catalog.resolve(dataset_id, resolution_order=disk_modes)
        p = Path(r.uri)
        if p.exists() and p.is_file():
            rel = (
                p.resolve().relative_to(repo_root.resolve()).as_posix()
                if p.resolve().is_relative_to(repo_root.resolve())
                else p.name
            )
            return p, {
                "input_id": dataset_id,
                "source_mode": r.source_mode,
                "path": rel,
                "sha256": compute_sha256(p),
            }
    except FileNotFoundError:
        pass
    return None, {
        "input_id": dataset_id,
        "source_mode": "missing",
        "path": None,
        "sha256": None,
    }


def _load_upstream_vector(
    candidates: list[Path],
    input_id: str,
    repo_root: Path,
    outputs_root: Path,
) -> tuple[gpd.GeoDataFrame | None, dict[str, Any]]:
    for cand in candidates:
        if cand.exists() and cand.is_file():
            gdf = gpd.read_parquet(cand) if cand.suffix.lower() == ".parquet" else gpd.read_file(cand)
            if cand.resolve().is_relative_to(repo_root.resolve()):
                rel = cand.resolve().relative_to(repo_root.resolve()).as_posix()
            elif cand.resolve().is_relative_to(outputs_root.resolve()):
                rel = cand.resolve().relative_to(outputs_root.resolve()).as_posix()
            else:
                rel = cand.name
            return gdf, {
                "input_id": input_id,
                "source_mode": "upstream_output",
                "path": rel,
                "sha256": compute_sha256(cand),
            }
    return None, {"input_id": input_id, "source_mode": "missing", "path": None, "sha256": None}


def run_module_05(
    config_path: Path,
    *,
    outputs_root: Path | None = None,
    output_dir: Path | None = None,
    cell_size_m: float = 250.0,
    n_vvb_samples: int = 30,
    min_spacing_m: float = 500.0,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Execute Module 05 triangulation, uncertainty synthesis, provenance manifest & VVB sampling."""
    cfg: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    project_id = str(cfg["project"]["id"])
    bbox = list(cfg["aoi"]["bbox_wgs84"])
    metric_crs = str(cfg["aoi"]["local_metric_crs"])
    peat_edge_warn_m = float(cfg["aoi"].get("peatland_edge_warn_buffer_m", 250.0))
    res_order = list(cfg["data_mode"].get("resolution_order", ["bundled"]))

    catalog = DataCatalog(REPO_ROOT / cfg["data_mode"]["catalog_path"], repo_root=REPO_ROOT)
    out_root = outputs_root or (REPO_ROOT / cfg["data_mode"]["outputs_dir"])
    out_dir = output_dir or (out_root / "05_triangulation_audit")
    out_dir.mkdir(parents=True, exist_ok=True)

    tri = _load_sibling("m05_triangulation", "triangulation.py")
    pkg = _load_sibling("m05_audit_package", "audit_package.py")

    direct_inputs: list[dict[str, Any]] = []

    def _get_ds(ds_id: str) -> Path | None:
        p, meta = _resolve_with_lineage(catalog, ds_id, res_order, REPO_ROOT)
        direct_inputs.append(meta)
        return p

    # 1. Load bundled Jambi layers & record direct SHA-256 lineage
    prims_peat_p = _get_ds("peatland_prims_brgm")
    klhk_peat_p = _get_ds("peatland_klhk_khg")
    kh_p = _get_ds("klhk_kawasan_hutan_2025")
    prims_soc_p = _get_ds("socio_safeguards_layers")
    klhk_lc_p = _get_ds("klhk_landcover_2024")
    osm_p = _get_ds("osm_accessibility_network")
    podes_p = _get_ds("bps_podes_2024_desa")
    jrc_p = _get_ds("jrc_tmf")
    hansen_p = _get_ds("hansen_gfc_comparison")
    s1_p = _get_ds("sentinel1_sar_rtc")
    topo_p = _get_ds("topography_gem15_copdem")
    ch_p = _get_ds("canopy_height_proxy")
    wp_p = _get_ds("worldpop_population_2024")

    si_change_p = out_root / "02_eo_biophysical" / "si_change_2023_2024.tif"
    if si_change_p.exists():
        direct_inputs.append(
            {
                "input_id": "m02_si_change_raster",
                "source_mode": "upstream_output",
                "path": pkg._rel_posix(si_change_p, REPO_ROOT, fallback_root=out_root),
                "sha256": compute_sha256(si_change_p),
            }
        )
    else:
        si_change_p = None
        direct_inputs.append({"input_id": "m02_si_change_raster", "source_mode": "missing", "path": None, "sha256": None})

    parcels_gdf, parcel_lineage = _load_upstream_vector(
        [
            out_root / "04_socioeconomic_safeguards" / "parcel_safeguards_summary.parquet",
            out_root / "01_boundaries_eligibility" / "validated_boundaries_wgs84.geojson",
        ],
        "upstream_project_parcels",
        REPO_ROOT,
        out_root,
    )
    direct_inputs.append(parcel_lineage)

    # Load Module 02 matched control plots for ground verification targeting (optional)
    matched_plots_gdf = None
    mp_path = out_root / "02_eo_biophysical" / "matched_plots_diagnostics.parquet"
    if mp_path.exists():
        direct_inputs.append(
            {
                "input_id": "m02_matched_plots_diagnostics",
                "source_mode": "upstream_output",
                "path": pkg._rel_posix(mp_path, REPO_ROOT, fallback_root=out_root),
                "sha256": compute_sha256(mp_path),
            }
        )
        try:
            mp_raw = pd.read_parquet(mp_path)
            if "geometry" in mp_raw.columns:
                matched_plots_gdf = gpd.read_parquet(mp_path)
            elif {"lon", "lat"}.issubset(mp_raw.columns):
                matched_plots_gdf = gpd.GeoDataFrame(
                    mp_raw,
                    geometry=gpd.points_from_xy(mp_raw["lon"], mp_raw["lat"]),
                    crs="EPSG:4326",
                )
            elif {"x_utm", "y_utm"}.issubset(mp_raw.columns):
                matched_plots_gdf = gpd.GeoDataFrame(
                    mp_raw,
                    geometry=gpd.points_from_xy(mp_raw["x_utm"], mp_raw["y_utm"]),
                    crs=metric_crs,
                ).to_crs("EPSG:4326")
            elif {"x", "y"}.issubset(mp_raw.columns):
                matched_plots_gdf = gpd.GeoDataFrame(
                    mp_raw,
                    geometry=gpd.points_from_xy(mp_raw["x"], mp_raw["y"]),
                    crs=metric_crs,
                ).to_crs("EPSG:4326")
        except Exception:
            matched_plots_gdf = None

    grid_gdf, grid_meta = tri.build_canonical_audit_grid_250m(
        bbox,
        cell_size_m=cell_size_m,
        metric_crs=metric_crs,
        peat_edge_warn_m=peat_edge_warn_m,
        prims_peat_gdf=gpd.read_parquet(prims_peat_p) if prims_peat_p else None,
        klhk_peat_gdf=gpd.read_parquet(klhk_peat_p) if klhk_peat_p else None,
        kawasan_hutan_gdf=gpd.read_parquet(kh_p) if kh_p else None,
        prims_socio_gdf=gpd.read_parquet(prims_soc_p) if prims_soc_p else None,
        klhk_landcover_gdf=gpd.read_parquet(klhk_lc_p) if klhk_lc_p else None,
        osm_network_gdf=gpd.read_parquet(osm_p) if osm_p else None,
        podes_desa_gdf=gpd.read_parquet(podes_p) if podes_p else None,
        project_parcels_gdf=parcels_gdf,
        matched_plots_gdf=matched_plots_gdf,
        jrc_tmf_path=jrc_p,
        hansen_path=hansen_p,
        si_change_path=si_change_p,
        sentinel1_path=s1_p,
        topography_path=topo_p,
        canopy_height_path=ch_p,
        worldpop_path=wp_p,
    )

    # 2. Aggregate Modules 01-04 reports, uncertainty budget, weight sensitivity, & VVB sampling
    upstream_summary = pkg.aggregate_upstream_reports(
        out_root, expected_project_id=project_id, repo_root=REPO_ROOT
    )
    uncertainty_budget = pkg.build_integrated_uncertainty_budget(upstream_summary["loaded_reports"])
    weight_sensitivity = pkg.evaluate_weight_ranking_sensitivity(
        grid_gdf, n_samples=n_vvb_samples, min_spacing_m=min_spacing_m
    )
    parcel_meta_df = (
        parcels_gdf.drop(columns=["geometry"], errors="ignore")
        if parcels_gdf is not None and not parcels_gdf.empty
        else None
    )
    samples_gdf, sampling_summary = pkg.design_vvb_targeted_sampling_plan(
        grid_gdf,
        n_samples=n_vvb_samples,
        min_spacing_m=min_spacing_m,
        parcel_meta_df=parcel_meta_df,
        random_seed=random_seed,
    )

    runtime_params = {
        "resolution_order": res_order,
        "cell_size_m": float(cell_size_m),
        "n_vvb_samples": int(n_vvb_samples),
        "min_spacing_m": float(min_spacing_m),
        "peat_edge_warn_m": peat_edge_warn_m,
        "random_seed": int(random_seed),
        "aoi_bbox_wgs84": bbox,
        "time_windows": cfg.get("time_windows", {}),
    }

    # Build preliminary provenance manifest for ST-05-PROVENANCE-INTEGRITY evaluation
    audit_manifest = pkg.build_provenance_audit_manifest(
        repo_root=REPO_ROOT,
        config_path=config_path,
        catalog=catalog,
        project_id=project_id,
        upstream_summary=upstream_summary,
        grid_meta=grid_meta,
        direct_inputs=direct_inputs,
        runtime_params=runtime_params,
    )

    # 3. Evaluate all 6 fail-closed Module 05 Red-Team Stress-Tests
    checks, flags = pkg.evaluate_module_05_stress_tests(
        upstream_summary=upstream_summary,
        grid_gdf=grid_gdf,
        uncertainty_budget=uncertainty_budget,
        weight_sensitivity=weight_sensitivity,
        audit_manifest=audit_manifest,
        sampling_summary=sampling_summary,
    )

    # 4. Assemble Claim + Stress-Test Envelope
    tier_counts = {str(k): int(v) for k, v in grid_gdf["vvb_priority_tier"].value_counts().items()}
    mineral = grid_gdf[grid_gdf["vvb_priority_tier"] != "EXCLUDED_PEAT"]
    contra_count = int(mineral["cross_domain_disagreement_flag"].sum())
    contra_pct = round(100.0 * contra_count / max(1, len(mineral)), 2)
    inherited_comp = upstream_summary["inherited_portfolio_compliance_level"]
    up_cnts = upstream_summary["check_counts"]
    p1_eff = sampling_summary["srs_comparison"].get("p1_capture_efficiency_vs_srs")

    claim_summary = (
        f"Multi-source EO x Climate x Socio triangulation completed across {grid_meta['total_cells']} canonical "
        f"{int(cell_size_m)} m cells ({len(mineral)} mineral-soil, {tier_counts.get('EXCLUDED_PEAT', 0)} peat-excluded): "
        f"inherited compliance='{inherited_comp}'; upstream rollup={up_cnts['fail']} CAR (FAIL) / {up_cnts['warn']} CL (WARN) "
        f"across {len(upstream_summary['loaded_modules'])}/4 modules; {contra_pct:.1f}% of mineral cells show true "
        f"cross-domain contradictions; VVB sampling plan targets {sampling_summary['selected_samples']} spaced plots "
        f"({p1_eff}x P1 capture vs SRS, {sampling_summary['peat_edge_auger_samples']} peat-edge auger plots)."
    )

    claim_metrics: dict[str, Any] = {
        "inherited_portfolio_compliance_level": inherited_comp,
        "upstream_modules_loaded": upstream_summary["loaded_modules"],
        "upstream_modules_missing": upstream_summary["missing_modules"],
        "upstream_check_counts": up_cnts,
        "triangulation_grid": {
            **grid_meta,
            "tier_counts": tier_counts,
            "mineral_cells": int(len(mineral)),
            "mineral_peat_edge_250m_cells": int(mineral["near_peat_edge_250m"].sum()),
            "mineral_contradiction_cells": contra_count,
            "mineral_contradiction_pct": contra_pct,
            "mineral_intra_eo_drift_pct": round(100.0 * float(mineral["intra_eo_sensor_disagree_flag"].sum()) / max(1, len(mineral)), 2),
            "mean_mineral_composite_risk": round(float(mineral["composite_risk_score"].mean()), 4)
            if len(mineral)
            else 0.0,
        },
        "integrated_uncertainty_budget": uncertainty_budget,
        "weight_ranking_sensitivity": weight_sensitivity,
        "vvb_sampling_summary": sampling_summary,
        "vvb_finding_register_counts": {
            "scope": "upstream_modules_01_04",
            "CAR": sum(1 for f in upstream_summary["vvb_finding_register"] if f["finding_type"] == "CAR"),
            "CL": sum(1 for f in upstream_summary["vvb_finding_register"] if f["finding_type"] == "CL"),
        },
    }

    assumptions = [
        "Native-resolution Modules 01-04 compute all Verra legal areas, Peatland Screening Gate exclusions, EO matching/Olofsson statistics, and tenure overlaps; the canonical 250 m (6.25 ha nominal UTM) grid in EPSG:32748 is strictly a non-accounting forensic triangulation & visualization grid.",
        "Portfolio compliance level inherits the most conservative upstream level (capped at forensic_signal whenever any upstream module is missing or uses screening/forensic proxies).",
        "VM0047 v1.1 Sec 8.5.1 Eq. 28 uncertainty (field-plot stock change only; area and performance-benchmark uncertainty are zero by rule; CR_t = 0 when the 90% CI half-width exceeds 100%) is not computable without field plots and is strictly separated from AFOLU NPRT (Procedure v5.0) buffer pool withholding and VMD0054 foregone-production leakage deductions.",
        "NOTE (Global & Census Proxy Layers): Grid variables meta_ch_m, gem15_ndsm_m, hansen_tc_pct, si_2023/2024, worldpop_2024, per-cell leakage_pressure_index, and BPS PODES 2024 village census attributes (podes_*) are uncalibrated screening_proxy/forensic_signal layers—NEVER issuance-ready carbon tonnes, official VMD0054 deductions, BPN land titles, or household FPIC proof.",
        "NOTE (Hypothetical Eq. 28 Rows): Rows tagged 'hypothetical_sensitivity_only' apply Eq. 28 to invented field-plot inputs (listed in each row) to show what precision plots would need; they are not results.",
        "NOTE (Sampling Inference Scope): Purposive P1/P2/peat-edge/control plots support forensic VVB verification (non-probabilistic); P3_ROUTINE plots carry only a nominal inclusion probability (n_needed / pool size) that ignores the 500 m spacing rejection, so true probabilities are unequal (zero near purposive plots); do not use it as a Horvitz-Thompson weight. The plan is a purposive targeting list with a small random add-on. Note Module 03's 461.3 ha 2024-2025 MODIS burn area lacks spatially explicit 2024-2025 burn polygons in the bundled archive and requires parcel-level VIIRS/imagery cross-check during field verification.",
    ]

    envelope = build_twin_track_envelope(
        module_id="05_triangulation_audit",
        project_id=project_id,
        compliance_level=inherited_comp,
        verra_clauses=[
            "VCS-v5-dMRV-Lineage",
            "VM0047-Uncertainty-Deduction",
            "NPRT-v5-Categories",
            "VMD0054-Leakage",
        ],
        claim_summary=claim_summary,
        claim_metrics=claim_metrics,
        assumptions=assumptions,
        stress_checks=checks,
        vvb_priority_flags=flags,
    )
    validate_against_schema(envelope, REPO_ROOT / "config" / "schemas" / "stress_test_schema.json")

    # 5. Write Module 05 outputs FIRST, then write audit_manifest.json LAST with tamper-evident output SHA-256 hashes!
    grid_path = out_dir / "triangulation_grid_250m.parquet"
    samples_pq_path = out_dir / "vvb_field_sampling_plan.parquet"
    samples_csv_path = out_dir / "vvb_field_sampling_plan.csv"
    register_path = out_dir / "vvb_finding_register.json"
    report_path = out_dir / "twin_track_report.json"

    grid_gdf.to_parquet(grid_path, compression="zstd", index=False)
    samples_gdf.to_parquet(samples_pq_path, compression="zstd", index=False)
    samples_gdf.drop(columns=["geometry"]).to_csv(samples_csv_path, index=False)

    register_path.write_text(
        json.dumps(
            {
                "project_id": project_id,
                "scope": "upstream_modules_01_04",
                "inherited_compliance_level": inherited_comp,
                "counts": claim_metrics["vvb_finding_register_counts"],
                "findings": upstream_summary["vvb_finding_register"],
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    report_path.write_text(
        json.dumps(envelope, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    output_artifacts = {
        key: {
            "path": pkg._rel_posix(p, REPO_ROOT, fallback_root=out_dir),
            "size_bytes": int(p.stat().st_size),
            "sha256": compute_sha256(p),
        }
        for key, p in [
            ("triangulation_grid_250m", grid_path),
            ("vvb_field_sampling_plan_parquet", samples_pq_path),
            ("vvb_field_sampling_plan_csv", samples_csv_path),
            ("vvb_finding_register", register_path),
            ("twin_track_report", report_path),
        ]
    }
    audit_manifest["output_artifacts"] = output_artifacts
    (out_dir / "audit_manifest.json").write_text(
        json.dumps(audit_manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    return envelope


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Module 05: Multi-Source Triangulation, Uncertainty Budget & VVB Audit Package."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config" / "project_template.yaml",
        help="Path to project configuration YAML.",
    )
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=None,
        help="Root directory containing Modules 01-04 outputs (defaults to config outputs_dir).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to outputs/05_triangulation_audit).",
    )
    parser.add_argument("--cell-size-m", type=float, default=250.0)
    parser.add_argument("--n-vvb-samples", type=int, default=30)
    parser.add_argument("--min-spacing-m", type=float, default=500.0)
    args = parser.parse_args(argv)

    envelope = run_module_05(
        args.config,
        outputs_root=args.outputs_root,
        output_dir=args.output_dir,
        cell_size_m=args.cell_size_m,
        n_vvb_samples=args.n_vvb_samples,
        min_spacing_m=args.min_spacing_m,
    )
    print(json.dumps(envelope, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
