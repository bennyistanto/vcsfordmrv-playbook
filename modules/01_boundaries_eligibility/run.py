"""CLI entrypoint for Module 01: Boundaries, Peatland Screening Gate & VM0047 Eligibility."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import geopandas as gpd
import yaml

from vcsdmrv.catalog import DataCatalog


def _load_validator():
    mod_path = Path(__file__).resolve().parent / "validator.py"
    spec = importlib.util.spec_from_file_location("m01_validator", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _read_vector(path: Path) -> gpd.GeoDataFrame:
    if path.suffix.lower() in (".parquet", ".geoparquet"):
        return gpd.read_parquet(path)
    return gpd.read_file(path)


def _resolve_local_file(
    catalog: DataCatalog,
    dataset_id: str,
    resolution_order: list[str],
) -> Path | None:
    """Resolve a dataset path when available on local disk (`bundled` mode)."""
    local_modes = [m for m in resolution_order if m == "bundled"]
    if not local_modes:
        return None
    try:
        resolved = catalog.resolve(dataset_id, resolution_order=local_modes)
        return Path(resolved.uri)
    except FileNotFoundError:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Module 01: VCS v5 Boundary Validation & Peatland Screening Gate."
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
        default=REPO_ROOT / "config" / "parcels" / "jambi_arr_pilot_parcels.geojson",
        help="Path to candidate project/control parcels (GeoParquet or GeoJSON). Default: the four synthetic "
        "Jambi diagnostic parcels JAMBI-ARR-01..04 (config/parcels/).",
    )
    parser.add_argument(
        "--prims-peat",
        type=Path,
        default=None,
        help="Optional override path for PRIMS BRGM peatland vector.",
    )
    parser.add_argument(
        "--klhk-peat",
        type=Path,
        default=None,
        help="Optional override path for KLHK KHG peatland vector.",
    )
    parser.add_argument(
        "--global-peat-fallback",
        type=Path,
        default=None,
        help="Optional global peatland fallback vector (downgrades compliance_level to screening_proxy).",
    )
    parser.add_argument(
        "--jrc-tmf-raster",
        type=Path,
        default=None,
        help="Optional override path for JRC TMF AnnualChanges raster.",
    )
    parser.add_argument(
        "--hansen-raster",
        type=Path,
        default=None,
        help="Optional loss-adjusted Hansen GFC comparison raster for ST-01-FOREST-DEF-DRIFT.",
    )
    parser.add_argument(
        "--eligibility-rule",
        choices=["vm0047_v1_1_area_based", "conservative_non_forest"],
        default="vm0047_v1_1_area_based",
        help=(
            "vm0047_v1_1_area_based (default): exclude managed forest in prior 10 years (VM0047 v1.1 "
            "Sec 4.4.1(1)); conservative_non_forest: stricter playbook screen on any JRC TMF forest."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to outputs/01_boundaries_eligibility).",
    )
    args = parser.parse_args(argv)

    cfg: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    catalog = DataCatalog(REPO_ROOT / cfg["data_mode"]["catalog_path"], repo_root=REPO_ROOT)
    res_order = list(cfg["data_mode"].get("resolution_order", ["bundled"]))

    parcels = _read_vector(args.parcels)

    prims_path = args.prims_peat or _resolve_local_file(catalog, "peatland_prims_brgm", res_order)
    klhk_path = args.klhk_peat or _resolve_local_file(catalog, "peatland_klhk_khg", res_order)
    prims_gdf = _read_vector(prims_path) if prims_path else None
    klhk_gdf = _read_vector(klhk_path) if klhk_path else None
    global_peat_gdf = _read_vector(args.global_peat_fallback) if args.global_peat_fallback else None

    jrc_path = args.jrc_tmf_raster or _resolve_local_file(catalog, "jrc_tmf", res_order)
    hansen_path = args.hansen_raster or _resolve_local_file(
        catalog, "hansen_gfc_comparison", res_order
    )

    validator = _load_validator()

    # Managed-forest proxy: KLHK national land cover `Hutan Tanaman` (plantation forest for wood).
    managed_forest_gdf = None
    lc_path = _resolve_local_file(catalog, "klhk_landcover_2024", res_order)
    if lc_path:
        lc = _read_vector(lc_path)
        if "KELAS_PL" in lc.columns:
            managed_forest_gdf = lc[lc["KELAS_PL"].isin(validator.KLHK_MANAGED_FOREST_CLASSES)].copy()

    out_dir = args.output_dir or (
        REPO_ROOT / cfg["data_mode"]["outputs_dir"] / "01_boundaries_eligibility"
    )
    result = validator.run_module_01(
        parcels,
        project_id=cfg["project"]["id"],
        prims_brgm_gdf=prims_gdf,
        klhk_khg_gdf=klhk_gdf,
        global_peat_fallback_gdf=global_peat_gdf,
        jrc_tmf_raster_path=jrc_path,
        hansen_comparison_raster_path=hansen_path,
        equal_area_crs=cfg["aoi"]["equal_area_crs"],
        local_metric_crs=cfg["aoi"]["local_metric_crs"],
        submission_crs=cfg["aoi"]["submission_crs"],
        peat_edge_buffer_m=cfg["aoi"]["peatland_edge_warn_buffer_m"],
        output_dir=out_dir,
        managed_forest_gdf=managed_forest_gdf,
        eligibility_rule=args.eligibility_rule,
        soilgrids_raster_path=_resolve_local_file(catalog, "soilgrids_v2", res_order),
    )
    print(json.dumps(result["twin_track"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
