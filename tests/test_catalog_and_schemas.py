"""Unit tests for Phase 1 foundation: catalog resolver, bidirectional manifest checks, schemas, and hygiene."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import ValidationError

from vcsdmrv.catalog import DataCatalog, compute_sha256, verify_manifest
from vcsdmrv.schemas import build_twin_track_envelope, validate_against_schema

REPO_ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = REPO_ROOT / "config" / "catalog.yaml"


def test_catalog_loads_all_expected_v1_datasets() -> None:
    catalog = DataCatalog(CATALOG_PATH, repo_root=REPO_ROOT, load_env_file=False)
    expected = {
        "admin_boundaries",
        "peatland_prims_brgm",
        "peatland_klhk_khg",
        "hls_optical_merged",
        "sentinel1_sar_rtc",
        "jrc_tmf",
        "klhk_landcover_2024",
        "hansen_gfc_comparison",
        "canopy_height_proxy",
        "topography_gem15_copdem",
        "climate_historical_fire",
        "climate_cmip6_cckp",
        "socio_safeguards_layers",
        "klhk_kawasan_hutan_2025",
        "worldpop_population_2024",
        "osm_accessibility_network",
        "bps_podes_2024_desa",
    }
    assert expected.issubset(set(catalog.dataset_ids))
    assert catalog.aoi_id == "muaro_jambi_batanghari_londerang_edge"


def test_catalog_resolves_bundled_first_then_local_then_cloud(tmp_path: Path) -> None:
    bundled_file = tmp_path / "data" / "peatland" / "peatland_prims_brgm.parquet"
    bundled_file.parent.mkdir(parents=True, exist_ok=True)
    bundled_file.write_bytes(b"synthetic-geoparquet")

    local_override_dir = tmp_path / "external_peat"
    local_override_dir.mkdir(parents=True, exist_ok=True)

    catalog = DataCatalog(CATALOG_PATH, repo_root=tmp_path, load_env_file=False)

    # 1. Bundled wins by default when file exists in repo `data/`
    res_bundled = catalog.resolve(
        "peatland_prims_brgm",
        env={"VCS_LOCAL_PEAT_DIR": str(local_override_dir)},
    )
    assert res_bundled.source_mode == "bundled"
    assert Path(res_bundled.uri) == bundled_file.resolve()

    # 2. Removing bundled file falls back to `local_env`
    bundled_file.unlink()
    res_local = catalog.resolve(
        "peatland_prims_brgm",
        env={"VCS_LOCAL_PEAT_DIR": str(local_override_dir)},
    )
    assert res_local.source_mode == "local_env"
    assert Path(res_local.uri) == local_override_dir

    # 3. Without bundled file or env var (or whitespace env var), falls back to `cloud`
    res_cloud = catalog.resolve("peatland_prims_brgm", env={"VCS_LOCAL_PEAT_DIR": "   "})
    assert res_cloud.source_mode == "cloud"
    assert res_cloud.uri.startswith("https://")


def test_verify_manifest_bidirectional_tamper_unregistered_and_license_checks(tmp_path: Path) -> None:
    sample = tmp_path / "data" / "climate" / "sample.parquet"
    sample.parent.mkdir(parents=True, exist_ok=True)
    sample.write_bytes(b"climate-bytes-v1")
    sha = compute_sha256(sample)

    manifest = tmp_path / "data" / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "size_budget_mb": 35.0,
                "files": [
                    {
                        "path": "data/climate/sample.parquet",
                        "sha256": sha,
                        "license": "CC BY 4.0",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert verify_manifest(manifest, tmp_path) == []

    # 0. Documentation files (README.md, LICENSES.md) are not data and need no manifest entry
    (tmp_path / "data" / "LICENSES.md").write_text("# licences", encoding="utf-8")
    (tmp_path / "data" / "README.md").write_text("# data", encoding="utf-8")
    assert verify_manifest(manifest, tmp_path) == []

    # 1. Unregistered file in tracked data/ must fail bidirectional verification
    rogue = tmp_path / "data" / "climate" / "rogue.parquet"
    rogue.write_bytes(b"rogue")
    errors = verify_manifest(manifest, tmp_path)
    assert any("Unregistered file" in e for e in errors)
    rogue.unlink()

    # 2. Mutated file triggers SHA-256 mismatch
    sample.write_bytes(b"climate-bytes-tampered")
    errors = verify_manifest(manifest, tmp_path)
    assert any("Checksum mismatch" in e for e in errors)

    # 3. Restricted BY-NC / WDPA license rejected in tracked open data/
    manifest.write_text(
        json.dumps(
            {
                "size_budget_mb": 35.0,
                "files": [
                    {
                        "path": "data/climate/sample.parquet",
                        "sha256": compute_sha256(sample),
                        "license": "CC BY-NC-SA 4.0",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    errors = verify_manifest(manifest, tmp_path)
    assert any("Restricted license marker" in e for e in errors)


def test_twin_track_envelope_builds_and_validates() -> None:
    envelope = build_twin_track_envelope(
        module_id="01_boundaries_eligibility",
        project_id="IDN-JAMBI-ARR-PILOT-01",
        compliance_level="audit_ready",
        verra_clauses=["VCS-v5-GeoReq-CRS", "VCS-v5-GeoReq-Topology"],
        claim_summary="Validated mineral-soil upland parcels; excluded 1 peat-overlapping parcel.",
        claim_metrics={"eligible_area_ha": 1245.5, "excluded_peat_ha": 182.0},
        assumptions=["Peatland screening used PRIMS BRGM + KLHK KHG."],
        stress_checks=[
            {
                "check_id": "ST-01-PEAT-EDGE",
                "attack_vector": "Peatland proximity edge effect within 250 m buffer",
                "status": "WARN",
                "observed_value": 180.0,
                "threshold": 250.0,
                "interpretation": "Parcel P-03 lies 180 m from KHG peat edge; flag for VVB review.",
            }
        ],
        vvb_priority_flags=["Inspect Parcel P-03 soil auger verification near peat edge."],
    )
    assert envelope["stress_test"]["overall_status"] == "WARN"


def test_boundary_and_socio_schemas_reject_invalid_payloads() -> None:
    valid_boundary = {
        "project_id": "IDN-JAMBI-ARR-PILOT-01",
        "submission_crs": "EPSG:4326",
        "equal_area_crs": "EPSG:6933",
        "compliance_level": "audit_ready",
        "verra_clauses": ["VCS-v5-GeoReq-CRS"],
        "topology_validation": {
            "all_valid": True,
            "self_intersections_count": 0,
            "overlap_count": 0,
            "sliver_count": 0,
            "total_area_ha": 1200.0,
        },
        "peatland_screening_gate": {
            "sources_checked": ["PRIMS_BRGM", "KLHK_KHG"],
            "peat_overlap_detected": True,
            "peat_overlap_area_ha": 150.0,
            "peat_overlap_pct": 12.5,
            "excluded_parcel_ids": ["P-PEAT-01"],
        },
        "parcels": [
            {
                "parcel_id": "P-MIN-01",
                "role": "project_area",
                "area_ha": 1050.0,
                "eligible_mineral_arr": True,
                "exclusion_reason": None,
            }
        ],
    }
    validate_against_schema(valid_boundary, "boundary_schema.json")

    bad_boundary = dict(valid_boundary, submission_crs="EPSG:32748")
    with pytest.raises(ValidationError):
        validate_against_schema(bad_boundary, "boundary_schema.json")

    valid_socio = {
        "adapter_name": "global_fallback_v1",
        "country_iso3": "IDN",
        "data_tier": "global_fallback",
        "crs": "EPSG:4326",
        "coverage_gaps": ["Missing KLHK Kawasan Hutan; using OSM/WorldPop/RWI open fallback."],
        "records": [
            {
                "unit_id": "P-MIN-01",
                "unit_level": "parcel",
                "dist_to_road_m": 850.0,
                "dist_to_river_or_canal_m": 1200.0,
                "population_density_km2": 42.5,
                "relative_wealth_index": -0.15,
                "protected_area_overlap_pct": 0.0,
                "concession_overlap_pct": None,
                "forest_estate_class": None,
                "tenure_conflict_flag": "unverified_global_fallback",
                "leakage_pressure_index": 0.38,
            }
        ],
    }
    validate_against_schema(valid_socio, "socio_adapter_schema.json")


def test_no_hardcoded_machine_paths_across_repo_code_configs_and_docs() -> None:
    forbidden_tokens = ("C:\\Users\\", "E:\\temp", "GEE_PROJECT_ID=")
    text_suffixes = {".py", ".yaml", ".yml", ".json", ".toml", ".md", ".qmd"}
    scan_dirs = [
        REPO_ROOT / "config",
        REPO_ROOT / "src",
        REPO_ROOT / "adapters",
        REPO_ROOT / "scripts",
        REPO_ROOT / "modules",
        REPO_ROOT / "docs",
        REPO_ROOT / "data",
    ]
    for folder in scan_dirs:
        if not folder.exists():
            continue
        for file_path in folder.rglob("*"):
            if (
                file_path.is_file()
                and "__pycache__" not in file_path.parts
                and "_site" not in file_path.parts
                and ".quarto" not in file_path.parts
                and file_path.suffix.lower() in text_suffixes
            ):
                text = file_path.read_text(encoding="utf-8", errors="ignore")
                for token in forbidden_tokens:
                    assert token not in text, f"Forbidden hardcoded token '{token}' in {file_path}"


def test_every_aoi_pins_one_sentinel1_orbit_and_rasters_match() -> None:
    """DP-11: each AOI stages Sentinel-1 from one pass and relative orbit; bundled rasters carry it."""
    import rasterio
    import yaml

    cfg_files = [REPO_ROOT / "config" / "project_template.yaml", *sorted((REPO_ROOT / "config" / "projects").glob("*.yaml"))]
    by_data_dir: dict[str, tuple[str, int]] = {}
    for f in cfg_files:
        cfg = yaml.safe_load(f.read_text(encoding="utf-8"))
        orb = cfg["aoi"].get("s1_orbit")
        assert orb, f"{f.name}: aoi.s1_orbit missing"
        key = (str(orb["pass"]).upper(), int(orb["relative_orbit"]))
        assert key[0] in {"ASCENDING", "DESCENDING"}
        data_dir = cfg["data_mode"]["data_dir"]
        assert by_data_dir.setdefault(data_dir, key) == key, f"{f.name}: orbit differs from another config on {data_dir}"
    for data_dir, (pss, rel) in by_data_dir.items():
        tif = REPO_ROOT / data_dir / "eo" / "sentinel1_rtc_composites.tif"
        if tif.exists():
            with rasterio.open(tif) as src:
                tags = src.tags()
            assert tags.get("s1_orbit_pass") == pss and tags.get("s1_relative_orbit") == str(rel), tif
