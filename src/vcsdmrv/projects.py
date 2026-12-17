"""Multi-AOI project configuration loader and registry helpers.

Enables running the country-agnostic Verra VCS v5 dMRV core across multiple
declarative project configs (`config/project_template.yaml`, `config/projects/*.yaml`),
each with its own AOI bounding box, metric CRS, dataset catalog, bundled `data/`
directory, and `manifest.json`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from vcsdmrv.catalog import DataCatalog, verify_manifest


@dataclass(frozen=True)
class ProjectContext:
    """Resolved paths and core metadata for a single configured dMRV project/AOI."""

    config_path: Path
    repo_root: Path
    project_id: str
    project_name: str
    methodology_anchor: str
    aoi_id: str
    bbox_wgs84: tuple[float, float, float, float]
    submission_crs: str
    equal_area_crs: str
    local_metric_crs: str
    catalog_path: Path
    data_dir: Path
    outputs_dir: Path
    manifest_path: Path
    raw_config: dict[str, Any]

    def load_catalog(self, load_env_file: bool = True) -> DataCatalog:
        """Instantiate the project's `DataCatalog`."""
        return DataCatalog(self.catalog_path, repo_root=self.repo_root, load_env_file=load_env_file)

    def verify_data_manifest(self) -> list[str]:
        """Bidirectionally verify this project's `manifest.json` against its `data_dir`."""
        if not self.manifest_path.exists():
            return [f"Missing project manifest: {self.manifest_path}"]
        return verify_manifest(self.manifest_path, self.repo_root)


def load_project_context(config_path: Path, repo_root: Path | None = None) -> ProjectContext:
    """Load and validate a project YAML into a resolved `ProjectContext`."""
    cfg_path = Path(config_path).resolve()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if repo_root is None:
        # Handle both `config/project_template.yaml` and `config/projects/<name>.yaml`
        parent = cfg_path.parent
        resolved_root = parent.parent.parent if parent.name == "projects" else parent.parent
    else:
        resolved_root = Path(repo_root).resolve()

    proj = raw["project"]
    aoi = raw["aoi"]
    data_mode = raw["data_mode"]

    bbox_raw = aoi["bbox_wgs84"]
    if len(bbox_raw) != 4:
        raise ValueError(f"Expected 4 coordinates in aoi.bbox_wgs84, got {bbox_raw!r}")

    data_dir = (resolved_root / data_mode["data_dir"]).resolve()
    outputs_dir = (resolved_root / data_mode["outputs_dir"]).resolve()
    catalog_path = (resolved_root / data_mode["catalog_path"]).resolve()

    return ProjectContext(
        config_path=cfg_path,
        repo_root=resolved_root,
        project_id=str(proj["id"]),
        project_name=str(proj["name"]),
        methodology_anchor=str(proj["methodology"]["anchor"]),
        aoi_id=str(aoi["name"]),
        bbox_wgs84=(float(bbox_raw[0]), float(bbox_raw[1]), float(bbox_raw[2]), float(bbox_raw[3])),
        submission_crs=str(aoi.get("submission_crs", "EPSG:4326")),
        equal_area_crs=str(aoi.get("equal_area_crs", "EPSG:6933")),
        local_metric_crs=str(aoi["local_metric_crs"]),
        catalog_path=catalog_path,
        data_dir=data_dir,
        outputs_dir=outputs_dir,
        manifest_path=data_dir / "manifest.json",
        raw_config=raw,
    )


def discover_project_configs(repo_root: Path) -> list[Path]:
    """Return sorted project YAML configs under `config/projects/` (or `config/project_template.yaml`)."""
    root = Path(repo_root).resolve()
    projects_dir = root / "config" / "projects"
    found: list[Path] = []
    if projects_dir.exists():
        found.extend(sorted(projects_dir.glob("*.yaml")))
    template = root / "config" / "project_template.yaml"
    if not found and template.exists():
        found.append(template)
    return found
