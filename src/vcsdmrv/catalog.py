"""Declarative dataset catalog resolver (`bundled_first -> local_env -> cloud_fallback`).

Resolves clipped pilot AOI layers from tracked `data/` first so published tutorials and
Quarto notebooks run 100% offline with zero `.env` configuration. Optional maintainer
workflows can fall back to `.env`-configured local archives or cloud STAC/GEE endpoints.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

DEFAULT_RESOLUTION_ORDER: tuple[str, ...] = ("bundled", "local_env", "cloud")
RESTRICTED_LICENSE_MARKERS: tuple[str, ...] = ("BY-NC", "NON-COMMERCIAL", "NONCOMMERCIAL", "WDPA")
MANIFEST_IGNORED_NAMES: frozenset[str] = frozenset({"readme.md", "manifest.json", "licenses.md"})
MANIFEST_IGNORED_DIRS: frozenset[str] = frozenset({"raw", "staging", "aois"})


@dataclass(frozen=True)
class ResolvedDataset:
    """Resolved dataset location and provenance metadata."""

    dataset_id: str
    source_mode: str  # "bundled" | "local_env" | "cloud"
    uri: str
    format: str
    license: str
    compliance_level: str
    metadata: dict[str, Any]


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 checksum for a local file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(manifest_path: Path, repo_root: Path) -> list[str]:
    """Bidirectionally verify `data/manifest.json` against tracked files in `data/`.

    Checks:
    1. Every manifest entry stays within `data/` (no path traversal), exists, matches SHA-256,
       and carries an open redistribution license (blocks BY-NC / raw WDPA in tracked `data/`).
    2. No unregistered files were silently dropped into tracked `data/` (ignoring `README.md`, `LICENSES.md`,
       `manifest.json`, dotfiles like `.gitkeep`, and git-ignored `data/raw/` / `data/staging/`).
    3. Total staged size obeys `size_budget_mb`.
    """
    repo_root = Path(repo_root).resolve()
    data_dir = manifest_path.resolve().parent
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []

    registered_paths: set[str] = set()
    total_bytes = 0

    for entry in payload.get("files", []):
        rel_path = str(entry["path"])
        expected_sha = str(entry["sha256"])
        license_text = str(entry.get("license", "")).upper()

        target = (repo_root / rel_path).resolve()
        try:
            rel_inside_data = target.relative_to(data_dir)
        except ValueError:
            errors.append(f"Manifest path escapes data/ directory: {rel_path}")
            continue

        if any(part.lower() in MANIFEST_IGNORED_DIRS for part in rel_inside_data.parts):
            errors.append(
                f"Manifest path points into an ignored/isolated subdirectory ({rel_inside_data.as_posix()}): {rel_path}"
            )
            continue

        registered_paths.add(target.relative_to(repo_root).as_posix())

        for marker in RESTRICTED_LICENSE_MARKERS:
            if marker in license_text:
                errors.append(
                    f"Restricted license marker '{marker}' disallowed in tracked data/: {rel_path}"
                )

        if not target.exists():
            errors.append(f"Missing bundled file: {rel_path}")
            continue

        total_bytes += target.stat().st_size
        actual_sha = compute_sha256(target)
        if actual_sha.lower() != expected_sha.lower():
            errors.append(
                f"Checksum mismatch for {rel_path}: expected {expected_sha}, got {actual_sha}"
            )

    # Bidirectional check: flag unregistered files sitting in tracked `data/`
    if data_dir.exists():
        for file_path in sorted(data_dir.rglob("*")):
            if not file_path.is_file():
                continue
            rel_to_data = file_path.relative_to(data_dir)
            if any(part.lower() in MANIFEST_IGNORED_DIRS for part in rel_to_data.parts):
                continue
            if file_path.name.lower() in MANIFEST_IGNORED_NAMES or file_path.name.startswith("."):
                continue
            rel_posix = file_path.resolve().relative_to(repo_root).as_posix()
            if rel_posix not in registered_paths:
                errors.append(f"Unregistered file found in tracked data/: {rel_posix}")

    size_budget_mb = float(payload.get("size_budget_mb", 35.0))
    total_mb = total_bytes / (1024 * 1024)
    if total_mb > size_budget_mb:
        errors.append(
            f"Bundled data/ size ({total_mb:.2f} MB) exceeds manifest size_budget_mb ({size_budget_mb:.2f} MB)"
        )

    return errors


class DataCatalog:
    """Loads `config/catalog.yaml` and resolves datasets without hardcoded local paths."""

    def __init__(
        self,
        catalog_path: Path,
        repo_root: Path | None = None,
        load_env_file: bool = True,
    ) -> None:
        self.catalog_path = Path(catalog_path).resolve()
        if repo_root is not None:
            self.repo_root = Path(repo_root).resolve()
        else:
            parent = self.catalog_path.parent
            self.repo_root = parent.parent.parent if parent.name == "catalogs" else parent.parent
        if load_env_file:
            env_file = self.repo_root / ".env"
            if env_file.exists():
                load_dotenv(env_file, override=False)

        raw = yaml.safe_load(self.catalog_path.read_text(encoding="utf-8")) or {}
        self.catalog_version: str = str(raw.get("catalog_version", "unknown"))
        self.aoi_id: str = str(raw.get("aoi_id", "unknown"))
        self._datasets: dict[str, dict[str, Any]] = dict(raw.get("datasets", {}))

    @property
    def dataset_ids(self) -> list[str]:
        """Return sorted dataset identifiers defined in the catalog."""
        return sorted(self._datasets.keys())

    def get_entry(self, dataset_id: str) -> dict[str, Any]:
        """Return raw metadata entry for `dataset_id`."""
        if dataset_id not in self._datasets:
            known = ", ".join(self.dataset_ids)
            raise KeyError(f"Unknown dataset_id '{dataset_id}'. Available: {known}")
        return dict(self._datasets[dataset_id])

    def resolve(
        self,
        dataset_id: str,
        resolution_order: tuple[str, ...] | list[str] = DEFAULT_RESOLUTION_ORDER,
        env: dict[str, str] | None = None,
    ) -> ResolvedDataset:
        """Resolve a dataset following `resolution_order`.

        Supported modes:
        - ``bundled``: Checks `<repo_root>/<bundled_path>` on disk.
        - ``local_env``: Checks directory specified in `local_env_var` env variable.
        - ``cloud``: Returns `cloud_fallback` STAC/GEE identifier.
        """
        entry = self.get_entry(dataset_id)
        env_map = os.environ if env is None else env

        for mode in resolution_order:
            if mode == "bundled":
                rel = entry.get("bundled_path")
                if rel:
                    candidate = (self.repo_root / rel).resolve()
                    if candidate.exists():
                        return self._build_result(dataset_id, "bundled", str(candidate), entry)
            elif mode == "local_env":
                env_var = entry.get("local_env_var")
                raw_val = (env_map.get(env_var) or "").strip() if env_var else ""
                if raw_val:
                    local_dir = Path(raw_val).expanduser()
                    if local_dir.exists():
                        return self._build_result(dataset_id, "local_env", str(local_dir), entry)
            elif mode == "cloud":
                cloud_uri = entry.get("cloud_fallback")
                if cloud_uri:
                    return self._build_result(dataset_id, "cloud", str(cloud_uri), entry)
            else:
                raise ValueError(
                    f"Unsupported resolution mode '{mode}'. "
                    f"Expected one of {DEFAULT_RESOLUTION_ORDER}."
                )

        raise FileNotFoundError(
            f"Could not resolve dataset '{dataset_id}' using order {list(resolution_order)}. "
            f"Expected bundled file '{entry.get('bundled_path')}', env var "
            f"'{entry.get('local_env_var')}', or cloud_fallback."
        )

    @staticmethod
    def _build_result(
        dataset_id: str,
        source_mode: str,
        uri: str,
        entry: dict[str, Any],
    ) -> ResolvedDataset:
        return ResolvedDataset(
            dataset_id=dataset_id,
            source_mode=source_mode,
            uri=uri,
            format=str(entry.get("format", "unknown")),
            license=str(entry.get("license", "unspecified")),
            compliance_level=str(entry.get("compliance_level", "screening_proxy")),
            metadata=entry,
        )
