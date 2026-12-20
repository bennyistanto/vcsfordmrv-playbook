"""Export the VM0047 area-based geolocation file (KMZ) for a project config, from Module 01 and 02 outputs.

Follows Verra's Geolocation File Requirements v5.0 (see `src/vcsdmrv/geolocation_kml.py`), with the folder
set its Box 2 example gives for VM0047 area-based projects:

- `[ProjectID]_project_area`: the parcels Module 01 found eligible (instances `_I#`);
- `[ProjectID]_projectplots`, `[ProjectID]_controlplots`: the Module 02 project plots and the controls
  actually matched to them, each written as the 30 m sampling pixel it was read from;
- `[ProjectID]_donorpool`: every donor-pool candidate pixel after the Table A1 filters.

Usage:
    python scripts/export_geolocation_kml.py --config config/projects/jambi_vm0047.yaml

The pilot's project ID is the config's `project.id`, not a Verra registry ID, and the plots are the
auto-generated demo plots unless real plots were supplied to Module 02. Both are written into the file's
description so the KMZ cannot be mistaken for a submission.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import date
from pathlib import Path

import geopandas as gpd
import pandas as pd
import yaml
from shapely.geometry import box

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vcsdmrv.geolocation_kml import GeodataFolder, build_geolocation_kml, kml_document_name, write_kmz  # noqa: E402


def _pixel_squares(points: gpd.GeoDataFrame, metric_crs: str, side_m: float) -> gpd.GeoDataFrame:
    """Square footprints of side `side_m`, centred on each plot point (the sampling pixel)."""
    pm = points.to_crs(metric_crs)
    h = side_m / 2.0
    geoms = [box(p.x - h, p.y - h, p.x + h, p.y + h) for p in pm.geometry]
    return gpd.GeoDataFrame(pm.drop(columns="geometry"), geometry=geoms, crs=metric_crs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--plot-side-m", type=float, default=30.0, help="Plot footprint side (Module 02 samples the 30 m HLS grid).")
    ap.add_argument("--on", type=str, default=None, help="Document date YYYY-MM-DD (default today).")
    ap.add_argument("--docs-copy", action="store_true", help="Also copy the KMZ to docs/data/geolocation/.")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    project_id = cfg["project"]["id"]
    aoi = cfg["aoi"]
    out_root = REPO_ROOT / cfg["data_mode"]["outputs_dir"]
    on = date.fromisoformat(args.on) if args.on else date.today()
    start = date.fromisoformat(str(cfg["project"].get("project_start_date") or cfg.get("project_start_date") or "2024-01-01"))

    parcels = gpd.read_parquet(out_root / "01_boundaries_eligibility" / "validated_boundaries.parquet")
    instances = parcels[parcels["eligible_mineral_arr"].astype(bool)].copy()
    if instances.empty:
        raise SystemExit("Module 01 found no eligible parcels; nothing to export.")

    m02 = out_root / "02_eo_biophysical"
    locs = gpd.read_parquet(m02 / "plot_locations.parquet")
    matched = pd.read_parquet(m02 / "matched_plots_diagnostics.parquet")
    matched_ids = sorted({c for s in matched["matched_control_ids"] for c in str(s).split(",") if c})
    metric = aoi["local_metric_crs"]
    proj = _pixel_squares(locs[locs["group"] == "project"], metric, args.plot_side_m)
    ctrl = _pixel_squares(locs[(locs["group"] == "control") & locs["plot_id"].isin(matched_ids)], metric, args.plot_side_m)
    donor = _pixel_squares(locs[locs["group"] == "control"], metric, args.plot_side_m)
    source = str(locs["plots_source"].iloc[0]) if "plots_source" in locs.columns and len(locs) else "unknown"

    desc = (
        f"Playbook demonstration, not a Verra submission. Project ID {project_id} is the pilot config ID, not a "
        f"registry ID. Plots: {source} (Module 02), written as {args.plot_side_m:g} m sampling pixels. "
        "Built to Verra Geolocation File Requirements v5.0 (9 June 2026) by scripts/export_geolocation_kml.py."
    )
    kml = build_geolocation_kml(
        project_id,
        instances,
        project_activity=str(cfg["project"].get("activity", "Afforestation, reforestation and revegetation (VM0047 area-based)")),
        implementation_date=start,
        geodata=[
            GeodataFolder("projectplots", "ProjectPlotID", proj, ["plot_id"]),
            GeodataFolder("donorpool", "DonorPoolID", donor, ["plot_id"]),
            GeodataFolder("controlplots", "ControlPlotID", ctrl, ["plot_id"]),
        ],
        equal_area_crs=aoi["equal_area_crs"],
        metric_crs=metric,
        on=on,
        description=desc,
    )
    out = write_kmz(kml, out_root / "geolocation" / f"{kml_document_name(project_id, on)}.kmz")
    size_mb = out.stat().st_size / 1e6
    print(f"{out.relative_to(REPO_ROOT)}: {len(instances)} instances, {len(proj)} project plots, "
          f"{len(ctrl)} matched control plots, {len(donor)} donor-pool pixels, {size_mb:.2f} MB")
    if size_mb > 10:
        print("WARNING: above the 10 MB size recommended in Sect. 3.4.1(1)")
    if args.docs_copy:
        dest = REPO_ROOT / "docs" / "data" / "geolocation"
        dest.mkdir(parents=True, exist_ok=True)
        for old in dest.glob(f"{project_id}_KML_*.kmz"):
            old.unlink()
        shutil.copy2(out, dest / out.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
