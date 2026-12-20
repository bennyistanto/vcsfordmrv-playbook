"""Build SYNTHETIC VM0047 permanent field plots for the Jambi demo (evidence class `synthetic_demo`).

What is real and what is not
----------------------------
- Real: plot LOCATIONS are Module 02's 40 project plots (a seeded simple random sample of mineral-soil
  cells in the pilot zone, themselves demo locations, `outputs/02_eo_biophysical/plot_locations.parquet`).
- Real: the map values sampled at each plot, ESA CCI Biomass v7.0 AGB and per-pixel SD (Mg/ha, 100 m),
  2023 and 2024, from `data/eo/esa_cci_biomass_v7.tif` (Santoro & Cartus 2026, doi:10.5285/6429d1aafe1e43b9b414e4a5a7f8b903).
- SYNTHETIC: the plot "measurements". Each plot gets one seeded standard-normal draw z, and its plot AGB at
  each epoch is map AGB + z x map SD (truncated at 0). Using the same z at both epochs assumes the plot's
  departure from the map is a persistent site effect (a re-measured permanent plot); a variant with an
  independent draw per epoch is reported as a sensitivity.

Nothing here was measured in the field. The output exists only to show that the VM0047 v1.1 Eq. (28)
uncertainty step runs end to end once plot data exist. It must never enter the Decision Brief headline
numbers or any claim about the project's real uncertainty.

Conversion: t CO2e/ha = AGB x 0.47 x 44/12 (carbon fraction 0.47, IPCC 2006 GL Vol. 4 Ch. 4 Table 4.3,
tropical and subtropical). Below-ground biomass is not included. Eq. (28) is a ratio of SE to mean change,
so its percentage does not depend on this constant factor.

Usage (after `python modules/02_eo_biophysical/run.py --config config/project_template.yaml`):
    python scripts/build_synthetic_field_plots.py
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

REPO_ROOT = Path(__file__).resolve().parents[1]

SEED = 20240101  # fixed before any draw was made; never tuned to the result
T0_YEAR, T_YEAR = 2023, 2024  # same interval as the SI benchmark: 2023 composite = t0, 2024 = t1
CARBON_FRACTION = 0.47  # IPCC 2006 GL Vol. 4 Ch. 4 Table 4.3 (tropical and subtropical)
CO2_PER_C = 44.0 / 12.0
EVIDENCE_CLASS = "synthetic_demo"


def sample_map(raster_path: Path, lons: np.ndarray, lats: np.ndarray) -> dict[str, np.ndarray]:
    """Nearest-pixel values of every band (by band description) at WGS84 points."""
    out: dict[str, np.ndarray] = {}
    with rasterio.open(raster_path) as src:
        if src.crs.to_epsg() != 4326:
            raise ValueError("ESA CCI clip is expected on its native EPSG:4326 grid.")
        rows, cols = rasterio.transform.rowcol(src.transform, lons, lats)
        rows, cols = np.asarray(rows), np.asarray(cols)
        if (rows < 0).any() or (cols < 0).any() or (rows >= src.height).any() or (cols >= src.width).any():
            raise ValueError("A plot falls outside the ESA CCI clip.")
        for i, name in enumerate(src.descriptions, start=1):
            out[name] = src.read(i)[rows, cols].astype(float)
    return out


def build(plot_locations: Path, biomass_path: Path, seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    locs = gpd.read_parquet(plot_locations)
    proj = locs[locs["group"] == "project"].to_crs(4326).sort_values("plot_id").reset_index(drop=True)
    lons, lats = proj.geometry.x.to_numpy(), proj.geometry.y.to_numpy()
    m = sample_map(biomass_path, lons, lats)

    rng = np.random.default_rng(seed)
    z = rng.standard_normal(len(proj))
    z_t_indep = rng.standard_normal(len(proj))  # sensitivity: independent error at t

    agb0, sd0 = m[f"AGB_{T0_YEAR}"], m[f"SD_{T0_YEAR}"]
    agb1, sd1 = m[f"AGB_{T_YEAR}"], m[f"SD_{T_YEAR}"]
    plot0 = np.clip(agb0 + z * sd0, 0.0, None)
    plot1 = np.clip(agb1 + z * sd1, 0.0, None)
    plot1_indep = np.clip(agb1 + z_t_indep * sd1, 0.0, None)
    to_co2 = CARBON_FRACTION * CO2_PER_C

    df = pd.DataFrame(
        {
            "plot_id": proj["plot_id"].to_numpy(),
            "evidence_class": EVIDENCE_CLASS,
            "lon": np.round(lons, 6),
            "lat": np.round(lats, 6),
            f"map_agb_{T0_YEAR}_mg_ha": agb0,
            f"map_sd_{T0_YEAR}_mg_ha": sd0,
            f"map_agb_{T_YEAR}_mg_ha": agb1,
            f"map_sd_{T_YEAR}_mg_ha": sd1,
            "z_seeded": np.round(z, 6),
            "plot_agb_t0_mg_ha": np.round(plot0, 3),
            "plot_agb_t_mg_ha": np.round(plot1, 3),
            "stock_t0_tco2e_ha": np.round(plot0 * to_co2, 3),
            "stock_t_tco2e_ha": np.round(plot1 * to_co2, 3),
            "stock_t_indep_tco2e_ha": np.round(plot1_indep * to_co2, 3),
        }
    )
    meta = {
        "evidence_class": EVIDENCE_CLASS,
        "warning": "SYNTHETIC values. Not field measurements. For demonstrating VM0047 Eq. (28) arithmetic only.",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator": "scripts/build_synthetic_field_plots.py",
        "seed": seed,
        "n_plots": int(len(df)),
        "t0_year": T0_YEAR,
        "t_year": T_YEAR,
        "locations": "Module 02 project plots (auto_generated_demo), outputs/02_eo_biophysical/plot_locations.parquet",
        "map_source": "ESA CCI Biomass v7.0, doi:10.5285/6429d1aafe1e43b9b414e4a5a7f8b903 (data/eo/esa_cci_biomass_v7.tif)",
        "draw_rule": "plot AGB = max(0, map AGB + z x map SD), one z per plot shared by both epochs",
        "sensitivity_rule": "stock_t_indep uses an independent z at t",
        "carbon_fraction": CARBON_FRACTION,
        "carbon_fraction_source": "IPCC 2006 GL Vol. 4 Ch. 4 Table 4.3",
        "pools": "above-ground woody biomass only (no roots, deadwood, litter or soil)",
        "map_mean_agb_mg_ha": {str(T0_YEAR): round(float(agb0.mean()), 3), str(T_YEAR): round(float(agb1.mean()), 3)},
        "map_mean_sd_mg_ha": {str(T0_YEAR): round(float(sd0.mean()), 3), str(T_YEAR): round(float(sd1.mean()), 3)},
        "plots_with_zero_map_agb": int(((agb0 == 0) | (agb1 == 0)).sum()),
    }
    return df, meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plot-locations", type=Path, default=REPO_ROOT / "outputs/02_eo_biophysical/plot_locations.parquet")
    ap.add_argument("--biomass", type=Path, default=REPO_ROOT / "data/eo/esa_cci_biomass_v7.tif")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "synthetic_demo/jambi_vm0047_field_plots_synthetic.csv")
    args = ap.parse_args(argv)

    df, meta = build(args.plot_locations, args.biomass)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
