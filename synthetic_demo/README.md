# Synthetic demonstration data (`synthetic_demo`)

Everything in this folder is **synthetic**. It is kept outside `data/` on purpose: `data/` holds only real,
checksummed source extracts (`data/manifest.json`), and its verifier rejects any file not registered there.

| File | What is real | What is synthetic |
|---|---|---|
| `jambi_vm0047_field_plots_synthetic.csv` | Plot locations are Module 02's 40 demo project plots (a seeded random sample of mineral-soil cells). Map columns `map_agb_*` and `map_sd_*` are ESA CCI Biomass v7.0 values read from `data/eo/esa_cci_biomass_v7.tif`. | The plot "measurements" (`plot_agb_*`, `stock_*`): map AGB + z x map SD, one seeded z per plot (seed 20240101). |
| `jambi_vm0047_field_plots_synthetic.json` | - | Generation metadata (seed, draw rule, carbon fraction, sources). |

Built by `scripts/build_synthetic_field_plots.py`; used only by `config/projects/jambi_vm0047_synthetic_demo.yaml`,
whose outputs go to `outputs/synthetic_demo/`. These values show that the VM0047 v1.1 Eq. (28) step runs once
plot data exist. They are not field measurements and must never be reported as the project's uncertainty.
No FPIC record, household survey, or Verra-issued product is ever synthesized in this repository.
