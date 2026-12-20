<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/img/logo-full-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/img/logo-full-light.png" />
    <img alt="Verified Carbon Standard for Digital Monitoring, Reporting, and Verification" src="docs/assets/img/logo-full-light.png" width="320" />
  </picture>
</p>

# VCS for digital MRV

A casual-weekend open-source Python reference pipeline and interactive Quarto technical playbook for [**Verra**](https://verra.org/) Verified Carbon Standard (VCS) Version 5 digital Monitoring, Reporting, and Verification (dMRV).

- **Standards Covered (Modules 01–08):** 
  - Verra VCS Version 5.0 (issued 2025-12-16; most requirements effective 2027-07-01, v4.7 active until then)
  - VM0047 (Area-based ARR)
  - VMD0054 (Leakage)
  - AFOLU Non-Permanence Risk Tool (Procedure v5.0, issued 2025-12-16)
  - VM0007 (WRC Peatland Rewetting)
  - VM0048 v1.0 + VMD0055 v1.2 + VT0007 v1.0 (avoided unplanned deforestation; JNR v4.1 for nesting)
  - VM0033 v2.1 (Coastal Blue Carbon)
  - CCB Standards v3.1, and SD VISta v1.0
- **Four Pilot Landscapes (100% Offline Bundles):**
  1. **Jambi, Sumatra (`EPSG:32748`, Flagship Full Package Ch 01–08):** Muaro Jambi / Batanghari upland-to-peat corridor (`54,143 ha`, `33.69 MB`, `28` layers)
  2. **Central Kalimantan (`EPSG:32750`, Extension A):** Pulang Pisau Ex-Mega Rice Project Block C peat dome (`54,109 ha`, `22.60 MB`)
  3. **East Kalimantan (`EPSG:32650`, Extension B):** Berau FCPF REDD+ & nested `PBPH` corridor (`54,139 ha`, `29.50 MB`)
  4. **Kwale / Gazi Bay, Kenya (`EPSG:32737`, Extension C):** Mikoko Pamoja coastal mangrove corridor (`49,092 ha`, `17.72 MB`, 100% open global data)

---

## Statement

### Not an official Verra product

`vcsfordmrv-playbook` is an independent, casual-weekend open-source project. It is **not** developed, endorsed, verified, or supported by [Verra](https://verra.org/), any Validation and Verification Body (VVB), or any government agency. Verra program and methodology names (`VCS v5`, `VM0047`, `VMD0054`, `VM0007`, `JNR`, `VM0048`, `VMD0055`, `VT0007`, `VM0033`, `CCB`, `SD VISta`, `NPRT`) appear in this repository solely to document which published standards the reference workflows follow. Please direct all questions, bug reports, and pull requests to this repository's [issue tracker](https://github.com/bennyistanto/vcsfordmrv-playbook/issues), not to Verra.

### Experimental

This codebase and interactive playbook are **experimental**. All satellite indices, IPCC Tier-1 defaults, and national GIS overlays are explicitly labeled `screening_proxy` or `forensic_signal` and **cannot** replace calibrated field inventory plots, continuous dipwell water-table logs, `1 m` sediment cores, household `VMD0054` surveys, Free, Prior, and Informed Consent (`FPIC`), or accredited third-party VVB audits. Use the code at your own risk and validate every assumption against local ground truth.

---

## What Makes This Playbook Different

1. **Adversarial Twin-Track Architecture:** Every pipeline module (`01` through `08`) emits two paired, JSON-schema-validated artifacts:
   - **Claim Artifact:** Standard Verra-aligned metrics, layers, and tables explicitly tagged `audit_ready`, `screening_proxy`, or `forensic_signal`.
   - **VVB Red-Team Stress-Test (`59` check definitions across Modules 01 to 08; `73` checks executed across the Jambi flagship and Extensions A to C):** Counterfactual and sensitivity checks testing how the claim behaves under VVB scrutiny (forest-definition drift, control-plot donor pool (VM0047 Table A1, 100 km) and matching without replacement, El Nino replay, MAUP ecological fallacy, SBO-vs-KSE peat infrastructure confusion, nested `PBPH` allocation, coastal squeeze, and cross-domain triangulation).
2. **100% Offline Reproducibility (`data/`-First):** All four clipped AOI bundles ship in [`data/`](data/README.md) with isolated SHA-256 manifests (`data/manifest.json` and `data/aois/*/manifest.json`). Every module, `91` `pytest` tests, and every interactive web page runs offline with zero cloud credentials or `.env` setup.
3. **Interactive Zero-Compute Quarto Site (`docs/`):** Powered by Observable JS, Observable Plot, and `d3.zoom()` canvas+SVG maps over canonical `250 m` grids, alongside executable Python walkthroughs (`Notebooks 00–08`) frozen cleanly in `docs/_freeze/` so GitHub Actions deploys with zero Python or GDAL runtime.
4. **Country-Agnostic Core + Pluggable Adapters:** Core accounting modules consume standardized JSON/GeoParquet schemas; Indonesian national archives (`Kemenhut Kawasan Hutan 2025`, `KLHK LC 2024`, `PRIMS BRGM`, `BIG`, `BPS PODES 2024`) plug in via [`adapters/indonesia/`](adapters/indonesia/adapter.py), while East Africa runs cleanly in `GlobalFallback` mode.

---

## Pipeline Architecture (Modules 01–08)

| Module | Claim Artifact | VVB Red-Team Stress-Test |
| :--- | :--- | :--- |
| **[01 Boundaries & Eligibility](modules/01_boundaries_eligibility/run.py)** | VCS v5 `EPSG:4326` topology-validated polygons, `EPSG:6933` area math, PRIMS+KLHK Peatland Screening Gate, VM0047 v1.1 managed-forest screen (Sec 4.4.1(1)) with JRC TMF forest-history flags | Forest-definition sensitivity (JRC TMF vs. Hansen vs. KLHK), sliver/buffer edge check, `<=250 m` peatland auger buffer |
| **[02 EO Biophysical](modules/02_eo_biophysical/run.py)** | Merged HLS L30+S30 + linear-power S1 SAR Stocking Index, GEM-15 + COPDEM terrain (both EGM2008, no datum shift), Mahalanobis control matching, Olofsson (2014) estimators | 13 checks: Table A1 donor pool (100 km), matching without replacement, Table A2 SI covariates, SMD balance, parallel pre-project trends, donor perturbation, optical-vs-SAR divergence, saturation, monoculture (KLHK 2024 + Descals oil palm v1_2), performance benchmark, Olofsson validity, Eq. 28 uncertainty |
| **[03 Climate & Longevity Risk](modules/03_climate_risk/run.py)** | 26-yr ERA5-Land + CHIRPS v3 + MODIS `MCD64A1` (VIIRS `VNP64A1` cross-check) anomalies (`2000–2025`) + 40-yr World Bank CCKP CMIP6 projections for AFOLU NPRT | 7 checks: El Nino replay, SSP2-4.5 vs. SSP5-8.5 spread, MECE 4-way fire conservation, `4.94x` PRIMS-vs-MODIS smoke blindness, CCKP bias |
| **[04 Socio-Economic & Safeguards](modules/04_socioeconomic_safeguards/run.py)** | Indonesia adapter (`KLHK KH 2025`, concessions, `KLHK LC 2024`, `BPS PODES 2024`, area-weighted WorldPop, OSM) + VMD0054 & FPIC flags | 7 checks: Global-vs-Indonesia adapter blind-spot duel (`3/4` conflicts hidden), `2/5/10 km` frontier sensitivity, `61.4%` district MAUP attenuation |
| **[05 Triangulation & Audit Package](modules/05_triangulation_audit/run.py)** | Canonical `250 m` (`8,910`-cell) EO x Climate x Socio grid, three separated Verra ledgers, SHA-256 `audit_manifest.json` | 6 checks: orthogonalized conflict scoring, non-compensatory red-line gate (`0` leaks to `P3`), weight Jaccard stability, 30-plot VVB plan (18 plots in P1 cells by design) |
| **[06 Peatland Rewetting & CCB](modules/06_peatland_wrc_ccb/run.py)** | `VM0007 v1.8` (`VMD0042` / `VMD0046` v1.1) exact `EPSG:6933` `peat ∩ drained ∩ KSE` intersection, IPCC Tier-1 with Table 2.1 CI (Hooijer only inside its fitted domain), PP 57/2016 & CCB screening | 7 checks: `R1.1 SBO` borehole vs. `R1.2 KSE` block separation, no-dipwell WTD gate, `21.5 yr` fire payback (`10–33`), CMIP6 heat |
| **[07 Jurisdictional & Nested REDD+](modules/07_redd_jnr_vm0048/run.py)** | `VM0048 / VMD0055 v1.2 / VT0007` deforestation-only AD, VT0007 benchmark emulation vs. a logistic diagnostic, sum-conserving nesting | 6 checks: official VT0007 data required, benchmark vs. alternative (OOS AUC `0.662` Jambi / `0.522` Berau), baseline inflation, planned vs. unplanned, `SRN-PPI` (`Perpres 110/2025`), VMD0055 v1.2 leakage belt |
| **[08 Coastal Blue Carbon & SD VISta](modules/08_blue_carbon_vm0033/run.py)** | `VM0033 v2.1` restoration-only scope (`206 ha`, GMW v4.1.12 loss), allochthonous deduction, `18 ppt` salinity CH4 cliff, SLR squeeze, Gate-0 biome check on inland Jambi | 8 checks (Kenya runs 7, Jambi Gate 0 runs 2): Gate-0 VM0033 applicability, Gate-0 evidence limits, no-soil-cores/salinity gate, `-32.0%` brackish CH4 haircut, `42.2%` 2065 coastal squeeze, tidal aliasing, `GlobalFallback` KFS CFA & Kenya CMR 2024 Reg. 29 |

---

## Quickstart (Offline Against Bundled `data/`)

```bash
# 1. Activate your Python 3.11+ geospatial environment (e.g., conda activate climate)
pip install -e ".[dev]"

# 2. Run Jambi Core Pipeline (Modules 01 through 05)
python -m modules.01_boundaries_eligibility.run --config config/project_template.yaml
python -m modules.02_eo_biophysical.run --config config/project_template.yaml
python -m modules.03_climate_risk.run --config config/project_template.yaml
python -m modules.04_socioeconomic_safeguards.run --config config/project_template.yaml
python -m modules.05_triangulation_audit.run --config config/project_template.yaml

# 3. Run Same-AOI & Cross-AOI Modules (06 through 08)
python -m modules.06_peatland_wrc_ccb.run --config config/projects/jambi_wrc_ccb.yaml
python -m modules.06_peatland_wrc_ccb.run --config config/projects/kalteng_wrc_ccb.yaml
python -m modules.07_redd_jnr_vm0048.run --config config/projects/jambi_jnr_vm0048.yaml
python -m modules.07_redd_jnr_vm0048.run --config config/projects/kaltim_jnr_vm0048.yaml
python -m modules.08_blue_carbon_vm0033.run --config config/projects/jambi_vm0033_gate.yaml
python -m modules.08_blue_carbon_vm0033.run --config config/projects/kenya_vm0033_ccb.yaml

# 4. Run all unit, schema, manifest, and transferability tests
pytest -v

# 5. Preview the Quarto playbook locally
quarto preview docs
```

---

## Repository Layout

```text
vcsfordmrv-playbook/
├── .github/workflows/         # Zero-compute GitHub Pages Quarto deploy (reuses docs/_freeze/)
├── adapters/                  # Country-agnostic SocioAdapter base + Indonesia national adapter
├── config/                    # project_template.yaml, projects/*.yaml, catalogs, and JSON schemas
├── data/                      # Tracked clipped 4-AOI bundles + SHA-256 manifests
├── docs/                      # Interactive Quarto site (Guide + Case Studies + Notebooks 00-08 + About)
│   ├── _freeze/               # Committed frozen Python notebook execution JSON & matplotlib PNGs
│   ├── assets/                # Brand logos/favicon (img/) + dl.js, zoommap.js, timezoom.js (js/)
│   ├── data/                  # Pre-exported lightweight CSV/JSON/GeoJSON web bundles
│   ├── guide/                 # Philosophy, 4 AOIs, 250 m Gridding, Data Cookbook, Architecture, Methods
│   └── notebooks/             # Live executable Python walkthroughs (00 through 08 + Jambi extensions)
├── modules/                   # Modular Twin-Track pipeline (01_boundaries .. 08_blue_carbon_vm0033)
├── scripts/                   # AOI staging utilities (stage_aoi_data.py; run once per --config for each AOI)
├── src/vcsdmrv/               # Shared catalog resolver, manifest verifier, and schema validators
├── tests/                     # 91 pytest unit, schema, manifest, and cross-AOI tests
└── METHODOLOGY_TRADEOFFS.md   # Primary-vs-alternative dataset tradeoffs & Verra compliance caveats
```

---

## Adapting to Your Own AOI

Copy [`.env.example`](.env.example) to git-ignored `.env`, set optional local archive directories or `GEE_PROJECT_ID`, add a project YAML under `config/projects/`, and run `scripts/stage_aoi_data.py`. Never commit `.env`, credentials, or raw unclipped archives (`data/raw/` and `outputs/` are git-ignored).

---

## License

Original Python code, configs, schemas, and Quarto documentation in this repository are licensed under the **Mozilla Public License 2.0 (`MPL-2.0`)**; see [`LICENSE`](LICENSE) for full terms. Underlying Verra standards, IPCC guidelines, government spatial layers (`BIG`, `KLHK`, `PRIMS BRGM`, `BPS PODES`), and Earth Observation datasets retain their respective provider licenses and attribution requirements.

---

## Author & Contact

- **Author:** Benny Istanto <https://bigc.science>
- **GitHub:** [@bennyistanto](https://github.com/bennyistanto)
- **Live Playbook:** [https://bennyistanto.github.io/vcsfordmrv-playbook/](https://bennyistanto.github.io/vcsfordmrv-playbook/)
- **Questions, Feedback & Bug Reports:** [GitHub Issues](https://github.com/bennyistanto/vcsfordmrv-playbook/issues)

If you reference this playbook or its Twin-Track verification framework, please cite the underlying Verra standards, IPCC guidelines, and data providers first, followed by:

```text
Istanto, B. (2026). VCS for dMRV Playbook: An Interactive Adversarial Twin-Track dMRV Reference Playbook for Verra VCS Version 5. https://github.com/bennyistanto/vcsfordmrv-playbook
```
