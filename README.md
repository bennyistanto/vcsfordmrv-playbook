<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/img/logo-full-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/img/logo-full-light.png" />
    <img alt="Verified Carbon Standard for Digital Monitoring, Reporting, and Verification" src="docs/assets/img/logo-full-light.png" width="320" />
  </picture>
</p>

# VCS for digital MRV

An open-source Python pipeline and interactive Quarto playbook that checks satellite, climate, peat and village data against the rules of [**Verra**](https://verra.org/)'s Verified Carbon Standard (VCS) Version 5. It asks the questions a verifier would ask, before a project reaches that stage.

**Website:** <https://bennyistanto.github.io/vcsfordmrv-playbook/>. **One-page summary:** the [Jambi Decision Brief](https://bennyistanto.github.io/vcsfordmrv-playbook/jambi-decision-brief.html).

> [!IMPORTANT]
> **Independent and experimental.** This is an open-source weekend project, not a Verra product, and it is not endorsed by Verra, any Validation and Verification Body (VVB) or any government agency. Every result is a `screening_proxy` or `forensic_signal`: it cannot replace field inventory plots, water-table logs, soil cores, household surveys, Free, Prior and Informed Consent (`FPIC`) or an accredited VVB audit.

## Contents

1. [What it does](#what-it-does)
2. [Who it is for](#who-it-is-for)
3. [The four landscapes](#the-four-landscapes)
4. [Standards covered](#standards-covered)
5. [How it works: claim and stress test](#how-it-works-claim-and-stress-test)
6. [The eight modules](#the-eight-modules)
7. [Quickstart](#quickstart)
8. [Use your own area](#use-your-own-area)
9. [Repository layout](#repository-layout)
10. [Known gaps](#known-gaps)
11. [Licence, citation and contact](#licence-citation-and-contact)

---

## What it does

A carbon project is credited only after a verifier has checked its boundaries, its baseline, its monitoring data, its risks and its effect on local people. This repository runs those checks early, from open and national data, on four real landscapes:

- **It builds the claim** a project would make under each standard: eligible area, growth signal, baseline emissions, risk tiers, leakage and community indicators.
- **It tests that claim** with the questions a verifier would ask, and scores each one `PASS`, `WARN` or `FAIL`.
- **It publishes both** as an interactive website. Charts, maps and most figures are read from the module outputs, and a test checks key numbers typed in the text against them.

Everything runs offline against small clipped data bundles that ship with the repository.

## Who it is for

| Reader | Start here |
| :--- | :--- |
| Decision makers, policy makers, investors | [Jambi Decision Brief](https://bennyistanto.github.io/vcsfordmrv-playbook/jambi-decision-brief.html): one page, with figures read from the module outputs |
| Project developers and MRV teams | The case-study chapters 01 to 08 and Extensions A to C on the [website](https://bennyistanto.github.io/vcsfordmrv-playbook/) |
| Verifiers and auditors | The stress-test checks in each chapter, and [`METHODOLOGY_TRADEOFFS.md`](METHODOLOGY_TRADEOFFS.md) |
| Developers and analysts | The Python modules in [`modules/`](modules/), the executable notebooks in `docs/notebooks/`, and the [Quickstart](#quickstart) |

## The four landscapes

| Landscape | Role | Standards tested | Area | Data bundle |
| :--- | :--- | :--- | ---: | ---: |
| **Jambi, Sumatra** (Muaro Jambi / Batanghari, `EPSG:32748`) | Main case, chapters 01 to 08 | VM0047, VMD0054, NPRT, VM0007, VM0048, VM0033 Gate 0, CCB / SD VISta | `54,143 ha` | `33.96 MB`, `29` layers |
| **Central Kalimantan** (Pulang Pisau, Ex-Mega Rice Project Block C, `EPSG:32750`) | Extension A | VM0007 peat rewetting, CCB | `54,109 ha` | `22.88 MB`, `17` layers |
| **East Kalimantan** (Berau, FCPF REDD+ and nested `PBPH`, `EPSG:32650`) | Extension B | VM0048 avoided deforestation | `54,139 ha` | `29.78 MB`, `14` layers |
| **Kwale / Gazi Bay, Kenya** (Mikoko Pamoja, `EPSG:32737`) | Extension C | VM0033 blue carbon, CCB / SD VISta | `49,092 ha` | `17.86 MB`, `10` layers |

Kenya uses global open data only, to test the pipeline without a national adapter.

## Standards covered

| Standard | Version used | What it governs | Where |
| :--- | :--- | :--- | :--- |
| VCS Standard | v5.0 (issued 2025-12-16; most requirements effective 2027-07-01, v4.7 active until then) | Programme rules | All chapters |
| VM0047 | v1.1 | Afforestation, reforestation and revegetation (ARR), area-based | Ch 01, 02, 05 |
| VMD0054 | v1.1 | ARR leakage | Ch 04 |
| AFOLU Non-Permanence Risk Tool (NPRT) | Procedure v5.0 (issued 2025-12-16) | Permanence risk and buffer | Ch 03 |
| VM0007 (with VMD0042 / VMD0046 v1.1) | v1.8 | Peatland rewetting and conservation (WRC) | Ch 06, Extension A |
| VM0048 + VMD0055 + VT0007 | v1.0 + v1.2 + v1.0 (JNR v4.1 for nesting) | Avoided unplanned deforestation | Ch 07, Extension B |
| VM0033 | v2.1 | Tidal wetland and seagrass restoration (blue carbon) | Ch 08, Extension C |
| CCB Standards, SD VISta | v3.1, v1.0 | Community, biodiversity and sustainable-development co-benefits | Ch 06, 08 |

The methodology versions were checked against verra.org on 2026-12-20 ([`AUDIT_REPORT.md`](AUDIT_REPORT.md), section 13).

## How it works: claim and stress test

Every module writes two paired, JSON-schema-validated outputs:

- **Claim artifact:** the metrics, layers and tables a project would submit, each tagged `audit_ready`, `screening_proxy` or `forensic_signal`.
- **Stress test:** counterfactual and sensitivity checks that ask how the claim holds up under verifier scrutiny, for example whether a different forest map changes eligibility, whether the matched control plots are balanced, or how many years of avoided emissions one fire would cancel.

Across the Jambi case and Extensions A to C the playbook runs `73` checks (`59` distinct check definitions in Modules 01 to 08). On 2026-12-20, 14 pass, 24 warn and 35 fail: each `FAIL` is a corrective action a verifier would raise.

Three design choices:

1. **Offline and reproducible.** The four clipped bundles in [`data/`](data/README.md) carry SHA-256 manifests (`data/manifest.json` and `data/aois/*/manifest.json`). Every module, `97` `pytest` tests and every web page run without cloud credentials or a `.env` file.
2. **A static website.** The Quarto site in `docs/` uses Observable JS and pre-exported data, and the Python notebooks are frozen in `docs/_freeze/`, so GitHub Actions deploys it without Python or GDAL.
3. **A country-neutral core.** Accounting modules read standard JSON and GeoParquet. Indonesian national data (`Kemenhut Kawasan Hutan 2025`, `KLHK LC 2024`, `PRIMS BRGM`, `BIG`, `BPS PODES 2024`) plug in through [`adapters/indonesia/`](adapters/indonesia/adapter.py); Kenya runs in `GlobalFallback` mode.

## The eight modules

| Module | What it claims | What the stress test asks |
| :--- | :--- | :--- |
| **[01 Boundaries & Eligibility](modules/01_boundaries_eligibility/run.py)** | Valid parcel polygons, equal-area hectares, a peatland screening gate (PRIMS + KLHK), the VM0047 managed-forest screen | Does eligibility change with the forest map (JRC TMF, Hansen, KLHK)? Are there slivers, edge effects, peat within `250 m`? |
| **[02 EO Biophysical](modules/02_eo_biophysical/run.py)** | A Stocking Index from Landsat/Sentinel-2 (HLS) and Sentinel-1 radar, matched control plots, Olofsson (2014) area estimates | 13 checks: donor pool within 100 km, matching without replacement, covariate balance, parallel pre-project trends, optical vs radar divergence, saturation, monoculture, performance benchmark, Eq. 28 uncertainty |
| **[03 Climate & Longevity Risk](modules/03_climate_risk/run.py)** | 26 years of ERA5-Land, CHIRPS and MODIS burned area, plus CMIP6 projections, for the NPRT | 7 checks: El Niño replay, SSP2-4.5 vs SSP5-8.5 spread, fire accounting, months MODIS could not map (PRIMS burn scars cover `4.94x` the MODIS area), projection bias |
| **[04 Socio-Economic & Safeguards](modules/04_socioeconomic_safeguards/run.py)** | Forest estate, concessions, land cover, PODES village data, population, roads; VMD0054 and FPIC flags | 7 checks: what global data misses (`3/4` parcels with overlaps), sensitivity to ring distance, `61.4%` loss of parcel peaks in district averages |
| **[05 Triangulation & Audit Package](modules/05_triangulation_audit/run.py)** | A `250 m` (`8,910`-cell) grid combining satellite, climate and village evidence, uncertainty, buffer and leakage kept separate, a SHA-256 audit manifest | 6 checks: conflict scoring, exclusions that no score can offset, sensitivity to weights, a 30-plot verifier field plan |
| **[06 Peatland Rewetting & CCB](modules/06_peatland_wrc_ccb/run.py)** | VM0007 rewetting area (`peat ∩ drained ∩ canal block`), IPCC Tier 1 emissions with confidence intervals, CCB screening | 7 checks: boreholes counted as canal blocks, no water-table loggers, `21.5 yr` fire payback in Kalteng (`10–33`; Jambi `20.9`), future heat |
| **[07 Jurisdictional & Nested REDD+](modules/07_redd_jnr_vm0048/run.py)** | Deforestation-only activity data, a VT0007 benchmark emulation, sum-conserving nesting, a VMD0055 v1.2 annual schedule | 6 checks: official VT0007 data required, benchmark vs alternative (out-of-sample AUC `0.648` Jambi / `0.559` Berau), baseline inflation, planned vs unplanned, `SRN-PPI` registration (`Perpres 110/2025`), leakage belt |
| **[08 Coastal Blue Carbon & SD VISta](modules/08_blue_carbon_vm0033/run.py)** | VM0033 restoration-only area (`206 ha`, GMW v4.1.12 loss), allochthonous carbon deduction, salinity methane rule, sea-level squeeze; a Gate-0 test for inland Jambi | 8 checks (Kenya runs 7, Jambi Gate 0 runs 2): Gate-0 applicability, no soil cores or salinity, `-32.0%` net removals if brackish, `42.2%` of the margin blocked from moving inland by 2065, tidal aliasing, Kenyan forest law |

## Quickstart

Runs offline against the bundled `data/`. Needs Python 3.11+ with a geospatial stack (GDAL, rasterio, geopandas) and, for the site, [Quarto](https://quarto.org/).

```bash
# 1. Install the package and test tools
pip install -e ".[dev]"

# 2. Jambi, Modules 01 to 05 (Module 01 reads the four synthetic test
#    parcels in config/parcels/ unless you pass --parcels)
python -m modules.01_boundaries_eligibility.run --config config/project_template.yaml
python -m modules.02_eo_biophysical.run --config config/project_template.yaml
python -m modules.03_climate_risk.run --config config/project_template.yaml
python -m modules.04_socioeconomic_safeguards.run --config config/project_template.yaml
python -m modules.05_triangulation_audit.run --config config/project_template.yaml

# 3. Modules 06 to 08, on Jambi and on the three extensions
python -m modules.06_peatland_wrc_ccb.run --config config/projects/jambi_wrc_ccb.yaml
python -m modules.06_peatland_wrc_ccb.run --config config/projects/kalteng_wrc_ccb.yaml
python -m modules.07_redd_jnr_vm0048.run --config config/projects/jambi_jnr_vm0048.yaml
python -m modules.07_redd_jnr_vm0048.run --config config/projects/kaltim_jnr_vm0048.yaml
python -m modules.08_blue_carbon_vm0033.run --config config/projects/jambi_vm0033_gate.yaml
python -m modules.08_blue_carbon_vm0033.run --config config/projects/kenya_vm0033_ccb.yaml

# 4. Optional: the Verra geolocation KMZ for the Jambi parcels (after Modules 01 and 02)
python scripts/export_geolocation_kml.py --config config/project_template.yaml

# 5. Tests: unit, schema, manifest, transferability, and prose-vs-data drift
pytest -v

# 6. Refresh the website data, then preview the playbook
python docs/scripts/export_site_data.py
quarto preview docs
```

## Use your own area

1. Copy [`.env.example`](.env.example) to a git-ignored `.env` and set any local archive directories (for example SoilGrids, FIRMS) or `GEE_PROJECT_ID`.
2. Add a project YAML under `config/projects/` and a catalog under `config/catalogs/`.
3. Stage the clipped data with `python scripts/stage_aoi_data.py --config <your config>`.
4. Run the modules with your config, and pass your own parcels to Module 01 with `--parcels`.

Never commit `.env`, credentials or raw unclipped archives; `data/raw/` and `outputs/` are git-ignored.

## Repository layout

```text
vcsfordmrv-playbook/
├── .github/workflows/         # GitHub Pages deploy of the Quarto site (reuses docs/_freeze/)
├── adapters/                  # Country-neutral SocioAdapter base + Indonesia national adapter
├── config/                    # project_template.yaml, projects/, catalogs/, parcels/, reference/, schemas/
├── data/                      # Clipped 4-AOI bundles + SHA-256 manifests, LICENSES.md
├── docs/                      # Quarto site: Guide, Case Studies, Notebooks 00-08, About
│   ├── _freeze/               # Frozen notebook results, so CI needs no Python
│   ├── assets/                # Logos and the shared map/plot scripts (js/)
│   ├── data/                  # Lightweight CSV/JSON/GeoJSON exported for the web pages
│   ├── guide/                 # How it works, the 4 AOIs, 250 m gridding, data, architecture, methods
│   └── notebooks/             # Executable Python walkthroughs
├── modules/                   # The eight modules (01_boundaries .. 08_blue_carbon_vm0033)
├── scripts/                   # AOI staging and the Verra geolocation KMZ exporter
├── src/vcsdmrv/               # Shared catalog, manifest, schema and analysis helpers
├── tests/                     # 97 pytest unit, schema, manifest, and cross-AOI tests
├── AUDIT_REPORT.md            # Evidence-based audit of the playbook and every fix since
└── METHODOLOGY_TRADEOFFS.md   # Primary vs alternative datasets and Verra compliance caveats
```

## Known gaps

> [!NOTE]
> These items cannot be closed from desk data. They need field work or sources from outside the repository:
>
> - **Stocking Index validation (audit finding MA-10).** VM0047 Appendix 1, A1.5 asks for the Stocking Index to be validated against field plots. The playbook reports only its agreement with two global models (Spearman ρ `0.572` with ESA CCI biomass on mineral soil, `0.27` on peat), which supports the index but is not that validation.
> - **Field and external sources (audit section 13).** Water-table (dipwell) loggers for Chapter 06 and Extension A; soil cores and salinity measurements for Kenya; BRWA customary-territory maps; ESDM mining-permit areas (WIUP); GBIF biodiversity records. Without the loggers and cores, the water-table gate (`ST-06-NO-IN-SITU-WTD-TIME-SERIES`) and the Kenya soil-core gate (`ST-08-NO-SOIL-CORES-OR-SALINITY-LOGS`) stay `FAIL`.
>
> Status of every audit finding: [`AUDIT_REPORT.md`](AUDIT_REPORT.md), section 13.

## Licence, citation and contact

Original code, configs, schemas and Quarto documentation are licensed under the **Mozilla Public License 2.0 (`MPL-2.0`)**; see [`LICENSE`](LICENSE). Verra standards, IPCC guidelines, government spatial layers (`BIG`, `KLHK`, `PRIMS BRGM`, `BPS PODES`) and Earth observation datasets keep their providers' licences and attribution requirements; see [`data/LICENSES.md`](data/LICENSES.md).

Verra programme and methodology names (`VCS v5`, `VM0047`, `VMD0054`, `VM0007`, `JNR`, `VM0048`, `VMD0055`, `VT0007`, `VM0033`, `CCB`, `SD VISta`, `NPRT`) appear only to document which published standards the workflows follow. Send questions, bug reports and pull requests to this repository's [issue tracker](https://github.com/bennyistanto/vcsfordmrv-playbook/issues), not to Verra.

- **Author:** Benny Istanto <https://bigc.science>
- **GitHub:** [@bennyistanto](https://github.com/bennyistanto)
- **Website:** <https://bennyistanto.github.io/vcsfordmrv-playbook/>

If you use this playbook, cite the underlying Verra standards, IPCC guidelines and data providers first, then:

```text
Istanto, B. (2026). VCS for dMRV Playbook: An Interactive Reference Playbook for Digital MRV under Verra VCS Version 5. https://github.com/bennyistanto/vcsfordmrv-playbook
```
