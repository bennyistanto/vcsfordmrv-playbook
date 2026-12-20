# Methodology & Dataset Tradeoffs

This reference documents why `vcsfordmrv-playbook` chooses each primary dataset, what happens when a primary dataset is unavailable in another geography, which Verra VCS Version 5 clauses govern each fallback, and where global proxies fail under VVB audit scrutiny.

> **NOTE (Methodological Honesty):** Every output emitted by this repository carries an explicit `compliance_level` (`audit_ready`, `screening_proxy`, or `forensic_signal`). Global remote-sensing products, census disaggregations, and coarse CMIP6 ensembles are **never** presented as issuance-ready Verra compliance without local calibration, legal title verification, and independent reference sampling.

---

## 1. Core Architectural Tradeoffs

### 1.1 Bundled `data/`-First vs. Live Cloud Streaming
* **Choice:** Track clipped, compressed pilot AOI layers (~33.95 MB across 29 open-licensed/disseminated assets; raw SILASTIK `.dbf` archives are never committed, only clipped, non-PII recoded village indicators) under `data/` with SHA-256 checksums in `data/manifest.json`, resolved via `config/catalog.yaml` (`bundled_first -> local_override -> cloud_fallback`).
* **Why:** Guarantees 100% offline, reproducible execution of all 5 modules, unit tests, and the interactive Quarto site without requiring readers to set up Google Earth Engine credentials or download multi-gigabyte archives.
* **Tradeoff:** Clipped assets cover the Jambi pilot AOI plus its 10 km outer buffer only. Expanding to a new project requires running `scripts/stage_aoi_data.py` with local/cloud paths supplied through git-ignored `.env`.
* **License Guardrail:** Datasets with restrictive or non-commercial redistribution terms (e.g., raw WDPA polygons, FABDEM `CC BY-NC-SA 4.0`, proprietary high-resolution imagery) are excluded from the tracked bundle and supported only as optional local/cloud staging inputs.

### 1.2 Native Resolution Accounting vs. Canonical `250 m` Triangulation Grid
* **Choice:** Two-tier spatial architecture:
  1. **Native resolution** in Modules 01–04 (`EPSG:6933` exact vectors for boundaries/peat/tenure, 15 m GEM-15/COPDEM topography, 30 m HLS/TMF/Hansen, 10–30 m Sentinel-1 SAR, 100 m WorldPop) for all Verra accounting math.
  2. **Canonical `250 m x 250 m` (`6.25 ha`, `99 x 90 = 8,910` cells)** UTM (`EPSG:32748`) non-accounting forensic grid (`~0.03%` conformal distortion vs. `EPSG:6933` at Jambi) in Module 05 for cross-domain triangulation, conflict mapping, VVB field-plot allocation, and client-side interactive browser visualization.
* **Why:** Resampling Module 01 boundaries or Module 02 control plots onto a 250 m raster would introduce stair-step area error and mix edge habitats. Conversely, keeping raw multi-resolution rasters separate prevents direct cell-level triangulation across EO, Climate/Fire, and Socio-Economic layers.
* **Tradeoff:** Sub-250 m slivers (e.g., narrow canal edges or smallholding enclaves < 6.25 ha) are summarized as fractional overlaps (`peat_overlap_pct`, `hpk_pct`, `swidden_fallow_pct`) rather than binary presence, and any mineral cell within `250 m` of mapped peat triggers a mandatory VVB soil-auger check.

### 1.3 Adversarial Twin-Track Outputs
* **Choice:** Every module (`01`–`05`) emits both a Verra-aligned **Claim Artifact** and a schema-validated **VVB Red-Team Stress-Test** (`config/schemas/stress_test_schema.json`).
* **Why:** Standard carbon scripts optimize for generating a single number. Real VVB audits and carbon-rating agencies (Sylvera, BeZero, Calyx) test whether that number collapses under alternative forest definitions, control-plot donor perturbations, El Nino replay, or tenure/MAUP scrutiny.

---

## 2. Domain-by-Domain Dataset Tradeoffs & Fallbacks

| Domain | Primary (Bundled in `data/`) | Alternative / Fallback | Compliance Tier | Critical Failure Mode If Misused |
| :--- | :--- | :--- | :--- | :--- |
| **Boundaries & Admin** | BIG Standardized Admin (`data/boundaries/`) + project/control GeoParquet | GADM v4.1 / geoBoundaries | `audit_ready` (after topology & CRS checks) | Computing polygon areas or buffers in `EPSG:4326` degrees instead of equal-area `EPSG:6933`. |
| **Peatland Screening Gate** | **PRIMS BRGM (peat extent, KHG units) + Kemenhut SIMONTANA peat depth** (`data/peatland/`) | Global Peatlands Map (PEATMAP / GPD) | `audit_ready` (screening gate); field soil auger required near edge | Using a mineral-soil ARR methodology (VM0047) over unscreened tropical peat silently omits massive belowground peat oxidation/fire emissions. |
| **Forest-History Eligibility (VM0047 v1.1 Sec 4.4.1(1): no managed forest in prior 10 years)** | **JRC Tropical Moist Forests (TMF)** (forest = AnnualChanges classes 1/2/4) + **KLHK 2024** land cover (`Hutan Tanaman` as managed-forest proxy) | Hansen GFC v1.13 + MapBiomas Indonesia + Descals Oil Palm | `screening_proxy` (until verified with independent reference plots) | Relying on **Hansen GFC alone** in Indonesia confuses industrial oil palm, rubber, and *Acacia* monocultures with natural forest. |
| **Optical Time Series & Stocking Index** | Merged **HLS L30 + S30** (30 m BRDF-adjusted) | Sentinel-2 L2A / Landsat C2 L2 via MPC or GEE | `screening_proxy` (uncalibrated SI); `audit_ready` only with field biomass calibration | Optical NDVI/EVI saturates over closed tropical canopies and suffers chronic humid-tropical cloud gaps without SAR cross-check. |
| **Radar Structure** | **Sentinel-1 SAR** (VV/VH GRD sigma0, one orbit per AOI, scaled `0.01 dB` from `db100`, linear-power reprojection) | ALOS-2 PALSAR-2 L-band (25 m) | `forensic_signal` / `screening_proxy` | Averaging or reprojecting SAR backscatter in decibels (`dB`) instead of linear power (`10^(dB/10)`) introduces systematic logarithmic bias. |
| **Topography & Canopy Height** | **Google GEM-15** (`CC BY 4.0`, 15 m, `0.1 m` decimeter scale) fused with **Copernicus GLO-30 (COPDEM)** | **FABDEM** (`CC BY-NC-SA 4.0`, local non-commercial only) | `screening_proxy` (terrain covariates; GEM-15 is marked experimental by its publisher) and `screening_proxy` (canopy height) | GEM-15 v1.1 and COPDEM are both on EGM2008, so no datum shift applies. COPDEM is a surface model (DSM): differencing it against a bare-earth DTM measures canopy and buildings, not datum (the median is `1.19 m` in Jambi but `17.46 m` in forested Berau). An earlier version applied that median as a "datum offset"; it has been removed. |
| **Historical Climate & Fire** | **ERA5-Land + CHIRPS v3 + MODIS MCD64A1** (2000-2025; VIIRS VNP64A1 burned area as a 2012+ cross-check, NASA FIRMS VIIRS S-NPP 375 m active fire 2012-2025 counted per year) | AgERA5 / TerraClimate | `forensic_signal` / `screening_proxy` | Including partial calendar years or computing Gamma SPI over the monitoring period itself biases drought baselines. |
| **40-Year Longevity (NPRT)** | **World Bank CCKP CMIP6** (SSP2-4.5 & SSP5-8.5, 3 periods) | **NASA NEX-GDDP-CMIP6** / **ISIMIP3b** | `screening_proxy` (substantiates AFOLU NPRT natural risk) | Coarse 0.25–1.0 degree CMIP6 grids understate localized micro-climate extremes and cannot replace local hydrological fire-risk engineering. |
| **Tenure, Safeguards & Leakage** | **Indonesia Adapter** (KLHK *Kawasan Hutan 2025*, **BPS PODES 2024 Desa**, KLHK 2024 land cover, PRIMS concessions, BIG admin) + **WorldPop R2025A** (zero-filled, area-weighted) + **OSM** | Global fallback (OSM + WorldPop + WDPA user-supplied) | `forensic_signal` (Module 04 output) / `screening_proxy` (PODES dataset); **never** replaces BPN land titles or household FPIC records | Unmasking settlement-constrained WorldPop with nodata inflates densities 5x–69x; coarse district aggregation hides parcel-level tenure/livelihood peaks (MAUP); `APL` status or village-level PODES aggregates do **not** prove clean BPN title or absence of household/customary (`SKT`/BRWA) claims; national spatial layers accessed via Geoserver and/or ArcGIS REST Services. |

---

## 3. Verra Methodological Boundaries & Non-Substitutable Evidence

1. **Olofsson et al. (2014) Accuracy & Area Estimation:** Stratified error-adjusted area estimators and confidence intervals require an **independent reference sample** (field plots or verified high-resolution visual interpretation) disjoint from training/calibration data. Naive pixel counting is explicitly rejected.
2. **VM0047 Dynamic Performance Benchmark:** Control-plot matching (Mahalanobis / propensity score) must draw controls from a VM0047 Table A1 donor pool (jurisdiction, biome, policy, tenure, 100 km), match without replacement, verify covariate balance (SMD <= 0.25 on the SI covariates, A1.4 Step 3), and test parallel pre-project trends.
3. **Uncertainty vs. Buffer vs. Leakage Separation:** In Module 05, the **VM0047 v1.1 Section 8.5 uncertainty deduction** (field-plot sampling precision of the stock change; area and performance-benchmark uncertainty are set to zero by the methodology), the **AFOLU NPRT pooled buffer contribution** (non-permanence reversal risk), and the **VMD0054 leakage deduction** (off-site activity shifting / foregone production) are tracked as **three strictly separate accounting ledgers** and never collapsed into one arbitrary discount factor.
4. **Peatland Non-Negotiable Red Line:** Under a mineral-soil ARR methodology, any parcel overlapping mapped peatland (`PRIMS BRGM` or `KLHK SIMONTANA`) is flagged `EXCLUDED_PEAT` and gated out of mineral-soil crediting; mineral-edge cells within `250 m` require field peat-depth augering (`>= 50 cm` organic soil threshold under Indonesian regulation / IPCC wetlands guidance).
