# Bundled Jambi Dataset (`data/`)

This directory holds the clipped and compressed datasets for the Jambi site of `vcsfordmrv-playbook`. Licence and redistribution terms differ per file and are recorded in `data/manifest.json`. The three extension sites are under `data/aois/`.

* **Location:** Muaro Jambi / Batanghari upland-to-peat transition, Jambi, Indonesia (`bbox_wgs84 = [103.68, -1.54, 103.90, -1.34]`, ~24.5 × 22.1 km in EPSG:32748).
* **Purpose:** The pipeline modules (`01`–`08`), the notebooks and the Quarto pages for Jambi run offline from these files, without API keys or local paths.
* **Size:** The Jambi bundle has 29 layers (33.96 MB), stored as compressed COGs (`DEFLATE` + overviews), GeoParquet (`ZSTD`), and compact Parquet tables.
* **Raw and restricted files:**
  * Do not place unclipped raw downloads in tracked folders. Use the git-ignored `data/raw/` or `data/staging/` (or external folders via `.env`).
  * Do not commit non-commercial or no-redistribution datasets (e.g., `CC BY-NC-SA 4.0` **FABDEM** or raw **UNEP-WCMC WDPA** polygons) into tracked `data/`; `verify_manifest()` rejects restricted licences.

## Subdirectory Layout

* `data/boundaries/` - Clipped BIG standardized administrative boundaries (`GeoParquet`).
* `data/peatland/` - Clipped **PRIMS BRGM** + **KLHK KHG** peatland layers (buffered to cover the 10 km control-plot ring) for the Module 01 Peatland Screening Gate (`GeoParquet`).
* `data/eo/` - Clipped **HLS (`HLSL30` + `HLSS30` merged)** composites, **Sentinel-1 GRD sigma0** (one pass and relative orbit per AOI, not terrain-flattened), **JRC TMF**, optional **Hansen GFC** drift layer, and the Meta/WRI **CHMv2** canopy height (10 m mean, averaged to 15 m; `COG`, Jambi only).
* `data/topography/` - Clipped **Google GEM-15** (`CC BY 4.0`) fused with **Copernicus GLO-30 / COPDEM** (Copernicus Open Access) (`COG`, datum-verified EGM2008).
* `data/climate/` - Clipped historical **ERA5-Land**, **CHIRPS v3**, **MODIS MCD64A1** burned area (VIIRS VNP64A1 burned area as a 2012+ cross-check, and NASA FIRMS VIIRS S-NPP 375 m active-fire detections 2012-2025 in `firms_viirs_snpp_375m.parquet`), and 40-year **World Bank CCKP / NASA NEX-GDDP CMIP6** projections (`Parquet`).
* `data/soil/` - Clipped **ISRIC SoilGrids 2.0** (`CC BY 4.0`, 250 m): organic carbon stock 0-30 cm and organic carbon, bulk density and coarse fragments at six depths. Diagnostic only: it does not separate mapped peat from mineral soil on the Indonesian AOIs (`src/vcsdmrv/soilgrids.py`).
* `data/socio/` - Clipped **KLHK *Kawasan Hutan* 2025** (`kawasan_hutan_2025.parquet`), **BPS PODES 2024 (Desa)** non-PII village aggregates joined 1:1 to BIG Desa 2026 (`bps_podes_2024_desa.parquet`; raw SILASTIK `.dbf` archives are never committed), **PRIMS BRGM** concessions/burn scars/canals (`socio_layers.parquet`), **WorldPop 2024** 100 m settlement-constrained population density (`worldpop_2024.tif`, `CC BY 4.0`), and **OpenStreetMap** roads/waterways (`osm_roads_waterways.parquet`, `© OpenStreetMap contributors`, `ODbL 1.0` share-alike applies to derivative databases). All clipped to the AOI + 10 km outer buffer (`Meta RWI`, `BRWA`, and `BPN` cadastral titles are optional local drop-ins; raw `WDPA` is excluded).

Every committed file must be registered in `data/manifest.json` with its SHA-256 checksum, source provenance, git commit SHA, and licence.
