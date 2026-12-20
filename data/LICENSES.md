# Data licences and attributions

The code in this repository is under the Mozilla Public License 2.0 (`LICENSE`). **That licence does not cover the
files in `data/`.** Each bundled file keeps the licence of its source, listed below and, per file, in the
`license` field of `data/manifest.json` and `data/aois/*/manifest.json`. Sizes quoted as "MB" across the playbook are
MiB (bytes / 1,048,576), matching `total_size_mb` in the manifests and the 35 MiB budget.

## Open-licence sources

| Files | Source | Licence and required attribution |
|---|---|---|
| `eo/hls_l30_s30_composites.tif`, `eo/historic_si_components.tif` (HLS bands) | NASA HLS L30/S30 v2.0 | Public domain (NASA open data) |
| `eo/sentinel1_rtc_composites.tif`, Sentinel-1 bands in `eo/historic_si_components.tif` and `eo/donor_pool_100km_points.parquet` | Copernicus Sentinel-1 GRD (`COPERNICUS/S1_GRD`, sigma0, not RTC despite the file name) | Copernicus Sentinel data terms (free, full and open) |
| `topography/gem15_copdem_fused.tif` | Google GEM-15 v1.1 + Copernicus DEM GLO-30 | GEM-15: CC BY 4.0, "This dataset is produced by Google". Copernicus DEM (modified): "produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved" (doi:10.5270/ESA-c5d3d65) |
| `eo/jrc_tmf_annual.tif` | JRC Tropical Moist Forests, v1_2025 release, 2014-2023 bands | Free of charge, without restriction of use; cite Vancutsem et al. 2021 |
| `eo/hansen_gfc_comparison.tif` | Hansen/UMD/Google/USGS/NASA GFC-2025 v1.13 | CC BY 4.0 |
| `eo/canopy_height_proxy.tif` | Meta/WRI CHMv2 (10 m mean derivative, AWS Open Data) | CC BY 4.0 (Zenodo doi:10.5281/zenodo.20628959); cite Brandt et al. 2026; source imagery Maxar |
| `climate/firms_viirs_snpp_375m.parquet` (all four AOIs) | NASA FIRMS VIIRS S-NPP 375 m active fire | Openly shared without restriction (EOSDIS Data Use and Citation Guidance); acknowledge NASA FIRMS and cite Schroeder et al. 2014 |
| `eo/esa_cci_biomass_v7.tif` | ESA CCI Biomass v7.0 | ESA CCI data policy (free and open); cite Santoro & Cartus 2026 |
| `eo/oil_palm_descals_v1_2.tif` | Descals et al. oil palm v1_2 | CC BY 4.0; cite Descals et al. 2024 |
| `eo/gmw_v3_2020_near_aoi.tif` (Jambi) | Global Mangrove Watch v3 2020 extent, AOI + 40 km | CC BY 4.0; cite Bunting et al. 2022 |
| `eo/gmw_v4112_extent.parquet` (Jambi) and `aois/kenya_vm0033_ccb/eo/gmw_v4112_extent.parquet` | Global Mangrove Watch v4.1.12 polygons 1996, 2020, 2025, AOI + 40 km (Zenodo doi:10.5281/zenodo.21346457) | CC BY 4.0; cite Bunting et al. 2022 and the v4.1.12 dataset |
| `soil/soilgrids_v2.tif` (Jambi) and `aois/<aoi>/soil/soilgrids_v2.tif` (Kalteng, Kaltim, Kenya) | ISRIC SoilGrids 2.0, 250 m, AOI box; from the local copy of files.isric.org/soilgrids/latest/data, or GEE `projects/soilgrids-isric` where local tiles are missing (per-band `band_source` tag) | CC BY 4.0; cite Poggio et al. 2021, doi:10.5194/soil-7-217-2021 |
| `boundaries/resolve_ecoregions_2017.parquet` | RESOLVE Ecoregions 2017 | CC BY 4.0; cite Dinerstein et al. 2017 |
| `aois/kenya_vm0033_ccb/eo/mangrove_water_stack.tif` | ESA WorldCover v200, JRC Global Surface Water, Global Mangrove Watch v3, USGS Global Mangrove Forests 2000 | WorldCover, GSW and GMW: CC BY 4.0 (cite Zanaga et al. 2022, Pekel et al. 2016, Bunting et al. 2022); USGS: public domain |
| `climate/historical_climate_fire.parquet`, `climate/climate_reference_1981.parquet` | ERA5-Land, CHIRPS v3, MODIS MCD64A1, VIIRS VNP64A1 | ERA5-Land: Copernicus C3S licence, "Contains modified Copernicus Climate Change Service information [1981-2025]"; neither the European Commission nor ECMWF is responsible for any use that may be made of this information. CHIRPS v3: CC BY 4.0 per the Climate Hazards Center (public domain per the GEE page), cite doi:10.15780/G2JQ0P. MCD64A1 and VNP64A1: NASA LP DAAC, no restriction on reuse |
| `climate/mcd64a1_annual_burn_stack.tif` | MODIS MCD64A1 v061 | NASA LP DAAC, no restriction on reuse |
| `climate/cmip6_cckp_nprt.parquet` | World Bank Climate Change Knowledge Portal (CMIP6) | CC BY 4.0 |
| `socio/worldpop_2024.tif` | WorldPop R2025A | CC BY 4.0 |
| `socio/osm_roads_waterways.parquet` | OpenStreetMap | **ODbL 1.0**, © OpenStreetMap contributors. This file is a derivative database of OpenStreetMap and is offered under the ODbL, not the MPL. Anyone publicly using a database derived from it must offer that database under the ODbL too |

## Indonesian government sources (terms not established)

| Files | Source | Status |
|---|---|---|
| `boundaries/admin_boundaries.parquet` | BIG administrative boundaries, June 2026 edition | data.go.id lists the edition as "Terbuka" (open) with no named licence; BIG labels the boundaries indicative |
| `eo/klhk_landcover_2024.parquet`, `socio/kawasan_hutan_2025.parquet` (and the Kalteng and Kaltim copies), `peatland/peatland_klhk_khg.parquet` | Kementerian Kehutanan (formerly KLHK). Kawasan Hutan: layer KWS_HUTAN_AR_250K_062025; province SKs in the data: Jambi 863/Menhut-II/2014, Central Kalimantan 529/Menhut-II/2012, East Kalimantan 718/Menhut-II/2014. Peat: SIMONTANA gambut layer (BBSDLP schema, 2019), not the KHG map | Redistribution licence not established (audit DP-03) |
| `peatland/peatland_prims_brgm.parquet`, `peatland/peat_rewetting_infra.parquet`, `socio/socio_layers.parquet` | PRIMS (BRGM) | Redistribution terms not verified; BRGM's mandate ended on 31 December 2024 (Perpres 120/2020, Art. 34) and its successor, Badan Pengelola Gambut dan Mangrove Nasional (BPGMN), had published no data terms as of 2026-12-20 (owner check). Access: read through the public PRIMS GeoServer and WebGIS (https://prims.brgm.go.id/peta), clipped to each AOI and kept only as demonstration inputs; the full national layers are not copied or redistributed (owner position, 2026-12-20). No written permission or licence text has been found, so anyone reusing these clips should check with BPGMN |
| `socio/bps_podes_2024_desa.parquet` | BPS PODES 2024 village aggregates (sample) | BPS official statistics, disseminated aggregates only; the full PODES is licensed through BPS (SILASTIK) |

Treat the last table as unresolved before redistributing the bundle outside this repository.
