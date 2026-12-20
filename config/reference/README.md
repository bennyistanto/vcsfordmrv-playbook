# Reference tables

Small global tables that every AOI shares. They are not AOI data bundles, so they are not in
`data/*/manifest.json`.

## `noaa_cpc_enso_oni_roni_1999_2025.csv`

- **What:** NOAA Climate Prediction Center 3-month running ENSO indices, 1999 to 2025:
  `oni_anom_c` (Oceanic Nino Index) and `roni_anom_c` (Relative Oceanic Nino Index), in degrees C.
- **Source:** `https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt` (column `ANOM`) and
  `https://www.cpc.ncep.noaa.gov/data/indices/RONI.ascii.txt`, read 2026-12-20. Values copied as
  published (two decimals). NOAA CPC states the most recent RONI values are an estimate.
- **Why RONI:** the CPC ONI page says RONI "is used for official monitoring" (NWS Public Information
  Statement 26-05).
- **El Nino rule (CPC RONI page):** index above +0.5 C for at least five consecutive overlapping
  seasons. `src/vcsdmrv/enso.py` applies it and calls a year an El Nino fire-season year when any
  of the JJA, JAS, ASO or SON seasons lies inside such an episode (a playbook choice: Sumatra and
  Kalimantan burn mainly from June to November).
- **Checks run on the copy:** 324 rows per index (12 seasons x 27 years); ONI vs RONI r = 0.965;
  all season-to-season jumps above 0.5 C fall in the rapid 2010 and 2016 El Nino decays.
- **Result (RONI):** 2002, 2004, 2006, 2009, 2015, 2018, 2023. ONI adds 2014 and 2019.
- **Licence:** NOAA CPC data, a US federal government product.
