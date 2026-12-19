"""Unit and offline integration tests for Module 03: Climate Forensics & AFOLU NPRT v5."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Polygon, box

REPO_ROOT = Path(__file__).resolve().parents[1]
M03_DIR = REPO_ROOT / "modules" / "03_climate_risk"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, M03_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_vpd_celsius_guard_and_baseline_gamma_spi_physics() -> None:
    hist = _load("m03_hist", "historical_forensics.py")

    # Saturated air -> VPD == 0; warm dry air (30 C, Td 20 C) -> ~1.905 kPa
    vpd = hist.compute_vpd_kpa(np.array([25.0, 30.0]), np.array([25.0, 20.0]))
    assert np.isclose(vpd[0], 0.0, atol=1e-6)
    assert np.isclose(vpd[1], 1.905, atol=0.02)

    # Kelvin input (300 K) must raise ValueError immediately
    with pytest.raises(ValueError, match="Celsius bounds"):
        hist.compute_vpd_kpa(np.array([300.0]), np.array([295.0]))

    # 20-yr synthetic monthly Gamma rainfall + baseline_end_year isolation + SPI-12
    rng = np.random.default_rng(123)
    n_months = 240
    months = pd.Series([(i % 12) + 1 for i in range(n_months)])
    years = pd.Series([2005 + (i // 12) for i in range(n_months)])
    precip = pd.Series(rng.gamma(shape=4.0, scale=50.0, size=n_months))
    precip.iloc[180:183] = 0.0  # Extreme zero-rain drought

    spi3 = hist.compute_gamma_spi(precip, months, scale_months=3, years=years, baseline_end_year=2022)
    spi12 = hist.compute_gamma_spi(precip, months, scale_months=12, years=years, baseline_end_year=2022)
    assert spi3[182] <= -1.5
    assert np.isfinite(spi12[-1])

    # Negative precipitation must raise ValueError
    bad_pr = precip.copy()
    bad_pr.iloc[5] = -2.0
    with pytest.raises(ValueError, match="negative values"):
        hist.compute_gamma_spi(bad_pr, months, scale_months=3)


def test_mece_fire_conservation_complete_year_denominator_and_fail_closed_nprt() -> None:
    hist = _load("m03_hist", "historical_forensics.py")
    nprt = _load("m03_nprt", "nprt_longevity.py")

    # 12 years (2014-2025) where year 2014 has 10 NaN burn months (partial year -> excluded from annual mean!)
    dates = pd.date_range("2014-01-01", periods=144, freq="MS")
    rng = np.random.default_rng(9)
    pr = rng.gamma(5.0, 45.0, size=144)
    pr[66:69] = 350.0  # Very wet spell
    burned = np.zeros(144, dtype=float)
    burned[:10] = np.nan  # Partial year 2014
    burned[68] = 6000.0  # Wet-month non-drought burn (2019-09)
    burned[130] = 250.0  # Monitoring-period burn (2024-11)

    df_hist = pd.DataFrame(
        {
            "year_month": [d.strftime("%Y-%m") for d in dates],
            "chirps_precip_mm": pr,
            "era5_precip_mm": pr * 1.03,
            "era5_temp_2m_c": rng.normal(26.2, 0.5, size=144),
            "era5_dewpoint_2m_c": rng.normal(23.8, 0.4, size=144),
            "mcd64a1_burned_ha": burned,
        }
    )

    with pytest.raises(ValueError, match="strictly positive"):
        hist.analyze_historical_climate_and_fire(df_hist, aoi_total_area_ha=0.0)

    summary = hist.analyze_historical_climate_and_fire(df_hist, aoi_total_area_ha=40000.0)
    ff = summary.fire_forensics
    # Strict MECE conservation invariant: 4 buckets MUST sum exactly to total_burned_ha_observed
    bucket_sum = (
        ff["drought_coincident_burned_ha"]
        + ff["transitional_dry_burned_ha"]
        + ff["non_drought_burned_ha"]
        + ff["indeterminate_spi_burned_ha"]
    )
    assert np.isclose(bucket_sum, ff["total_burned_ha_observed"], atol=0.05)
    assert summary.complete_fire_years == 11
    assert summary.partial_fire_years == [2014]

    # Fail-closed test: missing SSP5-8.5 data MUST return INSUFFICIENT_DATA & WARN (never LOW/PASS!)
    cckp_missing_585 = pd.DataFrame(
        [
            {"variable": "tas", "scenario": "historical", "statistic": "median", "period": "1995-2014", "value": 27.3, "units": "degC"},
            {"variable": "tas", "scenario": "ssp245", "statistic": "median", "period": "2060-2079", "value": 28.8, "units": "degC"},
        ]
    )
    longevity_empty = nprt.summarize_cmip6_longevity(cckp_missing_585, scenarios=("ssp245", "ssp585"))
    profile = nprt.draft_nprt_v5_natural_risk_profile(summary, longevity_empty)
    assert profile["natural_risk_tiers"]["future_climate_drought_heat_40yr"]["tier"] == "INSUFFICIENT_DATA"
    checks = {c["check_id"]: c for c in nprt.run_climate_stress_tests(summary, longevity_empty)}
    assert checks["ST-03-SSP585-TAIL-RISK"]["status"] == "WARN"
    assert checks["ST-03-MONITORING-PERIOD-BURN-GUARD"]["status"] == "WARN"

    # Duplicate CCKP rows must raise ValueError
    cckp_dup = pd.concat([cckp_missing_585, cckp_missing_585.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate CCKP"):
        nprt.summarize_cmip6_longevity(cckp_dup)


def test_low_valid_mcd64a1_months_are_unmapped_not_zero_burn() -> None:
    """A month MODIS could not map (QA bit 1 share < 50%, e.g. Oct 2015 haze) must not count as 0 ha."""
    hist = _load("m03_hist", "historical_forensics.py")
    dates = pd.date_range("2012-01-01", periods=72, freq="MS")
    rng = np.random.default_rng(3)
    pr = rng.gamma(5.0, 45.0, size=72)
    burned = np.zeros(72, dtype=float)
    burned[45] = 900.0  # 2015-10 burn reported by a degraded month (would be underestimated)
    valid = np.full(72, 100.0)
    valid[44:47] = [0.6, 0.0, 0.0]  # 2015-09..11 unmapped
    df_hist = pd.DataFrame(
        {
            "year_month": [d.strftime("%Y-%m") for d in dates],
            "chirps_precip_mm": pr,
            "era5_precip_mm": pr,
            "era5_temp_2m_c": rng.normal(26.2, 0.5, size=72),
            "era5_dewpoint_2m_c": rng.normal(23.8, 0.4, size=72),
            "mcd64a1_burned_ha": burned,
            "mcd64a1_valid_data_pct": valid,
        }
    )
    summary = hist.analyze_historical_climate_and_fire(df_hist, aoi_total_area_ha=40000.0, monitoring_start="2017-01")
    assert summary.unmapped_burn_months == 3
    assert summary.missing_burn_months == 0  # product exists; it is unmapped, not missing
    assert summary.fire_season_unmapped_years == [2015]
    assert summary.fire_forensics["total_burned_ha_observed"] == 0.0  # unmapped burn excluded, not counted
    assert summary.complete_fire_years == 6  # completeness follows product availability
    assert summary.monthly_df.loc[44:46, "mcd64a1_burned_ha"].isna().all()


def test_spatial_burn_forensics_clips_to_aoi_handles_bowtie_and_computes_area_weighted_canal() -> None:
    hist = _load("m03_hist", "historical_forensics.py")
    aoi_bbox = [103.68, -1.54, 103.90, -1.34]

    # One burn scar inside AOI (bowtie!) and one huge burn scar outside AOI (in 5 km buffer)
    burn_in = Polygon(
        [(103.75, -1.46), (103.78, -1.43), (103.75, -1.43), (103.78, -1.46), (103.75, -1.46)]
    )
    burn_out = box(103.92, -1.50, 103.98, -1.40)
    canal = LineString([(103.765, -1.48), (103.765, -1.41)])  # Runs right through burn_in

    socio = gpd.GeoDataFrame(
        {"layer_type": ["burnscar_2015_2019", "burnscar_2015_2019", "canal_network"]},
        geometry=[burn_in, burn_out, canal],
        crs="EPSG:4326",
    )
    peat = gpd.GeoDataFrame(geometry=[box(103.765, -1.50, 103.90, -1.34)], crs="EPSG:4326")

    res = hist.analyze_spatial_burn_forensics(
        socio,
        aoi_bbox_wgs84=aoi_bbox,
        aoi_total_area_ha=54000.0,
        mcd64a1_2015_2019_burned_ha=100.0,
        prims_peat_gdf=peat,
    )
    assert res is not None
    assert res["clipped_to_unbuffered_aoi"] is True
    assert res["burnscar_feature_count"] == 1  # Outside burn scar excluded!
    assert 40.0 < res["burnscar_on_peat_pct"] < 60.0  # Split right down the middle by peat!
    assert res["burnscars_within_canal_proximity_area_pct"] > 30.0
    assert res["prims_to_mcd64a1_2015_2019_ratio"] > 1.0


def test_module_03_runs_offline_on_real_staged_jambi_data_strict_json(tmp_path: Path) -> None:
    if not (REPO_ROOT / "data" / "climate" / "historical_climate_fire.parquet").exists():
        pytest.skip("Bundled Jambi climate data not present.")

    m03_run = _load("m03_run", "run.py")
    out_dir = tmp_path / "m03_out"
    rc = m03_run.main(["--output-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "climate_anomalies_monthly.parquet").exists()

    nprt_data = json.loads((out_dir / "nprt_longevity_summary.json").read_text(encoding="utf-8"))
    assert "near_term_establishment" in nprt_data["cmip6_longevity"]["indicators"]["hd35"]["scenarios"]["ssp585"]
    assert nprt_data["cmip6_longevity"]["indicators"]["hd35"]["units"] == "days"

    twin = json.loads((out_dir / "twin_track_report.json").read_text(encoding="utf-8"))
    assert twin["claim"]["compliance_level"] == "forensic_signal"
    ff = twin["claim"]["metrics"]["fire_forensics"]
    assert np.isclose(
        ff["drought_coincident_burned_ha"]
        + ff["transitional_dry_burned_ha"]
        + ff["non_drought_burned_ha"]
        + ff["indeterminate_spi_burned_ha"],
        ff["total_burned_ha_observed"],
        atol=0.05,
    )
    check_ids = {c["check_id"] for c in twin["stress_test"]["checks"]}
    assert {
        "ST-03-EL-NINO-REPLAY",
        "ST-03-MONITORING-PERIOD-BURN-GUARD",
        "ST-03-ARSON-VS-NATURAL-FIRE",
        "ST-03-SSP585-TAIL-RISK",
        "ST-03-CMIP6-BASELINE-BIAS",
        "ST-03-PRECIP-SOURCE-DRIFT",
        "ST-03-FIRE-DATA-COMPLETENESS",
    }.issubset(check_ids)
