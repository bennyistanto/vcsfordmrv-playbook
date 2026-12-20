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
from scipy import stats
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

    spi3 = hist.compute_gamma_spi(precip, months, scale_months=3, years=years, baseline_end_year=2022, min_fit_years=15)
    spi12 = hist.compute_gamma_spi(precip, months, scale_months=12, years=years, baseline_end_year=2022, min_fit_years=15)
    assert spi3[182] <= -1.5
    assert np.isfinite(spi12[-1])

    # Negative precipitation must raise ValueError
    bad_pr = precip.copy()
    bad_pr.iloc[5] = -2.0
    with pytest.raises(ValueError, match="negative values"):
        hist.compute_gamma_spi(bad_pr, months, scale_months=3)


def test_spi_short_baseline_raises_and_zero_rain_follows_sci() -> None:
    """M35-13: a short baseline must fail loudly; M35-12: zero handling per SCI fitSCI."""
    hist = _load("m03_hist", "historical_forensics.py")
    rng = np.random.default_rng(5)
    n_years = 31
    months = pd.Series([(i % 12) + 1 for i in range(12 * n_years)])
    years = pd.Series([1990 + i // 12 for i in range(12 * n_years)])
    precip = pd.Series(rng.gamma(2.0, 40.0, size=12 * n_years))

    # 10 baseline years (1990-1999) < 30 -> raise; explicit opt-in falls back and records the months
    with pytest.raises(ValueError, match="min_fit_years"):
        hist.compute_gamma_spi(precip, months, scale_months=1, years=years, baseline_end_year=1999)
    hist.SPI_FIT_FALLBACK_MONTHS.clear()
    hist.compute_gamma_spi(precip, months, scale_months=1, years=years, baseline_end_year=1999, allow_short_baseline=True)
    assert hist.SPI_FIT_FALLBACK_MONTHS == set(range(1, 13))
    hist.SPI_FIT_FALLBACK_MONTHS.clear()

    # Zero months: with n = 30 baseline values and n_p = 3 zeros, H(0) = (n_p + 1) / (2 (n + 1)) = 4/62
    jan = np.where(months == 1)[0]
    precip.iloc[jan[:3]] = 0.0
    spi1 = hist.compute_gamma_spi(precip, months, scale_months=1, years=years, baseline_end_year=2019)
    assert np.isclose(spi1[jan[0]], stats.norm.ppf(4.0 / 62.0), atol=1e-9)


def test_parcel_fire_frequency_uses_parcel_plus_buffer_not_aoi(tmp_path: Path) -> None:
    """M35-05: fire frequency is measured on project parcels plus a buffer, with lower-bound years."""
    import rasterio
    from rasterio.transform import from_origin

    hist = _load("m03_hist", "historical_forensics.py")
    years = [2001, 2002, 2003, 2004]
    h = w = 20
    bands, names = [], []
    for y in years:
        burn = np.zeros((h, w), dtype=np.uint8)
        fs = np.full((h, w), 7, dtype=np.uint8)  # Aug/Sep/Oct all mapped
        if y == 2002:
            burn[0:2, 0:2] = 1  # far corner: outside the project zone
        if y == 2003:
            burn[9:11, 9:11] = 1  # 4 pixels at the parcel centre
        if y == 2004:
            fs[:, :] = 1  # Sep and Oct unmapped -> lower bound
        bands += [burn, fs]
        names += [f"burn_{y}", f"fsvalid_{y}"]
    path = tmp_path / "stack.tif"
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=len(bands), dtype="uint8",
                       crs="EPSG:32748", transform=from_origin(0.0, 2000.0, 100.0, 100.0)) as dst:
        for i, (b, n) in enumerate(zip(bands, names), start=1):
            dst.write(b, i)
            dst.set_band_description(i, n)
    parcels = gpd.GeoDataFrame(
        {"parcel_id": ["P1", "X1"], "role": ["project_area", "excluded_peat"]},
        geometry=[box(800.0, 800.0, 1200.0, 1200.0), box(0.0, 1800.0, 200.0, 2000.0)],
        crs="EPSG:32748",
    )
    out = hist.analyze_parcel_fire_frequency(path, parcels, contagion_buffer_m=100.0)
    pz = out["project_zone"]
    assert out["project_parcel_ids"] == ["P1"]
    assert pz["years_evaluated"] == 4 and pz["burn_years"] == [2003]
    assert pz["fire_return_frequency_pct_years"] == 25.0 and pz["mean_return_interval_years"] == 4.0
    # 4 burned pixels (4 ha) of a 36 ha zone (400 m parcel + 100 m buffer, rasterised on whole pixels here)
    assert np.isclose(pz["max_burned_ha"], 4.0, atol=0.05)
    assert pz["lower_bound_years_fire_season_unmapped"] == [2004]
    x1 = next(p for p in out["parcels"] if p["parcel_id"] == "X1")
    assert x1["parcel_only"]["burn_years"] == [2002]  # the excluded parcel's fire stays out of the project zone


def test_el_nino_years_follow_noaa_cpc_roni_episode_rule(tmp_path: Path) -> None:
    """El Nino years come from the bundled CPC table: > +0.5 C for >= 5 overlapping seasons, JJA-SON."""
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from vcsdmrv.enso import el_nino_fire_season_years, resolve_el_nino_years

    assert el_nino_fire_season_years("noaa_cpc_roni") == [2002, 2004, 2006, 2009, 2015, 2018, 2023]
    assert el_nino_fire_season_years("noaa_cpc_oni") == [2002, 2004, 2006, 2009, 2014, 2015, 2018, 2019, 2023]
    assert resolve_el_nino_years([2015])[0] == [2015]

    seasons = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]
    rows = []
    for y, warm in ((2001, range(6, 10)), (2002, range(6, 11))):  # 4 warm seasons vs 5 warm seasons
        for i, s in enumerate(seasons):
            v = 0.8 if i in warm else 0.0
            rows.append({"year": y, "season": s, "center_month": i + 1, "oni_anom_c": v, "roni_anom_c": v})
    csv = tmp_path / "enso.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    assert el_nino_fire_season_years("noaa_cpc_roni", csv_path=csv) == [2002]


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
        hist.analyze_historical_climate_and_fire(df_hist, aoi_total_area_ha=0.0, allow_short_spi_baseline=True)

    summary = hist.analyze_historical_climate_and_fire(df_hist, aoi_total_area_ha=40000.0, allow_short_spi_baseline=True)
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
    summary = hist.analyze_historical_climate_and_fire(
        df_hist, aoi_total_area_ha=40000.0, monitoring_start="2017-01", allow_short_spi_baseline=True
    )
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

    # M35-16: observed baseline matches the CCKP 1995-2014 window when the 1981+ reference is bundled
    obs = twin["claim"]["metrics"]["observed_baseline_cmip6_window"]
    if (REPO_ROOT / "data" / "climate" / "climate_reference_1981.parquet").exists():
        assert obs["period"] == "1995-2014" and obs["matches_cmip6_window"] is True
        assert twin["claim"]["metrics"]["monitoring_period"]["spi_vpd_baseline_years"] == "1981-2023"
    # M35-06: one drought rule; the burn guard reports the SPI-or-VPD count
    guard = {c["check_id"]: c for c in twin["stress_test"]["checks"]}["ST-03-MONITORING-PERIOD-BURN-GUARD"]
    mon = twin["claim"]["metrics"]["monitoring_period"]
    assert guard["observed_value"]["monitoring_drought_months_spi_or_vpd_rule"] == mon["drought_months_spi_or_vpd_rule"]
    assert twin["claim"]["metrics"]["el_nino_replay"]["el_nino_years_requested"] == [2002, 2004, 2006, 2009, 2015, 2018, 2023]
    # M35-05: the fire tier rests on project parcels plus buffer when the burn stack is bundled
    if (REPO_ROOT / "data" / "climate" / "mcd64a1_annual_burn_stack.tif").exists():
        pff = twin["claim"]["metrics"]["parcel_fire_frequency"]
        assert pff is not None and pff["project_zone"]["years_evaluated"] == 25
        assert pff["project_parcel_ids"] == ["JAMBI-ARR-01", "JAMBI-ARR-02"]


def test_viirs_burned_area_crosscheck_totals_and_one_sided_years() -> None:
    hist = _load("m03_hist", "historical_forensics.py")
    df = pd.DataFrame(
        {
            "year": [2012, 2013, 2013, 2014, 2015, 2016],
            "mcd64a1_burned_ha": [99.0, 10.0, 5.0, 0.0, 20.0, np.nan],
            "vnp64a1_burned_ha": [99.0, 12.0, 0.0, 7.0, 0.0, 0.0],
        }
    )
    out = hist._viirs_burned_area_crosscheck(df)
    assert out["years"] == [2013, 2016]  # 2012 left out: VNP64A1 starts March 2012
    assert out["mcd64a1_total_ha"] == 35.0 and out["vnp64a1_total_ha"] == 19.0
    assert out["vnp64a1_to_mcd64a1_ratio"] == round(19.0 / 35.0, 3)
    assert out["years_burned_only_in_vnp64a1"] == [2014]
    assert out["years_burned_only_in_mcd64a1"] == [2015]
    assert hist._viirs_burned_area_crosscheck(df.drop(columns="vnp64a1_burned_ha")) is None


def test_firms_active_fire_filters_confidence_type_and_keeps_empty_archive_years() -> None:
    hist = _load("m03_hist", "historical_forensics.py")
    firms = pd.DataFrame(
        {
            "acq_date": ["2012-03-01", "2012-03-02", "2013-09-01", "2013-09-02", "2013-09-03", "2015-10-01"],
            "confidence": ["n", "l", "h", "n", "n", "h"],
            "type": [0, 0, 0, 2, 0, 0],
        }
    )
    firms.attrs["firms_archive_years"] = "2012-2016"  # 2014 and 2016 have no detections at all
    monthly = pd.DataFrame({"year": [2012, 2013, 2014, 2015, 2016], "mcd64a1_burned_ha": [0.0, 5.0, 3.0, 0.0, np.nan]})
    out = hist.analyze_firms_active_fire(firms, monthly)
    assert out["years"] == [2012, 2016]
    assert out["detections_all"] == 6
    assert out["detections_used"] == 4  # one low-confidence and one type-2 (static source) row dropped
    assert [r["viirs_375m_detections"] for r in out["annual"]] == [1, 2, 0, 1, 0]
    assert out["years_with_detections_but_no_mcd64a1_burn"] == [2012, 2015]
    assert out["years_with_mcd64a1_burn_but_no_detections"] == [2014]  # 2016 MODIS is NaN (unmapped)
    assert out["peak_year"] == 2013
    assert hist.analyze_firms_active_fire(None, monthly) is None
