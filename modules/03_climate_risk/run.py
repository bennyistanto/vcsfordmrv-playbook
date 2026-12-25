"""CLI & Python orchestrator for Module 03: Historical Climate, Fire and CMIP6 & AFOLU NPRT hazard screening evidence.

Runs 100% offline against bundled Jambi `data/` by default:
1. Past-to-Present Attribution (2000-2025 ERA5-Land, CHIRPS v3, MODIS MCD64A1 (VIIRS VNP64A1 cross-check) + AOI-clipped PRIMS
   burn scars & canals): computes Magnus-Tetens VPD, baseline-fitted Gamma-MLE SPI-3/SPI-12,
   El Nino replay, complete-year fire rates, and MECE 4-way fire attribution.
2. Present-to-2065+ Longevity Stress-Test (World Bank CCKP CMIP6 `cmip6-x0.25`):
   evaluates near-term establishment (`2020-2039`), mid-longevity (`2040-2059`), and end-of-longevity
   (`2060-2079`) across `SSP2-4.5` & `SSP5-8.5` (`p10`, `median`, `p90`) and generates fail-closed
   screening tiers for Fire, Drought/Heat, and Extreme Rainfall/Flood risk.
3. Emits RFC-8259 strict JSON claim and stress-test outputs + enriched monthly climate Parquet.

NOTE:
- Tagged `compliance_level = "forensic_signal"`. Official buffer pool percentages must be
  calculated in the Verra Project Hub AFOLU Non-Permanence Risk Assessment Calculator.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import geopandas as gpd
import pandas as pd
import yaml
from shapely.geometry import box

from vcsdmrv.catalog import DataCatalog
from vcsdmrv.schemas import build_twin_track_envelope


def _load_sibling(name: str, filename: str):
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _bbox_area_ha(bbox_wgs84: list[float], equal_area_crs: str = "EPSG:6933") -> float:
    """Compute exact AOI bounding-box area in hectares using an equal-area CRS (never degrees)."""
    gdf = gpd.GeoDataFrame(geometry=[box(*bbox_wgs84)], crs="EPSG:4326").to_crs(equal_area_crs)
    return float(gdf.geometry.area.iloc[0] / 10000.0)


def run_module_03(
    *,
    project_id: str,
    historical_climate_df: pd.DataFrame,
    reference_climate_df: pd.DataFrame | None = None,
    cmip6_cckp_df: pd.DataFrame,
    aoi_total_area_ha: float,
    aoi_bbox_wgs84: list[float] | None = None,
    equal_area_crs: str = "EPSG:6933",
    local_metric_crs: str = "EPSG:32748",
    project_start_year: int = 2024,
    longevity_years: int = 40,
    monitoring_start: str = "2024-01",
    monitoring_end: str = "2025-12",
    el_nino_years: list[int] | tuple[int, ...] | None = None,
    el_nino_years_source: str = "",
    ssp_scenarios: list[str] | tuple[str, ...] = ("ssp245", "ssp585"),
    socio_layers_gdf: gpd.GeoDataFrame | None = None,
    prims_peat_gdf: gpd.GeoDataFrame | None = None,
    klhk_peat_gdf: gpd.GeoDataFrame | None = None,
    coastal_sea_level_applicable: bool = False,
    output_dir: Path | None = None,
    burn_stack_path: Path | None = None,
    project_parcels_gdf: gpd.GeoDataFrame | None = None,
    fire_contagion_buffer_m: float = 1000.0,
    firms_active_fire_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Execute Module 03 Historical Climate, Fire and CMIP6 & NPRT v5.0 pipeline."""
    hist_mod = _load_sibling("m03_hist", "historical_forensics.py")
    nprt_mod = _load_sibling("m03_nprt", "nprt_longevity.py")

    hist_summary = hist_mod.analyze_historical_climate_and_fire(
        historical_climate_df,
        aoi_total_area_ha=aoi_total_area_ha,
        aoi_bbox_wgs84=aoi_bbox_wgs84,
        monitoring_start=monitoring_start,
        monitoring_end=monitoring_end,
        el_nino_years=el_nino_years,
        el_nino_years_source=el_nino_years_source,
        reference_df=reference_climate_df,
        socio_layers_gdf=socio_layers_gdf,
        prims_peat_gdf=prims_peat_gdf,
        klhk_peat_gdf=klhk_peat_gdf,
        equal_area_crs=equal_area_crs,
        local_metric_crs=local_metric_crs,
    )

    import dataclasses

    hist_summary = dataclasses.replace(
        hist_summary, firms_active_fire=hist_mod.analyze_firms_active_fire(firms_active_fire_df, hist_summary.monthly_df)
    )
    if burn_stack_path is not None and project_parcels_gdf is not None and len(project_parcels_gdf):

        hist_summary = dataclasses.replace(
            hist_summary,
            parcel_fire_frequency=hist_mod.analyze_parcel_fire_frequency(
                burn_stack_path, project_parcels_gdf, contagion_buffer_m=fire_contagion_buffer_m
            ),
        )

    longevity = nprt_mod.summarize_cmip6_longevity(
        cmip6_cckp_df,
        project_start_year=project_start_year,
        longevity_years=longevity_years,
        scenarios=ssp_scenarios,
    )
    nprt_profile = nprt_mod.draft_nprt_v5_natural_risk_profile(
        hist_summary,
        longevity,
        coastal_sea_level_applicable=coastal_sea_level_applicable,
    )
    stress_checks = nprt_mod.run_climate_stress_tests(hist_summary, longevity)

    vvb_flags = [
        f"[{c['check_id']}] {c['interpretation']}"
        for c in stress_checks
        if c["status"] in ("WARN", "FAIL")
    ]

    hl = longevity["headlines"]
    fire_tier = nprt_profile["natural_risk_tiers"]["fire_risk"]["tier"]
    clim_tier = nprt_profile["natural_risk_tiers"]["future_climate_drought_heat_40yr"]["tier"]
    flood_tier = nprt_profile["natural_risk_tiers"]["extreme_rainfall_flood_risk"]["tier"]

    spi_fallback = sorted(hist_mod.SPI_FIT_FALLBACK_MONTHS)
    assumptions = [
        "SPI-3 and SPI-12 fitted via per-calendar-month Gamma MLE on pre-monitoring CHIRPS v3 (daily RNL, summed to months) reference years "
        f"({hist_summary.monitoring_period_summary.get('spi_vpd_baseline_years')}, "
        f"{hist_summary.monitoring_period_summary.get('spi_vpd_climatology_source')}); the VPD z-score climatology uses the same years"
        + (
            f" (EXCEPT calendar months {spi_fallback}, where the baseline was too short and the fit fell back to all years, monitoring included)"
            if spi_fallback
            else ""
        )
        + "; zero-rain handling follows the SCI package fitSCI (p0 = n_p/(n+1), H(0) = (n_p+1)/(2(n+1))); each calendar month needs >= 30 baseline values (playbook choice) or the fit raises; probabilities clipped to [1e-4, 1-1e-4] (playbook choice). Drought rule everywhere: SPI-3 <= -1 OR VPD z >= 1. El Nino years: " + (str(hist_summary.el_nino_replay.get("el_nino_years_requested")) + " from " + str(hist_summary.el_nino_replay.get("el_nino_years_source"))) + ". VPD computed via Magnus-Tetens from monthly-mean ERA5-Land 2m T and Td (monthly averaging underestimates afternoon peak VPD via Jensen's inequality).",
        f"World Bank CCKP CMIP6 (0.25 deg) evaluated across 2020-2039 (establishment), 2040-2059 (mid), and 2060-2079 (conservative end-of-longevity bracket for the {project_start_year}-{project_start_year + longevity_years} window; 40-year minimum project longevity per VCS Standard v5.0 Sec 3.2.12).",
        "NOTE: Landscape climate/fire statistics aggregate the unbuffered upland-to-peat AOI; mapped peatlands (PRIMS BRGM + KLHK) are excluded from mineral-soil VM0047 project accounting in Module 01, so peat fires represent a risk of fire spreading from outside.",
        "NOTE: Outputs carry compliance_level='forensic_signal'; official non-permanence risk ratings (NPRT Procedure v5.0, 2025-12-16: minimum 12, overall above 60 fails, category caps; scored there) and unassessed NPRT categories (pests/disease, geological/subsidence, internal, external) must be scored in the Verra Project Hub.",
        "NOTE: Under VCS Program Definitions, human-ignited fires in Indonesia cannot automatically be classified as unavoidable natural reversals; proponent/partner clearing, negligence, or lapsed mitigation incurs avoidable-reversal liability.",
    ]

    twin_track = build_twin_track_envelope(
        module_id="03_climate_risk",
        project_id=project_id,
        compliance_level="forensic_signal",
        verra_clauses=[
            "NPRT-v5-Categories",
            "VCS-v5.0-3.2.12-Longevity-40yr",
            "NPRT-v5-Reversal-Attribution",
        ],
        claim_summary=(
            f"Dual-horizon climate & NPRT v5 screening complete over {hist_summary.total_months} historical months "
            f"({hist_summary.complete_fire_years} complete fire years) and 40-year CMIP6 brackets: "
            f"Fire Risk={fire_tier} (basis: {nprt_profile['natural_risk_tiers']['fire_risk']['basis']}; "
            f"AOI worst burn={hist_summary.el_nino_replay['worst_historical_burn_ha']:.1f} ha in "
            f"{hist_summary.el_nino_replay['worst_historical_burn_year']}, MECE non-drought share="
            f"{hist_summary.fire_forensics['non_drought_burn_share_pct']:.1f}%); "
            f"Drought/Heat={clim_tier}, Extreme Rainfall/Flood={flood_tier} "
            f"(SSP5-8.5 2060-2079 p90 hd35={hl.get('ssp585_end_hd35_p90')} d/yr, rx5day delta=+{hl.get('ssp585_end_rx5day_p90_delta_pct')}%)."
        ),
        claim_metrics={
            "aoi_total_area_ha": round(aoi_total_area_ha, 2),
            "historical_months": hist_summary.total_months,
            "missing_burn_months": hist_summary.missing_burn_months,
            "unmapped_burn_months_low_valid_data": hist_summary.unmapped_burn_months,
            "fire_season_unmapped_years": hist_summary.fire_season_unmapped_years,
            "complete_fire_years": hist_summary.complete_fire_years,
            "partial_fire_years": hist_summary.partial_fire_years,
            "monitoring_period": hist_summary.monitoring_period_summary,
            "el_nino_replay": hist_summary.el_nino_replay,
            "fire_forensics": hist_summary.fire_forensics,
            "spatial_burn_forensics": hist_summary.spatial_burn_forensics,
            "precip_source_agreement": hist_summary.precip_source_agreement,
            "observed_baseline_cmip6_window": hist_summary.observed_baseline_cmip6_window,
            "parcel_fire_frequency": hist_summary.parcel_fire_frequency,
            "viirs_burned_area_crosscheck": hist_summary.viirs_burned_area_crosscheck,
            "firms_viirs_375m_active_fire": hist_summary.firms_active_fire,
            "cmip6_longevity_headlines": hl,
            "nprt_screening_tiers": {
                "fire_risk": fire_tier,
                "future_climate_drought_heat_40yr": clim_tier,
                "extreme_rainfall_flood_risk": flood_tier,
                "sea_level_rise_risk": nprt_profile["natural_risk_tiers"]["sea_level_rise_risk"]["tier"],
            },
            "unassessed_nprt_categories": nprt_profile["unassessed_nprt_categories"],
        },
        assumptions=assumptions,
        stress_checks=stress_checks,
        vvb_priority_flags=vvb_flags,
    )

    nprt_report = {
        "project_id": project_id,
        "compliance_level": "forensic_signal",
        "historical_summary": {
            "monitoring_period": hist_summary.monitoring_period_summary,
            "el_nino_replay": hist_summary.el_nino_replay,
            "fire_forensics": hist_summary.fire_forensics,
            "spatial_burn_forensics": hist_summary.spatial_burn_forensics,
            "precip_source_agreement": hist_summary.precip_source_agreement,
            "observed_baseline_cmip6_window": hist_summary.observed_baseline_cmip6_window,
            "parcel_fire_frequency": hist_summary.parcel_fire_frequency,
            "viirs_burned_area_crosscheck": hist_summary.viirs_burned_area_crosscheck,
            "firms_viirs_375m_active_fire": hist_summary.firms_active_fire,
        },
        "cmip6_longevity": longevity,
        "nprt_v5_screening_profile": nprt_profile,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        hist_summary.monthly_df.to_parquet(
            output_dir / "climate_anomalies_monthly.parquet", compression="zstd", index=False
        )
        (output_dir / "nprt_longevity_summary.json").write_text(
            json.dumps(nprt_report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        (output_dir / "twin_track_report.json").write_text(
            json.dumps(twin_track, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    return {
        "monthly_df": hist_summary.monthly_df,
        "nprt_report": nprt_report,
        "twin_track": twin_track,
    }


def _read_firms(path: Path | None) -> pd.DataFrame | None:
    """Read the staged FIRMS parquet and carry its archive year span (schema metadata) in `attrs`."""
    if not path:
        return None
    import pyarrow.parquet as pq

    df = pd.read_parquet(path)
    meta = pq.read_schema(path).metadata or {}
    if b"firms_archive_years" in meta:
        df.attrs["firms_archive_years"] = meta[b"firms_archive_years"].decode()
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Module 03: Historical Climate, Fire and CMIP6 & AFOLU NPRT v5.0."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config" / "project_template.yaml",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    catalog = DataCatalog(REPO_ROOT / cfg["data_mode"]["catalog_path"], repo_root=REPO_ROOT)
    res_order = [m for m in cfg["data_mode"].get("resolution_order", ["bundled"]) if m == "bundled"] or ["bundled"]

    def _bundled(ds_id: str) -> Path | None:
        try:
            return Path(catalog.resolve(ds_id, resolution_order=res_order).uri)
        except (FileNotFoundError, KeyError):
            return None

    hist_path = _bundled("climate_historical_fire")
    ref_path = _bundled("climate_reference_1981")
    burn_stack = _bundled("mcd64a1_annual_burn_stack")
    firms_path = _bundled("firms_viirs_snpp_375m")
    parcels_pq = REPO_ROOT / cfg["data_mode"]["outputs_dir"] / "01_boundaries_eligibility" / "validated_boundaries.parquet"
    cmip6_path = _bundled("climate_cmip6_cckp")
    if not hist_path or not cmip6_path:
        raise FileNotFoundError("Bundled historical climate and CCKP CMIP6 Parquet files are required in data/climate/.")

    socio_path = _bundled("socio_safeguards_layers")
    prims_path = _bundled("peatland_prims_brgm")
    klhk_path = _bundled("peatland_klhk_khg")

    bbox = cfg["aoi"]["bbox_wgs84"]
    eq_crs = cfg["aoi"]["equal_area_crs"]
    metric_crs = cfg["aoi"]["local_metric_crs"]
    aoi_ha = _bbox_area_ha(bbox, eq_crs)
    out_dir = args.output_dir or (
        REPO_ROOT / cfg["data_mode"]["outputs_dir"] / "03_climate_risk"
    )
    from vcsdmrv.enso import resolve_el_nino_years

    _en_years, _en_src = resolve_el_nino_years(cfg["stress_test"].get("el_nino_replay_years"))
    res = run_module_03(
        project_id=cfg["project"]["id"],
        historical_climate_df=pd.read_parquet(hist_path),
        reference_climate_df=pd.read_parquet(ref_path) if ref_path else None,
        cmip6_cckp_df=pd.read_parquet(cmip6_path),
        aoi_total_area_ha=aoi_ha,
        aoi_bbox_wgs84=bbox,
        equal_area_crs=eq_crs,
        local_metric_crs=metric_crs,
        project_start_year=int(str(cfg["time_windows"]["project_start_date"])[:4]),
        longevity_years=int(cfg["time_windows"]["nprt_longevity_years"]),
        monitoring_start=str(cfg["time_windows"]["monitoring_period_start"])[:7],
        monitoring_end=str(cfg["time_windows"]["monitoring_period_end"])[:7],
        el_nino_years=_en_years,
        el_nino_years_source=_en_src,
        ssp_scenarios=cfg["stress_test"]["ssp_scenarios"],
        socio_layers_gdf=gpd.read_parquet(socio_path) if socio_path else None,
        prims_peat_gdf=gpd.read_parquet(prims_path) if prims_path else None,
        klhk_peat_gdf=gpd.read_parquet(klhk_path) if klhk_path else None,
        output_dir=out_dir,
        burn_stack_path=burn_stack,
        project_parcels_gdf=gpd.read_parquet(parcels_pq) if parcels_pq.exists() else None,
        fire_contagion_buffer_m=float(cfg["stress_test"].get("fire_contagion_buffer_m", 1000.0)),
        firms_active_fire_df=_read_firms(firms_path),
    )
    print(json.dumps(res["twin_track"], indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
