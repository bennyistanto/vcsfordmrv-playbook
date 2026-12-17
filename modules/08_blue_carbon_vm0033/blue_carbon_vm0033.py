"""Coastal Blue Carbon (Verra VM0033 v2.1), IPCC Ch. 4 Coastal Wetlands, Coastal Squeeze & SD VISta math.

Anchors on Verra VCS Version 5 + VM0033 (v2.1 Methodology for Tidal Wetland and Seagrass Restoration)
+ IPCC (2014) 2013 Wetlands Supplement Chapter 4 (Coastal Wetlands: Tables 4.3, 4.4, 4.12, 4.14)
+ IPCC AR6 Regional Sea-Level Rise + Verra CCB Standards (Third Edition) + SD VISta (v1.0).

NOTE (`screening_proxy` ONLY):
- Demonstrates 100% cross-continent portability outside Indonesia (Kwale / Gazi Bay, Kenya,
  `EPSG:32737`) using open global data (ESA WorldCover, USGS Global Mangrove, JRC GSW, HLS,
  Sentinel-1, GEM-15/COPDEM, WorldPop Kenya, World Bank CCKP CMIP6).
- Satellite mangrove maps and IPCC Ch. 4 defaults are strictly `screening_proxy`. Issuance-ready
  VM0033 crediting requires 1 m field soil cores, allochthonous mineral-sediment testing, porewater
  salinity logs (>18 ppt vs <18 ppt CH4), local allometric plots, tide-gauge datum ties, KFS CFA
  legal tenure, and verified SD VISta household impact surveys.
"""

from __future__ import annotations

from typing import Any


def compute_vm0033_screening_carbon_budget(
    *,
    mangrove_area_ha: float,
    restorable_intertidal_ha: float,
    bc_params: dict[str, Any],
    allochthonous_deduction_pct: float | None = None,
) -> dict[str, Any]:
    """Compute IPCC (2014) Ch. 4 Coastal Wetlands & VM0033 v2.1 RESTORATION-ONLY screening carbon budget.

    Key Verra VM0033 v2.1 & IPCC Ch. 4 guardrails:
    - VM0033 v2.1 covers tidal wetland RESTORATION/creation ONLY; existing intact mangroves (`mangrove_area_ha`)
      are non-additional baseline stock (avoided conversion requires VM0007 or future VM0033 v3.0).
    - IPCC Table 4.12 soil removal = 1.62 tC/ha/yr (5.94 tCO2/ha/yr) minus VM0033 %C_alloch placeholder (25%).
    - IPCC Table 4.4 AGB growth * Table 4.2 CF (0.451) * 44/12: 16.37 (Tropical Wet) vs 5.46 (Tropical Dry) tCO2/ha/yr.
    - VM0033 v2.1 saline (>18 ppt) CH4 = 0.308 tCO2e/ha/yr (0.011 t CH4/ha/yr * 28; IPCC Table 4.14 = 0.0);
      IPCC Table 4.14 brackish (<18 ppt) CH4 = 5.42 tCO2e/ha/yr (193.7 kg CH4/ha/yr * 28 / 1000).
    - NO zero-clamping: if CH4 exceeds CO2 removals in a stratum, net GHG balance is negative (net source).
    """
    soil_gross = float(bc_params.get("ipcc_mangrove_soil_seq_tco2_ha_yr", 5.94))
    agb_wet = float(bc_params.get("ipcc_mangrove_agb_wet_tco2_ha_yr", 16.37))
    agb_dry = float(bc_params.get("ipcc_mangrove_agb_dry_tco2_ha_yr", 5.46))
    alloc_pct = float(
        allochthonous_deduction_pct
        if allochthonous_deduction_pct is not None
        else bc_params.get("illustrative_allochthonous_deduction_pct", 25.0)
    )
    ch4_saline = float(bc_params.get("vm0033_saline_ch4_tco2e_ha_yr", 0.308))
    ch4_brackish = float(bc_params.get("ipcc_brackish_ch4_tco2e_ha_yr", 5.42))

    soil_autochthonous = soil_gross * (1.0 - alloc_pct / 100.0)

    # Restoration-only VM0033 v2.1 net rates (unclamped — net CH4 source stays negative!)
    net_rest_wet_saline_ha = (soil_autochthonous + agb_wet) - ch4_saline
    net_rest_wet_brackish_ha = (soil_autochthonous + agb_wet) - ch4_brackish
    net_rest_dry_saline_ha = (soil_autochthonous + agb_dry) - ch4_saline
    net_rest_dry_brackish_ha = (soil_autochthonous + agb_dry) - ch4_brackish

    annual_saline_wet = restorable_intertidal_ha * net_rest_wet_saline_ha
    annual_brackish_wet = restorable_intertidal_ha * net_rest_wet_brackish_ha
    annual_saline_dry = restorable_intertidal_ha * net_rest_dry_saline_ha
    annual_brackish_dry = restorable_intertidal_ha * net_rest_dry_brackish_ha

    brackish_haircut_pct = (
        round(100.0 * (annual_saline_wet - annual_brackish_wet) / max(annual_saline_wet, 1e-6), 1)
        if annual_saline_wet > 0
        else 0.0
    )

    return {
        "compliance_level": "screening_proxy",
        "vm0033_v2_1_scope": "restoration_only_excluding_existing_intact_mangroves",
        "existing_mangrove_baseline_stock_ha": round(mangrove_area_ha, 2),
        "restorable_intertidal_ha": round(restorable_intertidal_ha, 2),
        "gross_soil_seq_tco2_ha_yr": round(soil_gross, 2),
        "illustrative_allochthonous_deduction_pct": round(alloc_pct, 1),
        "autochthonous_soil_seq_tco2_ha_yr": round(soil_autochthonous, 2),
        "restored_agb_wet_tco2_ha_yr": round(agb_wet, 2),
        "restored_agb_dry_tco2_ha_yr": round(agb_dry, 2),
        "saline_ch4_tco2e_ha_yr": round(ch4_saline, 3),
        "brackish_ch4_tco2e_ha_yr": round(ch4_brackish, 2),
        "annual_saline_tco2e_yr": round(annual_saline_wet, 1),
        "annual_brackish_tco2e_yr": round(annual_brackish_wet, 1),
        "annual_dry_climate_saline_tco2e_yr": round(annual_saline_dry, 1),
        "annual_dry_climate_brackish_tco2e_yr": round(annual_brackish_dry, 1),
        "brackish_salinity_haircut_pct": brackish_haircut_pct,
        "note": (
            "NOTE (screening_proxy): VM0033 v2.1 covers tidal wetland RESTORATION only; existing intact mangroves "
            "are non-additional baseline stock (avoided conversion requires VM0007 or future VM0033 v3.0). "
            "Allochthonous deduction (25% placeholder) and IPCC Ch. 4 defaults (Tables 4.2, 4.4, 4.12, 4.14; BGB omitted "
            "conservatively) cannot substitute for 1 m field soil cores, LOI/d13C allochthonous tests, and salinity logs."
        ),
    }


def evaluate_blue_carbon_stress_tests(
    *,
    aoi_summary: dict[str, Any],
    budget: dict[str, Any],
    climate_summary: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build all 6 Adversarial Twin-Track Red-Team Stress-Tests (`ST-08-*`) for VM0033 + CCB + SD VISta."""
    st_cfg = cfg.get("stress_test", {})
    max_squeeze_pct = float(st_cfg.get("max_coastal_squeeze_risk_pct", 40.0))

    checks: list[dict[str, Any]] = []
    flags: list[str] = []

    # 1. Mandatory Field Soil Core & Salinity Gate
    checks.append(
        {
            "check_id": "ST-08-NO-SOIL-CORES-OR-SALINITY-LOGS",
            "attack_vector": "Attempting VM0033 v2.1 Blue Carbon issuance from satellite mangrove maps and IPCC Ch. 4 defaults without 1 m soil cores, allochthonous tests, and porewater salinity logs",
            "status": "FAIL",
            "observed_value": {
                "field_soil_cores_ingested": False,
                "porewater_salinity_logs_ingested": False,
                "tide_gauge_datum_tied": False,
            },
            "threshold": {"soil_cores_and_salinity_required_for_vm0033": True},
            "interpretation": (
                "70-85% of tropical mangrove carbon sits belowground in anaerobic intertidal sediments. "
                "Without 1 m field soil cores (bulk density, %OC, allochthonous mineral fraction) and seasonal "
                "salinity monitoring, all VM0033 sequestration totals remain strictly screening_proxy."
            ),
        }
    )
    flags.append(
        "[ST-08-NO-SOIL-CORES-OR-SALINITY-LOGS] Collect stratified 1 m mangrove soil cores, allochthonous tests, and seasonal porewater salinity logs prior to VM0033 validation."
    )

    # 2. Allochthonous Deduction & Brackish (<18 ppt) CH4 Sensitivity (IPCC Table 4.14 & VM0033 v2.1)
    haircut_pct = float(budget.get("brackish_salinity_haircut_pct", 0.0))
    st2_status = "FAIL" if haircut_pct >= 35.0 else ("WARN" if haircut_pct >= 15.0 else "PASS")
    checks.append(
        {
            "check_id": "ST-08-ALLOCHTHONOUS-AND-SALINITY-SENSITIVITY",
            "attack_vector": "Ignoring VM0033 %C_alloch deduction or misclassifying estuarine brackish (<18 ppt: 5.42 tCO2e/ha/yr, IPCC Table 4.14) zones as marine saline (>18 ppt: 0.308 tCO2e/ha/yr)",
            "status": st2_status,
            "observed_value": {
                "illustrative_allochthonous_deduction_pct": budget["illustrative_allochthonous_deduction_pct"],
                "annual_saline_tco2e_yr": budget["annual_saline_tco2e_yr"],
                "annual_brackish_tco2e_yr": budget["annual_brackish_tco2e_yr"],
                "annual_dry_climate_saline_tco2e_yr": budget["annual_dry_climate_saline_tco2e_yr"],
                "brackish_salinity_haircut_pct": haircut_pct,
            },
            "threshold": {"warn_brackish_haircut_pct": 15.0, "fail_brackish_haircut_pct": 35.0},
            "interpretation": (
                f"On VM0033 v2.1 restoration scope ({budget['restorable_intertidal_ha']:.0f} ha), applying IPCC Table 4.14 brackish CH4 "
                f"(5.42 vs 0.308 tCO2e/ha/yr) reduces net removals by {haircut_pct:.1f}% ({budget['annual_saline_tco2e_yr']:,.0f} -> "
                f"{budget['annual_brackish_tco2e_yr']:,.0f} tCO2e/yr; Tropical Dry climate drops saline further to {budget['annual_dry_climate_saline_tco2e_yr']:,.0f} tCO2e/yr). "
                "Estuarine inflows (Kidogoweni & Mkurumuji rivers) require wet-season salinity stratification."
            ),
        }
    )
    if st2_status != "PASS":
        flags.append(
            "[ST-08-ALLOCHTHONOUS-AND-SALINITY-SENSITIVITY] Stratify estuarine freshwater inflow zones (<18 ppt) separately from marine fringe (>18 ppt) in VM0033."
        )

    # 3. Sea-Level Rise (+0.48 m SSP5-8.5 by 2065) & Coastal Squeeze Risk
    squeeze_pct = float(aoi_summary.get("coastal_squeeze_risk_pct", 0.0))
    st3_status = "FAIL" if squeeze_pct >= max_squeeze_pct else ("WARN" if squeeze_pct >= 15.0 else "PASS")
    checks.append(
        {
            "check_id": "ST-08-SLR-COASTAL-SQUEEZE-2065",
            "attack_vector": "Sea-level rise (+0.34 m SSP2-4.5 to +0.48 m SSP5-8.5 by 2065) drowning intertidal mangroves where steep GEM-15 terrain or built-up settlements block landward migration",
            "status": st3_status,
            "observed_value": {
                "coastal_squeeze_risk_pct": squeeze_pct,
                "low_lying_accommodation_ha": aoi_summary.get("accommodation_space_ha", 0.0),
                "slr_ssp585_2065_m": cfg.get("blue_carbon_parameters", {}).get("slr_ssp585_2065_m", 0.48),
            },
            "threshold": {"max_coastal_squeeze_risk_pct": max_squeeze_pct},
            "interpretation": (
                f"{squeeze_pct:.1f}% of the coastal mangrove buffer encounters steep inland terrain (>=5 deg) or built-up "
                "infrastructure blocking landward migration under +0.48 m 2065 sea-level rise. VM0033 permanence requires "
                "surface elevation table (SET) accretion monitoring vs. local relative sea-level rise."
            ),
        }
    )
    if st3_status != "PASS":
        flags.append(
            "[ST-08-SLR-COASTAL-SQUEEZE-2065] Install Rod Surface Elevation Tables (RSETs) & secure inland migration buffers against 2065 sea-level rise."
        )

    # 4. Intertidal Tide-Stage Aliasing in Optical & SAR Composites
    checks.append(
        {
            "check_id": "ST-08-TIDAL-STAGE-AND-EO-CONFOUNDING",
            "attack_vector": "Comparing seasonal median HLS/Sentinel-1 composites acquired at different Indian Ocean tide heights (~3.5 m spring tidal range in Kwale), mimicking mangrove gain/loss",
            "status": "WARN",
            "observed_value": {
                "tide_synchronized_imagery": False,
                "kwale_spring_tidal_range_m": 3.5,
            },
            "threshold": {"low_tide_window_filtering_recommended": True},
            "interpretation": (
                "Gazi and Funzi Bays experience ~3.5 m spring tidal ranges. Median composites without astronomical tide-stage "
                "filtering confound submerged mudflats and low-stature saplings with permanent water, requiring low-tide scene filtering."
            ),
        }
    )

    # 5. GlobalFallback Blind Spot: Kenya Forest Service CFA Tenure, Climate Change (Carbon Markets) Regulations 2024 Reg. 29, CCB Gold & SD VISta
    checks.append(
        {
            "check_id": "ST-08-GLOBAL-FALLBACK-CFA-AND-SDVISTA",
            "attack_vector": "Operating in GlobalFallback mode without Kenya Forest Service (KFS) CFA agreements, Kenya Carbon Markets Regulations 2024 (Reg. 29 >=40% benefit-sharing), or verified SD VISta / CCB Gold baselines",
            "status": "FAIL",
            "observed_value": {
                "adapter_mode": "global_fallback_kenya_open_data",
                "worldpop_coastal_population_2024": aoi_summary.get("coastal_population_2024", 0.0),
                "kfs_cfa_agreement_ingested": False,
                "sd_vista_household_survey_ingested": False,
                "ccb_gold_biodiversity_survey_ingested": False,
            },
            "threshold": {"require_kfs_cfa_fpic_and_sdvista_surveys": True},
            "interpretation": (
                "Running cleanly on 100% open global data proves cross-continent portability outside Indonesia, "
                "but exposes the GlobalFallback ceiling: GIS population counts NEVER verify Community Forest Association "
                "(CFA) legal co-management under Kenya's Forest Conservation & Management Act, Kenya's Climate Change "
                "(Amendment) Act 2023 & Climate Change (Carbon Markets) Regulations 2024 (Reg. 29: >=40% mandatory community "
                "benefit-sharing for land-based projects on public/community land), CCB Gold biodiversity, or SD VISta SDG 1/13/14/15 claims."
            ),
        }
    )
    flags.append(
        "[ST-08-GLOBAL-FALLBACK-CFA-AND-SDVISTA] Verify KFS/CFA co-management agreements, Kenya Carbon Markets Regulations 2024 (Reg. 29 >=40% land-based benefit-sharing), and household SD VISta / CCB Gold surveys."
    )

    # 6. Full 40-Year CMIP6 Coastal Extremes (2040-2079: Mean Warming + Dry Spells + Heat Days)
    hd35_max = float(climate_summary.get("ssp585_horizon_2040_2079_hd35_delta_days", 0.0))
    cdd_max = float(climate_summary.get("ssp585_horizon_2040_2079_cdd_delta_days", 0.0))
    tas_max = float(climate_summary.get("ssp585_2060_2079_tas_delta_c", 0.0))
    st6_status = "FAIL" if (hd35_max >= 40.0 or cdd_max >= 12.0 or tas_max >= 3.0) else ("WARN" if (hd35_max >= 10.0 or cdd_max >= 5.0 or tas_max >= 1.5) else "PASS")
    checks.append(
        {
            "check_id": "ST-08-CMIP6-40YR-COASTAL-EXTREMES",
            "attack_vector": "40-year CMIP6 coastal warming (tas), heatwaves (HD35), and dry spells (CDD) across 2040-2079 under AFOLU NPRT v5",
            "status": st6_status,
            "observed_value": {
                "ssp585_2040_2059_tas_delta_c": climate_summary.get("ssp585_2040_2059_tas_delta_c"),
                "ssp585_2060_2079_tas_delta_c": round(tas_max, 2),
                "ssp585_horizon_max_hd35_delta_days": round(hd35_max, 2),
                "ssp585_horizon_max_cdd_delta_days": round(cdd_max, 2),
            },
            "threshold": {"warn_tas_delta_c": 1.5, "fail_tas_delta_c": 3.0, "fail_hd35_delta_days": 40.0},
            "interpretation": (
                f"Ocean-moderated Kwale shows minimal >35C extreme-day shift ({hd35_max:+.1f} d) and slight dry-spell shortening "
                f"({cdd_max:+.1f} d), but SSP5-8.5 still drives {tas_max:+.2f} C mean coastal warming by 2060-2079, raising "
                "evaporative demand and compounding +0.48 m sea-level rise risk under AFOLU NPRT v5."
            ),
        }
    )

    return checks, flags
