"""Coastal Blue Carbon (Verra VM0033 v2.1), IPCC Ch. 4 Coastal Wetlands, Coastal Squeeze & SD VISta math.

Anchors on Verra VCS Version 5 + VM0033 v2.1 (Methodology for Tidal Wetland and Seagrass Restoration; active since
2023-09-04; a major revision, M0167, was in independent expert review as of December 2026 per the playbook audit)
+ IPCC (2014) 2013 Wetlands Supplement Chapter 4 (Coastal Wetlands: Tables 4.2, 4.4, 4.12, 4.14; inventory
comparison only) + IPCC AR6 Regional Sea-Level Rise + Verra CCB Standards (Third Edition) + SD VISta (v1.0).

NOTE (`screening_proxy` ONLY):
- Runs outside Indonesia (Kwale / Gazi Bay, Kenya, `EPSG:32737`) on open global data (ESA WorldCover, the
  USGS 2000 global mangrove map of Giri et al. 2011, JRC GSW, HLS, Sentinel-1, GEM-15/COPDEM, WorldPop Kenya,
  World Bank CCKP CMIP6).
- Satellite mangrove maps and default factors are strictly `screening_proxy`. Issuance-ready VM0033 crediting
  requires field soil cores, allochthonous carbon tests, porewater salinity logs, crown/vegetation cover
  mapping, local allometric plots, tide-gauge datum ties, KFS CFA legal tenure, and verified SD VISta surveys.
"""

from __future__ import annotations

from typing import Any

C_TO_CO2 = 44.0 / 12.0

# VM0033 v2.1 Sect. 8.1.4.2.3 Eq. 33: default SOC accumulation for tidal marsh and mangrove systems,
# -1.46 t C/ha/yr x 44/12 (median of Chmura et al. 2003), only at >= 50% crown or vegetation cover;
# < 15% cover = zero; 15-50% cover = linear interpolation; allochthonous deduction per Sect. 8.1.4.2.7 required.
# The project scenario uses the same procedures (Sect. 8.2.4.2.1). Sect. 8.1.4.2.3 also states IPCC emission
# factors may NOT be used for the SOC pool of tidal marsh and mangrove systems, so IPCC Table 4.12 (1.62 t C) is
# reported only as an inventory comparison.
VM0033_EQ33_SOC_TC_HA_YR = 1.46
VM0033_EQ33_FULL_COVER_PCT = 50.0
VM0033_EQ33_ZERO_COVER_PCT = 15.0
IPCC_T4_12_MANGROVE_SOC_TC_HA_YR = 1.62


def vm0033_eq33_cover_factor(cover_pct: float) -> float:
    """Share of the Eq. 33 default that applies at a given crown/vegetation cover (VM0033 v2.1 Sect. 8.1.4.2.3)."""
    if cover_pct >= VM0033_EQ33_FULL_COVER_PCT:
        return 1.0
    if cover_pct < VM0033_EQ33_ZERO_COVER_PCT:
        return 0.0
    return (cover_pct - VM0033_EQ33_ZERO_COVER_PCT) / (VM0033_EQ33_FULL_COVER_PCT - VM0033_EQ33_ZERO_COVER_PCT)


def assumed_cover_pct(year: float, years_to_15pct: float, years_to_50pct: float) -> float:
    """ASSUMED crown-cover trajectory of replanted / naturally regenerating mangroves (piecewise linear).

    0% at year 0, 15% at `years_to_15pct`, 50% at `years_to_50pct`, then held at 50% (enough for the full Eq. 33
    default). This is an illustrative assumption with no primary source in the playbook; VM0033 requires mapped
    crown/vegetation cover in each monitoring period.
    """
    if year <= 0:
        return 0.0
    if year <= years_to_15pct:
        return 15.0 * year / years_to_15pct
    if year <= years_to_50pct:
        return 15.0 + 35.0 * (year - years_to_15pct) / (years_to_50pct - years_to_15pct)
    return 50.0


def compute_vm0033_screening_carbon_budget(
    *,
    mangrove_area_ha: float,
    restorable_intertidal_ha: float,
    bc_params: dict[str, Any],
    allochthonous_deduction_pct: float | None = None,
) -> dict[str, Any]:
    """VM0033 v2.1 RESTORATION-ONLY screening budget with the Eq. 33 cover-gated soil default.

    - Scope: restoration of `restorable_intertidal_ha`; existing intact mangroves (`mangrove_area_ha`) are not
      credited in this screen (avoided conversion of intact mangroves is out of the VM0033 v2.1 restoration case
      modelled here).
    - Soil: Eq. 33 (1.46 t C/ha/yr x 44/12 = 5.35 tCO2/ha/yr) x cover factor x (1 - allochthonous deduction).
      The cover factor follows an ASSUMED trajectory (config `cover_trajectory`). Baseline soil removals on the
      unvegetated restorable area are taken as zero (< 15% cover).
    - AGB: IPCC Table 4.4 mangrove AGB growth x Table 4.2 CF (0.451) x 44/12: 16.37 (tropical wet, 9.9 t d.m.)
      vs 5.46 (tropical dry, 3.3 t d.m.) tCO2/ha/yr. IPCC derives these from forests of varying age, so they are
      not establishment-phase rates (audit M08-02). The playbook scales them by the same ASSUMED cover trajectory,
      min(1, cover / 50%), so a bare flat grows no biomass in year 0 and the full rate applies from 50% cover.
      This phasing is a playbook assumption with no primary source. VM0033 itself estimates tree biomass with
      CDM tools from field plots.
    - CH4 saline: VM0033 v2.1 Sect. 8.1.4.5.4 Eq. 60, 0.011 t CH4/ha/yr x GWP 28 = 0.308 tCO2e/ha/yr, usable where
      salinity average or low point > 18 ppt. (IPCC Table 4.14 gives 0 for salinity > 18 ppt; not used.)
    - CH4 brackish: IPCC Table 4.14 (< 18 ppt) 193.7 kg CH4/ha/yr x 28 / 1000 = 5.42 tCO2e/ha/yr, a SENSITIVITY
      only: VM0033 v2.1 has no default below 18 ppt (published values, models or field data, Sect. 8.1.4.5).
    - NO zero-clamping: if CH4 exceeds CO2 removals, the net balance is negative (net source).
    """
    eq33_tco2 = float(bc_params.get("vm0033_eq33_soc_tc_ha_yr", VM0033_EQ33_SOC_TC_HA_YR)) * C_TO_CO2
    ipcc_soil_tco2 = float(bc_params.get("ipcc_t4_12_mangrove_soc_tc_ha_yr", IPCC_T4_12_MANGROVE_SOC_TC_HA_YR)) * C_TO_CO2
    agb_wet = float(bc_params.get("ipcc_mangrove_agb_wet_tco2_ha_yr", 16.37))
    agb_dry = float(bc_params.get("ipcc_mangrove_agb_dry_tco2_ha_yr", 5.46))
    alloc_pct = float(
        allochthonous_deduction_pct
        if allochthonous_deduction_pct is not None
        else bc_params.get("illustrative_allochthonous_deduction_pct", 25.0)
    )
    ch4_saline = float(bc_params.get("vm0033_eq60_saline_ch4_tco2e_ha_yr", 0.308))
    ch4_brackish = float(bc_params.get("ipcc_t4_14_brackish_ch4_tco2e_ha_yr", 5.42))
    traj = dict(bc_params.get("cover_trajectory", {}))
    y15 = float(traj.get("years_to_15pct_cover", 3.0))
    y50 = float(traj.get("years_to_50pct_cover", 8.0))
    horizon = int(traj.get("averaging_horizon_years", 20))

    soil_full_cover = eq33_tco2 * (1.0 - alloc_pct / 100.0)
    years = list(range(1, horizon + 1))
    covers = [assumed_cover_pct(t, y15, y50) for t in years]
    factors = [vm0033_eq33_cover_factor(c) for c in covers]
    soil_by_year = [soil_full_cover * f for f in factors]
    soil_avg = sum(soil_by_year) / len(soil_by_year)
    agb_factors = [min(1.0, c / VM0033_EQ33_FULL_COVER_PCT) for c in covers]
    agb_factor_avg = sum(agb_factors) / len(agb_factors)
    agb_wet_full, agb_dry_full = agb_wet, agb_dry
    agb_wet, agb_dry = agb_wet_full * agb_factor_avg, agb_dry_full * agb_factor_avg

    def _net(soil: float, agb: float, ch4: float) -> float:
        return soil + agb - ch4

    a = restorable_intertidal_ha
    annual_saline_wet = a * _net(soil_avg, agb_wet, ch4_saline)
    annual_brackish_wet = a * _net(soil_avg, agb_wet, ch4_brackish)
    annual_saline_dry = a * _net(soil_avg, agb_dry, ch4_saline)
    annual_brackish_dry = a * _net(soil_avg, agb_dry, ch4_brackish)
    # Old-style comparison: IPCC Table 4.12 on the full area from year one (NOT permitted by VM0033 for mangroves)
    ipcc_compare_saline_wet = a * _net(ipcc_soil_tco2 * (1.0 - alloc_pct / 100.0), agb_wet_full, ch4_saline)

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
        "soil_method": "VM0033 v2.1 Sect. 8.1.4.2.3 Eq. 33 default (1.46 t C/ha/yr), cover-gated, minus allochthonous deduction",
        "vm0033_eq33_soil_full_cover_gross_tco2_ha_yr": round(eq33_tco2, 2),
        "illustrative_allochthonous_deduction_pct": round(alloc_pct, 1),
        "autochthonous_soil_full_cover_tco2_ha_yr": round(soil_full_cover, 2),
        "cover_trajectory_assumption": {
            "status": "ILLUSTRATIVE ASSUMPTION, no primary source; replace with mapped crown/vegetation cover",
            "years_to_15pct_cover": y15,
            "years_to_50pct_cover": y50,
            "averaging_horizon_years": horizon,
        },
        "soil_by_year_tco2_ha_yr": [
            {"year": t, "assumed_cover_pct": round(c, 1), "eq33_cover_factor": round(f, 3), "soil_tco2_ha_yr": round(s, 3)}
            for t, c, f, s in zip(years, covers, factors, soil_by_year)
        ],
        "autochthonous_soil_horizon_avg_tco2_ha_yr": round(soil_avg, 3),
        "restored_agb_wet_tco2_ha_yr": round(agb_wet, 2),
        "restored_agb_dry_tco2_ha_yr": round(agb_dry, 2),
        "restored_agb_full_rate_wet_tco2_ha_yr": round(agb_wet_full, 2),
        "restored_agb_full_rate_dry_tco2_ha_yr": round(agb_dry_full, 2),
        "agb_cover_phasing": {
            "rule": "IPCC Table 4.4 rate x min(1, assumed cover / 50%) (playbook assumption, no primary source)",
            "horizon_avg_factor": round(agb_factor_avg, 3),
            "by_year_factor": [round(f, 3) for f in agb_factors],
        },
        "saline_ch4_tco2e_ha_yr": round(ch4_saline, 3),
        "saline_ch4_source": "VM0033 v2.1 Eq. 60 (0.011 t CH4/ha/yr x 28), salinity > 18 ppt",
        "brackish_ch4_tco2e_ha_yr": round(ch4_brackish, 2),
        "brackish_ch4_source": "IPCC Wetlands Supplement Table 4.14, salinity < 18 ppt (sensitivity only; no VM0033 default below 18 ppt)",
        "annual_saline_tco2e_yr": round(annual_saline_wet, 1),
        "annual_brackish_tco2e_yr": round(annual_brackish_wet, 1),
        "annual_dry_climate_saline_tco2e_yr": round(annual_saline_dry, 1),
        "annual_dry_climate_brackish_tco2e_yr": round(annual_brackish_dry, 1),
        "year1_saline_tco2e_yr": round(a * _net(soil_by_year[0], agb_wet_full * agb_factors[0], ch4_saline), 1),
        "full_cover_saline_tco2e_yr": round(a * _net(soil_full_cover, agb_wet_full, ch4_saline), 1),
        "ipcc_t4_12_inventory_comparison": {
            "soil_gross_tco2_ha_yr": round(ipcc_soil_tco2, 2),
            "annual_saline_tco2e_yr_if_applied_from_year_one": round(ipcc_compare_saline_wet, 1),
            "agb_in_comparison": "IPCC Table 4.4 at the full rate from year one (as in earlier playbook versions)",
            "status": "NOT usable under VM0033 v2.1 for mangrove SOC (Sect. 8.1.4.2.3); shown for comparison with earlier playbook versions",
        },
        "brackish_salinity_haircut_pct": brackish_haircut_pct,
        "note": (
            "NOTE (screening_proxy): Restoration-only screen; existing intact mangroves are not credited. Soil uses the VM0033 v2.1 "
            "Eq. 33 default (1.46 t C/ha/yr) only in proportion to an ASSUMED crown-cover trajectory (0 below 15% cover, full at "
            "50%), minus a 25% placeholder allochthonous deduction, averaged over the stated horizon. AGB uses IPCC Table 4.4 scaled "
            "by the same assumed cover (full rate from 50% cover; VM0033 requires field-based tree biomass). Saline CH4 is VM0033 Eq. 60; "
            "brackish CH4 is an IPCC Table 4.14 sensitivity. None of this substitutes for soil cores, allochthonous tests, cover "
            "mapping and salinity logs."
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

    # 2. Allochthonous Deduction & Brackish (<18 ppt) CH4 Sensitivity (VM0033 v2.1 Eq. 60 vs IPCC Table 4.14)
    haircut_pct = float(budget.get("brackish_salinity_haircut_pct", 0.0))
    st2_status = "FAIL" if haircut_pct >= 35.0 else ("WARN" if haircut_pct >= 15.0 else "PASS")
    checks.append(
        {
            "check_id": "ST-08-ALLOCHTHONOUS-AND-SALINITY-SENSITIVITY",
            "attack_vector": "Ignoring the VM0033 allochthonous deduction, or applying the VM0033 Eq. 60 saline CH4 default (>18 ppt: 0.308 tCO2e/ha/yr) to estuarine brackish zones (<18 ppt: IPCC Table 4.14 gives 5.42 tCO2e/ha/yr; VM0033 has no default there)",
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
                f"On VM0033 v2.1 restoration scope ({budget['restorable_intertidal_ha']:.0f} ha), replacing the VM0033 Eq. 60 saline CH4 "
                f"default with the IPCC Table 4.14 brackish value (5.42 vs 0.308 tCO2e/ha/yr) reduces net removals by {haircut_pct:.1f}% ({budget['annual_saline_tco2e_yr']:,.0f} -> "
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
            "attack_vector": "Operating in GlobalFallback mode without Kenya Forest Service (KFS) CFA agreements, the Climate Change (Carbon Markets) Regulations 2024 Reg. 29 community benefit share (public and community land), or verified SD VISta / CCB Gold baselines",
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
                "(Amendment) Act 2023 and Climate Change (Carbon Markets) Regulations 2024 (Reg. 29(1): land-based projects on public "
                "and community land share at least 40% of the previous year's aggregate earnings, less the cost of doing business, "
                "with the community; Reg. 29(3) exempts private land; mangroves at Gazi Bay are presumed public land under KFS, "
                "not verified here), CCB Gold biodiversity, or SD VISta SDG 1/13/14/15 claims."
            ),
        }
    )
    flags.append(
        "[ST-08-GLOBAL-FALLBACK-CFA-AND-SDVISTA] Verify land tenure (public / community / private) and KFS/CFA co-management agreements, apply Reg. 29 benefit sharing where the land is public or community land (>= 40% of previous-year aggregate earnings less cost of doing business), and run household SD VISta / CCB Gold surveys."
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


# ---------------------------------------------------------------------------------------------------------------
# Gate 0: VM0033 applicability screen (runs before any carbon calculator).
# VM0033 covers tidal wetland and seagrass restoration. This screen is a PLAYBOOK rule, not Verra text: a VM0033
# claim is blocked when the mapped land cover holds no mangrove / tidal-wetland class and no aquaculture ponds
# (converted mangrove), AND the AOI lies further from the coast than `min_coast_distance_km` after subtracting the
# coastline tolerance. Anything else is inconclusive and needs a tide / salinity survey. River tidal reach is not
# assessed, so a blocked result is "not applicable on mapped evidence", not proof of no tidal influence.
# KLHK national land-cover codes: 2004 Hutan Mangrove Primer, 20041 Hutan Mangrove Sekunder, 20094 Tambak.
# ---------------------------------------------------------------------------------------------------------------
KLHK_MANGROVE_CODES: dict[int, str] = {2004: "Hutan Mangrove Primer", 20041: "Hutan Mangrove Sekunder"}
KLHK_AQUACULTURE_POND_CODE = 20094


def evaluate_vm0033_gate0(
    *,
    mangrove_ha: float,
    aquaculture_pond_ha: float,
    coast_distance_km: float | None,
    coast_tolerance_km: float,
    min_coast_distance_km: float,
    land_cover_source: str,
    coastline_source: str,
    independent_maps: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], str | None]:
    """Return (gate summary, stress check, optional VVB flag) for the VM0033 Gate 0 applicability screen.

    `independent_maps` are further mangrove maps made independently of the land-cover map, each a dict with `map`,
    `mangrove_ha` (inside the AOI) and `nearest_mangrove_km`. Mangrove in any map opens the gate.
    """
    maps = [
        {
            "map": str(m["map"]),
            "mangrove_ha": round(float(m.get("mangrove_ha") or 0.0), 1),
            "nearest_mangrove_km": None if m.get("nearest_mangrove_km") is None else round(float(m["nearest_mangrove_km"]), 2),
        }
        for m in (independent_maps or [])
    ]
    has_coastal_cover = (mangrove_ha > 0.0) or (aquaculture_pond_ha > 0.0) or any(m["mangrove_ha"] > 0.0 for m in maps)

    def _maps_text() -> str:
        return "; ".join(
            f"{m['map']} {m['mangrove_ha']:,.1f} ha"
            + (f" (nearest {m['nearest_mangrove_km']:.1f} km)" if m["nearest_mangrove_km"] else "")
            for m in maps
        )
    if has_coastal_cover:
        outcome, status = "PROCEED_TO_VM0033_SCREENING", "PASS"
    elif coast_distance_km is None:
        outcome, status = "INCONCLUSIVE_COAST_DISTANCE_NOT_MEASURED", "WARN"
    elif coast_distance_km - coast_tolerance_km > min_coast_distance_km:
        outcome, status = "NOT_APPLICABLE_ON_MAPPED_EVIDENCE", "FAIL"
    else:
        outcome, status = "INCONCLUSIVE_NEAR_COAST_NO_MAPPED_MANGROVE", "WARN"

    gate = {
        "outcome": outcome,
        "mangrove_ha": round(float(mangrove_ha), 1),
        "aquaculture_pond_ha": round(float(aquaculture_pond_ha), 1),
        "coast_distance_km": None if coast_distance_km is None else round(float(coast_distance_km), 1),
        "coast_tolerance_km": coast_tolerance_km,
        "min_coast_distance_km_rule": min_coast_distance_km,
        "land_cover_source": land_cover_source,
        "coastline_source": coastline_source,
        "independent_mangrove_maps": maps,
        "rule_is_playbook_choice": True,
        "not_assessed": ["river_tidal_reach", "porewater_or_surface_salinity", "tide_gauge_levels"],
    }
    if status == "FAIL":
        interp = (
            f"No mangrove ({mangrove_ha:.1f} ha) or aquaculture-pond ({aquaculture_pond_ha:.1f} ha) class is mapped and the AOI sits "
            f"{coast_distance_km:.1f} km (+/- {coast_tolerance_km:.0f} km) from the coast, beyond the {min_coast_distance_km:.0f} km playbook rule. "
            "A VM0033 tidal-wetland claim is blocked on mapped evidence and redirected to a coastal case. River tidal reach and salinity "
            "were not surveyed, so a proponent arguing tidal influence must bring tide and salinity measurements."
            + (f" Independent mangrove maps agree: {_maps_text()}." if maps else "")
        )
    elif status == "PASS":
        interp = (
            f"Mapped coastal cover present (mangrove {mangrove_ha:,.1f} ha, aquaculture ponds {aquaculture_pond_ha:,.1f} ha"
            + (f"; {_maps_text()}" if maps else "")
            + "): the AOI "
            "proceeds to VM0033 screening. Tidal connection and salinity still need field confirmation per stratum."
        )
    else:
        interp = (
            "No mangrove or aquaculture-pond class is mapped, but coast distance is unmeasured or within the rule: Gate 0 cannot decide. "
            "A tide and salinity survey is needed before VM0033 is either applied or ruled out."
        )
    check = {
        "check_id": "ST-08-GATE0-VM0033-APPLICABILITY",
        "attack_vector": "Running VM0033 (tidal wetland and seagrass restoration) on land with no mapped mangrove, tidal wetland, or converted aquaculture ponds (methodology shopping)",
        "status": status,
        "observed_value": {k: gate[k] for k in ("outcome", "mangrove_ha", "aquaculture_pond_ha", "coast_distance_km", "independent_mangrove_maps")},
        "threshold": {
            "mapped_mangrove_or_pond_ha_gt": 0.0,
            "min_coast_distance_km_rule": min_coast_distance_km,
            "coast_tolerance_km": coast_tolerance_km,
            "rule_is_playbook_choice": True,
        },
        "interpretation": interp,
    }
    flag = (
        "[ST-08-GATE0-VM0033-APPLICABILITY] Do not run VM0033 carbon accounting here; redirect to a coastal AOI or supply tide and salinity measurements."
        if status == "FAIL"
        else None
    )
    return gate, check, flag
