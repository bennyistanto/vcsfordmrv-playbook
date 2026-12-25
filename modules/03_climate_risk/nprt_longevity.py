"""Module 03 40-Year Longevity Engine & AFOLU NPRT Natural-Hazard Screening Evidence.

Evaluates World Bank CCKP CMIP6 projections (`1995-2014` baseline vs. near-term establishment
`2020-2039`, mid-longevity `2040-2059`, and end-of-longevity `2060-2079` across `SSP2-4.5`
and `SSP5-8.5`, including `p10`, `median`, and `p90` ensemble spreads) to substantiate
the climate-hazard evidence a proponent brings to a Verra AFOLU Non-Permanence Risk Tool
assessment. Current instrument: "Procedure for Applying the AFOLU Non-Permanence Risk Tool",
v5.0 (issued 2025-12-16); the v4.2 Excel tool is informational only.

NOTE:
- Outputs are strictly tagged `compliance_level = "forensic_signal"` (supporting longevity
  evidence). The LOW/MODERATE/HIGH tiers below are PLAYBOOK HEURISTICS, not NPRT scores; NPRT
  scoring (minimum risk rating 12, overall rating above 60 fails, category caps; NPRT Procedure
  v5.0 Sec 2.5) is done in Verra's Project Hub tool and audited by an accredited VVB.
- The 40-year minimum project longevity comes from the VCS Standard v5.0 (Sec 3.2.12); it is not
  an NPRT climate-projection horizon.
- Missing required CMIP6 indicators fail closed (`INSUFFICIENT_DATA` / `WARN`) rather than
  coercing to `0.0` or falsely passing.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _lookup_val(
    df: pd.DataFrame,
    variable: str,
    scenario: str,
    period: str,
    statistic: str,
) -> float | None:
    sub = df[
        (df["variable"] == variable)
        & (df["scenario"] == scenario)
        & (df["period"] == period)
        & (df["statistic"] == statistic)
    ]
    if sub.empty:
        return None
    if len(sub) > 1:
        raise ValueError(
            f"Duplicate CCKP CMIP6 rows ({len(sub)}) for "
            f"({variable}, {scenario}, {period}, {statistic}); aggregate or deduplicate first."
        )
    val = float(sub["value"].iloc[0])
    return round(val, 4) if np.isfinite(val) else None


def summarize_cmip6_longevity(
    cckp_df: pd.DataFrame,
    *,
    baseline_period: str = "1995-2014",
    near_term_period: str = "2020-2039",
    mid_longevity_period: str = "2040-2059",
    end_longevity_period: str = "2060-2079",
    project_start_year: int = 2024,
    longevity_years: int = 40,
    scenarios: tuple[str, ...] | list[str] = ("ssp245", "ssp585"),
) -> dict[str, Any]:
    """Compute near-term, mid-century, and end-of-longevity CMIP6 shifts with preserved units."""
    required = {"variable", "scenario", "statistic", "period", "value"}
    missing = required - set(cckp_df.columns)
    if missing:
        raise ValueError(f"CCKP CMIP6 DataFrame missing required columns: {sorted(missing)}")

    variables = sorted(cckp_df["variable"].unique().tolist())
    indicators: dict[str, dict[str, Any]] = {}
    has_units = "units" in cckp_df.columns

    for var in variables:
        base_med = _lookup_val(cckp_df, var, "historical", baseline_period, "median")
        units_str = (
            str(cckp_df.loc[cckp_df["variable"] == var, "units"].dropna().iloc[0])
            if (has_units and cckp_df.loc[cckp_df["variable"] == var, "units"].notna().any())
            else ""
        )
        var_block: dict[str, Any] = {
            "units": units_str,
            "baseline_period": baseline_period,
            "baseline_median": base_med,
            "scenarios": {},
        }
        for scen in scenarios:
            scen_block: dict[str, Any] = {}
            for tag, per in (
                ("near_term_establishment", near_term_period),
                ("mid_longevity", mid_longevity_period),
                ("end_longevity", end_longevity_period),
            ):
                med = _lookup_val(cckp_df, var, scen, per, "median")
                p10 = _lookup_val(cckp_df, var, scen, per, "p10")
                p90 = _lookup_val(cckp_df, var, scen, per, "p90")
                delta = round(med - base_med, 4) if (med is not None and base_med is not None) else None
                delta_p90_pct = (
                    round(100.0 * (p90 - base_med) / abs(base_med), 2)
                    if (p90 is not None and base_med is not None and abs(base_med) > 1e-6)
                    else None
                )
                spread = round(p90 - p10, 4) if (p90 is not None and p10 is not None) else None
                scen_block[tag] = {
                    "period": per,
                    "median": med,
                    "p10": p10,
                    "p90": p90,
                    "delta_vs_baseline": delta,
                    "p90_delta_pct_vs_baseline": delta_p90_pct,
                    "ensemble_p90_minus_p10": spread,
                }
            var_block["scenarios"][scen] = scen_block
        indicators[var] = var_block

    def _get(var: str, scen: str, stat: str, tag: str = "end_longevity") -> float | None:
        return indicators.get(var, {}).get("scenarios", {}).get(scen, {}).get(tag, {}).get(stat)

    longevity_end_year = project_start_year + longevity_years
    headlines = {
        "project_longevity_target": f"{project_start_year}-{longevity_end_year} ({longevity_years} yr minimum project longevity, VCS Standard v5.0 Sec 3.2.12)",
        "cckp_brackets_evaluated": [near_term_period, mid_longevity_period, end_longevity_period],
        "baseline_tas_c": indicators.get("tas", {}).get("baseline_median"),
        "baseline_pr_mm": indicators.get("pr", {}).get("baseline_median"),
        "ssp245_mid_hd35_median": _get("hd35", "ssp245", "median", "mid_longevity"),
        "ssp585_mid_hd35_median": _get("hd35", "ssp585", "median", "mid_longevity"),
        "ssp585_mid_hd35_p90": _get("hd35", "ssp585", "p90", "mid_longevity"),
        "ssp245_end_tas_delta_c": _get("tas", "ssp245", "delta_vs_baseline"),
        "ssp585_end_tas_delta_c": _get("tas", "ssp585", "delta_vs_baseline"),
        "ssp245_end_hd35_median": _get("hd35", "ssp245", "median"),
        "ssp585_end_hd35_median": _get("hd35", "ssp585", "median"),
        "ssp585_end_hd35_p90": _get("hd35", "ssp585", "p90"),
        "ssp245_end_txx_median": _get("txx", "ssp245", "median"),
        "ssp585_end_txx_p90": _get("txx", "ssp585", "p90"),
        "ssp245_end_cdd_median": _get("cdd", "ssp245", "median"),
        "ssp585_end_cdd_p90": _get("cdd", "ssp585", "p90"),
        "ssp245_end_spei12_median": _get("spei12", "ssp245", "median"),
        "ssp585_end_spei12_p10": _get("spei12", "ssp585", "p10"),
        "ssp585_end_rx5day_p90": _get("rx5day", "ssp585", "p90"),
        "ssp585_end_rx5day_p90_delta_pct": _get("rx5day", "ssp585", "p90_delta_pct_vs_baseline"),
    }

    return {
        "baseline_period": baseline_period,
        "near_term_period": near_term_period,
        "mid_longevity_period": mid_longevity_period,
        "end_longevity_period": end_longevity_period,
        "headlines": headlines,
        "indicators": indicators,
    }


def draft_nprt_v5_natural_risk_profile(
    hist_summary: Any,
    longevity_summary: dict[str, Any],
    *,
    coastal_sea_level_applicable: bool = False,
) -> dict[str, Any]:
    """Generate non-binding climate-hazard screening tiers (playbook heuristics, NOT NPRT scores)."""
    hl = longevity_summary["headlines"]
    fire = hist_summary.fire_forensics
    en = hist_summary.el_nino_replay

    # 1. Fire Risk Screening Tier: project parcels plus contagion buffer when staged (audit M35-05);
    # the whole-AOI statistics remain as landscape context. Thresholds are playbook heuristics.
    pff = getattr(hist_summary, "parcel_fire_frequency", None) or {}
    pz = pff.get("project_zone") if isinstance(pff, dict) else None
    if pz:
        burn_freq = pz.get("fire_return_frequency_pct_years")
        worst_pct = pz.get("max_annual_burned_pct_of_zone")
        fire_basis = (
            f"project parcels {pff.get('project_parcel_ids')} plus {pff.get('contagion_buffer_m'):.0f} m buffer "
            f"({pz.get('zone_area_ha')} ha, {pz.get('first_year')}-{pz.get('last_year')})"
        )
    else:
        burn_freq = fire.get("fire_return_frequency_pct_years")
        worst_pct = en.get("worst_historical_burn_pct_of_aoi")
        fire_basis = "whole AOI (no parcel burn stack or parcels available)"
    if burn_freq is None or worst_pct is None:
        fire_tier = "INSUFFICIENT_DATA"
    elif float(burn_freq) >= 50.0 or float(worst_pct) >= 5.0:
        fire_tier = "HIGH"
    elif float(burn_freq) >= 20.0 or float(worst_pct) >= 1.0:
        fire_tier = "MODERATE"
    else:
        fire_tier = "LOW"

    # 2. Extreme Weather / Drought / Heat Risk (fail-closed if SSP5-8.5 data absent!)
    hd35_585_med = hl.get("ssp585_end_hd35_median")
    spei_585_p10 = hl.get("ssp585_end_spei12_p10")
    cdd_585_p90 = hl.get("ssp585_end_cdd_p90")
    if hd35_585_med is None and spei_585_p10 is None and cdd_585_p90 is None:
        climate_tier = "INSUFFICIENT_DATA"
    elif (
        (hd35_585_med is not None and hd35_585_med >= 30.0)
        or (spei_585_p10 is not None and spei_585_p10 <= -1.0)
        or (cdd_585_p90 is not None and cdd_585_p90 >= 20.0)
    ):
        climate_tier = "HIGH"
    elif (
        (hd35_585_med is not None and hd35_585_med >= 5.0)
        or (spei_585_p10 is not None and spei_585_p10 <= -0.5)
        or (cdd_585_p90 is not None and cdd_585_p90 >= 12.0)
    ):
        climate_tier = "MODERATE"
    else:
        climate_tier = "LOW"

    # 3. Extreme Rainfall / Flood Risk (rx5day)
    rx5_delta_pct = hl.get("ssp585_end_rx5day_p90_delta_pct")
    if rx5_delta_pct is None:
        flood_tier = "INSUFFICIENT_DATA"
    elif rx5_delta_pct >= 35.0:
        flood_tier = "HIGH"
    elif rx5_delta_pct >= 15.0:
        flood_tier = "MODERATE"
    else:
        flood_tier = "LOW"

    return {
        "framework": "Verra AFOLU Non-Permanence Risk Tool (Procedure for Applying the AFOLU NPRT v5.0, 2025-12-16) - Screening Evidence Only",
        "disclaimer": (
            "Non-binding climate-hazard screening profile; tiers are playbook heuristics, NOT NPRT "
            "scores. Official non-permanence risk rating (NPRT Procedure v5.0: minimum 12, overall "
            "above 60 fails, category caps) must be completed in Verra's Project Hub tool and "
            "audited by an accredited VVB."
        ),
        "natural_risk_tiers": {
            "fire_risk": {
                "tier": fire_tier,
                "basis": fire_basis,
                "thresholds": "HIGH if burn-year frequency >= 50% or worst annual burned share >= 5%; MODERATE at 20% / 1% (playbook heuristics, not NPRT values)",
                "evidence": {
                    "fire_return_frequency_pct_years": burn_freq,
                    "worst_annual_burned_pct_of_zone": worst_pct,
                    "mean_return_interval_years": pz.get("mean_return_interval_years") if pz else None,
                    "burn_years": pz.get("burn_years") if pz else None,
                    "lower_bound_years_fire_season_unmapped": pz.get("lower_bound_years_fire_season_unmapped") if pz else None,
                    "aoi_fire_return_frequency_pct_years": fire.get("fire_return_frequency_pct_years"),
                    "aoi_worst_historical_burn_pct": en.get("worst_historical_burn_pct_of_aoi"),
                    "non_drought_burn_share_pct": fire.get("non_drought_burn_share_pct"),
                },
            },
            "future_climate_drought_heat_40yr": {
                "tier": climate_tier,
                "evidence": {
                    "ssp245_mid_hd35_median": hl.get("ssp245_mid_hd35_median"),
                    "ssp585_mid_hd35_median": hl.get("ssp585_mid_hd35_median"),
                    "ssp245_end_hd35_median": hl.get("ssp245_end_hd35_median"),
                    "ssp585_end_hd35_median": hd35_585_med,
                    "ssp585_end_hd35_p90": hl.get("ssp585_end_hd35_p90"),
                    "ssp585_end_spei12_p10": spei_585_p10,
                    "ssp585_end_cdd_p90": cdd_585_p90,
                },
            },
            "extreme_rainfall_flood_risk": {
                "tier": flood_tier,
                "evidence": {
                    "ssp585_end_rx5day_p90_mm": hl.get("ssp585_end_rx5day_p90"),
                    "ssp585_end_rx5day_p90_delta_pct": rx5_delta_pct,
                },
            },
            "sea_level_rise_risk": {
                "tier": "NOT_APPLICABLE_INLAND_UPLAND" if not coastal_sea_level_applicable else "REQUIRES_SLR_MODEL",
                "evidence": {"coastal_sea_level_applicable": coastal_sea_level_applicable},
            },
        },
        "unassessed_nprt_categories": [
            "pests_and_disease",
            "geological_and_subsidence",
            "internal_risks_management_finance",
            "external_risks_tenure_community_governance",
        ],
        "recommended_mitigations_for_nprt": [
            "Maintain active community fire-brigade patrols, physical firebreaks, and rapid satellite active-fire alerting.",
            "Enforce mineral-soil boundary separation and hydrological firebreaks from adjacent drained organic/peatland edges.",
            "Select drought-, heat-, and flood-tolerant native ARR species mixes resilient to projected late-century extreme temperatures and 5-day rainfall.",
        ],
    }


def run_climate_stress_tests(
    hist_summary: Any,
    longevity_summary: dict[str, Any],
    *,
    heuristic_burn_fail_pct: float = 12.0,
) -> list[dict[str, Any]]:
    """Run Module 03 stress tests with explicit thresholds & fail-closed checks."""
    checks: list[dict[str, Any]] = []
    en = hist_summary.el_nino_replay
    mon = hist_summary.monitoring_period_summary
    fire = hist_summary.fire_forensics
    sp_burn = hist_summary.spatial_burn_forensics
    pr_agr = hist_summary.precip_source_agreement
    obs_base = hist_summary.observed_baseline_cmip6_window
    obs_period = obs_base.get("period") or "n/a"
    hl = longevity_summary["headlines"]

    # 1. ST-03-EL-NINO-REPLAY (heuristic landscape burn-scale check; explicitly NOT a Verra compliance rule)
    worst_pct = float(en["worst_historical_burn_pct_of_aoi"])
    sev_drought_yrs = int(en["severe_drought_years_count"])
    if worst_pct >= heuristic_burn_fail_pct:
        en_status = "FAIL"
    elif worst_pct >= 2.5 or sev_drought_yrs >= 4:
        en_status = "WARN"
    else:
        en_status = "PASS"

    checks.append(
        {
            "check_id": "ST-03-EL-NINO-REPLAY",
            "attack_vector": "Worst burned year and severe droughts since 2000 (heuristic landscape scale check against 12% reference)",
            "status": en_status,
            "observed_value": {
                "worst_burn_year": en["worst_historical_burn_year"],
                "worst_burn_ha": en["worst_historical_burn_ha"],
                "worst_burn_pct_of_aoi": worst_pct,
                "severe_drought_years_spi3_le_neg1p5": sev_drought_yrs,
                "el_nino_mean_min_spi3": en["el_nino_mean_min_spi3"],
            },
            "threshold": {
                "warn_burn_pct_of_aoi": 2.5,
                "fail_burn_pct_of_aoi_heuristic": heuristic_burn_fail_pct,
                "warn_severe_drought_years": 4,
            },
            "interpretation": (
                f"Worst single-year AOI burn ({worst_pct:.2f}% in {en['worst_historical_burn_year']}) stays below stress thresholds."
                if en_status == "PASS"
                else f"Historical extreme AOI fire ({worst_pct:.2f}% in {en['worst_historical_burn_year']}, "
                f"{sev_drought_yrs} severe-drought years with SPI-3 <= -1.5; spans full upland+peat AOI) "
                "is a permanence risk for the landscape; describe fire mitigation in the NPRT v5 assessment."
            ),
        }
    )

    # 2. ST-03-MONITORING-PERIOD-BURN-GUARD (surfaces live monitoring-period burns immediately)
    mon_burn = mon.get("total_burned_ha")
    # One drought rule everywhere: SPI-3 <= -1 OR VPD z >= 1 (the MECE partition's rule).
    mon_drought_m = int(mon.get("drought_months_spi_or_vpd_rule", 0))
    mon_drought_ha = mon.get("burned_ha_in_drought_rule_months") or 0.0
    if mon_burn is None:
        mon_status = "WARN"
        mon_interp = "Monitoring-period burned area unavailable; verify active fire records manually."
    elif mon_burn > 0.0:
        mon_status = "WARN"
        mon_interp = (
            f"Detected {mon_burn:.1f} ha burned inside AOI during monitoring period ({mon['window']}); "
            f"{mon_drought_ha:.1f} ha fell in the {mon_drought_m} drought month(s) (SPI-3 <= -1 OR VPD z >= 1) and "
            f"{mon_burn - mon_drought_ha:.1f} ha outside them (min SPI-3={mon['min_spi_3']}). Cross-check against "
            "project parcels in Module 05 for potential avoidable reversal or leakage-belt clearing."
        )
    else:
        mon_status = "PASS"
        mon_interp = f"Zero MODIS MCD64A1 burned area detected during monitoring period ({mon['window']})."

    checks.append(
        {
            "check_id": "ST-03-MONITORING-PERIOD-BURN-GUARD",
            "attack_vector": "Unflagged AOI burning during active monitoring period",
            "status": mon_status,
            "observed_value": {
                "monitoring_window": mon["window"],
                "monitoring_burned_ha": mon_burn,
                "monitoring_drought_months_spi3_only": int(mon.get("drought_months_spi3_le_neg1", 0)),
                "monitoring_drought_months_spi_or_vpd_rule": mon.get("drought_months_spi_or_vpd_rule"),
                "monitoring_burned_ha_in_drought_rule_months": mon.get("burned_ha_in_drought_rule_months"),
                "monitoring_min_spi3": mon["min_spi_3"],
            },
            "threshold": {"warn_monitoring_burned_ha_gt": 0.0},
            "interpretation": mon_interp,
        }
    )

    # 3. ST-03-ARSON-VS-NATURAL-FIRE (MECE non-drought share + area-weighted canal proximity)
    non_drought_pct = float(fire["non_drought_burn_share_pct"])
    near_canal_pct = sp_burn.get("burnscars_within_canal_proximity_area_pct") if sp_burn else None
    on_peat_pct = sp_burn.get("burnscar_on_peat_pct") if sp_burn else None
    mineral_burn_pct = sp_burn.get("mineral_burnscar_pct_of_mineral_aoi") if sp_burn else None

    if non_drought_pct >= 30.0 or (near_canal_pct is not None and near_canal_pct >= 50.0):
        arson_status = "FAIL"
    elif non_drought_pct >= 10.0 or (near_canal_pct is not None and near_canal_pct >= 25.0):
        arson_status = "WARN"
    else:
        arson_status = "PASS"

    checks.append(
        {
            "check_id": "ST-03-ARSON-VS-NATURAL-FIRE",
            "attack_vector": "Anthropogenic / canal-drainage fire risk misclassified as unavoidable natural reversal",
            "status": arson_status,
            "observed_value": {
                "non_drought_burn_share_pct": non_drought_pct,
                "lag1_non_drought_burn_share_pct": fire["lag1_non_drought_burn_share_pct"],
                "non_drought_burned_ha": fire["non_drought_burned_ha"],
                "burnscars_within_canal_proximity_area_pct": near_canal_pct,
                "burnscar_on_peat_pct": on_peat_pct,
                "mineral_burnscar_pct_of_mineral_aoi": mineral_burn_pct,
            },
            "threshold": {
                "warn_non_drought_pct": 10.0,
                "fail_non_drought_pct": 30.0,
                "warn_near_canal_area_pct": 25.0,
                "fail_near_canal_area_pct": 50.0,
            },
            "interpretation": (
                "Historical fires occurred predominantly during meteorological drought away from drainage canals."
                if arson_status == "PASS"
                else f"{non_drought_pct:.1f}% of MODIS burned area occurred in non-drought months "
                f"(lag-1 sensitivity={fire['lag1_non_drought_burn_share_pct']:.1f}%; AOI burn-scar area within "
                f"500 m of canals={near_canal_pct}%, on peat={on_peat_pct}%, mineral burn rate={mineral_burn_pct}%); "
                "do not classify landscape fires as unavoidable natural reversals without checking the ignition and later land use."
            ),
        }
    )

    # 4. ST-03-SSP585-TAIL-RISK (fail-closed on missing SSP5-8.5; includes mid-vs-end horizon & rx5day flood)
    hd35_245_med = hl.get("ssp245_end_hd35_median")
    hd35_585_mid_p90 = hl.get("ssp585_mid_hd35_p90")
    hd35_585_p90 = hl.get("ssp585_end_hd35_p90")
    txx_585_p90 = hl.get("ssp585_end_txx_p90")
    spei_585_p10 = hl.get("ssp585_end_spei12_p10")
    rx5_delta_pct = hl.get("ssp585_end_rx5day_p90_delta_pct")

    if hd35_585_p90 is None and txx_585_p90 is None and spei_585_p10 is None and rx5_delta_pct is None:
        tail_status = "WARN"
        tail_interp = "SSP5-8.5 CMIP6 upper-tail projections are missing; 40-year upper-tail risk is UNVERIFIED."
    else:
        severe_tail = (
            (hd35_585_p90 is not None and hd35_585_p90 >= 60.0)
            or (txx_585_p90 is not None and txx_585_p90 >= 38.5)
            or (spei_585_p10 is not None and spei_585_p10 <= -1.0)
            or (rx5_delta_pct is not None and rx5_delta_pct >= 35.0)
        )
        moderate_tail = (
            (hd35_585_p90 is not None and hd35_585_p90 >= 20.0)
            or (txx_585_p90 is not None and txx_585_p90 >= 37.0)
            or (spei_585_p10 is not None and spei_585_p10 <= -0.5)
            or (rx5_delta_pct is not None and rx5_delta_pct >= 20.0)
        )
        tail_status = "FAIL" if severe_tail else ("WARN" if moderate_tail else "PASS")
        tail_interp = (
            "40-year upper-tail heat, drought, and extreme-rainfall shifts remain moderate across SSP2-4.5 and SSP5-8.5."
            if tail_status == "PASS"
            else f"SSP5-8.5 upper-tail values are high (2060-2079 p90 hd35={hd35_585_p90} d/yr "
            f"[2040-2059 p90={hd35_585_mid_p90}] vs SSP2-4.5 median={hd35_245_med}; p90 Txx={txx_585_p90} C; "
            f"p90 rx5day delta=+{rx5_delta_pct}%; p10 SPEI-12={spei_585_p10}); "
            "the SSP2-4.5 median alone understates the 40-year NPRT v5 permanence risk."
        )

    checks.append(
        {
            "check_id": "ST-03-SSP585-TAIL-RISK",
            "attack_vector": "40-year CMIP6 upper-tail heat, drought & extreme-rainfall stress (SSP5-8.5 p90/p10 vs SSP2-4.5 median)",
            "status": tail_status,
            "observed_value": {
                "ssp245_end_hd35_median": hd35_245_med,
                "ssp585_mid_hd35_p90": hd35_585_mid_p90,
                "ssp585_end_hd35_p90": hd35_585_p90,
                "ssp585_end_txx_p90_c": txx_585_p90,
                "ssp585_end_spei12_p10": spei_585_p10,
                "ssp585_end_rx5day_p90_delta_pct": rx5_delta_pct,
            },
            "threshold": {
                "warn_hd35_p90": 20.0,
                "fail_hd35_p90": 60.0,
                "warn_txx_p90_c": 37.0,
                "fail_txx_p90_c": 38.5,
                "warn_spei12_p10": -0.5,
                "fail_spei12_p10": -1.0,
                "warn_rx5day_p90_delta_pct": 20.0,
                "fail_rx5day_p90_delta_pct": 35.0,
            },
            "interpretation": tail_interp,
        }
    )

    # 5. ST-03-CMIP6-BASELINE-BIAS (0.25 deg CCKP single-cell baseline vs local ERA5/CHIRPS, same window)
    cckp_tas = hl.get("baseline_tas_c")
    cckp_pr = hl.get("baseline_pr_mm")
    obs_tas = obs_base.get("era5_mean_temp_c")
    obs_pr = obs_base.get("chirps_mean_annual_precip_mm")
    tas_bias = round(cckp_tas - obs_tas, 3) if (cckp_tas is not None and obs_tas is not None) else None
    pr_bias_pct = (
        round(100.0 * (cckp_pr - obs_pr) / obs_pr, 2)
        if (cckp_pr is not None and obs_pr is not None and obs_pr > 1e-6)
        else None
    )
    if tas_bias is None and pr_bias_pct is None:
        bias_status = "WARN"
        bias_interp = "Could not evaluate CCKP baseline bias against local ERA5/CHIRPS."
    elif (tas_bias is not None and abs(tas_bias) > 1.5) or (pr_bias_pct is not None and abs(pr_bias_pct) > 25.0):
        bias_status = "FAIL"
        bias_interp = f"Large CCKP 0.25 deg baseline bias vs local ERA5/CHIRPS (tas={tas_bias:+} C, pr={pr_bias_pct:+}%); apply delta-change anchoring."
    elif (tas_bias is not None and abs(tas_bias) > 0.5) or (pr_bias_pct is not None and abs(pr_bias_pct) > 10.0):
        bias_status = "WARN"
        bias_interp = (
            f"Moderate CCKP 0.25 deg baseline offset vs local {obs_period} ERA5/CHIRPS (tas={tas_bias} C, "
            f"pr={pr_bias_pct}%); nonlinear absolute thresholds like hd35 are sensitive to single-cell bias."
        )
    else:
        bias_status = "PASS"
        bias_interp = f"CCKP baseline agrees closely with local {obs_period} ERA5/CHIRPS (tas={tas_bias} C, pr={pr_bias_pct}%)."

    checks.append(
        {
            "check_id": "ST-03-CMIP6-BASELINE-BIAS",
            "attack_vector": f"0.25-deg CCKP single-cell baseline bias vs local {obs_period} ERA5-Land & CHIRPS",
            "status": bias_status,
            "observed_value": {
                "cckp_baseline_tas_c": cckp_tas,
                "obs_period": obs_period,
                "obs_matches_cmip6_window": obs_base.get("matches_cmip6_window"),
                "obs_era5_tas_c": obs_tas,
                "tas_bias_c": tas_bias,
                "cckp_baseline_pr_mm": cckp_pr,
                "obs_chirps_pr_mm": obs_pr,
                "pr_bias_pct": pr_bias_pct,
            },
            "threshold": {"warn_abs_tas_bias_c": 0.5, "fail_abs_tas_bias_c": 1.5, "warn_abs_pr_bias_pct": 10.0},
            "interpretation": bias_interp,
        }
    )

    # 6. ST-03-PRECIP-SOURCE-DRIFT (evaluates BOTH raw & deseasonalized anomaly correlation)
    pr_r_raw = pr_agr.get("pearson_r_raw")
    pr_r_anom = pr_agr.get("pearson_r_deseasonalized_anomaly")
    pr_bias = pr_agr.get("era5_vs_chirps_bias_pct")
    if (
        pr_r_raw is not None
        and pr_r_raw >= 0.75
        and pr_r_anom is not None
        and pr_r_anom >= 0.65
        and pr_bias is not None
        and abs(pr_bias) <= 15.0
    ):
        pr_status = "PASS"
    else:
        pr_status = "WARN"

    checks.append(
        {
            "check_id": "ST-03-PRECIP-SOURCE-DRIFT",
            "attack_vector": "Precipitation dataset divergence (CHIRPS 5.5 km vs ERA5-Land 11 km raw & deseasonalized anomalies)",
            "status": pr_status,
            "observed_value": pr_agr,
            "threshold": {"min_raw_r": 0.75, "min_deseasonalized_anomaly_r": 0.65, "max_abs_bias_pct": 15.0},
            "interpretation": (
                f"CHIRPS and ERA5-Land agree across both raw (r={pr_r_raw}) and deseasonalized anomalies (r={pr_r_anom}, bias={pr_bias}%)."
                if pr_status == "PASS"
                else f"CHIRPS vs ERA5-Land anomaly agreement (raw r={pr_r_raw}, anomaly r={pr_r_anom}, bias={pr_bias}%) "
                "falls below threshold; verify drought classification sensitivity across rainfall sources."
            ),
        }
    )

    # 7. ST-03-FIRE-DATA-COMPLETENESS (missing MCD64A1 months, missing VIIRS 375 m, PRIMS vs MCD64A1 ratio)
    missing_m = int(hist_summary.missing_burn_months)
    unmapped_m = int(getattr(hist_summary, "unmapped_burn_months", 0))
    unmapped_years = list(getattr(hist_summary, "fire_season_unmapped_years", []))
    prims_ratio = sp_burn.get("prims_to_mcd64a1_2015_2019_ratio") if sp_burn else None
    viirs_x = getattr(hist_summary, "viirs_burned_area_crosscheck", None) or {}
    viirs_note = (
        f" VIIRS VNP64A1 burned area {viirs_x['years'][0]}-{viirs_x['years'][1]} totals {viirs_x['vnp64a1_total_ha']:,.0f} ha vs "
        f"MCD64A1 {viirs_x['mcd64a1_total_ha']:,.0f} ha; years burned only in VIIRS: {viirs_x['years_burned_only_in_vnp64a1'] or 'none'}, "
        f"only in MODIS: {viirs_x['years_burned_only_in_mcd64a1'] or 'none'}."
        if viirs_x
        else ""
    )
    firms = getattr(hist_summary, "firms_active_fire", None) or {}
    firms_note = (
        f" FIRMS VIIRS 375 m: {firms['detections_used']:,} detections {firms['years'][0]}-{firms['years'][1]} "
        f"(peak {firms['peak_year']}: {firms['peak_year_detections']:,}); years with detections but no MCD64A1 burned area: "
        f"{firms['years_with_detections_but_no_mcd64a1_burn'] or 'none'}; Spearman vs MCD64A1 = {firms['spearman_detections_vs_mcd64a1_ha']}."
        if firms
        else ""
    )
    if prims_ratio is not None and prims_ratio >= 2.0:
        fire_comp_status = "FAIL"
    elif firms and missing_m == 0 and unmapped_m == 0:
        fire_comp_status = "PASS"
    else:
        fire_comp_status = "WARN"
    checks.append(
        {
            "check_id": "ST-03-FIRE-DATA-COMPLETENESS",
            "attack_vector": "Burned-area under-detection (MODIS 500 m vs PRIMS burn scars, pre-Nov 2000 NaNs & missing VIIRS 375 m)",
            "status": fire_comp_status,
            "observed_value": {
                "missing_mcd64a1_months": missing_m,
                "unmapped_mcd64a1_months_low_valid_data": unmapped_m,
                "years_with_unmapped_fire_season_month": unmapped_years,
                "viirs_375m_active_fire_included": bool(firms),
                "viirs_375m_detections_used": firms.get("detections_used"),
                "years_with_viirs_375m_detections_but_no_mcd64a1_burn": firms.get("years_with_detections_but_no_mcd64a1_burn"),
                "viirs_vnp64a1_burned_area_included": bool(viirs_x),
                "vnp64a1_to_mcd64a1_ratio": viirs_x.get("vnp64a1_to_mcd64a1_ratio"),
                "years_burned_only_in_vnp64a1": viirs_x.get("years_burned_only_in_vnp64a1"),
                "prims_to_mcd64a1_2015_2019_ratio": prims_ratio,
            },
            "threshold": {
                "missing_mcd64a1_months": 0,
                "viirs_375m_active_fire_included": True,
                "fail_prims_to_mcd64a1_ratio": 2.0,
            },
            "interpretation": (
                f"MCD64A1 has {missing_m} unavailable and {unmapped_m} unmapped (low valid-data) month(s); fire-season "
                f"months are unmapped in {unmapped_years or 'no'} year(s), so those annual totals are lower bounds. {'VIIRS 375 m active fires are included; ' if firms else 'It lacks VIIRS 375 m ignitions, and '}AOI-clipped "
                f"PRIMS 2015-2019 burn scars are {prims_ratio}x larger than MODIS MCD64A1 (smoke "
                "and the 500 m pixel are likely reasons); do not use MCD64A1 alone to verify fire losses." + viirs_note + firms_note
                if prims_ratio is not None
                else f"MCD64A1 has {missing_m} unavailable and {unmapped_m} unmapped (low valid-data) month(s) and omits sub-25 ha agricultural ignitions; "
                + ("VIIRS 375 m FIRMS active fires are included below." if firms else "supplement with VIIRS 375 m FIRMS active fires during formal reversal investigations.") + viirs_note + firms_note
            ),
        }
    )

    return checks
