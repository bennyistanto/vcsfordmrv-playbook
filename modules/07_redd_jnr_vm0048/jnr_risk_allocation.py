"""Shadow VT0007 deforestation-risk allocation, out-of-sample validation, and JNR/SRN PPI nesting math.

Anchors on Verra VCS Version 5 + VM0048 (v1.0 Reducing Emissions from Deforestation and Forest
Degradation) + VMD0055 (v1.1 Unplanned Deforestation Allocation) + VT0007 (v1.0 Unplanned
Deforestation Allocation Tool) + JNR v4.1 (World Bank FCPF East Kalimantan ER-P) + Government
of Indonesia Perpres No. 110/2025 (revoking & replacing Perpres No. 98/2021; PermenLHK No. 21/2022 transitional, KLH/Kemenhut SRN PPI).

NOTE (`screening_proxy` ONLY):
- Under Verra VM0048 / VMD0055, project proponents CANNOT invent their own historical deforestation
  reference region or risk map for credit issuance. Official jurisdiction-wide 30 m VT0007 risk
  rasters and Activity Data allocations are published by Verra (or the approved JNR jurisdiction).
- This module implements a transparent, out-of-sample validated **Shadow VT0007 Risk Simulator**
  (L2-regularized logistic model calibrated on 2014-2019 JRC TMF loss and validated out-of-sample
  on 2020-2023 JRC TMF loss) strictly for VVB red-team auditing, baseline-inflation diagnostics,
  and educational reproducibility.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact Mann-Whitney U ROC-AUC without external ML dependencies."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s)
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return round(float(auc), 4)


def fit_shadow_vt0007_risk_model(
    *,
    X_features: np.ndarray,
    feature_names: list[str],
    forest_2014_mask: np.ndarray,
    defor_calib_2014_2019: np.ndarray,
    forest_2019_mask: np.ndarray,
    defor_val_2020_2023: np.ndarray,
    l2_reg: float = 1.0,
) -> dict[str, Any]:
    """Fit an L2-regularized logistic deforestation-risk model on 2014-2019 and validate on 2020-2023.

    Returns standardized model coefficients, continuous risk probability vector over all rows,
    out-of-sample ROC-AUC, and top-20% risk-stratum deforestation capture lift.
    """
    X = np.asarray(X_features, dtype=float)
    f14 = np.asarray(forest_2014_mask, dtype=bool)
    y_cal = np.asarray(defor_calib_2014_2019, dtype=int)
    f19 = np.asarray(forest_2019_mask, dtype=bool)
    y_val = np.asarray(defor_val_2020_2023, dtype=int)

    finite_rows = np.all(np.isfinite(X), axis=1)
    train_idx = f14 & finite_rows
    val_idx = f19 & finite_rows

    if int(train_idx.sum()) < 20 or int(y_cal[train_idx].sum()) < 3:
        raise ValueError("Insufficient 2014-2019 forest/deforestation training cells for Shadow VT0007 calibration.")

    X_train = X[train_idx]
    y_train = y_cal[train_idx].astype(float)
    mu = np.mean(X_train, axis=0)
    sigma = np.where(np.std(X_train, axis=0) > 1e-8, np.std(X_train, axis=0), 1.0)

    def _standardize(mat: np.ndarray) -> np.ndarray:
        z = (mat - mu) / sigma
        return np.column_stack([np.ones(len(z)), z])

    Z_train = _standardize(X_train)
    n_params = Z_train.shape[1]

    def _loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        logits = np.clip(Z_train @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        eps = 1e-12
        nll = -np.mean(y_train * np.log(p + eps) + (1.0 - y_train) * np.log(1.0 - p + eps))
        reg = 0.5 * l2_reg * float(np.sum(w[1:] ** 2)) / len(y_train)
        grad = (Z_train.T @ (p - y_train)) / len(y_train)
        grad[1:] += (l2_reg / len(y_train)) * w[1:]
        return float(nll + reg), grad

    res = minimize(_loss_and_grad, np.zeros(n_params), jac=True, method="BFGS")
    w_hat = res.x

    # Predict risk probability across all finite rows
    risk_prob = np.full(len(X), np.nan, dtype=float)
    Z_all = _standardize(X[finite_rows])
    logits_all = np.clip(Z_all @ w_hat, -30.0, 30.0)
    risk_prob[finite_rows] = 1.0 / (1.0 + np.exp(-logits_all))

    # Out-of-sample 2020-2023 validation strictly on 2019 surviving forest
    oos_auc = compute_roc_auc(y_val[val_idx], risk_prob[val_idx])
    val_scores = risk_prob[val_idx]
    val_y = y_val[val_idx]
    q80 = float(np.nanpercentile(val_scores, 80.0)) if len(val_scores) else 1.0
    top20_mask = val_scores >= q80
    total_val_defor = int(np.sum(val_y == 1))
    top20_share = float(np.sum(val_y[top20_mask] == 1)) / max(total_val_defor, 1)
    top20_lift = round(top20_share / 0.20, 2) if total_val_defor > 0 else 0.0

    # Calibration in-sample AUC for overfitting check
    insample_auc = compute_roc_auc(y_cal[train_idx], risk_prob[train_idx])

    coefs = {"intercept": round(float(w_hat[0]), 4)}
    for name, c in zip(feature_names, w_hat[1:]):
        coefs[name] = round(float(c), 4)

    return {
        "risk_probability": risk_prob,
        "coefficients": coefs,
        "train_forest_cells": int(train_idx.sum()),
        "train_defor_cells_2014_2019": int(y_cal[train_idx].sum()),
        "val_forest_cells_2019": int(val_idx.sum()),
        "val_defor_cells_2020_2023": total_val_defor,
        "insample_roc_auc_2014_2019": insample_auc,
        "oos_roc_auc_2020_2023": oos_auc,
        "oos_top20_capture_pct": round(100.0 * top20_share, 1),
        "oos_top20_capture_lift_x": top20_lift,
    }


def allocate_vt0007_activity_data(
    *,
    cell_area_ha: np.ndarray,
    forest_2023_mask: np.ndarray,
    risk_probability: np.ndarray,
    jurisdictional_annual_ad_ha_yr: float,
) -> dict[str, Any]:
    """Allocate jurisdictional annual Activity Data (`AD_J`, ha/yr) strictly proportional to VT0007 risk weights.

    Also computes the naive uniform-rate baseline (`AD_J * cell_forest_ha / total_forest_ha`) so
    baseline inflation (`(naive - vt0007) / vt0007`) can be audited transparently on every parcel.
    """
    area = np.asarray(cell_area_ha, dtype=float)
    f23 = np.asarray(forest_2023_mask, dtype=bool)
    risk = np.asarray(risk_probability, dtype=float)

    eligible = f23 & np.isfinite(risk) & (area > 0)
    weighted_risk = np.where(eligible, np.maximum(risk, 0.0) * area, 0.0)
    total_wr = float(np.sum(weighted_risk))
    total_forest_ha = float(np.sum(area[eligible]))

    if total_wr <= 0.0 or total_forest_ha <= 0.0:
        raise ValueError("Zero eligible 2023 forest or risk weight; cannot allocate VT0007 Activity Data.")

    vt0007_ad_ha_yr = jurisdictional_annual_ad_ha_yr * (weighted_risk / total_wr)
    uniform_ad_ha_yr = np.where(eligible, jurisdictional_annual_ad_ha_yr * (area / total_forest_ha), 0.0)

    # Exact mass conservation check: sum(allocated) == jurisdictional_annual_ad_ha_yr
    conservation_err = abs(float(np.sum(vt0007_ad_ha_yr)) - float(jurisdictional_annual_ad_ha_yr))

    return {
        "vt0007_allocated_ad_ha_yr": vt0007_ad_ha_yr,
        "uniform_naive_ad_ha_yr": uniform_ad_ha_yr,
        "total_eligible_forest_2023_ha": round(total_forest_ha, 2),
        "allocation_conservation_err_ha": round(conservation_err, 8),
    }


def compute_jnr_nesting_reconciliation(
    *,
    parcel_records: list[dict[str, Any]],
    jurisdictional_ad_ha_yr: float,
    pure_defor_ad_ha_yr: float = 0.0,
    ef_tco2e_ha: float = 550.0,
    degradation_ef_tco2e_ha: float = 110.0,
    jnr_buffer_pct: float = 20.0,
    leakage_pct: float = 15.0,
    provincial_contribution_pct: float = 20.0,
) -> dict[str, Any]:
    """Reconcile nested company PBPH project baselines against the provincial FREL cap (JNR v4.1 Scenario 2).

    Under Indonesia's NEK framework (Perpres No. 110/2025 & PermenLHK No. 7/2023), provincial governments
    host the jurisdictional FREL and public Results-Based Payments (RBP via BPDLH), while commercial
    carbon credit trading (Perdagangan Karbon) is executed by an authorized license/concession holder
    (e.g., PBPH company or Perhutanan Sosial) nested under the province with fiscal/BSP contributions
    returned to the province and local communities.

    Explicitly separates pure clear-cut deforestation (`ef_tco2e_ha`, VMD0055 AUD scope) from canopy
    degradation (`degradation_ef_tco2e_ha`) so degradation is NEVER multiplied by clear-cut EFs.
    """
    sum_proj_ad = sum(float(r["vt0007_allocated_ad_ha_yr"]) for r in parcel_records)
    sum_naive_ad = sum(float(r["naive_uniform_ad_ha_yr"]) for r in parcel_records)

    deg_ad_ha_yr = max(0.0, jurisdictional_ad_ha_yr - pure_defor_ad_ha_yr)
    defor_share = (pure_defor_ad_ha_yr / jurisdictional_ad_ha_yr) if jurisdictional_ad_ha_yr > 0 else 1.0
    blended_ef = defor_share * ef_tco2e_ha + (1.0 - defor_share) * degradation_ef_tco2e_ha

    aud_defor_frel_tco2e_yr = pure_defor_ad_ha_yr * ef_tco2e_ha
    deg_frel_tco2e_yr = deg_ad_ha_yr * degradation_ef_tco2e_ha
    jurisdictional_frel_tco2e_yr = aud_defor_frel_tco2e_yr + deg_frel_tco2e_yr

    gross_proj_aud_tco2e_yr = (sum_proj_ad * defor_share) * ef_tco2e_ha
    gross_proj_blended_tco2e_yr = sum_proj_ad * blended_ef
    net_ceiling_blended = gross_proj_blended_tco2e_yr * (1.0 - jnr_buffer_pct / 100.0) * (1.0 - leakage_pct / 100.0)
    prov_contrib = net_ceiling_blended * (provincial_contribution_pct / 100.0)
    company_retained = net_ceiling_blended - prov_contrib

    return {
        "compliance_level": "screening_proxy",
        "jnr_scenario": "JNR_v4.1_Scenario_2",
        "proponent_governance_model": "PBPH_Concession_Company_Nested_Under_Provincial_ERP",
        "jurisdictional_aoi_disturbance_ad_ha_yr": round(jurisdictional_ad_ha_yr, 2),
        "jurisdictional_aoi_pure_defor_ad_ha_yr": round(pure_defor_ad_ha_yr, 2),
        "jurisdictional_aoi_degradation_ad_ha_yr": round(deg_ad_ha_yr, 2),
        "jurisdictional_aoi_frel_ad_ha_yr": round(jurisdictional_ad_ha_yr, 2),
        "jurisdictional_aoi_aud_defor_tco2e_yr": round(aud_defor_frel_tco2e_yr, 1),
        "jurisdictional_aoi_degradation_tco2e_yr": round(deg_frel_tco2e_yr, 1),
        "jurisdictional_aoi_frel_tco2e_yr": round(jurisdictional_frel_tco2e_yr, 1),
        "sum_nested_parcels_vt0007_ad_ha_yr": round(sum_proj_ad, 2),
        "sum_nested_parcels_naive_ad_ha_yr": round(sum_naive_ad, 2),
        "nested_share_of_aoi_frel_pct": round(100.0 * sum_proj_ad / max(jurisdictional_ad_ha_yr, 1e-6), 2),
        "within_jurisdictional_frel_cap": sum_proj_ad <= jurisdictional_ad_ha_yr + 1e-6,
        "clearcut_ef_tco2e_ha": ef_tco2e_ha,
        "degradation_ef_tco2e_ha": degradation_ef_tco2e_ha,
        "blended_disturbance_ef_tco2e_ha": round(blended_ef, 1),
        "gross_nested_aud_defor_only_tco2e_yr": round(gross_proj_aud_tco2e_yr, 1),
        "gross_nested_baseline_tco2e_yr": round(gross_proj_blended_tco2e_yr, 1),
        "assumed_project_effectiveness_pct": 100.0,
        "net_screening_after_buffer_and_leakage_tco2e_yr": round(net_ceiling_blended, 1),
        "jnr_buffer_pool_pct": jnr_buffer_pct,
        "illustrative_leakage_assumption_pct": leakage_pct,
        "illustrative_provincial_bsp_contribution_pct": provincial_contribution_pct,
        "provincial_and_community_contribution_tco2e_yr": round(prov_contrib, 1),
        "company_pbph_retained_screening_tco2e_yr": round(company_retained, 1),
        "note": (
            "NOTE (screening_proxy): Shadow VT0007 allocation uses pixel-counted JRC TMF disturbance (not sample-based "
            "Olofsson AD as required by JNR v4.1/VMD0055). In Indonesia, provincial governments receive public RBP via BPDLH "
            "and cannot sell commercial carbon credits directly; nested commercial trading requires an authorized PBPH / "
            "Perhutanan Sosial / KPH entity collaborating with the province (with PNBP & provincial BSP contributions). "
            "VMD0055 covers AUD only, has NO 15% default leakage rate (unmitigated DLF = 100%), and net_screening_* assumes "
            "an upper-bound 100% effectiveness ceiling. Requires official Verra VT0007 rasters, ground biomass plots, "
            "provincial ER-P nesting agreement, and KLH/Kemenhut SRN PPI authorization (Perpres No. 110/2025)."
        ),
    }


def evaluate_jnr_vm0048_stress_tests(
    *,
    model_stats: dict[str, Any],
    parcel_records: list[dict[str, Any]],
    nesting_summary: dict[str, Any],
    podes_summary: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build all 6 Adversarial Twin-Track Red-Team Stress-Tests (`ST-07-*`) for JNR + VM0048."""
    st_cfg = cfg.get("stress_test", {})
    min_auc = float(st_cfg.get("min_oos_roc_auc", 0.70))
    max_inf_pct = float(st_cfg.get("max_baseline_inflation_pct", 25.0))

    checks: list[dict[str, Any]] = []
    flags: list[str] = []

    # 1. Mandatory Methodological Honesty Gate: Official Verra VT0007 Allocation Required
    checks.append(
        {
            "check_id": "ST-07-OFFICIAL-VT0007-DATA-REQUIRED",
            "attack_vector": "Submitting a locally fitted shadow deforestation-risk simulator instead of Verra's official jurisdiction-wide VT0007 risk raster & Activity Data allocation",
            "status": "FAIL",
            "observed_value": {
                "risk_model_source": "shadow_vt0007_aoi_simulator",
                "official_verra_vt0007_raster_ingested": False,
            },
            "threshold": {"official_verra_vt0007_raster_required": True},
            "interpretation": (
                "Under Verra VM0048 v1.0 & VMD0055 v1.1, projects may NOT self-generate their own reference region "
                "or deforestation risk allocation for issuance. This Shadow VT0007 model is strictly a screening_proxy "
                "for pre-feasibility auditing until official Verra / JNR Kalimantan Timur risk rasters are ingested."
            ),
        }
    )
    flags.append(
        "[ST-07-OFFICIAL-VT0007-DATA-REQUIRED] Ingest official Verra VT0007 jurisdiction-wide deforestation risk raster & Activity Data table prior to VM0048 validation."
    )

    # 2. Out-of-Sample 2020-2023 Risk Model Skill (ROC-AUC & Top-20% Capture Lift)
    oos_auc = float(model_stats.get("oos_roc_auc_2020_2023", 0.0))
    lift_x = float(model_stats.get("oos_top20_capture_lift_x", 0.0))
    st2_status = "PASS" if (not math.isnan(oos_auc) and oos_auc >= min_auc) else ("WARN" if oos_auc >= 0.62 else "FAIL")
    checks.append(
        {
            "check_id": "ST-07-OUT-OF-SAMPLE-RISK-SKILL",
            "attack_vector": "Testing whether the 2014-2019 calibrated deforestation risk map predicts true 2020-2023 out-of-sample forest loss better than random chance",
            "status": st2_status,
            "observed_value": {
                "insample_roc_auc_2014_2019": model_stats.get("insample_roc_auc_2014_2019"),
                "oos_roc_auc_2020_2023": oos_auc,
                "oos_top20_capture_pct": model_stats.get("oos_top20_capture_pct"),
                "oos_top20_capture_lift_x": lift_x,
            },
            "threshold": {"min_oos_roc_auc": min_auc},
            "interpretation": (
                f"Calibrated on 2014-2019 JRC TMF forest disturbance (degradation + deforestation, {model_stats['train_defor_cells_2014_2019']} cells), "
                f"the Shadow VT0007 model achieves out-of-sample 2020-2023 ROC-AUC = {oos_auc:.3f} and captures {model_stats['oos_top20_capture_pct']:.1f}% "
                f"of actual 2020-2023 forest disturbance inside the top 20% risk stratum ({lift_x:.2f}x random)."
            ),
        }
    )

    # 3. Baseline Inflation Gap (Old Uniform Reference-Region Baseline vs VM0048 Risk Allocation)
    inflated = [
        {
            "parcel_id": r["parcel_id"],
            "inflation_pct": r["naive_vs_vt0007_inflation_pct"],
        }
        for r in parcel_records
        if r.get("naive_vs_vt0007_inflation_pct") is not None and float(r["naive_vs_vt0007_inflation_pct"]) > max_inf_pct
    ]
    st3_status = "FAIL" if inflated else "PASS"
    checks.append(
        {
            "check_id": "ST-07-BASELINE-INFLATION-GAP",
            "attack_vector": "Comparing legacy uniform reference-region baselines against VM0048/VT0007 risk-weighted allocation to detect over-crediting on remote low-risk interior forest",
            "status": st3_status,
            "observed_value": {
                "parcels_inflated_above_threshold": inflated,
                "max_parcel_inflation_pct": max((x["inflation_pct"] for x in inflated), default=0.0),
            },
            "threshold": {"max_baseline_inflation_pct": max_inf_pct},
            "interpretation": (
                f"{len(inflated)} stratum/strata ({', '.join(x['parcel_id'] for x in inflated) or 'none'}) would suffer "
                f">{max_inf_pct:.0f}% baseline inflation under a legacy uniform landscape rate compared with VT0007 risk-weighted "
                "allocation, demonstrating why VM0048 shifts allocation from remote interior HL/HPT to active deforestation frontiers."
            ),
        }
    )
    if st3_status != "PASS":
        flags.append(
            f"[ST-07-BASELINE-INFLATION-GAP] Reject uniform project baselines on low-risk strata ({', '.join(x['parcel_id'] for x in inflated)}); enforce VT0007 risk-weighted allocation."
        )

    # 4. Planned vs. Unplanned Eligibility (HPT / HP / HPK / APL Production & Conversion Zones)
    planned_risk_parcels = [
        r["parcel_id"]
        for r in parcel_records
        if r["dominant_kh_code"] in ("HPT", "HP", "HPK", "APL") or float(r.get("apl_hp_hpk_share_pct", 0.0)) >= 30.0
    ]
    st4_status = "FAIL" if len(planned_risk_parcels) >= 2 else ("WARN" if planned_risk_parcels else "PASS")
    checks.append(
        {
            "check_id": "ST-07-PLANNED-VS-UNPLANNED-ELIGIBILITY",
            "attack_vector": "Conflating legally licensed timber/conversion permits (PBPH in HPT/HP, HGU/IUP in HPK/APL) with unplanned deforestation eligible under VMD0055",
            "status": st4_status,
            "observed_value": {
                "parcels_in_hpt_hp_hpk_apl": planned_risk_parcels,
            },
            "threshold": {"require_unplanned_evidence_when_production_or_apl_ge_30pct": True},
            "interpretation": (
                f"{len(planned_risk_parcels)} of {len(parcel_records)} strata ({', '.join(planned_risk_parcels) or 'none'}) "
                "sit predominantly inside Production Forest (HPT/HP) or conversion zones (HPK/APL) where PBPH selective logging "
                "or licensed clearing may constitute PLANNED activity ineligible under VMD0055 AUD. VVB must inspect active PBPH/HGU/IUP registries."
            ),
        }
    )
    if st4_status != "PASS":
        flags.append(
            f"[ST-07-PLANNED-VS-UNPLANNED-ELIGIBILITY] Verify absence of active legal logging/clearing permits (PBPH/HGU/IUP) on {', '.join(planned_risk_parcels)} before claiming unplanned REDD+."
        )

    # 5. Mandatory Indonesian 3-Party JNR Gate: PBPH Company + Provincial ER-P + Central SRN PPI (Perpres 110/2025)
    checks.append(
        {
            "check_id": "ST-07-JNR-NESTING-AND-SRN-PPI-GATE",
            "attack_vector": "Treating a provincial government as a direct commercial VCU seller or issuing nested PBPH company credits without provincial FREL carve-out, benefit-sharing contribution, and central SRN PPI authorization (Perpres No. 110/2025)",
            "status": "FAIL",
            "observed_value": {
                "within_aoi_frel_cap": nesting_summary["within_jurisdictional_frel_cap"],
                "nested_share_of_aoi_frel_pct": nesting_summary["nested_share_of_aoi_frel_pct"],
                "proponent_governance_model": nesting_summary["proponent_governance_model"],
                "pbph_concession_carbon_addendum_verified": False,
                "written_provincial_erp_nesting_and_bsp_contribution_agreement": False,
                "srn_ppi_authorization_obtained": False,
            },
            "threshold": {
                "three_party_pbph_province_srn_ppi_required": True,
            },
            "interpretation": (
                "Under Indonesia's NEK rules (Perpres No. 110/2025 & PermenLHK No. 7/2023), provincial governments host the "
                "jurisdictional FREL and receive public Results-Based Payments (RBP via BPDLH) rather than selling commercial "
                "carbon credits directly. Nested commercial VCU issuance must be executed by an authorized PBPH concession "
                "(or Perhutanan Sosial / KPH) entity collaborating with the province, with formal FREL carve-out, PNBP and "
                "provincial/community benefit-sharing contribution, and central KLH/Kemenhut SRN PPI authorization."
            ),
        }
    )
    flags.append(
        "[ST-07-JNR-NESTING-AND-SRN-PPI-GATE] Execute three-party nesting: verified PBPH/Multi-Usaha carbon permit + provincial ER-P FREL carve-out & benefit-sharing contribution + KLH/Kemenhut SRN PPI authorization (Perpres 110/2025)."
    )

    # 6. VMD0055 Leakage Belt & BPS PODES 2024 Community Safeguards
    p_vill = int(podes_summary.get("core_villages_matched", 0))
    p_fire = int(podes_summary.get("villages_with_karhutla_2023_24", 0))
    p_sf = int(podes_summary.get("villages_with_social_forestry", 0))
    p_tkd = int(podes_summary.get("villages_with_tanah_kas_or_ulayat", 0))
    st6_status = "WARN" if p_vill > 0 else "FAIL"
    checks.append(
        {
            "check_id": "ST-07-LEAKAGE-BELT-AND-PODES-SAFEGUARDS",
            "attack_vector": "Displacing smallholder agriculture or timber extraction into the 5 km VMD0055 leakage belt (note: VMD0055 unmitigated DLF defaults to 100%!) without village FPIC",
            "status": st6_status,
            "observed_value": {
                "core_podes_villages_matched": p_vill,
                "villages_with_social_forestry": p_sf,
                "villages_with_tanah_kas_or_ulayat": p_tkd,
                "villages_with_karhutla_2023_24": p_fire,
                "illustrative_leakage_assumption_pct": nesting_summary["illustrative_leakage_assumption_pct"],
            },
            "threshold": {"require_fpic_and_leakage_mitigation_plan": True},
            "interpretation": (
                f"Across {p_vill} matched AOI villages (BPS PODES 2024), {p_sf} hold Social Forestry, {p_tkd} report "
                f"Tanah Kas Desa / ulayat, and {p_fire} experienced 2023-24 karhutla. Requires participatory livelihood "
                "benefit-sharing (FCPF Benefit Sharing Plan alignment) and VMD0055 leakage monitoring."
            ),
        }
    )
    flags.append(
        "[ST-07-LEAKAGE-BELT-AND-PODES-SAFEGUARDS] Align village FPIC & benefit-sharing with East Kalimantan FCPF Benefit Sharing Plan and monitor 5 km leakage belt."
    )

    return checks, flags
