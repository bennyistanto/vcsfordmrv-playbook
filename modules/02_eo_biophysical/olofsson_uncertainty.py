"""Module 02 Accuracy & Uncertainty Engine: Olofsson et al. (2014) + Verra VM0047 Deductions.

Implements the exact stratified error-adjusted area & accuracy estimators from:
    Olofsson, P., Foody, G. M., Herold, M., Stehman, S. V., Woodcock, C. E., & Wulder, M. A. (2014).
    "Good practices for estimating area and assessing accuracy of land change."
    Remote Sensing of Environment, 148, 42-57.

And propagates combined Activity Data (area) + Stocking Index + Allometric Calibration uncertainty
into a Verra VM0047 Section 8.5 screening conservativeness deduction and sign-aware Minimum
Detectable Effect (MDE) red-team check.

NOTE:
- Olofsson et al. (2014) strictly requires an INDEPENDENT reference sample (visual interpretation
  of high-resolution imagery such as Planet NICFI or ground field plots) drawn via stratified
  random sampling with adequate sample sizes (typically >= 50 per change stratum).
- Under Verra VM0047 Section 8.5, ex-post uncertainty uses the two-sided 90% CI half-width with
  a 10% allowance and a hard 100% zero-crediting cap when uncertainty exceeds the removal estimate.
  Playbook `deduction_threshold_pct` (default 15.0% in `project_template.yaml`) is an internal
  stress-test warning trigger, while both the playbook trigger and VM0047 10% allowance are reported.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class OlofssonResult:
    """Stratified area-adjusted accuracy and error-adjusted area estimates (RFC-8259 JSON-safe)."""

    class_names: list[str]
    total_area_ha: float
    confidence_level: float
    row_sample_sizes: dict[str, int]
    overall_accuracy: float
    overall_accuracy_se: float
    map_areas_ha: dict[str, float]
    adjusted_areas_ha: dict[str, float]
    area_se_ha: dict[str, float]
    area_ci_halfwidth_ha: dict[str, float]
    area_rel_uncertainty_pct: dict[str, float | None]
    naive_vs_adjusted_bias_pct: dict[str, float | None]
    users_accuracy: dict[str, float]
    users_accuracy_se: dict[str, float]
    producers_accuracy: dict[str, float]
    producers_accuracy_se: dict[str, float]
    reference_source_type: str


def compute_olofsson_2014(
    confusion_matrix: np.ndarray | list[list[int]],
    map_areas_ha: list[float] | np.ndarray,
    class_names: list[str],
    *,
    confidence_level: float = 0.95,
    reference_source_type: str = "independent_field_or_highres",
) -> OlofssonResult:
    """Compute exact Olofsson et al. (2014) stratified area-adjusted estimates (Eqs. 1-10)."""
    n_mat = np.asarray(confusion_matrix, dtype=float)
    areas = np.asarray(map_areas_ha, dtype=float)

    if n_mat.ndim != 2 or n_mat.shape[0] != n_mat.shape[1]:
        raise ValueError(f"confusion_matrix must be square (q x q); got shape {n_mat.shape}.")
    q = n_mat.shape[0]
    if len(areas) != q or len(class_names) != q:
        raise ValueError("map_areas_ha and class_names must match confusion_matrix dimension q.")
    if np.any(n_mat < 0):
        raise ValueError("confusion_matrix counts must be non-negative.")
    if np.any(areas <= 0):
        raise ValueError("All mapped stratum areas must be strictly positive.")

    n_row = n_mat.sum(axis=1)
    if np.any(n_row < 2):
        raise ValueError(
            "Every mapped stratum row must have n_{i.} >= 2 independent reference samples "
            f"(got row totals {n_row.tolist()})."
        )

    total_area_ha = float(areas.sum())
    w = areas / total_area_ha

    # Area proportion matrix p_hat_{ij} = W_i * (n_{ij} / n_{i.}) (Eq. 4)
    p_mat = (w[:, None]) * (n_mat / n_row[:, None])

    # Error-adjusted class area proportions p_hat_{.j} and areas A_hat_j (Eqs. 8-9)
    p_col = p_mat.sum(axis=0)
    adj_areas = total_area_ha * p_col

    # Standard error of p_hat_{.j} (Eq. 10)
    var_p_col = np.sum((w[:, None] * p_mat - p_mat**2) / (n_row[:, None] - 1.0), axis=0)
    se_p_col = np.sqrt(np.maximum(var_p_col, 0.0))
    se_areas = total_area_ha * se_p_col

    z_crit = float(stats.norm.ppf(0.5 + confidence_level / 2.0))
    ci_areas = z_crit * se_areas

    # Overall accuracy O & SE(O) (Eqs. 1, 5)
    p_diag = np.diag(p_mat)
    user_acc = np.diag(n_mat) / n_row  # Eq. 2
    overall_acc = float(p_diag.sum())
    var_overall = float(np.sum((w**2) * user_acc * (1.0 - user_acc) / (n_row - 1.0)))
    se_overall = float(np.sqrt(max(var_overall, 0.0)))

    # User's accuracy SE (Eq. 6)
    se_user = np.sqrt(np.maximum(user_acc * (1.0 - user_acc) / (n_row - 1.0), 0.0))

    # Producer's accuracy P_j & SE(P_j) (Eqs. 3, 7)
    prod_acc = np.zeros(q, dtype=float)
    se_prod = np.zeros(q, dtype=float)
    for j in range(q):
        if p_col[j] <= 1e-12:
            prod_acc[j] = 0.0
            se_prod[j] = 0.0
            continue
        p_j = p_mat[j, j] / p_col[j]
        prod_acc[j] = p_j
        term1 = (w[j] ** 2) * ((1.0 - p_j) ** 2) * user_acc[j] * (1.0 - user_acc[j]) / (n_row[j] - 1.0)
        term2 = 0.0
        for i in range(q):
            if i == j:
                continue
            r_ij = n_mat[i, j] / n_row[i]
            term2 += (w[i] ** 2) * r_ij * (1.0 - r_ij) / (n_row[i] - 1.0)
        var_pj = (term1 + (p_j**2) * term2) / (p_col[j] ** 2)
        se_prod[j] = float(np.sqrt(max(var_pj, 0.0)))

    map_areas_dict = {name: round(float(areas[i]), 4) for i, name in enumerate(class_names)}
    adj_areas_dict = {name: round(float(adj_areas[i]), 4) for i, name in enumerate(class_names)}
    se_areas_dict = {name: round(float(se_areas[i]), 4) for i, name in enumerate(class_names)}
    ci_areas_dict = {name: round(float(ci_areas[i]), 4) for i, name in enumerate(class_names)}
    # Use None (never float('inf')) for undefined ratios when adjusted area is 0 (strict RFC-8259 JSON)
    rel_unc_dict: dict[str, float | None] = {
        name: round(100.0 * float(ci_areas[i]) / float(adj_areas[i]), 2)
        if adj_areas[i] > 1e-9
        else None
        for i, name in enumerate(class_names)
    }
    bias_dict: dict[str, float | None] = {
        name: round(100.0 * (float(areas[i]) - float(adj_areas[i])) / float(adj_areas[i]), 2)
        if adj_areas[i] > 1e-9
        else None
        for i, name in enumerate(class_names)
    }

    return OlofssonResult(
        class_names=list(class_names),
        total_area_ha=round(total_area_ha, 4),
        confidence_level=confidence_level,
        row_sample_sizes={name: int(n_row[i]) for i, name in enumerate(class_names)},
        overall_accuracy=round(overall_acc, 4),
        overall_accuracy_se=round(se_overall, 4),
        map_areas_ha=map_areas_dict,
        adjusted_areas_ha=adj_areas_dict,
        area_se_ha=se_areas_dict,
        area_ci_halfwidth_ha=ci_areas_dict,
        area_rel_uncertainty_pct=rel_unc_dict,
        naive_vs_adjusted_bias_pct=bias_dict,
        users_accuracy={name: round(float(user_acc[i]), 4) for i, name in enumerate(class_names)},
        users_accuracy_se={name: round(float(se_user[i]), 4) for i, name in enumerate(class_names)},
        producers_accuracy={name: round(float(prod_acc[i]), 4) for i, name in enumerate(class_names)},
        producers_accuracy_se={name: round(float(se_prod[i]), 4) for i, name in enumerate(class_names)},
        reference_source_type=reference_source_type,
    )


def evaluate_olofsson_validity_stress_test(
    olof_res: OlofssonResult,
    *,
    min_stratum_samples: int = 50,
    min_class_accuracy: float = 0.70,
) -> dict[str, Any]:
    """Red-Team Stress-Test (`ST-02-OLOFSSON-VALIDITY`) verifying reference independence & sample size."""
    under_sampled = {
        k: v for k, v in olof_res.row_sample_sizes.items() if v < min_stratum_samples
    }
    low_ua = {k: v for k, v in olof_res.users_accuracy.items() if v < min_class_accuracy}
    low_pa = {k: v for k, v in olof_res.producers_accuracy.items() if v < min_class_accuracy}
    synthetic_ref = olof_res.reference_source_type != "independent_field_or_highres"

    if synthetic_ref:
        status = "FAIL"
        interp = (
            f"Olofsson validation used '{olof_res.reference_source_type}' instead of an independent "
            "high-resolution (e.g., Planet NICFI) or ground field reference sample."
        )
    elif under_sampled or low_ua or low_pa:
        status = "WARN"
        interp = (
            f"Independent sample present, but under-sampled strata (<{min_stratum_samples}: {under_sampled}) "
            f"or low accuracy (<{min_class_accuracy}: UA={low_ua}, PA={low_pa}) detected."
        )
    else:
        status = "PASS"
        interp = (
            f"Independent stratified sample passed adequacy checks (OA={olof_res.overall_accuracy:.3f}, "
            f"all strata >= {min_stratum_samples} samples)."
        )

    return {
        "check_id": "ST-02-OLOFSSON-VALIDITY",
        "attack_vector": "Olofsson et al. (2014) reference-sample independence & stratum adequacy",
        "status": status,
        "observed_value": {
            "reference_source_type": olof_res.reference_source_type,
            "row_sample_sizes": olof_res.row_sample_sizes,
            "under_sampled_strata": under_sampled,
            "low_users_accuracy": low_ua,
            "low_producers_accuracy": low_pa,
        },
        "threshold": {
            "reference_source_type": "independent_field_or_highres",
            "min_stratum_samples": min_stratum_samples,
            "min_class_accuracy": min_class_accuracy,
        },
        "interpretation": interp,
    }


def compute_uncertainty_deduction_and_mde(
    *,
    area_rel_uncertainty_pct: float | None,
    stock_or_si_rel_uncertainty_pct: float | None,
    net_signal_value: float,
    net_signal_ci_halfwidth: float,
    net_signal_se: float | None = None,
    confidence_level: float = 0.90,
    area_confidence_level: float | None = None,
    calibration_rel_uncertainty_pct: float = 25.0,
    deduction_threshold_pct: float = 15.0,
    vm0047_allowance_pct: float = 10.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Propagate AD x SI x Calibration uncertainty and run sign-aware MDE + VM0047 deduction check.

    - Strictly requires matching `confidence_level` when `area_confidence_level` is provided.
    - Sign-aware detectability: ARR removals require `net_signal_value > abs(net_signal_ci_halfwidth)`
      (negative canopy loss/reversals NEVER pass MDE screening).
    - Separates two-sided CI half-width (50% power) from true 80%-power MDE `(z_{1-a/2} + z_0.80) * SE`.
    - Reports both the playbook screening deduction (`deduction_threshold_pct = 15%`) and the
      VM0047 Section 8.5 `10%` allowance + hard `100%` zero-crediting cap.
    """
    if area_confidence_level is not None and abs(area_confidence_level - confidence_level) > 1e-6:
        raise ValueError(
            f"Confidence-level mismatch: area uncertainty uses {area_confidence_level}, "
            f"but signal uncertainty uses {confidence_level}. Align both before quadrature."
        )

    ci_hw = abs(float(net_signal_ci_halfwidth))
    ci_pct_label = int(round(confidence_level * 100))

    # True 80%-power MDE if SE is supplied; otherwise report CI half-width explicitly
    z_alpha = float(stats.norm.ppf(0.5 + confidence_level / 2.0))
    z_power = float(stats.norm.ppf(0.80))
    if net_signal_se is not None and net_signal_se >= 0.0:
        mde_80_power = round((z_alpha + z_power) * float(net_signal_se), 5)
    else:
        mde_80_power = round(ci_hw * (z_alpha + z_power) / max(z_alpha, 1e-6), 5)

    # Positive-removal sign-aware detectability (negative signal = reversal -> FAIL)
    positive_detectable = (net_signal_value > 0.0) and (net_signal_value > ci_hw)
    ci_to_signal_ratio = (
        round(ci_hw / abs(net_signal_value), 3) if abs(net_signal_value) > 1e-9 else None
    )

    if area_rel_uncertainty_pct is None or stock_or_si_rel_uncertainty_pct is None or net_signal_value <= 0.0:
        combined_pct: float | None = None
        deduction_triggered = True
        deduction_pct = 100.0
        vm0047_deduction_pct = 100.0
    else:
        u_ad = max(float(area_rel_uncertainty_pct), 0.0)
        u_si = max(float(stock_or_si_rel_uncertainty_pct), 0.0)
        u_cal = max(float(calibration_rel_uncertainty_pct), 0.0)
        combined_pct = round(float(np.sqrt(u_ad**2 + u_si**2 + u_cal**2)), 2)

        # Hard 100% cap when uncertainty exceeds 100% (removal indistinguishable from zero)
        if combined_pct >= 100.0 or not positive_detectable:
            deduction_triggered = True
            deduction_pct = 100.0
            vm0047_deduction_pct = 100.0
        else:
            deduction_triggered = combined_pct > deduction_threshold_pct
            deduction_pct = (
                round(min(combined_pct - deduction_threshold_pct, 100.0), 2)
                if deduction_triggered
                else 0.0
            )
            vm0047_deduction_pct = (
                round(min(combined_pct - vm0047_allowance_pct, 100.0), 2)
                if combined_pct > vm0047_allowance_pct
                else 0.0
            )

    conservative_multiplier = round(max(0.0, 1.0 - vm0047_deduction_pct / 100.0), 4)

    budget = {
        "confidence_level": confidence_level,
        "area_rel_uncertainty_pct": None if area_rel_uncertainty_pct is None else round(float(area_rel_uncertainty_pct), 2),
        "stock_or_si_rel_uncertainty_pct": None if stock_or_si_rel_uncertainty_pct is None else round(float(stock_or_si_rel_uncertainty_pct), 2),
        "calibration_rel_uncertainty_pct": round(float(calibration_rel_uncertainty_pct), 2),
        "combined_rel_uncertainty_pct": combined_pct,
        "playbook_warning_threshold_pct": deduction_threshold_pct,
        "vm0047_sec85_allowance_pct": vm0047_allowance_pct,
        "deduction_triggered": deduction_triggered,
        "playbook_excess_deduction_pct": deduction_pct,
        "vm0047_sec85_deduction_pct": vm0047_deduction_pct,
        "conservative_multiplier": conservative_multiplier,
        "ci_halfwidth": round(ci_hw, 5),
        "mde_80pct_power": mde_80_power,
        "net_signal_value": round(net_signal_value, 5),
        "positive_signal_exceeds_ci": positive_detectable,
    }

    if net_signal_value <= 0.0:
        mde_status = "FAIL"
        interp = (
            f"Net Stocking Index change is non-positive ({net_signal_value:+.4f} +/- {ci_hw:.4f} at {ci_pct_label}% CI); "
            "indicates net canopy loss/reversal or zero gain (uncreditable under VM0047)."
        )
    elif not positive_detectable:
        mde_status = "FAIL"
        interp = (
            f"Net Stocking Index gain ({net_signal_value:+.4f}) is smaller than its {ci_pct_label}% CI half-width "
            f"(+/- {ci_hw:.4f}; 80%-power MDE={mde_80_power:.4f}); statistically indistinguishable from noise."
        )
    elif combined_pct is not None and combined_pct > vm0047_allowance_pct:
        mde_status = "WARN"
        interp = (
            f"Positive gain exceeds {ci_pct_label}% CI, but combined uncertainty ({combined_pct:.1f}%, "
            f"including {calibration_rel_uncertainty_pct:.0f}% calibration floor) exceeds VM0047's "
            f"{vm0047_allowance_pct:.0f}% allowance (deduction={vm0047_deduction_pct:.1f}%)."
        )
    else:
        mde_status = "PASS"
        interp = (
            f"Positive gain ({net_signal_value:+.4f}) exceeds {ci_pct_label}% CI (+/- {ci_hw:.4f}) "
            f"with combined uncertainty ({combined_pct:.1f}%) within VM0047 {vm0047_allowance_pct:.0f}% allowance."
        )

    mde_check = {
        "check_id": "ST-02-MDE-UNCERTAINTY",
        "attack_vector": f"Sign-aware Signal-to-Noise ({ci_pct_label}% CI & 80%-power MDE) & VM0047 Section 8.5 deduction",
        "status": mde_status,
        "observed_value": {
            "combined_rel_uncertainty_pct": combined_pct,
            "vm0047_sec85_deduction_pct": vm0047_deduction_pct,
            "ci_to_signal_ratio": ci_to_signal_ratio,
            "mde_80pct_power": mde_80_power,
        },
        "threshold": {
            "vm0047_sec85_allowance_pct": vm0047_allowance_pct,
            "playbook_warning_threshold_pct": deduction_threshold_pct,
            "max_ci_to_signal_ratio": 1.0,
        },
        "interpretation": interp,
    }
    return budget, mde_check
