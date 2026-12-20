"""Module 02 accuracy and uncertainty: Olofsson et al. (2014) diagnostics + VM0047 v1.1 Eq. (28).

1. Olofsson, P., Foody, G. M., Herold, M., Stehman, S. V., Woodcock, C. E., & Wulder, M. A. (2014).
   "Good practices for estimating area and assessing accuracy of land change." Remote Sensing of
   Environment, 148, 42-57. doi:10.1016/j.rse.2014.02.015
   Stratified error-adjusted area and accuracy estimators. Olofsson et al. report approximate 95%
   confidence intervals (estimate +/- 1.96 SE); that is the default here.

2. Verra VM0047 v1.1 (14 May 2025), Section 8.5.1 "Area-based Quantification of Uncertainty",
   Eq. (28) (https://verra.org/wp-content/uploads/2025/05/VM0047-v1.1_Final.pdf):
       UNC_t = MIN(100%, MAX(0, (T x sqrt(SE_p,t=0^2 + SE_p,t^2 - 2 rho SE_p,t=0 SE_p,t) / dC) - 0.10) x 100)
   with T the two-tailed Student t critical value at alpha = 0.10, SE the standard errors of the mean
   carbon stock estimates from field measurement at t=0 and t, rho their correlation (permanent plots
   only, else 0) and dC the mean carbon stock change. Section 8.5.1 states that project area
   uncertainty "is assumed to be zero" and "The performance benchmark is assumed to have zero
   uncertainty". Section 8.5 also makes a project ineligible for crediting (CR_t = 0) where the
   half-width of the two-sided 90% CI exceeds 100% of the removal estimate.

NOTE:
- Olofsson area uncertainty and remote-sensing Stocking Index noise are therefore NOT inputs to the
  VM0047 deduction. This module reports them only as separately labelled diagnostics.
- UNC_t needs field-plot carbon stock data. Without it, `compute_vm0047_unc_eq28` returns status
  `not_computable_no_field_plots` and no deduction is reported.
- Olofsson et al. (2014) requires an independent reference sample (e.g. high-resolution visual
  interpretation or field plots) drawn by stratified random sampling.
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
    """Olofsson et al. (2014) stratified estimators: accuracy (Eqs. 1-7), area (Eqs. 8-11)."""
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

    # Standard error of p_hat_{.j} (Eq. 10) and of the area S(A_j) = A x S(p_.j) (Eq. 11)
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


def compute_vm0047_unc_eq28(
    *,
    se_stock_t0: float | None,
    se_stock_t: float | None,
    mean_stock_change: float | None,
    n_field_plots: int | None,
    rho: float = 0.0,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """VM0047 v1.1 Section 8.5.1, Eq. (28): uncertainty in cumulative removals UNC_t (%).

    Inputs come from field-plot inventory (t CO2e): standard errors of the mean carbon stock at t=0 and
    t, their correlation `rho` (permanent plots; 0 for independent measurements) and the mean stock
    change. T is the two-tailed Student t critical value at `alpha` = 0.10; VM0047 does not state the
    degrees of freedom, so df = n_field_plots - 1 is used (implementation choice, reported).
    Area and performance-benchmark uncertainty are zero by Section 8.5.1 and are not inputs.
    """
    base: dict[str, Any] = {
        "source": "VM0047 v1.1 Section 8.5.1, Eq. (28)",
        "area_uncertainty_pct": 0.0,
        "performance_benchmark_uncertainty_pct": 0.0,
        "alpha": alpha,
        "allowance_fraction": 0.10,
    }
    missing = [
        name
        for name, val in (
            ("se_stock_t0", se_stock_t0),
            ("se_stock_t", se_stock_t),
            ("mean_stock_change", mean_stock_change),
            ("n_field_plots", n_field_plots),
        )
        if val is None
    ]
    if missing:
        return {
            **base,
            "status": "not_computable_no_field_plots",
            "missing_inputs": missing,
            "unc_t_pct": None,
            "half_width_90ci_pct_of_removals": None,
            "crediting_blocked_halfwidth_exceeds_100pct": None,
            "note": (
                "UNC_t requires field-plot carbon stock estimates at t=0 and t. No field plots exist in this "
                "repository, so no VM0047 uncertainty deduction is reported."
            ),
        }
    if n_field_plots is None or n_field_plots < 2:
        raise ValueError("n_field_plots must be >= 2 to form a t critical value.")
    if mean_stock_change is None or mean_stock_change <= 0.0:
        return {
            **base,
            "status": "not_computable_nonpositive_stock_change",
            "unc_t_pct": None,
            "half_width_90ci_pct_of_removals": None,
            "crediting_blocked_halfwidth_exceeds_100pct": True,
        }
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=int(n_field_plots) - 1))
    var = float(se_stock_t0) ** 2 + float(se_stock_t) ** 2 - 2.0 * float(rho) * float(se_stock_t0) * float(se_stock_t)
    rel_hw = t_crit * float(np.sqrt(max(var, 0.0))) / float(mean_stock_change)
    unc = min(100.0, max(0.0, (rel_hw - 0.10) * 100.0))  # Eq. (28)
    return {
        **base,
        "status": "computed",
        "t_critical": round(t_crit, 4),
        "df": int(n_field_plots) - 1,
        "rho": float(rho),
        "half_width_90ci_pct_of_removals": round(100.0 * rel_hw, 4),
        "unc_t_pct": round(unc, 4),
        # Section 8.5: CR_t = 0 where the 90% CI half-width exceeds 100% of the removal estimate.
        "crediting_blocked_halfwidth_exceeds_100pct": bool(rel_hw > 1.0),
    }


def field_plot_stock_inputs_from_table(
    plots: Any,
    *,
    stock_t0_col: str = "stock_t0_tco2e_ha",
    stock_t_col: str = "stock_t_tco2e_ha",
) -> dict[str, Any]:
    """Eq. (28) inputs from a permanent-plot table (one row per plot, stocks at t=0 and t, t CO2e/ha).

    SE of each mean stock = sample SD / sqrt(n); `rho` = Pearson correlation of the plot stocks at t=0
    and t (equal to the correlation of the two means for re-measured permanent plots, simple random
    sampling assumed); mean stock change = mean(t) - mean(t=0).
    """
    a = np.asarray(plots[stock_t0_col], dtype=float)
    b = np.asarray(plots[stock_t_col], dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = int(a.size)
    if n < 2:
        raise ValueError("At least 2 field plots with both stock values are required.")
    rho = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 0.0
    return {
        "n_field_plots": n,
        "mean_stock_t0": float(a.mean()),
        "mean_stock_t": float(b.mean()),
        "se_stock_t0": float(a.std(ddof=1) / np.sqrt(n)),
        "se_stock_t": float(b.std(ddof=1) / np.sqrt(n)),
        "mean_stock_change": float(b.mean() - a.mean()),
        "rho": rho,
    }


def evaluate_vm0047_uncertainty_check(unc: dict[str, Any], evidence_class: str | None = None) -> dict[str, Any]:
    """`ST-02-VM0047-UNCERTAINTY-EQ28`: report whether UNC_t could be computed from field data.

    With `evidence_class="synthetic_demo"` the computation is shown but the check can never PASS:
    synthetic plot values demonstrate the arithmetic, not the project's uncertainty.
    """
    if unc.get("status") == "not_computable_nonpositive_stock_change":
        status = "FAIL"
        interp = "Mean field-plot stock change <= 0: no removals to credit, so UNC_t is undefined."
    elif unc.get("status") != "computed":
        status = "FAIL"
        interp = (
            f"UNC_t (Eq. 28) not computable ({unc.get('status')}): VM0047 uncertainty comes from field-plot "
            "carbon stock sampling error, which this repository does not contain. Remote-sensing SI noise and "
            "Olofsson area error are not substitutes (Section 8.5.1 sets area and PB uncertainty to zero)."
        )
    elif unc.get("crediting_blocked_halfwidth_exceeds_100pct"):
        status = "FAIL"
        interp = f"90% CI half-width {unc['half_width_90ci_pct_of_removals']:.1f}% exceeds 100% of removals: CR_t = 0."
    else:
        status = "PASS" if unc["unc_t_pct"] == 0.0 else "WARN"
        interp = f"UNC_t = {unc['unc_t_pct']:.2f}% (90% CI half-width {unc['half_width_90ci_pct_of_removals']:.2f}% minus 10%)."
    if evidence_class == "synthetic_demo":
        if status == "PASS":
            status = "WARN"
        if unc.get("status") == "computed" or unc.get("status") == "not_computable_nonpositive_stock_change":
            interp = (
                "SYNTHETIC DEMO INPUTS (seeded draws around ESA CCI Biomass map values, not field measurements): "
                + interp
                + " This shows the Eq. (28) arithmetic only; it says nothing about this project's real uncertainty."
            )
    return {
        "check_id": "ST-02-VM0047-UNCERTAINTY-EQ28",
        "attack_vector": "VM0047 v1.1 Section 8.5.1 Eq. (28) uncertainty deduction from field-plot stock change",
        "status": status,
        "observed_value": {
            "vm0047_status": unc.get("status"),
            "unc_t_pct": unc.get("unc_t_pct"),
            "half_width_90ci_pct_of_removals": unc.get("half_width_90ci_pct_of_removals"),
            "field_plot_evidence_class": evidence_class,
        },
        "threshold": {"allowance_pct": 10.0, "zero_credit_if_halfwidth_pct_exceeds": 100.0},
        "interpretation": interp,
    }
