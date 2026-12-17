"""Module 02 VM0047 Dynamic Performance Benchmark: Covariate-Matched Control Plots & Red-Team Checks.

Implements a screening-level proxy simplification of the Verra VM0047 Area-based ARR ex-post
Dynamic Performance Benchmark:
- Matches project plots to external mineral-soil control plots outside the leakage buffer
  using Mahalanobis k-nearest-neighbor matching with caliper.
- Computes pre-match and post-match Standardized Mean Differences (SMD) using Bessel-corrected
  reliability-weighted sample variance for reused controls.
- Estimates ex-post net Stocking Index change via paired Difference-in-Differences with
  control-reuse variance inflation (accounting for shared donor weights) and Kish effective
  control sample size (`N_eff_c`).
- Emits comprehensive Red-Team Stress-Tests:
    1. `ST-02-COVARIATE-BALANCE`: Playbook strict bar (`<= 0.10` PASS) vs. VM0047 formal limit (`<= 0.25`).
    2. `ST-02-PARALLEL-TRENDS`: Verifies pre-project slope equivalence when >=2 pre-project SI epochs
       exist, and loudly warns when only a single baseline year (e.g., 2023 El Nino) is available.
    3. `ST-02-DONOR-REUSE-ESS`: Checks Kish effective control sample size (`N_eff_c / N_proj >= 0.50`).
    4. `ST-02-DONOR-PERTURBATION`: Stability across `k in {1, 5}`, `caliper in {1.5, 2.5}`, and
       leave-one-covariate-out (reporting true relative & absolute swings, failing on sign flip or >50%).
    5. `ST-02-OPTICAL-SAR-DIVERGENCE`: Detects optical greening unsupported by C-band SAR structure.
    6. `ST-02-SATURATION-CEILING`: Flags C-band SAR / optical EVI tropical biomass saturation.
    7. `ST-02-MONOCULTURE-CONTAMINATION`: Screens project and matched-control plots *separately*
       against KLHK 2024 plantations (`Perkebunan` 2010 / `Hutan Tanaman` 2006), flags smallholder
       mosaic exposure (`20092`/`20091`), and checks GEM-15 nDSM vs. Meta Canopy Height agreement.

NOTE:
- Single-epoch `si_2023` matching & raw dimensionless `delta_si_net` DiD is a `screening_proxy`
  simplification of VM0047's full Dynamic Performance Benchmark (which requires multi-year
  pre-project trajectory matching, locked validation weights, and biomass-calibrated plots).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_MATCHING_COVARIATES: tuple[str, ...] = (
    "si_2023",
    "elevation_m",
    "slope_deg",
    "vh_lin_2023",
)
# Official KLHK land-cover codes for monoculture plantations in Indonesia:
# 2006 = Hutan Tanaman (industrial pulpwood/timber), 2010 = Perkebunan (oil palm / rubber estates)
KLHK_MONOCULTURE_CODES: frozenset[int] = frozenset({2006, 2010})
KLHK_MONOCULTURE_LABELS: frozenset[str] = frozenset({"hutan tanaman", "perkebunan"})
# Mixed dryland agriculture classes in Jambi that frequently contain smallholder oil palm / jungle rubber
KLHK_SMALLHOLDER_MOSAIC_CODES: frozenset[int] = frozenset({20091, 20092})


@dataclass(frozen=True)
class MatchingResult:
    """Outputs of VM0047 covariate matching and Dynamic Performance Benchmark calculation."""

    matched_pairs_df: pd.DataFrame
    matched_control_plot_ids: list[str]
    pre_match_smd: dict[str, float | None]
    post_match_smd: dict[str, float | None]
    max_post_match_smd: float
    project_mean_delta_si: float
    control_mean_delta_si: float
    net_delta_si: float
    net_delta_si_se_naive: float
    net_delta_si_se: float
    net_delta_si_ci_halfwidth: float
    confidence_level: float
    n_project_matched: int
    n_project_dropped_caliper: int
    n_unique_controls_used: int
    kish_ess_controls: float
    max_control_reuse: int


def compute_smd(
    project_df: pd.DataFrame,
    control_df: pd.DataFrame,
    covariates: tuple[str, ...] | list[str],
    control_weights: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Compute Standardized Mean Difference (SMD) with Bessel-corrected reliability-weighted variance."""
    smds: dict[str, float | None] = {}
    for col in covariates:
        x_p = project_df[col].to_numpy(dtype=float)
        x_c = control_df[col].to_numpy(dtype=float)
        mean_p = float(np.mean(x_p))
        var_p = float(np.var(x_p, ddof=1)) if len(x_p) > 1 else 0.0

        if control_weights is not None:
            w = np.asarray(control_weights, dtype=float)
            w_sum = float(np.sum(w))
            if w_sum <= 0.0:
                raise ValueError("control_weights must sum to a strictly positive value.")
            mean_c = float(np.sum(w * x_c) / w_sum)
            w_sq_sum = float(np.sum(w * w))
            denom = w_sum - (w_sq_sum / w_sum)
            if denom > 1e-9:
                var_c = float(np.sum(w * (x_c - mean_c) ** 2) / denom)
            else:
                var_c = 0.0
        else:
            mean_c = float(np.mean(x_c))
            var_c = float(np.var(x_c, ddof=1)) if len(x_c) > 1 else 0.0

        pooled_sd = float(np.sqrt(0.5 * (var_p + var_c)))
        if pooled_sd < 1e-9:
            smds[col] = 0.0 if abs(mean_p - mean_c) < 1e-9 else None
        else:
            smds[col] = round((mean_p - mean_c) / pooled_sd, 4)
    return smds


def match_control_plots(
    project_df: pd.DataFrame,
    control_pool_df: pd.DataFrame,
    *,
    covariates: tuple[str, ...] | list[str] = DEFAULT_MATCHING_COVARIATES,
    k_neighbors: int = 3,
    caliper_mahalanobis: float | None = 3.5,
    confidence_level: float = 0.90,
) -> MatchingResult:
    """Match project plots to external control plots using Mahalanobis k-NN matching with caliper.

    Computes reuse-adjusted SE accounting for matching-with-replacement donor weights `w_j`
    so repeated reuse of the same control plot properly inflates the confidence interval.
    """
    covs = list(covariates)
    if k_neighbors < 1:
        raise ValueError("k_neighbors must be >= 1.")

    proj = project_df.dropna(subset=covs + ["si_2023", "si_2024", "delta_si"]).reset_index(drop=True)
    ctrl = control_pool_df.dropna(subset=covs + ["si_2023", "si_2024", "delta_si"]).reset_index(drop=True)

    if len(proj) < 2:
        raise ValueError(f"Need at least 2 valid project plots for matching; got {len(proj)}.")
    if len(ctrl) < k_neighbors:
        raise ValueError(
            f"Control pool ({len(ctrl)}) smaller than k_neighbors ({k_neighbors})."
        )

    pre_smd = compute_smd(proj, ctrl, covs)

    X_all = np.vstack([proj[covs].to_numpy(dtype=float), ctrl[covs].to_numpy(dtype=float)])
    mu = np.mean(X_all, axis=0)
    sd = np.std(X_all, axis=0, ddof=1)
    sd = np.where(sd < 1e-9, 1.0, sd)

    Z_p = (proj[covs].to_numpy(dtype=float) - mu) / sd
    Z_c = (ctrl[covs].to_numpy(dtype=float) - mu) / sd

    cov_mat = np.cov(np.vstack([Z_p, Z_c]), rowvar=False)
    if cov_mat.ndim == 0:
        cov_mat = np.array([[float(cov_mat)]])
    cov_reg = cov_mat + np.eye(cov_mat.shape[0]) * 1e-4
    inv_cov = np.linalg.pinv(cov_reg)

    diff = Z_p[:, None, :] - Z_c[None, :, :]
    dist_sq = np.einsum("ijk,kl,ijl->ij", diff, inv_cov, diff)
    dist_mat = np.sqrt(np.maximum(dist_sq, 0.0))

    pair_rows: list[dict[str, Any]] = []
    matched_proj_indices: list[int] = []
    ctrl_weight_accum = np.zeros(len(ctrl), dtype=float)
    ctrl_reuse_counts = np.zeros(len(ctrl), dtype=int)
    dropped_caliper = 0

    for i in range(len(proj)):
        order = np.argsort(dist_mat[i])
        eligible = (
            [j for j in order if dist_mat[i, j] <= caliper_mahalanobis]
            if caliper_mahalanobis is not None
            else list(order)
        )
        if len(eligible) < k_neighbors:
            dropped_caliper += 1
            continue

        chosen = eligible[:k_neighbors]
        matched_proj_indices.append(i)
        w_each = 1.0 / k_neighbors
        for j in chosen:
            ctrl_weight_accum[j] += w_each
            ctrl_reuse_counts[j] += 1

        ctrl_delta_mean = float(ctrl.iloc[chosen]["delta_si"].mean())
        proj_delta = float(proj.iloc[i]["delta_si"])
        pair_rows.append(
            {
                "project_plot_id": str(proj.iloc[i].get("plot_id", f"P-{i}")),
                "matched_control_ids": ",".join(
                    str(ctrl.iloc[j].get("plot_id", f"C-{j}")) for j in chosen
                ),
                "mean_mahalanobis_dist": round(float(np.mean(dist_mat[i, chosen])), 4),
                "project_si_2023": float(proj.iloc[i]["si_2023"]),
                "control_si_2023": float(ctrl.iloc[chosen]["si_2023"].mean()),
                "project_delta_si": proj_delta,
                "control_delta_si": ctrl_delta_mean,
                "paired_net_delta_si": proj_delta - ctrl_delta_mean,
                "project_evi_2024": float(proj.iloc[i].get("evi_2024", np.nan)),
                "project_rvi_2024": float(proj.iloc[i].get("rvi_2024", np.nan)),
                "project_delta_evi": float(proj.iloc[i].get("delta_evi", np.nan)),
                "control_delta_evi": float(ctrl.iloc[chosen]["delta_evi"].mean())
                if "delta_evi" in ctrl.columns
                else float("nan"),
                "project_delta_rvi": float(proj.iloc[i].get("delta_rvi", np.nan)),
                "control_delta_rvi": float(ctrl.iloc[chosen]["delta_rvi"].mean())
                if "delta_rvi" in ctrl.columns
                else float("nan"),
            }
        )

    if len(pair_rows) < 2:
        raise ValueError(
            f"Fewer than 2 project plots matched within caliper={caliper_mahalanobis}. "
            "Expand external mineral-soil control pool or review covariate overlap."
        )

    pairs_df = pd.DataFrame(pair_rows)
    proj_matched = proj.iloc[matched_proj_indices].reset_index(drop=True)
    used_mask = ctrl_weight_accum > 0
    used_weights = ctrl_weight_accum[used_mask]
    matched_ctrl_df = ctrl.loc[used_mask].reset_index(drop=True)
    matched_ctrl_ids = [
        str(matched_ctrl_df.iloc[idx].get("plot_id", f"C-{idx}")) for idx in range(len(matched_ctrl_df))
    ]

    post_smd = compute_smd(proj_matched, matched_ctrl_df, covs, control_weights=used_weights)
    finite_smds = [abs(v) for v in post_smd.values() if v is not None]
    max_post_smd = max(finite_smds) if finite_smds else 0.0

    # Kish effective sample size for matched controls: N_eff = (sum w)^2 / sum(w^2)
    w_sum = float(np.sum(used_weights))
    w_sq_sum = float(np.sum(used_weights * used_weights))
    kish_ess = (w_sum * w_sum / w_sq_sum) if w_sq_sum > 0 else 0.0
    max_reuse = int(np.max(ctrl_reuse_counts))

    # Control-reuse variance adjustment (Abadie-Imbens style extra covariance from shared donors)
    n_p = len(pairs_df)
    paired_diffs = pairs_df["paired_net_delta_si"].to_numpy(dtype=float)
    net_delta = float(np.mean(paired_diffs))
    var_naive = float(np.var(paired_diffs, ddof=1) / n_p)

    c_deltas = matched_ctrl_df["delta_si"].to_numpy(dtype=float)
    c_mean_w = float(np.sum(used_weights * c_deltas) / w_sum)
    denom_w = w_sum - (w_sq_sum / w_sum)
    var_c_w = float(np.sum(used_weights * (c_deltas - c_mean_w) ** 2) / denom_w) if denom_w > 1e-9 else 0.0
    reuse_excess = max(0.0, w_sq_sum - (w_sum / k_neighbors))
    var_reuse_adjusted = var_naive + (reuse_excess / (n_p * n_p)) * var_c_w

    se_naive = float(np.sqrt(max(var_naive, 0.0)))
    se_adj = float(np.sqrt(max(var_reuse_adjusted, 0.0)))
    df_eff = max(1.0, min(float(n_p - 1), kish_ess - 1.0))
    t_crit = float(stats.t.ppf(0.5 + confidence_level / 2.0, df=df_eff))
    ci_halfwidth = t_crit * se_adj

    return MatchingResult(
        matched_pairs_df=pairs_df,
        matched_control_plot_ids=matched_ctrl_ids,
        pre_match_smd=pre_smd,
        post_match_smd=post_smd,
        max_post_match_smd=round(max_post_smd, 4),
        project_mean_delta_si=round(float(pairs_df["project_delta_si"].mean()), 5),
        control_mean_delta_si=round(float(pairs_df["control_delta_si"].mean()), 5),
        net_delta_si=round(net_delta, 5),
        net_delta_si_se_naive=round(se_naive, 5),
        net_delta_si_se=round(se_adj, 5),
        net_delta_si_ci_halfwidth=round(ci_halfwidth, 5),
        confidence_level=confidence_level,
        n_project_matched=int(n_p),
        n_project_dropped_caliper=int(dropped_caliper),
        n_unique_controls_used=int(np.sum(used_mask)),
        kish_ess_controls=round(kish_ess, 2),
        max_control_reuse=max_reuse,
    )


def run_matching_stress_tests(
    *,
    primary_match: MatchingResult,
    project_df: pd.DataFrame,
    control_pool_df: pd.DataFrame,
    covariates: tuple[str, ...] | list[str] = DEFAULT_MATCHING_COVARIATES,
    pre_project_si_cols: list[str] | None = None,
    max_covariate_smd: float = 0.10,
    caliper_mahalanobis: float | None = 3.5,
    klhk_landcover_gdf: gpd.GeoDataFrame | None = None,
    project_geometries_gdf: gpd.GeoDataFrame | None = None,
    control_geometries_gdf: gpd.GeoDataFrame | None = None,
    gem15_vs_meta_canopy_corr: float | None = None,
) -> list[dict[str, Any]]:
    """Run Module 02 Red-Team Stress-Tests for covariate balance, parallel trends, donor reuse & plantations."""
    checks: list[dict[str, Any]] = []

    # 1. ST-02-COVARIATE-BALANCE (Playbook strict <= 0.10 PASS vs VM0047 formal <= 0.25 limit)
    bal_status = (
        "PASS"
        if primary_match.max_post_match_smd <= max_covariate_smd
        else ("WARN" if primary_match.max_post_match_smd <= 0.25 else "FAIL")
    )
    checks.append(
        {
            "check_id": "ST-02-COVARIATE-BALANCE",
            "attack_vector": f"Control-plot covariate imbalance (playbook PASS <= {max_covariate_smd:.2f}; VM0047 formal <= 0.25)",
            "status": bal_status,
            "observed_value": {
                "max_post_smd": primary_match.max_post_match_smd,
                "post_match_smd": primary_match.post_match_smd,
                "dropped_caliper": primary_match.n_project_dropped_caliper,
            },
            "threshold": {"playbook_strict": max_covariate_smd, "vm0047_formal": 0.25},
            "interpretation": (
                f"Post-match covariate balance achieved (max |SMD|={primary_match.max_post_match_smd:.3f})."
                if bal_status == "PASS"
                else f"Post-match covariate imbalance remains (max |SMD|={primary_match.max_post_match_smd:.3f}); "
                "tighten caliper or expand mineral-soil donor pool before VM0047 verification."
            ),
        }
    )

    # 2. ST-02-PARALLEL-TRENDS (VM0047 pre-project trajectory verification)
    pre_cols = list(pre_project_si_cols or [])
    valid_pre_cols = [c for c in pre_cols if c in project_df.columns and c in control_pool_df.columns]
    if len(valid_pre_cols) < 2:
        checks.append(
            {
                "check_id": "ST-02-PARALLEL-TRENDS",
                "attack_vector": "VM0047 multi-year pre-project parallel trends (guards against 2023 El Nino drought rebound bias)",
                "status": "WARN",
                "observed_value": {"pre_project_epochs_available": max(1, len(valid_pre_cols))},
                "threshold": {"min_pre_project_epochs": 2},
                "interpretation": (
                    "Pre-project parallel trends are UNVERIFIED (<2 pre-project SI epochs staged; "
                    "2023 single-year baseline coincides with Jambi El Nino drought). Stage >=3 pre-project "
                    "epochs (e.g., t=-10, -5, 0) to prove parallel trends under VM0047."
                ),
            }
        )
    else:
        p_pre = project_df[valid_pre_cols[-1]].to_numpy(dtype=float) - project_df[valid_pre_cols[0]].to_numpy(dtype=float)
        c_pre = control_pool_df[valid_pre_cols[-1]].to_numpy(dtype=float) - control_pool_df[valid_pre_cols[0]].to_numpy(dtype=float)
        p_pre = p_pre[np.isfinite(p_pre)]
        c_pre = c_pre[np.isfinite(c_pre)]
        placebo_did = float(np.mean(p_pre) - np.mean(c_pre))
        _, p_val = stats.ttest_ind(p_pre, c_pre, equal_var=False)
        p_val_clean = float(p_val) if np.isfinite(p_val) else 1.0
        pt_fail = (p_val_clean < 0.10) or (abs(placebo_did) > 0.5 * max(abs(primary_match.net_delta_si), 1e-4))
        checks.append(
            {
                "check_id": "ST-02-PARALLEL-TRENDS",
                "attack_vector": "VM0047 multi-year pre-project parallel trends (placebo pre-project DiD)",
                "status": "FAIL" if pt_fail else "PASS",
                "observed_value": {
                    "pre_project_epochs_available": len(valid_pre_cols),
                    "placebo_pre_did": round(placebo_did, 5),
                    "welch_p_value": round(p_val_clean, 4),
                },
                "threshold": {"welch_p_value_min": 0.10},
                "interpretation": (
                    f"Pre-project trajectories are parallel (placebo DiD={placebo_did:+.4f}, p={p_val_clean:.3f})."
                    if not pt_fail
                    else f"Pre-project parallel trends VIOLATED (placebo DiD={placebo_did:+.4f}, p={p_val_clean:.3f}); "
                    "control pool does not share pre-project trajectory."
                ),
            }
        )

    # 3. ST-02-DONOR-REUSE-ESS (Kish Effective Sample Size & donor concentration)
    ess_ratio = primary_match.kish_ess_controls / max(primary_match.n_project_matched, 1)
    reuse_status = (
        "PASS"
        if (ess_ratio >= 0.50 and primary_match.max_control_reuse <= 5)
        else ("FAIL" if ess_ratio < 0.25 else "WARN")
    )
    checks.append(
        {
            "check_id": "ST-02-DONOR-REUSE-ESS",
            "attack_vector": "Control-plot reuse concentration & Kish Effective Sample Size (N_eff_c / N_proj)",
            "status": reuse_status,
            "observed_value": {
                "kish_ess_controls": primary_match.kish_ess_controls,
                "ess_to_project_ratio": round(ess_ratio, 3),
                "max_control_reuse": primary_match.max_control_reuse,
                "se_inflation_ratio": round(
                    primary_match.net_delta_si_se / max(primary_match.net_delta_si_se_naive, 1e-9), 3
                ),
            },
            "threshold": {"min_ess_ratio": 0.50, "max_control_reuse": 5},
            "interpretation": (
                f"Control donor reuse is healthy (Kish N_eff={primary_match.kish_ess_controls:.1f}, max reuse={primary_match.max_control_reuse}x)."
                if reuse_status == "PASS"
                else f"Heavy control reuse detected (Kish N_eff={primary_match.kish_ess_controls:.1f}, "
                f"ratio={ess_ratio:.2f}, max reuse={primary_match.max_control_reuse}x); reuse-adjusted SE applied."
            ),
        }
    )

    # 4. ST-02-DONOR-PERTURBATION (k in {1, 5}, caliper in {1.5, 2.5}, leave-one-covariate-out)
    perturbed_estimates: dict[str, float] = {}
    for k_alt in (1, 5):
        if len(control_pool_df) >= k_alt:
            try:
                alt = match_control_plots(
                    project_df, control_pool_df, covariates=covariates,
                    k_neighbors=k_alt, caliper_mahalanobis=caliper_mahalanobis,
                )
                perturbed_estimates[f"k={k_alt}"] = alt.net_delta_si
            except ValueError:
                pass
    for cal_alt in (1.5, 2.5):
        if caliper_mahalanobis is None or abs(cal_alt - caliper_mahalanobis) > 1e-6:
            try:
                alt = match_control_plots(
                    project_df, control_pool_df, covariates=covariates,
                    k_neighbors=3, caliper_mahalanobis=cal_alt,
                )
                perturbed_estimates[f"caliper={cal_alt}"] = alt.net_delta_si
            except ValueError:
                pass
    if len(covariates) > 2:
        for drop_cov in covariates:
            sub_covs = [c for c in covariates if c != drop_cov]
            try:
                alt = match_control_plots(
                    project_df, control_pool_df, covariates=sub_covs,
                    k_neighbors=3, caliper_mahalanobis=caliper_mahalanobis,
                )
                perturbed_estimates[f"drop_{drop_cov}"] = alt.net_delta_si
            except ValueError:
                pass

    base_val = primary_match.net_delta_si
    if perturbed_estimates:
        max_abs_dev = max(abs(v - base_val) for v in perturbed_estimates.values())
        rel_swing_pct = (
            round(100.0 * max_abs_dev / abs(base_val), 2)
            if abs(base_val) > 1e-5
            else None
        )
        sign_flips = [
            name for name, val in perturbed_estimates.items()
            if (base_val > 0.005 and val <= 0.0) or (base_val < -0.005 and val >= 0.0)
        ]
        if sign_flips or (rel_swing_pct is not None and rel_swing_pct > 50.0) or rel_swing_pct is None:
            pert_status = "FAIL"
        elif rel_swing_pct > 25.0:
            pert_status = "WARN"
        else:
            pert_status = "PASS"
    else:
        max_abs_dev = 0.0
        rel_swing_pct = None
        sign_flips = []
        pert_status = "WARN"

    checks.append(
        {
            "check_id": "ST-02-DONOR-PERTURBATION",
            "attack_vector": "Dynamic baseline fragility under k-neighbor, caliper & leave-one-covariate-out perturbations",
            "status": pert_status,
            "observed_value": {
                "baseline_net_delta_si": base_val,
                "max_abs_swing": round(max_abs_dev, 5),
                "max_relative_swing_pct": rel_swing_pct,
                "sign_flips": sign_flips,
                "perturbed_estimates": perturbed_estimates,
            },
            "threshold": {"warn_relative_swing_pct": 25.0, "fail_relative_swing_pct": 50.0, "sign_flips": []},
            "interpretation": (
                f"Dynamic Performance Benchmark is stable across donor/caliper perturbations (max swing {rel_swing_pct:.1f}%)."
                if pert_status == "PASS" and rel_swing_pct is not None
                else f"Benchmark swings by +/-{max_abs_dev:.4f} ({rel_swing_pct}% relative; sign flips={sign_flips}) "
                "under matching perturbations; baseline is fragile under VVB sensitivity review."
            ),
        }
    )

    # 5. ST-02-OPTICAL-SAR-DIVERGENCE
    pairs = primary_match.matched_pairs_df
    net_evi = float((pairs["project_delta_evi"] - pairs["control_delta_evi"]).mean())
    net_rvi = float((pairs["project_delta_rvi"] - pairs["control_delta_rvi"]).mean())
    if np.isfinite(net_evi) and np.isfinite(net_rvi):
        greenwash_divergence = (net_evi > 0.02) and (net_rvi < -0.01)
        sar_status = (
            "FAIL"
            if greenwash_divergence
            else ("WARN" if (np.sign(net_evi) != np.sign(net_rvi) and abs(net_evi) > 0.015) else "PASS")
        )
    else:
        sar_status = "WARN"

    checks.append(
        {
            "check_id": "ST-02-OPTICAL-SAR-DIVERGENCE",
            "attack_vector": "Optical green-washing vs. Sentinel-1 C-band SAR woody-structure divergence",
            "status": sar_status,
            "observed_value": {
                "net_delta_evi": None if not np.isfinite(net_evi) else round(net_evi, 5),
                "net_delta_rvi": None if not np.isfinite(net_rvi) else round(net_rvi, 5),
            },
            "threshold": "Directional agreement between optical EVI and radar RVI",
            "interpretation": (
                f"Optical (net dEVI={net_evi:+.4f}) and SAR (net dRVI={net_rvi:+.4f}) signals are consistent."
                if sar_status == "PASS"
                else f"Optical (net dEVI={net_evi:+.4f}) diverges from SAR woody structure (net dRVI={net_rvi:+.4f}); "
                "investigate herbaceous flush, seasonal crops, or cloud/smoke bias."
            ),
        }
    )

    # 6. ST-02-SATURATION-CEILING (Tropical C-band SAR / optical EVI saturation)
    evi_sat = (pairs["project_evi_2024"] > 0.65).fillna(False)
    rvi_sat = (pairs["project_rvi_2024"] >= 0.90).fillna(False)
    sat_pct = round(100.0 * float((evi_sat | rvi_sat).mean()), 2) if len(pairs) > 0 else 0.0
    sat_status = "PASS" if sat_pct <= 20.0 else ("WARN" if sat_pct <= 40.0 else "FAIL")
    checks.append(
        {
            "check_id": "ST-02-SATURATION-CEILING",
            "attack_vector": "Tropical C-band SAR (RVI >= 0.90) / optical EVI (> 0.65) biomass saturation",
            "status": sat_status,
            "observed_value": {"saturated_project_plots_pct": sat_pct},
            "threshold": {"warn_pct": 20.0, "fail_pct": 40.0},
            "interpretation": (
                f"Only {sat_pct:.1f}% of matched project plots approach optical/C-band saturation."
                if sat_status == "PASS"
                else f"{sat_pct:.1f}% of matched project plots hit EVI/C-band SAR saturation; "
                "integrate L-band PALSAR-2, GEDI/LiDAR, or field plots to avoid growth-ceiling bias."
            ),
        }
    )

    # 7. ST-02-MONOCULTURE-CONTAMINATION (separated project vs matched-control rates + mosaic + canopy corr)
    if klhk_landcover_gdf is not None and project_geometries_gdf is not None and not project_geometries_gdf.empty:
        lc = klhk_landcover_gdf.to_crs("EPSG:4326")
        mono_mask = pd.Series(False, index=lc.index)
        mosaic_mask = pd.Series(False, index=lc.index)
        if "ID_Penutu4" in lc.columns:
            mono_mask = mono_mask | lc["ID_Penutu4"].isin(KLHK_MONOCULTURE_CODES)
            mosaic_mask = mosaic_mask | lc["ID_Penutu4"].isin(KLHK_SMALLHOLDER_MOSAIC_CODES)
        if "KELAS_PL" in lc.columns:
            mono_mask = mono_mask | lc["KELAS_PL"].astype(str).str.strip().str.lower().isin(
                KLHK_MONOCULTURE_LABELS
            )
        mono_polys = lc.loc[mono_mask]
        mosaic_polys = lc.loc[mosaic_mask]

        def _rate(gdf_pts: gpd.GeoDataFrame, target_polys: gpd.GeoDataFrame) -> float:
            if gdf_pts is None or gdf_pts.empty or target_polys.empty:
                return 0.0
            pts_wgs = gdf_pts.to_crs("EPSG:4326")[["plot_id", "geometry"]]
            joined = gpd.sjoin(pts_wgs, target_polys[["geometry"]], how="left", predicate="intersects")
            hit_ids = joined.loc[joined["index_right"].notna(), "plot_id"].nunique()
            return round(100.0 * hit_ids / len(pts_wgs), 2)

        proj_mono_pct = _rate(project_geometries_gdf, mono_polys)
        proj_mosaic_pct = _rate(project_geometries_gdf, mosaic_polys)
        matched_ctrl_geoms = None
        if control_geometries_gdf is not None and not control_geometries_gdf.empty:
            matched_ctrl_geoms = control_geometries_gdf[
                control_geometries_gdf["plot_id"].astype(str).isin(primary_match.matched_control_plot_ids)
            ]
        ctrl_mono_pct = _rate(matched_ctrl_geoms, mono_polys) if matched_ctrl_geoms is not None else 0.0
        worst_mono_pct = max(proj_mono_pct, ctrl_mono_pct)
        canopy_corr_low = gem15_vs_meta_canopy_corr is not None and gem15_vs_meta_canopy_corr < 0.50

        if worst_mono_pct > 10.0:
            mono_status = "FAIL"
        elif worst_mono_pct > 0.0 or proj_mosaic_pct > 10.0 or canopy_corr_low:
            mono_status = "WARN"
        else:
            mono_status = "PASS"

        checks.append(
            {
                "check_id": "ST-02-MONOCULTURE-CONTAMINATION",
                "attack_vector": "Oil palm / rubber / pulpwood plantation contamination (KLHK 2024 + smallholder mosaic + GEM-15/Meta canopy check)",
                "status": mono_status,
                "observed_value": {
                    "project_plantation_pct": proj_mono_pct,
                    "matched_control_plantation_pct": ctrl_mono_pct,
                    "project_smallholder_mosaic_20091_20092_pct": proj_mosaic_pct,
                    "gem15_vs_meta_canopy_corr": gem15_vs_meta_canopy_corr,
                },
                "threshold": {"plantation_pct": 0.0, "smallholder_mosaic_warn_pct": 10.0, "min_canopy_corr": 0.50},
                "interpretation": (
                    "Zero plots intersect KLHK 2024 plantations, smallholder mosaic exposure <= 10%, and structural height agrees."
                    if mono_status == "PASS"
                    else f"Plantation overlap (project={proj_mono_pct:.1f}%, matched controls={ctrl_mono_pct:.1f}%), "
                    f"KLHK smallholder mosaic 20091/20092 exposure={proj_mosaic_pct:.1f}%, "
                    f"GEM-15 vs Meta canopy corr={gem15_vs_meta_canopy_corr}; verify against Descals oil palm mask / high-res imagery."
                ),
            }
        )

    return checks
