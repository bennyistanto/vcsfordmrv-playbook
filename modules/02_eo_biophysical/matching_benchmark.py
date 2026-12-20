"""Module 02 VM0047 v1.1 performance benchmark: control-plot matching, SI slopes and red-team checks.

Primary source: Verra VM0047 v1.1 (14 May 2025), Appendix 1, Section A1.4
(https://verra.org/wp-content/uploads/2025/05/VM0047-v1.1_Final.pdf). Equation numbers below refer
to that document.

What is implemented
- A1.4 Step 2(2): multivariate (Mahalanobis) distance MD between every project plot and every
  candidate control plot.
- A1.4 Step 2(3): k-nearest-neighbour optimal matching WITHOUT replacement. The project set is
  replicated k times and solved as a minimum-total-distance assignment with
  `scipy.optimize.linear_sum_assignment`, so no control plot is matched to more than one project
  plot. If the donor pool holds fewer than k x n_project candidates the match is infeasible and
  `MatchingInfeasibleError` is raised (VM0047 remedy: widen the donor pool in 100 km steps and/or
  lower k, Step 3).
- Eq. (A1): control weights W_control,i,j = exp(-MD_ij) / sum_j exp(-MD_ij). Note: the v1.1 prose
  says "proportional to the inverse of the multivariate distance", but the printed Eq. (A1) is the
  exponential form; the equation is implemented as printed.
- Eq. (A2) / Step 3: standardized difference of means (SDM) per covariate; valid match if every
  SDM <= 0.25.
- Table A2: required SI covariates at >= 3 historic time points (one in t=-10..-8, one in t=-8..-1,
  and t=0). `assess_table_a2_si_covariates` reports which windows the supplied epochs cover.
- Step 5, Eqs. (A3)-(A7): weighted least-squares slopes of SI over t = 0..t for control and project
  plots, and the Z test. VM0047 v1.1 requires at minimum two annual time steps (t and t=0) for the
  monitoring slope (v1.0 required three).
- Step 6, Eq. (A8): PB_t = dSI_control / dSI_wp only where |Z| >= 1.96, otherwise PB_t = 1; the
  control slope is set to 0 in Eq. (A8) where it is insignificant (P > 0.05) or negative.

Implementation choices that VM0047 does not specify (documented in outputs)
- Standard error of the WLS slopes: model-based WLS SE, sigma^2 = sum(w r^2) / (n_obs - 2),
  Var(slope) = sigma^2 / sum(w (t - t_w)^2), which is invariant to the scale of the Eq. (A3)/(A4)
  weights. A cluster-robust SE (clusters = matched sets) is reported as a sensitivity diagnostic.
- Control-slope significance: two-sided t test of the WLS slope against 0, df = n_obs - 2.

Not VM0047 (kept only as labelled diagnostics)
- Paired two-epoch difference-in-differences of SI (`diagnostic_did_not_vm0047`).
- Pre-project parallel-trends placebo with a TOST equivalence test (playbook check).
- The playbook stricter balance bar (|SDM| <= 0.10).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment

# Required SI covariate windows from VM0047 v1.1 Table A2 (years relative to project start t=0).
TABLE_A2_SI_WINDOWS: dict[str, tuple[float, float]] = {
    "t-10_to_t-8": (-10.0, -8.0),
    "t-8_to_t-1": (-8.0, -1.0),
    "t0": (0.0, 0.0),
}
# Playbook supplementary covariates (not listed in Table A2; used in addition to SI).
PLAYBOOK_SUPPLEMENTARY_COVARIATES: tuple[str, ...] = ("elevation_m", "slope_deg", "vh_lin_2023")
DEFAULT_MATCHING_COVARIATES: tuple[str, ...] = ("si_2023", *PLAYBOOK_SUPPLEMENTARY_COVARIATES)
VM0047_SDM_LIMIT = 0.25  # Eq. (A2) / Step 3
SOURCE_BIAS_SD_LIMIT = 0.10  # playbook: donor-source bias tolerated, in SD units (same scale as max_covariate_smd)
VM0047_Z_CRITICAL = 1.96  # Step 5, Eq. (A7)
VM0047_CONTROL_SLOPE_ALPHA = 0.05  # Step 6, below Eq. (A8)
VM0047_MIN_PROJECT_PLOTS = 30  # Step 1(2) and Step 5
VM0047_MIN_MONITORING_TIME_STEPS = 2  # Step 5 (v1.1): "at minimum two, annual time steps: t and t = 0"
VM0047_MIN_HISTORIC_SI_EPOCHS = 3  # Table A2

# Official KLHK land-cover codes for monoculture plantations in Indonesia:
# 2006 = Hutan Tanaman (industrial pulpwood/timber), 2010 = Perkebunan (oil palm / rubber estates)
KLHK_MONOCULTURE_CODES: frozenset[int] = frozenset({2006, 2010})
KLHK_MONOCULTURE_LABELS: frozenset[str] = frozenset({"hutan tanaman", "perkebunan"})
# Mixed dryland agriculture classes in Jambi that frequently contain smallholder oil palm / jungle rubber
KLHK_SMALLHOLDER_MOSAIC_CODES: frozenset[int] = frozenset({20091, 20092})

_PAIR_VALUE_COLS: tuple[str, ...] = (
    "si_2023",
    "si_2024",
    "delta_si",
    "evi_2024",
    "rvi_2024",
    "delta_evi",
    "delta_rvi",
)


class MatchingInfeasibleError(ValueError):
    """Raised when k-NN matching without replacement cannot be satisfied by the donor pool."""


@dataclass(frozen=True)
class MatchingResult:
    """Outputs of VM0047 v1.1 A1.4 Steps 2-3 (optimal k-NN matching without replacement)."""

    matched_pairs_df: pd.DataFrame
    matched_sets_long_df: pd.DataFrame
    matched_control_plot_ids: list[str]
    covariates: list[str]
    k_neighbors: int
    n_project_matched: int
    n_control_pool: int
    n_unique_controls_used: int
    max_control_reuse: int
    total_mahalanobis_cost: float
    mean_mahalanobis_dist: float
    max_mahalanobis_dist: float
    pre_match_smd: dict[str, float | None]
    post_match_smd: dict[str, float | None]
    max_post_match_smd: float
    diagnostic_did: dict[str, Any] = field(default_factory=dict)


def _r(val: float | None, nd: int = 6) -> float | None:
    """Round a finite float for JSON output; return None for missing / non-finite values."""
    if val is None:
        return None
    f = float(val)
    return round(f, nd) if np.isfinite(f) else None


def _by_plot_id(df: pd.DataFrame) -> pd.DataFrame:
    """Return `df` de-duplicated on `plot_id` and indexed by the string plot id."""
    out = df.drop_duplicates("plot_id").copy()
    out.index = out["plot_id"].astype(str)
    return out


def compute_smd(
    project_df: pd.DataFrame,
    control_df: pd.DataFrame,
    covariates: tuple[str, ...] | list[str],
    control_weights: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Standardized difference of means per covariate (signed; VM0047 Eq. (A2) uses its absolute value).

    With `control_weights` (the Eq. (A1) weights of each matched control), the control mean equals the
    mean of the weighted sums over matched sets and the control variance is the reliability-weighted
    sample variance, as Eq. (A2) describes.
    """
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
            var_c = float(np.sum(w * (x_c - mean_c) ** 2) / denom) if denom > 1e-9 else 0.0
        else:
            mean_c = float(np.mean(x_c))
            var_c = float(np.var(x_c, ddof=1)) if len(x_c) > 1 else 0.0

        pooled_sd = float(np.sqrt(0.5 * (var_p + var_c)))
        if pooled_sd < 1e-9:
            smds[col] = 0.0 if abs(mean_p - mean_c) < 1e-9 else None
        else:
            smds[col] = round((mean_p - mean_c) / pooled_sd, 4)
    return smds


def assess_table_a2_si_covariates(si_epoch_times: dict[str, float]) -> dict[str, Any]:
    """Report which VM0047 v1.1 Table A2 SI windows the available historic SI epochs cover.

    Table A2 requires SI from three or more historic time points, at minimum one between t=-10 and
    t=-8, one between t=-8 and t=-1, and one at t=0. Distinct epochs must fill distinct windows.
    """
    hist = {c: float(t) for c, t in si_epoch_times.items() if float(t) <= 0.0}
    cols = sorted(hist, key=lambda c: hist[c])
    window_names = list(TABLE_A2_SI_WINDOWS)

    best_assign: dict[str, str | None] = {w: None for w in window_names}
    best_n = -1
    # Small exhaustive search: assign distinct epochs to windows, maximising windows covered.
    for perm_len in range(min(len(cols), len(window_names)), -1, -1):
        found = False
        for wins in itertools.permutations(window_names, perm_len):
            for epochs in itertools.permutations(cols, perm_len):
                if all(
                    TABLE_A2_SI_WINDOWS[w][0] <= hist[e] <= TABLE_A2_SI_WINDOWS[w][1]
                    for w, e in zip(wins, epochs)
                ):
                    if perm_len > best_n:
                        best_n = perm_len
                        best_assign = {w: None for w in window_names}
                        best_assign.update(dict(zip(wins, epochs)))
                    found = True
                    break
            if found:
                break
        if found:
            break

    missing = [w for w, e in best_assign.items() if e is None]
    satisfied = (not missing) and len(hist) >= VM0047_MIN_HISTORIC_SI_EPOCHS
    return {
        "source": "VM0047 v1.1 Appendix 1, Table A2",
        "historic_si_epochs_available": {c: hist[c] for c in cols},
        "n_historic_si_epochs": len(hist),
        "min_historic_si_epochs_required": VM0047_MIN_HISTORIC_SI_EPOCHS,
        "window_assignment": best_assign,
        "missing_required_windows": missing,
        "satisfied": bool(satisfied),
    }


def _mahalanobis_matrix(Xp: np.ndarray, Xc: np.ndarray) -> np.ndarray:
    """Mahalanobis distances between project rows and control rows using the pooled covariance."""
    X_all = np.vstack([Xp, Xc])
    mu = np.mean(X_all, axis=0)
    sd = np.std(X_all, axis=0, ddof=1)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Zp = (Xp - mu) / sd
    Zc = (Xc - mu) / sd
    cov_mat = np.atleast_2d(np.cov(np.vstack([Zp, Zc]), rowvar=False))
    inv_cov = np.linalg.pinv(cov_mat + np.eye(cov_mat.shape[0]) * 1e-6)
    diff = Zp[:, None, :] - Zc[None, :, :]
    dist_sq = np.einsum("ijk,kl,ijl->ij", diff, inv_cov, diff)
    return np.sqrt(np.maximum(dist_sq, 0.0))


def match_control_plots(
    project_df: pd.DataFrame,
    control_pool_df: pd.DataFrame,
    *,
    covariates: tuple[str, ...] | list[str] = DEFAULT_MATCHING_COVARIATES,
    k_neighbors: int = 3,
    confidence_level: float = 0.90,
) -> MatchingResult:
    """k-NN optimal matching WITHOUT replacement (VM0047 v1.1 A1.4 Step 2(3)) with Eq. (A1) weights.

    Every valid project plot receives exactly `k_neighbors` distinct controls, and each control is
    used at most once. The assignment minimises the total Mahalanobis distance over all matched pairs.
    Raises `MatchingInfeasibleError` if the donor pool holds fewer than k x n_project valid controls.
    """
    covs = list(covariates)
    if k_neighbors < 1:
        raise ValueError("k_neighbors must be >= 1.")

    proj = project_df.dropna(subset=covs).reset_index(drop=True)
    ctrl = control_pool_df.dropna(subset=covs).reset_index(drop=True)
    n_p, n_c = len(proj), len(ctrl)
    if n_p < 2:
        raise ValueError(f"Need at least 2 valid project plots for matching; got {n_p}.")
    if n_c < k_neighbors * n_p:
        raise MatchingInfeasibleError(
            f"Matching without replacement is infeasible: donor pool has {n_c} valid control plots but "
            f"k x n_project = {k_neighbors} x {n_p} = {k_neighbors * n_p} are required "
            "(VM0047 v1.1 A1.4 Step 3: expand the donor pool radius in 100 km steps and/or lower k)."
        )

    pre_smd = compute_smd(proj, ctrl, covs)
    dist_mat = _mahalanobis_matrix(proj[covs].to_numpy(dtype=float), ctrl[covs].to_numpy(dtype=float))

    # Replicate each project plot k times; solve the rectangular min-cost assignment (rows <= cols).
    cost = np.repeat(dist_mat, k_neighbors, axis=0)
    row_ind, col_ind = linear_sum_assignment(cost)
    owner = row_ind // k_neighbors

    reuse_counts = np.bincount(col_ind, minlength=n_c)
    max_reuse = int(reuse_counts.max()) if len(reuse_counts) else 0

    long_rows: list[dict[str, Any]] = []
    used_ctrl_rows: list[int] = []
    pair_rows: list[dict[str, Any]] = []
    for i in range(n_p):
        js = np.sort(col_ind[owner == i])
        md = dist_mat[i, js]
        # Eq. (A1): W_control,i,j = exp(-MD_ij) / sum_j exp(-MD_ij)  (stabilised by subtracting min MD)
        ex = np.exp(-(md - md.min()))
        w = ex / ex.sum()
        pid = str(proj.iloc[i].get("plot_id", f"P-{i}"))
        for j, d_ij, w_ij in zip(js, md, w):
            used_ctrl_rows.append(int(j))
            long_rows.append(
                {
                    "project_plot_id": pid,
                    "control_plot_id": str(ctrl.iloc[j].get("plot_id", f"C-{j}")),
                    "mahalanobis_dist": float(d_ij),
                    "weight_eq_a1": float(w_ij),
                }
            )
        row: dict[str, Any] = {
            "project_plot_id": pid,
            "matched_control_ids": ",".join(str(ctrl.iloc[j].get("plot_id", f"C-{j}")) for j in js),
            "mean_mahalanobis_dist": round(float(np.mean(md)), 4),
        }
        for col in _PAIR_VALUE_COLS:
            p_val = float(proj.iloc[i][col]) if col in proj.columns else float("nan")
            if col in ctrl.columns:
                c_vals = ctrl.iloc[js][col].to_numpy(dtype=float)
                # Weighted sum over the matched set (NaN if any member is missing, as in A1.4 Step 5).
                c_val = float(np.sum(w * c_vals)) if np.all(np.isfinite(c_vals)) else float("nan")
            else:
                c_val = float("nan")
            row[f"project_{col}"] = p_val
            row[f"control_{col}"] = c_val
        row["paired_net_delta_si"] = row["project_delta_si"] - row["control_delta_si"]
        pair_rows.append(row)

    pairs_df = pd.DataFrame(pair_rows)
    long_df = pd.DataFrame(long_rows)

    matched_ctrl_df = ctrl.iloc[used_ctrl_rows].reset_index(drop=True)
    post_smd = compute_smd(proj, matched_ctrl_df, covs, control_weights=long_df["weight_eq_a1"].to_numpy())
    finite_smds = [abs(v) for v in post_smd.values() if v is not None]
    max_post_smd = max(finite_smds) if finite_smds else 0.0

    # NON-VM0047 diagnostic: paired two-epoch difference-in-differences (sets are independent: no reuse).
    diffs = pairs_df["paired_net_delta_si"].to_numpy(dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) >= 2:
        did_mean = float(np.mean(diffs))
        did_se = float(np.std(diffs, ddof=1) / np.sqrt(len(diffs)))
        t_crit = float(stats.t.ppf(0.5 + confidence_level / 2.0, df=len(diffs) - 1))
        did = {
            "label": "diagnostic_did_not_vm0047",
            "note": "Paired 2023->2024 difference-in-differences of SI with Eq. (A1) control weights. Not the VM0047 estimand; VM0047 uses the slope ratio PB (Eqs. A5-A8).",
            "n_sets": int(len(diffs)),
            "net_delta_si": _r(did_mean),
            "se": _r(did_se),
            "confidence_level": confidence_level,
            "ci_halfwidth": _r(t_crit * did_se),
        }
    else:
        did = {"label": "diagnostic_did_not_vm0047", "n_sets": int(len(diffs)), "net_delta_si": None}

    return MatchingResult(
        matched_pairs_df=pairs_df,
        matched_sets_long_df=long_df,
        matched_control_plot_ids=sorted(long_df["control_plot_id"].unique().tolist()),
        covariates=covs,
        k_neighbors=int(k_neighbors),
        n_project_matched=int(n_p),
        n_control_pool=int(n_c),
        n_unique_controls_used=int(long_df["control_plot_id"].nunique()),
        max_control_reuse=max_reuse,
        total_mahalanobis_cost=round(float(cost[row_ind, col_ind].sum()), 4),
        mean_mahalanobis_dist=round(float(long_df["mahalanobis_dist"].mean()), 4),
        max_mahalanobis_dist=round(float(long_df["mahalanobis_dist"].max()), 4),
        pre_match_smd=pre_smd,
        post_match_smd=post_smd,
        max_post_match_smd=round(max_post_smd, 4),
        diagnostic_did=did,
    )


def weighted_slope(
    t: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    clusters: np.ndarray | None = None,
) -> dict[str, Any]:
    """Weighted least-squares slope of y on t, VM0047 v1.1 Eqs. (A5)/(A6), with standard errors.

    slope = [sum(w t y) - sum(w t) sum(w y) / sum(w)] / [sum(w t^2) - (sum(w t))^2 / sum(w)]
    Model-based SE (implementation choice; VM0047 does not specify it): sigma^2 = sum(w r^2)/(n-2),
    Var(slope) = sigma^2 / sum(w (t - t_w)^2). Cluster-robust CR1 SE by `clusters` is a diagnostic.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    n = len(t)
    sw = float(np.sum(w))
    swt = float(np.sum(w * t))
    swy = float(np.sum(w * y))
    sxx = float(np.sum(w * t * t) - swt * swt / sw) if sw > 0 else 0.0
    out: dict[str, Any] = {"n_obs": int(n), "slope": None, "se": None, "p_value": None, "se_cluster_robust": None}
    if n < 3 or sw <= 0 or sxx <= 1e-12:
        return out
    sxy = float(np.sum(w * t * y) - swt * swy / sw)
    slope = sxy / sxx
    intercept = (swy - slope * swt) / sw
    resid = y - intercept - slope * t
    dof = n - 2
    sigma2 = float(np.sum(w * resid * resid) / dof)
    se = float(np.sqrt(max(sigma2, 0.0) / sxx))
    if se > 0:
        p_val = float(2.0 * stats.t.sf(abs(slope / se), df=dof))
    else:
        p_val = 0.0 if abs(slope) > 0 else 1.0
    out.update({"slope": slope, "se": se, "p_value": p_val, "df": dof, "intercept": intercept})

    if clusters is not None:
        x_c = t - swt / sw
        score = pd.Series(w * x_c * resid).groupby(np.asarray(clusters)).sum().to_numpy()
        g = len(score)
        if g > 1:
            corr = (g / (g - 1.0)) * ((n - 1.0) / (n - 2.0))
            out["se_cluster_robust"] = float(np.sqrt(corr * np.sum(score * score)) / sxx)
            out["n_clusters"] = int(g)
    return out


def compute_performance_benchmark(
    match_res: MatchingResult,
    project_df: pd.DataFrame,
    control_df: pd.DataFrame,
    si_epoch_times: dict[str, float],
    *,
    table_a2: dict[str, Any] | None = None,
    z_critical: float = VM0047_Z_CRITICAL,
    control_slope_alpha: float = VM0047_CONTROL_SLOPE_ALPHA,
    min_project_plots: int = VM0047_MIN_PROJECT_PLOTS,
    min_time_steps: int = VM0047_MIN_MONITORING_TIME_STEPS,
) -> dict[str, Any]:
    """VM0047 v1.1 A1.4 Steps 5-6: SI slopes (Eqs. A3-A6), Z test (Eq. A7) and PB_t (Eq. A8).

    `si_epoch_times` maps SI columns to years elapsed since project start (t=0 at start). Only epochs
    with t >= 0 enter the monitoring slopes (Step 5: accumulated series from t = 0 to t).
    """
    mon = sorted(((c, float(t)) for c, t in si_epoch_times.items() if float(t) >= 0.0), key=lambda x: x[1])
    long_df = match_res.matched_sets_long_df
    p_lookup = _by_plot_id(project_df)
    c_lookup = _by_plot_id(control_df)

    p_t: list[float] = []
    p_y: list[float] = []
    p_cl: list[str] = []
    c_t: list[float] = []
    c_y: list[float] = []
    c_w: list[float] = []
    c_cl: list[str] = []
    n_rs: dict[str, int] = {}

    sets = {pid: grp for pid, grp in long_df.groupby("project_plot_id", sort=True)}
    for col, t_val in mon:
        n_t = 0
        for pid, grp in sets.items():
            if col not in p_lookup.columns or col not in c_lookup.columns:
                continue
            y_p = float(p_lookup.at[pid, col]) if pid in p_lookup.index else float("nan")
            y_c = np.array(
                [float(c_lookup.at[cid, col]) if cid in c_lookup.index else np.nan for cid in grp["control_plot_id"]],
                dtype=float,
            )
            # Step 5: a matched set enters at time t only if the project plot AND all k controls have SI.
            if not (np.isfinite(y_p) and np.all(np.isfinite(y_c))):
                continue
            n_t += 1
            p_t.append(t_val)
            p_y.append(y_p)
            p_cl.append(pid)
            c_t.extend([t_val] * len(y_c))
            c_y.extend(y_c.tolist())
            c_w.extend(grp["weight_eq_a1"].astype(float).tolist())
            c_cl.extend([pid] * len(y_c))
        n_rs[col] = n_t

    n_cum = int(sum(n_rs.values()))
    time_steps_used = [t for c, t in mon if n_rs.get(c, 0) > 0]
    result: dict[str, Any] = {
        "source": "VM0047 v1.1 Appendix 1, A1.4 Steps 5-6, Eqs. (A3)-(A8)",
        "monitoring_si_epochs": {c: t for c, t in mon},
        "n_rs_t": n_rs,
        "n_rs_cumulative": n_cum,
        "n_time_steps": len(time_steps_used),
        "min_time_steps_required_v1_1": min_time_steps,
        "min_project_plots_required": min_project_plots,
        "weights": "Eq. (A3) W_control,i,j,t = W_control,i,j(Eq. A1) / sum_t n_rs_t; Eq. (A4) W_wp,i,t = 1 / sum_t n_rs_t",
        "se_method": "model-based WLS slope SE, sigma^2 = sum(w r^2)/(n_obs - 2) (implementation choice; VM0047 does not specify)",
    }

    if n_cum == 0 or len(time_steps_used) < 2:
        result.update(
            {
                "delta_si_wp": None,
                "delta_si_control": None,
                "z": None,
                "pb_t": None,
                "pathway": "not_computable",
                "status": "insufficient_data",
            }
        )
        return result

    # Eq. (A4) project weights and Eq. (A3) control weights (constant 1/sum n_rs_t scaling).
    w_p = np.full(len(p_t), 1.0 / n_cum)
    w_c = np.asarray(c_w, dtype=float) / n_cum
    fit_wp = weighted_slope(np.array(p_t), np.array(p_y), w_p, clusters=np.array(p_cl))  # Eq. (A6)
    fit_c = weighted_slope(np.array(c_t), np.array(c_y), w_c, clusters=np.array(c_cl))  # Eq. (A5)

    d_wp, d_c = fit_wp["slope"], fit_c["slope"]
    se_wp, se_c = fit_wp["se"], fit_c["se"]
    z = None
    z_cr = None
    if d_wp is not None and d_c is not None and se_wp is not None and se_c is not None:
        denom = float(np.sqrt(se_wp**2 + se_c**2))
        z = (d_wp - d_c) / denom if denom > 0 else None  # Eq. (A7)
        if fit_wp.get("se_cluster_robust") is not None and fit_c.get("se_cluster_robust") is not None:
            denom_cr = float(np.sqrt(fit_wp["se_cluster_robust"] ** 2 + fit_c["se_cluster_robust"] ** 2))
            z_cr = (d_wp - d_c) / denom_cr if denom_cr > 0 else None

    significant = z is not None and abs(z) >= z_critical
    # Step 6: control slope set to zero in Eq. (A8) if insignificant (P > 0.05) or negative.
    ctrl_zeroed = d_c is None or (fit_c["p_value"] is not None and fit_c["p_value"] > control_slope_alpha) or d_c < 0.0
    d_c_for_pb = 0.0 if ctrl_zeroed else float(d_c)

    if z is None:
        pathway, pb = "not_computable", None
    elif not significant:
        pathway, pb = "a_not_significant_pb_equals_1", 1.0  # Step 6(a)
    elif d_wp is None or d_wp <= 0.0:
        pathway, pb = "b_undefined_nonpositive_project_slope", None
    else:
        pathway, pb = "b_significant_eq_a8", d_c_for_pb / float(d_wp)  # Eq. (A8)

    z_power = float(stats.norm.ppf(0.80))
    se_diff = float(np.sqrt(se_wp**2 + se_c**2)) if (se_wp is not None and se_c is not None) else None

    plots_ok = all(v >= min_project_plots for v in n_rs.values() if v > 0)
    steps_ok = len(time_steps_used) >= min_time_steps
    a2_ok = bool(table_a2.get("satisfied")) if table_a2 is not None else None
    conformance_failures: list[str] = []
    if not steps_ok:
        conformance_failures.append(f"fewer than {min_time_steps} monitoring time steps (Step 5)")
    if not plots_ok:
        conformance_failures.append(f"n_rs_t < {min_project_plots} project plots at some time step (Step 5)")
    if a2_ok is False:
        conformance_failures.append(
            "matching covariates do not include SI at >= 3 historic time points (Table A2): "
            f"missing windows {table_a2.get('missing_required_windows')}"
        )

    result.update(
        {
            "delta_si_wp": _r(d_wp),
            "delta_si_wp_se": _r(se_wp),
            "delta_si_wp_se_cluster_robust": _r(fit_wp.get("se_cluster_robust")),
            "delta_si_control": _r(d_c),
            "delta_si_control_se": _r(se_c),
            "delta_si_control_se_cluster_robust": _r(fit_c.get("se_cluster_robust")),
            "delta_si_control_p_value": _r(fit_c.get("p_value")),
            "delta_si_control_set_to_zero_in_eq_a8": bool(ctrl_zeroed),
            "delta_si_control_used_in_eq_a8": _r(d_c_for_pb),
            "z": _r(z, 4),
            "z_cluster_robust_diagnostic": _r(z_cr, 4),
            "z_critical": z_critical,
            "significantly_different": bool(significant),
            "pathway": pathway,
            "pb_t": _r(pb, 6),
            "removals_creditable_under_eq32": bool(pb is not None and pb < 1.0),
            "slope_difference": _r(d_wp - d_c) if (d_wp is not None and d_c is not None) else None,
            "slope_difference_se": _r(se_diff),
            "mde_80pct_power_slope_difference": _r((z_critical + z_power) * se_diff) if se_diff is not None else None,
            "ex_ante_pb_control_slope_t_minus10_to_0": None,
            "ex_ante_note": "A1.3 ex-ante PB needs control SI over t=-10..0; not computable from the supplied epochs.",
            "conformance_failures": conformance_failures,
            "status": "computed" if not conformance_failures else "insufficient_data",
        }
    )
    return result


def evaluate_performance_benchmark_check(pb: dict[str, Any]) -> dict[str, Any]:
    """`ST-02-PERFORMANCE-BENCHMARK`: VM0047 v1.1 Eqs. (A5)-(A8) outcome and data sufficiency."""
    pb_t = pb.get("pb_t")
    if pb.get("status") != "computed" or pb_t is None or pb_t >= 1.0:
        status = "FAIL"
    else:
        status = "PASS"
    parts = []
    if pb.get("delta_si_wp") is not None:
        parts.append(
            f"dSI_wp={pb['delta_si_wp']:+.5f}/yr (SE {pb['delta_si_wp_se']:.5f}), "
            f"dSI_control={pb['delta_si_control']:+.5f}/yr (SE {pb['delta_si_control_se']:.5f}, "
            f"p={pb['delta_si_control_p_value']}), Z={pb['z']}, pathway={pb['pathway']}, PB_t={pb_t}."
        )
    if pb_t is not None and pb_t >= 1.0:
        parts.append("PB_t >= 1, so Eq. (32) credits no removals for this interval.")
    if pb.get("conformance_failures"):
        parts.append("VM0047 data requirements not met: " + "; ".join(pb["conformance_failures"]) + ".")
    return {
        "check_id": "ST-02-PERFORMANCE-BENCHMARK",
        "attack_vector": "VM0047 v1.1 A1.4 Steps 5-6: WLS SI slopes, Z test (Eq. A7) and PB_t (Eq. A8)",
        "status": status,
        "observed_value": {
            "vm0047_status": pb.get("status"),
            "delta_si_wp": pb.get("delta_si_wp"),
            "delta_si_control": pb.get("delta_si_control"),
            "z": pb.get("z"),
            "z_cluster_robust_diagnostic": pb.get("z_cluster_robust_diagnostic"),
            "pb_t": pb_t,
            "pathway": pb.get("pathway"),
            "n_rs_t": pb.get("n_rs_t"),
            "n_time_steps": pb.get("n_time_steps"),
            "conformance_failures": pb.get("conformance_failures"),
        },
        "threshold": {
            "z_critical": VM0047_Z_CRITICAL,
            "control_slope_alpha": VM0047_CONTROL_SLOPE_ALPHA,
            "min_time_steps_v1_1": VM0047_MIN_MONITORING_TIME_STEPS,
            "min_project_plots": VM0047_MIN_PROJECT_PLOTS,
            "min_historic_si_epochs_table_a2": VM0047_MIN_HISTORIC_SI_EPOCHS,
        },
        "interpretation": " ".join(parts) or "Performance benchmark not computable.",
    }


TABLE_A1_REQUIRED_FILTERS: tuple[str, ...] = (
    "jurisdictional_boundary",
    "ecoregion_biome",
    "policy_environment",
    "land_tenure",
    "distance_100km",
)


def _tag_points(
    points: gpd.GeoDataFrame,
    polygons: gpd.GeoDataFrame | None,
    value_col: str,
    *,
    default: Any = None,
    pretag_col: str | None = None,
) -> pd.Series:
    """First intersecting polygon value per point (``default`` where no polygon covers the point).

    Points that already carry a value in ``pretag_col`` (donor candidates beyond the AOI, tagged at
    staging from the national source layer) keep it; the bundled AOI clip cannot cover them.
    """
    if polygons is None or value_col not in polygons.columns:
        return pd.Series([None] * len(points), index=points.index, dtype=object)
    if polygons.empty:
        out = pd.Series([None] * len(points), index=points.index, dtype=object)
    else:
        polys = polygons[[value_col, "geometry"]].to_crs(points.crs)
        joined = gpd.sjoin(points[["geometry"]], polys, how="left", predicate="intersects")
        out = joined[~joined.index.duplicated(keep="first")][value_col].reindex(points.index).astype(object)
    if pretag_col and pretag_col in points.columns:
        pre = points[pretag_col].astype(object)
        out = pre.where(pre.notna(), out)
    if default is not None:
        out = out.where(out.notna(), default)
    return out.astype(object)


def delineate_table_a1_donor_pool(
    project_gdf: gpd.GeoDataFrame,
    candidate_gdf: gpd.GeoDataFrame,
    *,
    metric_crs: Any,
    jurisdiction_gdf: gpd.GeoDataFrame | None = None,
    jurisdiction_col: str = "WADMPR",
    ecoregion_gdf: gpd.GeoDataFrame | None = None,
    biome_col: str = "BIOME_NUM",
    tenure_gdf: gpd.GeoDataFrame | None = None,
    tenure_col: str = "kh_code",
    tenure_outside_label: str = "APL",
    policy_gdf: gpd.GeoDataFrame | None = None,
    policy_sources: tuple[str, ...] = (),
    policy_sources_unavailable: tuple[str, ...] = (),
    max_distance_m: float = 100_000.0,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """Apply the VM0047 v1.1 Table A1 donor-pool factors to candidate control units.

    Factors, in Table A1 order: jurisdictional boundary, ecoregion at biome level, policy environment
    (presence/absence of a government-funded tree-planting incentive must match the project area),
    land tenure (only classes present in the project area; every project class must be represented),
    and a 100 km radius of a project plot. A candidate that cannot be tagged for a factor whose layer
    was supplied is excluded, because its conformance cannot be shown. A factor whose layer is missing
    is reported as not evaluated rather than assumed satisfied.
    """
    proj = project_gdf.to_crs(metric_crs).copy()
    cand = candidate_gdf.to_crs(metric_crs).copy()
    report: dict[str, Any] = {"n_candidates_in": int(len(cand)), "steps": [], "not_evaluated": [], "partial": []}

    def _step(name: str, keep: pd.Series, detail: dict[str, Any]) -> None:
        nonlocal cand
        before = len(cand)
        cand = cand.loc[keep.reindex(cand.index).fillna(False).astype(bool)].copy()
        report["steps"].append({"filter": name, "n_before": int(before), "n_after": int(len(cand)), **detail})

    # 1. Jurisdictional boundary
    if jurisdiction_gdf is not None and not jurisdiction_gdf.empty:
        pj = _tag_points(proj, jurisdiction_gdf, jurisdiction_col)
        cj = _tag_points(cand, jurisdiction_gdf, jurisdiction_col, pretag_col=jurisdiction_col)
        proj_set = sorted({str(v) for v in pj.dropna()})
        _step("jurisdictional_boundary", cj.isin(proj_set) & cj.notna(),
              {"project_classes": proj_set, "project_untagged": int(pj.isna().sum())})
    else:
        report["not_evaluated"].append("jurisdictional_boundary")

    # 2. Ecoregion at biome level
    if ecoregion_gdf is not None and not ecoregion_gdf.empty:
        pb_ = _tag_points(proj, ecoregion_gdf, biome_col)
        cb = _tag_points(cand, ecoregion_gdf, biome_col, pretag_col=biome_col)
        proj_set = sorted({int(v) for v in pb_.dropna()})
        _step("ecoregion_biome", pd.to_numeric(cb, errors="coerce").isin(proj_set) & cb.notna(),
              {"project_classes": proj_set, "project_untagged": int(pb_.isna().sum())})
        if "ECO_NAME" in ecoregion_gdf.columns:
            pe = _tag_points(proj, ecoregion_gdf, "ECO_NAME")
            ce = _tag_points(cand, ecoregion_gdf, "ECO_NAME", pretag_col="ECO_NAME")
            report["ecoregion_names_project"] = {str(k): int(v) for k, v in pe.value_counts().items()}
            report["ecoregion_names_donor_pool"] = {str(k): int(v) for k, v in ce.value_counts().items()}
    else:
        report["not_evaluated"].append("ecoregion_biome")

    # 3. Policy environment: presence/absence of a government-funded tree-planting programme
    if policy_gdf is not None:
        flag = policy_gdf.assign(_policy=True)
        pp = _tag_points(proj, flag, "_policy", default=False).astype(bool)
        cp = _tag_points(cand, flag, "_policy", default=False, pretag_col="policy_programme").astype(bool)
        proj_set = sorted({bool(v) for v in pp})
        _step("policy_environment", cp.isin(proj_set),
              {"project_classes": ["programme_present" if v else "programme_absent" for v in proj_set],
               "sources": list(policy_sources), "sources_unavailable": list(policy_sources_unavailable)})
        if policy_sources_unavailable:
            report["partial"].append("policy_environment")
    else:
        report["not_evaluated"].append("policy_environment")

    # 4. Land tenure: classes present in the project area only; each must be represented
    if tenure_gdf is not None:
        pt = _tag_points(proj, tenure_gdf, tenure_col, default=tenure_outside_label)
        ct = _tag_points(cand, tenure_gdf, tenure_col, default=tenure_outside_label, pretag_col=tenure_col)
        proj_set = sorted({str(v) for v in pt})
        proj_counts = {str(k): int(v) for k, v in pt.value_counts().items()}
        _step("land_tenure", ct.astype(str).isin(proj_set), {"project_classes": proj_set, "project_counts": proj_counts})
        donor_t = _tag_points(cand, tenure_gdf, tenure_col, default=tenure_outside_label, pretag_col=tenure_col).astype(str)
        donor_counts = {str(k): int(v) for k, v in donor_t.value_counts().items()}
        report["tenure_donor_counts"] = donor_counts
        report["tenure_unrepresented"] = sorted(c for c in proj_set if donor_counts.get(c, 0) == 0)
    else:
        report["not_evaluated"].append("land_tenure")

    # 5. Within 100 km of a project plot centroid
    if len(cand) and len(proj):
        proj_union = proj.geometry.centroid.union_all()
        d = cand.geometry.centroid.distance(proj_union)
        _step("distance_100km", d <= max_distance_m, {"max_distance_m": max_distance_m})

    report["n_donor_pool"] = int(len(cand))
    return cand.to_crs(candidate_gdf.crs), report


def evaluate_donor_pool_table_a1_check(
    primary_match: MatchingResult,
    project_geometries_gdf: gpd.GeoDataFrame | None,
    control_geometries_gdf: gpd.GeoDataFrame | None,
    *,
    metric_crs: Any,
    max_distance_m: float = 100_000.0,
    donor_pool_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """`ST-02-DONOR-POOL-TABLE-A1`: were the VM0047 v1.1 Table A1 donor-pool factors applied?

    FAIL when a matched control lies beyond 100 km, a project land-tenure class has no donor, or a
    required factor could not be evaluated. WARN when a factor was applied with known missing sources
    (e.g. policy programmes whose maps are not public), or when donors from staged points beyond the
    AOI disagree with the bundled rasters by more than 0.10 SD on a matching covariate (a source bias
    of that size could pass for an imbalance of the same size). PASS only when every factor was applied in full.
    """
    max_dist_m = None
    n_beyond = None
    if (
        project_geometries_gdf is not None
        and control_geometries_gdf is not None
        and not project_geometries_gdf.empty
        and not control_geometries_gdf.empty
    ):
        pg = project_geometries_gdf.to_crs(metric_crs)
        cg = control_geometries_gdf.to_crs(metric_crs)
        p_pt = dict(zip(pg["plot_id"].astype(str), pg.geometry.centroid))
        c_pt = dict(zip(cg["plot_id"].astype(str), cg.geometry.centroid))
        dists = [
            p_pt[r.project_plot_id].distance(c_pt[r.control_plot_id])
            for r in primary_match.matched_sets_long_df.itertuples()
            if r.project_plot_id in p_pt and r.control_plot_id in c_pt
        ]
        if dists:
            max_dist_m = float(max(dists))
            n_beyond = int(sum(d > max_distance_m for d in dists))

    rep = donor_pool_report or {}
    applied = [s["filter"] for s in rep.get("steps", [])]
    not_evaluated = [f for f in TABLE_A1_REQUIRED_FILTERS if f not in applied]
    partial = list(rep.get("partial", []))
    unrepresented = list(rep.get("tenure_unrepresented", []))

    agreement = rep.get("external_source_agreement") or {}
    source_biased = sorted(
        k for k, v in agreement.items()
        if isinstance(v, dict) and v.get("bias_in_sd") is not None and abs(v["bias_in_sd"]) > SOURCE_BIAS_SD_LIMIT
    )
    if n_beyond or unrepresented or not_evaluated:
        status = "FAIL"
    elif partial or source_biased:
        status = "WARN"
    else:
        status = "PASS"

    parts = [f"Max matched-control distance {None if max_dist_m is None else round(max_dist_m)} m (limit {max_distance_m:.0f} m)."]
    if applied:
        parts.append(
            "Table A1 factors applied to the donor pool: "
            + "; ".join(f"{s['filter']} {s['n_before']}->{s['n_after']}" for s in rep["steps"]) + "."
        )
    if not_evaluated:
        parts.append(f"Not evaluated (layer missing): {not_evaluated}, so conformance is unverified.")
    if unrepresented:
        parts.append(f"Project land-tenure class(es) {unrepresented} have no donor-pool unit (Table A1 requires every class represented).")
    if partial:
        unavailable = next((s.get("sources_unavailable") for s in rep.get("steps", []) if s["filter"] == "policy_environment"), [])
        parts.append(f"Applied with missing sources: {partial} (not public: {unavailable}).")
    if rep.get("matched_by_source"):
        parts.append(f"Matched controls by source: {rep['matched_by_source']}.")
    if source_biased:
        parts.append(
            f"Point samples beyond the AOI differ from the bundled rasters by more than {SOURCE_BIAS_SD_LIMIT} SD on "
            f"{source_biased} (measured at in-AOI check points)."
        )
    return {
        "check_id": "ST-02-DONOR-POOL-TABLE-A1",
        "attack_vector": "VM0047 v1.1 Table A1 donor-pool delineation (jurisdiction, ecoregion, policy, tenure, <= 100 km)",
        "status": status,
        "observed_value": {
            "distance_criterion_max_m": _r(max_dist_m, 1),
            "matched_controls_beyond_100km": n_beyond,
            "filters_applied": rep.get("steps", []),
            "filters_not_evaluated": not_evaluated,
            "filters_partial": partial,
            "tenure_unrepresented": unrepresented,
            "ecoregion_names_project": rep.get("ecoregion_names_project"),
            "ecoregion_names_donor_pool": rep.get("ecoregion_names_donor_pool"),
            "optional_filters_not_implemented": ["registered_afolu_projects"],
            "external_points": rep.get("external_points"),
            "donor_pool_by_source": rep.get("donor_pool_by_source"),
            "matched_by_source": rep.get("matched_by_source"),
            "external_source_agreement": agreement or None,
            "source_biased_covariates": source_biased,
        },
        "threshold": {"max_distance_m": max_distance_m, "required_filters": list(TABLE_A1_REQUIRED_FILTERS)},
        "interpretation": " ".join(parts),
    }


def _parallel_trends_check(
    primary_match: MatchingResult,
    project_df: pd.DataFrame,
    control_pool_df: pd.DataFrame,
    pre_project_si_times: dict[str, float] | None,
    equivalence_margin_sd: float,
    alpha: float,
) -> dict[str, Any]:
    """Playbook placebo: pre-project SI slopes of project plots vs their MATCHED control sets (TOST)."""
    pre = {c: float(t) for c, t in (pre_project_si_times or {}).items() if float(t) <= 0.0}
    pre = {c: t for c, t in pre.items() if c in project_df.columns and c in control_pool_df.columns}
    base = {
        "check_id": "ST-02-PARALLEL-TRENDS",
        "attack_vector": "Pre-project SI trajectory of project plots vs matched control sets (playbook placebo, TOST equivalence)",
        "threshold": {
            "equivalence_margin": f"{equivalence_margin_sd} x pooled SD of pre-project slopes (playbook choice mirroring SDM 0.25)",
            "alpha": alpha,
            "min_pre_project_epochs": 2,
        },
    }
    if len(pre) < 2:
        return {
            **base,
            "status": "WARN",
            "observed_value": {"pre_project_epochs_available": len(pre), "result": "unverifiable"},
            "interpretation": (
                f"Only {len(pre)} pre-project SI epoch(s) available; pre-project trends cannot be tested. "
                "VM0047 v1.1 Table A2 itself requires SI at >= 3 historic time points (t=-10..-8, t=-8..-1, t=0)."
            ),
        }

    cols = sorted(pre, key=lambda c: pre[c])
    tt = np.array([pre[c] for c in cols], dtype=float)

    def _ols_slope(vals: np.ndarray) -> float:
        ok = np.isfinite(vals)
        if ok.sum() < 2 or np.ptp(tt[ok]) <= 0:
            return float("nan")
        return float(np.polyfit(tt[ok], vals[ok], 1)[0])

    p_idx = _by_plot_id(project_df)
    c_idx = _by_plot_id(control_pool_df)
    d_list: list[float] = []
    p_slopes: list[float] = []
    c_slopes: list[float] = []
    for pid, grp in primary_match.matched_sets_long_df.groupby("project_plot_id"):
        if pid not in p_idx.index:
            continue
        sp = _ols_slope(p_idx.loc[pid, cols].to_numpy(dtype=float))
        sc_each = np.array([_ols_slope(c_idx.loc[cid, cols].to_numpy(dtype=float)) for cid in grp["control_plot_id"]])
        if not np.isfinite(sp) or not np.all(np.isfinite(sc_each)):
            continue
        sc = float(np.sum(grp["weight_eq_a1"].to_numpy(dtype=float) * sc_each))
        p_slopes.append(sp)
        c_slopes.append(sc)
        d_list.append(sp - sc)

    d = np.array(d_list)
    n = len(d)
    if n < 3:
        return {
            **base,
            "status": "WARN",
            "observed_value": {"pre_project_epochs_available": len(pre), "n_sets": n, "result": "insufficient_sets"},
            "interpretation": "Too few matched sets with complete pre-project SI to test trends.",
        }
    mean_d = float(np.mean(d))
    se_d = float(np.std(d, ddof=1) / np.sqrt(n))
    pooled_sd = float(np.sqrt(0.5 * (np.var(p_slopes, ddof=1) + np.var(c_slopes, ddof=1))))
    margin = equivalence_margin_sd * pooled_sd
    if se_d > 0:
        p_diff = float(2.0 * stats.t.sf(abs(mean_d / se_d), df=n - 1))
        p_lower = float(stats.t.sf((mean_d + margin) / se_d, df=n - 1))  # H0: mean <= -margin
        p_upper = float(stats.t.cdf((mean_d - margin) / se_d, df=n - 1))  # H0: mean >= +margin
        p_tost = max(p_lower, p_upper)
    else:
        p_diff = 0.0 if abs(mean_d) > 0 else 1.0
        p_tost = 0.0 if abs(mean_d) < margin else 1.0

    if p_tost < alpha:
        status, result = "PASS", "equivalent_within_margin"
        msg = f"Pre-project slopes equivalent within +/-{margin:.5f} SI/yr (TOST p={p_tost:.3f})."
    elif p_diff < alpha:
        status, result = "FAIL", "significantly_different"
        msg = f"Pre-project slopes differ (mean diff {mean_d:+.5f} SI/yr, p={p_diff:.3f}); matched controls do not share the pre-project trajectory."
    else:
        status, result = "WARN", "inconclusive"
        msg = (
            f"Inconclusive: no significant difference (p={p_diff:.3f}) but equivalence not shown "
            f"(TOST p={p_tost:.3f}); failing to reject a difference is not evidence of parallel trends."
        )
    return {
        **base,
        "status": status,
        "observed_value": {
            "pre_project_epochs_available": len(pre),
            "n_sets": n,
            "mean_slope_difference": _r(mean_d),
            "se": _r(se_d),
            "equivalence_margin": _r(margin),
            "p_difference": _r(p_diff, 4),
            "p_tost": _r(p_tost, 4),
            "result": result,
        },
        "interpretation": msg,
    }


def run_matching_stress_tests(
    *,
    primary_match: MatchingResult,
    project_df: pd.DataFrame,
    control_pool_df: pd.DataFrame,
    si_epoch_times: dict[str, float],
    performance_benchmark: dict[str, Any],
    table_a2: dict[str, Any],
    covariates: tuple[str, ...] | list[str] | None = None,
    max_covariate_smd: float = 0.10,
    equivalence_margin_sd: float = 0.25,
    alpha: float = 0.05,
    klhk_landcover_gdf: gpd.GeoDataFrame | None = None,
    project_geometries_gdf: gpd.GeoDataFrame | None = None,
    control_geometries_gdf: gpd.GeoDataFrame | None = None,
    gem15_vs_meta_canopy_corr: float | None = None,
    match_remedy: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run Module 02 red-team checks on the VM0047 v1.1 matching and performance benchmark."""
    covs = list(covariates or primary_match.covariates)
    checks: list[dict[str, Any]] = []

    # 1. ST-02-MATCHING-WITHOUT-REPLACEMENT (A1.4 Step 2(3))
    no_reuse = primary_match.max_control_reuse <= 1
    checks.append(
        {
            "check_id": "ST-02-MATCHING-WITHOUT-REPLACEMENT",
            "attack_vector": "VM0047 v1.1 A1.4 Step 2(3): k-NN optimal matching without replacement",
            "status": "PASS" if no_reuse else "FAIL",
            "observed_value": {
                "k_neighbors": primary_match.k_neighbors,
                "n_project_matched": primary_match.n_project_matched,
                "n_control_pool": primary_match.n_control_pool,
                "n_unique_controls_used": primary_match.n_unique_controls_used,
                "max_control_reuse": primary_match.max_control_reuse,
            },
            "threshold": {"max_control_reuse": 1, "required_pool": "k x n_project"},
            "interpretation": (
                f"Each of {primary_match.n_project_matched} project plots has k={primary_match.k_neighbors} distinct "
                f"controls; {primary_match.n_unique_controls_used} controls used once each (zero reuse)."
                if no_reuse
                else f"Control reuse detected (max {primary_match.max_control_reuse}x); violates A1.4 Step 2(3)."
            ),
        }
    )

    # 2. ST-02-MATCHING-COVARIATES-TABLE-A2
    a2_ok = bool(table_a2.get("satisfied"))
    checks.append(
        {
            "check_id": "ST-02-MATCHING-COVARIATES-TABLE-A2",
            "attack_vector": "VM0047 v1.1 Table A2: SI at >= 3 historic time points as matching covariates",
            "status": "PASS" if a2_ok else "FAIL",
            "observed_value": {
                "vm0047_status": "satisfied" if a2_ok else "insufficient_data",
                "historic_si_epochs_available": table_a2.get("historic_si_epochs_available"),
                "window_assignment": table_a2.get("window_assignment"),
                "missing_required_windows": table_a2.get("missing_required_windows"),
                "covariates_used": covs,
                "playbook_supplementary_covariates": [c for c in covs if not c.startswith("si_")],
            },
            "threshold": {"required_windows": list(TABLE_A2_SI_WINDOWS), "min_historic_si_epochs": VM0047_MIN_HISTORIC_SI_EPOCHS},
            "interpretation": (
                "Table A2 SI covariates present."
                if a2_ok
                else f"Insufficient data: {table_a2.get('n_historic_si_epochs')} historic SI epoch(s) supplied; "
                f"missing required windows {table_a2.get('missing_required_windows')}. Matching is not VM0047-conformant."
            ),
        }
    )

    # 3. ST-02-COVARIATE-BALANCE. VM0047 v1.1 A1.4 Step 3 judges validity on the stocking-index
    # covariates (Eq. A2, SDM <= 0.25 each). Playbook supplementary covariates (topography, VH) are not
    # part of that test; their imbalance is reported as a playbook diagnostic (WARN), never hidden.
    post = primary_match.post_match_smd
    si_smd = {c: v for c, v in post.items() if c.startswith("si_") and v is not None}
    supp_smd = {c: v for c, v in post.items() if not c.startswith("si_") and v is not None}
    si_max = max((abs(v) for v in si_smd.values()), default=0.0)
    supp_max = max((abs(v) for v in supp_smd.values()), default=0.0)
    supp_bad = sorted(c for c, v in supp_smd.items() if abs(v) > VM0047_SDM_LIMIT)
    if si_max > VM0047_SDM_LIMIT:
        bal_status = "FAIL"
    elif si_max > max_covariate_smd or supp_bad:
        bal_status = "WARN"
    else:
        bal_status = "PASS"
    remedy = match_remedy or {}
    if bal_status == "FAIL":
        interp = (
            f"SI covariate imbalance max |SDM|={si_max:.3f} exceeds the VM0047 0.25 limit: the match is not valid "
            f"after the Step 3 remedies tried ({remedy.get('summary', 'none recorded')})."
        )
    else:
        interp = f"VM0047 Step 3 match valid: SI covariate max |SDM|={si_max:.3f} (<= 0.25)."
        if remedy.get("k_selected") is not None and remedy.get("k_selected") != remedy.get("k_configured"):
            interp += f" Reached by lowering k from {remedy['k_configured']} to {remedy['k_selected']} (Step 3 remedy 2)."
        if si_max > max_covariate_smd:
            interp += f" Above the playbook's stricter 0.10 bar."
        if supp_bad:
            interp += (
                f" Playbook supplementary covariate(s) {supp_bad} remain imbalanced (max |SDM|={supp_max:.3f}): "
                "not part of the VM0047 validity test, but a VVB may question comparability (e.g. upland project "
                "vs lowland controls). Widening the donor radius (Step 3 remedy 1) needs covariates staged beyond the AOI."
            )
    checks.append(
        {
            "check_id": "ST-02-COVARIATE-BALANCE",
            "attack_vector": f"Eq. (A2) standardized difference of means on SI covariates (VM0047 valid <= 0.25; playbook PASS <= {max_covariate_smd:.2f}); supplementary covariates diagnostic",
            "status": bal_status,
            "observed_value": {
                "si_max_post_smd": round(si_max, 4),
                "supplementary_max_post_smd": round(supp_max, 4),
                "supplementary_imbalanced": supp_bad,
                "max_post_smd": primary_match.max_post_match_smd,
                "post_match_smd": post,
                "pre_match_smd": primary_match.pre_match_smd,
                "step3_remedy": remedy,
            },
            "threshold": {"playbook_strict": max_covariate_smd, "vm0047_formal": VM0047_SDM_LIMIT},
            "interpretation": interp,
        }
    )

    # 4. ST-02-PARALLEL-TRENDS (playbook placebo on matched sets)
    checks.append(
        _parallel_trends_check(
            primary_match, project_df, control_pool_df,
            {c: t for c, t in si_epoch_times.items() if t <= 0.0}, equivalence_margin_sd, alpha,
        )
    )

    # 5. ST-02-DONOR-PERTURBATION (sensitivity of the Z decision and PB to k and covariate choice)
    base_sig = performance_benchmark.get("significantly_different")
    base_pb = performance_benchmark.get("pb_t")
    variants: dict[str, Any] = {}
    alt_specs: list[tuple[str, int, list[str]]] = [
        (f"k={k_alt}", k_alt, covs) for k_alt in (1, 2, 5) if k_alt != primary_match.k_neighbors
    ]
    if len(covs) > 2:
        alt_specs += [(f"drop_{c}", primary_match.k_neighbors, [x for x in covs if x != c]) for c in covs]
    for name, k_alt, cov_alt in alt_specs:
        try:
            alt_m = match_control_plots(project_df, control_pool_df, covariates=cov_alt, k_neighbors=k_alt)
            alt_pb = compute_performance_benchmark(alt_m, project_df, control_pool_df, si_epoch_times)
            variants[name] = {
                "z": alt_pb.get("z"),
                "pb_t": alt_pb.get("pb_t"),
                "significant": alt_pb.get("significantly_different"),
                "delta_si_control": alt_pb.get("delta_si_control"),
                "max_post_smd": alt_m.max_post_match_smd,
            }
        except MatchingInfeasibleError as exc:
            variants[name] = {"infeasible": str(exc)}
        except ValueError as exc:
            variants[name] = {"error": str(exc)}
    feasible = {k: v for k, v in variants.items() if "z" in v}
    flips = [k for k, v in feasible.items() if v.get("significant") != base_sig]
    pert_status = "WARN" if not feasible else ("FAIL" if flips else "PASS")
    checks.append(
        {
            "check_id": "ST-02-DONOR-PERTURBATION",
            "attack_vector": "PB / Z-test decision stability under alternative k and leave-one-covariate-out (sensitivity only; VM0047 fixes k for the project lifetime)",
            "status": pert_status,
            "observed_value": {
                "baseline_z": performance_benchmark.get("z"),
                "baseline_pb_t": base_pb,
                "decision_flips": flips,
                "variants": variants,
            },
            "threshold": {"decision_flips": []},
            "interpretation": (
                "No feasible perturbation variants."
                if not feasible
                else (
                    f"Z-test decision changes under {flips}; benchmark outcome is fragile."
                    if flips
                    else f"Z-test decision stable across {len(feasible)} feasible variants."
                )
            ),
        }
    )

    # 6. ST-02-OPTICAL-SAR-DIVERGENCE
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
            "attack_vector": "Optical greening vs. Sentinel-1 C-band SAR (GRD sigma0) divergence (playbook heuristic thresholds)",
            "status": sar_status,
            "observed_value": {
                "net_delta_evi": None if not np.isfinite(net_evi) else round(net_evi, 5),
                "net_delta_rvi": None if not np.isfinite(net_rvi) else round(net_rvi, 5),
            },
            "threshold": "Directional agreement between optical EVI and radar RVI (playbook heuristic)",
            "interpretation": (
                f"Optical (net dEVI={net_evi:+.4f}) and SAR (net dRVI={net_rvi:+.4f}) signals are consistent."
                if sar_status == "PASS"
                else f"Optical (net dEVI={net_evi:+.4f}) diverges from SAR (net dRVI={net_rvi:+.4f}); "
                "investigate herbaceous flush, seasonal crops, or cloud/smoke bias."
            ),
        }
    )

    # 7. ST-02-SATURATION-CEILING (playbook heuristic thresholds)
    evi_sat = (pairs["project_evi_2024"] > 0.65).fillna(False)
    rvi_sat = (pairs["project_rvi_2024"] >= 0.90).fillna(False)
    sat_pct = round(100.0 * float((evi_sat | rvi_sat).mean()), 2) if len(pairs) > 0 else 0.0
    sat_status = "PASS" if sat_pct <= 20.0 else ("WARN" if sat_pct <= 40.0 else "FAIL")
    checks.append(
        {
            "check_id": "ST-02-SATURATION-CEILING",
            "attack_vector": "C-band SAR (RVI >= 0.90) / optical EVI (> 0.65) saturation (playbook heuristic thresholds)",
            "status": sat_status,
            "observed_value": {"saturated_project_plots_pct": sat_pct},
            "threshold": {"warn_pct": 20.0, "fail_pct": 40.0},
            "interpretation": (
                f"{sat_pct:.1f}% of project plots are near the optical/C-band index ceiling."
                if sat_status == "PASS"
                else f"{sat_pct:.1f}% of project plots are near the EVI/RVI ceiling; consider L-band, LiDAR or field plots."
            ),
        }
    )

    # 8. ST-02-MONOCULTURE-CONTAMINATION
    if klhk_landcover_gdf is not None and project_geometries_gdf is not None and not project_geometries_gdf.empty:
        lc = klhk_landcover_gdf.to_crs("EPSG:4326")
        mono_mask = pd.Series(False, index=lc.index)
        mosaic_mask = pd.Series(False, index=lc.index)
        if "ID_Penutu4" in lc.columns:
            mono_mask = mono_mask | lc["ID_Penutu4"].isin(KLHK_MONOCULTURE_CODES)
            mosaic_mask = mosaic_mask | lc["ID_Penutu4"].isin(KLHK_SMALLHOLDER_MOSAIC_CODES)
        if "KELAS_PL" in lc.columns:
            mono_mask = mono_mask | lc["KELAS_PL"].astype(str).str.strip().str.lower().isin(KLHK_MONOCULTURE_LABELS)
        mono_polys = lc.loc[mono_mask]
        mosaic_polys = lc.loc[mosaic_mask]

        def _hits(gdf_pts: gpd.GeoDataFrame | None, target_polys: gpd.GeoDataFrame) -> set[str]:
            if gdf_pts is None or gdf_pts.empty or target_polys.empty:
                return set()
            pts_wgs = gdf_pts.to_crs("EPSG:4326")[["plot_id", "geometry"]]
            joined = gpd.sjoin(pts_wgs, target_polys[["geometry"]], how="left", predicate="intersects")
            return set(joined.loc[joined["index_right"].notna(), "plot_id"].astype(str))

        def _palm_hits(gdf_pts: gpd.GeoDataFrame | None, cls: tuple[int, ...] = (1, 2)) -> set[str] | None:
            # Descals et al. (2024) oil palm v1_2 class sampled at each plot (1 industrial, 2 smallholder).
            if gdf_pts is None or gdf_pts.empty or "oil_palm_class" not in gdf_pts.columns:
                return None
            return set(gdf_pts.loc[gdf_pts["oil_palm_class"].isin(cls), "plot_id"].astype(str))

        def _pct(ids: set[str] | None, gdf_pts: gpd.GeoDataFrame | None) -> float | None:
            if ids is None or gdf_pts is None or gdf_pts.empty:
                return None
            return round(100.0 * len(ids) / len(gdf_pts), 2)

        matched_ctrl_geoms = None
        if control_geometries_gdf is not None and not control_geometries_gdf.empty:
            matched_ctrl_geoms = control_geometries_gdf[
                control_geometries_gdf["plot_id"].astype(str).isin(primary_match.matched_control_plot_ids)
            ]
        proj_klhk = _hits(project_geometries_gdf, mono_polys)
        ctrl_klhk = _hits(matched_ctrl_geoms, mono_polys)
        proj_palm = _palm_hits(project_geometries_gdf)
        ctrl_palm = _palm_hits(matched_ctrl_geoms)
        proj_klhk_pct = _pct(proj_klhk, project_geometries_gdf) or 0.0
        ctrl_klhk_pct = _pct(ctrl_klhk, matched_ctrl_geoms) or 0.0
        proj_mono_pct = _pct(proj_klhk | (proj_palm or set()), project_geometries_gdf) or 0.0
        ctrl_mono_pct = _pct(ctrl_klhk | (ctrl_palm or set()), matched_ctrl_geoms) or 0.0
        proj_mosaic_pct = _pct(_hits(project_geometries_gdf, mosaic_polys), project_geometries_gdf) or 0.0
        palm_split = None
        if proj_palm is not None:
            palm_split = {
                "industrial": _pct(_palm_hits(project_geometries_gdf, (1,)), project_geometries_gdf),
                "smallholder": _pct(_palm_hits(project_geometries_gdf, (2,)), project_geometries_gdf),
            }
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
                "attack_vector": "Oil palm / rubber / pulpwood plantation contamination (KLHK 2024 + Descals 2024 oil palm v1_2 + smallholder mosaic + GEM-15/Meta canopy check)",
                "status": mono_status,
                "observed_value": {
                    "project_plantation_pct": proj_mono_pct,
                    "matched_control_plantation_pct": ctrl_mono_pct,
                    "project_klhk_plantation_pct": proj_klhk_pct,
                    "matched_control_klhk_plantation_pct": ctrl_klhk_pct,
                    "project_oil_palm_descals_pct": _pct(proj_palm, project_geometries_gdf),
                    "project_oil_palm_descals_by_type_pct": palm_split,
                    "matched_control_oil_palm_descals_pct": _pct(ctrl_palm, matched_ctrl_geoms),
                    "project_smallholder_mosaic_20091_20092_pct": proj_mosaic_pct,
                    "gem15_vs_meta_canopy_corr": gem15_vs_meta_canopy_corr,
                },
                "threshold": {"plantation_pct": 0.0, "smallholder_mosaic_warn_pct": 10.0, "min_canopy_corr": 0.50, "basis": "playbook heuristic thresholds (no published source)"},
                "interpretation": (
                    "Zero plots intersect KLHK 2024 plantations or Descals oil palm, smallholder mosaic exposure <= 10%, and structural height agrees."
                    if mono_status == "PASS"
                    else f"Plantation overlap, KLHK 2024 or Descals oil palm (project={proj_mono_pct:.1f}%, "
                    f"matched controls={ctrl_mono_pct:.1f}%; Descals oil palm alone: project={_pct(proj_palm, project_geometries_gdf)}%), "
                    f"KLHK smallholder mosaic 20091/20092 exposure={proj_mosaic_pct:.1f}%, "
                    f"GEM-15 vs Meta canopy corr={gem15_vs_meta_canopy_corr}; verify against an oil palm mask / high-res imagery."
                ),
            }
        )

    return checks
