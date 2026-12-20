"""Deforestation-risk diagnostics, an AOI-scale VT0007 benchmark emulation, VMD0055 leakage belt and nesting math.

Anchors on Verra VCS Version 5 + VM0048 v1.0 (Reducing Emissions from Deforestation and Forest Degradation;
active 2023-11-27; only the avoided unplanned deforestation module is available, degradation and planned
deforestation modules are under development) + VMD0055 (Estimation of Emission Reductions from Avoiding
Unplanned Deforestation; v1.2 active since 2026-12-09, v1.1 of 2024-10-21 still active) + VT0007 v1.0
(Unplanned Deforestation Allocation, UDef-A; active since 2024-02-23).

What this module is and is not (`screening_proxy` ONLY):
- Under VM0048 / VMD0055, project proponents CANNOT build their own reference region, activity data (AD) or
  risk map for credit issuance. VT0007 is intended for official use by service providers contracted by Verra
  (VT0007 Sect. 2); Verra provides the projected baseline AD (VMD0055 Sect. 5.3.2.2) and delineates the
  leakage belt (VMD0055 A1.1, A1.2.2).
- `fit_logistic_risk_model` is a PROJECT-BUILT logistic risk diagnostic. It is NOT VT0007.
- `run_vt0007_benchmark_comparison` emulates, at AOI scale and 250 m, the VT0007 v1.0 benchmark
  (distance to forest edge, 30 geometric vulnerability classes, relative-frequency densities; Sect. 5.3) and the
  median-absolute-error fit and prediction tests used to decide whether an alternative model may replace the
  benchmark (Sect. 5.5). Departures from VT0007 are listed in each function and in the output notes.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata


# ---------------------------------------------------------------------------------------------------------------
# 1. Project-built logistic risk diagnostic (NOT VT0007)
# ---------------------------------------------------------------------------------------------------------------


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


def predict_logistic(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Predict risk probability with a model returned by `fit_logistic_risk_model` (NaN where X is not finite)."""
    X = np.asarray(X, dtype=float)
    out = np.full(len(X), np.nan, dtype=float)
    ok = np.all(np.isfinite(X), axis=1)
    z = (X[ok] - model["_mu"]) / model["_sigma"]
    logits = np.clip(model["_w"][0] + z @ model["_w"][1:], -30.0, 30.0)
    out[ok] = 1.0 / (1.0 + np.exp(-logits))
    return out


def fit_logistic_risk_model(
    *,
    X_t1: np.ndarray,
    X_t2: np.ndarray,
    feature_names: list[str],
    forest_t1_mask: np.ndarray,
    defor_calib: np.ndarray,
    forest_t2_mask: np.ndarray,
    defor_confirm: np.ndarray,
    l2_reg: float = 1.0,
) -> dict[str, Any]:
    """Fit an L2-regularized logistic DEFORESTATION risk model on the calibration period, test it out of sample.

    Time-varying covariates must be supplied at the start of each period: `X_t1` (start of calibration, T1) for
    fitting and `X_t2` (start of confirmation, T2) for the out-of-sample test, so no covariate postdates the
    period it predicts. Returns coefficients, risk at T1 and T2, out-of-sample ROC-AUC and top-20% capture lift.
    ROC-AUC and lift are NOT VT0007 criteria (VT0007 uses MedAE; see `run_vt0007_benchmark_comparison`).
    """
    X1 = np.asarray(X_t1, dtype=float)
    X2 = np.asarray(X_t2, dtype=float)
    f1 = np.asarray(forest_t1_mask, dtype=bool)
    f2 = np.asarray(forest_t2_mask, dtype=bool)
    y_cal = np.asarray(defor_calib, dtype=int)
    y_val = np.asarray(defor_confirm, dtype=int)

    train_idx = f1 & np.all(np.isfinite(X1), axis=1)
    val_idx = f2 & np.all(np.isfinite(X2), axis=1)
    if int(train_idx.sum()) < 20 or int(y_cal[train_idx].sum()) < 3:
        raise ValueError("Insufficient calibration-period forest/deforestation cells to fit the logistic risk diagnostic.")

    X_train = X1[train_idx]
    y_train = y_cal[train_idx].astype(float)
    mu = np.mean(X_train, axis=0)
    sd = np.std(X_train, axis=0)
    sigma = np.where(sd > 1e-8, sd, 1.0)
    Z_train = np.column_stack([np.ones(len(X_train)), (X_train - mu) / sigma])
    n = len(y_train)

    def _loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        logits = np.clip(Z_train @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        eps = 1e-12
        nll = -np.mean(y_train * np.log(p + eps) + (1.0 - y_train) * np.log(1.0 - p + eps))
        reg = 0.5 * l2_reg * float(np.sum(w[1:] ** 2)) / n
        grad = (Z_train.T @ (p - y_train)) / n
        grad[1:] += (l2_reg / n) * w[1:]
        return float(nll + reg), grad

    res = minimize(_loss_and_grad, np.zeros(Z_train.shape[1]), jac=True, method="BFGS")
    model = {"_mu": mu, "_sigma": sigma, "_w": res.x}

    risk_t1 = predict_logistic(model, X1)
    risk_t2 = predict_logistic(model, X2)

    oos_auc = compute_roc_auc(y_val[val_idx], risk_t2[val_idx])
    insample_auc = compute_roc_auc(y_cal[train_idx], risk_t1[train_idx])
    val_scores = risk_t2[val_idx]
    val_y = y_val[val_idx]
    q80 = float(np.nanpercentile(val_scores, 80.0)) if len(val_scores) else 1.0
    total_val_defor = int(np.sum(val_y == 1))
    top20_share = float(np.sum(val_y[val_scores >= q80] == 1)) / max(total_val_defor, 1)
    top20_lift = round(top20_share / 0.20, 2) if total_val_defor > 0 else 0.0

    coefs = {"intercept": round(float(res.x[0]), 4)}
    for name, c in zip(feature_names, res.x[1:]):
        coefs[name] = round(float(c), 4)

    return {
        "model_type": "project_built_l2_logistic_deforestation_risk_diagnostic_not_vt0007",
        "_model": model,
        "risk_probability_t1": risk_t1,
        "risk_probability_t2": risk_t2,
        "coefficients": coefs,
        "feature_names": list(feature_names),
        "train_forest_cells": int(train_idx.sum()),
        "train_defor_cells_calibration": int(y_cal[train_idx].sum()),
        "val_forest_cells_t2": int(val_idx.sum()),
        "val_defor_cells_confirmation": total_val_defor,
        "insample_roc_auc_calibration": insample_auc,
        "oos_roc_auc_confirmation": oos_auc,
        "oos_top20_capture_pct": round(100.0 * top20_share, 1),
        "oos_top20_capture_lift_x": top20_lift,
    }


# ---------------------------------------------------------------------------------------------------------------
# 2. AOI-scale emulation of the VT0007 v1.0 benchmark and MedAE model-selection tests
# ---------------------------------------------------------------------------------------------------------------


def vt0007_negligible_risk_threshold(dist_t1_m: np.ndarray, defor_hrp_ha: np.ndarray, resolution_m: float) -> float:
    """VT0007 Sect. 5.3.1.1: distance from forest edge (at T1) within which 99.5% of HRP deforestation occurred.

    Cumulative histogram with bin width = resolution, starting at the resolution; NRT = midpoint of the first bin
    where the cumulative share reaches 99.5%. Deforestation is weighted by deforested hectares per cell (the
    250 m adaptation of counting deforested 30 m pixels).
    """
    d = np.asarray(dist_t1_m, dtype=float)
    w = np.asarray(defor_hrp_ha, dtype=float)
    ok = np.isfinite(d) & (d >= resolution_m) & (w > 0)
    if not ok.any():
        return float(2.0 * resolution_m)
    bins = np.floor((d[ok] - resolution_m) / resolution_m).astype(int)
    tot = np.bincount(bins, weights=w[ok])
    cum = np.cumsum(tot) / tot.sum()
    k = int(np.argmax(cum >= 0.995))
    nrt = resolution_m + (k + 0.5) * resolution_m
    return float(max(nrt, 1.5 * resolution_m))


def vt0007_distance_classes(dist_m: np.ndarray, forest_mask: np.ndarray, nrt_m: float, ll_max_m: float) -> np.ndarray:
    """VT0007 Sect. 5.3.1.1 and Table 2: 30 vulnerability classes from distance to forest edge.

    Class 1: distance >= NRT. Classes 2..30: geometric series with common ratio r = (LLmax / NRT)^(1/29)
    (Eq. 1) and lower limits LL_c = NRT * r^c (Eq. 2); class 30 starts at LLmax (the map resolution).
    Non-forest / excluded cells are class 0.
    """
    d = np.asarray(dist_m, dtype=float)
    f = np.asarray(forest_mask, dtype=bool)
    r = (ll_max_m / nrt_m) ** (1.0 / 29.0)
    cls = np.zeros(d.shape, dtype=int)
    far = f & (d >= nrt_m)
    near = f & (d < nrt_m) & np.isfinite(d)
    cls[far] = 1
    steps = np.ceil(np.log(np.maximum(d[near], 1e-9) / nrt_m) / math.log(r) - 1e-9).astype(int)
    cls[near] = np.clip(1 + steps, 2, 30)
    return cls


def vt0007_score_class_edges(score: np.ndarray, forest_mask: np.ndarray) -> np.ndarray:
    """Equal-frequency edges (29 interior cut points) of a continuous risk score over forest cells at fitting.

    VT0007 Sect. 5.4.1 allows "any classification scheme ... as long as it scales vulnerability from 1 to 30";
    equal-frequency classes are used here (a departure from the recommended geometric scheme, chosen because the
    logistic probabilities occupy a narrow part of [0, 1]).
    """
    s = np.asarray(score, dtype=float)[np.asarray(forest_mask, dtype=bool)]
    s = s[np.isfinite(s)]
    return np.quantile(s, np.linspace(0.0, 1.0, 31)[1:-1])


def vt0007_score_classes(score: np.ndarray, forest_mask: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Classes 1..30 from a continuous risk score and fitting-stage edges (30 = highest risk); 0 for non-forest."""
    s = np.asarray(score, dtype=float)
    f = np.asarray(forest_mask, dtype=bool) & np.isfinite(s)
    cls = np.zeros(s.shape, dtype=int)
    cls[f] = 1 + np.searchsorted(edges, s[f], side="right")
    return np.clip(cls, 0, 30)


def vt0007_relative_frequency(classes: np.ndarray, defor_ha: np.ndarray, forest_ha: np.ndarray) -> dict[int, float]:
    """VT0007 Sect. 5.3.1.3: relative frequency of deforestation per modeling region (here: per class, one admin unit).

    250 m adaptation: relative frequency = deforested ha / forest ha among cells of the class (the share of 30 m
    forest pixels deforested). The AOI is treated as a single administrative division.
    """
    c = np.asarray(classes, dtype=int)
    dh = np.asarray(defor_ha, dtype=float)
    fh = np.asarray(forest_ha, dtype=float)
    out: dict[int, float] = {}
    for k in range(1, 31):
        m = c == k
        fsum = float(fh[m].sum())
        out[k] = float(dh[m].sum()) / fsum if fsum > 0 else 0.0
    return out


def vt0007_density(classes: np.ndarray, rf_table: dict[int, float], forest_ha: np.ndarray) -> np.ndarray:
    """VT0007 Sect. 5.3.1.4 / 5.3.2.2: density (ha per cell) = relative frequency x forest area of the cell."""
    c = np.asarray(classes, dtype=int)
    rf = np.array([0.0] + [rf_table.get(k, 0.0) for k in range(1, 31)])
    return rf[c] * np.asarray(forest_ha, dtype=float)


def vt0007_quantity_adjust(density: np.ndarray, max_density: np.ndarray, expected_total: float, max_iter: int = 200) -> tuple[np.ndarray, float]:
    """VT0007 Sect. 5.3.2.3 Eqs. 3-4: AR = ED / MD, cap each cell at its maximum density, iterate until AR <= 1.00001."""
    dens = np.asarray(density, dtype=float).copy()
    cap = np.asarray(max_density, dtype=float)
    first_ar = float("nan")
    if expected_total <= 0 or dens.sum() <= 0:
        return np.zeros_like(dens), first_ar
    for i in range(max_iter):
        md = float(dens.sum())
        ar = expected_total / md
        if i == 0:
            first_ar = ar
        dens = np.minimum(dens * ar, cap)
        if abs(float(dens.sum()) - expected_total) / expected_total < 1e-5:
            break
    return dens, first_ar


def median_absolute_error_by_block(pred_ha: np.ndarray, obs_ha: np.ndarray, block_id: np.ndarray) -> float:
    """VT0007 Sect. 5.5.1: MedAE = median over coarse-grid blocks of |observed - predicted| deforestation (ha)."""
    b = np.asarray(block_id)
    ok = b >= 0
    ids = np.unique(b[ok])
    if len(ids) == 0:
        return float("nan")
    pred = np.bincount(np.searchsorted(ids, b[ok]), weights=np.asarray(pred_ha, dtype=float)[ok], minlength=len(ids))
    obs = np.bincount(np.searchsorted(ids, b[ok]), weights=np.asarray(obs_ha, dtype=float)[ok], minlength=len(ids))
    return float(np.median(np.abs(obs - pred)))


def run_vt0007_benchmark_comparison(
    *,
    dist_t1_m: np.ndarray,
    dist_t2_m: np.ndarray,
    forest_t1_ha: np.ndarray,
    forest_t2_ha: np.ndarray,
    forest_t1_mask: np.ndarray,
    forest_t2_mask: np.ndarray,
    defor_calib_ha: np.ndarray,
    defor_confirm_ha: np.ndarray,
    alt_score_t1: np.ndarray,
    alt_score_t2: np.ndarray,
    block_id: np.ndarray,
    resolution_m: float,
) -> dict[str, Any]:
    """Testing stage of VT0007 v1.0 (Sect. 5.3 benchmark, 5.4 alternative, 5.5 fit and prediction MedAE tests).

    An alternative model qualifies only if its MedAE is lower than the benchmark's for BOTH tests (Sect. 5.5.3).
    VT0007 also requires at least two alternative models (Sect. 5.4); only one is tested here.
    """
    defor_hrp = np.asarray(defor_calib_ha, dtype=float) + np.asarray(defor_confirm_ha, dtype=float)
    nrt = vt0007_negligible_risk_threshold(dist_t1_m, defor_hrp, resolution_m)

    def _test(cls_t1: np.ndarray, cls_t2: np.ndarray) -> dict[str, Any]:
        rf = vt0007_relative_frequency(cls_t1, defor_calib_ha, forest_t1_ha)
        fit_density = vt0007_density(cls_t1, rf, forest_t1_ha)
        pred_raw = vt0007_density(cls_t2, rf, forest_t2_ha)
        pred_adj, ar = vt0007_quantity_adjust(pred_raw, forest_t2_ha, float(np.sum(defor_confirm_ha)))
        return {
            "fit_medae_ha": round(median_absolute_error_by_block(fit_density, defor_calib_ha, block_id), 2),
            "prediction_medae_ha": round(median_absolute_error_by_block(pred_adj, defor_confirm_ha, block_id), 2),
            "prediction_adjustment_ratio": round(ar, 4) if np.isfinite(ar) else None,
        }

    bench = _test(
        vt0007_distance_classes(dist_t1_m, forest_t1_mask, nrt, resolution_m),
        vt0007_distance_classes(dist_t2_m, forest_t2_mask, nrt, resolution_m),
    )
    edges = vt0007_score_class_edges(alt_score_t1, forest_t1_mask)
    alt = _test(
        vt0007_score_classes(alt_score_t1, forest_t1_mask, edges),
        vt0007_score_classes(alt_score_t2, forest_t2_mask, edges),
    )
    qualifies = (alt["fit_medae_ha"] < bench["fit_medae_ha"]) and (alt["prediction_medae_ha"] < bench["prediction_medae_ha"])
    n_blocks = int(len(np.unique(np.asarray(block_id)[np.asarray(block_id) >= 0])))
    return {
        "method": "AOI-scale emulation of VT0007 v1.0 testing stage (not the official Verra tool)",
        "negligible_risk_threshold_m": round(nrt, 1),
        "class_ll_max_m": resolution_m,
        "coarse_grid_blocks": n_blocks,
        "benchmark_distance_to_edge": bench,
        "alternative_logistic": alt,
        "alternative_qualifies_both_tests": bool(qualifies),
        "selected_model": "alternative_logistic" if qualifies else "benchmark_distance_to_edge",
        "_alt_class_edges": edges,
        "departures_from_vt0007": [
            "250 m lattice cells with deforested-hectare fractions instead of 30 m binary pixels",
            "AOI box treated as the jurisdiction and as a single administrative division",
            "coarse validation grid of square blocks much smaller than the VT0007 default (median REDD project size, else 100,000 ha), because the AOI is smaller than one default block",
            "forest / non-forest from JRC TMF classes 1-2 vs other, not a Verra forest cover benchmark map (FCBM)",
            "one alternative model tested; VT0007 Sect. 5.4 requires at least two",
            "alternative model classified into 30 equal-frequency classes (allowed by Sect. 5.4.1; geometric scheme is the recommendation)",
        ],
    }


def vt0007_application_allocation(
    *,
    selected_model: str,
    nrt_m: float,
    resolution_m: float,
    dist_t1_m: np.ndarray,
    dist_t3_m: np.ndarray,
    forest_t1_mask: np.ndarray,
    forest_t3_mask: np.ndarray,
    forest_t1_ha: np.ndarray,
    forest_t3_ha: np.ndarray,
    defor_hrp_ha: np.ndarray,
    alt_score_t1: np.ndarray,
    alt_score_t3: np.ndarray,
    alt_edges: np.ndarray,
    annual_ad_ha_yr: float,
    bvp_years: int,
) -> dict[str, Any]:
    """Application stage (VT0007 Sect. 5.3.1.3 with the full HRP, 5.3.2 with distance at T3, 5.3.2.3 steps a-f).

    Relative frequencies come from the full HRP; the prediction uses forest and edge distance at T3 (start of the
    BVP); expected deforestation = annual AD x BVP years; result is converted back to ha/cell/yr.
    """
    if selected_model == "alternative_logistic":
        cls_t1 = vt0007_score_classes(alt_score_t1, forest_t1_mask, alt_edges)
        cls_t3 = vt0007_score_classes(alt_score_t3, forest_t3_mask, alt_edges)
    else:
        cls_t1 = vt0007_distance_classes(dist_t1_m, forest_t1_mask, nrt_m, resolution_m)
        cls_t3 = vt0007_distance_classes(dist_t3_m, forest_t3_mask, nrt_m, resolution_m)
    rf = vt0007_relative_frequency(cls_t1, defor_hrp_ha, forest_t1_ha)
    pred = vt0007_density(cls_t3, rf, forest_t3_ha)
    expected = float(annual_ad_ha_yr) * float(bvp_years)
    adj, ar = vt0007_quantity_adjust(pred, forest_t3_ha, expected)
    annual = adj / float(bvp_years)
    return {
        "allocated_ad_ha_yr": annual,
        "classes_t3": cls_t3,
        "adjustment_ratio": round(ar, 4) if np.isfinite(ar) else None,
        "allocation_conservation_err_ha": round(abs(float(annual.sum()) - float(annual_ad_ha_yr)), 6),
        "total_forest_t3_ha": round(float(np.asarray(forest_t3_ha, dtype=float)[np.asarray(forest_t3_mask, dtype=bool)].sum()), 2),
    }


# ---------------------------------------------------------------------------------------------------------------
# 3. VMD0055 leakage belt (Appendix 1, A1.2.2; identical wording in v1.1 and v1.2)
# ---------------------------------------------------------------------------------------------------------------


def delineate_vmd0055_leakage_belt(
    *,
    dist_to_pa_m: np.ndarray,
    forest_ha: np.ndarray,
    pa_area_ha: float,
    max_width_m: float = 10_000.0,
    min_width_m: float = 2_000.0,
    buffer_truncated: bool = False,
) -> dict[str, Any]:
    """Emulate VMD0055 A1.2.2: forest within a 10 km buffer around the UDef PA; where that forest area exceeds the
    UDef PA extent, reduce the width until belt forest area equals the PA extent; never below 2 km.

    `dist_to_pa_m` is the distance of each lattice cell centre to the PA boundary (0 inside the PA, excluded).
    Verra delineates the real belt (A1.1); national-boundary and identified-exclusion masks are not applied here.
    """
    d = np.asarray(dist_to_pa_m, dtype=float)
    fh = np.asarray(forest_ha, dtype=float)
    ring = (d > 0) & (d <= max_width_m) & np.isfinite(d)
    forest_10km = float(fh[ring].sum())
    if forest_10km <= pa_area_ha:
        width = max_width_m
        rule = "forest within 10 km does not exceed the PA extent: full 10 km width kept"
    else:
        order = np.argsort(d[ring])
        cum = np.cumsum(fh[ring][order])
        k = int(np.searchsorted(cum, pa_area_ha, side="left"))
        width = float(d[ring][order][min(k, len(order) - 1)])
        rule = "width reduced until belt forest area equals the PA extent"
        if width < min_width_m:
            width = min_width_m
            rule = "reduction stopped at the 2 km minimum width"
    in_belt = (d > 0) & (d <= width)
    return {
        "belt_width_m": round(width, 0),
        "belt_forest_ha": round(float(fh[in_belt].sum()), 1),
        "forest_within_10km_ha": round(forest_10km, 1),
        "pa_extent_ha": round(pa_area_ha, 1),
        "rule_applied": rule,
        "buffer_truncated_by_aoi_data_extent": bool(buffer_truncated),
        "_in_belt_mask": in_belt,
    }


# ---------------------------------------------------------------------------------------------------------------
# 4. Baseline and nesting arithmetic (deforestation-only headline)
# ---------------------------------------------------------------------------------------------------------------


def vmd0055_v12_annualized_schedule(
    *,
    ad_ha_yr: float,
    ef_tco2e_ha: float,
    belowground_share: float,
    soc_wp_tco2e_ha: float = 0.0,
    years: int = 10,
    buffer_pct: float = 20.0,
    leakage_pct: float = 15.0,
) -> dict[str, Any]:
    """Annual baseline emissions in the shape of VMD0055 v1.2 Eq. (18), for a constant allocated AD.

    v1.2 Sect. 5.4.1.3 Step 6: the aboveground and litter stock change is emitted in the year of deforestation;
    belowground biomass and dead wood at 1/10 of the change per year; soil organic carbon and wood products at
    1/20 per year. Here the EF (a living-biomass stock difference) is split into an aboveground part,
    `ef x (1 - belowground_share)`, and a belowground part, `ef x belowground_share`; `soc_wp_tco2e_ha` is 0 when
    the EF covers living biomass only.

    Interpretation, stated in the output: each deforested hectare emits its belowground change in ten equal
    shares (years t-9..t) and its SOC/WP change in twenty (t-19..t). Eq. (18) prints the bounds as t-10..t and
    t-20..t, which would emit 11/10 and 21/20 of the change. Only deforestation from project year 1 is counted.

    Not modelled: the uncertainty discount DF_WC (Eqs. 12-14; carbon-stock uncertainty is not quantified here),
    project-scenario emissions (100% effectiveness assumed, so Eqs. 51-53 give zero), and leakage-belt
    emissions (Eqs. 19, 54). Buffer and leakage percentages are the same illustrative values as the per-year screen.
    """
    ab = ef_tco2e_ha * (1.0 - belowground_share)
    bb = ef_tco2e_ha * belowground_share
    per_year_screen = ad_ha_yr * ef_tco2e_ha
    rows = []
    for t in range(1, years + 1):
        n_bb = min(t, 10)
        n_soc = min(t, 20)
        be = ad_ha_yr * ab + n_bb * ad_ha_yr * bb / 10.0 + n_soc * ad_ha_yr * soc_wp_tco2e_ha / 20.0
        rows.append({
            "year": t,
            "baseline_tco2e": round(be, 1),
            "share_of_per_year_screen_pct": round(100.0 * be / per_year_screen, 1) if per_year_screen else None,
            "net_after_buffer_and_leakage_tco2e": round(be * (1 - buffer_pct / 100.0) * (1 - leakage_pct / 100.0), 1),
        })
    cum_v12 = sum(r["baseline_tco2e"] for r in rows)
    return {
        "equation": "VMD0055 v1.2 Eq. (18), UDef PA only, constant allocated AD",
        "ad_ha_yr": round(ad_ha_yr, 2),
        "ef_tco2e_ha": ef_tco2e_ha,
        "aboveground_litter_tco2e_ha": round(ab, 1),
        "belowground_deadwood_tco2e_ha": round(bb, 1),
        "soc_wood_products_tco2e_ha": soc_wp_tco2e_ha,
        "belowground_share": belowground_share,
        "years": rows,
        "cumulative_v12_tco2e": round(cum_v12, 1),
        "cumulative_per_year_screen_tco2e": round(per_year_screen * years, 1),
        "cumulative_share_pct": round(100.0 * cum_v12 / (per_year_screen * years), 1) if per_year_screen else None,
        "interpretation": (
            "Belowground change emitted in 10 equal shares (t-9..t), SOC/WP in 20 (t-19..t); Eq. (18) prints t-10..t and "
            "t-20..t. Only post-start deforestation counted. Not modelled: DF_WC uncertainty discount, project-scenario "
            "emissions (100% effectiveness), leakage-belt emissions."
        ),
    }


def compute_jnr_nesting_reconciliation(
    *,
    parcel_records: list[dict[str, Any]],
    aoi_defor_ad_ha_yr: float,
    aoi_degradation_diag_ad_ha_yr: float = 0.0,
    ef_tco2e_ha: float = 550.0,
    degradation_ef_tco2e_ha: float = 110.0,
    buffer_pct: float = 20.0,
    leakage_pct: float = 15.0,
    jurisdictional_contribution_pct: float = 20.0,
    ef_basis: str = "illustrative_placeholder",
    ef_source_status: str | None = None,
    degradation_ef_basis: str | None = None,
    ef_belowground_share: float | None = None,
    ef_belowground_share_source: str | None = None,
) -> dict[str, Any]:
    """Screening baseline for VM0048 v1.0 + VMD0055: AVOIDED UNPLANNED DEFORESTATION ONLY.

    VM0048 v1.0 provides only the unplanned-deforestation module (VMD0055); degradation and planned
    deforestation modules are under development (verra.org/methodologies/vm0048/, read 2026-12-19). Degradation
    is therefore reported as an out-of-scope diagnostic and never enters the headline.

    `ef_basis` says where the deforestation EF comes from: "illustrative_placeholder" (no primary source, e.g. 550)
    or a sourced basis set in the config, such as "ekjer_ermr1_program_average" (East Kalimantan) or
    "jambi_erpd_stock_difference_aoi_weighted" (Jambi). `degradation_ef_basis` defaults to `ef_basis`. Either way
    VMD0055 requires stratum-specific stocks for the project area, so the result stays a screening proxy.
    """
    PH = "illustrative_placeholder"
    degradation_ef_basis = degradation_ef_basis or ef_basis
    if ef_source_status is None:
        ef_source_status = "PLACEHOLDER: no primary source in this playbook." if ef_basis == PH else f"Sourced: {ef_basis}."
    if ef_basis == PH and degradation_ef_basis == PH:
        ef_sentence = (
            f"The {ef_tco2e_ha:g} and {degradation_ef_tco2e_ha:g} tCO2e/ha emission factors are illustrative placeholders "
            "without a primary source"
        )
    else:
        def _desc(v: float, basis: str, what: str) -> str:
            return (f"the {what} EF ({v:g} tCO2e/ha) is an illustrative placeholder" if basis == PH
                    else f"the {what} EF ({v:g} tCO2e/ha) is sourced ({basis}; see ef_source_status), not a project-area stratum stock")
        ef_sentence = (_desc(ef_tco2e_ha, ef_basis, "deforestation") + "; "
                       + _desc(degradation_ef_tco2e_ha, degradation_ef_basis, "degradation diagnostic"))
        ef_sentence = ef_sentence[0].upper() + ef_sentence[1:]
    sum_alloc_ad = sum(float(r["allocated_defor_ad_ha_yr"]) for r in parcel_records)
    sum_naive_ad = sum(float(r["naive_uniform_ad_ha_yr"]) for r in parcel_records)

    v12 = None
    if ef_belowground_share is not None:
        v12 = vmd0055_v12_annualized_schedule(
            ad_ha_yr=sum_alloc_ad, ef_tco2e_ha=ef_tco2e_ha, belowground_share=float(ef_belowground_share),
            buffer_pct=buffer_pct, leakage_pct=leakage_pct,
        )
        v12["belowground_share_source"] = ef_belowground_share_source
    aoi_aud_tco2e_yr = aoi_defor_ad_ha_yr * ef_tco2e_ha
    gross_nested_aud = sum_alloc_ad * ef_tco2e_ha
    net_after_buffer_leakage = gross_nested_aud * (1.0 - buffer_pct / 100.0) * (1.0 - leakage_pct / 100.0)
    contrib = net_after_buffer_leakage * (jurisdictional_contribution_pct / 100.0)
    retained = net_after_buffer_leakage - contrib

    return {
        "compliance_level": "screening_proxy",
        "scope": "VM0048_v1.0_VMD0055_avoided_unplanned_deforestation_only",
        "nesting_route": "stand_alone_VM0048_project_with_Verra_allocated_AD (no VCS-registered JNR program found for this province as of 2026-12-19; registry not queried)",
        "proponent_governance_model": "pbph_holder_seller_Permenhut_6_2026_Pasal_6_province_RBP_is_a_modelling_choice",
        "aoi_defor_ad_ha_yr": round(aoi_defor_ad_ha_yr, 2),
        "aoi_aud_baseline_tco2e_yr": round(aoi_aud_tco2e_yr, 1),
        "sum_nested_parcels_allocated_ad_ha_yr": round(sum_alloc_ad, 2),
        "sum_nested_parcels_naive_ad_ha_yr": round(sum_naive_ad, 2),
        "nested_share_of_aoi_ad_pct": round(100.0 * sum_alloc_ad / max(aoi_defor_ad_ha_yr, 1e-6), 2),
        "within_aoi_ad_total": sum_alloc_ad <= aoi_defor_ad_ha_yr + 1e-6,
        "defor_ef_tco2e_ha": ef_tco2e_ha,
        "ef_basis": ef_basis,
        "degradation_ef_basis": degradation_ef_basis,
        "ef_source_status": ef_source_status,
        "vmd0055_version_emulated": (
            "Headline: per-year screening rate (annual AD x EF). v1.2 (active 2026-12-09) replaced cumulative with annualized "
            "accounting; vmd0055_v1_2_annualized_schedule re-casts the nested baseline in the shape of v1.2 Eq. (18) "
            "(aboveground change in the year of loss, belowground over 10 years, SOC/WP over 20), without the DF_WC uncertainty "
            "discount, project-scenario or leakage-belt terms. v1.1 stays active with mandatory Corrections and Clarifications "
            "of 2026-05-13 (verra.org VMD0055 page and v1.2 PDF, read 2026-12-20). Leakage rules match v1.2: DLF 100% where "
            "agents do not join mitigation (Sect. 5.4.4.1), 5-year BVP (5.1.4.2), 10 km belt reduced to >= 2 km (A1.2.2)."
        ),
        **({"vmd0055_v1_2_annualized_schedule": v12} if v12 else {}),
        "gross_nested_aud_tco2e_yr": round(gross_nested_aud, 1),
        "assumed_project_effectiveness_pct": 100.0,
        "net_screening_after_buffer_and_leakage_tco2e_yr": round(net_after_buffer_leakage, 1),
        "illustrative_buffer_pct": buffer_pct,
        "illustrative_leakage_assumption_pct": leakage_pct,
        "illustrative_jurisdictional_contribution_pct": jurisdictional_contribution_pct,
        "jurisdictional_and_community_contribution_tco2e_yr": round(contrib, 1),
        "proponent_retained_screening_tco2e_yr": round(retained, 1),
        "out_of_scope_degradation_diagnostic": {
            "status": "NOT creditable under VM0048 v1.0 (degradation module under development); diagnostic only",
            "aoi_degradation_ad_ha_yr": round(aoi_degradation_diag_ad_ha_yr, 2),
            "degradation_ef_tco2e_ha": degradation_ef_tco2e_ha,
            "aoi_degradation_tco2e_yr_not_credited": round(aoi_degradation_diag_ad_ha_yr * degradation_ef_tco2e_ha, 1),
        },
        "note": (
            "NOTE (screening_proxy): Headline is avoided unplanned DEFORESTATION only (VM0048 v1.0 + VMD0055); degradation is "
            "reported separately and is not creditable under VM0048 v1.0. AD comes from pixel-counted JRC TMF, not Verra's "
            f"sample-based jurisdictional AD. {ef_sentence}; VMD0055 requires stratum-specific stocks. The headline is a "
            "per-year rate; a v1.2 Eq. (18)-shaped annual schedule is reported alongside it, and neither is checked against the "
            "v1.1 2026-05-13 Corrections and Clarifications. VMD0055 has no 15% default leakage rate (unmitigated "
            "displacement factor = 100%); the buffer, leakage and contribution percentages are illustrative; net_screening_* "
            "assumes 100% effectiveness. Indonesian requirements (Perpres 110/2025; Permenhut No. 6 Tahun 2026, promulgated "
            "2026-04-13 per BPK): units and trades recorded in SRUK and the action in SRN PPI (Pasal 59, 65, 87), project "
            "document lodged with Kemenhut, and Forestry Minister approval before an international standard issues units "
            "(Permenhut Pasal 20-24). PBPH holders are eligible sellers (Pasal 6, 9); governors may also trade nested "
            "jurisdictional carbon (Pasal 30-32), so the province-receives-RBP split here is a modelling choice. Verra's "
            "agreement with Indonesia (2025-10-02) requires SRN PPI registration to be finalised before VCS registration "
            "completes; neither regulation mentions it."
        ),
    }


def evaluate_jnr_vm0048_stress_tests(
    *,
    model_stats: dict[str, Any],
    benchmark: dict[str, Any],
    parcel_records: list[dict[str, Any]],
    nesting_summary: dict[str, Any],
    podes_summary: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build the 6 Adversarial Twin-Track Red-Team Stress-Tests (`ST-07-*`) for VM0048 + VMD0055."""
    st_cfg = cfg.get("stress_test", {})
    max_inf_pct = float(st_cfg.get("max_baseline_inflation_pct", 25.0))

    checks: list[dict[str, Any]] = []
    flags: list[str] = []

    # 1. Mandatory Methodological Honesty Gate: Verra-produced AD and allocated risk map required
    checks.append(
        {
            "check_id": "ST-07-OFFICIAL-VT0007-DATA-REQUIRED",
            "attack_vector": "Submitting a project-built deforestation risk model or AOI-scale VT0007 emulation instead of Verra's jurisdictional AD and VMD0055-compliant allocated deforestation risk map",
            "status": "FAIL",
            "observed_value": {
                "risk_model_source": "project_built_logistic_diagnostic_plus_aoi_scale_vt0007_benchmark_emulation",
                "official_verra_allocated_risk_map_ingested": False,
            },
            "threshold": {"official_verra_allocated_risk_map_required": True},
            "interpretation": (
                "Under VM0048 v1.0 with VMD0055 (v1.1 or v1.2), Verra provides the projected baseline AD and the allocated risk map; "
                "VT0007 is for use by service providers acting for Verra. Nothing in this module may be submitted for issuance; "
                "it is a screening_proxy until Verra's allocation for the jurisdiction is ingested."
            ),
        }
    )
    flags.append(
        "[ST-07-OFFICIAL-VT0007-DATA-REQUIRED] Obtain Verra's jurisdictional AD and VMD0055-compliant allocated deforestation risk map before VM0048 validation."
    )

    # 2. Project-built model vs VT0007 benchmark (MedAE fit and prediction tests)
    b = benchmark["benchmark_distance_to_edge"]
    a = benchmark["alternative_logistic"]
    qualifies = bool(benchmark["alternative_qualifies_both_tests"])
    checks.append(
        {
            "check_id": "ST-07-RISK-MODEL-VS-VT0007-BENCHMARK",
            "attack_vector": "Claiming a project-built risk model is better than the VT0007 distance-to-edge benchmark without the VT0007 Sect. 5.5 median-absolute-error fit and prediction tests",
            "status": "PASS" if qualifies else "WARN",
            "observed_value": {
                "benchmark_fit_medae_ha": b["fit_medae_ha"],
                "benchmark_prediction_medae_ha": b["prediction_medae_ha"],
                "logistic_fit_medae_ha": a["fit_medae_ha"],
                "logistic_prediction_medae_ha": a["prediction_medae_ha"],
                "selected_model": benchmark["selected_model"],
                "coarse_grid_blocks": benchmark["coarse_grid_blocks"],
                "supplementary_oos_roc_auc_confirmation": model_stats.get("oos_roc_auc_confirmation"),
                "supplementary_oos_top20_capture_lift_x": model_stats.get("oos_top20_capture_lift_x"),
            },
            "threshold": {"alternative_must_beat_benchmark_medae_on_both_tests": True},
            "interpretation": (
                f"AOI-scale VT0007 emulation over {benchmark['coarse_grid_blocks']} coarse blocks: benchmark MedAE fit "
                f"{b['fit_medae_ha']:.2f} ha / prediction {b['prediction_medae_ha']:.2f} ha vs logistic diagnostic "
                f"{a['fit_medae_ha']:.2f} / {a['prediction_medae_ha']:.2f} ha. "
                + ("The logistic model beats the benchmark on both tests and would qualify as an alternative. "
                   if qualifies else "The logistic model does not beat the benchmark on both tests, so the distance-to-edge benchmark is used. ")
                + f"Supplementary (not a VT0007 criterion): out-of-sample ROC-AUC {float(model_stats.get('oos_roc_auc_confirmation') or float('nan')):.3f}, "
                f"top-20% capture lift {float(model_stats.get('oos_top20_capture_lift_x') or 0.0):.2f}x."
            ),
        }
    )

    # 3. Baseline Inflation Gap (uniform reference-region rate vs risk-weighted allocation)
    inflated = [
        {"parcel_id": r["parcel_id"], "inflation_pct": r["naive_vs_allocated_inflation_pct"]}
        for r in parcel_records
        if r.get("naive_vs_allocated_inflation_pct") is not None and float(r["naive_vs_allocated_inflation_pct"]) > max_inf_pct
    ]
    st3_status = "FAIL" if inflated else "PASS"
    checks.append(
        {
            "check_id": "ST-07-BASELINE-INFLATION-GAP",
            "attack_vector": "Comparing legacy uniform reference-region baselines against risk-weighted allocation to detect over-crediting on remote low-risk interior forest",
            "status": st3_status,
            "observed_value": {
                "parcels_inflated_above_threshold": inflated,
                "max_parcel_inflation_pct": max((x["inflation_pct"] for x in inflated), default=0.0),
            },
            "threshold": {"max_baseline_inflation_pct": max_inf_pct},
            "interpretation": (
                f"{len(inflated)} synthetic stratum/strata ({', '.join(x['parcel_id'] for x in inflated) or 'none'}) would get "
                f">{max_inf_pct:.0f}% more baseline deforestation under a uniform landscape rate than under the risk-weighted "
                f"allocation ({benchmark['selected_model']})."
            ),
        }
    )
    if st3_status != "PASS":
        flags.append(
            f"[ST-07-BASELINE-INFLATION-GAP] Reject uniform project baselines on low-risk strata ({', '.join(x['parcel_id'] for x in inflated)}); use Verra's allocated risk map."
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
            "observed_value": {"parcels_in_hpt_hp_hpk_apl": planned_risk_parcels},
            "threshold": {"require_unplanned_evidence_when_production_or_apl_ge_30pct": True},
            "interpretation": (
                f"{len(planned_risk_parcels)} of {len(parcel_records)} synthetic strata ({', '.join(planned_risk_parcels) or 'none'}) "
                "sit predominantly inside Production Forest (HPT/HP) or conversion zones (HPK/APL) where licensed clearing may be "
                "PLANNED deforestation, which VMD0055 does not cover. VVB must inspect active PBPH/HGU/IUP registries."
            ),
        }
    )
    if st4_status != "PASS":
        flags.append(
            f"[ST-07-PLANNED-VS-UNPLANNED-ELIGIBILITY] Verify absence of active legal logging/clearing permits (PBPH/HGU/IUP) on {', '.join(planned_risk_parcels)} before claiming unplanned REDD+."
        )

    # 5. Indonesian authorisation gate (Perpres 110/2025 SRUK + SRN PPI; Permenhut 6/2026; Verra-Indonesia MRA)
    checks.append(
        {
            "check_id": "ST-07-JNR-NESTING-AND-SRN-PPI-GATE",
            "attack_vector": "Issuing VCUs without SRUK recording, SRN PPI action recording and Forestry Minister approval (Perpres 110/2025; Permenhut 6/2026 Pasal 20-24), ignoring the Verra-Indonesia MRA, or assuming a VCS JNR program exists for the province",
            "status": "FAIL",
            "observed_value": {
                "within_aoi_ad_total": nesting_summary["within_aoi_ad_total"],
                "nested_share_of_aoi_ad_pct": nesting_summary["nested_share_of_aoi_ad_pct"],
                "nesting_route": nesting_summary["nesting_route"],
                "sruk_recording_and_kemenhut_approval_obtained": False,
                "srn_ppi_registration_finalised": False,
                "pbph_holder_eligible_seller_permenhut_6_2026_pasal_6": True,
                "hpt_named_in_permenhut_6_2026_pasal_9": False,
                "vcs_registered_jnr_program_for_province_found": False,
            },
            "threshold": {"sruk_sector_approval_and_srn_ppi_required": True},
            "interpretation": (
                "Perpres 110/2025: units and trades are recorded in SRUK (Pasal 59, 65(7)) and the action in SRN PPI (Pasal 87), two "
                "systems required only to be interoperable; the project document is lodged with Kemenhut for recording, and the "
                "Forestry Minister approves before an international standard issues units (Pasal 65(2), 65(6); Permenhut 6/2026 "
                "Pasal 20-24, approval valid 6 months). Permenhut 6/2026 (promulgated 2026-04-13 per BPK) revoked PermenLHK 7/2023 "
                "only; PBPH holders are eligible sellers on HP, HPK and the protection-forest utilisation block (Pasal 6, 9; HPT is "
                "not named), and governors may trade nested jurisdictional carbon (Pasal 30-32). Verra's agreement with Indonesia "
                "(2025-10-02) lets VCS and SRN PPI registration run in parallel but requires SRN PPI to be finalised before VCS "
                "registration completes. The World Bank FCPF / BioCF-ISFL programs are not VCS JNR "
                "programs; VCS JNR Scenario 2 applies only if the province registers one (none found)."
            ),
        }
    )
    flags.append(
        "[ST-07-JNR-NESTING-AND-SRN-PPI-GATE] Record units in SRUK and the action in SRN PPI, lodge the project document with Kemenhut and obtain Forestry Minister approval before issuance (Perpres 110/2025; Permenhut 6/2026 Pasal 20-24), finalise SRN PPI before VCS registration completes (Verra-Indonesia agreement, 2025-10-02), confirm the land function is listed in Permenhut Pasal 9 (HPT is not named), and reconcile with the FCPF/ISFL program."
    )

    # 6. VMD0055 Leakage Belt & BPS PODES 2024 Community Safeguards
    p_vill = int(podes_summary.get("core_villages_matched", 0))
    p_fire = int(podes_summary.get("villages_with_karhutla_2023_24", 0))
    p_sf = int(podes_summary.get("villages_with_social_forestry", 0))
    p_tkd = int(podes_summary.get("villages_with_tanah_kas_or_ulayat", 0))
    belts = [
        {"parcel_id": r["parcel_id"], "belt_width_m": r.get("leakage_belt_width_m"), "truncated": r.get("leakage_belt_truncated_by_aoi")}
        for r in parcel_records
    ]
    st6_status = "WARN" if p_vill > 0 else "FAIL"
    checks.append(
        {
            "check_id": "ST-07-LEAKAGE-BELT-AND-PODES-SAFEGUARDS",
            "attack_vector": "Displacing smallholder agriculture or timber extraction into the VMD0055 leakage belt (10 km, reduced to match PA extent, 2 km minimum; unmitigated displacement factor 100%) without village FPIC",
            "status": st6_status,
            "observed_value": {
                "core_podes_villages_matched": p_vill,
                "villages_with_social_forestry": p_sf,
                "villages_with_tanah_kas_or_ulayat": p_tkd,
                "villages_with_karhutla_2023_24": p_fire,
                "emulated_leakage_belts": belts,
                "illustrative_leakage_assumption_pct": nesting_summary["illustrative_leakage_assumption_pct"],
            },
            "threshold": {"require_fpic_and_leakage_mitigation_plan": True},
            "interpretation": (
                f"Across {p_vill} matched AOI villages (BPS PODES 2024), {p_sf} hold Social Forestry, {p_tkd} report "
                f"Tanah Kas Desa / ulayat, and {p_fire} experienced 2023-24 karhutla. Emulated VMD0055 A1.2.2 belt widths per synthetic "
                f"stratum: {', '.join(str(x['parcel_id']) + ' ' + str(int(x['belt_width_m'] or 0)) + ' m' for x in belts)}. Verra delineates "
                "the real belt. Requires participatory benefit-sharing and leakage monitoring."
            ),
        }
    )
    flags.append(
        "[ST-07-LEAKAGE-BELT-AND-PODES-SAFEGUARDS] Align village FPIC & benefit-sharing with the jurisdictional benefit-sharing plan and monitor the Verra-delineated VMD0055 leakage belt."
    )

    return checks, flags
