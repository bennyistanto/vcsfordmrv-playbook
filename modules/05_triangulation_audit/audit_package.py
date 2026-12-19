"""Module 05 Audit Synthesis: Integrated Uncertainty Budget, VVB Risk-Based Sampling, Provenance & Stress-Tests.

NOTE (Verra VCS v5 / VM0047 / VMD0054 / NPRT Honesty):
- Module 05 inherits the **most conservative** compliance level across Modules 01-04
  (capped at ``forensic_signal`` whenever any upstream module is missing or carries proxy/forensic status).
- The VM0047 statistical uncertainty deduction follows **VM0047 v1.1 Section 8.5.1, Eq. (28)**:
  UNC_t comes from field-plot carbon stock sampling error only; project area uncertainty and
  performance-benchmark uncertainty are zero by that section. Module 02 reports UNC_t as not
  computable when no field plots exist, and this module passes that through rather than building a
  deduction from Olofsson area error or Stocking Index noise (those stay as labelled diagnostics).
  It is kept separate from **AFOLU NPRT** permanence buffer withholding and **VMD0054** leakage.
- Hypothetical rows in the uncertainty table are tagged ``hypothetical_sensitivity_only``, apply
  Eq. (28) to stated illustrative field-inventory inputs, and NEVER represent project compliance.
"""

from __future__ import annotations

import importlib.util
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from shapely.geometry import Point

from vcsdmrv.catalog import DataCatalog, compute_sha256, verify_manifest

COMPLIANCE_RANK = {
    "forensic_signal": 0,
    "screening_proxy": 1,
    "audit_ready": 2,
}
RANK_TO_COMPLIANCE = {v: k for k, v in COMPLIANCE_RANK.items()}

EXPECTED_UPSTREAM_MODULES = (
    "01_boundaries_eligibility",
    "02_eo_biophysical",
    "03_climate_risk",
    "04_socioeconomic_safeguards",
)


def _load_triangulation():
    path = Path(__file__).resolve().parent / "triangulation.py"
    spec = importlib.util.spec_from_file_location("m05_triangulation_sibling", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rel_posix(path: Path, repo_root: Path | None, fallback_root: Path | None = None) -> str:
    """Serialize paths strictly as portable repo-relative POSIX strings (zero local machine paths)."""
    p_res = path.resolve()
    if repo_root is not None:
        r_res = repo_root.resolve()
        if p_res.is_relative_to(r_res):
            return p_res.relative_to(r_res).as_posix()
    if fallback_root is not None:
        f_res = fallback_root.resolve()
        if p_res.is_relative_to(f_res):
            return p_res.relative_to(f_res).as_posix()
    return path.name


def _git_lineage(repo_root: Path) -> tuple[str, bool | None]:
    """Return (git_commit_sha, git_dirty) without raising when git is unavailable."""
    sha = "unknown"
    dirty: bool | None = None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            sha = proc.stdout.strip()
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if st.returncode == 0:
            dirty = bool(st.stdout.strip())
    except Exception:
        pass
    return sha, dirty


def aggregate_upstream_reports(
    outputs_root: Path,
    *,
    expected_project_id: str,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Load Modules 01-04 Twin-Track reports, compute portable SHA-256 lineage, and roll up VVB findings."""
    loaded: dict[str, dict[str, Any]] = {}
    missing_modules: list[str] = []
    project_id_mismatches: list[dict[str, str]] = []
    upstream_hashes: dict[str, dict[str, Any]] = {}
    vvb_finding_register: list[dict[str, Any]] = []
    compliance_levels: dict[str, str] = {}

    total_pass = 0
    total_warn = 0
    total_fail = 0

    for mod_id in EXPECTED_UPSTREAM_MODULES:
        report_path = outputs_root / mod_id / "twin_track_report.json"
        if not report_path.exists():
            missing_modules.append(mod_id)
            continue

        data = json.loads(report_path.read_text(encoding="utf-8"))
        loaded[mod_id] = data
        upstream_hashes[mod_id] = {
            "report_path": _rel_posix(report_path, repo_root, fallback_root=outputs_root),
            "sha256": compute_sha256(report_path),
            "generated_at_utc": data.get("generated_at_utc"),
        }

        rep_pid = str(data.get("project_id", ""))
        if rep_pid != expected_project_id:
            project_id_mismatches.append({"module_id": mod_id, "found": rep_pid, "expected": expected_project_id})

        comp = str(data.get("claim", {}).get("compliance_level", "forensic_signal"))
        compliance_levels[mod_id] = comp

        for chk in data.get("stress_test", {}).get("checks", []):
            st = str(chk.get("status", "WARN")).upper()
            if st == "PASS":
                total_pass += 1
            elif st == "WARN":
                total_warn += 1
                vvb_finding_register.append(
                    {
                        "finding_type": "CL",
                        "module_id": mod_id,
                        "check_id": chk.get("check_id"),
                        "status": st,
                        "attack_vector": chk.get("attack_vector"),
                        "interpretation": chk.get("interpretation"),
                    }
                )
            else:
                total_fail += 1
                vvb_finding_register.append(
                    {
                        "finding_type": "CAR",
                        "module_id": mod_id,
                        "check_id": chk.get("check_id"),
                        "status": st,
                        "attack_vector": chk.get("attack_vector"),
                        "interpretation": chk.get("interpretation"),
                    }
                )

    # Cap at forensic_signal whenever any upstream module is missing (never inherit partial higher rank!)
    if not compliance_levels or missing_modules:
        inherited_compliance = "forensic_signal"
    else:
        min_rank = min(COMPLIANCE_RANK.get(lvl, 0) for lvl in compliance_levels.values())
        inherited_compliance = RANK_TO_COMPLIANCE[min_rank]

    return {
        "loaded_reports": loaded,
        "loaded_modules": sorted(loaded.keys()),
        "missing_modules": missing_modules,
        "project_id_mismatches": project_id_mismatches,
        "upstream_hashes": upstream_hashes,
        "module_compliance_levels": compliance_levels,
        "inherited_portfolio_compliance_level": inherited_compliance,
        "check_counts": {
            "pass": total_pass,
            "warn": total_warn,
            "fail": total_fail,
            "total": total_pass + total_warn + total_fail,
        },
        "vvb_finding_register": vvb_finding_register,
    }


def _finite_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _unc_eq28_pct(se_t0: float, se_t: float, rho: float, d_c: float, n_plots: int) -> tuple[float, float]:
    """VM0047 v1.1 Section 8.5.1 Eq. (28). Returns (half-width % of removals, UNC_t %).

    T = two-tailed Student t critical value at alpha = 0.10 with df = n_plots - 1 (VM0047 does not
    state the df; same implementation choice as Module 02).
    """
    from scipy.stats import t as student_t

    t_crit = float(student_t.ppf(0.95, df=n_plots - 1))
    rel_hw = t_crit * float(np.sqrt(max(se_t0**2 + se_t**2 - 2.0 * rho * se_t0 * se_t, 0.0))) / d_c
    return round(100.0 * rel_hw, 2), round(min(100.0, max(0.0, (rel_hw - 0.10) * 100.0)), 2)


def build_integrated_uncertainty_budget(
    upstream_reports: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Synthesize the VM0047 v1.1 Sec. 8.5.1 uncertainty position, separated from NPRT & VMD0054.

    Reads Module 02 ``vm0047_uncertainty_eq28`` (UNC_t from field-plot stock change) and
    ``performance_benchmark`` (PB_t, Eqs. A5-A8). No deduction is synthesised from Olofsson area
    error or SI noise: VM0047 v1.1 Sec. 8.5.1 sets area and PB uncertainty to zero, so those values
    are carried only under ``eo_uncertainty_diagnostics_not_vm0047``.
    """
    m02 = upstream_reports.get("02_eo_biophysical", {})
    m02_metrics = m02.get("claim", {}).get("metrics", {})
    m02_unc = m02_metrics.get("vm0047_uncertainty_eq28", {}) or {}
    m02_pb = m02_metrics.get("performance_benchmark", {}) or {}
    m02_diag = m02_metrics.get("eo_uncertainty_diagnostics_not_vm0047", {}) or {}

    m03 = upstream_reports.get("03_climate_risk", {})
    m03_metrics = m03.get("claim", {}).get("metrics", {})
    m03_tiers = m03_metrics.get("nprt_screening_tiers", {})
    m03_unassessed = m03_metrics.get(
        "unassessed_nprt_categories",
        [
            "pests_and_disease",
            "geological_and_subsidence",
            "internal_risks_management_finance",
            "external_risks_tenure_community_governance",
        ],
    )

    m04 = upstream_reports.get("04_socioeconomic_safeguards", {})
    m04_metrics = m04.get("claim", {}).get("metrics", {})

    olofsson_src = str(m02_metrics.get("olofsson_reference_source", "missing"))
    unc_status = str(m02_unc.get("status", "missing")) if m02_unc else "missing"
    unc_t = _finite_float(m02_unc.get("unc_t_pct")) if unc_status == "computed" else None
    multiplier = round(max(0.0, 1.0 - unc_t / 100.0), 4) if unc_t is not None else None
    pb_t = _finite_float(m02_pb.get("pb_t"))

    # Hypothetical Eq. (28) illustrations: stated, invented field-inventory inputs (NOT project data).
    hypothetical_scenarios: list[dict[str, Any]] = []
    for label, se_t0, se_t, rho, d_c, n_plots in [
        ("Hypothetical: 30 temporary plots, independent t=0 and t inventories", 4.0, 9.0, 0.0, 60.0, 30),
        ("Hypothetical: 60 permanent plots, rho = 0.6 between t=0 and t", 3.0, 6.0, 0.6, 60.0, 60),
    ]:
        hw_pct, unc_pct = _unc_eq28_pct(se_t0, se_t, rho, d_c, n_plots)
        hypothetical_scenarios.append(
            {
                "scenario": label,
                "status_tag": "hypothetical_sensitivity_only",
                "eq28_inputs": {
                    "se_stock_t0_tco2e": se_t0,
                    "se_stock_t_tco2e": se_t,
                    "rho": rho,
                    "mean_stock_change_tco2e": d_c,
                    "n_field_plots": n_plots,
                },
                "half_width_90ci_pct_of_removals": hw_pct,
                "unc_t_pct": unc_pct,
                "vm0047_sec85_deduction_pct": unc_pct,
                "conservative_multiplier": round(max(0.0, 1.0 - unc_pct / 100.0), 4),
            }
        )

    return {
        "statistical_uncertainty_vm0047": {
            "available": bool(m02_unc),
            "method": "VM0047 v1.1 Section 8.5.1, Eq. (28)",
            "compliance_level": m02.get("claim", {}).get("compliance_level", "missing"),
            "status": unc_status,
            "confidence_level": 0.90,
            "area_uncertainty_pct": 0.0,
            "performance_benchmark_uncertainty_pct": 0.0,
            "unc_t_pct": unc_t,
            "vm0047_sec85_deduction_pct": unc_t,
            "conservative_multiplier": multiplier,
            "crediting_blocked_halfwidth_exceeds_100pct": m02_unc.get("crediting_blocked_halfwidth_exceeds_100pct"),
            "performance_benchmark_pb_t": pb_t,
            "performance_benchmark_z": _finite_float(m02_pb.get("z")),
            "performance_benchmark_pathway": m02_pb.get("pathway"),
            "performance_benchmark_status": m02_pb.get("status", "missing"),
            "removals_creditable_under_eq32": bool(m02_pb.get("removals_creditable_under_eq32", False)),
            "olofsson_reference_source": olofsson_src,
            "note": (
                "UNC_t needs field-plot carbon stock change; when Module 02 reports it as not computable, no "
                "VM0047 deduction is stated here. PB_t enters Eq. (32) as (1 - PB_t); PB_t = 1 credits nothing."
            ),
        },
        "eo_uncertainty_diagnostics_not_vm0047": {
            "note": "Map-accuracy and SI-noise diagnostics; VM0047 v1.1 Sec. 8.5.1 does not use them.",
            "olofsson_reference_source": olofsson_src,
            "olofsson_confidence_level": _finite_float(m02_diag.get("olofsson_confidence_level")),
            "olofsson_target_class": m02_diag.get("olofsson_target_class"),
            "olofsson_area_rel_uncertainty_pct": _finite_float(m02_diag.get("olofsson_area_rel_uncertainty_pct")),
            "si_slope_difference_rel_halfwidth_90pct": _finite_float(
                m02_diag.get("si_slope_difference_rel_halfwidth_90pct")
            ),
            "si_mde_80pct_power_slope_difference": _finite_float(m02_diag.get("si_mde_80pct_power_slope_difference")),
        },
        "permanence_buffer_nprt_separate": {
            "note": (
                "Verra AFOLU NPRT (Procedure v5.0) permanence buffer pool withholding is STRICTLY SEPARATE from "
                "VM0047 v1.1 Section 8.5.1 statistical uncertainty deductions. Official buffer % (>=12% floor; fail caps "
                "Internal >35, External >20, Natural >35, Overall >60) and all unassessed categories MUST be "
                "scored on the live Verra Project Hub Calculator."
            ),
            "screening_natural_risk_tiers": m03_tiers,
            "unassessed_nprt_categories": m03_unassessed,
            "official_buffer_withholding_pct": None,
        },
        "leakage_deduction_vmd0054_separate": {
            "note": (
                "Verra VMD0054 (v1.0/v1.1) activity-shifting & market leakage deductions are STRICTLY SEPARATE "
                "from VM0047 statistical uncertainty and NPRT buffer withholding; official deductions require "
                "ground-based pre-project foregone-production household surveys."
            ),
            "max_parcel_livelihood_displacement_pct": m04_metrics.get("national_adapter", {}).get(
                "max_livelihood_displacement_pct"
            ),
            "surrounding_frontier_5km_lpi": m04_metrics.get("surrounding_frontier_nominal", {}).get(
                "belt_leakage_pressure_index"
            ),
            "official_vmd0054_leakage_deduction_pct": None,
        },
        "hypothetical_calibration_sensitivity": hypothetical_scenarios,
    }


def _recommended_field_protocol(row: pd.Series) -> str:
    """Assign concrete, ethical, PII-free VVB field-verification protocols tailored to cell risks."""
    protocols: list[str] = []
    kh = str(row.get("kh_code", "UNCLASSIFIED"))
    in_parcel = bool(row.get("in_project_parcel", False))
    is_ctrl = bool(row.get("has_matched_control_plot", False))

    if bool(row.get("near_peat_edge_250m", False)) or float(row.get("dist_to_peat_m", 9999.0)) <= 250.0:
        protocols.append(
            "Soil auger peat-depth verification (>=3 cores to >=1 m; exclude organic soil >=50 cm per PRIMS/KLHK & VM0047 mineral gate)"
        )
    if is_ctrl:
        protocols.append(
            "VM0047 matched control-plot verification (check logging/fire disturbance & pre-project comparability)"
        )
    if bool(row.get("contradiction_green_on_contested", False)) or bool(row.get("contradiction_optical_sar_div", False)):
        protocols.append(
            "Cross-domain EO/tenure contradiction check (verify native ARR vs monoculture/optical-SAR divergence)"
        )

    # Precise Indonesian forest-estate & legal tenure protocols
    if float(row.get("statutory_prot_pct", 0.0)) > 0.0 or kh in ("HL", "TAHURA", "HK"):
        protocols.append(
            f"Statutory forest legal audit ({kh}: UU 5/1990 & PP 23/2021 regulatory-surplus & authority verification)"
        )
    if float(row.get("hpk_pct", 0.0)) > 0.0 or float(row.get("sk_overlap_pct", 0.0)) > 0.0:
        protocols.append(
            "Kemenhut SK Pelepasan KH boundary & HPK conversion-risk legal audit"
        )
    if float(row.get("hp_hpt_pct", 0.0)) > 0.0 or kh in ("HP", "HPT"):
        protocols.append(
            "State production forest audit (verify PBPH or Perhutanan Sosial HD/HKm/HTR/Hutan Adat per MK 35/2012 & Kemenhut/KLH SRN PPI)"
        )
    if float(row.get("concession_pct", 0.0)) > 0.0:
        protocols.append(
            "Third-party concession boundary & right-to-carbon non-overlap legal check"
        )
    if in_parcel and kh == "APL":
        protocols.append(
            "APL legal audit (verify BPN cadastral SHM/HGU/HGB vs weaker village/camat SKT & mineral HGU/IUP)"
        )

    # VMD0054 & ethical FPIC stakeholder protocol (mandatory on all project parcels or active livelihood/swidden cells)
    if (
        in_parcel
        or float(row.get("livelihood_pct", 0.0)) >= 25.0
        or float(row.get("swidden_fallow_pct", 0.0)) >= 25.0
        or float(row.get("pop_dens_km2", 0.0)) >= 15.0
    ):
        protocols.append(
            "VMD0054 foregone-production & FPIC check (voluntary informed consent, independent local-language/gender-inclusive consultation, BRWA/grievance check, anonymized/aggregated recording with zero household PII)"
        )

    if float(row.get("burnscar_pct", 0.0)) >= 10.0 or float(row.get("dist_to_canal_m", 9999.0)) <= 500.0:
        protocols.append(
            "Fire-ignition forensics, canal-drainage inspection & active firebreak audit"
        )
    if float(row.get("forest_def_drift_pct", 0.0)) >= 30.0 or float(row.get("monoculture_pct", 0.0)) >= 30.0:
        protocols.append(
            "Purposive biomass/species ground-truth plot (separate native ARR from oil palm/rubber/Acacia; non-probabilistic forensic verification)"
        )

    if not protocols:
        protocols.append(
            "Probability-sampled routine baseline verification plot (allometry & land-cover ground truth)"
        )
    desa_lbl = str(row.get("desa_name") or "village")
    podes_matched = bool(row.get("podes_matched", False))
    if bool(row.get("podes_hutan_adat", False)):
        protocols.append(
            f"PODES-Customary ({desa_lbl}): village self-reports Hutan Adat (r309b=3); conduct BRWA/Lembaga Adat customary FPIC verification"
        )
    if bool(row.get("podes_mass_conflict", False)):
        protocols.append(
            f"PODES-Conflict ({desa_lbl}): recent mass conflict reported (r1301a=1); apply conflict-sensitive safe access & grievance review"
        )
    if podes_matched and not bool(row.get("podes_has_official_map", True)):
        protocols.append(
            f"PODES-Boundary ({desa_lbl}): no Regent/Governor village map decree (r302=Tidak Ada); verify village boundary consensus"
        )
    if bool(row.get("podes_karhutla_2023_24", False)):
        protocols.append(f"PODES-Fire ({desa_lbl}): 2023-2024 karhutla reported (r601ik2=1); interview village fire brigade / MPA")
    if bool(row.get("podes_agri_burning", False)) or bool(row.get("podes_fuelwood_forest", False)):
        protocols.append("PODES-Leakage: interview smallholders on agricultural burning (r517) & forest-estate fuelwood extraction (r503c)")
    if bool(row.get("podes_road_4wd_restricted", False)):
        protocols.append("Logistics: PODES flags seasonal/impassable 4WD access (r1001b2); plan dry-season or riverboat mobilization")
    if podes_matched and not bool(row.get("podes_has_4g_5g", True)):
        protocols.append("Logistics: PODES flags no 4G/5G coverage (r1005d); pre-load offline GPS/KoboToolbox field forms")
    return "; ".join(protocols)


def design_vvb_targeted_sampling_plan(
    grid_gdf: gpd.GeoDataFrame,
    *,
    n_samples: int = 30,
    min_spacing_m: float = 500.0,
    max_per_parcel: int = 5,
    parcel_meta_df: pd.DataFrame | None = None,
    random_seed: int = 42,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """Design a spatially dispersed, fail-closed risk-based VVB field-verification sampling plan.

    Key Audit Properties:
    - Strictly excludes ``EXCLUDED_PEAT`` cells (fails closed with empty plan if no mineral cells exist).
    - Guarantees balanced coverage across: (a) mineral-peat transition edges (`<250 m` soil auger),
      (b) Module 02 matched control plots (when present), (c) contested project parcels (capped at
      `max_per_parcel` to prevent single-corner clustering), (d) external P1/P2 leakage-frontier
      hotspots, and (e) probability-sampled `P3_ROUTINE` baseline plots with explicit inclusion
      probabilities (distinguishing ``purposive_forensic`` vs ``probability_stratified`` plots!).
    """
    if n_samples < 3:
        raise ValueError("n_samples must be at least 3 to cover P1, P2, and P3 strata.")

    mineral = grid_gdf[grid_gdf["vvb_priority_tier"] != "EXCLUDED_PEAT"].copy()
    if mineral.empty:
        empty_gdf = gpd.GeoDataFrame(
            columns=[
                "sample_id",
                "cell_id",
                "parcel_id",
                "priority_tier",
                "sampling_design_role",
                "inclusion_probability",
                "in_project_parcel",
                "near_peat_edge_250m",
                "has_matched_control_plot",
                "cross_domain_disagreement",
                "primary_conflict_driver",
                "composite_risk_score",
                "eo_conflict_score",
                "climate_fire_conflict_score",
                "socio_safeguard_conflict_score",
                "kh_code",
                "desa_name",
                "podes_road_4wd_restricted",
                "lon",
                "lat",
                "recommended_field_protocol",
                "geometry",
            ],
            crs="EPSG:4326",
        )
        return empty_gdf, {
            "requested_samples": int(n_samples),
            "selected_samples": 0,
            "mineral_cells_available": 0,
            "min_spacing_requested_m": float(min_spacing_m),
            "min_spacing_realized_m": None,
            "by_tier": {"P1_CRITICAL": 0, "P2_ELEVATED": 0, "P3_ROUTINE": 0},
            "peat_edge_auger_samples": 0,
            "matched_control_samples": 0,
            "project_parcel_samples": 0,
            "external_landscape_samples": 0,
            "max_single_parcel_samples": 0,
            "mineral_quadrants_covered": 0,
            "cross_domain_contradiction_samples": 0,
            "parcel_audit_disposition": [],
            "srs_comparison": {
                "mineral_cells_total": 0,
                "mineral_p1_cells": 0,
                "mineral_p1_share_pct": 0.0,
                "expected_p1_under_srs": 0.0,
                "p1_capture_efficiency_vs_srs": None,
            },
        }

    n_p1_target = max(1, int(round(0.60 * n_samples)))
    n_p2_target = max(1, int(round(0.25 * n_samples)))
    n_p3_target = max(1, n_samples - n_p1_target - n_p2_target)

    rng = np.random.default_rng(random_seed)
    selected_rows: list[tuple[pd.Series, str, float | None]] = []
    selected_xy: list[tuple[float, float]] = []
    selected_ids: set[str] = set()
    parcel_counts: dict[str, int] = {}

    def _can_place(row: pd.Series, enforce_parcel_cap: bool = True) -> bool:
        cid = str(row["cell_id"])
        if cid in selected_ids:
            return False
        pid = row.get("parcel_id")
        if enforce_parcel_cap and pid is not None and pd.notna(pid):
            if parcel_counts.get(str(pid), 0) >= max_per_parcel:
                return False
        x, y = float(row["x_utm"]), float(row["y_utm"])
        for sx, sy in selected_xy:
            if (x - sx) ** 2 + (y - sy) ** 2 < (min_spacing_m**2):
                return False
        return True

    def _record(row: pd.Series, role: str, pi_prob: float | None) -> None:
        cid = str(row["cell_id"])
        selected_ids.add(cid)
        selected_xy.append((float(row["x_utm"]), float(row["y_utm"])))
        selected_rows.append((row, role, pi_prob))
        pid = row.get("parcel_id")
        if pid is not None and pd.notna(pid):
            parcel_counts[str(pid)] = parcel_counts.get(str(pid), 0) + 1

    # --- Phase A: Mandatory Risk-Targeted Sub-Quotas inside P1 & P2 ---
    # A1. Guarantee mineral-peat edge (<250 m) soil-auger checks (up to 3 plots)
    peat_edge_pool = mineral[
        mineral.get("near_peat_edge_250m", pd.Series(False, index=mineral.index)).fillna(False).astype(bool)
    ].sort_values(by=["in_project_parcel", "composite_risk_score", "cell_id"], ascending=[False, False, True])
    edge_quota = min(3, max(1, n_samples // 10)) if not peat_edge_pool.empty else 0
    edge_picked = 0
    for _, row in peat_edge_pool.iterrows():
        if edge_picked >= edge_quota or len(selected_rows) >= n_p1_target + n_p2_target:
            break
        if _can_place(row, enforce_parcel_cap=True):
            _record(row, "purposive_peat_edge_auger", None)
            edge_picked += 1

    # A2. Guarantee Module 02 matched control-plot verification (up to 3 plots when present)
    ctrl_pool = mineral[
        mineral.get("has_matched_control_plot", pd.Series(False, index=mineral.index)).fillna(False).astype(bool)
    ].sort_values(by=["composite_risk_score", "cell_id"], ascending=[False, True])
    ctrl_quota = min(3, max(1, n_samples // 10)) if not ctrl_pool.empty else 0
    ctrl_picked = 0
    for _, row in ctrl_pool.iterrows():
        if ctrl_picked >= ctrl_quota or len(selected_rows) >= n_p1_target + n_p2_target:
            break
        if _can_place(row, enforce_parcel_cap=True):
            _record(row, "purposive_matched_control_audit", None)
            ctrl_picked += 1

    # A3. Fill remaining P1_CRITICAL quota (capped per parcel so external leakage-frontier P1 hotspots are also audited!)
    p1_already = sum(1 for r, _, _ in selected_rows if str(r["vvb_priority_tier"]) == "P1_CRITICAL")
    p1_need = max(0, n_p1_target - p1_already)
    p1_pool = mineral[mineral["vvb_priority_tier"] == "P1_CRITICAL"].sort_values(
        by=["cross_domain_disagreement_flag", "composite_risk_score", "in_project_parcel", "cell_id"],
        ascending=[False, False, False, True],
    )
    p1_added = 0
    for _, row in p1_pool.iterrows():
        if p1_added >= p1_need:
            break
        if _can_place(row, enforce_parcel_cap=True):
            _record(row, "purposive_p1_forensic", None)
            p1_added += 1

    # A4. Fill remaining P2_ELEVATED quota
    p2_already = sum(1 for r, _, _ in selected_rows if str(r["vvb_priority_tier"]) == "P2_ELEVATED")
    p2_need = max(0, n_p2_target - p2_already)
    p2_pool = mineral[mineral["vvb_priority_tier"] == "P2_ELEVATED"].sort_values(
        by=["composite_risk_score", "in_project_parcel", "cell_id"],
        ascending=[False, False, True],
    )
    p2_added = 0
    for _, row in p2_pool.iterrows():
        if p2_added >= p2_need:
            break
        if _can_place(row, enforce_parcel_cap=True):
            _record(row, "purposive_p2_forensic", None)
            p2_added += 1

    # --- Phase B: Randomly ordered P3_ROUTINE add-on. The stamped p3_pi is NOMINAL: sequential
    # rejection by _can_place (500 m spacing vs. already-chosen plots) makes true inclusion
    # probabilities unequal, so p3_pi is not a valid Horvitz-Thompson weight. ---
    p3_pool = mineral[mineral["vvb_priority_tier"] == "P3_ROUTINE"].copy()
    p3_already = sum(1 for r, _, _ in selected_rows if str(r["vvb_priority_tier"]) == "P3_ROUTINE")
    p3_need = max(0, n_p3_target - p3_already)
    if not p3_pool.empty and p3_need > 0:
        order = rng.permutation(len(p3_pool))
        p3_pi = round(min(1.0, float(p3_need) / float(len(p3_pool))), 5)
        p3_added = 0
        for _, row in p3_pool.iloc[order].iterrows():
            if p3_added >= p3_need:
                break
            if _can_place(row, enforce_parcel_cap=False):
                _record(row, "probability_stratified_routine", p3_pi)
                p3_added += 1

    # Top up remaining quota if any stratum was smaller than its target
    remaining = n_samples - len(selected_rows)
    if remaining > 0:
        fallback = mineral.sort_values(by=["composite_risk_score", "cell_id"], ascending=[False, True])
        for _, row in fallback.iterrows():
            if remaining <= 0:
                break
            if _can_place(row, enforce_parcel_cap=False):
                _record(row, "purposive_topup", None)
                remaining -= 1

    realized_min_spacing = None
    if len(selected_xy) >= 2:
        dists = [
            float(np.hypot(selected_xy[i][0] - selected_xy[j][0], selected_xy[i][1] - selected_xy[j][1]))
            for i in range(len(selected_xy))
            for j in range(i + 1, len(selected_xy))
        ]
        realized_min_spacing = round(min(dists), 1)

    records: list[dict[str, Any]] = []
    pts: list[Point] = []
    for idx, (row, role, pi_prob) in enumerate(selected_rows, start=1):
        pid_val = None if pd.isna(row.get("parcel_id")) else str(row.get("parcel_id"))
        records.append(
            {
                "sample_id": f"VVB-PLOT-{idx:02d}",
                "cell_id": str(row["cell_id"]),
                "parcel_id": pid_val,
                "priority_tier": str(row["vvb_priority_tier"]),
                "sampling_design_role": role,
                "inclusion_probability": pi_prob,
                "in_project_parcel": bool(row["in_project_parcel"]),
                "near_peat_edge_250m": bool(row.get("near_peat_edge_250m", False)),
                "has_matched_control_plot": bool(row.get("has_matched_control_plot", False)),
                "cross_domain_disagreement": bool(row["cross_domain_disagreement_flag"]),
                "primary_conflict_driver": str(row["primary_conflict_driver"]),
                "composite_risk_score": float(row["composite_risk_score"]),
                "eo_conflict_score": float(row["eo_conflict_score"]),
                "climate_fire_conflict_score": float(row["climate_fire_conflict_score"]),
                "socio_safeguard_conflict_score": float(row["socio_safeguard_conflict_score"]),
                "kh_code": str(row["kh_code"]),
                "desa_name": str(row.get("desa_name", "") or ""),
                "podes_road_4wd_restricted": bool(row.get("podes_road_4wd_restricted", False)),
                "lon": float(row["lon"]),
                "lat": float(row["lat"]),
                "recommended_field_protocol": _recommended_field_protocol(row),
            }
        )
        pts.append(Point(float(row["lon"]), float(row["lat"])))

    samples_gdf = gpd.GeoDataFrame(records, geometry=pts, crs="EPSG:4326")

    # Compute spatial dispersion across NW/NE/SW/SE mineral-soil quadrants
    med_x = float(mineral["x_utm"].median())
    med_y = float(mineral["y_utm"].median())
    quads = set()
    for sx, sy in selected_xy:
        quads.add(("E" if sx >= med_x else "W") + ("N" if sy >= med_y else "S"))

    # Parcel-by-parcel audit disposition (documents excluded peat/legal CAR parcels like JAMBI-ARR-04!)
    parcel_disposition: list[dict[str, Any]] = []
    if parcel_meta_df is not None and not parcel_meta_df.empty:
        pid_col = next((c for c in ("unit_id", "parcel_id") if c in parcel_meta_df.columns), None)
        if pid_col is not None:
            for _, prow in parcel_meta_df.iterrows():
                pid = str(prow[pid_col])
                n_plots = int((samples_gdf["parcel_id"] == pid).sum()) if not samples_gdf.empty else 0
                peat_ov = _finite_float(prow.get("peatland_overlap_pct")) or 0.0
                sk_ov = _finite_float(prow.get("sk_pelepasan_overlap_pct")) or 0.0
                conc_ov = _finite_float(prow.get("concession_overlap_pct")) or 0.0
                if peat_ov >= 99.0:
                    disp = "EXCLUDED_PEAT_DESK_LEGAL_CAR"
                elif n_plots > 0:
                    disp = "FIELD_VERIFICATION_SCHEDULED"
                else:
                    disp = "DESK_REVIEW_REQUIRED"
                parcel_disposition.append(
                    {
                        "parcel_id": pid,
                        "disposition": disp,
                        "vvb_field_plots_assigned": n_plots,
                        "forest_estate_class": prow.get("forest_estate_class"),
                        "peatland_overlap_pct": peat_ov,
                        "concession_overlap_pct": conc_ov,
                        "sk_pelepasan_overlap_pct": sk_ov,
                    }
                )

    n_mineral = int(len(mineral))
    n_p1_total = int((mineral["vvb_priority_tier"] == "P1_CRITICAL").sum())
    n_contra_total = int(mineral["cross_domain_disagreement_flag"].sum())
    actual_p1 = int((samples_gdf["priority_tier"] == "P1_CRITICAL").sum()) if not samples_gdf.empty else 0
    actual_contra = int(samples_gdf["cross_domain_disagreement"].sum()) if not samples_gdf.empty else 0
    expected_p1_srs = len(samples_gdf) * (n_p1_total / n_mineral) if n_mineral > 0 else 0.0
    expected_contra_srs = len(samples_gdf) * (n_contra_total / n_mineral) if n_mineral > 0 else 0.0

    in_parcel_count = int(samples_gdf["in_project_parcel"].sum()) if not samples_gdf.empty else 0
    max_single_parcel = max(parcel_counts.values()) if parcel_counts else 0

    summary = {
        "requested_samples": int(n_samples),
        "selected_samples": int(len(samples_gdf)),
        "mineral_cells_available": n_mineral,
        "min_spacing_requested_m": float(min_spacing_m),
        "min_spacing_realized_m": realized_min_spacing,
        "by_tier": {
            "P1_CRITICAL": actual_p1,
            "P2_ELEVATED": int((samples_gdf["priority_tier"] == "P2_ELEVATED").sum()) if not samples_gdf.empty else 0,
            "P3_ROUTINE": int((samples_gdf["priority_tier"] == "P3_ROUTINE").sum()) if not samples_gdf.empty else 0,
        },
        "target_allocation": {"P1_CRITICAL": n_p1_target, "P2_ELEVATED": n_p2_target, "P3_ROUTINE": n_p3_target},
        "peat_edge_auger_samples": int(samples_gdf["near_peat_edge_250m"].sum()) if not samples_gdf.empty else 0,
        "matched_control_samples": int(samples_gdf["has_matched_control_plot"].sum()) if not samples_gdf.empty else 0,
        "project_parcel_samples": in_parcel_count,
        "external_landscape_samples": int(len(samples_gdf) - in_parcel_count),
        "max_single_parcel_samples": int(max_single_parcel),
        "mineral_quadrants_covered": int(len(quads)),
        "cross_domain_contradiction_samples": actual_contra,
        "sampling_inference_note": (
            "Purposive P1/P2/peat-edge/control plots are non-probabilistic forensic audits (cannot enter "
            "design-unbiased Olofsson/Horvitz-Thompson estimators); P3_ROUTINE plots carry only a nominal inclusion probability (n_needed / pool size) that ignores the 500 m spacing rejection, so true probabilities are unequal (zero near purposive plots); do not use it as a Horvitz-Thompson weight. The plan is a purposive targeting list with a small random add-on."
        ),
        "parcel_audit_disposition": parcel_disposition,
        "srs_comparison": {
            "mineral_cells_total": n_mineral,
            "mineral_p1_cells": n_p1_total,
            "mineral_p1_share_pct": round(100.0 * n_p1_total / n_mineral, 2) if n_mineral > 0 else 0.0,
            "expected_p1_under_srs": round(expected_p1_srs, 2),
            "p1_capture_efficiency_vs_srs": (
                round(actual_p1 / expected_p1_srs, 2) if expected_p1_srs > 0.0 else None
            ),
            "expected_contradictions_under_srs": round(expected_contra_srs, 2),
            "contradiction_capture_efficiency_vs_srs": (
                round(actual_contra / expected_contra_srs, 2) if expected_contra_srs > 0.0 else None
            ),
        },
    }
    return samples_gdf, summary


def evaluate_weight_ranking_sensitivity(
    grid_gdf: gpd.GeoDataFrame,
    *,
    n_samples: int = 30,
    min_spacing_m: float = 500.0,
) -> dict[str, Any]:
    """Perturb EO / Climate / Socio weights across pairwise extremes + tier flips + VVB sample stability.

    Addresses the white-noise correlation floor (~0.87 for equal vs 0.6/0.2/0.2) by testing
    pairwise extreme schemes (`eo_heavy` vs `climate_heavy`, `eo_heavy` vs `socio_heavy`,
    `climate_heavy` vs `socio_heavy`), P1 tier-flip rate, and actual 30-plot VVB sample Jaccard.
    """
    tri = _load_triangulation()
    mineral = grid_gdf[grid_gdf["vvb_priority_tier"] != "EXCLUDED_PEAT"].copy()
    if len(mineral) < 10:
        mineral = grid_gdf.copy()

    schemes = {
        "equal": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        "eo_heavy": (0.60, 0.20, 0.20),
        "climate_heavy": (0.20, 0.60, 0.20),
        "socio_heavy": (0.20, 0.20, 0.60),
    }

    scored_raw: dict[str, np.ndarray] = {}
    tiers_by_scheme: dict[str, np.ndarray] = {}
    top10_sets: dict[str, set[str]] = {}
    sample_sets: dict[str, set[str]] = {}
    k_top = max(1, int(round(0.10 * len(mineral))))

    for name, (we, wc, ws) in schemes.items():
        res = tri.compute_weighted_conflict_scores(mineral, w_eo=we, w_climate=wc, w_socio=ws)
        scored_raw[name] = res["_composite_raw"].to_numpy(dtype=float)
        tiers_by_scheme[name] = res["vvb_priority_tier"].to_numpy(dtype=str)
        top_ids = set(
            res.sort_values(by=["_composite_raw", "cell_id"], ascending=[False, True])
            .head(k_top)["cell_id"]
            .astype(str)
        )
        top10_sets[name] = top_ids
        samp_gdf, _ = design_vvb_targeted_sampling_plan(
            res.drop(columns=["_composite_raw"], errors="ignore"),
            n_samples=min(n_samples, max(3, len(res))),
            min_spacing_m=min_spacing_m,
            random_seed=42,
        )
        sample_sets[name] = set(samp_gdf["cell_id"].astype(str)) if not samp_gdf.empty else set()

    def _jaccard(a: set[str], b: set[str]) -> float:
        u = len(a | b)
        return float(len(a & b) / u) if u > 0 else 1.0

    def _rho(a: np.ndarray, b: np.ndarray) -> float:
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return 1.0
        val = spearmanr(a, b).statistic
        return float(val) if np.isfinite(val) else 0.0

    equal_comparisons: dict[str, dict[str, float]] = {}
    pairwise_extreme_comparisons: dict[str, dict[str, float]] = {}

    for name in ("eo_heavy", "climate_heavy", "socio_heavy"):
        flip_pct = round(
            100.0 * float(np.mean((tiers_by_scheme["equal"] == "P1_CRITICAL") != (tiers_by_scheme[name] == "P1_CRITICAL"))),
            2,
        )
        equal_comparisons[f"equal_vs_{name}"] = {
            "spearman_rho": round(_rho(scored_raw["equal"], scored_raw[name]), 4),
            "top10pct_jaccard": round(_jaccard(top10_sets["equal"], top10_sets[name]), 4),
            "p1_tier_flip_pct": flip_pct,
            "vvb_sample_set_jaccard": round(_jaccard(sample_sets["equal"], sample_sets[name]), 4),
        }

    for a, b in (("eo_heavy", "climate_heavy"), ("eo_heavy", "socio_heavy"), ("climate_heavy", "socio_heavy")):
        flip_pct = round(
            100.0 * float(np.mean((tiers_by_scheme[a] == "P1_CRITICAL") != (tiers_by_scheme[b] == "P1_CRITICAL"))),
            2,
        )
        pairwise_extreme_comparisons[f"{a}_vs_{b}"] = {
            "spearman_rho": round(_rho(scored_raw[a], scored_raw[b]), 4),
            "top10pct_jaccard": round(_jaccard(top10_sets[a], top10_sets[b]), 4),
            "p1_tier_flip_pct": flip_pct,
            "vvb_sample_set_jaccard": round(_jaccard(sample_sets[a], sample_sets[b]), 4),
        }

    min_eq_jac = min(v["top10pct_jaccard"] for v in equal_comparisons.values())
    min_pair_jac = min(v["top10pct_jaccard"] for v in pairwise_extreme_comparisons.values())
    max_eq_flip = max(v["p1_tier_flip_pct"] for v in equal_comparisons.values())
    min_sample_jac = min(v["vvb_sample_set_jaccard"] for v in equal_comparisons.values())
    min_pair_rho = min(v["spearman_rho"] for v in pairwise_extreme_comparisons.values())

    return {
        "mineral_cells_evaluated": int(len(mineral)),
        "top10pct_cell_count": int(k_top),
        "equal_vs_heavy": equal_comparisons,
        "pairwise_extremes": pairwise_extreme_comparisons,
        "min_equal_top10pct_jaccard": round(min_eq_jac, 4),
        "min_pairwise_extreme_jaccard": round(min_pair_jac, 4),
        "min_pairwise_extreme_rho": round(min_pair_rho, 4),
        "max_equal_p1_tier_flip_pct": round(max_eq_flip, 2),
        "min_vvb_sample_set_jaccard": round(min_sample_jac, 4),
    }


def build_provenance_audit_manifest(
    *,
    repo_root: Path,
    config_path: Path,
    catalog: DataCatalog,
    project_id: str,
    upstream_summary: dict[str, Any],
    grid_meta: dict[str, Any],
    direct_inputs: list[dict[str, Any]] | None = None,
    runtime_params: dict[str, Any] | None = None,
    output_artifacts: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build portable, reproducible VCS-v5-dMRV-Lineage provenance manifest (zero local absolute paths)."""
    data_manifest_path = repo_root / "data" / "manifest.json"
    manifest_errors = (
        verify_manifest(data_manifest_path, repo_root=repo_root)
        if data_manifest_path.exists()
        else ["data/manifest.json does not exist."]
    )
    data_manifest_sha = compute_sha256(data_manifest_path) if data_manifest_path.exists() else None
    git_sha, git_dirty = _git_lineage(repo_root)

    pkg_versions: dict[str, str] = {"python": platform.python_version()}
    for mod_name in (
        "geopandas",
        "rasterio",
        "shapely",
        "pyproj",
        "scipy",
        "numpy",
        "pandas",
        "pyarrow",
        "yaml",
        "jsonschema",
    ):
        try:
            m = __import__(mod_name)
            pkg_versions[mod_name] = str(getattr(m, "__version__", "unknown"))
        except Exception:
            pkg_versions[mod_name] = "unavailable"

    return {
        "audit_manifest_version": "1.1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_id": project_id,
        "git_commit_sha": git_sha,
        "git_dirty": git_dirty,
        "software_environment": pkg_versions,
        "runtime_parameters": runtime_params or {},
        "config_lineage": {
            "project_config_path": _rel_posix(config_path, repo_root),
            "project_config_sha256": compute_sha256(config_path),
            "catalog_path": _rel_posix(catalog.catalog_path, repo_root),
            "catalog_sha256": compute_sha256(catalog.catalog_path),
            "data_manifest_path": _rel_posix(data_manifest_path, repo_root) if data_manifest_path.exists() else None,
            "data_manifest_sha256": data_manifest_sha,
            "data_manifest_verification_errors": manifest_errors,
            "data_manifest_verified": len(manifest_errors) == 0,
        },
        "direct_inputs": direct_inputs or [],
        "upstream_modules": {
            "loaded_modules": upstream_summary["loaded_modules"],
            "missing_modules": upstream_summary["missing_modules"],
            "module_compliance_levels": upstream_summary["module_compliance_levels"],
            "inherited_portfolio_compliance_level": upstream_summary["inherited_portfolio_compliance_level"],
            "project_id_mismatches": upstream_summary["project_id_mismatches"],
            "report_checksums": upstream_summary["upstream_hashes"],
        },
        "triangulation_grid_spec": grid_meta,
        "output_artifacts": output_artifacts or {},
    }


def evaluate_module_05_stress_tests(
    *,
    upstream_summary: dict[str, Any],
    grid_gdf: gpd.GeoDataFrame,
    uncertainty_budget: dict[str, Any],
    weight_sensitivity: dict[str, Any],
    audit_manifest: dict[str, Any],
    sampling_summary: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Run all 6 fail-closed VVB Red-Team Stress-Tests for Module 05."""
    checks: list[dict[str, Any]] = []
    flags: list[str] = []

    def _add(cid: str, vec: str, status: str, obs: Any, thr: Any, interp: str) -> None:
        checks.append(
            {
                "check_id": cid,
                "attack_vector": vec,
                "status": status,
                "observed_value": obs,
                "threshold": thr,
                "interpretation": interp,
            }
        )
        if status in ("WARN", "FAIL"):
            flags.append(f"[{cid}] {interp}")

    # 1. ST-05-UPSTREAM-GATE-ROLLUP
    missing_mods = upstream_summary["missing_modules"]
    cnts = upstream_summary["check_counts"]
    if missing_mods or cnts["fail"] > 0:
        up_status = "FAIL"
        up_msg = (
            f"Upstream audit gate blocked: {len(missing_mods)} missing module(s) {missing_mods} and "
            f"{cnts['fail']} unresolved FAIL (CAR) + {cnts['warn']} WARN (CL) checks across Modules 01-04."
        )
    elif cnts["warn"] > 0:
        up_status = "WARN"
        up_msg = f"All 4 upstream modules present with 0 FAIL checks, but {cnts['warn']} WARN (CL) findings require VVB closure."
    else:
        up_status = "PASS"
        up_msg = "All 4 upstream modules present with 0 FAIL and 0 WARN checks."
    _add(
        "ST-05-UPSTREAM-GATE-ROLLUP",
        "Completeness & unresolved CAR/CL rollup across Modules 01-04",
        up_status,
        {
            "loaded_modules_count": len(upstream_summary["loaded_modules"]),
            "missing_modules": missing_mods,
            "upstream_fail_count": cnts["fail"],
            "upstream_warn_count": cnts["warn"],
            "upstream_pass_count": cnts["pass"],
        },
        {"fail_missing_modules_gt": 0, "fail_upstream_fail_count_gt": 0, "warn_upstream_warn_count_gt": 0},
        up_msg,
    )

    # 2. ST-05-CROSS-DOMAIN-CONTRADICTION (True multi-domain contradictions + non-compensatory red-line check)
    mineral = grid_gdf[grid_gdf["vvb_priority_tier"] != "EXCLUDED_PEAT"]
    n_min = max(1, len(mineral))
    contra_min_pct = round(100.0 * float(mineral["cross_domain_disagreement_flag"].sum()) / n_min, 2)
    green_cont_pct = round(100.0 * float(mineral["contradiction_green_on_contested"].sum()) / n_min, 2)
    parcel_apl_pct = round(100.0 * float(mineral.get("contradiction_parcel_or_apl_risk", pd.Series(False)).sum()) / n_min, 2)
    opt_sar_pct = round(100.0 * float(mineral.get("contradiction_optical_sar_div", pd.Series(False)).sum()) / n_min, 2)
    intra_eo_pct = round(100.0 * float(mineral.get("intra_eo_sensor_disagree_flag", pd.Series(False)).sum()) / n_min, 2)
    p1_min_pct = round(100.0 * float((mineral["vvb_priority_tier"] == "P1_CRITICAL").sum()) / n_min, 2)
    redline_leak_p3 = int(
        (
            mineral.get("single_domain_redline_flag", pd.Series(False, index=mineral.index)).fillna(False).astype(bool)
            & (mineral["vvb_priority_tier"] == "P3_ROUTINE")
        ).sum()
    )

    if redline_leak_p3 > 0 or contra_min_pct >= 25.0 or green_cont_pct >= 10.0:
        cd_status = "FAIL"
        cd_msg = (
            f"Significant true cross-domain contradictions across {contra_min_pct:.1f}% of mineral-soil AOI "
            f"(green EO gain on contested/monoculture/state-forest={green_cont_pct:.1f}%, parcel/APL livelihood/burn="
            f"{parcel_apl_pct:.1f}%, optical-SAR divergence={opt_sar_pct:.1f}%; separate intra-EO drift={intra_eo_pct:.1f}%, "
            f"red-line leaks to P3={redline_leak_p3}); prioritize targeted VVB field verification."
        )
    elif contra_min_pct >= 10.0:
        cd_status = "WARN"
        cd_msg = (
            f"Localized cross-domain contradictions across {contra_min_pct:.1f}% of mineral-soil AOI "
            f"(P1 critical share={p1_min_pct:.1f}%, separate intra-EO drift={intra_eo_pct:.1f}%); "
            "route VVB field plots to contradictory strata."
        )
    else:
        cd_status = "PASS"
        cd_msg = f"Low true cross-domain contradiction rate across mineral-soil AOI ({contra_min_pct:.1f}%, 0 red-line leaks to P3)."
    _add(
        "ST-05-CROSS-DOMAIN-CONTRADICTION",
        "True EO x Climate x Socio contradictions & non-compensatory red-line isolation (intra-EO drift tracked separately)",
        cd_status,
        {
            "mineral_contradiction_pct": contra_min_pct,
            "green_on_contested_pct": green_cont_pct,
            "parcel_or_apl_risk_pct": parcel_apl_pct,
            "optical_sar_divergence_pct": opt_sar_pct,
            "intra_eo_sensor_disagree_pct": intra_eo_pct,
            "mineral_p1_critical_pct": p1_min_pct,
            "single_domain_redline_leak_to_p3_count": redline_leak_p3,
        },
        {
            "warn_contradiction_pct": 10.0,
            "fail_contradiction_pct": 25.0,
            "fail_green_on_contested_pct": 10.0,
            "required_redline_leak_to_p3": 0,
        },
        cd_msg,
    )

    # 3. ST-05-WEIGHT-RANKING-SENSITIVITY (Decision-relevant pairwise extremes, P1 flips & VVB sample stability)
    min_eq_jac = float(weight_sensitivity["min_equal_top10pct_jaccard"])
    min_pair_jac = float(weight_sensitivity["min_pairwise_extreme_jaccard"])
    max_flip = float(weight_sensitivity["max_equal_p1_tier_flip_pct"])
    min_samp_jac = float(weight_sensitivity["min_vvb_sample_set_jaccard"])

    if min_eq_jac < 0.30 or max_flip > 30.0 or min_samp_jac < 0.40:
        wt_status = "FAIL"
        wt_msg = (
            f"VVB hotspot & plot selection is highly sensitive to domain weights "
            f"(equal-vs-heavy top-10% Jaccard={min_eq_jac:.3f}, pairwise extreme Jaccard={min_pair_jac:.3f}, "
            f"max P1 tier flip={max_flip:.1f}%, VVB sample-set Jaccard={min_samp_jac:.3f}); "
            "inspect individual domain conflict maps alongside composite index."
        )
    elif min_eq_jac < 0.50 or max_flip > 15.0 or min_samp_jac < 0.60:
        wt_status = "WARN"
        wt_msg = (
            f"Moderate domain-weight sensitivity in hotspot & plot selection "
            f"(equal-vs-heavy top-10% Jaccard={min_eq_jac:.3f}, pairwise extreme Jaccard={min_pair_jac:.3f}, "
            f"max P1 tier flip={max_flip:.1f}%, VVB sample-set Jaccard={min_samp_jac:.3f}); "
            "report domain-specific scores alongside composite."
        )
    else:
        wt_status = "PASS"
        wt_msg = (
            f"VVB hotspot ranking & plot selection are stable across weight perturbations "
            f"(top-10% Jaccard={min_eq_jac:.3f}, max P1 flip={max_flip:.1f}%, sample Jaccard={min_samp_jac:.3f})."
        )
    _add(
        "ST-05-WEIGHT-RANKING-SENSITIVITY",
        "Pairwise weight-perturbation stability of top-10% hotspots, P1 tier flips & 30-plot VVB sample set",
        wt_status,
        {
            "min_equal_top10pct_jaccard": min_eq_jac,
            "min_pairwise_extreme_jaccard": min_pair_jac,
            "min_pairwise_extreme_rho": weight_sensitivity["min_pairwise_extreme_rho"],
            "max_equal_p1_tier_flip_pct": max_flip,
            "min_vvb_sample_set_jaccard": min_samp_jac,
        },
        {
            "warn_min_equal_jaccard": 0.50,
            "fail_min_equal_jaccard": 0.30,
            "warn_max_p1_flip_pct": 15.0,
            "fail_max_p1_flip_pct": 30.0,
            "warn_min_sample_jaccard": 0.60,
            "fail_min_sample_jaccard": 0.40,
        },
        wt_msg,
    )

    # 4. ST-05-PROVENANCE-INTEGRITY (Manifest + direct spatial inputs + upstream completeness + git hygiene)
    manifest_ok = bool(audit_manifest["config_lineage"]["data_manifest_verified"])
    manifest_sha = audit_manifest["config_lineage"].get("data_manifest_sha256")
    mismatches = upstream_summary["project_id_mismatches"]
    missing_direct = [
        d["input_id"] for d in audit_manifest.get("direct_inputs", []) if d.get("source_mode") == "missing"
    ]
    git_sha = str(audit_manifest.get("git_commit_sha", "unknown"))
    git_dirty = audit_manifest.get("git_dirty")

    if (not manifest_ok) or (manifest_sha is None) or mismatches or missing_mods or missing_direct:
        prov_status = "FAIL"
        prov_msg = (
            f"Provenance verification failed: data_manifest_verified={manifest_ok}, "
            f"missing_modules={missing_mods}, missing_direct_inputs={missing_direct}, "
            f"project_id_mismatches={len(mismatches)}."
        )
    elif git_sha == "unknown" or git_dirty is True:
        prov_status = "WARN"
        prov_msg = (
            f"Bundled data/manifest.json & {len(audit_manifest.get('direct_inputs', []))} direct spatial inputs "
            f"passed SHA-256 verification (0 errors), but git working tree is dirty/uncommitted "
            f"(git_sha={git_sha[:8]}, git_dirty={git_dirty}); commit code/config before formal VVB freeze."
        )
    else:
        prov_status = "PASS"
        prov_msg = (
            f"Full VCS-v5-dMRV-Lineage verified (0 manifest errors, clean git SHA {git_sha[:8]}, "
            f"all {len(upstream_summary['loaded_modules'])} upstream modules & direct inputs hashed)."
        )
    _add(
        "ST-05-PROVENANCE-INTEGRITY",
        "VCS-v5-dMRV-Lineage: SHA-256 data manifest, direct spatial inputs, upstream parity & clean git commit",
        prov_status,
        {
            "data_manifest_verified": manifest_ok,
            "data_manifest_errors_count": len(audit_manifest["config_lineage"]["data_manifest_verification_errors"]),
            "missing_modules_count": len(missing_mods),
            "missing_direct_inputs": missing_direct,
            "project_id_mismatches_count": len(mismatches),
            "git_commit_sha": git_sha,
            "git_dirty": git_dirty,
        },
        {
            "required_manifest_errors": 0,
            "required_missing_modules": 0,
            "required_missing_direct_inputs": 0,
            "required_project_id_mismatches": 0,
            "warn_git_dirty_or_unknown": True,
        },
        prov_msg,
    )

    # 5. ST-05-ISSUANCE-READINESS-GATE (Dynamically driven from Modules 01-04 - zero silent overclaiming!)
    loaded_reps = upstream_summary["loaded_reports"]
    stat_ub = uncertainty_budget["statistical_uncertainty_vm0047"]
    blockers: list[str] = []

    if missing_mods:
        blockers.append(f"Missing upstream modules: {missing_mods}.")
    if cnts["fail"] > 0:
        blockers.append(f"{cnts['fail']} unresolved FAIL (CAR) findings across Modules 01-04.")
    if upstream_summary["inherited_portfolio_compliance_level"] != "audit_ready":
        blockers.append(
            f"Portfolio compliance ceiling is '{upstream_summary['inherited_portfolio_compliance_level']}' (not 'audit_ready')."
        )
    m01_rep = loaded_reps.get("01_boundaries_eligibility")
    if m01_rep is not None:
        elig_ha = _finite_float(m01_rep.get("claim", {}).get("metrics", {}).get("eligible_mineral_arr_ha"))
        if elig_ha is None or elig_ha <= 0.0:
            blockers.append(
                f"Module 01 eligible mineral-soil ARR area is {elig_ha} ha (must be > 0 ha after peatland & 10-yr eligibility gates)."
            )
    if stat_ub.get("olofsson_reference_source") != "independent_field_or_highres":
        blockers.append(
            f"Module 02 Olofsson accuracy uses '{stat_ub.get('olofsson_reference_source')}' (requires 'independent_field_or_highres')."
        )
    if stat_ub.get("status") != "computed":
        blockers.append(
            f"VM0047 v1.1 Sec. 8.5.1 Eq. (28) UNC_t not computed (Module 02 status '{stat_ub.get('status')}'): "
            "field-plot carbon stock change is required."
        )
    if not bool(stat_ub.get("removals_creditable_under_eq32", False)):
        blockers.append(
            f"VM0047 performance benchmark PB_t = {stat_ub.get('performance_benchmark_pb_t')} "
            f"(pathway '{stat_ub.get('performance_benchmark_pathway')}', status "
            f"'{stat_ub.get('performance_benchmark_status')}'): Eq. (32) credits no removals unless PB_t < 1."
        )
    if uncertainty_budget["permanence_buffer_nprt_separate"]["official_buffer_withholding_pct"] is None:
        blockers.append("Official AFOLU NPRT (Procedure v5.0) buffer withholding must be scored on the live Verra Project Hub Calculator.")
    if uncertainty_budget["leakage_deduction_vmd0054_separate"]["official_vmd0054_leakage_deduction_pct"] is None:
        blockers.append("Official VMD0054 foregone-production leakage deduction has not been quantified via ground household surveys.")

    # Dynamically check Module 04 FPIC/customary safeguard blind spot
    m04_rep = loaded_reps.get("04_socioeconomic_safeguards")
    if m04_rep is None:
        blockers.append("Module 04 safeguards report missing (BPN/BRWA/FPIC unverified).")
    else:
        fpic_chk = next(
            (
                c
                for c in m04_rep.get("stress_test", {}).get("checks", [])
                if c.get("check_id") == "ST-04-CUSTOMARY-FPIC-BLIND-SPOT"
            ),
            None,
        )
        obs_fpic = fpic_chk.get("observed_value", {}) if fpic_chk is not None else {}
        missing_pillars = int(obs_fpic.get("missing_safeguard_pillars_count", 1))
        missing_list = obs_fpic.get("missing_safeguard_pillars") or []
        if missing_pillars > 0:
            pillars_desc = ", ".join(missing_list) if missing_list else "BRWA/SK Hutan Adat, BPN titles, documented FPIC"
            blockers.append(
                f"Module 04 reports {missing_pillars} missing ground safeguard pillar(s): {pillars_desc}."
            )

    iss_status = "FAIL" if blockers else "PASS"
    iss_msg = (
        f"NOT ISSUANCE-READY ({len(blockers)} prerequisite gate(s) open): "
        "dMRV outputs remain screening/forensic decision support until all eligibility, ground calibration, "
        "independent reference, Verra Project Hub NPRT, VMD0054, and FPIC gates close."
        if blockers
        else "All programmatic issuance-readiness gates passed (subject to accredited VVB validation/verification)."
    )
    _add(
        "ST-05-ISSUANCE-READINESS-GATE",
        "Verra VCS v5 issuance-readiness gate preventing proxy-as-compliance overclaiming",
        iss_status,
        {
            "inherited_compliance_level": upstream_summary["inherited_portfolio_compliance_level"],
            "open_issuance_blockers_count": len(blockers),
            "open_issuance_blockers": blockers,
        },
        {"required_open_issuance_blockers": 0},
        iss_msg,
    )

    # 6. ST-05-VVB-SAMPLING-COVERAGE (Efficiency >=1.0x required, peat-edge auger check, spatial dispersion!)
    tiers = sampling_summary["by_tier"]
    srs = sampling_summary["srs_comparison"]
    eff = srs.get("p1_capture_efficiency_vs_srs")
    p1_share_pct = float(srs.get("mineral_p1_share_pct", 0.0))
    realized_sp = sampling_summary.get("min_spacing_realized_m")
    req_sp = float(sampling_summary.get("min_spacing_requested_m", 500.0))
    auger_cnt = int(sampling_summary.get("peat_edge_auger_samples", 0))
    edge_cells_exist = int(
        mineral.get("near_peat_edge_250m", pd.Series(False, index=mineral.index)).fillna(False).sum()
    ) > 0
    ctrl_cells_exist = int(
        mineral.get("has_matched_control_plot", pd.Series(False, index=mineral.index)).fillna(False).sum()
    ) > 0
    ctrl_cnt = int(sampling_summary.get("matched_control_samples", 0))
    quads_cov = int(sampling_summary.get("mineral_quadrants_covered", 0))

    all_tiers_hit = all(tiers.get(t, 0) >= 1 for t in ("P1_CRITICAL", "P2_ELEVATED", "P3_ROUTINE"))
    spacing_ok = realized_sp is None or realized_sp >= (req_sp - 1.0)
    auger_ok = (not edge_cells_exist) or (auger_cnt >= 1)
    ctrl_ok = (not ctrl_cells_exist) or (ctrl_cnt >= 1)

    if (
        (not spacing_ok)
        or sampling_summary["selected_samples"] < 3
        or (eff is not None and eff < 1.0)
        or (not auger_ok)
    ):
        smp_status = "FAIL"
        smp_msg = (
            f"VVB sampling plan failed coverage/efficiency gate (selected={sampling_summary['selected_samples']}, "
            f"min_spacing={realized_sp} m, P1 efficiency={eff}x vs SRS [deficit if <1.0x], "
            f"peat-edge auger plots={auger_cnt}, matched-control plots={ctrl_cnt})."
        )
    elif (not all_tiers_hit) or (not ctrl_ok) or (eff is not None and eff < 1.5) or p1_share_pct > 35.0 or quads_cov < 3:
        smp_status = "WARN"
        smp_msg = (
            f"VVB sampling plan covers {sampling_summary['selected_samples']} plots ({tiers}; "
            f"P1 efficiency={eff}x vs SRS; mineral P1 prevalence={p1_share_pct:.1f}%; "
            f"peat-edge auger={auger_cnt}, matched-control={ctrl_cnt}, quadrants={quads_cov}/4)."
        )
    else:
        smp_status = "PASS"
        smp_msg = (
            f"Risk-based VVB sampling plan covers all 3 tiers ({tiers}) across {quads_cov}/4 mineral quadrants "
            f"with {realized_sp} m min spacing, {eff}x higher P1-critical capture efficiency than SRS "
            f"(P1 prevalence={p1_share_pct:.1f}%), {auger_cnt} peat-edge soil-auger plot(s), and "
            f"{ctrl_cnt} matched-control verification plot(s)."
        )
    _add(
        "ST-05-VVB-SAMPLING-COVERAGE",
        "Risk-based VVB field-verification stratification, spacing, peat-edge auger, control audit & SRS efficiency",
        smp_status,
        {
            "selected_samples": sampling_summary["selected_samples"],
            "by_tier": tiers,
            "mineral_p1_share_pct": p1_share_pct,
            "min_spacing_realized_m": realized_sp,
            "p1_capture_efficiency_vs_srs": eff,
            "peat_edge_auger_samples": auger_cnt,
            "matched_control_samples": ctrl_cnt,
            "project_parcel_samples": sampling_summary["project_parcel_samples"],
            "external_landscape_samples": sampling_summary["external_landscape_samples"],
            "mineral_quadrants_covered": quads_cov,
        },
        {
            "min_spacing_m": req_sp,
            "fail_p1_efficiency_lt": 1.0,
            "warn_p1_efficiency_lt": 1.5,
            "warn_mineral_p1_share_gt_pct": 35.0,
            "require_all_three_tiers": True,
            "require_peat_edge_auger_when_present": True,
            "warn_quadrants_lt": 3,
        },
        smp_msg,
    )

    return checks, flags
