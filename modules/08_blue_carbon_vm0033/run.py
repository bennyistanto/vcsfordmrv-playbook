"""CLI & Python orchestrator for Module 08: Coastal Blue Carbon (VM0033 v2.1) + CCB Gold + SD VISta.

Runs offline against `data/aois/kenya_vm0033_ccb/` (Kwale / Gazi Bay, Kenya, `EPSG:32737` UTM Zone 37S)
using open global datasets only (`GlobalFallback` mode: no Indonesian national files required):
1. Builds an AOI-clipped 250 m coastal lattice (`EPSG:32737`) sampling ESA WorldCover v200 (class 95
   Mangroves, 80 Water, 50 Built-up), Global Mangrove Watch v3 extent 1996 and 2020 (loss mask), the USGS 2000
   global mangrove map (Giri et al. 2011; cross-check only), JRC Global Surface Water occurrence,
   HLS optical Combined Mangrove Recognition Index (`CMRI = NDVI - NDWI`), linear-power Sentinel-1 VH,
   Google GEM-15 + COPDEM (`EGM2008`) coastal elevation & inland slope, and WorldPop 2024 Kenya density.
2. Evaluates 4 SYNTHETIC Kwale diagnostic strata (`KENYA-BC-01`..`04`, hand-drawn boxes, not project
   boundaries): Gazi Bay, Kinondo / Msambweni coastal edge, Funzi Bay, and the Ukunda / Diani edge. The Gazi Bay
   box is NOT the boundary of the Mikoko Pamoja project.
3. Computes screening-only VM0033 v2.1 restoration budgets (Eq. 33 soil default gated by an assumed crown-cover
   trajectory, 25% placeholder allochthonous deduction, Eq. 60 saline CH4 vs IPCC Table 4.14 brackish CH4
   sensitivity), coastal squeeze
   vulnerability under +0.48 m 2065 sea-level rise, and 2040-2079 CCKP CMIP6 Kenya extremes.
4. Emits strict RFC-8259 JSON Twin-Track outputs (`twin_track_report.json` validated against
   `stress_test_schema.json`) and web bundles under `docs/data/kenya_vm0033_ccb/`.

NOTE (`screening_proxy` ONLY):
- Satellite mangrove extent & default factors NEVER substitute for field soil cores, crown-cover mapping,
  allochthonous mineral-sediment testing, porewater salinity logs, local allometric plots, KFS CFA
  co-management agreements, or verified SD VISta household impact surveys.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for extra_path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import distance_transform_edt
from shapely.geometry import box

from vcsdmrv.projects import load_project_context
from vcsdmrv.schemas import build_twin_track_envelope


def _load_bc():
    path = Path(__file__).resolve().parent / "blue_carbon_vm0033.py"
    spec = importlib.util.spec_from_file_location("blue_carbon_vm0033", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


bc = _load_bc()


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _sample_raster_crs_safe(
    raster_path: Path,
    pts_gdf: gpd.GeoDataFrame,
    indexes: list[int],
) -> tuple[np.ndarray, float | int | None]:
    with rasterio.open(raster_path) as src:
        pts_in_src = pts_gdf.to_crs(src.crs) if str(pts_gdf.crs) != str(src.crs) else pts_gdf
        coords = list(zip(pts_in_src.geometry.x.values, pts_in_src.geometry.y.values))
        vals = np.array(list(src.sample(coords, indexes=indexes)), dtype=float)
        return vals, src.nodata


def _build_default_kwale_strata() -> gpd.GeoDataFrame:
    """Four SYNTHETIC Kwale diagnostic strata (hand-drawn boxes; none is a project boundary)."""
    specs = [
        (
            "KENYA-BC-01",
            "Gazi_Bay_Synthetic_Box",
            "Synthetic box over Gazi Bay creeks and the Kidogoweni estuary (NOT the Mikoko Pamoja project boundary); tests brackish salinity CH4 & tidal aliasing.",
            39.495, -4.448, 39.535, -4.408,
        ),
        (
            "KENYA-BC-02",
            "Kinondo_Msambweni_Coastal_Squeeze",
            "Synthetic box over the Msambweni / Kinondo coastal fringe; tests 2065 sea-level rise coastal squeeze & SD VISta community reach.",
            39.465, -4.495, 39.505, -4.455,
        ),
        (
            "KENYA-BC-03",
            "Funzi_Bay_Southern_Mangrove_Delta",
            "Synthetic box over the Funzi Bay intertidal basin & mudflats; tests VM0033 restorable tidal-flat potential & allochthonous deduction.",
            39.425, -4.545, 39.468, -4.502,
        ),
        (
            "KENYA-BC-04",
            "Ukunda_Diani_Northern_Edge",
            "Synthetic box over the Ukunda / Diani coastal edge; tests GlobalFallback tenure blind spots & built-up landward barrier.",
            39.535, -4.405, 39.575, -4.365,
        ),
    ]
    return gpd.GeoDataFrame(
        {
            "parcel_id": [s[0] for s in specs],
            "stratum_name": [s[1] for s in specs],
            "diagnostic_role": [s[2] for s in specs],
        },
        geometry=[box(s[3], s[4], s[5], s[6]) for s in specs],
        crs="EPSG:4326",
    )


def _summarize_cckp_kenya(cckp: pd.DataFrame) -> dict[str, Any]:
    """Extract 2040-2059 & 2060-2079 World Bank CCKP CMIP6 deltas for Kwale County, Kenya."""
    def _get(var: str, scen: str, period: str, stat: str = "median") -> float:
        s = cckp[
            (cckp["variable"] == var)
            & (cckp["scenario"] == scen)
            & (cckp["period"] == period)
            & (cckp["statistic"] == stat)
        ]["value"]
        if s.empty:
            raise KeyError(f"Missing CCKP record for ({var}, {scen}, {period}, {stat}).")
        return float(s.iloc[0])

    def _delta(var: str, scen: str, period: str) -> float:
        return round(_get(var, scen, period, "median") - _get(var, "historical", "1995-2014", "median"), 2)

    hd35_4059 = _delta("hd35", "ssp585", "2040-2059")
    hd35_6079 = _delta("hd35", "ssp585", "2060-2079")
    cdd_4059 = _delta("cdd", "ssp585", "2040-2059")
    cdd_6079 = _delta("cdd", "ssp585", "2060-2079")
    tas_4059 = _delta("tas", "ssp585", "2040-2059")
    tas_6079 = _delta("tas", "ssp585", "2060-2079")
    rx5_6079 = _delta("rx5day", "ssp585", "2060-2079")
    return {
        "ssp245_2040_2059_hd35_delta_days": _delta("hd35", "ssp245", "2040-2059"),
        "ssp585_2040_2059_hd35_delta_days": hd35_4059,
        "ssp585_2060_2079_hd35_delta_days": hd35_6079,
        "ssp585_horizon_2040_2079_hd35_delta_days": round(max(hd35_4059, hd35_6079), 2),
        "ssp585_2040_2059_tas_delta_c": tas_4059,
        "ssp585_2060_2079_tas_delta_c": tas_6079,
        "ssp585_2040_2059_cdd_delta_days": cdd_4059,
        "ssp585_2060_2079_cdd_delta_days": cdd_6079,
        "ssp585_horizon_2040_2079_cdd_delta_days": round(max(cdd_4059, cdd_6079), 2),
        "ssp585_2060_2079_rx5day_delta_mm": rx5_6079,
    }


def _soilgrids_kenya(catalog) -> dict | None:
    """SoilGrids 2.0 diagnostic over the AOI box and inside the GMW v4.1.12 2025 mangrove extent.

    Status-neutral context only: SoilGrids is a global 250 m model and has not been compared here with
    Kenyan mangrove soil cores, so no number from it enters the VM0033 budget.
    """
    from vcsdmrv.soilgrids import soilgrids_diagnostic

    sg = Path(catalog.resolve("soilgrids_v2", resolution_order=["bundled"]).uri)
    if not sg.exists():
        return None
    gmw = _gmw_v4112_layers(catalog)
    zone = gmw[gmw["year"] == 2025] if gmw is not None and not gmw.empty else None
    return soilgrids_diagnostic(sg, zone_gdf=zone, zone_label="gmw_2025_mangrove")


def _gmw_v4112_layers(catalog) -> gpd.GeoDataFrame | None:
    """Bundled Global Mangrove Watch v4.1.12 polygons (column `year`), or None when this AOI does not bundle them."""
    if "gmw_v4112_extent" not in catalog.dataset_ids:
        return None
    path = Path(catalog.resolve("gmw_v4112_extent", resolution_order=["bundled"]).uri)
    return gpd.read_parquet(path) if path.exists() else None


def _independent_mangrove_maps(catalog, aoi_wgs, metric_crs: str, equal_area_crs: str) -> list[dict[str, Any]]:
    """Mangrove area inside the AOI and distance to the nearest mapped mangrove, per independent GMW map."""
    maps: list[dict[str, Any]] = []
    aoi = gpd.GeoSeries([aoi_wgs], crs="EPSG:4326")
    gmw4 = _gmw_v4112_layers(catalog)
    if gmw4 is not None:
        latest = int(gmw4["year"].max())
        g = gmw4[gmw4["year"] == latest]
        if g.empty:
            maps.append({"map": f"GMW v4.1.12 {latest}", "mangrove_ha": 0.0, "nearest_mangrove_km": None})
        else:
            inside = float(g.to_crs(equal_area_crs).intersection(aoi.to_crs(equal_area_crs).iloc[0]).area.sum()) / 10_000.0
            dist = float(g.to_crs(metric_crs).distance(aoi.to_crs(metric_crs).iloc[0]).min()) / 1000.0
            maps.append({"map": f"GMW v4.1.12 {latest}", "mangrove_ha": inside, "nearest_mangrove_km": 0.0 if inside > 0 else dist})
    if "gmw_v3_2020_near_aoi" in catalog.dataset_ids:
        gmw_path = Path(catalog.resolve("gmw_v3_2020_near_aoi", resolution_order=["bundled"]).uri)
        with rasterio.open(gmw_path) as gsrc:
            m = gsrc.read(1) == 1
            aoi_g = aoi.to_crs(gsrc.crs).iloc[0]
            rr, cc = np.nonzero(m)
            xs, ys = rasterio.transform.xy(gsrc.transform, rr, cc)
            px_ha_g = abs(gsrc.res[0] * gsrc.res[1]) / 10_000.0
        ha, km = 0.0, None
        if len(rr):
            pts_g = gpd.GeoSeries(gpd.points_from_xy(xs, ys))  # same projected CRS as aoi_g
            inside_mask = pts_g.within(aoi_g).to_numpy()
            ha = float(inside_mask.sum()) * px_ha_g
            km = 0.0 if inside_mask.any() else float(pts_g.distance(aoi_g).min()) / 1000.0
        maps.append({"map": "GMW v3 2020 (30 m raster)", "mangrove_ha": ha, "nearest_mangrove_km": km})
    return maps


def _rasterize_gmw_year(gmw4: gpd.GeoDataFrame, year: int, shape, transform, crs) -> np.ndarray:
    """Rasterize one GMW v4.1.12 year onto a raster grid (pixel-centre rule)."""
    from rasterio.features import rasterize

    g = gmw4[gmw4["year"] == year].to_crs(crs)
    if g.empty:
        return np.zeros(shape, dtype=bool)
    return rasterize(((geom, 1) for geom in g.geometry), out_shape=shape, transform=transform, fill=0, dtype="uint8").astype(bool)


def _run_gate0_only(ctx, catalog, cfg: dict[str, Any], out_dir: Path, export_web: bool) -> dict[str, Any]:
    """Gate 0 only (e.g. inland Jambi, Chapter 08): decide VM0033 applicability from bundled land cover and coast distance."""
    bc = _load_bc()
    bc_params = cfg.get("blue_carbon_parameters", {})
    aoi_wgs = box(*ctx.bbox_wgs84)
    aoi_ea = gpd.GeoSeries([aoi_wgs], crs="EPSG:4326").to_crs(ctx.equal_area_crs).iloc[0]
    aoi_ea_ha = float(aoi_ea.area / 10_000.0)

    lc_path = Path(catalog.resolve("klhk_landcover_2024", resolution_order=["bundled"]).uri)
    lc = gpd.read_parquet(lc_path).to_crs(ctx.equal_area_crs)
    lc = lc[lc.intersects(aoi_ea)].copy()
    lc["geometry"] = lc.geometry.intersection(aoi_ea)
    lc["ha"] = lc.geometry.area / 10_000.0
    code_col, name_col = "ID_Penutu4", "KELAS_PL"
    by_class = (
        lc.groupby([code_col, name_col])["ha"].sum().reset_index().sort_values("ha", ascending=False)
    )
    landcover_by_class = [
        {"klhk_code": int(r[code_col]), "class_name": str(r[name_col]), "area_ha": round(float(r["ha"]), 1),
         "share_pct": round(100.0 * float(r["ha"]) / aoi_ea_ha, 2)}
        for _, r in by_class.iterrows()
    ]
    codes = lc[code_col].astype(int)
    mangrove_ha = float(lc.loc[codes.isin(list(bc.KLHK_MANGROVE_CODES)), "ha"].sum())
    pond_ha = float(lc.loc[codes == bc.KLHK_AQUACULTURE_POND_CODE, "ha"].sum())
    lc_covered_ha = float(lc["ha"].sum())

    coast_cfg = bc_params.get("coastline", {})
    coast_km = None
    coast_src = "not available"
    coast_path = REPO_ROOT / str(coast_cfg.get("source_path", ""))
    if coast_cfg.get("source_path") and coast_path.exists():
        from shapely.ops import unary_union

        land = gpd.read_file(coast_path).to_crs(ctx.local_metric_crs)
        merged = unary_union(land.geometry.buffer(50.0))  # close sliver gaps between simplified province polygons
        parts = list(getattr(merged, "geoms", [merged]))
        aoi_m = gpd.GeoSeries([aoi_wgs], crs="EPSG:4326").to_crs(ctx.local_metric_crs).iloc[0]
        coast_km = min(aoi_m.distance(g.exterior) for g in parts) / 1000.0  # exteriors only: interior holes are slivers
        coast_src = str(coast_cfg.get("description", coast_cfg["source_path"]))

    # Independent mangrove maps (Global Mangrove Watch) when the catalog bundles them.
    indep_maps = _independent_mangrove_maps(catalog, aoi_wgs, ctx.local_metric_crs, ctx.equal_area_crs)

    gate, check, flag = bc.evaluate_vm0033_gate0(
        independent_maps=indep_maps,
        mangrove_ha=mangrove_ha,
        aquaculture_pond_ha=pond_ha,
        coast_distance_km=coast_km,
        coast_tolerance_km=float(coast_cfg.get("tolerance_km", 5.0)),
        min_coast_distance_km=float(bc_params.get("gate0_min_coast_distance_km", 10.0)),
        land_cover_source="KLHK national land cover 2024 (bundled klhk_landcover_2024), clipped to the AOI in EPSG:6933",
        coastline_source=coast_src,
    )
    limits_check = {
        "check_id": "ST-08-GATE0-EVIDENCE-LIMITS",
        "attack_vector": "Treating a land-cover and coast-distance screen as proof that no tidal influence exists",
        "status": "WARN",
        "observed_value": {
            "land_cover_covered_share_pct": round(100.0 * lc_covered_ha / aoi_ea_ha, 2),
            "coast_tolerance_km": gate["coast_tolerance_km"],
            "not_assessed": gate["not_assessed"],
        },
        "threshold": {"tide_and_salinity_survey_required_to_overturn": True},
        "interpretation": (
            "Gate 0 relies on a national land-cover map (minimum mapping unit applies), Global Mangrove Watch v3 2020 where bundled, and a simplified province coastline. "
            "It does not measure river tidal reach or salinity. The block holds for mapped evidence only."
        ),
    }
    checks = [check, limits_check]
    flags = [f for f in [flag] if f]

    envelope = build_twin_track_envelope(
        module_id="08_blue_carbon_vm0033",
        project_id=ctx.project_id,
        compliance_level="screening_proxy",
        verra_clauses=["VCS-v5-VM0033-v2.1-Applicability-Screen-Gate0", "CCB-v3.1-Gold-Target-Unverified", "SD-VISta-v1.0-Target-Unverified"],
        claim_summary=(
            f"Gate 0 on {aoi_ea_ha:,.0f} ha ({ctx.aoi_id}): KLHK 2024 land cover maps {mangrove_ha:,.1f} ha mangrove and "
            f"{pond_ha:,.1f} ha aquaculture ponds; nearest coast {('%.1f km' % coast_km) if coast_km is not None else 'not measured'}. "
            f"Outcome: {gate['outcome']}. No VM0033 carbon budget is computed."
        ),
        claim_metrics=_sanitize_json({
            "aoi_summary": {"aoi_id": ctx.aoi_id, "aoi_area_ha": round(aoi_ea_ha, 1), "land_cover_covered_ha": round(lc_covered_ha, 1)},
            "vm0033_gate0": gate,
            "landcover_by_class": landcover_by_class,
        }),
        assumptions=[
            "NOTE (Gate 0 evidence): mangrove in KLHK 2024 land cover or in any independent map (Global Mangrove Watch v4.1.12 2025 polygons, Zenodo; GMW v3 2020, 30 m, GEE) opens the gate.",
            "NOTE (Gate 0 rule): the 0 ha mangrove/pond test and the minimum coast distance are playbook screening choices, not Verra text.",
            f"NOTE (Coastline): {coast_src}; distance accurate to about +/- {gate['coast_tolerance_km']:.0f} km.",
            "NOTE (CCB / SD VISta): village co-benefit screening for this AOI comes from Module 04 (BPS PODES 2024 villages), not from this gate.",
        ],
        stress_checks=_sanitize_json(checks),
        vvb_priority_flags=flags,
        validate=True,
    )
    report_path = out_dir / "twin_track_report.json"
    report_path.write_text(json.dumps(_sanitize_json(envelope), indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if export_web:
        sub = cfg.get("data_mode", {}).get("web_export_subdir", ctx.aoi_id)
        web_dir = REPO_ROOT / "docs" / "data" / sub
        web_dir.mkdir(parents=True, exist_ok=True)
        (web_dir / "bc_gate_summary.json").write_text(
            json.dumps(_sanitize_json({"project_id": ctx.project_id, "aoi_id": ctx.aoi_id, "bbox_wgs84": list(ctx.bbox_wgs84), "twin_track": envelope}), allow_nan=False),
            encoding="utf-8",
        )
    return {
        "project_id": ctx.project_id,
        "mode": "gate0_only",
        "overall_status": envelope["stress_test"]["overall_status"],
        "gate0_outcome": gate["outcome"],
        "mangrove_ha": gate["mangrove_ha"],
        "aquaculture_pond_ha": gate["aquaculture_pond_ha"],
        "coast_distance_km": gate["coast_distance_km"],
        "report_path": str(report_path),
    }


def run_module_08(config_path: Path, export_web: bool = True) -> dict[str, Any]:
    """Execute Module 08 (Kwale / Gazi Bay, Kenya Coastal Blue Carbon VM0033 + CCB + SD VISta) offline."""
    ctx = load_project_context(config_path, repo_root=REPO_ROOT)
    catalog = ctx.load_catalog(load_env_file=False)
    cfg = ctx.raw_config
    bc_params = cfg.get("blue_carbon_parameters", {})
    out_dir = ctx.outputs_dir / "08_blue_carbon_vm0033"
    out_dir.mkdir(parents=True, exist_ok=True)
    if bc_params.get("run_mode") == "gate0_only":
        return _run_gate0_only(ctx, catalog, cfg, out_dir, export_web)

    def _res(ds_id: str) -> Path:
        return Path(catalog.resolve(ds_id, resolution_order=["bundled"]).uri)

    mw_path = _res("mangrove_extent_and_water")
    hls_path = _res("hls_optical_merged")
    s1_path = _res("sentinel1_sar_rtc")
    gem15_path = _res("topography_gem15_copdem")
    wp_path = _res("worldpop_population_2024")
    hist = pd.read_parquet(_res("climate_historical_fire"))
    cckp = pd.read_parquet(_res("climate_cmip6_cckp"))

    aoi_wgs = box(*ctx.bbox_wgs84)
    aoi_m = gpd.GeoSeries([aoi_wgs], crs="EPSG:4326").to_crs(ctx.local_metric_crs).iloc[0]
    aoi_ea = gpd.GeoSeries([aoi_wgs], crs="EPSG:4326").to_crs(ctx.equal_area_crs).iloc[0]
    aoi_ea_ha = float(aoi_ea.area / 10_000.0)

    # 1. Compute exact 30 m mangrove extent & 2000->2021 change directly from native 30 m mangrove_water_stack.tif
    with rasterio.open(mw_path) as src:
        wc = src.read(1)
        m2000 = src.read(2)
        gsw = src.read(3)
        _names = list(src.descriptions)
        has_gmw = "gmw_v3_1996" in _names and "gmw_v3_2020" in _names
        gmw_idx = (_names.index("gmw_v3_1996") + 1, _names.index("gmw_v3_2020") + 1) if has_gmw else None
        g96 = src.read(gmw_idx[0]) == 1 if has_gmw else None
        g20 = src.read(gmw_idx[1]) == 1 if has_gmw else None
        mw_transform, mw_crs, mw_shape = src.transform, src.crs, (src.height, src.width)
        # GMW v4.1.12 (Zenodo, annual 1985-2025) replaces v3 as the loss mask when bundled: 1996 -> latest year.
        gmw4 = _gmw_v4112_layers(catalog)
        has_gmw4 = gmw4 is not None and {1996, 2020}.issubset(set(gmw4["year"].unique()))
        gmw4_last = int(gmw4["year"].max()) if has_gmw4 else None
        v4_96 = _rasterize_gmw_year(gmw4, 1996, mw_shape, mw_transform, mw_crs) if has_gmw4 else None
        v4_20 = _rasterize_gmw_year(gmw4, 2020, mw_shape, mw_transform, mw_crs) if has_gmw4 else None
        v4_last = _rasterize_gmw_year(gmw4, gmw4_last, mw_shape, mw_transform, mw_crs) if has_gmw4 else None
        px_ha = abs(src.res[0] * src.res[1]) / 10_000.0
        # Normalize 30 m pixel area to exact EPSG:6933 AOI area
        scale_ea = aoi_ea_ha / max(wc.size * px_ha, 1e-6)
        px_ha_ea = px_ha * scale_ea

        is_m21 = wc == 95
        is_m00 = m2000 == 1
        is_water = (wc == 80) | (gsw >= 75)
        is_built = wc == 50
        # Restorable intertidal zone: mangrove lost between two same-method epochs (GMW v3 1996 -> 2020, audit
        # DP-16) and not mangrove or built-up in WorldCover 2021, OR WorldCover herbaceous wetland (90).
        # The USGS 2000 (Landsat) vs WorldCover 2021 (Sentinel) difference is kept only as a cross-check: it mixes
        # sensor and class-definition differences with real change.
        is_lost_00_21 = is_m00 & (~is_m21) & (~is_built)
        is_lost_gmw3 = (g96 & (~g20) & (~is_m21) & (~is_built)) if has_gmw else None
        if has_gmw4:
            is_lost_gmw = v4_96 & (~v4_last) & (~is_m21) & (~is_built)
        elif has_gmw:
            is_lost_gmw = is_lost_gmw3
        else:
            is_lost_gmw = is_lost_00_21
        is_wetland_90 = wc == 90

        mangrove_2021_ha = float(is_m21.sum()) * px_ha_ea
        mangrove_2000_ha = float(is_m00.sum()) * px_ha_ea
        mangrove_lost_ha = float(is_lost_00_21.sum()) * px_ha_ea
        gmw_1996_ha = float(g96.sum()) * px_ha_ea if has_gmw else None
        gmw_2020_ha = float(g20.sum()) * px_ha_ea if has_gmw else None
        gmw_lost_ha = float(is_lost_gmw.sum()) * px_ha_ea
        gmw3_lost_ha = float(is_lost_gmw3.sum()) * px_ha_ea if has_gmw else None
        gmw4_ha = (
            {str(y): round(float(a.sum()) * px_ha_ea, 1) for y, a in ((1996, v4_96), (2020, v4_20), (gmw4_last, v4_last))}
            if has_gmw4 else None
        )
        gmw4_lost_1996_2020_ha = float((v4_96 & (~v4_20) & (~is_m21) & (~is_built)).sum()) * px_ha_ea if has_gmw4 else None
        wetland_restorable_ha = float((is_lost_gmw | is_wetland_90).sum()) * px_ha_ea
        if has_gmw4:
            loss_method = f"GMW v4.1.12 1996 -> {gmw4_last} (same method), minus WorldCover 2021 mangrove and built-up"
        elif has_gmw:
            loss_method = "GMW v3 1996 -> 2020 (same method), minus WorldCover 2021 mangrove and built-up"
        else:
            loss_method = "USGS 2000 vs WorldCover 2021 (cross-sensor fallback; GMW bands not staged)"
        built_up_ha = float(is_built.sum()) * px_ha_ea

    # 2. Build AOI-clipped 250 m coastal lattice (`EPSG:32737`, UTM 37S) for coastal squeeze, SLR & web X-Ray
    cell_size_m = 250.0
    minx, miny, maxx, maxy = aoi_m.bounds
    origin_x = math.floor(minx / cell_size_m) * cell_size_m
    top_y = math.ceil(maxy / cell_size_m) * cell_size_m
    nx = int(math.ceil((maxx - origin_x) / cell_size_m))
    ny = int(math.ceil((top_y - miny) / cell_size_m))

    xs = origin_x + (np.arange(nx) + 0.5) * cell_size_m
    ys = top_y - (np.arange(ny) + 0.5) * cell_size_m
    xx, yy = np.meshgrid(xs, ys)
    r_idx, c_idx = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")

    pts = gpd.GeoDataFrame(
        {
            "cell_id": [f"KEN_{r:03d}_{c:03d}" for r, c in zip(r_idx.ravel(), c_idx.ravel())],
            "row": r_idx.ravel().astype(int),
            "col": c_idx.ravel().astype(int),
            "x_utm": xx.ravel(),
            "y_utm": yy.ravel(),
        },
        geometry=gpd.points_from_xy(xx.ravel(), yy.ravel()),
        crs=ctx.local_metric_crs,
    )
    pts_wgs = pts.to_crs("EPSG:4326")
    pts["lon"] = pts_wgs.geometry.x.round(5)
    pts["lat"] = pts_wgs.geometry.y.round(5)
    in_aoi = pts_wgs.geometry.within(aoi_wgs).values

    # Sample mangrove/water stack, GEM-15 DTM, HLS CMRI, Sentinel-1 VH, WorldPop Kenya
    mw_idx = [1, 2, 3, *gmw_idx] if has_gmw else [1, 2, 3]
    mw_vals, _ = _sample_raster_crs_safe(mw_path, pts, indexes=mw_idx)
    wc_c, m00_c, gsw_c = mw_vals[:, 0].astype(int), mw_vals[:, 1].astype(int), mw_vals[:, 2]
    if has_gmw4:
        pts_mw = pts.to_crs(mw_crs)
        rr_c, cc_c = rasterio.transform.rowcol(mw_transform, pts_mw.geometry.x.to_numpy(), pts_mw.geometry.y.to_numpy())
        rr_c, cc_c = np.asarray(rr_c), np.asarray(cc_c)
        ok_c = (rr_c >= 0) & (rr_c < mw_shape[0]) & (cc_c >= 0) & (cc_c < mw_shape[1])
        lost_ref_c = np.zeros(len(pts), dtype=bool)
        lost_ref_c[ok_c] = v4_96[rr_c[ok_c], cc_c[ok_c]] & (~v4_last[rr_c[ok_c], cc_c[ok_c]])
    elif has_gmw:
        lost_ref_c = (mw_vals[:, 3] == 1) & (mw_vals[:, 4] != 1)
    else:
        lost_ref_c = m00_c == 1

    gem_vals, gem_nd = _sample_raster_crs_safe(gem15_path, pts, indexes=[1])
    elev_1d = np.where((gem_vals[:, 0] != gem_nd) & np.isfinite(gem_vals[:, 0]), gem_vals[:, 0] * 0.1, np.nan)
    elev_2d = elev_1d.reshape((ny, nx))
    elev_filled = np.where(np.isfinite(elev_2d), elev_2d, 0.0)
    gy, gx = np.gradient(elev_filled, cell_size_m)
    slope_2d = np.degrees(np.arctan(np.hypot(gx, gy)))

    # Distance from current mangrove to nearest inland cell for coastal squeeze screening
    m21_2d = (wc_c == 95).reshape((ny, nx))
    dist_mangrove_m = distance_transform_edt(~m21_2d) * cell_size_m

    hls_vals, hls_nd = _sample_raster_crs_safe(hls_path, pts, indexes=[8, 9, 10])  # Green_2024, Red_2024, NIR_2024
    ok_h = (hls_vals[:, 0] != hls_nd) & (hls_vals[:, 1] != hls_nd) & (hls_vals[:, 2] != hls_nd) & (hls_vals[:, 2] > 0)
    den_ndvi = hls_vals[:, 2] + hls_vals[:, 1]
    den_ndwi = hls_vals[:, 0] + hls_vals[:, 2]
    ndvi = np.where(ok_h & (den_ndvi > 0), (hls_vals[:, 2] - hls_vals[:, 1]) / np.where(den_ndvi > 0, den_ndvi, 1.0), np.nan)
    ndwi = np.where(ok_h & (den_ndwi > 0), (hls_vals[:, 0] - hls_vals[:, 2]) / np.where(den_ndwi > 0, den_ndwi, 1.0), np.nan)
    cmri = np.round(np.clip(ndvi - ndwi, -2.0, 2.0), 3)

    s1_vals, s1_nd = _sample_raster_crs_safe(s1_path, pts, indexes=[4])
    vh_db = np.where((s1_vals[:, 0] != s1_nd) & np.isfinite(s1_vals[:, 0]), np.round(s1_vals[:, 0] * 0.01, 2), np.nan)

    wp_vals, wp_nd = _sample_raster_crs_safe(wp_path, pts, indexes=[1])
    wp_ok = (wp_vals[:, 0] != wp_nd) & np.isfinite(wp_vals[:, 0]) & (wp_vals[:, 0] >= 0)
    pop_dens = np.where(wp_ok, np.round(wp_vals[:, 0] * 100.0, 2), 0.0)

    pts["wc_class"] = wc_c
    pts["mangrove_2000"] = m00_c == 1
    pts["mangrove_lost_ref"] = lost_ref_c
    pts["gsw_pct"] = np.round(gsw_c, 0)
    pts["elev_m"] = np.round(elev_1d, 2)
    pts["slope_deg"] = np.round(slope_2d.ravel(), 2)
    pts["dist_mangrove_m"] = np.round(dist_mangrove_m.ravel(), 0)
    pts["cmri_2024"] = cmri
    pts["s1_vh_db"] = vh_db
    pts["pop_dens_km2"] = pop_dens

    pts = pts[in_aoi].reset_index(drop=True)
    cell_ha_exact = aoi_ea_ha / len(pts)

    # Classify coastal blue carbon zones
    squeeze_slope = float(bc_params.get("coastal_squeeze_inland_slope_deg", 5.0))
    zone = np.full(len(pts), "Upland_Inland", dtype=object)
    is_ocean = (pts["wc_class"].values == 80) | (pts["gsw_pct"].values >= 75)
    is_m21_c = pts["wc_class"].values == 95
    is_m_lost = pts["mangrove_lost_ref"].values & (~is_m21_c) & (~is_ocean)
    near_m = (pts["dist_mangrove_m"].values > 0) & (pts["dist_mangrove_m"].values <= 500.0) & (~is_ocean) & (~is_m21_c)
    is_squeeze = near_m & ((pts["wc_class"].values == 50) | (pts["slope_deg"].values >= squeeze_slope) | (pts["elev_m"].values >= 5.0))
    is_accomm = near_m & (~is_squeeze) & (pts["elev_m"].values < 5.0)

    zone[is_ocean] = "Indian_Ocean_Lagoon"
    zone[is_accomm] = "SLR_Accommodation_Space"
    zone[is_squeeze] = "Coastal_Squeeze_Barrier"
    zone[is_m_lost] = "Restorable_Degraded_Intertidal"
    zone[is_m21_c] = "Active_Mangrove_Forest"
    pts["blue_carbon_zone"] = zone

    near_total = int(near_m.sum())
    squeeze_pct = round(100.0 * float(is_squeeze.sum()) / max(near_total, 1), 1)
    accomm_ha = round(float(is_accomm.sum()) * cell_ha_exact, 1)

    # Total WorldPop Kenya coastal population inside AOI
    with rasterio.open(wp_path) as src:
        wp_full = src.read(1).astype(float)
        wp_valid = wp_full[(wp_full != src.nodata) & np.isfinite(wp_full) & (wp_full >= 0)]
        # Approximate AOI-only population from 250 m lattice density * cell area km2
        aoi_pop = float(np.sum(pts["pop_dens_km2"].values * (cell_ha_exact / 100.0)))

    # 3. Evaluate 4 Kwale coastal diagnostic strata
    parcels = _build_default_kwale_strata()
    p_m = parcels.to_crs(ctx.local_metric_crs)
    j_par = gpd.sjoin(pts[["geometry"]], p_m[["parcel_id", "geometry"]], how="left", predicate="within")
    pts["parcel_id"] = j_par.groupby(level=0)["parcel_id"].first().reindex(pts.index).fillna("")

    parcel_records: list[dict[str, Any]] = []
    for _, prow in parcels.iterrows():
        pid = str(prow["parcel_id"])
        sub = pts[pts["parcel_id"] == pid]
        m_ha = round(float((sub["wc_class"] == 95).sum()) * cell_ha_exact, 1)
        rest_ha = round(
            float(((sub["blue_carbon_zone"] == "Restorable_Degraded_Intertidal") | (sub["wc_class"] == 90)).sum()) * cell_ha_exact,
            1,
        )
        sq_ha = round(float((sub["blue_carbon_zone"] == "Coastal_Squeeze_Barrier").sum()) * cell_ha_exact, 1)
        acc_ha = round(float((sub["blue_carbon_zone"] == "SLR_Accommodation_Space").sum()) * cell_ha_exact, 1)
        pop_p = round(float(np.sum(sub["pop_dens_km2"].values * (cell_ha_exact / 100.0))), 0)
        p_bud = bc.compute_vm0033_screening_carbon_budget(
            mangrove_area_ha=m_ha,
            restorable_intertidal_ha=rest_ha,
            bc_params=bc_params,
        )
        parcel_records.append(
            {
                "parcel_id": pid,
                "stratum_name": str(prow["stratum_name"]),
                "diagnostic_role": str(prow["diagnostic_role"]),
                "mangrove_ha": m_ha,
                "restorable_intertidal_ha": rest_ha,
                "accommodation_space_ha": acc_ha,
                "coastal_squeeze_ha": sq_ha,
                "coastal_population_2024": pop_p,
                "mean_cmri_2024": round(float(np.nanmean(sub["cmri_2024"])), 3) if sub["cmri_2024"].notna().any() else None,
                "analysis_unit_type": "synthetic_box_not_a_project_parcel",
                "annual_saline_tco2e_yr": p_bud["annual_saline_tco2e_yr"],
                "annual_brackish_tco2e_yr": p_bud["annual_brackish_tco2e_yr"],
            }
        )

    aoi_budget = bc.compute_vm0033_screening_carbon_budget(
        mangrove_area_ha=mangrove_2021_ha,
        restorable_intertidal_ha=wetland_restorable_ha,
        bc_params=bc_params,
    )
    climate_summary = _summarize_cckp_kenya(cckp)

    aoi_summary = {
        "aoi_id": ctx.aoi_id,
        "aoi_area_ha": round(aoi_ea_ha, 1),
        "mangrove_2000_ha": round(mangrove_2000_ha, 1),
        "mangrove_2021_ha": round(mangrove_2021_ha, 1),
        "mangrove_2000_2021_lost_ha": round(mangrove_lost_ha, 1),
        "mangrove_2000_2021_lost_ha_status": "cross-sensor cross-check only (USGS 2000 Landsat vs WorldCover 2021)",
        "gmw_v3_1996_ha": round(gmw_1996_ha, 1) if gmw_1996_ha is not None else None,
        "gmw_v3_2020_ha": round(gmw_2020_ha, 1) if gmw_2020_ha is not None else None,
        "gmw_v3_lost_1996_2020_ha": round(gmw3_lost_ha, 1) if gmw3_lost_ha is not None else None,
        "gmw_v4112_ha_by_year": gmw4_ha,
        "gmw_v4112_lost_1996_2020_ha": round(gmw4_lost_1996_2020_ha, 1) if gmw4_lost_1996_2020_ha is not None else None,
        "mangrove_lost_ha": round(gmw_lost_ha, 1),
        "mangrove_loss_method": loss_method,
        "restorable_intertidal_ha": round(wetland_restorable_ha, 1),
        "built_up_ha": round(built_up_ha, 1),
        "accommodation_space_ha": accomm_ha,
        "coastal_squeeze_risk_pct": squeeze_pct,
        "coastal_population_2024": round(aoi_pop, 0),
        "adapter_mode": "global_fallback_kenya_open_data",
    }
    aoi_summary["firms_viirs_375m_active_fire"] = _firms_summary(catalog, hist)

    checks, flags = bc.evaluate_blue_carbon_stress_tests(
        aoi_summary=aoi_summary,
        budget=aoi_budget,
        climate_summary=climate_summary,
        cfg=cfg,
    )
    gate0, gate0_check, _ = bc.evaluate_vm0033_gate0(
        independent_maps=_independent_mangrove_maps(catalog, box(*ctx.bbox_wgs84), ctx.local_metric_crs, ctx.equal_area_crs),
        mangrove_ha=mangrove_2021_ha,
        aquaculture_pond_ha=0.0,
        coast_distance_km=0.0 if bool(is_ocean.any()) else None,
        coast_tolerance_km=0.25,
        min_coast_distance_km=float(bc_params.get("gate0_min_coast_distance_km", 10.0)),
        land_cover_source="ESA WorldCover v200 class 95 (Mangroves), 30 m stack",
        coastline_source="AOI lattice contains open-water / ocean cells (WorldCover 80 or JRC GSW >= 75%)",
    )
    checks = [gate0_check] + checks

    envelope = build_twin_track_envelope(
        module_id="08_blue_carbon_vm0033",
        project_id=ctx.project_id,
        compliance_level="screening_proxy",
        verra_clauses=[
            "VCS-v5-VM0033-v2.1-Restoration-Only",
            "VM0033-v2.1-Sect-8.1.4.2.3-Eq33-Cover-Gated-SOC",
            "VM0033-v2.1-Sect-8.1.4.2.7-Allochthonous-Deduction",
            "VM0033-v2.1-Eq60-Saline-CH4",
            "IPCC-2013-Wetlands-Ch4-Tables-4.2-4.4-4.14-Sensitivity",
            "NPRT-v5-SLR-Coastal-Squeeze",
            "CCB-v3.1-Gold-Target-Unverified",
            "SD-VISta-v1.0-Target-Unverified",
        ],
        claim_summary=(
            f"Ran outside Indonesia across {aoi_ea_ha:,.0f} ha of Kwale / Gazi Bay, Kenya "
            f"(EPSG:32737, open global data only): mapped {mangrove_2021_ha:,.0f} ha of intact mangroves (not credited in this "
            f"restoration-only screen) and {wetland_restorable_ha:,.0f} ha of restorable degraded intertidal/wetland zones serving ~{aoi_pop:,.0f} "
            f"coastal residents. On VM0033 v2.1 restoration-only scope ({wetland_restorable_ha:,.0f} ha), Tropical Wet screening net removals "
            f"average {aoi_budget['annual_saline_tco2e_yr']:,.0f} tCO2e/yr over {aoi_budget['cover_trajectory_assumption']['averaging_horizon_years']} years "
            f"(VM0033 Eq. 33 soil gated by an ASSUMED cover trajectory; saline >18 ppt, Eq. 60) vs {aoi_budget['annual_brackish_tco2e_yr']:,.0f} tCO2e/yr "
            f"(brackish <18 ppt IPCC Table 4.14 sensitivity, -{aoi_budget['brackish_salinity_haircut_pct']}%; Tropical Dry saline = "
            f"{aoi_budget['annual_dry_climate_saline_tco2e_yr']:,.0f} tCO2e/yr). Strictly screening_proxy pending soil cores, cover mapping, "
            "salinity logs, land tenure and KFS CFA agreements, Reg. 29 benefit sharing where the land is public or community land, and verified SD VISta / CCB Gold surveys."
        ),
        claim_metrics=_sanitize_json(
            {
                "aoi_summary": aoi_summary,
                "vm0033_gate0": gate0,
                "vm0033_screening_carbon_budget": aoi_budget,
                **({"soilgrids_diagnostic": _soilgrids_kenya(catalog)} if "soilgrids_v2" in catalog.dataset_ids else {}),
                "climate_and_slr": {
                    **climate_summary,
                    "slr_ssp245_2065_m": bc_params.get("slr_ssp245_2065_m", 0.34),
                    "slr_ssp585_2065_m": bc_params.get("slr_ssp585_2065_m", 0.48),
                },
                "parcels": parcel_records,
            }
        ),
        assumptions=[
            aoi_budget["note"],
            f"NOTE (Loss Mask & Non-Olofsson Area Caveat): Restorable intertidal area ({wetland_restorable_ha:.1f} ha) = mangrove lost by {loss_method} ({gmw_lost_ha:.1f} ha) plus WorldCover 2021 class 90 herbaceous wetland. GMW v3 maps both epochs with one method (Bunting et al. 2022); the older USGS 2000 vs WorldCover 2021 difference ({mangrove_lost_ha:.1f} ha) mixes sensors and class definitions and is kept as a cross-check only. GMW v4.1 (annual 1985-2025) was not used: it is not in the GEE catalog read here. All areas are pixel counts, NOT an Olofsson et al. (2014) sample-based estimate. Field restoration feasibility & tide-level verification are mandatory.",
            "NOTE (Cross-Continent GlobalFallback): No local Kenyan shapefiles were required to run the screening pipeline; ST-08-GLOBAL-FALLBACK-CFA-AND-SDVISTA flags the national tenure (KFS CFA), benefit-sharing (Climate Change (Amendment) Act 2023 and Carbon Markets Regulations 2024 Reg. 29: at least 40% of previous-year aggregate earnings less cost of doing business, on public and community land only; private land exempt under Reg. 29(3)), CCB Gold biodiversity, and SD VISta household survey gaps.",
            "NOTE (Synthetic Analysis Units): The four KENYA-BC strata are hand-drawn rectangles. The Gazi Bay box is not the Mikoko Pamoja project boundary and no Mikoko Pamoja data are used.",
            "NOTE (Methodology Currency): VM0033 v2.1 (active since 2023-09-04) is the current version; a major revision (M0167) was in independent expert review as of December 2026 and may change defaults used here.",
        ],
        stress_checks=_sanitize_json(checks),
        vvb_priority_flags=flags,
        validate=True,
    )

    report_path = out_dir / "twin_track_report.json"
    report_path.write_text(json.dumps(_sanitize_json(envelope), indent=2, allow_nan=False) + "\n", encoding="utf-8")

    parcels_out = parcels[["parcel_id", "geometry"]].merge(pd.DataFrame(parcel_records), on="parcel_id", how="left")
    parcels_out.to_parquet(out_dir / "blue_carbon_parcel_summary.parquet", compression="zstd", index=False)
    pts.to_parquet(out_dir / "blue_carbon_grid_250m.parquet", compression="zstd", index=False)

    grid_meta = {
        "crs": ctx.local_metric_crs,
        "cell_size_m": cell_size_m,
        "nx": nx,
        "ny": ny,
        "origin_x": origin_x,
        "top_y": top_y,
        "total_cells": int(len(pts)),
        "bbox_wgs84": list(ctx.bbox_wgs84),
        "bounds_wgs84": list(ctx.bbox_wgs84),
    }

    if export_web:
        web_dir = REPO_ROOT / "docs" / "data" / "kenya_vm0033_ccb"
        web_dir.mkdir(parents=True, exist_ok=True)

        hist_df = hist.copy()
        hist_df["year"] = hist_df["year_month"].astype(str).str.slice(0, 4).astype(int)
        ann_clim = hist_df.groupby("year").agg(
            precip_mm=("chirps_precip_mm", "sum"),
            temp_c=("era5_temp_2m_c", "mean"),
        ).reset_index()

        web_summary = {
            "project_id": ctx.project_id,
            "aoi_id": ctx.aoi_id,
            "bbox_wgs84": list(ctx.bbox_wgs84),
            "twin_track": envelope,
            "grid_meta": grid_meta,
            "zone_counts": {str(k): int(v) for k, v in pts["blue_carbon_zone"].value_counts().items()},
            "annual_climate": [
                {"year": int(r["year"]), "precip_mm": round(float(r["precip_mm"]), 1), "temp_c": round(float(r["temp_c"]), 2)}
                for _, r in ann_clim.iterrows()
            ],
            "cmip6_rows": cckp.to_dict(orient="records"),
        }
        (web_dir / "bc_summary.json").write_text(
            json.dumps(_sanitize_json(web_summary), allow_nan=False), encoding="utf-8"
        )

        compact_cols = [
            "row", "col", "lon", "lat", "wc_class", "elev_m", "slope_deg",
            "cmri_2024", "s1_vh_db", "pop_dens_km2", "blue_carbon_zone", "parcel_id",
        ]
        (web_dir / "bc_grid_250m.json").write_text(
            json.dumps({"meta": grid_meta, "rows": _sanitize_json(pts[compact_cols].to_dict(orient="records"))}, allow_nan=False),
            encoding="utf-8",
        )

        parcels_web = parcels_out.copy()
        parcels_web["unit_id"] = parcels_web["parcel_id"].str.replace("KENYA-", "", regex=False)
        parcels_web.to_file(web_dir / "bc_parcels.geojson", driver="GeoJSON")

    return {
        "project_id": ctx.project_id,
        "overall_status": envelope["stress_test"]["overall_status"],
        "mangrove_2021_ha": round(mangrove_2021_ha, 1),
        "restorable_intertidal_ha": round(wetland_restorable_ha, 1),
        "coastal_squeeze_risk_pct": squeeze_pct,
        "coastal_population_2024": round(aoi_pop, 0),
        "grid_cells": int(len(pts)),
        "report_path": str(report_path),
    }



def _firms_summary(catalog, hist_df):
    """NASA FIRMS VIIRS 375 m annual detections vs MCD64A1 (shared with Module 03)."""
    path = Path(__file__).resolve().parents[1] / "03_climate_risk" / "historical_forensics.py"
    spec = importlib.util.spec_from_file_location("m03_hist_firms", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.firms_summary_from_catalog(catalog, hist_df)

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Module 08: Kwale / Gazi Bay, Kenya Blue Carbon (VM0033 v2.1 + CCB + SD VISta).")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config" / "projects" / "kenya_vm0033_ccb.yaml",
        help="Path to project YAML configuration.",
    )
    parser.add_argument("--no-web-export", action="store_true")
    args = parser.parse_args(argv)
    res = run_module_08(args.config, export_web=not args.no_web_export)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
