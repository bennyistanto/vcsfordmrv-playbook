"""El Nino years from NOAA CPC ENSO indices (see `config/reference/README.md`).

CPC defines an El Nino episode as the index above +0.5 C for at least five consecutive overlapping
3-month seasons. A year counts as an El Nino fire-season year when any of its JJA, JAS, ASO or SON
seasons lies inside such an episode (playbook choice for the June-November Indonesian fire season).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
CPC_ENSO_CSV = REPO_ROOT / "config" / "reference" / "noaa_cpc_enso_oni_roni_1999_2025.csv"
FIRE_SEASONS = ("JJA", "JAS", "ASO", "SON")
_SOURCES = {"noaa_cpc_roni": "roni_anom_c", "noaa_cpc_oni": "oni_anom_c"}


def el_nino_fire_season_years(
    index: str = "noaa_cpc_roni",
    *,
    threshold_c: float = 0.5,
    min_seasons: int = 5,
    fire_seasons: tuple[str, ...] = FIRE_SEASONS,
    csv_path: Path = CPC_ENSO_CSV,
) -> list[int]:
    """Years whose fire-season 3-month periods fall inside a CPC El Nino episode."""
    if index not in _SOURCES:
        raise ValueError(f"index must be one of {sorted(_SOURCES)}; got {index!r}.")
    df = pd.read_csv(csv_path).sort_values(["year", "center_month"]).reset_index(drop=True)
    warm = (df[_SOURCES[index]] > threshold_c).to_numpy()
    episode = np.zeros(len(df), dtype=bool)
    i = 0
    while i < len(df):
        if warm[i]:
            j = i
            while j < len(df) and warm[j]:
                j += 1
            if j - i >= min_seasons:
                episode[i:j] = True
            i = j
        else:
            i += 1
    fs = df["season"].isin(fire_seasons).to_numpy() & episode
    return sorted({int(y) for y in df.loc[fs, "year"]})


def resolve_el_nino_years(value: Any) -> tuple[list[int], str]:
    """Config value -> (years, provenance). A string names a CPC index; a list is used as given."""
    if isinstance(value, str):
        years = el_nino_fire_season_years(value)
        return years, f"{value} (NOAA CPC, >+0.5 C for >=5 overlapping seasons, JJA-SON; config/reference)"
    if value is None:
        years = el_nino_fire_season_years("noaa_cpc_roni")
        return years, "noaa_cpc_roni (default)"
    return [int(y) for y in value], "config list (not derived from an ENSO index)"
