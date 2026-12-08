"""Shared helpers used by every step: where files live, how to load the CSVs, how to save results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"          # input datasets (CSV, one per data source)
RESULTS = ROOT / "results"    # everything the data-mining steps produce (CSV + summary.json)
RESULTS.mkdir(exist_ok=True)

RANDOM_STATE = 42             # fixed seed -> every run gives the same clusters, trees and forests
CELL_AREA_KM2 = 0.25          # each grid cell is 500 m x 500 m

# The ten per-cell datasets. Every file has one row per grid cell and the key column grid_id.
DATASETS = ["grid_cells", "terrain", "land_cover", "sentinel2_indices", "landsat_history", "rainfall",
            "population", "osm_infrastructure", "water_and_floods", "land_use_change"]


def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}.csv")


def load_clean() -> pd.DataFrame:
    """The integrated, cleaned table written by step 1 (one row per grid cell)."""
    path = RESULTS / "clean_dataset.csv"
    if not path.exists():
        raise SystemExit("results/clean_dataset.csv is missing: run data_mining/step1_preprocessing.py first")
    return pd.read_csv(path)


def land_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Cells used for analysis: mostly inside Karachi and mostly land (see step 1)."""
    return df[df["is_land"]].copy()


def save_csv(df: pd.DataFrame, name: str) -> None:
    df.to_csv(RESULTS / f"{name}.csv", index=False)


def save_summary(section: str, values: dict) -> None:
    """Add one step's key numbers to results/summary.json (read by the app and quoted in the README)."""
    path = RESULTS / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    summary[section] = _plain(values)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def _plain(o):
    """numpy numbers -> plain Python numbers (rounded) so they can be written as JSON."""
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else round(float(o), 4)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def pct(x: float) -> str:
    return f"{100 * x:.1f} %"
