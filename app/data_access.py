"""Loading data for the app. Everything is read once and kept in memory (st.cache_resource), so moving around the
app never re-reads files. The tables are shared between users and must not be modified in place."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def results_version() -> str:
    """Changes whenever the data-mining results are re-generated (used to refresh caches and map files)."""
    p = RESULTS / "summary.json"
    return str(int(p.stat().st_mtime)) if p.exists() else "missing"


def check_results() -> None:
    if not (RESULTS / "summary.json").exists():
        st.error("No results yet. Run the data-mining workflow first:  `python data_mining/run_all.py`")
        st.stop()


@st.cache_resource(show_spinner=False)
def cells(version: str) -> pd.DataFrame:
    """One row per LAND cell (13,187), indexed by grid_id: the cleaned dataset + every mining result."""
    df = pd.read_csv(RESULTS / "clean_dataset.csv")
    df = df[df.is_land].set_index("grid_id")
    for name in ("clustering_cells", "classification_cells", "anomaly_cells", "vulnerability_cells"):
        df = df.join(pd.read_csv(RESULTS / f"{name}.csv").set_index("grid_id"), how="left")
    df["rank_range"] = df.rank_p95 - df.rank_p05
    return df.sort_index()


@st.cache_resource(show_spinner=False)
def percentiles(version: str) -> pd.DataFrame:
    """Percentile (0-100) of every numeric column among land cells, for 'higher than X % of Karachi'."""
    df = cells(version)
    return df.select_dtypes("number").rank(pct=True).mul(100)


@st.cache_resource(show_spinner=False)
def result(name: str, version: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / f"{name}.csv")


@st.cache_resource(show_spinner=False)
def summary(version: str) -> dict:
    return json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def text_file(name: str, version: str) -> str:
    return (RESULTS / name).read_text(encoding="utf-8")


@st.cache_resource(show_spinner=False)
def dataset(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name)


@st.cache_resource(show_spinner=False)
def cluster_names(version: str) -> dict[str, dict[int, str]]:
    """{application: {cluster number: generated name}} for the K-means results."""
    prof = result("clustering_profiles", version)
    out = {app: dict(zip(g.cluster.astype(int), g.name)) for app, g in prof.groupby("application")}
    reg = result("vulnerability_regimes", version)
    out["stress regimes"] = dict(zip(reg.cluster.astype(int), reg.name))
    return out
