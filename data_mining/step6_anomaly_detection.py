"""STEP 6 - ANOMALY (OUTLIER) DETECTION with Isolation Forest
==========================================================

Concept
-------
An anomaly is a record that does not follow the pattern of the others. ISOLATION FOREST builds many random
trees that split the data at random values; an unusual record ends up alone ("isolated") after only a few
splits, a normal record needs many. The average number of splits becomes an anomaly score.
`contamination` = the share of records to flag (here the 2 % most unusual).

What counts as unusual depends on the comparison. A cell in the desert is hot simply because it is desert, so
KUVIS measures each cell against its CONTEXT and gives the forest those context differences:

How KUVIS uses it
-----------------
  A. Heat anomalies - relative surface temperature 2024 compared with
       1. cells of the same land-cover type   (robust z-score inside the class),
       2. its neighbours within 1.5 km        (cell minus neighbour mean),
       3. its own past                        (2024 minus the mean of earlier epochs).
     Flagged cells are "warmer than context" or "cooler than context".
  B. Unusual change 2001 -> 2024 - change of relative vegetation and relative heat, compared with cells that
     STARTED in a similar state (same 2001-vegetation decile and built-up band). Flagged cells are "unusual
     vegetation loss" or "unusual vegetation gain" (new parks / irrigation, quarries, construction, ...).

An anomaly is a statistical observation worth a closer look, not a hazard or an error by itself.

Output: results/anomaly_cells.csv
Run:    python data_mining/step6_anomaly_detection.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import IsolationForest

from common import RANDOM_STATE, load_clean, land_cells, save_csv, save_summary
from step1_preprocessing import robust_z, zscore

CONTAMINATION = 0.02
N_TREES = 300


def isolation_forest(features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Returns (anomaly score: higher = more unusual, flag: True for the most unusual 2 %)."""
    X = zscore(features).values
    forest = IsolationForest(n_estimators=N_TREES, contamination=CONTAMINATION, random_state=RANDOM_STATE).fit(X)
    return -forest.score_samples(X), forest.predict(X) == -1


def neighbour_difference(cells: pd.DataFrame, column: str, radius_m: float = 1500) -> np.ndarray:
    """Value of the cell minus the average of the other cells within `radius_m` (that have a value)."""
    xy = cells[["x_m", "y_m"]].values
    values = cells[column].values
    out = np.full(len(cells), np.nan)
    for i, neighbours in enumerate(cKDTree(xy).query_ball_point(xy, r=radius_m)):
        others = [j for j in neighbours if j != i and np.isfinite(values[j])]
        if others and np.isfinite(values[i]):
            out[i] = values[i] - values[others].mean()
    return out


def heat_anomalies(land: pd.DataFrame) -> pd.DataFrame:
    cells = land.dropna(subset=["lst_2024", "ndvi", "ndbi", "log_pop_density"]).copy()   # the heat-analysis cells
    earlier = cells[["lst_rel_2001", "lst_rel_2010", "lst_rel_2015", "lst_rel_2020"]]
    context = pd.DataFrame({
        "vs_land_cover": cells.groupby("dominant_cover").lst_rel_2024.transform(robust_z),
        "vs_neighbours": neighbour_difference(cells, "lst_rel_2024"),
        "vs_own_history": np.where(earlier.notna().sum(axis=1) >= 2, cells.lst_rel_2024 - earlier.mean(axis=1), np.nan),
    }, index=cells.index).dropna()
    score, flag = isolation_forest(context)
    return pd.DataFrame({
        "grid_id": cells.loc[context.index, "grid_id"], "heat_anomaly_score": score.round(4),
        "heat_anomaly": np.where(flag, np.where(context.mean(axis=1) > 0, "warmer than context", "cooler than context"), "normal"),
        **{f"heat_{c}": context[c].round(3) for c in context},
    })


def change_anomalies(land: pd.DataFrame) -> pd.DataFrame:
    cells = land.dropna(subset=["ndvi_rel_change", "lst_rel_change", "ndvi_2001"]).copy()
    start_state = (pd.qcut(cells.ndvi_2001, 10, labels=False, duplicates="drop").astype(str) + "_"
                   + pd.cut(cells.built_share, [-0.01, 0.2, 0.5, 1.01], labels=["low", "mid", "high"]).astype(str))
    context = pd.DataFrame({
        "vegetation_change_vs_similar": cells.groupby(start_state).ndvi_rel_change.transform(robust_z),
        "heat_change_vs_similar": cells.groupby(start_state).lst_rel_change.transform(robust_z),
    }, index=cells.index)
    score, flag = isolation_forest(context)
    direction = np.where(context.vegetation_change_vs_similar < 0, "unusual vegetation loss", "unusual vegetation gain")
    return pd.DataFrame({"grid_id": cells.grid_id, "change_anomaly_score": score.round(4),
                         "change_anomaly": np.where(flag, direction, "normal")})


def main() -> None:
    land = land_cells(load_clean())
    heat = heat_anomalies(land)
    change = change_anomalies(land)
    cells = heat.merge(change, on="grid_id", how="outer")
    save_csv(cells, "anomaly_cells")
    flagged = heat[heat.heat_anomaly != "normal"].merge(land[["grid_id", "dominant_cover", "town"]], on="grid_id")
    save_summary("anomaly_detection", {
        "heat": {"n_cells": len(heat), "n_flagged": len(flagged),
                 "n_warmer": int((flagged.heat_anomaly == "warmer than context").sum()),
                 "n_cooler": int((flagged.heat_anomaly == "cooler than context").sum()),
                 "flagged_by_cover": flagged.dominant_cover.value_counts().to_dict()},
        "change": {"n_cells": len(change), "n_flagged": int((change.change_anomaly != "normal").sum()),
                   "n_loss": int((change.change_anomaly == "unusual vegetation loss").sum()),
                   "n_gain": int((change.change_anomaly == "unusual vegetation gain").sum())},
    })
    print(f"step 6: {len(flagged)} heat anomalies of {len(heat):,} cells; "
          f"{int((change.change_anomaly != 'normal').sum())} unusual-change cells of {len(change):,}")


if __name__ == "__main__":
    main()
