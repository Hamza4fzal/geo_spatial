"""STEP 5 - CLASSIFICATION (Decision Tree) with honest evaluation
==============================================================

Concept
-------
Classification learns a rule that predicts a known label (supervised learning). A DECISION TREE repeatedly
splits the data on the question that best separates the classes ("elevation <= 8 m?"), giving IF-THEN rules a
person can read. `max_depth` limits how many questions are asked (deeper = more detailed but may overfit).

Evaluation on data the model has NOT seen:
  * Cross-validation: split the data into 5 parts; train on 4, test on the 5th; repeat 5 times.
  * SPATIAL BLOCK cross-validation: neighbouring map cells are almost identical, so a random split lets the
    model "cheat" (it is tested on the twin of a training cell). Here whole 5 km x 5 km blocks go to either
    training or testing. The random split is also run, to show how optimistic it is.
  * Metrics from the confusion matrix (TP, FP, TN, FN):
      accuracy = correct / all            balanced accuracy = mean of recall on each class (fair when rare)
      precision = TP / (TP + FP)           recall = TP / (TP + FN)        F1 = harmonic mean of the two
      ROC-AUC = chance that a random positive cell gets a higher score than a random negative (0.5 = guessing)
  * class_weight="balanced": the positive class is rare (~6 %), so its errors are weighted up.

How KUVIS uses it
-----------------
  Label   "intermittent surface water observed" = at least 2 % of the cell's pixels are water in some months
          but not all (JRC Global Surface Water, 1984-2021). This is a satellite PROXY for water collecting
          on the ground - it is not a record of urban street flooding.
  Inputs  terrain, land cover, vegetation, distance to drains / waterways / coast and monsoon rainfall.
          No water-derived variable is used as input, so the label is not predicted from itself.
  Depth   chosen among 2, 3, 4, 5, 6, 8 by spatial-block balanced accuracy.
  Check   the out-of-fold probabilities are compared with Sentinel-1 RADAR flood water after the heaviest
          2020 and 2022 rain days - an independent observation the model never saw - and with a one-variable
          baseline (low elevation only).

Output: results/classification_cells.csv, classification_metrics.csv, classification_importance.csv,
        classification_tree_rules.txt
Run:    python data_mining/step5_classification.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, KFold
from sklearn.tree import DecisionTreeClassifier, export_text

from common import RANDOM_STATE, RESULTS, load_clean, land_cells, save_csv, save_summary

FEATURES = ["elevation_m", "slope_deg", "terrain_position_m", "built_share", "bare_share", "ndvi",
            "dist_drain_m", "dist_waterway_m", "dist_coast_m", "rain_monsoon_normal_mm"]
LABEL_THRESHOLD = 0.02
SAR_FLOODED = 0.02
BLOCK_M = 5000
DEPTHS = [2, 3, 4, 5, 6, 8]


def make_tree(depth: int, n_cells: int) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=max(5, n_cells // 100),   # leaf >= 1 % of cells
                                  class_weight="balanced", random_state=RANDOM_STATE)


def out_of_fold_probability(X, y, depth, splitter, groups=None) -> np.ndarray:
    """Every cell is scored by a tree that was trained WITHOUT it (and, with blocks, without its neighbours)."""
    proba = np.zeros(len(y))
    for train, test in splitter.split(X, y, groups):
        tree = make_tree(depth, len(y)).fit(X.iloc[train], y[train])
        proba[test] = tree.predict_proba(X.iloc[test])[:, 1]
    return proba


def metrics(y, proba) -> dict:
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, proba),
            "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}


def main() -> None:
    land = land_cells(load_clean())
    cells = land[land.permanent_water_share <= 0.5].dropna(subset=FEATURES)
    X = cells[FEATURES]
    y = (cells.seasonal_water_share >= LABEL_THRESHOLD).astype(int).values
    # 5 km x 5 km block number of every cell, used as the "group" for spatial cross-validation
    blocks = ((cells.x_m - cells.x_m.min()) // BLOCK_M).astype(int) * 1000 + ((cells.y_m - cells.y_m.min()) // BLOCK_M).astype(int)

    spatial_cv = GroupKFold(n_splits=5)
    depth_scores = {d: balanced_accuracy_score(y, out_of_fold_probability(X, y, d, spatial_cv, blocks) >= 0.5) for d in DEPTHS}
    best_depth = max(depth_scores, key=depth_scores.get)

    proba = out_of_fold_probability(X, y, best_depth, spatial_cv, blocks)
    spatial = metrics(y, proba)
    random = metrics(y, out_of_fold_probability(X, y, best_depth, KFold(5, shuffle=True, random_state=RANDOM_STATE)))

    final_tree = make_tree(best_depth, len(y)).fit(X, y)           # fitted on all cells, used for the rules text
    rules_text = export_text(final_tree, feature_names=FEATURES, decimals=1)
    (RESULTS / "classification_tree_rules.txt").write_text(rules_text, encoding="utf-8")
    importance = pd.DataFrame({"feature": FEATURES, "importance": final_tree.feature_importances_})
    importance = importance.sort_values("importance", ascending=False)

    # independent check against radar flood water (only cells that Sentinel-1 covered)
    radar = cells.sar_flood_share.notna().values
    y_radar = (cells.sar_flood_share[radar] >= SAR_FLOODED).astype(int).values
    radar_check = {
        "n_cells": int(radar.sum()), "n_flooded": int(y_radar.sum()), "flooded_rate": y_radar.mean(),
        "tree_auc": roc_auc_score(y_radar, proba[radar]),
        "elevation_only_auc": roc_auc_score(y_radar, -cells.elevation_m.values[radar]),
        "tree_recall": recall_score(y_radar, proba[radar] >= 0.5),
        "tree_precision": precision_score(y_radar, proba[radar] >= 0.5),
    }

    out = pd.DataFrame({"grid_id": cells.grid_id, "water_observed": y, "flood_probability": proba.round(4),
                        "predicted": (proba >= 0.5).astype(int),
                        "radar_flooded": pd.Series(np.where(radar, (cells.sar_flood_share >= SAR_FLOODED).astype(float), np.nan),
                                                   index=cells.index).astype("Int64")})
    save_csv(out, "classification_cells")
    table = pd.DataFrame([{"evaluation": "spatial blocks (5 km)", **spatial}, {"evaluation": "random 5-fold", **random}])
    save_csv(table.round(4), "classification_metrics")
    save_csv(importance.round(4), "classification_importance")
    save_csv(pd.DataFrame({"max_depth": list(depth_scores), "balanced_accuracy_spatial_cv": list(depth_scores.values())}).round(4),
             "classification_depth_search")
    save_summary("classification", {
        "n_cells": len(y), "positive_rate": y.mean(), "best_depth": best_depth, "spatial_cv": spatial,
        "random_cv": random, "top_feature": importance.iloc[0].feature, "top_importance": importance.iloc[0].importance,
        "first_split": rules_text.splitlines()[0].strip(" |-"), "radar_check": radar_check,
    })
    print(f"step 5: depth {best_depth}; spatial CV balanced acc {spatial['balanced_accuracy']:.3f}, AUC {spatial['roc_auc']:.3f} "
          f"(random CV {random['balanced_accuracy']:.3f}); radar AUC {radar_check['tree_auc']:.3f} "
          f"vs elevation-only {radar_check['elevation_only_auc']:.3f}")


if __name__ == "__main__":
    main()
