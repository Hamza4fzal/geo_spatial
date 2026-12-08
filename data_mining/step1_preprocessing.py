"""STEP 1 - DATA PREPROCESSING
==============================

Concept
-------
Real data is never ready for mining. Preprocessing turns raw tables into one clean analysis table:

  1. Data integration   - combine several sources into one table using a common key.
  2. Data cleaning      - decide which records to analyse; handle missing values honestly.
  3. Data transformation / feature engineering - create variables that make patterns comparable
                          (relative values, logarithms, changes over time).
  4. Normalization and discretization - helper functions used by the later steps.

How KUVIS uses it
-----------------
  * Integration: the 10 CSV files (terrain, land cover, Landsat, rainfall, population, OSM, ...) all have one
    row per 500 m grid cell, so they are joined on `grid_id` into a single table of 14,701 cells.
  * Cleaning: a cell is analysed only if at least half of it is inside Karachi and less than half of it is
    water ("land cell"). Missing values are NOT replaced by zero or by an average: a missing satellite value
    means "not observed", and inventing it would create fake patterns. Each later step drops the cells that
    lack the variables it needs.
  * Feature engineering:
      - relative LST  = cell temperature - median of all land cells in the same year.
        Satellite temperatures from different years were taken on days with different weather, so absolute
        values cannot be compared across years; the relative value can.
      - relative NDVI (same idea for vegetation) and the change 2001 -> 2024 of both.
      - log population density (population is extremely skewed; the log spreads it out).
      - population growth 2015 -> 2025, built-up change 2005 -> 2017.

Output: results/clean_dataset.csv, results/preprocessing_missing_values.csv
Run:    python data_mining/step1_preprocessing.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import DATASETS, load_csv, save_csv, save_summary

EPOCHS = [2001, 2010, 2015, 2020, 2024]


# ----------------------------------------------------------------------------------------------- 1. integration
def integrate() -> pd.DataFrame:
    """Join every dataset on grid_id. A left join keeps every grid cell even if one source has no value."""
    table = load_csv(DATASETS[0])
    for name in DATASETS[1:]:
        table = table.merge(load_csv(name), on="grid_id", how="left", validate="one_to_one")
    return table


# ----------------------------------------------------------------------------------------------- 2. cleaning
def add_land_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Land cell = at least 50 % inside the Karachi boundary and less than 50 % water (ESA WorldCover)."""
    df["is_land"] = (df["inside_share"] >= 0.5) & (df["water_share"].fillna(1) < 0.5)
    return df


# ----------------------------------------------------------------------------------------------- 3. features
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    land = df["is_land"]
    for year in EPOCHS:
        # relative value = cell - median of land cells of the same year (removes year-to-year weather effects)
        for var in ("lst", "ndvi"):
            col = f"{var}_{year}"
            median = df.loc[land, col].median()
            df[f"{var}_rel_{year}"] = np.where(land, df[col] - median, np.nan)

    df["ndvi_rel_change"] = df["ndvi_rel_2024"] - df["ndvi_rel_2001"]   # + = greened more than the city
    df["lst_rel_change"] = df["lst_rel_2024"] - df["lst_rel_2001"]     # + = warmed more than the city
    # average relative heat of the three most recent epochs (is the cell hot year after year?)
    df["lst_rel_recent_mean"] = df[["lst_rel_2015", "lst_rel_2020", "lst_rel_2024"]].mean(axis=1)

    df["log_pop_density"] = np.log1p(df["pop_density_2025"])
    df["pop_growth"] = np.log1p(df["pop_2025"].clip(lower=0)) - np.log1p(df["pop_2015"].clip(lower=0))
    df["built_change_2005_2017"] = df["built_2017"] - df["built_2005"]   # only where EO4SD mapped both years
    df["sar_flood_share"] = df[["sar_flood_share_2020", "sar_flood_share_2022"]].max(axis=1, skipna=True)
    df.loc[df[["sar_flood_share_2020", "sar_flood_share_2022"]].isna().all(axis=1), "sar_flood_share"] = np.nan
    return df


# ----------------------------------------------------------------------------------------------- 4. helpers
def zscore(values: pd.DataFrame | pd.Series):
    """Normalization: (x - mean) / standard deviation -> every variable gets mean 0 and SD 1,
    so variables measured in degrees, metres and persons have equal influence on distances."""
    return (values - values.mean()) / values.std(ddof=0)


def percentile_rank(s: pd.Series) -> pd.Series:
    """Normalization to 0..1 by rank: 0 = lowest value in Karachi, 1 = highest. Robust to outliers."""
    return s.rank(pct=True)


def robust_z(s: pd.Series) -> pd.Series:
    """Like a z-score but with median and MAD, so a few extreme cells do not hide the others."""
    mad = (s - s.median()).abs().median() * 1.4826
    return (s - s.median()) / (mad if mad > 0 else (s.std(ddof=0) or 1.0))


def tertiles(s: pd.Series, labels=("Low", "Medium", "High")) -> pd.Series:
    """Discretization: split a numeric column into three equal-sized groups (needed for association rules)."""
    return pd.qcut(s, 3, labels=list(labels)).astype(object)


def bins(s: pd.Series, edges: list[float], labels: list[str]) -> pd.Series:
    """Discretization with fixed, meaningful cut points (e.g. elevation <= 10 m)."""
    return pd.cut(s, edges, labels=labels, include_lowest=True).astype(object)


def main() -> pd.DataFrame:
    df = integrate()
    df = add_land_flag(df)
    df = add_features(df)
    save_csv(df, "clean_dataset")

    land = df[df.is_land]
    missing = pd.DataFrame({"column": df.columns, "missing_all_cells": df.isna().sum().values,
                            "missing_land_cells": land.isna().sum().values})
    missing = missing[missing.missing_all_cells > 0]
    save_csv(missing, "preprocessing_missing_values")
    save_summary("preprocessing", {
        "n_cells": len(df), "n_land_cells": int(df.is_land.sum()), "n_columns": df.shape[1],
        "n_datasets": len(DATASETS), "area_km2_land": float(df.is_land.sum() * 0.25),
        "median_lst_by_epoch": {y: float(df.loc[df.is_land, f"lst_{y}"].median()) for y in EPOCHS},
    })
    print(f"step 1: {len(df):,} cells x {df.shape[1]} columns, {int(df.is_land.sum()):,} land cells")
    return df


if __name__ == "__main__":
    main()
