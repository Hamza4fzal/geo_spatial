"""STEP 2 - EXPLORATORY DATA ANALYSIS (descriptive statistics, correlation, change over time)
=========================================================================================

Concept
-------
Before mining, look at the data: summary statistics (mean, median, spread), how variables relate to each
other (correlation), and how they change over time. This catches errors and gives the first findings.

Spearman correlation (rho, -1..+1) is used instead of Pearson because it compares ranks, so it also works
for skewed, non-linear relationships (population, distances). rho > 0: both rise together; rho < 0: one
rises as the other falls. Correlation is NOT causation.

How KUVIS uses it
-----------------
  * Summary statistics of the main variables over Karachi's land cells.
  * Heat over time: median relative surface temperature of built-up, bare and vegetated cells in every
    Landsat epoch 2001-2024  -> finding: built-up land is COOLER at the surface than bare desert.
  * Vegetation over time: city median NDVI per epoch.
  * Correlation of 2024 surface temperature with vegetation, built-up share, bare ground, population,
    distance to the sea and elevation.
  * Rainfall: monsoon total of every year 1981-2025 (2020 and 2022 were the flood years).
  * Data quality: how complete is OpenStreetMap? Share of densely built cells with almost no mapped buildings.

Output: results/eda_*.csv
Run:    python data_mining/step2_exploration.py
"""

from __future__ import annotations

import pandas as pd
from scipy.stats import spearmanr

from common import load_clean, load_csv, land_cells, save_csv, save_summary

EPOCHS = [2001, 2010, 2015, 2020, 2024]

MAIN_VARIABLES = {
    "lst_2024": "Surface temperature 2024 (deg C)", "ndvi": "Vegetation index NDVI (2023/24)",
    "built_share": "Built-up share", "bare_share": "Bare-ground share", "elevation_m": "Elevation (m)",
    "rain_monsoon_normal_mm": "Monsoon rainfall normal (mm)", "pop_density_2025": "Population density 2025 (/km2)",
    "road_density": "Road density (km/km2)", "water_occurrence_pct": "Surface-water occurrence (%)",
}


def summary_statistics(land: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, label in MAIN_VARIABLES.items():
        s = land[col].dropna()
        rows.append({"variable": label, "column": col, "count": len(s), "mean": s.mean(), "median": s.median(),
                     "std": s.std(), "min": s.min(), "max": s.max()})
    return pd.DataFrame(rows).round(3)


def heat_by_land_cover(land: pd.DataFrame) -> pd.DataFrame:
    """Median RELATIVE temperature of cells dominated (>= 50 %) by built-up, bare or vegetated land."""
    groups = {"built-up": land.built_share >= 0.5, "bare": land.bare_share >= 0.5,
              "vegetated": land.vegetation_share >= 0.5}
    rows = []
    for year in EPOCHS:
        row = {"epoch": year, "median_lst": land[f"lst_{year}"].median()}
        for name, mask in groups.items():
            row[f"rel_lst_{name}"] = land.loc[mask, f"lst_rel_{year}"].median()
        row["built_minus_bare"] = row["rel_lst_built-up"] - row["rel_lst_bare"]
        row["median_ndvi"] = land[f"ndvi_{year}"].median()
        rows.append(row)
    return pd.DataFrame(rows).round(3)


def correlations(land: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ["ndvi", "built_share", "vegetation_share", "bare_share", "log_pop_density", "dist_coast_m", "elevation_m"]:
        pair = land[["lst_2024", col]].dropna()
        rho, _ = spearmanr(pair.lst_2024, pair[col])
        rows.append({"variable": col, "spearman_rho_with_lst_2024": round(rho, 3), "n_cells": len(pair)})
    return pd.DataFrame(rows).sort_values("spearman_rho_with_lst_2024")


def osm_completeness(land: pd.DataFrame) -> dict:
    """Data-quality check: in densely built cells (>= 50 % built-up in WorldCover), how many have almost no buildings
    in OpenStreetMap (< 50 per km2)? If many, OSM cannot be trusted as a measure of infrastructure there."""
    dense = land[land.built_share >= 0.5]
    poorly = dense.building_density < 50
    rho, _ = spearmanr(land.building_density, land.pop_density_2025)
    return {"dense_cells": len(dense), "dense_poorly_mapped": int(poorly.sum()), "share_poorly_mapped": poorly.mean(),
            "rho_buildings_population": rho}


def monsoon_by_year() -> pd.DataFrame:
    m = load_csv("rainfall_monthly_city")
    jjas = m[m.month.isin([6, 7, 8, 9])].groupby("year").rain_mm.agg(["sum", "count"])
    jjas = jjas[jjas["count"] == 4]["sum"].rename("monsoon_mm").reset_index()   # complete seasons only
    normal = jjas[(jjas.year >= 1991) & (jjas.year <= 2020)].monsoon_mm.mean()
    jjas["percent_of_normal"] = (100 * jjas.monsoon_mm / normal).round(1)
    jjas["monsoon_mm"] = jjas.monsoon_mm.round(1)
    return jjas


def main() -> None:
    land = land_cells(load_clean())
    stats = summary_statistics(land)
    heat = heat_by_land_cover(land)
    corr = correlations(land)
    rain = monsoon_by_year()
    save_csv(stats, "eda_summary_statistics")
    save_csv(heat, "eda_heat_by_land_cover")
    save_csv(corr, "eda_correlation_with_lst")
    save_csv(rain, "eda_monsoon_by_year")

    first, last = heat.iloc[0], heat.iloc[-1]
    top3 = rain.sort_values("monsoon_mm", ascending=False).head(3)
    save_summary("exploration", {
        "built_minus_bare_first": first.built_minus_bare, "built_minus_bare_last": last.built_minus_bare,
        "built_cooler_than_bare_every_epoch": bool((heat.built_minus_bare < 0).all()),
        "median_ndvi_2001": first.median_ndvi, "median_ndvi_2024": last.median_ndvi,
        "rho_lst_ndvi": float(corr.set_index("variable").loc["ndvi", "spearman_rho_with_lst_2024"]),
        "rho_lst_built": float(corr.set_index("variable").loc["built_share", "spearman_rho_with_lst_2024"]),
        "rho_lst_bare": float(corr.set_index("variable").loc["bare_share", "spearman_rho_with_lst_2024"]),
        "rho_lst_dist_coast": float(corr.set_index("variable").loc["dist_coast_m", "spearman_rho_with_lst_2024"]),
        "wettest_monsoons": top3[["year", "monsoon_mm", "percent_of_normal"]].to_dict("records"),
        "population_2015": float(land.pop_2015.sum()), "population_2025": float(land.pop_2025.sum()),
        "osm_completeness": osm_completeness(land),
    })
    print(f"step 2: built-up minus bare relative LST {first.built_minus_bare:+.1f} deg C (2001) -> "
          f"{last.built_minus_bare:+.1f} deg C (2024); wettest monsoon {int(top3.iloc[0].year)}")


if __name__ == "__main__":
    main()
