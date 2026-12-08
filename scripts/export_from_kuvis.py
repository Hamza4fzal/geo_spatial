"""One-time export: original KUVIS processed data (Parquet) -> simple CSV files in data/.

Why this script exists
----------------------
The heavy part of KUVIS (downloading Landsat / Sentinel scenes, cloud masking, computing statistics for every
500 m grid cell) was done once by the original full pipeline (folder ../KUVIS). This project keeps only its per-cell results,
one CSV per data source, so the data-mining part can be run and explained without that machinery.

The values are copied, not changed, except for:
  * rounding to a sensible number of decimals (so the CSVs are readable),
  * land surface temperature left blank where fewer than half of a cell's pixels were cloud-free
    (the original pipeline ignored those values too),
  * EO4SD land-use values left blank where the map covers less than half of the cell.

Run it with the ORIGINAL project's Python environment (it needs geopandas):
    ../KUVIS/.venv/Scripts/python scripts/export_from_kuvis.py
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
KUVIS = PROJECT.parent / "KUVIS"
PROC = KUVIS / "datasets" / "processed"
DATA = PROJECT / "data"
ASSETS = PROJECT / "app" / "static"
EPOCHS = [2001, 2010, 2015, 2020, 2024]

# (output column, original column, decimals, description, unit, source, period, kind)
DATASETS: dict[str, list[tuple]] = {
    "grid_cells.csv": [
        ("row", "row", 0, "Grid row (0 = north)", "-", "KUVIS grid", "-", "derived"),
        ("col", "col", 0, "Grid column (0 = west)", "-", "KUVIS grid", "-", "derived"),
        ("lon", "lon", 5, "Longitude of the cell centre (WGS84)", "degrees", "KUVIS grid", "-", "derived"),
        ("lat", "lat", 5, "Latitude of the cell centre (WGS84)", "degrees", "KUVIS grid", "-", "derived"),
        ("x_m", "x_utm", 0, "Easting of the cell centre, UTM zone 42N", "m", "KUVIS grid", "-", "derived"),
        ("y_m", "y_utm", 0, "Northing of the cell centre, UTM zone 42N", "m", "KUVIS grid", "-", "derived"),
        ("town", "subdivision", None, "Town / cantonment with the largest overlap", "-", "geoBoundaries ADM3", "2017", "derived"),
        ("inside_share", "frac_inside", 3, "Share of the cell inside the Karachi Division boundary", "0-1", "geoBoundaries ADM2", "2019", "derived"),
    ],
    "terrain.csv": [
        ("elevation_m", "elev_mean", 1, "Mean ground elevation", "m", "NASADEM (30 m)", "2000", "observed"),
        ("slope_deg", "slope_mean", 2, "Mean slope", "degrees", "NASADEM (30 m)", "2000", "derived"),
        ("terrain_position_m", "tpi_2km_m", 2,
         "Cell elevation minus the mean elevation within 2 km (negative = local depression)", "m", "NASADEM (30 m)", "2000", "derived"),
    ],
    "land_cover.csv": [
        ("built_share", "built_frac", 4, "Share of 10 m pixels classed built-up", "0-1", "ESA WorldCover v200", "2021", "observed"),
        ("vegetation_share", "veg_frac_wc", 4, "Share of tree + shrub + grass + crop + mangrove pixels", "0-1", "ESA WorldCover v200", "2021", "observed"),
        ("bare_share", "bare_frac", 4, "Share of bare / sparse-vegetation pixels", "0-1", "ESA WorldCover v200", "2021", "observed"),
        ("water_share", "water_frac", 4, "Share of water + wetland pixels", "0-1", "ESA WorldCover v200", "2021", "observed"),
        ("dominant_cover", "dominant_cover", None, "Most frequent land-cover class in the cell", "class", "ESA WorldCover v200", "2021", "derived"),
    ],
    "sentinel2_indices.csv": [
        ("ndvi", "s2_ndvi_mean", 4, "Vegetation index (B08-B04)/(B08+B04); higher = greener", "index", "Sentinel-2 L2A (20 m)", "Nov 2023-Feb 2024", "derived"),
        ("ndbi", "s2_ndbi_mean", 4, "Built-up index (B11-B08)/(B11+B08); also high on bare soil", "index", "Sentinel-2 L2A (20 m)", "Nov 2023-Feb 2024", "derived"),
    ],
    "landsat_history.csv": (
        [(f"lst_{e}", f"lst_mean_{e}", 2, f"Daytime land surface temperature, epoch {e} (surface, NOT air temperature)",
          "deg C", "Landsat Collection 2 Level 2", f"Apr-Jun {e - 1}-{e + 1}", "observed") for e in EPOCHS]
        + [(f"ndvi_{e}", f"ls_ndvi_{e}", 4, f"Vegetation index (NDVI), epoch {e}", "index", "Landsat Collection 2 Level 2",
            f"Apr-Jun {e - 1}-{e + 1}", "derived") for e in EPOCHS]
    ),
    "rainfall.csv": [
        ("rain_annual_normal_mm", "rain_annual_normal_mm", 1, "Average yearly rainfall 1991-2020", "mm/year", "CHIRPS v3 (~5.5 km pixel)", "1991-2020", "assigned"),
        ("rain_monsoon_normal_mm", "rain_jjas_normal_mm", 1, "Average monsoon (Jun-Sep) rainfall 1991-2020", "mm", "CHIRPS v3 (~5.5 km pixel)", "1991-2020", "assigned"),
        ("rain_monsoon_2022_mm", "rain_jjas_2022_mm", 1, "Monsoon 2022 (Jun-Sep) rainfall", "mm", "CHIRPS v3 (~5.5 km pixel)", "2022", "assigned"),
    ],
    "population.csv": [
        ("pop_2015", "pop_2015", 1, "Number of people in the cell", "persons", "WorldPop R2025A (100 m)", "2015", "modelled"),
        ("pop_2020", "pop_2020", 1, "Number of people in the cell", "persons", "WorldPop R2025A (100 m)", "2020", "modelled"),
        ("pop_2025", "pop_2025", 1, "Number of people in the cell", "persons", "WorldPop R2025A (100 m)", "2025", "modelled"),
        ("pop_density_2025", "pop_density_2025", 1, "People per square kilometre", "persons/km2", "WorldPop R2025A (100 m)", "2025", "modelled"),
    ],
    "osm_infrastructure.csv": [
        ("road_density", "road_density_km_km2", 3, "Mapped road length per km2 (supply, not traffic)", "km/km2", "OpenStreetMap", "2026 snapshot", "derived"),
        ("major_road_density", "major_road_density_km_km2", 3, "Motorway-to-secondary road length per km2", "km/km2", "OpenStreetMap", "2026 snapshot", "derived"),
        ("intersection_density", "intersection_density_km2", 1, "Road junctions (3+ roads) per km2", "per km2", "OpenStreetMap", "2026 snapshot", "derived"),
        ("building_density", "osm_building_density_km2", 1, "Mapped building footprints per km2 (mapping is incomplete)", "per km2", "OpenStreetMap", "2026 snapshot", "derived"),
        ("dist_drain_m", "dist_drain_m", 0, "Distance to the nearest mapped drain / nullah / canal", "m", "OpenStreetMap", "2026 snapshot", "derived"),
        ("dist_waterway_m", "dist_waterway_m", 0, "Distance to the nearest mapped waterway of any kind", "m", "OpenStreetMap", "2026 snapshot", "derived"),
    ],
    "water_and_floods.csv": [
        ("dist_coast_m", "dist_coast_m", 0, "Distance to the sea coast", "m", "OpenStreetMap coastline", "2026 snapshot", "derived"),
        ("water_occurrence_pct", "gsw_occurrence_mean", 2, "How often open water was seen (% of clear observations)", "%", "JRC Global Surface Water v1.4", "1984-2021", "observed"),
        ("seasonal_water_share", "gsw_seasonal_frac", 4, "Share of pixels that are water only part of the year (1-11 months)", "0-1", "JRC Global Surface Water v1.4", "1984-2021", "observed"),
        ("permanent_water_share", "gsw_permanent_frac", 4, "Share of pixels that are water all year", "0-1", "JRC Global Surface Water v1.4", "1984-2021", "observed"),
        ("sar_flood_share_2020", "s1_flood_frac_2020", 4,
         "Share of the cell that became open water within 48 h after the heaviest 2020 rain days (radar)",
         "0-1", "Sentinel-1 radar + CHIRPS daily", "Jun-Sep 2020", "observed"),
        ("sar_flood_share_2022", "s1_flood_frac_2022", 4,
         "Share of the cell that became open water within 48 h after the heaviest 2022 rain days (radar)",
         "0-1", "Sentinel-1 radar + CHIRPS daily", "Jun-Sep 2022", "observed"),
    ],
    "land_use_change.csv": [
        ("built_2005", "lulc_built_2005", 4, "Share of the cell mapped as artificial surface", "0-1", "World Bank EO4SD Karachi land use", "2005", "observed"),
        ("built_2017", "lulc_built_2017", 4, "Share of the cell mapped as artificial surface", "0-1", "World Bank EO4SD Karachi land use", "2017", "observed"),
    ],
}


def _round(s: pd.Series, d: int | None) -> pd.Series:
    if d is None:
        return s
    return s.round(d).astype("Int64") if d == 0 else s.round(d)


def main() -> None:
    DATA.mkdir(exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    f = pd.read_parquet(PROC / "cell_features.parquet")

    # Cleaning rules applied once, here, so every CSV value is usable as it stands.
    for e in EPOCHS:  # LST only where at least half of the cell had clear-sky pixels (as in the original pipeline)
        f.loc[f[f"lst_cov_{e}"] < 0.5, f"lst_mean_{e}"] = np.nan
    for y in (2005, 2017):  # EO4SD only where its map covers at least half of the cell
        f.loc[f[f"lulc_hr{y}_cover_frac"] < 0.5, f"lulc_built_{y}"] = np.nan
    f["subdivision"] = f["subdivision"].str.title()

    dictionary = [("(every file)", "grid_id", "Unique id of the 500 m x 500 m grid cell; joins all files", "-", "KUVIS grid", "-", "key")]
    for name, cols in DATASETS.items():
        out = pd.DataFrame({"grid_id": f["grid_id"]})
        for new, old, dec, desc, unit, src, period, kind in cols:
            out[new] = _round(f[old], dec)
            dictionary.append((name, new, desc, unit, src, period, kind))
        out.to_csv(DATA / name, index=False)
        print(f"{name:26s} {out.shape[0]:>6} rows x {out.shape[1]:>2} columns")

    # City-average monthly rainfall (each CHIRPS pixel weighted by the number of grid cells it covers).
    m = pd.read_parquet(PROC / "chirps_monthly.parquet")
    weight = pd.read_parquet(PROC / "cell_chirps_map.parquet").pixel_id.value_counts().rename("w")
    m = m.join(weight, on="pixel_id", how="inner")
    m["wx"] = m.precip_mm * m.w
    g = m.groupby(["year", "month"])
    rain = (g.wx.sum() / g.w.sum()).round(2).rename("rain_mm").reset_index()
    rain.to_csv(DATA / "rainfall_monthly_city.csv", index=False)
    dictionary += [("rainfall_monthly_city.csv", "year", "Calendar year", "-", "CHIRPS v3", "1981-2025", "-"),
                   ("rainfall_monthly_city.csv", "month", "Month (1-12)", "-", "CHIRPS v3", "1981-2025", "-"),
                   ("rainfall_monthly_city.csv", "rain_mm", "Karachi-average rainfall in that month", "mm", "CHIRPS v3", "1981-2025", "observed")]
    print(f"{'rainfall_monthly_city.csv':26s} {len(rain):>6} rows")

    pd.DataFrame(dictionary, columns=["file", "column", "description", "unit", "source", "period", "kind"]).to_csv(
        DATA / "data_dictionary.csv", index=False)

    # Town outlines for the map (display only, simplified to ~50 m).
    subs = gpd.read_parquet(PROC / "subdivisions.parquet").to_crs(4326)
    study = gpd.read_parquet(PROC / "study_area.parquet").to_crs(4326)
    subs["name"] = subs["name"].str.title()
    feats = []
    for kind, gdf in (("town", subs), ("division", study)):
        for _, r in gdf.iterrows():
            geom = r.geometry.simplify(0.0005, preserve_topology=True).boundary
            feats.append({"type": "Feature", "properties": {"name": r["name"], "kind": kind},
                          "geometry": json.loads(gpd.GeoSeries([geom]).to_json())["features"][0]["geometry"]})
    gj = json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":"))
    import re
    gj = re.sub(r"(\d+\.\d{5})\d+", r"\1", gj)  # 5 decimals ~ 1 m
    (ASSETS / "towns.json").write_text(gj, encoding="utf-8")
    print(f"towns.json              {len(feats)} outlines, {len(gj) // 1024} KB")


if __name__ == "__main__":
    main()
