

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score

from common import CELL_AREA_KM2, RANDOM_STATE, load_clean, land_cells, save_csv, save_summary
from step1_preprocessing import zscore



def choose_k(X: np.ndarray, k_values=range(2, 11)) -> tuple[int, pd.DataFrame]:
    """Try every K: record inertia (for the elbow plot) and silhouette; pick K by the rule in the docstring."""
    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)
        sizes = np.bincount(model.labels_)
        sil = silhouette_score(X, model.labels_, sample_size=min(6000, len(X)), random_state=RANDOM_STATE)
        rows.append({"k": k, "inertia": model.inertia_, "silhouette": sil, "smallest_cluster_share": sizes.min() / len(X)})
    table = pd.DataFrame(rows)
    candidates = table[(table.k >= 3) & (table.smallest_cluster_share >= 0.02)]
    best_k = int(candidates.sort_values("silhouette", ascending=False).iloc[0].k)
    table["chosen"] = table.k == best_k
    return best_k, table


def run_kmeans(df: pd.DataFrame, features: list[str], order_by: str, scale: bool = True):
    """Fit K-means with the chosen K. Clusters are renumbered so cluster 0 has the lowest mean `order_by`."""
    X = zscore(df[features]).values if scale else df[features].values
    k, k_table = choose_k(X)
    labels = KMeans(n_clusters=k, n_init=50, random_state=RANDOM_STATE).fit_predict(X)
    order = pd.Series(df[order_by].values).groupby(labels).mean().sort_values().index
    labels = pd.Series(labels).map({old: new for new, old in enumerate(order)}).values
    return labels, k_table


def profile_clusters(df: pd.DataFrame, labels: np.ndarray, features: list[str], nice: dict[str, str]) -> pd.DataFrame:
    """Mean of every feature per cluster, its z-score against all cells, and an automatic name."""
    overall_mean, overall_sd = df[features].mean(), df[features].std(ddof=0)
    rows = []
    for c in sorted(set(labels)):
        members = df[labels == c]
        z = (members[features].mean() - overall_mean) / overall_sd
        strongest = z.abs().sort_values(ascending=False).index[:3]
        parts = [f"{'high' if z[f] > 0 else 'low'} {nice[f]}" for f in strongest if abs(z[f]) >= 0.5]
        rows.append({"cluster": int(c), "name": ", ".join(parts) or "near city average", "n_cells": len(members),
                     "share": len(members) / len(df),
                     **{f"mean_{f}": members[f].mean() for f in features}, **{f"z_{f}": z[f] for f in features}})
    return pd.DataFrame(rows)



def dbscan_hotspots(cells: pd.DataFrame, eps_m: float = 750, min_samples: int = 5, min_cells: int = 5) -> np.ndarray:
    """Geographic DBSCAN on cell centres (metres). Returns a hot-spot id per cell: 0 = largest hot spot,
    -1 = noise or a group smaller than `min_cells`."""
    raw = DBSCAN(eps=eps_m, min_samples=min_samples).fit_predict(cells[["x_m", "y_m"]].values)
    sizes = pd.Series(raw[raw >= 0]).value_counts()
    big = sizes[sizes >= min_cells].index                     
    renumber = {old: new for new, old in enumerate(big)}
    return np.array([renumber.get(v, -1) for v in raw])


def describe_hotspots(cells: pd.DataFrame, ids: np.ndarray, value_cols: list[str]) -> pd.DataFrame:
    rows = []
    for h in sorted(set(ids[ids >= 0])):
        sub = cells[ids == h]
        rows.append({"hotspot": int(h), "n_cells": len(sub), "area_km2": len(sub) * CELL_AREA_KM2,
                     **{f"mean_{c}": sub[c].mean() for c in value_cols},
                     "main_town": sub.town.mode().iat[0] if sub.town.notna().any() else "outside towns",
                     "dominant_cover": sub.dominant_cover.mode().iat[0], "population_2025": sub.pop_2025.sum(),
                     "lat": sub.lat.mean(), "lon": sub.lon.mean()})
    return pd.DataFrame(rows)



HEAT_FEATURES = ["lst_2024", "ndvi", "ndbi", "built_share", "log_pop_density"]
HEAT_NAMES = {"lst_2024": "LST", "ndvi": "NDVI", "ndbi": "NDBI", "built_share": "built-up", "log_pop_density": "population density"}
URBAN_FEATURES = ["ndvi_rel_change", "lst_rel_change", "pop_growth", "built_share"]
URBAN_NAMES = {"ndvi_rel_change": "vegetation change", "lst_rel_change": "heat change",
               "pop_growth": "population growth", "built_share": "built-up"}
INFRA_FEATURES = ["road_density", "major_road_density", "intersection_density", "building_density", "pop_density_2025"]
INFRA_NAMES = {"road_density": "road density", "major_road_density": "major roads", "intersection_density": "junctions",
               "building_density": "mapped buildings", "pop_density_2025": "population density"}


def main() -> None:
    land = land_cells(load_clean())
    cells = pd.DataFrame({"grid_id": land.grid_id})
    k_tables, profiles = [], []

    # A. heat profiles
    heat = land.dropna(subset=HEAT_FEATURES)
    labels, k_table = run_kmeans(heat, HEAT_FEATURES, order_by="lst_2024")
    cells.loc[heat.index, "heat_cluster"] = labels
    k_tables.append(k_table.assign(application="heat profiles"))
    profiles.append(profile_clusters(heat, labels, HEAT_FEATURES, HEAT_NAMES).assign(application="heat profiles"))

    # B. heat hot spots: the hottest 10 % of land cells (relative LST), grouped geographically
    hot_threshold = land.lst_rel_2024.quantile(0.9)
    hottest = land[land.lst_rel_2024 >= hot_threshold]
    hot_ids = dbscan_hotspots(hottest)
    cells["heat_hotspot"] = -2                                   # -2 = not among the hottest 10 %
    cells.loc[hottest.index, "heat_hotspot"] = hot_ids
    hotspots = describe_hotspots(hottest, hot_ids, ["lst_2024", "lst_rel_2024", "ndvi", "built_share"])
    save_csv(hotspots, "heat_hotspots")

    # C. urban change trajectories 2001 -> 2024
    urban = land.dropna(subset=URBAN_FEATURES)
    labels, k_table = run_kmeans(urban, URBAN_FEATURES, order_by="ndvi_rel_change")
    cells.loc[urban.index, "urban_cluster"] = labels
    k_tables.append(k_table.assign(application="urban change"))
    profiles.append(profile_clusters(urban, labels, URBAN_FEATURES, URBAN_NAMES).assign(application="urban change"))

    # D. infrastructure supply (log first: densities are very skewed)
    infra = land.dropna(subset=INFRA_FEATURES).copy()
    logged = [f"log_{f}" for f in INFRA_FEATURES]
    infra[logged] = np.log1p(infra[INFRA_FEATURES].clip(lower=0)).values
    labels, k_table = run_kmeans(infra, logged, order_by="road_density")
    cells.loc[infra.index, "infra_cluster"] = labels
    k_tables.append(k_table.assign(application="infrastructure"))
    profiles.append(profile_clusters(infra, labels, INFRA_FEATURES, INFRA_NAMES).assign(application="infrastructure"))

    for c in ("heat_cluster", "urban_cluster", "infra_cluster"):
        cells[c] = cells[c].astype("Int64")
    save_csv(cells, "clustering_cells")
    save_csv(pd.concat(k_tables), "clustering_k_selection")
    save_csv(pd.concat(profiles), "clustering_profiles")

    summary = {}
    for t, name, n in zip(k_tables, ("heat", "urban", "infra"), (len(heat), len(urban), len(infra))):
        r = t[t.chosen].iloc[0]
        summary[name] = {"k": int(r.k), "silhouette": r.silhouette, "n_cells": n}
    hot_share_bare = (hottest.dominant_cover == "bare").mean()
    summary["heat_hotspots"] = {"threshold_rel_lst": hot_threshold, "n_hottest_cells": len(hottest),
                                "n_hotspots": len(hotspots), "largest_cells": int(hotspots.n_cells.max()),
                                "max_mean_lst": hotspots.mean_lst_2024.max(), "share_hottest_bare": hot_share_bare,
                                "largest_town": hotspots.iloc[0].main_town}
    summary["heat_profiles"] = profiles[0][["cluster", "name", "n_cells", "mean_lst_2024"]].to_dict("records")
    save_summary("clustering", summary)
    print(f"step 3: heat K={summary['heat']['k']}, urban K={summary['urban']['k']}, infra K={summary['infra']['k']}, "
          f"{len(hotspots)} heat hot spots")


if __name__ == "__main__":
    main()

