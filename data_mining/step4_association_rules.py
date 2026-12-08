"""STEP 4 - ASSOCIATION RULE MINING (Apriori)
===========================================

Concept
-------
Association rules find conditions that frequently occur TOGETHER, written  IF {A, B} THEN {C}.
Every record becomes a "transaction" (a basket of items such as "Elevation=<=10 m", "Built-up=High").

  support     = share of all records containing A, B and C              (how common the rule is)
  confidence  = support(A,B,C) / support(A,B)                           (how often C holds when A,B hold)
  lift        = confidence / support(C)                                 (how many times MORE likely C is
                                                                         when A,B hold; lift > 1 = positive link)

Apriori first finds all "frequent itemsets" (support >= minimum), using the rule that every subset of a
frequent itemset must itself be frequent, then turns them into rules that pass minimum confidence and lift.
Numeric columns must be discretized first (Low / Medium / High, or meaningful physical ranges).
Rules describe co-occurrence, never cause and effect.

How KUVIS uses it
-----------------
  A. Heat rules   - which land-surface conditions go together with High (or Low) relative surface heat?
                    Items: tertiles of vegetation, bare ground, distance to the sea and elevation; built-up
                    (<20 %, 20-60 %, >60 %) and population density (<1, 1-1,000, >1,000 per km2) in fixed
                    ranges, because half of the land cells have no buildings and a third have no people, so
                    equal thirds are impossible. Thresholds: support >= 5 %, confidence >= 60 %, lift >= 1.2.
  B. Flood rules  - which terrain / drainage / rainfall conditions go together with OBSERVED INTERMITTENT
                    SURFACE WATER (water seen in some months but not all; JRC satellite record 1984-2021)?
                    That outcome is rare (~7 % of cells), so thresholds are set relative to it: support >=
                    max(1 %, base rate / 4), confidence >= 2 x base rate, lift >= 2.
                    Each flood rule is then checked against Sentinel-1 radar flood water from the 2020/2022
                    storms, which the rules never saw ("sar_lift" = how much more often radar saw flooding).

A rule is dropped as redundant when a shorter rule with the same conclusion is (almost) as strong
(lift within 2 %): "IF A THEN C" already says what "IF A, B THEN C" says.

Output: results/rules_heat.csv, results/rules_flood.csv
Run:    python data_mining/step4_association_rules.py
"""

from __future__ import annotations

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

from common import load_clean, land_cells, save_csv, save_summary
from step1_preprocessing import bins, tertiles

SAR_FLOODED = 0.02          # a cell counts as radar-flooded when >= 2 % of it turned into open water
INTERMITTENT = 0.02         # ... and as "intermittent water observed" when >= 2 % of its pixels are seasonal water


def to_transactions(items: pd.DataFrame) -> pd.DataFrame:
    """One-hot table: one True/False column per "Variable=Level" item. Missing values give no item."""
    columns = {}
    for var in items.columns:
        for level in items[var].dropna().unique():
            columns[f"{var}={level}"] = (items[var] == level).fillna(False).values
    return pd.DataFrame(columns, index=items.index)


def mine_rules(onehot: pd.DataFrame, conclusions: list[str], min_support: float, min_confidence: float,
               min_lift: float, max_items: int = 4) -> pd.DataFrame:
    frequent = apriori(onehot, min_support=min_support, use_colnames=True, max_len=max_items)
    rules = association_rules(frequent, metric="confidence", min_threshold=min_confidence)
    rules = rules[(rules.lift >= min_lift) & rules.consequents.apply(lambda c: len(c) == 1 and next(iter(c)) in conclusions)]
    # an IF-part may not contain the conclusion's own variable (e.g. "Surface heat=Medium -> Surface heat=High")
    rules = rules[[not any(a.split("=")[0] == next(iter(c)).split("=")[0] for a in ante)
                   for ante, c in zip(rules.antecedents, rules.consequents)]]
    rules = drop_redundant(rules.reset_index(drop=True))
    return pd.DataFrame({
        "if": rules.antecedents.apply(lambda a: " AND ".join(sorted(a))),
        "then": rules.consequents.apply(lambda c: next(iter(c))),
        "n_conditions": rules.antecedents.apply(len),
        "support": rules.support.round(4), "confidence": rules.confidence.round(4), "lift": rules.lift.round(3),
        "antecedents": rules.antecedents.apply(sorted),
    }).sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)


def drop_redundant(rules: pd.DataFrame, tolerance: float = 0.02) -> pd.DataFrame:
    keep = []
    for i, r in rules.iterrows():
        shorter_as_good = ((rules.consequents == r.consequents) & rules.antecedents.apply(lambda a: a < r.antecedents)
                           & (rules.lift >= r.lift * (1 - tolerance)))
        if not shorter_as_good.any():
            keep.append(i)
    return rules.loc[keep]


def heat_rules(land: pd.DataFrame) -> pd.DataFrame:
    cells = land.dropna(subset=["lst_2024", "ndvi", "ndbi", "log_pop_density"])   # same cells as the heat clusters
    items = pd.DataFrame({
        "Surface heat": tertiles(cells.lst_rel_2024),
        # over half of the land cells have 0 % built-up, so equal thirds are impossible -> fixed ranges instead
        "Built-up": bins(cells.built_share, [-1, 0.2, 0.6, 1.01], ["<20 %", "20-60 %", ">60 %"]),
        "Vegetation": tertiles(cells.ndvi, ("Sparse", "Moderate", "Dense")),
        "Bare ground": tertiles(cells.bare_share),
        # a third of the land is uninhabited (0 people) -> fixed ranges that give roughly equal thirds
        "Population density": bins(cells.pop_density_2025, [-1, 1, 1000, 1e9],
                                   ["None (<1/km2)", "Low (1-1,000/km2)", "High (>1,000/km2)"]),
        "Distance to coast": tertiles(cells.dist_coast_m, ("Near", "Mid", "Far")),
        "Elevation": tertiles(cells.elevation_m),
    }, index=cells.index)
    onehot = to_transactions(items)
    return mine_rules(onehot, ["Surface heat=High", "Surface heat=Low"], 0.05, 0.6, 1.2), len(onehot)


def flood_rules(land: pd.DataFrame):
    cells = land[land.permanent_water_share <= 0.5]            # rivers, lakes and the sea are not "intermittent"
    observed = (cells.seasonal_water_share >= INTERMITTENT).map({True: "Observed", False: "Not observed"})
    items = pd.DataFrame({
        "Elevation": bins(cells.elevation_m, [-1e9, 10, 30, 100, 1e9], ["<=10 m", "10-30 m", "30-100 m", ">100 m"]),
        "Terrain": tertiles(cells.terrain_position_m, ("Depression", "Neutral", "Raised")),
        "Slope": bins(cells.slope_deg, [-1, 2, 5, 90], ["Flat (<2 deg)", "Gentle (2-5 deg)", "Steep (>5 deg)"]),
        "Built-up": bins(cells.built_share, [-1, 0.2, 0.6, 1.01], ["<20 %", "20-60 %", ">60 %"]),
        "Vegetation": tertiles(cells.ndvi, ("Sparse", "Moderate", "Dense")),
        "Waterway distance": bins(cells.dist_waterway_m, [-1, 250, 1000, 1e9], ["<250 m", "250-1000 m", ">=1 km"]),
        "Drain distance": bins(cells.dist_drain_m, [-1, 250, 1000, 1e9], ["<250 m", "250-1000 m", ">=1 km"]),
        "Monsoon rainfall": tertiles(cells.rain_monsoon_normal_mm),
        "Intermittent water": observed,
    }, index=cells.index)
    onehot = to_transactions(items)
    base_rate = onehot["Intermittent water=Observed"].mean()
    rules = mine_rules(onehot, ["Intermittent water=Observed"], min_support=min(0.05, max(0.01, base_rate / 4)),
                       min_confidence=max(0.1, 2 * base_rate), min_lift=2.0)

    # independent check with radar flood water (cells covered by Sentinel-1 only)
    radar = cells.sar_flood_share.notna()
    flooded = cells.loc[radar, "sar_flood_share"] >= SAR_FLOODED
    radar_base = flooded.mean()
    sar_rate, sar_lift = [], []
    for antecedents in rules.antecedents:
        match = onehot.loc[radar, antecedents].all(axis=1)
        rate = flooded[match].mean() if match.sum() >= 20 else float("nan")
        sar_rate.append(round(rate, 4))
        sar_lift.append(round(rate / radar_base, 2))
    rules["radar_flood_rate"], rules["sar_lift"] = sar_rate, sar_lift
    return rules, len(onehot), base_rate, radar_base


def main() -> None:
    land = land_cells(load_clean())
    heat, n_heat = heat_rules(land)
    flood, n_flood, base_rate, radar_base = flood_rules(land)
    save_csv(heat.drop(columns="antecedents"), "rules_heat")
    save_csv(flood.drop(columns="antecedents"), "rules_flood")
    top_heat = heat[heat.then == "Surface heat=High"].head(1)
    save_summary("association_rules", {
        "heat": {"n_transactions": n_heat, "n_rules": len(heat),
                 "n_rules_high": int((heat.then == "Surface heat=High").sum()),
                 "top_high_rule": top_heat[["if", "confidence", "lift"]].to_dict("records")},
        "flood": {"n_transactions": n_flood, "n_rules": len(flood), "base_rate": base_rate,
                  "top_rule": flood.head(1)[["if", "support", "confidence", "lift"]].to_dict("records"),
                  "radar_base_rate": radar_base,
                  "rules_checked_with_radar": int(flood.sar_lift.notna().sum()),
                  "rules_with_sar_lift_above_1": int((flood.sar_lift > 1).sum()),
                  "median_sar_lift": float(flood.sar_lift.median())},
    })
    print(f"step 4: {len(heat)} heat rules, {len(flood)} flood rules (base rate {base_rate:.1%}); "
          f"{int((flood.sar_lift > 1).sum())}/{int(flood.sar_lift.notna().sum())} flood rules also raise radar flood rate")


if __name__ == "__main__":
    main()
