"""Plain language: turns the technical results into sentences anyone can understand.

The data-mining steps name things the way a data scientist would ("high NDVI, low LST", "Built-up=>60 %",
"lift 2.9"). This module translates those names, rules and numbers into everyday words for the app. Nothing here
changes a result; it only changes how a result is said.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from data_access import cells, cluster_names, result, summary

# ------------------------------------------------------------------------------------------------ group names
# K-means groups are named automatically from their numbers, e.g. "high built-up, low LST" (step 3).
# Each "high X" / "low X" becomes an everyday phrase.
GROUP_WORDS = {
    "LST": ("hotter ground", "cooler ground"),
    "NDVI": ("more greenery", "little greenery"),
    "NDBI": ("many hard surfaces", "few hard surfaces"),
    "built-up": ("mostly built-up", "little built-up land"),
    "population density": ("crowded", "few residents"),
    "vegetation change": ("became relatively greener", "became relatively less green"),
    "heat change": ("became relatively hotter", "became relatively cooler"),
    "population growth": ("many new residents", "few new residents"),
    "road density": ("many roads", "few roads"),
    "major roads": ("major roads nearby", "away from major roads"),
    "junctions": ("many junctions", "few junctions"),
    "mapped buildings": ("many mapped buildings", "few mapped buildings"),
    "heat": ("hot", "cool"),
    "flood": ("flood-prone", "low flood risk"),
    "urbanization": ("growing fast", "little growth"),
    "environmental": ("little greenery", "greener than most"),
}


def group_phrase(technical_name: str) -> str:
    """'high built-up, low LST' -> 'Mostly built-up, cooler ground'."""
    if technical_name.strip() == "near city average":
        return "Typical for Karachi"
    words = []
    for part in technical_name.split(","):
        level, _, variable = part.strip().partition(" ")
        high, low = GROUP_WORDS.get(variable, (f"more {variable}", f"less {variable}"))
        words.append(high if level == "high" else low)
    text = ", ".join(words)
    return text[:1].upper() + text[1:]


@st.cache_resource(show_spinner=False)
def group_names(version: str) -> dict[str, dict[int, str]]:
    """Plain names of every K-means group: {application: {cluster number: name}}."""
    return {app: {c: group_phrase(n) for c, n in groups.items()} for app, groups in cluster_names(version).items()}


def group_label(names: dict, application: str, value) -> str:
    if not is_num(value):
        return "Not analysed (some measurements missing)"
    return f"Group {int(value) + 1}: {names.get(application, {}).get(int(value), '')}"


# ------------------------------------------------------------------------------------------------ rules
RULE_WORDS = {
    "Surface heat=Low": "the ground stays relatively cool",
    "Surface heat=Medium": "the ground is about as hot as usual",
    "Surface heat=High": "the ground gets very hot",
    "Built-up=<20 %": "buildings cover less than 20 % of the area",
    "Built-up=20-60 %": "buildings cover 20–60 % of the area",
    "Built-up=>60 %": "buildings cover more than 60 % of the area",
    "Vegetation=Sparse": "there is little greenery",
    "Vegetation=Moderate": "there is some greenery",
    "Vegetation=Dense": "it is green (for Karachi)",
    "Bare ground=Low": "there is little bare ground",
    "Bare ground=Medium": "part of the ground is bare",
    "Bare ground=High": "most of the ground is bare",
    "Population density=None (<1/km2)": "almost nobody lives there",
    "Population density=Low (1-1,000/km2)": "few people live there",
    "Population density=High (>1,000/km2)": "more than 1,000 people live per km²",
    "Distance to coast=Near": "it is close to the sea",
    "Distance to coast=Mid": "it is a medium distance from the sea",
    "Distance to coast=Far": "it is far from the sea",
    "Elevation=Low": "the land is low",
    "Elevation=Medium": "the land is of medium height",
    "Elevation=High": "the land is high",
    "Elevation=<=10 m": "the land is less than 10 m above sea level",
    "Elevation=10-30 m": "the land is 10–30 m above sea level",
    "Elevation=30-100 m": "the land is 30–100 m above sea level",
    "Elevation=>100 m": "the land is more than 100 m above sea level",
    "Terrain=Depression": "the land lies in a hollow",
    "Terrain=Neutral": "the land is neither a hollow nor a ridge",
    "Terrain=Raised": "the land is raised",
    "Slope=Flat (<2 deg)": "the land is flat",
    "Slope=Gentle (2-5 deg)": "the land slopes gently",
    "Slope=Steep (>5 deg)": "the land is steep",
    "Waterway distance=<250 m": "a stream or river is less than 250 m away",
    "Waterway distance=250-1000 m": "a stream or river is 250 m – 1 km away",
    "Waterway distance=>=1 km": "the nearest stream or river is over 1 km away",
    "Drain distance=<250 m": "a mapped drain is less than 250 m away",
    "Drain distance=250-1000 m": "a mapped drain is 250 m – 1 km away",
    "Drain distance=>=1 km": "the nearest mapped drain is over 1 km away",
    "Monsoon rainfall=Low": "it gets less monsoon rain than most of Karachi",
    "Monsoon rainfall=Medium": "it gets average monsoon rain",
    "Monsoon rainfall=High": "it gets more monsoon rain than most of Karachi",
    "Intermittent water=Observed": "satellites have seen water collect there",
}


def rule_item(item: str) -> str:
    item = item.strip()
    if item in RULE_WORDS:
        return RULE_WORDS[item]
    variable, _, value = item.partition("=")
    return f"{variable.lower()} is {value}"


def join_and(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def rule_sentence(if_text: str, then_text: str, confidence: float, lift: float) -> str:
    """'Built-up=>60 %' -> 'Surface heat=Low' (0.97, 2.9) as one plain sentence (HTML)."""
    conditions = join_and([rule_item(x) for x in if_text.split(" AND ")])
    return (f"Where <b>{conditions}</b>, {rule_item(then_text)} in <b>{confidence:.0%}</b> of cases "
            f"— {lift:.1f}× more often than across Karachi as a whole.")


# ------------------------------------------------------------------------------------------------ cell words
COVER_WORDS = {"built": "buildings", "bare": "bare ground", "shrub": "shrubs", "grass": "grass", "crop": "farmland",
               "tree": "trees", "mangrove": "mangroves", "water": "water", "wetland": "wetland", "moss": "moss"}


def is_num(v) -> bool:
    return v is not None and not (isinstance(v, float) and np.isnan(v)) and not pd.isna(v)


def level_word(share: float) -> str:
    """0..1 (share of Karachi below this area) -> a word."""
    return ("very low", "low", "medium", "high", "very high")[min(4, int(share * 5))]


# measurements that make an area stand out: column, phrase when high, phrase when low (None = skip)
STAND_OUT = [
    ("lst_rel_2024", "Hotter ground than {p} % of Karachi", "Cooler ground than {q} % of Karachi"),
    ("ndvi", "Greener than {p} % of Karachi", "Less greenery than {q} % of Karachi"),
    ("built_share", "More built-up than {p} % of Karachi", None),
    ("pop_density_2025", "More crowded than {p} % of Karachi", None),
    ("pop_growth", "Population grew faster than in {p} % of Karachi", None),
    ("elevation_m", "Higher ground than {p} % of Karachi", "Lower-lying than {q} % of Karachi"),
    ("water_occurrence_pct", "Water seen more often than in {p} % of Karachi", None),
    ("road_density", "More roads than {p} % of Karachi", None),
    ("dist_coast_m", "Further from the sea than {p} % of Karachi", "Closer to the sea than {q} % of Karachi"),
]


def stand_out(pct: pd.Series, n: int = 3) -> list[str]:
    """The (up to) n ways this area differs most from the rest of Karachi, as sentences."""
    found = []
    for col, high, low in STAND_OUT:
        p = pct.get(col)
        if not is_num(p):
            continue
        shown_p, shown_q = min(round(p), 99), min(round(100 - p), 99)   # never "more than 100 % of Karachi"
        if p >= 85:
            found.append((p, high.format(p=shown_p, q=shown_q)))
        elif p <= 15 and low:
            found.append((100 - p, low.format(p=shown_p, q=shown_q)))
    return [text for _, text in sorted(found, reverse=True)[:n]]


# ------------------------------------------------------------------------------------------------ facts
@st.cache_resource(show_spinner=False)
def facts(version: str) -> dict:
    """Plain numbers computed from the results, for the Overview and What-we-found pages."""
    s = summary(version)
    df = cells(version)
    spots = result("heat_hotspots", version)
    complete = df.dropna(subset=["dim_heat", "dim_flood"])
    hottest = complete[complete.dim_heat >= complete.dim_heat.quantile(0.8)]
    flood_line = complete.dim_flood.quantile(0.8)
    e = s["exploration"]
    return {
        "area_km2": s["preprocessing"]["area_km2_land"],
        "n_areas": s["preprocessing"]["n_land_cells"],
        "population_2015": e["population_2015"],
        "population_2025": e["population_2025"],
        "population_growth": e["population_2025"] / e["population_2015"] - 1,
        "hotspot_people": float(spots.population_2025.sum()),
        "hotspot_area": float(spots.area_km2.sum()),
        "hotspot_count": len(spots),
        "hotspot_bare": int((spots.dominant_cover == "bare").sum()),
        "hot_and_flood_share": float((hottest.dim_flood >= flood_line).mean()),
        "very_high_people": s["vulnerability"]["population_very_high"],
    }


# ------------------------------------------------------------------------------------------------ decision tree
FEATURE_WORDS = {"elevation_m": "Height above sea level", "dist_waterway_m": "Distance to a stream or river",
                 "built_share": "Share covered by buildings", "dist_coast_m": "Distance to the sea", "slope_deg": "Steepness",
                 "terrain_position_m": "Hollow or ridge", "ndvi": "Greenery", "bare_share": "Bare ground",
                 "dist_drain_m": "Distance to a drain", "rain_monsoon_normal_mm": "Monsoon rain",
                 "vegetation_share": "Covered by plants", "log_pop_density": "People per km²"}


def tree_question(feat: str, val: float) -> str:
    """One split of the decision tree as a yes/no question ('yes' = value <= threshold)."""
    return {"elevation_m": f"Is the land lower than {val:.1f} m above sea level?",
            "built_share": f"Do buildings cover {val:.0%} of the area or less?",
            "dist_waterway_m": f"Is a stream or river within {val:,.0f} m?",
            "dist_coast_m": f"Is the sea within {val / 1000:.1f} km?",
            "dist_drain_m": f"Is a drain within {val:,.0f} m?",
            "slope_deg": f"Is the slope {val:.1f}° or less?",
            "ndvi": f"Is the greenness {val:.2f} or less?"}.get(feat, f"Is “{FEATURE_WORDS.get(feat, feat)}” {val:g} or less?")


def _parse(lines: list[str], i: int) -> tuple[dict, int]:
    text = lines[i].split("--- ", 1)[1].strip()
    if text.startswith("class:"):
        return {"leaf": int(float(text.split(":")[1]))}, i + 1
    feat, _, val = text.split()
    yes, j = _parse(lines, i + 1)
    no, k = _parse(lines, j + 1)          # lines[j] is the matching "feat >  val" line
    if "leaf" in yes and "leaf" in no and yes["leaf"] == no["leaf"]:   # same answer either way: skip the question
        return yes, k
    return {"feat": feat, "val": float(val), "yes": yes, "no": no}, k


def parse_tree(text: str) -> dict:
    """sklearn export_text (results/classification_tree_rules.txt) -> nested dict of questions and answers."""
    lines = [ln for ln in text.splitlines() if "--- " in ln]
    return _parse(lines, 0)[0]


def tree_features(node: dict) -> list[str]:
    """Measurements the tree asks about, in the order they first appear."""
    if "leaf" in node:
        return []
    out = [node["feat"]]
    for child in (node["yes"], node["no"]):
        out += [f for f in tree_features(child) if f not in out]
    return out


def tree_walk(node: dict, values: dict) -> tuple[int, list[tuple[str, bool]]]:
    """Follow the tree for one place: (answer 1 = water likely / 0 = dry, [(question, yes?), ...])."""
    path = []
    while "leaf" not in node:
        yes = values[node["feat"]] <= node["val"]
        path.append((tree_question(node["feat"], node["val"]), yes))
        node = node["yes"] if yes else node["no"]
    return node["leaf"], path
