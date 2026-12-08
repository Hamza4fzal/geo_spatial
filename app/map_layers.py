"""Map layers: what each layer shows, how it is coloured, and the small JSON files the map loads.

Why JSON files?  Streamlit re-runs the script on every click. If the 13,187 coloured cells were embedded in the
map each time, every click would send ~1 MB to the browser. Instead each layer is written ONCE to
app/static/layers/<layer>.json; the map only receives the file's address, and the browser downloads it once and
keeps it in its cache. Switching layers or clicking a cell therefore sends almost nothing.

Every file lists the same land cells in the same order (sorted by grid_id). The n-th record is always the same
cell, so a click on the map can be turned back into a grid_id from its position in the list.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import streamlit as st

from data_access import ROOT, cells
from plain import group_names

STATIC = ROOT / "app" / "static"
LAYER_DIR = STATIC / "layers"
URL_PREFIX = "/app/static/layers"

NO_DATA = (205, 205, 205, 70)     # light grey, mostly transparent
BACKGROUND = (205, 205, 205, 45)  # cells that are not part of a sparse layer (e.g. not anomalous)

# colour ramps (light -> dark, or low -> high)
PALETTES = {
    "heat": ["#fff3c4", "#fdc871", "#f98e47", "#e2552c", "#b0222b", "#6d0b24"],
    "blue_red": ["#2b5c9e", "#6fa3d2", "#c9e0ee", "#f6f2ea", "#f6c3a5", "#e0735a", "#b2242f"],
    "brown_green": ["#8a4f12", "#cc9a52", "#efdcaf", "#f4f2ea", "#b9e0d6", "#4fa89a", "#0f6b5c"],
    "greens": ["#f3f1e4", "#d6e7b5", "#9ccc84", "#56a35f", "#1f7442", "#0b4228"],
    "blues": ["#eef4f8", "#c4dbeb", "#86b8db", "#4a8cc4", "#1f5fa6", "#0b3473"],
    "terrain": ["#1d6e5c", "#6fae79", "#d9dc9c", "#e0b874", "#b07a4c", "#6b4630"],
    "purples": ["#f4f1f8", "#d7cfe6", "#ac9fcd", "#806bb0", "#59409a", "#33196e"],
    "greys": ["#f2f1ee", "#cfcdc6", "#a19f97", "#6f6d66", "#45443f", "#1f1e1b"],
    "uvi": ["#1a8a5a", "#8cc66e", "#f1e48a", "#f6a65a", "#e05a3a", "#a4161a"],
    "oranges": ["#fbf1e3", "#f9d3a5", "#f4a95f", "#e2772b", "#b44d12", "#6f2a06"],
}
CLUSTER_COLORS = ["#2a9d8f", "#7b6fb2", "#e9a03b", "#d1495b", "#5a8f29", "#3d6fb6", "#9c6644", "#8d99ae"]


def hex_rgb(h: str) -> tuple[int, int, int]:
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


@dataclass
class MapLayer:
    id: str
    theme: str
    title: str
    column: str
    kind: str                       # "seq" (low -> high), "div" (around 0) or "cat" (categories)
    unit: str = ""
    decimals: int = 1
    palette: str = "blues"
    scale: str = "linear"           # "linear" or "log" (for very skewed values)
    vmin: float | None = None       # fixed colour range; default = 2nd..98th percentile
    vmax: float | None = None
    categories: dict = field(default_factory=dict)   # value -> (label, colour or None for background)
    source: str = ""
    note: str = ""                  # one plain sentence: what the colours mean
    low: str = ""                   # word under the left end of the colour bar
    high: str = ""                  # word under the right end
    factor: float = 1               # values are shown multiplied by this (e.g. 100 for shares -> %)


def _layers() -> list[MapLayer]:
    L = MapLayer
    layers = [
        # ---------------------------------------------------------------------------------------------- heat
        L("lst_2024", "Heat", "Ground temperature, summer 2024", "lst_2024", "seq", "°C", 1, "heat",
          source="Landsat 8/9 satellites, Apr–Jun 2023–25", low="cooler", high="hotter",
          note="How hot the ground surface gets on summer mornings, measured from space. This is the ground, not the air."),
        L("lst_rel_2024", "Heat", "Hotter or cooler than usual (2024)", "lst_rel_2024", "div", "°C compared with a typical spot",
          1, "blue_red", source="Landsat 8/9 satellites", low="cooler than usual", high="hotter than usual",
          note="Red areas are hotter than a typical spot in Karachi in the same summer; blue areas are cooler."),
        L("heat_cluster", "Heat", "Kinds of areas, by heat", "heat_cluster", "cat", source="Grouping by computer (step 3)",
          note="The computer sorted all areas into groups that look alike in temperature, greenery, buildings and people."),
        L("heat_hotspot", "Heat", "Heat hot spots", "heat_hotspot", "cat", source="Hot-spot search (step 3)",
          note="Large patches where the very hottest areas sit side by side.",
          categories={"hot": ("Heat hot spot", "#c0262d"), -1: ("Very hot, but on its own", "#f4a582"),
                      -2: ("Other areas", None)}),
        L("heat_anomaly", "Heat", "Unusually hot or cool places", "heat_anomaly", "cat", source="Odd-one-out search (step 6)",
          note="Areas much hotter or cooler than you would expect for their kind of land, their neighbours and their past.",
          categories={"warmer than context": ("Unusually hot", "#d7301f"),
                      "cooler than context": ("Unusually cool", "#2b6cb0"), "normal": ("Nothing unusual", None)}),
        # --------------------------------------------------------------------------------------------- flood
        L("elevation", "Flood", "Height above sea level", "elevation_m", "seq", "metres", 0, "terrain", "log", vmin=0,
          source="NASADEM elevation model", low="low land", high="high land",
          note="Rainwater runs downhill: low land near the sea and along rivers is where it ends up."),
        L("rain", "Flood", "Monsoon rain in a normal year", "rain_monsoon_normal_mm", "seq", "mm, June–September", 0, "blues",
          source="CHIRPS rainfall, 1991–2020", low="less rain", high="more rain",
          note="Average monsoon rainfall. Measured on a coarse grid (about 5 km), so neighbouring areas share values."),
        L("water_occurrence", "Flood", "How often water was seen", "water_occurrence_pct", "seq", "% of satellite images", 1,
          "blues", "log", vmin=0, vmax=100, source="JRC Global Surface Water, 1984–2021", low="never", high="always",
          note="Share of 37 years of satellite images that showed open water here."),
        L("water_observed", "Flood", "Water seen collecting (past records)", "water_observed", "cat",
          source="JRC Global Surface Water", note="Places where satellites saw water come and go: the examples the "
                                                  "prediction model learned from.",
          categories={1: ("Water seen at times", "#1f5fa6"), 0: ("Not seen", None)}),
        L("flood_probability", "Flood", "Where water is likely to collect (prediction)", "flood_probability", "seq",
          "score from 0 to 1", 2, "blues", vmin=0, vmax=1, source="Prediction model (step 5)", low="unlikely", high="likely",
          note="A computer model's estimate, mostly based on how low the land is. Each area was scored by a model that "
               "had never seen that part of the city."),
        L("sar_flood", "Flood", "Flooding seen by radar (2020 and 2022 storms)", "sar_flood_share", "seq", "% of the area under water",
          1, "blues", vmin=0, vmax=0.2, factor=100, source="Sentinel-1 radar, up to 2 days after the heaviest rain",
          low="none seen", high="20 % or more",
          note="Radar satellites see water through clouds, but not between tall buildings: 0 means not seen, not dry."),
        # -------------------------------------------------------------------------------------- urban growth
        L("ndvi", "Urban growth", "Greenery today", "ndvi", "seq", "greenness (0 = bare, 1 = lush)", 2, "greens", vmin=0,
          source="Sentinel-2 satellite, winter 2023/24", low="bare", high="green",
          note="How green the area is: plants, trees, crops and parks."),
        L("ndvi_change", "Urban growth", "Greener or less green since 2001", "ndvi_rel_change", "div",
          "change in greenness compared with the city", 3, "brown_green", source="Landsat satellites, 2001 and 2024",
          low="lost greenery", high="became greener",
          note="Green = became greener than Karachi as a whole; brown = lost greenery compared with the rest of the city."),
        L("built", "Urban growth", "Built-up land", "built_share", "seq", "% of the area covered by buildings", 0, "greys",
          vmin=0, vmax=1, factor=100, source="ESA WorldCover 2021", low="open land", high="fully built",
          note="How much of each area is covered by buildings, roads and other hard surfaces."),
        L("built_change", "Urban growth", "New buildings, 2005 → 2017", "built_change_2005_2017", "div",
          "change in built-up share, percentage points", 0, "brown_green", factor=100, source="World Bank land-use maps",
          low="fewer buildings", high="more buildings", note="Only where land-use maps exist for both years."),
        L("pop_density", "Urban growth", "People per km² (2025)", "pop_density_2025", "seq", "people per km²", 0, "purples",
          "log", vmin=0, source="WorldPop population model", low="empty", high="crowded",
          note="Estimated number of residents per square kilometre."),
        L("urban_cluster", "Urban growth", "How areas changed since 2001", "urban_cluster", "cat",
          source="Grouping by computer (step 3)",
          note="Groups of areas that changed in similar ways: new residents, buildings, greenery and temperature."),
        L("change_anomaly", "Urban growth", "Unusual change since 2001", "change_anomaly", "cat",
          source="Odd-one-out search (step 6)", note="Areas that changed far more than areas that looked similar in 2001.",
          categories={"unusual vegetation loss": ("Lost greenery unusually fast", "#a6611a"),
                      "unusual vegetation gain": ("Became unusually greener", "#018571"), "normal": ("Nothing unusual", None)}),
        # ------------------------------------------------------------------------------------ infrastructure
        L("roads", "Infrastructure", "Roads", "road_density", "seq", "km of road per km²", 1, "greys", "log", vmin=0,
          source="OpenStreetMap", low="few roads", high="many roads",
          note="How much road is mapped here. It says nothing about traffic."),
        L("buildings", "Infrastructure", "Mapped buildings", "building_density", "seq", "buildings per km²", 0, "oranges",
          "log", vmin=0, source="OpenStreetMap", low="few", high="many",
          note="Buildings drawn on OpenStreetMap by volunteers. Many crowded areas are only partly mapped."),
        L("infra_cluster", "Infrastructure", "Kinds of areas, by roads and buildings", "infra_cluster", "cat",
          source="Grouping by computer (step 3)", note="Groups of areas with similar roads, junctions, buildings and people."),
        # ------------------------------------------------------------------------------------- vulnerability
        L("uvi", "Vulnerability", "Overall stress score", "uvi", "seq", "0 = least, 1 = most stressed", 2, "uvi",
          source="Stress score (step 7)", low="less stress", high="more stress",
          note="Heat, flood risk, growth pressure and lack of greenery combined, each counting equally."),
        L("uvi_class", "Vulnerability", "Stress level", "uvi_class", "cat", source="Stress score (step 7)",
          note="Karachi split into five equal-sized groups, from least to most stressed.",
          categories={"Very low": ("Very low", "#1a8a5a"), "Low": ("Low", "#8cc66e"), "Moderate": ("Moderate", "#f1e48a"),
                      "High": ("High", "#f39a4e"), "Very high": ("Very high", "#c7262b")}),
        L("dim_heat", "Vulnerability", "Heat stress", "dim_heat", "seq", "0 = coolest, 1 = hottest", 2, "uvi", vmin=0, vmax=1,
          source="Stress score (step 7)", low="low", high="high",
          note="How hot the ground is compared with the rest of Karachi, in 2024 and on average since 2015."),
        L("dim_flood", "Vulnerability", "Flood risk", "dim_flood", "seq", "0 = safest, 1 = most at risk", 2, "uvi", vmin=0,
          vmax=1, source="Stress score (step 7)", low="low", high="high",
          note="Low land, hollows, hard surfaces, heavy rain and water seen in the past."),
        L("dim_urbanization", "Vulnerability", "Growth pressure", "dim_urbanization", "seq", "0 = little, 1 = fastest", 2,
          "uvi", vmin=0, vmax=1, source="Stress score (step 7)", low="low", high="high",
          note="How fast new residents and new buildings arrived."),
        L("dim_environmental", "Vulnerability", "Lack of greenery", "dim_environmental", "seq", "0 = greenest, 1 = barest", 2,
          "uvi", vmin=0, vmax=1, source="Stress score (step 7)", low="low", high="high",
          note="Little greenery today, or greenery lost since 2001."),
        L("stress_regime", "Vulnerability", "Type of stress", "stress_regime", "cat", source="Grouping by computer (step 7)",
          note="Groups of areas with the same mix of stresses."),
        L("stress_hotspot", "Vulnerability", "Stress hot spots", "stress_hotspot", "cat", source="Hot-spot search (step 7)",
          note="Large patches where the 10 % most stressed areas sit side by side.",
          categories={"hot": ("Stress hot spot", "#a4161a"), -1: ("Highly stressed, on its own", "#f6a65a"),
                      -2: ("Other areas", None)}),
        L("rank_range", "Vulnerability", "How certain is the ranking?", "rank_range", "seq",
          "spread of possible ranks (out of 100)", 0, "oranges", vmin=0, vmax=100, source="Weight test (step 7)",
          low="certain", high="depends on the weights",
          note="Light = the area ranks about the same however heat, flooding, growth and greenery are weighed. "
               "Dark = its rank changes a lot."),
    ]
    for y in (2001, 2010, 2015, 2020, 2024):
        layers.append(L(f"hist_heat_{y}", "History", f"Hotter or cooler than usual, {y}", f"lst_rel_{y}", "div",
                        "°C compared with a typical spot", 1, "blue_red", source=f"Landsat satellites, Apr–Jun {y - 1}–{y + 1}",
                        low="cooler than usual", high="hotter than usual",
                        note="The same colours are used for every year, so the years can be compared."))
        layers.append(L(f"hist_ndvi_{y}", "History", f"Greenery, {y}", f"ndvi_{y}", "seq", "greenness", 2, "greens",
                        vmin=0, source=f"Landsat satellites, Apr–Jun {y - 1}–{y + 1}", low="bare", high="green",
                        note="The same colours are used for every year, so the years can be compared."))
    return layers


LAYERS = _layers()
BY_ID = {layer.id: layer for layer in LAYERS}
THEMES = ["Heat", "Flood", "Urban growth", "Infrastructure", "Vulnerability", "History"]
THEME_LABELS = {"Heat": ":material/local_fire_department: Heat", "Flood": ":material/water_drop: Flooding",
                "Urban growth": ":material/apartment: City growth", "Infrastructure": ":material/route: Roads & buildings",
                "Vulnerability": ":material/crisis_alert: Overall stress", "History": ":material/history: Time travel"}


# ------------------------------------------------------------------------------------------------- colouring
def _ramp(t: np.ndarray, palette: str) -> np.ndarray:
    """t in 0..1 -> RGB by linear interpolation between the palette's colours."""
    stops = np.array([hex_rgb(h) for h in PALETTES[palette]], dtype=float)
    pos = np.linspace(0, 1, len(stops))
    return np.stack([np.interp(t, pos, stops[:, k]) for k in range(3)], axis=1).round().astype(int)


def _range(layer: MapLayer, values: pd.Series, shared: pd.Series | None = None) -> tuple[float, float]:
    ref = shared if shared is not None else values
    lo = layer.vmin if layer.vmin is not None else float(ref.quantile(0.02))
    hi = layer.vmax if layer.vmax is not None else float(ref.quantile(0.98))
    if layer.kind == "div":
        m = max(abs(float(ref.quantile(0.02))), abs(float(ref.quantile(0.98))))
        lo, hi = -m, m
    if layer.scale == "log" and layer.vmax is None:
        hi = float(ref.quantile(0.99))
    return lo, hi


def _forward(v, layer, lo):
    return np.log1p(np.clip(v, lo, None) - lo) if layer.scale == "log" else v


def legend_continuous(layer: MapLayer, lo: float, hi: float) -> dict:
    """Colour bar with 5 tick values (back-transformed for log layers)."""
    f_lo, f_hi = _forward(lo, layer, lo), _forward(hi, layer, lo)
    ticks_t = np.linspace(0, 1, 5)
    tick_values = (np.expm1(f_lo + ticks_t * (f_hi - f_lo)) + lo) if layer.scale == "log" else lo + ticks_t * (hi - lo)
    return {"type": "ramp", "colors": PALETTES[layer.palette], "ticks": [float(x) * layer.factor for x in tick_values],
            "unit": layer.unit, "decimals": layer.decimals}


def colours_continuous(layer: MapLayer, values: pd.Series, lo: float, hi: float) -> list:
    """One [r, g, b, a] per cell: value scaled to 0..1 between lo and hi, then looked up on the palette."""
    f_lo, f_hi = _forward(lo, layer, lo), _forward(hi, layer, lo)
    t = np.clip((_forward(values.values, layer, lo) - f_lo) / (f_hi - f_lo), 0, 1)
    rgb = _ramp(np.nan_to_num(t), layer.palette)
    return [list(NO_DATA) if np.isnan(v) else [int(r), int(g), int(b), 255] for v, (r, g, b) in zip(values.values, rgb)]


def categories_for(layer: MapLayer, values: pd.Series, version: str) -> dict:
    """value -> (label, colour). Cluster layers get their generated cluster names."""
    if layer.categories and "hot" not in layer.categories:
        return layer.categories
    if layer.categories:   # DBSCAN layers: every hot-spot id >= 0 shares the "hot" style
        hot_label, hot_colour = layer.categories["hot"]
        cats = {k: v for k, v in layer.categories.items() if k != "hot"}
        for h in sorted(values.dropna().unique()):
            if h >= 0:
                cats[h] = (f"{hot_label} #{int(h) + 1}", hot_colour)
        return cats
    app = {"heat_cluster": "heat profiles", "urban_cluster": "urban change", "infra_cluster": "infrastructure",
           "stress_regime": "stress regimes"}[layer.id]
    names = group_names(version)[app]
    return {c: (f"Group {c + 1}: {name}", CLUSTER_COLORS[c % len(CLUSTER_COLORS)]) for c, name in names.items()}


def legend_categorical(layer: MapLayer, cats: dict) -> dict:
    if layer.id in ("heat_hotspot", "stress_hotspot"):   # legend shows the three kinds, not every hot spot
        items = [(lab, col) for lab, col in layer.categories.values()]
    else:
        items = [(lab, col) for lab, col in cats.values()]
    return {"type": "categories", "items": items}


def colours_categorical(values: pd.Series, cats: dict) -> tuple[list, list]:
    """One colour and one label per cell. Cells outside every category get a faint grey background colour."""
    colours, labels = [], []
    for v in values.values:
        key = int(v) if isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v) else v
        label, colour = cats.get(key, ("No data", None))
        labels.append(label)
        colours.append(list(hex_rgb(colour)) + [255] if colour else list(BACKGROUND if label != "No data" else NO_DATA))
    return colours, labels


def _format(v, layer: MapLayer) -> str:
    if pd.isna(v):
        return "no data"
    return f"{v * layer.factor:,.{layer.decimals}f} {layer.unit}".strip()


# ------------------------------------------------------------------------------------------------- building
@st.cache_resource(show_spinner="Preparing map layers…")
def build(version: str) -> dict:
    """Write one JSON file per layer (if not already there for this results version).
    Returns {layer id: {"url": ..., "legend": ...}} and the grid_id order shared by all files."""
    df = cells(version)
    LAYER_DIR.mkdir(parents=True, exist_ok=True)
    styles = repr([LAYERS, PALETTES, CLUSTER_COLORS, group_names(version)])   # any change in text or colour
    tag = f"{version}-{hashlib.md5(styles.encode()).hexdigest()[:8]}"   # new tag -> files are rebuilt
    for old in LAYER_DIR.glob("*.json"):
        if not old.stem.endswith(tag):
            old.unlink(missing_ok=True)

    shared = {"lst_rel": pd.concat([df[f"lst_rel_{y}"] for y in (2001, 2010, 2015, 2020, 2024)]),
              "ndvi_": pd.concat([df[f"ndvi_{y}"] for y in (2001, 2010, 2015, 2020, 2024)])}
    positions = [[round(x, 5), round(y, 5)] for x, y in zip(df.lon, df.lat)]
    towns = df.town.fillna("Outside the town boundaries").tolist()
    ids = df.index.tolist()

    info = {}
    for layer in LAYERS:
        values = df[layer.column]
        path = LAYER_DIR / f"{layer.id}-{tag}.json"
        if layer.kind == "cat":
            cats = categories_for(layer, values, version)
            legend = legend_categorical(layer, cats)
        else:
            ref = next((s for k, s in shared.items() if layer.id.startswith("hist") and layer.column.startswith(k)), None)
            lo, hi = _range(layer, values.dropna(), None if ref is None else ref.dropna())
            legend = legend_continuous(layer, lo, hi)
        if not path.exists():   # colour every cell only when the file is missing (first start / new results)
            if layer.kind == "cat":
                colours, texts = colours_categorical(values, cats)
            else:
                colours = colours_continuous(layer, values.astype(float), lo, hi)
                texts = [_format(v, layer) for v in values.values]
            records = [{"p": p, "c": c, "i": i, "n": n, "t": t} for p, c, i, n, t in zip(positions, colours, ids, towns, texts)]
            path.write_text(json.dumps(records, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        info[layer.id] = {"url": f"{URL_PREFIX}/{path.name}", "legend": legend}
    return {"layers": info, "order": ids}


def towns_url() -> str:
    return "/app/static/towns.json"
