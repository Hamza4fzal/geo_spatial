"""What we found: seven findings, one at a time. Each one starts with a quick guess, then shows the answer, lets you
explore it yourself (sliders, pickers, a model you can try), and ends with a one-sentence way to explain it.

Every number is read from results/ and data/ (written by data_mining/run_all.py); nothing is typed in by hand.
Speed: only the chosen finding is drawn, and every "try it yourself" panel is a fragment, so moving a slider reruns
only that panel. All tables below are prepared once per results version (st.cache_resource).
"""

import numpy as np
import pandas as pd
import streamlit as st

import plain
import ui
from data_access import cells, check_results, result, results_version, summary, text_file
from map_layers import CLUSTER_COLORS

check_results()
V = results_version()
S = summary(V)
F = plain.facts(V)
NAMES = plain.group_names(V)
e, c, r, k, a, v = (S["exploration"], S["clustering"], S["association_rules"], S["classification"],
                    S["anomaly_detection"], S["vulnerability"])
CLASSES = list(ui.CLASS_COLOURS)
DIMS = {"dim_heat": "Heat", "dim_flood": "Flood risk", "dim_urbanization": "Growth pressure",
        "dim_environmental": "Lack of greenery"}


# ------------------------------------------------------------------------------------------- prepared once
@st.cache_resource(show_spinner=False)
def prepare(version: str) -> dict:
    df = cells(version)
    out = {}
    # heat vs flood: percentile rank of both dimensions
    both = df.dropna(subset=["dim_heat", "dim_flood"])
    out["heat_rank"] = both.dim_heat.rank(pct=True).to_numpy()
    out["flood_rank"] = both.dim_flood.rank(pct=True).to_numpy()
    # people per stress level and the four pressures (population-weighted), per town and for all of Karachi
    scored = df.dropna(subset=["uvi_class"]).assign(w=lambda d: d.pop_2025.fillna(0))
    by_class = scored.pivot_table(index="town", columns="uvi_class", values="w", aggfunc="sum", fill_value=0)
    by_class = by_class.reindex(columns=CLASSES, fill_value=0)
    by_class.loc["All Karachi"] = scored.groupby("uvi_class").w.sum().reindex(CLASSES, fill_value=0)
    out["by_class"] = by_class
    dims = {}
    for col in DIMS:
        d = scored.dropna(subset=[col])
        num = (d[col] * d.w).groupby(d.town).sum()
        den = d.w.groupby(d.town).sum()
        series = num / den.replace(0, np.nan)
        series.loc["All Karachi"] = (d[col] * d.w).sum() / d.w.sum()
        dims[col] = series
    out["dims"] = pd.DataFrame(dims)
    vh = scored[scored.uvi_class == "Very high"]
    out["very_high_dims"] = {col: float((vh[col].fillna(vh[col].mean()) * vh.w).sum() / vh.w.sum()) for col in DIMS}
    # population growth per town
    towns = df.groupby("town").agg(pop_2015=("pop_2015", "sum"), pop_2025=("pop_2025", "sum"))
    towns["growth_pct"] = 100 * (towns.pop_2025 / towns.pop_2015 - 1)
    towns["extra"] = towns.pop_2025 - towns.pop_2015
    out["towns"] = towns.reset_index()
    # OpenStreetMap completeness: densely built squares and their mapped buildings
    dense = df[df.built_share >= 0.5][["town", "building_density"]].dropna(subset=["building_density"])
    out["dense"] = dense
    # the decision tree and real squares to try it on
    tree = plain.parse_tree(text_file("classification_tree_rules.txt", version))
    feats = plain.tree_features(tree)
    out["tree"], out["feats"] = tree, feats
    out["real"] = df.dropna(subset=feats + ["water_observed"])[feats + ["water_observed", "town"]]
    return out


P = prepare(V)


def people(x: float) -> str:
    return f"{x / 1e6:.1f} million" if x >= 1e6 else f"{x:,.0f}"


def ordinal(n: int) -> str:
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def hotter(vv: float) -> str:
    return f"{abs(vv):.1f} °C {'hotter' if vv > 0 else 'cooler'} than a typical spot"


def nearest(options: list[float], value: float) -> int:
    return int(np.argmin([abs(o - value) for o in options]))


def how_we_know(text: str) -> None:
    with st.expander("How do we know? (the technical details)", icon=":material/science:"):
        st.markdown(text, unsafe_allow_html=True)


def try_it(title: str):
    box = st.container(border=True)
    box.markdown(f"<div class='k-try'>{ui.icon('touch_app')} Try it yourself</div>"
                 f"<div style='font-weight:700;color:#0f172a;font-size:1.05rem;margin-bottom:.3rem'>{title}</div>",
                 unsafe_allow_html=True)
    return box


# ------------------------------------------------------------------------------------------- 1 heat
def story_heat() -> None:
    spots = result("heat_hotspots", V)
    rules = result("rules_heat", V)
    built = rules[rules["if"] == "Built-up=>60 %"]
    ui.story("local_fire_department", "Heat", "The hottest ground is open desert, not the crowded city",
             ui.number(abs(e["built_minus_bare_last"]), 1, suffix=" °C"),
             "cooler: how much less the ground heats up in built-up areas than on bare land (2024)",
             ["On summer mornings, sun-baked sand and rock heat up faster than roofs and roads. Built-up areas were cooler "
              f"than bare land in every year we looked at, and the gap grew from {abs(e['built_minus_bare_first']):.1f} °C in "
              f"2001 to {abs(e['built_minus_bare_last']):.1f} °C in 2024.",
              f"The computer found <b>{F['hotspot_count']} heat hot spots</b> — large patches of the hottest ground. "
              f"{F['hotspot_bare']} are mostly bare ground and none is more than {spots.mean_built_share.max():.0%} built up. "
              f"Together they cover {F['hotspot_area']:,.0f} km², but only about {round(F['hotspot_people'], -3):,.0f} "
              "people live there.",
              ("A pattern the computer found: " + plain.rule_sentence("Built-up=>60 %", "Surface heat=Low",
                                                                      built.iloc[0].confidence, built.iloc[0].lift))
              if len(built) else ""],
             accent="#ea580c",
             note="Ground temperature on summer mornings, measured from space — not the air temperature people feel, and "
                  "not heat at night or indoors.")


@st.fragment
def explore_heat() -> None:
    heat = result("eda_heat_by_land_cover", V)
    years = [int(y) for y in heat.epoch]
    year = st.select_slider("Pick a year", years, value=years[-1], key="x_heat_year")
    row = heat[heat.epoch == year].iloc[0]
    cols = {"Built-up areas": "rel_lst_built-up", "Bare ground": "rel_lst_bare", "Green areas": "rel_lst_vegetated"}
    max_abs = max(float(heat[col].abs().max()) for col in cols.values())
    rows = [(label, float(row[col]), "#ea580c" if row[col] > 0 else "#2563eb") for label, col in cols.items()]
    st.markdown("<div class='k-dlab'><span>← cooler than a typical spot</span><span>hotter →</span></div>"
                + ui.diverging_bars(rows, max_abs), unsafe_allow_html=True)
    built, bare = float(row[cols["Built-up areas"]]), float(row[cols["Bare ground"]])
    st.markdown(f"<p class='k-say'>In <b>{year}</b>, bare ground was {hotter(bare)} and built-up areas were "
                f"{hotter(built)}: a gap of <b>{abs(bare - built):.1f} °C</b>.</p>", unsafe_allow_html=True)


# ------------------------------------------------------------------------------------------- 2 heat vs flood
def overlap(q: float) -> tuple[int, int]:
    hot = P["heat_rank"] > 1 - q
    return int(hot.sum()), int((hot & (P["flood_rank"] > 1 - q)).sum())


def story_split() -> None:
    n_hot, n_both = overlap(0.2)
    share = n_both / n_hot
    ui.story("call_split", "Two different problems", "Heat and flooding hit different parts of the city",
             f"<span class='k-num'>{'fewer than 1' if share < 0.01 else round(100 * share)} in 100</span>",
             "of the hottest areas are also among the most flood-prone",
             ["The hottest areas are high, dry desert far from the sea. The areas most at risk of flooding are low land "
              "near the coast and the rivers. The two almost never overlap.",
              "So a single “stress score” depends a lot on how much weight you give each one: only "
              f"<b>{ui.pct_text(v['stable_top_share'])}</b> of the most stressed areas stay near the top however the four "
              f"kinds of stress are weighed. That is why the map also shows the <b>type of stress</b> ({v['k_regimes']} types)."],
             accent="#2563eb")


@st.fragment
def explore_split() -> None:
    q = st.select_slider("Count an area as one of the “hottest” (and as “most flood-prone”) if it is in the top … of Karachi",
                         list(range(5, 55, 5)), value=20, format_func=lambda x: f"{x} %", key="x_split_q")
    n_hot, n_both = overlap(q / 100)
    actual = 100 * n_both / n_hot
    shown = "fewer than 1" if 0 < actual < 0.5 else f"{actual:.0f}"
    st.markdown("<div class='k-waffles'>"
                + ui.waffle([(q, "#a78bfa")], "If heat and flooding had nothing to do with each other",
                            f"<b>{q}</b> of every 100 of the hottest areas would also be among the most flood-prone")
                + ui.waffle([(actual, "#7c3aed")], "What the data actually shows",
                            f"<b>{shown}</b> of every 100 of the hottest areas {'is' if shown in ('1', 'fewer than 1') else 'are'} "
                            "also among the most flood-prone")
                + "</div>", unsafe_allow_html=True)
    st.markdown(f"<p class='k-say'>Of the {n_hot:,} hottest areas, only <b>{n_both:,}</b> are also among the most "
                "flood-prone. Slide to the right: even with very loose definitions, the overlap stays far below what "
                "chance alone would give — hot places and flood-prone places avoid each other.</p>", unsafe_allow_html=True)


# ------------------------------------------------------------------------------------------- 3 people
def story_people() -> None:
    ui.story("groups", "Who is affected", f"{F['very_high_people'] / 1e6:.1f} million people live in the most stressed "
             "fifth of Karachi", ui.number(100 * F["very_high_people"] / F["population_2025"], suffix=" %"),
             "of Karachi's residents",
             ["Every square's overall stress score combines heat, flood risk, growth pressure and lack of greenery, each "
              "counting equally. The fifth of the city with the highest score is home to "
              f"<b>{F['very_high_people'] / 1e6:.1f} million</b> of Karachi's {F['population_2025'] / 1e6:.1f} million people.",
              f"The computer also found <b>{v['n_hotspots']} stress hot spots</b>: large patches where the most stressed "
              "areas sit side by side."],
             accent="#c7262b", note="The score compares places within Karachi. It is a research tool, not an official "
                                    "risk assessment.")


@st.fragment
def explore_people() -> None:
    towns = ["All Karachi"] + sorted(t for t in P["by_class"].index if t != "All Karachi")
    town = st.selectbox("Pick a town", towns, key="x_people_town")
    counts = P["by_class"].loc[town]
    total = float(counts.sum())
    high = float(counts["High"] + counts["Very high"])
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(f"<div style='font-weight:700;margin-bottom:.4rem'>People at each stress level</div>"
                    + ui.hbars([(cls, float(counts[cls]) / max(float(counts.max()), 1), ui.CLASS_COLOURS[cls],
                                 people(float(counts[cls]))) for cls in CLASSES])
                    + f"<p class='k-say'><b>{high / total:.0%}</b> of the {people(total)} people in {town} live in "
                      "areas with high or very high stress.</p>", unsafe_allow_html=True)
    with right:
        d = P["dims"].loc[town]
        ranked = sorted(DIMS, key=lambda col: -d[col])
        st.markdown(f"<div style='font-weight:700;margin-bottom:.4rem'>What puts pressure on its people</div>"
                    + ui.hbars([(DIMS[col], float(d[col]), ui._dim_colour(float(d[col])), plain.level_word(float(d[col])))
                                for col in DIMS], label_width="9rem")
                    + f"<p class='k-say'>Strongest here: <b>{DIMS[ranked[0]].lower()}</b> and "
                      f"<b>{DIMS[ranked[1]].lower()}</b>. (Averaged over where people live; 0 = least, 1 = most "
                      "stressed in Karachi.)</p>", unsafe_allow_html=True)


# ------------------------------------------------------------------------------------------- 4 water
SLIDERS = {  # feature: (label, min, max, step, unit, multiply to get the model's unit, start value)
    "elevation_m": ("Height above sea level", 0.0, 60.0, 0.5, "m", 1.0, 20.0),
    "built_share": ("Share covered by buildings", 0, 100, 5, "%", 0.01, 10),
    "dist_waterway_m": ("Distance to the nearest stream or river", 0, 3000, 50, "m", 1.0, 1000),
    "dist_coast_m": ("Distance to the sea", 0.0, 30.0, 0.5, "km", 1000.0, 10.0),
    "dist_drain_m": ("Distance to the nearest drain", 0, 5000, 50, "m", 1.0, 1000),
    "slope_deg": ("Slope", 0.0, 15.0, 0.5, "°", 1.0, 2.0),
}


def _slider_spec(feat: str) -> tuple:
    if feat in SLIDERS:
        return SLIDERS[feat]
    col = P["real"][feat]
    lo, hi = float(col.quantile(0.01)), float(col.quantile(0.99))
    return (plain.FEATURE_WORDS.get(feat, feat), lo, hi, (hi - lo) / 50, "", 1.0, float(col.median()))


def _real_place() -> None:
    rng = np.random.default_rng()
    pool = P["real"][P["real"].water_observed == (1 if rng.random() < 0.5 else 0)]
    gid = pool.index[rng.integers(len(pool))]
    for feat in P["feats"]:
        _, lo, hi, step, _, mult, _ = _slider_spec(feat)
        val = float(np.clip(pool.at[gid, feat] / mult, lo, hi))
        val = round(round(val / step) * step, 4)
        st.session_state[f"x_tm_{feat}"] = int(val) if isinstance(step, int) else val
    st.session_state.x_tm_real = gid


def _manual() -> None:
    st.session_state.x_tm_real = None


def story_water() -> None:
    sp, rc = k["spatial_cv"], k["radar_check"]
    split_m = float(k["first_split"].split("<=")[1]) if "<=" in k["first_split"] else None
    ui.story("water_drop", "Flooding", "Where rainwater collects can be predicted — mostly from the height of the land",
             ui.number(100 * sp["recall"], suffix=" %"), "of the places where satellites saw water collect were found",
             ["We taught a computer model to recognise places where satellites have seen water come and go, using only "
              "facts about the land: its height and slope, nearby rivers and drains, greenery, buildings and rainfall. Its "
              "first and most important question is simple: "
              + (f"<b>is the land less than {split_m:.0f} m above sea level?</b> " if split_m else "")
              + f"Height alone accounts for {k['top_importance']:.0%} of its decisions.",
              "Tested on radar pictures of the 2020 and 2022 floods — which it had never seen — it gave a flooded place a "
              f"higher score than a dry one <b>{100 * rc['tree_auc']:.0f} times out of 100</b> (height alone: "
              f"{100 * rc['elevation_only_auc']:.0f})."],
             accent="#0369a1", note="The model learned from satellite records of standing water, not from reports of "
                                    "flooded streets. Radar cannot see water between tall buildings.")


@st.fragment
def explore_water() -> None:
    if any(f"x_tm_{feat}" not in st.session_state for feat in P["feats"]):   # sliders were reset (page left and re-entered)
        st.session_state.x_tm_real = None
    st.session_state.setdefault("x_tm_real", None)
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.caption("Describe a place, and the model answers with the same questions it learned.")
        values = {}
        for feat in P["feats"]:
            label, lo, hi, step, unit, mult, start = _slider_spec(feat)
            st.session_state.setdefault(f"x_tm_{feat}", start)
            fmt = "%d" if isinstance(step, int) else ("%.1f" if step >= 0.1 else None)
            x = st.slider(f"{label} ({unit})" if unit else label, lo, hi, step=step, key=f"x_tm_{feat}", on_change=_manual,
                          format=fmt)
            values[feat] = x * mult
        st.button("Try a real place", icon=":material/casino:", on_click=_real_place,
                  help="Loads a random real square of Karachi: half the time one where satellites saw water.")
    gid = st.session_state.x_tm_real
    if gid in P["real"].index:   # use the exact values of the real square (the sliders show them rounded)
        values = {feat: float(P["real"].at[gid, feat]) for feat in P["feats"]}
    answer, _ = plain.tree_walk(P["tree"], values)
    with right:
        res = (f"<div class='k-result wet'>{ui.icon('water_drop')}<b>Water likely to collect</b>"
               "<span>The model would flag this place.</span></div>" if answer == 1 else
               f"<div class='k-result dry'>{ui.icon('wb_sunny')}<b>Probably dry</b>"
               "<span>The model would not flag this place.</span></div>")
        if gid in P["real"].index:
            seen = int(P["real"].at[gid, "water_observed"]) == 1
            right_answer = (answer == 1) == seen
            res += (f"<div class='k-truth'>{ui.icon('location_on')} A real square in <b>{P['real'].at[gid, 'town']}</b> "
                    f"({gid}). Satellites <b>{'did' if seen else 'did not'}</b> see water collect here — the model was "
                    f"<b>{'right' if right_answer else 'wrong'}</b> {ui.icon('check_circle' if right_answer else 'cancel')}</div>")
        st.markdown(res, unsafe_allow_html=True)
        st.markdown("<div style='font-weight:700;margin:.8rem 0 .3rem 0'>The questions it asked (your path is highlighted)</div>"
                    + ui.tree_html(P["tree"], values), unsafe_allow_html=True)


def water_quality() -> None:
    sp = k["spatial_cv"]
    found, correct = 100 * sp["recall"], 100 * sp["precision"]
    with st.container(border=True):
        st.markdown(f"<div class='k-try' style='color:#0369a1'>{ui.icon('rule')} How good is it?</div>"
                    "<div class='k-waffles'>"
                    + ui.waffle([(found, "#2563eb")], "Of every 100 places where water was seen…",
                                f"…the model finds <b>{found:.0f}</b>")
                    + ui.waffle([(correct, "#2563eb"), (100 - correct, "#fbbf24")], "Of every 100 warnings it gives…",
                                f"…<b>{correct:.0f}</b> are places where water was seen; the rest (yellow) are false alarms")
                    + "</div><p class='k-say'>It is cautious: it rarely misses a wet place, but many low, dry places look "
                      "just like wet ones, so it raises many false alarms.</p>", unsafe_allow_html=True)


# ------------------------------------------------------------------------------------------- 5 rain
def story_rain() -> None:
    wet = e["wettest_monsoons"]
    monsoon = result("eda_monsoon_by_year", V)
    ui.story("thunderstorm", "Rain", f"{int(wet[0]['year'])} brought by far the wettest monsoon in the records",
             ui.number(wet[0]["percent_of_normal"] / 100, 1, suffix="×"),
             f"a normal monsoon: {wet[0]['monsoon_mm']:.0f} mm of rain from June to September",
             [f"The rainfall records go back to {int(monsoon.year.min())}. The next wettest monsoons were "
              f"{int(wet[1]['year'])} ({wet[1]['monsoon_mm']:.0f} mm) and {int(wet[2]['year'])} ({wet[2]['monsoon_mm']:.0f} mm).",
              "The radar flood pictures on the map were taken after the heaviest rain of 2020 and 2022."],
             accent="#4f46e5")


@st.fragment
def explore_rain() -> None:
    monsoon = result("eda_monsoon_by_year", V)
    wet = e["wettest_monsoons"][0]
    normal = wet["monsoon_mm"] / (wet["percent_of_normal"] / 100)
    years = [int(y) for y in monsoon.year]
    year = st.select_slider("Pick a year", years, value=int(wet["year"]), key="x_rain_year")
    mm = float(monsoon.loc[monsoon.year == year, "monsoon_mm"].iloc[0])
    rank = int((monsoon.monsoon_mm > mm).sum()) + 1
    top = float(monsoon.monsoon_mm.max())
    left, right = st.columns([1, 2.2], gap="large")
    with left:
        tube = lambda val, colour, label: (f"<div class='k-tube'><b>{val:.0f} mm</b><div class='fill' style='height:"
                                           f"{max(4.0, 160 * val / top):.0f}px; background:{colour}'></div><span>{label}</span></div>")
        st.markdown(f"<div class='k-gauge'>{tube(normal, '#a5b4fc', 'a normal monsoon')}{tube(mm, '#4f46e5', str(year))}</div>",
                    unsafe_allow_html=True)
        st.markdown(f"<p class='k-say'><b>{year}</b>: {mm / normal:.1f}× a normal monsoon — the <b>{ordinal(rank)} wettest</b> "
                    f"of the {len(years)} years since {years[0]}.</p>", unsafe_allow_html=True)
    with right:
        ui.bar_chart(monsoon, "year", "monsoon_mm", order=None, height=250, value_title="mm of rain, June–September",
                     category_title="", value_format=",.0f",
                     category_axis={"labelExpr": "datum.value % 5 == 0 ? datum.label : ''"},
                     colour={"condition": {"test": f"datum.year == {year}", "value": "#4f46e5"}, "value": "#c7d2fe"})


# ------------------------------------------------------------------------------------------- 6 growth
def story_growth() -> None:
    ui.story("trending_up", "Change since 2001",
             f"Karachi gained {(F['population_2025'] - F['population_2015']) / 1e6:.1f} million people in ten years",
             ui.number(100 * F["population_growth"], prefix="+", suffix=" %"),
             f"more people in 2025 than in 2015 ({F['population_2015'] / 1e6:.1f} → {F['population_2025'] / 1e6:.1f} million)",
             [f"<b>{a['change']['n_flagged']} areas</b> changed in a way that is unusual for areas that looked similar in "
              f"2001: {a['change']['n_loss']} lost greenery unusually fast and {a['change']['n_gain']} became unusually greener.",
              "A word of care: on satellite pictures the whole city looks greener today than in 2001, partly because newer "
              "satellites see colours differently. So every year is compared with the city as it was in that same year."],
             accent="#7c3aed")


@st.fragment
def explore_growth() -> None:
    mode = st.segmented_control("Show", ["Growth in %", "Extra people"], default="Growth in %", required=True,
                                key="x_growth_mode")
    towns = P["towns"].copy()
    col, title, fmt = ("growth_pct", "% more people in 2025 than in 2015", ",.0f") if mode == "Growth in %" else \
        ("extra", "extra people, 2015 → 2025", ",.0f")
    left, right = st.columns([1.5, 1], gap="large")
    with left:
        ui.bar_chart(towns, "town", col, horizontal=True, order="-value", height=26 * len(towns), value_title=title,
                     category_title="", value_format=fmt, colour="#7c3aed", category_axis={"labelOverlap": False})
    with right:
        fastest = towns.sort_values("growth_pct", ascending=False).iloc[0]
        biggest = towns.sort_values("extra", ascending=False).iloc[0]
        st.markdown(f"<p class='k-say'>Fastest growth: <b>{fastest.town}</b> (+{fastest.growth_pct:.0f} %). "
                    f"Most new residents: <b>{biggest.town}</b> (+{people(biggest.extra)}).</p>", unsafe_allow_html=True)
        urban = result("clustering_profiles", V)
        urban = urban[urban.application == "urban change"]
        st.markdown("<div style='font-weight:700;margin:.8rem 0 .3rem 0'>Three kinds of change since 2001</div>"
                    + ui.groups_html([(CLUSTER_COLORS[int(x.cluster) % len(CLUSTER_COLORS)],
                                       f"Group {int(x.cluster) + 1}: {NAMES['urban change'][int(x.cluster)]}",
                                       int(x.n_cells), float(x.share)) for x in urban.itertuples()]),
                    unsafe_allow_html=True)
        st.caption("“Relatively” means compared with the rest of Karachi in the same years.")


# ------------------------------------------------------------------------------------------- 7 maps
def story_maps() -> None:
    o = e["osm_completeness"]
    ui.story("map", "Map data", "Free online maps miss most buildings in Karachi's crowded neighbourhoods",
             ui.number(100 * o["share_poorly_mapped"], suffix=" %"),
             "of densely built areas have fewer than 50 buildings per km² drawn on OpenStreetMap",
             [f"Satellites show that {o['dense_cells']:,} areas are at least half covered by buildings. Yet in "
              f"{o['dense_poorly_mapped']:,} of them — two out of three — fewer than 50 buildings per km² have been drawn on "
              "OpenStreetMap, the free world map made by volunteers. A crowded neighbourhood can hold thousands.",
              "So the roads-and-buildings results show what has been <i>mapped</i>, which partly reflects where volunteers "
              "have worked."],
             accent="#475569")


@st.fragment
def explore_maps() -> None:
    limit = st.select_slider("Call a densely built area “well mapped” if it has at least … buildings drawn per km²",
                             [10, 25, 50, 100, 200, 400], value=50, key="x_maps_limit")
    dense = P["dense"]
    poor = dense.building_density < limit
    share = float(poor.mean())
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        st.markdown("<div class='k-waffles'>"
                    + ui.waffle([(100 * share, "#f59e0b"), (100 * (1 - share), "#0f766e")],
                                "Of every 100 densely built areas…",
                                f"…<b>{100 * share:.0f}</b> are poorly mapped (yellow), {100 * (1 - share):.0f} are well mapped")
                    + "</div>", unsafe_allow_html=True)
    with right:
        by_town = poor.groupby(dense.town).agg(["size", "mean"])
        by_town = by_town[by_town["size"] >= 15].sort_values("mean", ascending=False)
        st.markdown("<div style='font-weight:700;margin-bottom:.4rem'>Poorly mapped share, by town "
                    "<span style='font-weight:400;color:#64748b'>(towns with at least 15 densely built areas)</span></div>"
                    + ui.hbars([(town, float(row["mean"]), "#f59e0b", f"{row['mean']:.0%} of {int(row['size'])}")
                                for town, row in by_town.iterrows()], label_width="10.5rem"), unsafe_allow_html=True)


# ------------------------------------------------------------------------------------------- the chapters
def _vh_sentence() -> str:
    d = P["very_high_dims"]
    strong = [DIMS[col].lower() for col in sorted(d, key=lambda col: -d[col]) if d[col] >= 0.6]
    weak = [DIMS[col].lower() for col in d if d[col] < 0.4]
    return (f"For most of them the pressure comes from {plain.join_and(strong)}" if strong else "") + \
        (f" — not from {plain.join_and(weak)}." if strong and weak else ".")


SP, RC = k["spatial_cv"], k["radar_check"]
WET0 = e["wettest_monsoons"][0]
GROWTH_M = (F["population_2025"] - F["population_2015"]) / 1e6
WELL = 1 - e["osm_completeness"]["share_poorly_mapped"]
SPLIT_HOT, SPLIT_BOTH = overlap(0.2)
TOP_FEATURE_OPTION = {"rain_monsoon_normal_mm": 0, "elevation_m": 1, "built_share": 2}

CHAPTERS = {
    "heat": dict(
        label=":material/local_fire_department: Hot desert", icon="local_fire_department", kicker="Heat", accent="#ea580c",
        question="Where does Karachi's ground get hottest?",
        quiz="On a summer morning, where in Karachi does the ground get hottest?",
        options=["The crowded city centre", "Open desert on the outskirts", "Parks and farmland"], correct=1,
        right="Right! Most people guess the city centre — but sun-baked desert heats up fastest.",
        wrong="Most people think so — but it is the other way round: open desert heats up fastest.",
        big=ui.number(abs(e["built_minus_bare_last"]), 1, suffix=" °C"), big_label="cooler in built-up areas than on bare land",
        teaser="Built-up areas stay cooler than bare desert on summer mornings.",
        story=story_heat, explore=explore_heat, explore_title="How much hotter or cooler is each kind of land?",
        say=f"In Karachi, the hottest ground is empty desert. On summer mornings, built-up areas are about "
            f"{abs(e['built_minus_bare_last']):.0f} °C cooler than bare land, because sand and rock heat up faster than roofs "
            "and roads.",
        why="Heat plans that look only at the city centre would miss where the ground is hottest. This data cannot see "
            "heat at night or indoors, which may still be worse in crowded homes.",
        maps=["lst_rel_2024", "heat_hotspot"],
        tech=f"""
- **Exploration** (step 2): median relative land-surface temperature (LST minus the city median of the same year) by land
  cover for five Landsat epochs: built-up minus bare = {e['built_minus_bare_first']:+.1f} °C (2001) → {e['built_minus_bare_last']:+.1f} °C (2024).
  Spearman ρ of LST with distance to coast = {e['rho_lst_dist_coast']:+.2f}, with built-up share = {e['rho_lst_built']:+.2f}.
- **Clustering** (step 3): DBSCAN on the hottest 10 % of cells (relative LST ≥ {c['heat_hotspots']['threshold_rel_lst']:.1f} °C)
  finds {c['heat_hotspots']['n_hotspots']} hot spots; the largest has {c['heat_hotspots']['largest_cells']} cells in {c['heat_hotspots']['largest_town']}.
- **Association rules** (step 4): IF Built-up > 60 % THEN Surface heat = Low."""),
    "split": dict(
        label=":material/call_split: Heat vs floods", icon="call_split", kicker="Two different problems", accent="#2563eb",
        question="Are the hottest places also the ones that flood?",
        quiz="Think of the hottest 20 % of Karachi. How many of those places are also among the most flood-prone?",
        options=["Most of them", "About one in five", "Almost none"], correct=2,
        right="Right! Hot places and flood-prone places almost never overlap.",
        wrong="Surprising, isn't it? They almost never overlap.",
        big=f"<span class='k-num'>{'&lt;1' if SPLIT_BOTH / SPLIT_HOT < 0.01 else round(100 * SPLIT_BOTH / SPLIT_HOT)} in 100</span>",
        big_label="of the hottest areas are also flood-prone", teaser="Hot places are high desert; flood-prone places are low "
                                                                  "coast. They almost never overlap.",
        story=story_split, explore=explore_split, explore_title="Change what counts as “hottest” and “most flood-prone”",
        say="The hottest places are high, dry desert; the flood-prone places are low land by the sea and rivers. They "
            "almost never overlap.",
        why="They need different fixes — shade and greenery in one place, drainage in another — and one combined score "
            "can hide that.",
        maps=["dim_heat", "dim_flood", "stress_regime", "rank_range"],
        tech=f"""
- **Vulnerability index** (step 7): Spearman ρ between the heat and flood dimensions = **{v['rho_heat_flood']:+.2f}**;
  {SPLIT_BOTH} of the {SPLIT_HOT:,} top-20 % heat cells are also in the top 20 % for flood.
- **Sensitivity analysis**: 1,000 random weight sets; {ui.pct_text(v['stable_top_share'])} of top-quintile cells stay above
  the 60th percentile in 95 % of weightings (median rank range {v['median_rank_range']:.0f} percentile points).
- **Clustering**: K-means on the four dimensions gives {v['k_regimes']} stress regimes."""),
    "people": dict(
        label=":material/groups: Who is affected", icon="groups", kicker="Who is affected", accent="#c7262b",
        question="How many people live in the most stressed places?",
        quiz=f"Karachi has {F['population_2025'] / 1e6:.1f} million people. How many of them live in the most stressed "
             "fifth of the city?",
        options=["About 1 million", "About 4 million", "About 7 million"],
        correct=nearest([1, 4, 7], F["very_high_people"] / 1e6),
        right="Right! The most stressed places are also among the most crowded.",
        wrong=f"It is more than that: about {F['very_high_people'] / 1e6:.1f} million. The most stressed places are also "
              "crowded.",
        big=ui.number(F["very_high_people"] / 1e6, 1, suffix=" million"), big_label="people live in the most stressed fifth",
        teaser=f"{F['very_high_people'] / F['population_2025']:.0%} of Karachi's residents live in the fifth of the city "
               "with the highest stress score.",
        story=story_people, explore=explore_people, explore_title="Look at one town",
        say=f"{F['very_high_people'] / 1e6:.1f} million people — {F['very_high_people'] / F['population_2025']:.0%} of "
            f"Karachi — live in the most stressed fifth of the city. {_vh_sentence()}",
        why="These are the places where more trees, parks and drains would help the most people.",
        maps=["uvi", "uvi_class", "stress_hotspot"],
        tech=f"""
- **Vulnerability index** (step 7); classes are quintiles of the index; population from WorldPop 2025.
  People in the *Very high* class: {v['population_very_high']:,.0f} of {v['population_total']:,.0f}.
- Town profiles: population-weighted mean of each dimension over the town's cells.
- **DBSCAN** on the top 10 % of cells finds {v['n_hotspots']} stress concentrations."""),
    "water": dict(
        label=":material/water_drop: Predicting water", icon="water_drop", kicker="Flooding", accent="#0369a1",
        question="Can a computer tell where rainwater will collect?",
        quiz="Which single fact best tells you where rainwater collects in Karachi?",
        options=["How much it rains there", "How high the land is", "How many buildings there are"],
        correct=TOP_FEATURE_OPTION.get(k["top_feature"], 1),
        right="Right! Water runs downhill: the height of the land matters most.",
        wrong="Good guess, but the height of the land matters far more: water runs downhill.",
        big=ui.number(100 * SP["recall"], suffix=" %"), big_label="of wet places found by a simple model",
        teaser="A few yes/no questions — mostly “how high is the land?” — find most places where water collects.",
        story=story_water, explore=explore_water, explore_title="Ask the model about a place", after=water_quality,
        say=f"A simple computer model, asking just a few yes/no questions — mostly “how high is the land?” — finds "
            f"{SP['recall']:.0%} of the places where water collects. It raises many false alarms, because low, dry land "
            "looks just like wet land.",
        why="Low land near the coast and the rivers is where to look first for drainage problems.",
        maps=["flood_probability", "sar_flood", "elevation"],
        tech=f"""
- **Classification** (step 5): decision tree (depth {k['best_depth']}) on {k['n_cells']:,} cells; label = intermittent surface
  water observed (JRC). Spatial 5-fold cross-validation (5 km blocks): recall {SP['recall']:.2f}, precision {SP['precision']:.2f},
  balanced accuracy {SP['balanced_accuracy']:.2f}, ROC-AUC {SP['roc_auc']:.2f}. First split `{k['first_split']}`.
- **Independent check**: Sentinel-1 radar flood water 2020/2022 on {RC['n_cells']:,} cells ({RC['n_flooded']} flooded):
  ROC-AUC {RC['tree_auc']:.2f} vs {RC['elevation_only_auc']:.2f} for elevation alone — “{100 * RC['tree_auc']:.0f} times out
  of 100” is exactly what ROC-AUC measures.
- The “try it” panel walks the final tree (`results/classification_tree_rules.txt`); real squares come from `data/`."""),
    "rain": dict(
        label=":material/thunderstorm: The 2022 monsoon", icon="thunderstorm", kicker="Rain", accent="#4f46e5",
        question=f"How extreme was the {int(WET0['year'])} monsoon?",
        quiz=f"How much rain did the {int(WET0['year'])} monsoon bring, compared with a normal year?",
        options=["About the same", "About twice as much", "Almost 4 times as much"],
        correct=nearest([1, 2, 4], WET0["percent_of_normal"] / 100),
        right="Right! It was by far the wettest monsoon in the records.",
        wrong=f"Much more: {WET0['percent_of_normal'] / 100:.1f} times a normal monsoon.",
        big=ui.number(WET0["percent_of_normal"] / 100, 1, suffix="×"), big_label=f"the rain of a normal monsoon, in {int(WET0['year'])}",
        teaser=f"{WET0['monsoon_mm']:.0f} mm of rain: the wettest monsoon since records began.",
        story=story_rain, explore=explore_rain, explore_title="Compare any year with a normal monsoon",
        say=f"In {int(WET0['year'])}, Karachi got {WET0['percent_of_normal'] / 100:.1f} times its normal monsoon rain — the "
            "wettest season in the records.",
        why="Extreme years show which places really flood; the radar flood pictures on the map come from these storms.",
        maps=["rain", "sar_flood"],
        tech="""
- **Exploration** (step 2): CHIRPS rainfall averaged over Karachi for every month (`rainfall_monthly_city.csv`);
  monsoon = June–September; normal = 1991–2020 average."""),
    "growth": dict(
        label=":material/trending_up: A growing city", icon="trending_up", kicker="Change since 2001", accent="#7c3aed",
        question="How fast is Karachi growing?",
        quiz="How many more people lived in Karachi in 2025 than in 2015?",
        options=["About half a million", "About 3 million", "About 8 million"], correct=nearest([0.5, 3, 8], GROWTH_M),
        right=f"Right! About {GROWTH_M:.1f} million more people in ten years.",
        wrong=f"It was about {GROWTH_M:.1f} million more people in ten years.",
        big=ui.number(100 * F["population_growth"], prefix="+", suffix=" %"), big_label="more people than in 2015",
        teaser=f"{GROWTH_M:.1f} million more people in ten years, growing fastest on the edges of the city.",
        story=story_growth, explore=explore_growth, explore_title="Which towns grew the most?",
        say=f"Karachi gained about {GROWTH_M:.1f} million people in ten years (+{100 * F['population_growth']:.0f} %).",
        why="Where people arrive fastest, drains, roads and parks have to catch up.",
        maps=["urban_cluster", "change_anomaly", "pop_density"],
        tech=f"""
- Population: WorldPop 2015 and 2025, summed per town.
- **Clustering** (step 3): K-means (K = {c['urban']['k']}, silhouette {c['urban']['silhouette']:.2f}) on relative NDVI change,
  relative LST change, population growth and built-up share.
- **Anomaly detection** (step 6): Isolation Forest, contamination 2 %."""),
    "maps": dict(
        label=":material/map: Missing maps", icon="map", kicker="Map data", accent="#475569",
        question="Can we trust free online maps of Karachi?",
        quiz="Take 3 densely built areas of Karachi. How many have their buildings well drawn on OpenStreetMap, the free "
             "world map?",
        options=["All 3", "2 of them", "Only 1"], correct=nearest([3, 2, 1], 3 * WELL),
        right="Right! Only about one in three is well mapped.",
        wrong="Fewer than that: only about one in three is well mapped.",
        big=ui.number(100 * e["osm_completeness"]["share_poorly_mapped"], suffix=" %"),
        big_label="of crowded areas are poorly mapped", teaser="Two out of three crowded areas have hardly any buildings on "
                                                           "the free online map.",
        story=story_maps, explore=explore_maps, explore_title="Change what counts as “well mapped”",
        say="Two out of three crowded areas have hardly any buildings on the free online map — so it shows where volunteers "
            "worked, not only where buildings are.",
        why="Anyone planning with free map data should check it against satellite pictures first.",
        maps=["buildings", "built", "infra_cluster"],
        tech=f"""
- **Exploration** (step 2), data-quality check: cells with built-up share ≥ 50 % (ESA WorldCover) and OpenStreetMap
  building density < 50 per km²: {e['osm_completeness']['dense_poorly_mapped']:,} of {e['osm_completeness']['dense_cells']:,}.
  Spearman ρ between mapped buildings and population density = {e['osm_completeness']['rho_buildings_population']:.2f}."""),
}
IDS = ["glance"] + list(CHAPTERS)
LABELS = {"glance": ":material/dashboard: At a glance", **{key: ch["label"] for key, ch in CHAPTERS.items()}}


def _goto(target: str) -> None:
    st.session_state.w_finding = target
    st.session_state.finding = target
    st.session_state.find_scroll = st.session_state.get("find_scroll", 0) + 1


def _save_answer(key: str) -> None:
    st.session_state[f"ans_{key}"] = st.session_state.get(f"quiz_{key}")


def _reveal(key: str) -> None:
    st.session_state[f"skip_{key}"] = True


def _reset_guesses() -> None:
    for name in list(st.session_state):
        if str(name).startswith(("ans_", "skip_", "quiz_")):
            del st.session_state[name]


# ------------------------------------------------------------------------------------------- page
ui.page_header("lightbulb", "What we found", "Seven things the data tells us about Karachi",
               "Each finding starts with a quick guess — most people get some of them wrong. Then see the answer, explore "
               "it yourself, and take away one sentence to explain it.")
choice = st.segmented_control("Finding", IDS, format_func=LABELS.get, required=True, key="w_finding",
                              label_visibility="collapsed",
                              **({} if "w_finding" in st.session_state else {"default": st.session_state.get("finding", "glance")}))
st.session_state.finding = choice
idx = IDS.index(choice)

if choice == "glance":
    ui.section("All seven findings at a glance", "Pick any card to explore it, or take the tour: one finding at a time, "
                                                 "with a guess before each answer.")
    keys = list(CHAPTERS)
    for row_keys in (keys[:4], keys[4:] + ["tour"]):
        cols = st.columns(4, gap="medium")
        for i, (col, key) in enumerate(zip(cols, row_keys)):
            with col:
                if key == "tour":
                    st.markdown(f"<div class='k-feat k-glance k-anim' style='--accent:#0f766e; --d:{90 * (i + 4)}ms; "
                                f"min-height:272px'>{ui.icon('tour')}<div class='t'>Take the tour</div><p>All seven findings, one "
                                "at a time. Guess first, then see the answer and explore it.</p></div>",
                                unsafe_allow_html=True)
                    st.button("Start the tour", type="primary", icon=":material/play_arrow:", key="go_tour",
                              on_click=_goto, args=("heat",), width="stretch")
                    continue
                ch = CHAPTERS[key]
                n = keys.index(key) + 1
                st.markdown(f"<div class='k-feat k-glance k-anim' style='--accent:{ch['accent']}; --d:{90 * (n - 1)}ms; "
                            f"min-height:272px'>{ui.icon(ch['icon'])}<div class='k-kicker' style='margin-top:.6rem'>Finding "
                            f"{n} of {len(CHAPTERS)}</div><div>{ch['big']}</div><div class='t'>{ch['big_label'][:1].upper()}"
                            f"{ch['big_label'][1:]}</div><p>{ch['teaser']}</p></div>", unsafe_allow_html=True)
                st.button("Explore", icon=":material/arrow_forward:", key=f"go_{key}", on_click=_goto, args=(key,),
                          width="stretch")
    if any(str(name).startswith(("ans_", "skip_")) for name in st.session_state):
        st.button("Reset all guesses (for a new audience)", icon=":material/restart_alt:", type="tertiary",
                  on_click=_reset_guesses)
else:
    key = choice
    ch = CHAPTERS[key]
    n = idx
    st.markdown(f"<div class='k-progress k-fadein'><span>Finding {n} of {len(CHAPTERS)}</span><div class='k-bar'>"
                f"<i style='width:{100 * n / len(CHAPTERS):.0f}%'></i></div></div>"
                f"<div class='k-anim'><span class='k-kicker' style='color:{ch['accent']}'>{ui.icon(ch['icon'])} {ch['kicker']}</span>"
                f"<div class='k-chq'>{ch['question']}</div></div>", unsafe_allow_html=True)
    answer = st.session_state.get(f"ans_{key}")
    st.markdown(f"<div class='k-quiz k-anim' style='--d:80ms'><span class='k-kicker'>{ui.icon('quiz')} Guess first</span>"
                f"<div class='t'>{ch['quiz']}</div>"
                + ("<div class='s'>Pick an answer to reveal what the data shows.</div>" if answer is None else "")
                + "</div>", unsafe_allow_html=True)
    revealed = answer is not None or st.session_state.get(f"skip_{key}", False)
    if not revealed:
        st.pills("Your guess", ch["options"], key=f"quiz_{key}", label_visibility="collapsed",
                 on_change=_save_answer, args=(key,))
        st.button("Just show me the answer", icon=":material/visibility:", type="tertiary", on_click=_reveal, args=(key,))
    else:
        chips = []
        for i, option in enumerate(ch["options"]):
            if i == ch["correct"]:
                chips.append(f"<span class='k-opt right'>{ui.icon('check_circle')}<span class='o'>{option}</span>"
                             f"<small>{'your guess · ' if option == answer else ''}the answer</small></span>")
            elif option == answer:
                chips.append(f"<span class='k-opt picked'>{ui.icon('cancel')}<span class='o'>{option}</span>"
                             "<small>your guess</small></span>")
            else:
                chips.append(f"<span class='k-opt'><span class='o'>{option}</span></span>")
        st.markdown(f"<div class='k-opts'>{''.join(chips)}</div>", unsafe_allow_html=True)
        if answer is not None:
            ok = ch["options"].index(answer) == ch["correct"]
            st.markdown(f"<div class='k-fb {'ok' if ok else 'no'}'>{ui.icon('celebration' if ok else 'lightbulb')}"
                        f"<div><b>{'Spot on.' if ok else 'Not quite.'}</b> {ch['right'] if ok else ch['wrong']}</div></div>",
                        unsafe_allow_html=True)
        ch["story"]()
        with try_it(ch["explore_title"]):
            ch["explore"]()
        if "after" in ch:
            ch["after"]()
        ui.say_it(ch["say"], ch["why"])
        ui.map_buttons(ch["maps"], f"f_{key}")
        how_we_know(ch["tech"])

    # previous / next
    st.space(10)
    with st.container(horizontal=True, horizontal_alignment="distribute"):
        prev_key = IDS[idx - 1]
        st.button("Back: " + ("all findings" if prev_key == "glance" else CHAPTERS[prev_key]["label"].split(": ", 1)[1]),
                  icon=":material/arrow_back:", on_click=_goto, args=(prev_key,))
        if idx < len(IDS) - 1:
            nxt = IDS[idx + 1]
            st.button(f"Next: {CHAPTERS[nxt]['label'].split(': ', 1)[1]}", icon=":material/arrow_forward:", type="primary",
                      on_click=_goto, args=(nxt,))
        else:
            st.button("Back to all findings", icon=":material/dashboard:", type="primary", on_click=_goto, args=("glance",))

if st.session_state.get("find_scroll"):
    ui.scroll_to_top(f"f{st.session_state.find_scroll}")
ui.animate_numbers(f"{choice}-{st.session_state.get(f'ans_{choice}')}-{st.session_state.get(f'skip_{choice}')}")
