"""The data: the CSV files the project is built on — what each one says in plain words, then the files themselves."""

import html

import streamlit as st

import ui
from data_access import DATA, RESULTS, dataset

# file: (icon, plain title, plain description, accent)
FILES = {
    "grid_cells.csv": ("grid_view", "The grid", "The 14,701 squares of 500 m × 500 m that cover Karachi: where each one is "
                                                "and which town it belongs to.", "#0f766e"),
    "terrain.csv": ("landscape", "Height of the land", "Height above sea level, steepness, and whether a square lies in a "
                                                       "hollow or on a rise.", "#92400e"),
    "land_cover.csv": ("forest", "What covers the ground", "How much of each square is buildings, plants, bare ground or "
                                                           "water.", "#16a34a"),
    "sentinel2_indices.csv": ("satellite_alt", "Greenery and buildings, seen from space",
                              "Two satellite measures of how green and how built-up each square looks today.", "#0891b2"),
    "landsat_history.csv": ("history", "24 years of satellite history", "Ground temperature and greenery in 2001, 2010, "
                                                                         "2015, 2020 and 2024.", "#ea580c"),
    "rainfall.csv": ("rainy", "Rainfall", "Normal monthly and monsoon rain for each square, and the extreme 2022 monsoon.",
                     "#4f46e5"),
    "population.csv": ("groups", "People", "Estimated number of residents in 2015, 2020 and 2025.", "#7c3aed"),
    "osm_infrastructure.csv": ("route", "Roads, buildings and drains", "Roads, junctions and buildings drawn on the free "
                                                                       "world map, and the distance to drains and rivers.",
                               "#475569"),
    "water_and_floods.csv": ("water", "Water and floods", "How often satellites saw water (1984–2021), radar flood pictures "
                                                          "from 2020 and 2022, and the distance to the sea.", "#2563eb"),
    "land_use_change.csv": ("domain", "Built-up land, 2005 and 2017", "Share of hard surfaces from land-use maps of two "
                                                                      "years, to measure growth.", "#be123c"),
    "rainfall_monthly_city.csv": ("calendar_month", "Rain, month by month", "Karachi's average rainfall for every month "
                                                                            "from 1981 to 2025.", "#6366f1"),
}
KIND_WORDS = {"observed": "measured by a satellite or sensor", "derived": "calculated from measurements",
              "modelled": "estimated by a computer model", "assigned": "copied from a coarser (bigger) pixel",
              "key": "the id that links the files", "-": ""}

ui.page_header("database", "The data", "Eleven open data files, one row per square",
               "Everything in this project comes from free, public sources: satellites, elevation models, rainfall records, "
               "population estimates and the volunteer-made OpenStreetMap. Each file has one row for every 500 m square, "
               "and the squares are linked by their id (<code>grid_id</code>). An empty value means <i>not observed</i> — "
               "never a guess.")

@st.cache_resource(show_spinner=False)
def file_info() -> dict:
    """Per file: its rows of the data dictionary, sources, size and row count (computed once)."""
    dictionary = dataset("data_dictionary.csv")
    info = {}
    for n in FILES:
        cols = dictionary[dictionary.file.isin([n, "(every file)"])][["column", "description", "unit", "period", "kind"]].copy()
        cols["kind"] = cols.kind.map(lambda k: f"{k} — {KIND_WORDS[k]}" if KIND_WORDS.get(k) else k)
        own = dictionary[dictionary.file == n]
        info[n] = {"columns": cols, "sources": ", ".join(dict.fromkeys(own.source)),
                   "n_columns": len(own) + (1 if n != "rainfall_monthly_city.csv" else 0),
                   "rows": len(dataset(n)), "kb": round((DATA / n).stat().st_size / 1024)}
    return info


INFO = file_info()
cards = []
for i, (name, (ic, title, text, accent)) in enumerate(FILES.items()):
    sources = INFO[name]["sources"]
    cards.append(f"<div class='k-feat k-anim' style='--d:{50 * i}ms; --accent:{accent}'>{ui.icon(ic)}"
                 f"<div class='k-h'>{title}</div><p>{text}</p>"
                 f"<p class='src'>{ui.icon('source')} {html.escape(sources)} · <code>{name}</code></p></div>")
st.markdown(f"<div class='k-ds'>{''.join(cards)}</div>", unsafe_allow_html=True)

ui.section("Look inside a file", "Pick a file to see what every column means, and the first rows.")
name = st.selectbox("File", list(FILES), format_func=lambda n: f"{FILES[n][1]}  ({n})", key="w_dataset",
                    label_visibility="collapsed")
df = dataset(name)
cols = INFO[name]["columns"]
a, b = st.columns([1, 1.5], gap="medium")
with a:
    with st.container(border=True):
        st.markdown(f"**What the columns mean** · {len(cols)} columns")
        st.dataframe(cols, hide_index=True, height=320,
                     column_config={"description": st.column_config.TextColumn(width="large")})
with b:
    with st.container(border=True):
        st.markdown(f"**The first 200 of {len(df):,} rows**")
        st.dataframe(df.head(200), hide_index=True, height=320)
st.download_button(f"Download {name}", (DATA / name).read_bytes(), file_name=name, mime="text/csv",
                   icon=":material/download:", type="primary")

with st.expander("For data-mining students: file sizes and the results files", icon=":material/school:"):
    overview = [{"file": n, "columns": INFO[n]["n_columns"], "rows": INFO[n]["rows"], "source": INFO[n]["sources"],
                 "size (KB)": INFO[n]["kb"]} for n in FILES]
    st.dataframe(overview, hide_index=True, height=35 * (len(overview) + 1) + 3)
    st.markdown("**Results written by the data-mining steps** (`results/`, created by `python data_mining/run_all.py`)")
    files = sorted(p.name for p in RESULTS.glob("*.csv")) + ["classification_tree_rules.txt", "summary.json"]
    st.caption(" · ".join(f"`{f}`" for f in files))
