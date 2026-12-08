"""Explore the map: choose a topic and a map, hover for values, click a square for its full story.

Speed: the map section is a fragment (only it re-runs on interaction), the map receives only the URL of a cached
layer file, and every table lookup comes from memory. Pan / zoom / hover run entirely in the browser (WebGL).
Two animations run on the graphics card: colours morph when the layer changes (every layer file lists the same
squares in the same order, so deck.gl can fade each square from its old colour to its new one), and the camera
flies when you pick a town.
"""

import math

import pydeck as pdk
import streamlit as st

import plain
import ui
from data_access import cells, check_results, percentiles, results_version
from map_layers import BY_ID, LAYERS, THEME_LABELS, THEMES, build, towns_url

check_results()
VERSION = results_version()
LAYER_INFO = build(VERSION)
DF = cells(VERSION)
PCT = percentiles(VERSION)
NAMES = plain.group_names(VERSION)
ORDER = LAYER_INFO["order"]

DEFAULT_LAYER = {"Heat": "lst_rel_2024", "Flood": "flood_probability", "Urban growth": "ndvi_change",
                 "Infrastructure": "roads", "Vulnerability": "uvi", "History": "hist_heat_2024"}
KARACHI_VIEW = {"latitude": 25.02, "longitude": 67.18, "zoom": 9.2}
COLOUR_MORPH_MS = 650
FLY_MS = 1200

st.session_state.setdefault("map_theme", "Vulnerability")
st.session_state.setdefault("map_layers", dict(DEFAULT_LAYER))
st.session_state.setdefault("selected", None)
st.session_state.setdefault("last_selection", None)


@st.cache_resource(show_spinner=False)
def town_views(version: str) -> dict:
    """Centre and zoom for every town, from the extent of its squares."""
    views = {"All Karachi": KARACHI_VIEW}
    for town, g in cells(version).groupby("town"):
        span = max(g.lon.max() - g.lon.min(), (g.lat.max() - g.lat.min()) * 1.1, 0.02)
        zoom = min(13.5, math.log2(360 / span) - 0.9)
        views[town] = {"latitude": float(g.lat.mean()), "longitude": float(g.lon.mean()), "zoom": round(zoom, 2)}
    return views


def _read_click() -> None:
    """Turn the map's selection into a grid_id BEFORE drawing, so the highlight appears on the same run."""
    state = st.session_state.get("kmap")
    if not state:
        return
    indices = tuple((state.get("selection") or {}).get("indices", {}).get("cells", []) or [])
    if indices != st.session_state.last_selection:        # a new click (or a click on empty map)
        st.session_state.last_selection = indices
        st.session_state.selected = ORDER[indices[0]] if indices and indices[0] < len(ORDER) else None


def _layer_controls() -> str:
    theme = st.segmented_control("Topic", THEMES, default=st.session_state.map_theme, required=True,
                                 format_func=THEME_LABELS.get, key="w_theme", label_visibility="collapsed")
    st.session_state.map_theme = theme
    choices = [layer.id for layer in LAYERS if layer.theme == theme]
    c1, c2, c3 = st.columns([2.4, 1.3, 0.6], vertical_alignment="bottom")
    if theme == "History":
        with c1:
            a, b = st.columns([1, 1.6])
            var = a.radio("Show", ["Heat", "Greenery"], horizontal=True, key="w_hist_var")
            year = b.select_slider("Year — slide to travel in time", [2001, 2010, 2015, 2020, 2024], value=2024,
                                   key="w_hist_year")
        layer_id = f"hist_{'heat' if var == 'Heat' else 'ndvi'}_{year}"
    else:
        current = st.session_state.map_layers.get(theme, DEFAULT_LAYER.get(theme, choices[0]))
        layer_id = c1.selectbox("Map", choices, index=choices.index(current) if current in choices else 0,
                                format_func=lambda i: BY_ID[i].title, key=f"w_layer_{theme}")
    st.session_state.map_layers[theme] = layer_id
    views = town_views(VERSION)
    c2.selectbox("Zoom to", list(views), key="w_town")
    with c3.popover("Style", icon=":material/tune:", width="stretch"):
        st.slider("Colour strength", 0.3, 1.0, 0.85, 0.05, key="w_opacity")
        st.radio("Background map", ["light", "road", "dark"], horizontal=True, key="w_basemap")
        st.toggle("Town borders", True, key="w_towns")
    return layer_id


def _square(lon: float, lat: float, half_m: float = 250) -> dict:
    """GeoJSON outline of a 500 m square around its centre (same shape the GridCellLayer draws)."""
    dy = half_m / 111_320
    dx = half_m / (111_320 * math.cos(math.radians(lat)))
    ring = [[lon - dx, lat - dy], [lon + dx, lat - dy], [lon + dx, lat + dy], [lon - dx, lat + dy], [lon - dx, lat - dy]]
    return {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
                                                       "geometry": {"type": "Polygon", "coordinates": [ring]}}]}


def _deck(layer_id: str) -> pdk.Deck:
    layer = BY_ID[layer_id]
    layers = [pdk.Layer("GridCellLayer", id="cells", data=LAYER_INFO["layers"][layer_id]["url"],
                        get_position="p", get_fill_color="c", cell_size=500, offset=[0, 0], extruded=False,
                        pickable=True, auto_highlight=True, highlight_color=[255, 255, 255, 140],
                        opacity=st.session_state.get("w_opacity", 0.85),
                        transitions={"getFillColor": COLOUR_MORPH_MS})]
    if st.session_state.get("w_towns", True):
        layers.append(pdk.Layer("GeoJsonLayer", id="towns", data=towns_url(), stroked=True, filled=False,
                                get_line_color=[40, 44, 52, 150], line_width_min_pixels=1, pickable=False))
    sel = st.session_state.selected
    if sel in DF.index:   # gold outline around the clicked square
        layers.append(pdk.Layer("GeoJsonLayer", id="selected", data=_square(DF.at[sel, "lon"], DF.at[sel, "lat"]),
                                stroked=True, filled=False, get_line_color=[255, 176, 0, 255], line_width_min_pixels=3,
                                pickable=False))
    views = town_views(VERSION)
    town = st.session_state.get("w_town", "All Karachi")
    # Streamlit's map passes on only the view settings whose VALUES changed, so a fixed duration would be dropped:
    # adding the town's position (1-24 ms, unnoticeable) makes it different for every town.
    fly_ms = FLY_MS + list(views).index(town)
    tooltip = {"html": f"<b>{{n}}</b><br/><span style='opacity:.75'>{layer.title}</span><br/><b style='font-size:13px'>{{t}}</b>",
               "style": {"backgroundColor": "#0f172a", "color": "#f8fafc", "fontSize": "12px", "padding": "8px 11px",
                         "borderRadius": "10px", "boxShadow": "0 8px 24px rgba(0,0,0,.25)", "lineHeight": "1.45"}}
    # doubleClickZoom off: otherwise every click waits ~300 ms to check whether a second click follows.
    # transitionDuration: when "Zoom to" changes the start view, the camera glides there instead of jumping.
    return pdk.Deck(layers=layers, initial_view_state=pdk.ViewState(**views[town], transition_duration=fly_ms), tooltip=tooltip,
                    views=[pdk.View("MapView", controller={"doubleClickZoom": False, "dragRotate": False})],
                    map_style=st.session_state.get("w_basemap", "light"))


@st.fragment
def explorer() -> None:
    _read_click()
    layer_id = _layer_controls()
    st.space(12)   # room for the map toolbar (fullscreen / clear selection) so it does not cover the controls
    map_col, info_col = st.columns([2.35, 1], gap="medium")
    with map_col:
        st.pydeck_chart(_deck(layer_id), on_select="rerun", selection_mode="single-object", key="kmap", height=640)
        st.markdown(ui.legend_html(BY_ID[layer_id], LAYER_INFO["layers"][layer_id]["legend"]), unsafe_allow_html=True)
    with info_col:
        gid = st.session_state.selected
        if gid in DF.index:
            st.markdown(ui.report_html(gid, DF.loc[gid], PCT.loc[gid], NAMES), unsafe_allow_html=True)
        else:
            st.markdown(ui.empty_report_html(), unsafe_allow_html=True)


ui.page_header("map", "Explore the map", "Karachi, square by square",
               f"The city is divided into {len(DF):,} squares of 500 m × 500 m. Choose a topic, then click any square to "
               "see what the analysis found there.")
explorer()
