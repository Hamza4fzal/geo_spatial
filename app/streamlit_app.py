"""KUVIS web app.  Start it from the project folder with:

    streamlit run app/streamlit_app.py
"""

from pathlib import Path

import streamlit as st

st.set_page_config(page_title="KUVIS · Karachi stress map", page_icon=":material/map:", layout="wide",
                   initial_sidebar_state="expanded")

import ui  # noqa: E402  (after set_page_config)

STATIC = Path(__file__).parent / "static"
ui.inject_css()
st.logo(str(STATIC / "logo.svg"), size="large", icon_image=str(STATIC / "logo_icon.svg"))

pages = [
    st.Page("views/home.py", title="Overview", icon=":material/home:", default=True),
    st.Page("views/map_explorer.py", title="Explore the map", icon=":material/map:"),
    st.Page("views/findings.py", title="What we found", icon=":material/lightbulb:"),
    st.Page("views/data_mining.py", title="How it works", icon=":material/settings_suggest:"),
    st.Page("views/datasets.py", title="The data", icon=":material/database:"),
]
page = st.navigation(pages)

with st.sidebar:
    st.markdown("<div class='k-side'><b>Karachi Urban Vulnerability Intelligence System</b><br>"
                "Satellite images and open maps for every 500 m square of Karachi, analysed to show where heat, "
                "flooding, fast growth and lack of greenery put the most pressure on the city.<br><br>"
                "Based on past records (2001–2025), not live data. A research project, not an official risk "
                "assessment.</div>", unsafe_allow_html=True)

page.run()
