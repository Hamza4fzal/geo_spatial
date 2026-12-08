"""Overview: what this project is, in plain words, with the headline numbers."""

import streamlit as st

import plain
import ui
from data_access import check_results, results_version, summary

check_results()
V = results_version()
S = summary(V)
F = plain.facts(V)

st.markdown(f"""
<div class='k-hero k-anim'>
  <div class='k-orb o1'></div><div class='k-orb o2'></div><div class='k-orb o3'></div>
  <div class='k-hero-in'>
    <span class='k-pill'><span class='k-dot'></span>Karachi · 2001–2025 · satellite images and open maps</span>
    <div class='k-hero-title'>Where is Karachi under the most <span class='k-grad'>stress</span> — and why?</div>
    <p>We divided the city into {F['n_areas']:,} squares of 500 m × 500 m and collected ten kinds of open data for each
    one, from the ground temperature measured by satellites to the places where rainwater has collected. Computer
    analysis then searched for patterns: where heat, flooding, fast growth and a lack of greenery put the most
    pressure on the city.</p>
  </div>
</div>""", unsafe_allow_html=True)

st.space(14)
with st.container(horizontal=True, gap="small"):
    if st.button("Explore the map", type="primary", icon=":material/map:"):
        st.switch_page("views/map_explorer.py")
    if st.button("See what we found", icon=":material/lightbulb:"):
        st.switch_page("views/findings.py")
    if st.button("How it works", icon=":material/settings_suggest:"):
        st.switch_page("views/data_mining.py")

ui.stat_tiles([
    ("square_foot", ui.number(F["area_km2"], suffix=" km²"), "of Karachi analysed"),
    ("grid_view", ui.number(F["n_areas"]), "squares of 500 m × 500 m"),
    ("groups", ui.number(F["population_2025"] / 1e6, 1, suffix=" million"), "people living there in 2025"),
    ("satellite_alt", ui.number(24, suffix=" years"), "of satellite images (2001–2024)"),
    ("database", ui.number(10), "open data sources combined"),
])

ui.section("Four kinds of stress", "Every square gets a score for each one, compared with the rest of Karachi.")
ui.feature_cards([
    ("local_fire_department", "Heat", "How hot the ground gets on summer mornings, compared with the rest of the city.",
     "#dc2626"),
    ("water_drop", "Flood risk", "Low land, hollows, hard surfaces, heavy rain and places where water has collected "
                                 "before.", "#2563eb"),
    ("apartment", "Growth pressure", "How fast new residents and new buildings have arrived.", "#7c3aed"),
    ("park", "Lack of greenery", "Little greenery today, or greenery lost since 2001.", "#16a34a"),
])
st.markdown("<p class='k-secsub k-anim'>The four are combined into one <b>overall stress score</b> from 0 (least) to 1 "
            "(most) for every square.</p>", unsafe_allow_html=True)

e, v = S["exploration"], S["vulnerability"]
in_100 = max(1, round(100 * F["hot_and_flood_share"])) if F["hot_and_flood_share"] > 0 else 0
ui.section("Headline results", "The full story, with charts, is on the “What we found” page.")
ui.feature_cards([
    ("wb_sunny", "The hottest ground is desert, not city",
     f"Built-up areas are about {abs(e['built_minus_bare_last']):.0f} °C cooler at the surface than bare land. The "
     f"{F['hotspot_count']} heat hot spots lie on the open outskirts, home to only about {round(F['hotspot_people'], -3):,.0f} people.",
     "#ea580c"),
    ("call_split", "Heat and floods hit different places",
     f"{'Fewer than 1' if in_100 <= 1 else in_100} in 100 of the hottest areas {'is' if in_100 <= 1 else 'are'} also among "
     "the most flood-prone. One single score hides two very different problems.", "#2563eb"),
    ("groups", f"{F['very_high_people'] / 1e6:.1f} million people in the most stressed fifth",
     f"That is {F['very_high_people'] / F['population_2025']:.0%} of Karachi's residents, living in the 20 % of the city "
     "with the highest overall stress score.", "#c7262b"),
])

ui.section("How it works, in four steps")
steps = [("Collect", "Ten open data sources: satellite images, elevation, rainfall, population and street maps."),
         ("Combine", "Put everything on one grid of 500 m squares, and make different years comparable."),
         ("Find patterns", "Group look-alike areas, find hot spots, learn where water collects, spot the unusual."),
         ("Score and map", "Combine the four kinds of stress into one score, and show every result on the map.")]
st.markdown("<div class='k-steps'>" + "".join(
    f"<div class='k-step k-anim' style='--d:{100 * i}ms'><span class='n'>{i + 1}</span><b>{t}</b><span class='t'>{x}</span></div>"
    for i, (t, x) in enumerate(steps)) + "</div>", unsafe_allow_html=True)

st.markdown("<p class='k-note k-anim' style='margin-top:1.2rem'>"
            f"{ui.icon('info')} Based on past records, not live data. Ground temperature is measured by satellites on "
            "summer mornings and is not the air temperature people feel. This is a research project, not an official "
            "risk assessment.</p>", unsafe_allow_html=True)
ui.animate_numbers()
