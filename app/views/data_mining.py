"""How it works: the seven data-mining steps, each explained in everyday words first (the question, an analogy, what
it found), with the technical details for data-mining students in a fold-out section underneath."""

import pandas as pd
import streamlit as st

import plain
import ui
from data_access import check_results, result, results_version, summary, text_file
from map_layers import CLUSTER_COLORS

check_results()
V = results_version()
S = summary(V)
NAMES = plain.group_names(V)

STEPS = ["1 · Prepare the data", "2 · First look", "3 · Group look-alikes", "4 · Find patterns", "5 · Predict water",
         "6 · Spot the unusual", "7 · Score stress"]
TECH = "Technical details (for data-mining students)"

FEATURE_WORDS = plain.FEATURE_WORDS


def tfinding(title: str, body: str) -> None:
    st.markdown(f"**{title}** — {body}", unsafe_allow_html=True)


def code_ref(file: str) -> None:
    st.caption(f"Code: `data_mining/{file}` · run on its own with `python data_mining/{file}`")


def chart_card(title: str):
    box = st.container(border=True)
    box.markdown(f"<div style='font-weight:700;color:#0f172a;margin-bottom:.2rem'>{title}</div>", unsafe_allow_html=True)
    return box


def group_rows(application: str) -> list:
    prof = result("clustering_profiles", V).query("application == @application")
    return [(CLUSTER_COLORS[int(r.cluster) % len(CLUSTER_COLORS)], f"Group {int(r.cluster) + 1}: {NAMES[application][int(r.cluster)]}",
             int(r.n_cells), float(r.share)) for r in prof.itertuples()]


def rules_card(title: str, ic: str, accent: str, rules: pd.DataFrame) -> None:
    items = "".join(f"<li>{plain.rule_sentence(x['if'], x['then'], x.confidence, x.lift)}</li>" for _, x in rules.iterrows())
    st.markdown(f"<div class='k-story k-anim' style='--accent:{accent}'><span class='k-kicker'>{ui.icon(ic)} {title}</span>"
                f"<ul class='k-rules'>{items}</ul></div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------------------------------------- page
ui.page_header("settings_suggest", "How it works", "From satellite pictures to answers, in seven steps",
               "Each step asks one question about Karachi. Here is that question, how the computer answers it — "
               "explained without jargon — and what it found. Data-mining students will find the methods, settings and "
               "scores in the technical section under each step.")


def _go(delta: int) -> None:
    st.session_state.w_step = STEPS[STEPS.index(st.session_state.w_step) + delta]
    st.session_state.step_scroll = st.session_state.get("step_scroll", 0) + 1


step = st.segmented_control("Step", STEPS, default=STEPS[0], required=True, key="w_step", label_visibility="collapsed")
idx = STEPS.index(step)
st.space(8)

# --------------------------------------------------------------------------------------------- 1 preprocessing
if idx == 0:
    p = S["preprocessing"]
    ui.step_header(1, "Prepare the data", "preprocessing — integration, cleaning, transformation")
    ui.explain("How do we put ten very different sources — satellite pictures, land height, rainfall, population and "
               "street maps — side by side?",
               f"Like laying ten see-through sheets on top of each other. Every source is cut into the same "
               f"{p['n_cells']:,} squares of 500 m, so each square gets one row with all its measurements. Squares that are "
               "mostly sea or outside Karachi are left out. Where a satellite could not see the ground, the value stays "
               "empty: we never guess.")
    med = pd.DataFrame({"year": [str(y) for y in p["median_lst_by_epoch"]],
                        "°C": list(p["median_lst_by_epoch"].values())})
    a, b = st.columns([1.2, 1], gap="medium")
    with a:
        ui.found_list("What it produced", [
            f"<b>{p['n_land_cells']:,} squares</b> on land analysed, covering {p['area_km2_land']:,.0f} km²",
            f"<b>{p['n_columns']} measurements</b> for every square after combining the {p['n_datasets']} sources",
            "Satellite temperatures from different years were taken on days with different weather (see the chart). "
            "So instead of “48 °C”, each square is described as “<b>x °C hotter or cooler than a typical spot that "
            "year</b>” — that makes the years comparable."])
    with b:
        with chart_card("Typical ground temperature in each satellite year"):
            ui.bar_chart(med, "year", "°C", order=None, height=230, value_title="°C", category_title="",
                         value_format=".1f", colour="#f59e0b")
            st.caption("The weather on the day of the picture changes the whole city's temperature.")
    with st.expander(TECH, icon=":material/school:"):
        code_ref("step1_preprocessing.py")
        st.markdown("""
- **Integration** – all ten CSV files have one row per 500 m cell, so they are joined on `grid_id` (left join, one-to-one).
- **Cleaning** – a cell is analysed if ≥ 50 % of it lies inside Karachi and < 50 % is water. Missing values are **not**
  filled in: a missing satellite value means *not observed*, and inventing it would create fake patterns.
- **Transformation** – *relative LST* = cell temperature − median of all land cells in the same year. Also: relative
  NDVI, change 2001→2024, log population density, population growth.
- **Normalization / discretization** helpers used later: z-score, percentile rank, robust z (median & MAD),
  tertiles (Low / Medium / High) and fixed bins.""")
        st.markdown("**Missing values per column** (kept missing, never filled in)")
        st.dataframe(result("preprocessing_missing_values", V), hide_index=True, height=260)

# --------------------------------------------------------------------------------------------- 2 exploration
if idx == 1:
    e = S["exploration"]
    o = e["osm_completeness"]
    ui.step_header(2, "First look", "exploratory data analysis — statistics, correlation, change over time")
    ui.explain("Before searching for patterns: what does the data look like, and which measurements go together?",
               "Like a doctor's first check-up: averages, ranges, and which numbers rise and fall together. Does the "
               "ground get hotter where there is less greenery? Further from the sea? Is the free map complete enough "
               "to trust?")
    ui.found_list("What it found", [
        f"Built-up areas are <b>{abs(e['built_minus_bare_last']):.1f} °C cooler</b> at the surface than bare land (2024), "
        "and cooler in every year since 2001.",
        "The ground gets hotter the <b>further from the sea</b> and the <b>higher the land</b>; it is cooler where there "
        "are more buildings and people. Greenery barely matters in this dry city.",
        f"The 2022 monsoon was {e['wettest_monsoons'][0]['percent_of_normal'] / 100:.1f}× a normal one — the wettest in the records.",
        f"Free online maps are incomplete: {o['share_poorly_mapped']:.0%} of densely built areas have hardly any buildings drawn."])
    corr = result("eda_correlation_with_lst", V).copy()
    corr["measurement"] = corr.variable.map(FEATURE_WORDS).fillna(corr.variable)
    a, b = st.columns(2, gap="medium")
    with a:
        with chart_card("Hotter or cooler than typical, by kind of land"):
            ui.heat_by_cover_chart(result("eda_heat_by_land_cover", V), height=260, plain_words=True)
    with b:
        with chart_card("What goes with hotter ground?"):
            ui.bar_chart(corr, "measurement", "spearman_rho_with_lst_2024", horizontal=True, order="value", height=260,
                         value_title="← goes with cooler ground · goes with hotter ground →", category_title="",
                         value_format="+.2f",
                         colour={"condition": {"test": "datum.spearman_rho_with_lst_2024 < 0", "value": "#2563eb"},
                                 "value": "#ea580c"})
            st.caption("Longer bar = stronger link (from −1 to +1). 0 means no link at all.")
    ui.map_buttons(["lst_rel_2024", "elevation", "buildings"], "exp")
    with st.expander(TECH, icon=":material/school:"):
        code_ref("step2_exploration.py")
        tfinding("Surface cool island", f"median relative LST of built-up minus bare cells: {e['built_minus_bare_first']:+.1f} °C "
                 f"(2001) → {e['built_minus_bare_last']:+.1f} °C (2024).")
        tfinding("Spearman ρ with LST 2024", ", ".join(f"{r.variable} {r.spearman_rho_with_lst_2024:+.3f}" for r in corr.itertuples()))
        tfinding("OSM completeness", f"{o['dense_poorly_mapped']:,} of {o['dense_cells']:,} cells with built-up share ≥ 50 % "
                 f"have < 50 OSM buildings per km²; ρ(buildings, population) = {o['rho_buildings_population']:.2f}.")
        tfinding("NDVI drift", f"median NDVI {e['median_ndvi_2001']:.3f} (2001) → {e['median_ndvi_2024']:.3f} (2024), partly sensor.")
        st.markdown("**Summary statistics (land cells)**")
        st.dataframe(result("eda_summary_statistics", V), hide_index=True)

# --------------------------------------------------------------------------------------------- 3 clustering
if idx == 2:
    c = S["clustering"]
    h = c["heat_hotspots"]
    ui.step_header(3, "Group look-alikes", "clustering — K-means and DBSCAN")
    ui.explain("Which parts of Karachi are alike — without telling the computer what to look for?",
               "Like sorting a pile of unlabelled photos into piles of similar ones. <b>K-means</b> puts every square into a "
               "few groups whose members resemble each other most. A second method, <b>DBSCAN</b>, looks for places where "
               "the hottest squares crowd together — the hot spots — and ignores lone hot squares.")
    a, b, d = st.columns(3, gap="medium")
    for col, (title, app) in zip((a, b, d), [("Kinds of areas, by heat", "heat profiles"),
                                            ("How areas changed since 2001", "urban change"),
                                            ("Kinds of areas, by roads and buildings", "infrastructure")]):
        with col, chart_card(title):
            st.markdown(ui.groups_html(group_rows(app)), unsafe_allow_html=True)
    st.caption("Group names are written by the computer from what makes each group different from the city average.")
    ui.found_list("What it found", [
        f"Most of Karachi ({group_rows('heat profiles')[-1][3]:.0%}) is “typical” for heat; the groups that stand out are the "
        "green, cool places and the built-up, crowded (and also cooler) places.",
        f"<b>{h['n_hotspots']} heat hot spots</b>: the hottest 10 % of squares crowd together in {h['n_hotspots']} patches, "
        f"the largest with {h['largest_cells']} squares in {h['largest_town']}. {h['share_hottest_bare']:.0%} of the hottest "
        "squares are bare ground."])
    ui.map_buttons(["heat_cluster", "heat_hotspot", "urban_cluster", "infra_cluster"], "clu")
    with st.expander(TECH, icon=":material/school:"):
        code_ref("step3_clustering.py")
        st.markdown("""
**K-means** groups cells around *K* centres (variables z-scored first). *K* is chosen by the **silhouette** score
(how much closer a cell is to its own cluster than to the next one) — the highest silhouette for K ≥ 3 that leaves no
cluster with < 2 % of cells; the **elbow** of the inertia curve is shown for comparison.
**DBSCAN** finds dense groups of points without fixing K and marks isolated points as noise; here it runs on map
coordinates to find hot spots (eps = 750 m ≈ one cell diagonal + margin, min_samples = 5).""")
        ks = result("clustering_k_selection", V)
        x, y = st.columns(2)
        with x:
            st.markdown("**Silhouette by K** (higher is better)")
            ui.line_chart(ks, "k", "silhouette", color="application", x_title="K", height=240)
        with y:
            st.markdown("**Inertia by K** (elbow method)")
            ui.line_chart(ks, "k", "inertia", color="application", x_title="K", height=240)
        st.markdown(f"Chosen K: heat profiles **{c['heat']['k']}** (silhouette {c['heat']['silhouette']:.2f}) · "
                    f"urban change **{c['urban']['k']}** ({c['urban']['silhouette']:.2f}) · "
                    f"infrastructure **{c['infra']['k']}** ({c['infra']['silhouette']:.2f})")
        prof = result("clustering_profiles", V)
        st.markdown("**Cluster profiles** — technical names generated from each cluster's z-scores (|z| ≥ 0.5)")
        st.dataframe(prof[["application", "cluster", "name", "n_cells", "share"]], hide_index=True,
                     column_config={"share": st.column_config.ProgressColumn("share", format="percent", min_value=0, max_value=1)})
        st.markdown(f"**Heat hot spots (DBSCAN)** on cells with relative LST ≥ {h['threshold_rel_lst']:.1f} °C "
                    f"({h['n_hottest_cells']:,} cells)")
        st.dataframe(result("heat_hotspots", V).head(10).round(2), hide_index=True)

# --------------------------------------------------------------------------------------------- 4 rules
if idx == 3:
    r = S["association_rules"]
    heat = result("rules_heat", V)
    flood = result("rules_flood", V)
    ui.step_header(4, "Find patterns", "association rules — Apriori")
    ui.explain("Which conditions tend to come together: “where X, there is usually Y”?",
               "Like a shop noticing that people who buy bread often buy butter too. Here every square is a “basket” of "
               "facts — <i>low land</i>, <i>little greenery</i>, <i>near the sea</i> — and the computer looks for facts that "
               "appear together much more often than chance would explain.")
    cool = heat[heat["then"] == "Surface heat=Low"].sort_values("lift", ascending=False).head(3)
    hot = heat[heat["then"] == "Surface heat=High"].sort_values("lift", ascending=False).head(3)
    a, b = st.columns(2, gap="medium")
    with a:
        rules_card("Where the ground stays cool", "ac_unit", "#2563eb", cool)
    with b:
        rules_card("Where the ground gets very hot", "local_fire_department", "#ea580c", hot)
    rules_card("Where water collects", "water_drop", "#0369a1", flood.sort_values("lift", ascending=False).head(3))
    st.markdown(f"<p class='k-note'>{ui.icon('info')} A pattern is not a cause: it says what usually goes together. "
                f"As a check, all {r['flood']['rules_with_sar_lift_above_1']} water patterns also point to places that radar "
                "saw flooded in 2020 and 2022 — a source the computer never used to find them.</p>", unsafe_allow_html=True)
    with st.expander(TECH, icon=":material/school:"):
        code_ref("step4_association_rules.py")
        st.markdown("""Each cell becomes a *transaction* of items such as `Elevation=<=10 m`. Apriori finds frequent item
combinations, then rules **IF A THEN B**:
**support** = share of cells with A and B · **confidence** = P(B | A) · **lift** = confidence ÷ P(B)
(lift > 1: A makes B more likely than usual). Redundant rules (a shorter rule is as strong) are removed.
In the sentences above, “in X % of cases” is the confidence and “N× more often” is the lift.""")
        st.markdown(f"**Heat rules** — {r['heat']['n_rules']} rules from {r['heat']['n_transactions']:,} cells "
                    "(support ≥ 5 %, confidence ≥ 60 %, lift ≥ 1.2)")
        st.dataframe(heat, hide_index=True, height=280)
        f = r["flood"]
        st.markdown(f"**Flood rules** — conclusion: *intermittent surface water observed* (base rate {f['base_rate']:.1%}); "
                    f"{f['n_rules']} rules; {f['rules_with_sar_lift_above_1']} of {f['rules_checked_with_radar']} also raise "
                    f"the radar-flood rate (median sar_lift {f['median_sar_lift']:.1f}×).")
        st.dataframe(flood, hide_index=True, height=280)

# --------------------------------------------------------------------------------------------- 5 classification
if idx == 4:
    c = S["classification"]
    sp, rc = c["spatial_cv"], c["radar_check"]
    ui.step_header(5, "Predict water", "classification — decision tree with spatial cross-validation")
    ui.explain("Can we tell, from the land alone, where rainwater will collect?",
               "Like a game of 20 questions: a <b>decision tree</b> asks yes/no questions about a square until it can make "
               "a guess. It learned from places where satellites have seen water, and was then tested on whole parts of "
               "the city it had never seen — like an exam with new questions.")
    a, b = st.columns([1.15, 1], gap="medium")
    with a:
        with chart_card("The questions the computer learned to ask"):
            st.markdown(f"<div class='k-anim'>{ui.tree_html(plain.parse_tree(text_file('classification_tree_rules.txt', V)))}</div>",
                        unsafe_allow_html=True)
            st.caption("Read from the top. Questions whose answer would not change the guess are left out.")
    with b:
        imp = result("classification_importance", V)
        used = imp[imp.importance > 0].copy()
        used["measurement"] = used.feature.map(FEATURE_WORDS).fillna(used.feature)
        used["share"] = 100 * used.importance
        with chart_card("What the model relies on"):
            ui.bar_chart(used, "measurement", "share", horizontal=True, height=200, category_title="",
                         value_title="% of its decisions", value_format=".0f", colour="#0369a1")
            st.caption(f"The other {len(imp) - len(used)} measurements were not needed.")
    wet, dry = sp["TP"] + sp["FN"], sp["TN"] + sp["FP"]
    ui.found_list("How well it works", [
        f"Of <b>{wet:,}</b> squares where water was seen, it found <b>{sp['TP']:,}</b> ({sp['recall']:.0%}).",
        f"Of {dry:,} dry squares, it wrongly flagged {sp['FP']:,} — so only about 1 in {round(1 / sp['precision'])} of its "
        "warnings is a place where water was actually seen. Many low, dry places look just like wet ones.",
        f"Tested on radar flood pictures from 2020 and 2022 (never used for learning): shown one flooded and one dry "
        f"square, it gave the flooded one the higher score <b>{100 * rc['tree_auc']:.0f} times out of 100</b>; using height "
        f"alone: {100 * rc['elevation_only_auc']:.0f}."], accent="#0369a1")
    ui.map_buttons(["flood_probability", "water_observed", "sar_flood"], "cls")
    with st.expander(TECH, icon=":material/school:"):
        code_ref("step5_classification.py")
        st.markdown(f"""**Label:** intermittent surface water observed (JRC satellite record, seasonal water ≥ 2 % of the cell;
positive rate {c['positive_rate']:.1%}). **Inputs:** terrain, land cover, NDVI, distances to drains / waterways / coast,
monsoon rainfall — no water variable, so the label is not predicted from itself. **Evaluation:** 5-fold cross-validation
with whole 5 km blocks held out (neighbouring cells are near-copies), compared with an ordinary random split.""")
        m = result("classification_metrics", V)
        st.dataframe(m[["evaluation", "balanced_accuracy", "roc_auc", "precision", "recall", "f1", "accuracy"]], hide_index=True)
        st.markdown(f"Best depth **{c['best_depth']}** (class weights balanced). Balanced accuracy "
                    f"**{sp['balanced_accuracy']:.3f}**, ROC-AUC **{sp['roc_auc']:.3f}**. The random split scores about the "
                    "same because a depth-3 tree is too simple to memorise neighbours.")
        cm = pd.DataFrame({"predicted no water": [sp["TN"], sp["FN"]], "predicted water": [sp["FP"], sp["TP"]]},
                          index=["observed no water", "observed water"])
        x, y = st.columns([1, 1.2])
        with x:
            st.markdown("**Confusion matrix (spatial CV)**")
            st.dataframe(cm)
            tfinding("Radar check (Sentinel-1)", f"{rc['n_cells']:,} cells, {rc['n_flooded']} flooded; ROC-AUC "
                     f"{rc['tree_auc']:.2f} vs {rc['elevation_only_auc']:.2f} for elevation alone.")
        with y:
            st.markdown("**The tree as IF-THEN rules** (class 1 = water observed)")
            st.code(text_file("classification_tree_rules.txt", V), language=None)

# --------------------------------------------------------------------------------------------- 6 anomalies
if idx == 5:
    a_ = S["anomaly_detection"]
    ui.step_header(6, "Spot the unusual", "anomaly detection — Isolation Forest")
    ui.explain("Which places do not behave like places similar to them?",
               "A desert square is hot simply because it is desert — that is not news. So each square is compared with "
               "squares of the same kind of land, with its neighbours and with its own past. The computer then plays "
               "“odd one out”: an <b>Isolation Forest</b> flags the 2 % of squares that are easiest to tell apart from all "
               "the others.")
    cover = pd.DataFrame({"kind of land": [plain.COVER_WORDS.get(k, k).capitalize() for k in a_["heat"]["flagged_by_cover"]],
                          "areas": list(a_["heat"]["flagged_by_cover"].values())})
    a, b = st.columns([1.1, 1], gap="medium")
    with a:
        ui.found_list("What it found", [
            f"<b>{a_['heat']['n_flagged']} areas</b> are unusually hot or cool: {a_['heat']['n_warmer']} hotter and "
            f"{a_['heat']['n_cooler']} cooler than expected for their kind of land, their neighbours and their past.",
            f"<b>{a_['change']['n_flagged']} areas</b> changed unusually since 2001: {a_['change']['n_loss']} lost greenery "
            f"unusually fast, {a_['change']['n_gain']} became unusually greener.",
            "“Unusual” means <i>worth a closer look</i> — not dangerous, and not an error."], accent="#7c3aed")
    with b:
        with chart_card("Unusually hot or cool areas, by kind of land"):
            ui.bar_chart(cover, "kind of land", "areas", height=240, category_title="", value_title="areas",
                         value_format=",d", colour="#7c3aed")
    ui.map_buttons(["heat_anomaly", "change_anomaly"], "ano")
    with st.expander(TECH, icon=":material/school:"):
        code_ref("step6_anomaly_detection.py")
        st.markdown("""Isolation Forest isolates records with random splits; unusual records are isolated after few splits.
`contamination = 2 %` flags the 2 % most unusual cells. Context features: (1) difference from cells of the same land cover,
(2) from neighbours within 1.5 km, (3) from the cell's own past epochs. For change 2001→2024 the context is cells that
*started* in a similar state.""")
        an = result("anomaly_cells", V)
        top = an[an.heat_anomaly != "normal"].sort_values("heat_anomaly_score", ascending=False).head(12)
        st.markdown("**Most unusual heat cells**")
        st.dataframe(top[["grid_id", "heat_anomaly", "heat_anomaly_score", "heat_vs_land_cover", "heat_vs_neighbours",
                          "heat_vs_own_history"]], hide_index=True, height=260)

# --------------------------------------------------------------------------------------------- 7 vulnerability
if idx == 6:
    v = S["vulnerability"]
    ui.step_header(7, "Score stress", "composite index, sensitivity analysis, K-means and DBSCAN")
    ui.explain("Which places face the most pressure overall — and how sure can we be?",
               "Like a school report card. Every square gets four marks — heat, flood risk, growth pressure and lack of "
               "greenery — each saying how it compares with the rest of Karachi (0 = best, 1 = worst). The overall score "
               "is their average. Then the ranking is recomputed 1,000 times with different weights, to see how much it "
               "depends on what you care about most.")
    ui.feature_cards([
        ("local_fire_department", "Heat", "How hot the ground is compared with the rest of Karachi, in 2024 and on average "
                                          "since 2015.", "#dc2626"),
        ("water_drop", "Flood risk", "Low land, hollows, hard surfaces, monsoon rain and water seen before.", "#2563eb"),
        ("apartment", "Growth pressure", "New residents (2015–2025) and new buildings (2005–2017).", "#7c3aed"),
        ("park", "Lack of greenery", "Little greenery today, greenery lost since 2001, few plants.", "#16a34a")])
    regimes = result("vulnerability_regimes", V)
    a, b = st.columns(2, gap="medium")
    with a:
        ui.found_list("What it found", [
            f"<b>{v['population_very_high'] / 1e6:.1f} million people</b> live in the most stressed fifth of the city.",
            "Heat and flood risk are found in <b>opposite places</b> (high desert vs. low coast), so the ranking depends on "
            f"the weights: only {v['stable_top_share']:.0%} of the most stressed areas stay near the top under almost every "
            "weighting.",
            f"So the computer also sorts areas into <b>{v['k_regimes']} types of stress</b> (right), and finds "
            f"<b>{v['n_hotspots']} stress hot spots</b>."], accent="#c7262b")
    with b:
        with chart_card("Types of stress (share of Karachi)"):
            st.markdown(ui.groups_html([(CLUSTER_COLORS[int(x.cluster) % len(CLUSTER_COLORS)],
                                         f"Group {int(x.cluster) + 1}: {NAMES['stress regimes'][int(x.cluster)]}",
                                         int(x.n_cells), float(x.share)) for x in regimes.itertuples()]),
                        unsafe_allow_html=True)
    ui.map_buttons(["uvi", "stress_regime", "stress_hotspot", "rank_range"], "vul")
    with st.expander(TECH, icon=":material/school:"):
        code_ref("step7_vulnerability_index.py")
        st.markdown("""Each input is turned into a **percentile rank** (0 = least, 1 = most stressed); inputs are averaged into four
dimensions; the **UVI** is their equal-weight mean (0.25 each). **Sensitivity analysis** recomputes the ranks with
1,000 random weight sets. Then K-means (stress regimes) and DBSCAN (concentrations) from step 3 are reused.""")
        dims = pd.DataFrame({"dimension": ["heat", "flood", "urbanization", "environmental"],
                             "inputs (− = low value is stressful)": [
                                 "relative LST 2024, mean relative LST 2015–2024",
                                 "−elevation, −terrain position, built-up share, monsoon rainfall, surface-water occurrence",
                                 "population growth 2015–2025, built-up change 2005–2017",
                                 "−NDVI, −relative NDVI change 2001–2024, −vegetation share"]})
        st.dataframe(dims, hide_index=True)
        tfinding("Weight sensitivity", f"Spearman ρ(heat, flood) = {v['rho_heat_flood']:+.2f}; "
                 f"{ui.pct_text(v['stable_top_share'])} of top-quintile cells stay above P60 in 95 % of random weightings "
                 f"(median rank range {v['median_rank_range']:.0f} percentile points).")
        x, y = st.columns(2)
        with x:
            st.markdown("**Correlation between dimensions (Spearman)**")
            st.dataframe(result("vulnerability_dimension_correlation", V), hide_index=True)
            st.markdown("**People per UVI class (WorldPop 2025)**")
            st.dataframe(result("vulnerability_by_class", V), hide_index=True)
        with y:
            st.markdown("**Stress regimes (K-means on the 4 dimensions)**")
            st.dataframe(regimes[["cluster", "name", "n_cells", "mean_uvi"]].round(3), hide_index=True)
            st.markdown(f"**Stress concentrations (DBSCAN on the top 10 %)** — {v['n_hotspots']}")
            st.dataframe(result("vulnerability_hotspots", V).head(8).round(3), hide_index=True, height=230)

# --------------------------------------------------------------------------------------------- previous / next
st.space(10)
with st.container(horizontal=True, horizontal_alignment="distribute"):
    if idx > 0:
        st.button(f"Back: {STEPS[idx - 1].split(' · ')[1]}", icon=":material/arrow_back:", on_click=_go, args=(-1,))
    else:
        st.empty()
    if idx < len(STEPS) - 1:
        st.button(f"Next: {STEPS[idx + 1].split(' · ')[1]}", icon=":material/arrow_forward:", type="primary",
                  on_click=_go, args=(1,))
    else:
        if st.button("See it all on the map", icon=":material/map:", type="primary"):
            st.switch_page("views/map_explorer.py")
if st.session_state.get("step_scroll"):
    ui.scroll_to_top(f"s{st.session_state.step_scroll}")
ui.animate_numbers(step)
