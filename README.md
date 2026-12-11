# KUVIS — Karachi Urban Vulnerability Intelligence System

A data-mining project on open satellite and map data for Karachi. The city is divided into **500 m × 500 m grid
cells**. For each cell, ten CSV datasets describe:
- surface temperature
- vegetation
- land cover
- terrain
- rainfall
- population
- roads and buildings
- surface water

Seven data-mining steps then find patterns:
- clusters
- hot spots
- association rules
- a decision tree
- anomalies
- a vulnerability index

Every result can be explored cell by cell in an **interactive map app**. The app is written for people who have never
heard of data mining: every result is told in everyday words. The methods and scores are still there, in fold-out
"technical details" sections for data-mining students.

This is a simplified version of the full KUVIS project, which used PostGIS, a FastAPI backend and a React frontend.
The data are now plain CSV files, all data-mining code is in one folder, and the app is a single Streamlit program.
The main results are the same (see [Accuracy](#accuracy-compared-with-the-full-kuvis)).

> Historical satellite and open data, not real-time. Results are research outputs, not an official risk assessment.
> Land *surface* temperature is not air temperature.

## Run it

**Windows, one click:** double-click `run_app.bat`. On first use it creates the Python environment, runs the data
mining, and opens http://localhost:8501.

**By hand** (Python 3.12, from this folder):

```bash
python -m venv .venv
.venv\Scripts\activate             # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python data_mining/run_all.py      # about a minute, writes results/
streamlit run app/streamlit_app.py # open http://localhost:8501
```

Run Streamlit from this folder, because `.streamlit/config.toml` turns on static file serving, which the map needs.
On the first start the app writes the 40 map layer files to `app/static/layers/`, which takes about 10 s. Later starts
are instant. If you rerun the data mining, the layer files are rebuilt automatically.

## Folder layout

```
KUVIS/
├── data/                    INPUT  – 11 CSV files + data_dictionary.csv (every column explained)
├── data_mining/             ALL DATA-MINING CODE – step1 … step7, one concept per file (see data_mining/README.md)
├── results/                 OUTPUT – CSV results + summary.json (written by data_mining/run_all.py)
├── app/                     MAP APP (Streamlit)
│   ├── streamlit_app.py       entry point and page navigation
│   ├── views/                 the 5 pages: home, map_explorer, findings, data_mining, datasets
│   ├── map_layers.py          the 40 map layers: plain titles, colours, legends, cached layer files
│   ├── data_access.py         loads data/ and results/ (cached)
│   ├── plain.py               turns technical results into everyday words (group names, rules, facts)
│   ├── ui.py                  styling and animations, cards, location report, legends, charts
│   └── static/                town boundaries (towns.json) and the logo
├── scripts/export_from_kuvis.py   one-time export that produced data/ from the full KUVIS project
├── requirements.txt
└── run_app.bat
```

## The datasets (`data/`)

The ten per-cell files have one row per grid cell (14,701 rows each) and share the key column **`grid_id`**.
`data_dictionary.csv` lists every column with its description, unit, source, period, and whether it is *observed*,
*derived*, *modelled* or *assigned*. A blank value means *not observed*.

| File | Content | Source |
|---|---|---|
| `grid_cells.csv` | cell position, town, share inside Karachi | KUVIS grid, geoBoundaries |
| `terrain.csv` | elevation, slope, terrain position | NASADEM (30 m) |
| `land_cover.csv` | built-up / vegetation / bare / water share | ESA WorldCover 2021 (10 m) |
| `sentinel2_indices.csv` | NDVI (vegetation), NDBI (built-up) | Sentinel-2, winter 2023/24 |
| `landsat_history.csv` | surface temperature and NDVI for 2001, 2010, 2015, 2020, 2024 | Landsat 5, 8, 9 |
| `rainfall.csv` | annual and monsoon normals 1991–2020, 2022 monsoon | CHIRPS (~5.5 km) |
| `population.csv` | population 2015, 2020, 2025, density | WorldPop (100 m) |
| `osm_infrastructure.csv` | road, junction and building density, distance to drains and waterways | OpenStreetMap |
| `water_and_floods.csv` | surface-water history, radar flood water 2020/2022, distance to coast | JRC Global Surface Water, Sentinel-1 |
| `land_use_change.csv` | artificial-surface share 2005 and 2017 | World Bank EO4SD |
| `rainfall_monthly_city.csv` | Karachi-average rainfall for every month 1981–2025 | CHIRPS |

## The data-mining steps (`data_mining/`)

| Step | Concept | What it finds in Karachi |
|---|---|---|
| 1 Preprocessing | integration, cleaning, transformation, normalization | one clean table: 14,701 cells × 68 columns, 13,187 of them land cells |
| 2 Exploration | statistics, Spearman correlation, change over time | built-up land is cooler at the surface than bare desert |
| 3 Clustering | K-means (silhouette, elbow), DBSCAN | heat profiles, heat hot spots, change trajectories, infrastructure profiles |
| 4 Association rules | Apriori (support, confidence, lift) | IF-THEN rules for surface heat and for where water collects |
| 5 Classification | Decision Tree, spatial cross-validation | predicts where surface water collects; checked with radar |
| 6 Anomaly detection | Isolation Forest | cells unusually warm/cool for their context; unusual change |
| 7 Vulnerability index | normalization, weighting, sensitivity analysis | UVI, stress regimes, stress concentrations |

[data_mining/README.md](data_mining/README.md) has the details and parameters. Each script's docstring explains its
concept.

## The app (`app/`)

| Page | What it shows |
|---|---|
| **Overview** | what the project is about in plain words, headline numbers that count up, the four kinds of stress, the main results and a four-step summary |
| **Explore the map** | 40 maps in 6 topics (Heat, Flooding, City growth, Roads & buildings, Overall stress, Time travel 2001–2024). Hover any square for its value; click one for its story: what stands out, its stress score on an animated ring with the four kinds of stress, what each analysis found there, and its key facts compared with the rest of Karachi. "Zoom to" flies the camera to any of 24 towns. |
| **What we found** | an interactive tour of seven findings. An "At a glance" page shows all seven as cards. Each finding then: (1) asks a quick **guess** (the right answer and your guess are shown after); (2) tells the answer as a short story with a big number; (3) has a **Try it yourself** panel (see below); (4) gives a **"Say it in one breath"** sentence to explain it to anyone, plus why it matters; (5) has buttons that open the matching map layers; and (6) has a "How do we know?" section with the methods and scores. "Reset all guesses" starts again for a new audience. |
| **How it works** | one panel per data-mining step: the question it answers, an everyday analogy, what it found (rules as sentences, the decision tree as yes/no questions), then the technical details (parameters, tables, charts) for data-mining students. Next / Back buttons walk through the steps. |
| **The data** | a card for each CSV file in plain words, then the column dictionary, a preview and a download button |

**"Try it yourself" panels on the findings page.** Each one is computed from `data/` and `results/`; nothing is typed
in by hand.

| Finding | Guess | Try it yourself |
|---|---|---|
| 1 · Hot desert | Where does the ground get hottest? | pick a year (2001–2024): bars show how much hotter or cooler built-up, bare and green land were |
| 2 · Heat vs floods | Are the hottest places also flood-prone? | change what counts as "hottest" / "most flood-prone" (top 5–50 %): two 100-square grids compare the overlap you would expect by chance with the real overlap |
| 3 · Who is affected | How many people live in the most stressed fifth? | pick a town: people at each stress level, and which of the four pressures is strongest there |
| 4 · Predicting water | Which single fact best predicts where water collects? | describe a place with sliders (height, buildings, distance to rivers and to the sea), or load a random **real** square. The decision tree answers, highlights the yes/no path it took, and says whether satellites really saw water there. Two 100-square grids show how often it is right. |
| 5 · The 2022 monsoon | How much rain fell compared with normal? | pick any year (1981–2025): rain gauges compare it with a normal monsoon, and show its rank |
| 6 · A growing city | How many more people since 2015? | growth of all 24 towns, in % or in extra people, plus the three kinds of change since 2001 |
| 7 · Missing maps | How many crowded areas are well mapped? | change what counts as "well mapped": a 100-square grid and the share for each town |

### Plain language

`app/plain.py` translates results into everyday words without changing them. Some examples:
- Cluster names generated by step 3 become readable names: *"high built-up, high population density, low LST"*
  becomes *"Mostly built-up, crowded, cooler ground"*.
- Association rules become sentences. *Built-up=>60 % ⇒ Surface heat=Low (confidence 0.97, lift 2.9)* becomes
  *"Where buildings cover more than 60 % of the area, the ground stays relatively cool in 97% of cases — 2.9× more often
  than across Karachi as a whole."*
- ROC-AUC is explained as *"shown one flooded and one dry area, it gave the flooded one the higher score 84 times
  out of 100"*.
- Percentiles become *"More stressed than 26 % of Karachi"*.

### Animations

All page animations are CSS and use only `transform` and `opacity`, which the browser can draw cheaply. Cards rise into
view one after another, numbers count up once, bars and the score ring fill, and the hero has slowly drifting colour
glows. All of them switch off when the computer is set to reduce motion. Two map animations run on the graphics
card (deck.gl):
- When you switch maps, every square fades from its old colour to its new one (650 ms). This works because every
  layer file lists the same squares in the same order.
- Choosing a town in "Zoom to" glides the camera there (1.2 s).

The colour fade makes deck.gl's graphics library (luma.gl) print two harmless warnings in the browser console
(`layout for attribute "positions" not present in buffer layout`). The map is drawn correctly.

### Why the map stays smooth

- **Built once, then served as files.** Each layer (13,187 coloured cells) is written once to a JSON file in
  `app/static/layers/`. The browser downloads it once and caches it, so a rerun sends only the file's URL, not
  13,187 rows.
- **One rerun area.** Only the map part of the page reruns when you click or switch layers (`st.fragment`). The map
  keeps its identity (`key`), so the camera and the selection stay where they are.
- **Square cells on the GPU.** Cells are drawn by deck.gl's `GridCellLayer`. The selected cell gets its own gold
  outline layer, so the rest of the map keeps its colours.
- **No click delay.** Double-click zoom is turned off, so a click is handled at once instead of after a 300 ms wait.
- **Cached data.** All data and results are loaded once per server (`st.cache_resource`).
- **Findings page.** Only the chosen finding is drawn. Each "Try it yourself" panel is a fragment, so moving a
  slider reruns only that panel (under 0.2 s). The tables the panels need (per-town totals, rank of every square,
  the parsed decision tree) are prepared once. The animations (squares popping in, bars growing) use only
  `transform` and `opacity`, so the browser can run them on the GPU.

Measured in Edge on an Intel UHD 630 laptop GPU. Response times depend on how busy the PC is, so both cases are
shown:

| Measurement | Quiet PC | Busy PC (heavy background programs) |
|---|---|---|
| Frame rate: idle / hovering / panning | 60 / 60 / 60 fps (worst frame 17 ms) | 60 / 60 / 60 fps |
| Click to report updated | 130–190 ms | 240–600 ms |
| Layer switch (new layer file received) | 190–250 ms | 420–740 ms |
| Building one location report (server) | about 2 ms | |
| Opening a page or step (server work) | 25–300 ms, once per page; the map's frame rate is not affected | |
| Findings page: "Try it yourself" slider or button | under 0.2 s to redraw; 60 fps while squares and bars animate, and while scrolling | |
| Server start | about 2 s (about 10 s on the very first start, which writes the layer files) | |

## Key findings (numbers from `results/summary.json`)

1. **Daytime surface heat is a desert effect, not a city effect.**
   - Built-up cells are cooler at the surface than bare cells in every epoch: −3.6 °C (2001), widening to −6.1 °C (2024).
   - Surface temperature rises with distance from the sea (ρ = +0.66) and falls with built-up share (ρ = −0.52).
   - DBSCAN finds 26 heat hot spots: 20 mostly bare ground, 4 shrub, 2 cropland, none more than 5 % built-up. The
     largest has 483 cells in Gadap Town, and 68 % of the hottest cells are bare.
   - Rule: IF built-up > 60 % THEN surface heat = Low (confidence 97 %, lift 2.9).
2. **Heat stress and flood stress are in different places.**
   - Spearman ρ between the heat and flood dimensions is −0.61.
   - So the UVI depends on the weights: only 22 % of top-quintile cells stay above P60 under 95 % of 1,000 random
     weightings.
   - K-means stress regimes (3) show which stresses combine where.
3. **Where water collects can be predicted from terrain.**
   - Decision tree, depth 3, tested on unseen 5 km blocks: balanced accuracy 0.851, ROC-AUC 0.894, recall 0.86,
     precision 0.26.
   - The first split is elevation ≤ 8.2 m, and elevation carries 80 % of the importance.
   - Against radar flood water from 2020/2022, which the model never saw, the tree scores AUC 0.84. Elevation alone
     scores 0.77.
   - All 28 flood rules also raise the rate of radar-detected flooding.
4. **OpenStreetMap is incomplete.** 66 % of densely built cells have fewer than 50 mapped buildings per km², so the
   infrastructure clusters partly reflect mapping effort.
5. **Change and anomalies.**
   - K-means finds 3 change trajectories 2001→2024.
   - Isolation Forest flags 256 cells with unusual vegetation change (96 loss, 160 gain).
   - It also flags 238 cells unusually warm (76) or cool (162) for their context.

The 2022 monsoon was the wettest since 1981, at 671 mm (380 % of the 1991–2020 normal).

## Accuracy compared with the original full pipeline

This project started as a much bigger pipeline (PostGIS database, FastAPI backend, React frontend). It works
from the same per-cell data, exported once from that original pipeline by `scripts/export_from_kuvis.py`.

| Result | Original pipeline | This project |
|---|---|---|
| Built-up − bare relative surface temperature, 2001 → 2024 | −3.6 → −6.1 °C | −3.6 → −6.1 °C |
| Heat K-means | K = 3, silhouette 0.531, 413-cell green cluster | K = 3, 0.531, 413 cells |
| Urban-change K-means | K = 3, silhouette 0.378 | K = 3, 0.377 |
| Decision tree, spatial CV | balanced accuracy 0.852, AUC 0.896 | 0.851, 0.894 |
| Decision tree vs radar flood water | AUC 0.845 | AUC 0.843 |
| Flood association rules | 28 | 28 |
| Heat anomalies (Isolation Forest) | 238 (74 warmer, 164 cooler) | 238 (76 warmer, 162 cooler) |
| OSM buildings vs population, Spearman ρ | 0.522 | 0.522 |
| UVI top-quintile stable share | 0.218 | 0.218 |
| UVI median rank range | 55.4 | 55.5 |
| Stress concentrations (DBSCAN) | 37 | 36 |

Three results differ on purpose:
- **Infrastructure K-means: K = 4** (silhouette 0.582) **instead of K = 8** (0.585). The original log-transformed population
  density twice; this project logs every density once.
- **Heat hot spots: 26 instead of 20.** This project takes the hottest 10 % of all 13,162 land cells that have a 2024
  temperature (1,318 cells). The original took 10 % of the 11,889 cells used for heat clustering.
- **Heat rules: 30 instead of 14.** The original cut variables into equal-count thirds, which fails for built-up share (53 %
  zeros) and population (34 % zeros), so those two variables silently dropped out. This project uses fixed bins
  (built-up < 20 / 20–60 / > 60 %), so built-up and population now appear in the rules.

### What was simplified

| Original full pipeline | This project |
|---|---|
| PostGIS database, FastAPI backend, React + MapLibre frontend | CSV files + one Streamlit app |
| Parquet files, raster downloads from Planetary Computer | 11 CSV files (5.6 MB) |
| FP-Growth | Apriori (finds the same frequent itemsets; the classic course algorithm) |
| Extra methods: Getis–Ord Gi*, Moran's I, LOF comparison, OLS regression, Theil–Sen trends, land-use transition matrix, feature-space DBSCAN, flood K-means, vulnerability rules | removed; the core concepts remain, one per step |
| Per-scene statistics (persistence of anomalies over individual satellite dates) | epoch-level data only |

## Limitations

- Historical data, not real-time.
- 500 m cells hide street-level detail.
- Rainfall comes from ~5.5 km pixels.
- Population is modelled (WorldPop).
- The flood label is satellite-observed intermittent water, not a record of street flooding, and radar cannot see
  water between buildings.
- Associations are not causes.
- The vulnerability index compares places *within* Karachi; it is not an official risk assessment.
#   K U V I S _ 2  
 #   g e o _ s p a t i a l  
 