# data_mining/ — every data-mining concept in one folder

Seven scripts, run in order. Each file starts with a docstring that explains **the concept**, **how KUVIS applies it**
and **what it writes**. Each can be run on its own (after step 1), or all together:

```bash
python data_mining/run_all.py          # about a minute; writes everything in results/
python data_mining/step3_clustering.py # one step only (needs results/clean_dataset.csv from step 1)
```

| Step | File | Data-mining concept | Applied to Karachi | Main outputs (`results/`) |
|---|---|---|---|---|
| 1 | `step1_preprocessing.py` | Data integration, cleaning, transformation, normalization, discretization | Join 10 CSVs on `grid_id`; flag land cells; relative LST/NDVI (value − city median of the same year); log population density; growth and change features | `clean_dataset.csv`, `preprocessing_missing_values.csv` |
| 2 | `step2_exploration.py` | Exploratory data analysis: summary statistics, Spearman correlation, change over time, data-quality check | Heat of built-up vs bare vs vegetated land 2001–2024; what correlates with surface temperature; monsoon rainfall per year; OpenStreetMap completeness | `eda_*.csv` |
| 3 | `step3_clustering.py` | K-means (silhouette + elbow to choose K), DBSCAN | Heat profiles; heat hot spots on the map; urban-change trajectories 2001→2024; infrastructure profiles | `clustering_*.csv`, `heat_hotspots.csv` |
| 4 | `step4_association_rules.py` | Apriori: frequent itemsets, support / confidence / lift, redundant-rule pruning | IF-THEN rules for high/low surface heat and for where surface water collects; flood rules checked against radar | `rules_heat.csv`, `rules_flood.csv` |
| 5 | `step5_classification.py` | Decision Tree, spatial cross-validation vs random CV, confusion matrix, feature importance | Predict where intermittent surface water is observed from terrain, land cover and distances; check against Sentinel-1 radar | `classification_*.csv`, `classification_tree_rules.txt` |
| 6 | `step6_anomaly_detection.py` | Isolation Forest (outlier detection) with context features | Cells unusually warm/cool for their land cover, neighbours and own history; unusual vegetation change | `anomaly_cells.csv` |
| 7 | `step7_vulnerability_index.py` | Composite index: percentile normalization, weighting, aggregation, sensitivity analysis (1,000 random weights) + K-means + DBSCAN | Urban Vulnerability Index (UVI) from heat, flood, urbanization and environmental stress; stress regimes; stress concentrations | `vulnerability_*.csv` |

`common.py` holds the shared paths and helpers (load a CSV, save a result, write `results/summary.json`).
`run_all.py` runs steps 1–7 in order. All random parts use `RANDOM_STATE = 42`, so results are reproducible.

## Rules followed in every step

- **Missing stays missing.** A blank satellite value means *not observed*. Nothing is filled in, because invented
  values would create fake patterns. A step uses only the cells that have every variable it needs.
- **Compare relative values across years.** Different Landsat years were imaged on days with different weather, so
  the city median changes from 44 °C to 51 °C. Each cell is compared with the median of its own year.
- **Names and numbers come from the data.** Cluster names are generated from z-scores, and the app reads every
  number it shows from `results/` (mainly `summary.json`).
- **Evaluate honestly.** Neighbouring cells are near-copies of each other, so the decision tree is tested on whole
  5 km blocks it never saw. Its flood predictions and flood rules are also checked against radar flood maps that the
  model never used.

## Key parameters

| Step | Parameter | Value | Why |
|---|---|---|---|
| 1 | land cell | ≥ 50 % inside Karachi and < 50 % water | analyse land, not sea |
| 3 | K | best silhouette for K ≥ 3 with no cluster < 2 % of cells | avoid trivial 2-cluster splits and tiny clusters |
| 3 | DBSCAN | eps = 750 m, min_samples = 5, groups < 5 cells dropped | 750 m is just over the 707 m diagonal between neighbouring cell centres |
| 4 | heat rules | support ≥ 5 %, confidence ≥ 60 %, lift ≥ 1.2, ≤ 4 items | |
| 4 | flood rules | lift ≥ 2, confidence ≥ 2 × base rate | water is rare (6.9 % of cells), so thresholds scale with the base rate |
| 5 | decision tree | depth chosen from 2–8 by spatial CV, balanced class weights, min leaf 1 % | |
| 6 | Isolation Forest | 300 trees, contamination 2 % | |
| 7 | UVI | 4 dimensions × 0.25; a dimension needs ≥ half of its inputs | |
