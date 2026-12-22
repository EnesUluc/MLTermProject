# CENG463 – Group 7: Avian Trophic Niche Prediction from Morphology (AVONET)

This repository contains the reproducible Milestone M2 pipeline (data fetching, quality audit, exploratory visualizations, family-grouped holdout split, and baseline cross-validation) for **Group 7**.

## Project Structure

```text
AvonetModel/
├── data/                   # Auto-populated by fetch_avonet_data() (excluded from Git)
├── results/
│   ├── figures/            # 4 IEEE-ready EDA figures (PNG/JPG, 300 DPI)
│   └── tables/             # Audit summaries and M2 baseline CV tables (CSV)
├── src/
│   ├── data_utils.py       # Platform-independent Figshare fetcher & schema guard
│   ├── audit_and_eda.py    # Quality audit (duplicates, skewness, inference) & 4 plots
│   ├── split_and_baseline.py # StratifiedGroupKFold holdout + leak-free Pipeline + CV
│   ├── run_m2.py           # Single entry point executing all M2 stages
│   ├── features_and_pipelines.py    # M3 leak-free BeakRatioAdder, log1p & StandardScaler Pipeline
│   ├── m3_controlled_experiments.py # M3 feature ablation, scaling, wing pruning & 9-class checks
│   ├── m3_model_comparison.py       # M3 GridSearchCV comparison across 6 models (SKF vs. SGKF)
│   └── m3_mlp_error_analysis.py     # M3 champion MLP confusion matrix & per-class F1 analysis
├── M2_Report.pdf                # IEEE two-column Milestone M2 report
├── M3_Report.pdf                # IEEE two-column Milestone M3 report
├── requirements.txt
└── README.md
```

## Dataset Access

The pipeline uses `AVONET1_BirdLife.csv` from **AVONET** (Tobias et al., 2022, *Ecology Letters*, CC BY 4.0):
- Figshare DOI: `https://doi.org/10.6084/m9.figshare.16586228`
- Raw data files are **not** committed to the repository. Running any script automatically downloads `ELEData.zip` from Figshare and extracts only `AVONET1_BirdLife.csv` into `data/` if it is not already present locally.

## Setup and Reproduction

1. Create and activate a Python 3.10+ virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # On Windows: .venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Reproduce all M2 statistics, tables, figures, and baseline CV scores in one command:
   ```bash
   python src/run_m2.py
   ```
4. Reproduce M3 outputs (in execution order):
   ```bash
   python src/m3_controlled_experiments.py
   python src/m3_model_comparison.py
   python src/m3_mlp_error_analysis.py
   ```

## Expected Outputs

### Milestone M2

- `results/tables/feature_summary.csv` — Descriptive statistics, skewness, and IQR outlier counts for all 11 morphological features.
- `results/tables/class_distribution.csv` — Species and family counts across the 10 `Trophic.Niche` classes.
- `results/tables/split_summary.csv` — Class counts across the ~80% Train/CV split (`8,957` species, `191` families) and locked ~20% Test split (`2,042` species, `52` families, `0` shared families).
- `results/tables/m2_baseline_cv_results.csv` — 5-fold `StratifiedKFold` vs. `StratifiedGroupKFold` baseline CV metrics (`mean` and `std`).
- `results/figures/fig1_*.png` through `fig4_*.png` — Four interpreted EDA figures embedded in `M2_Report.pdf`.

### Milestone M3

* `results/tables/m3_controlled_experiments.csv` — 5-fold CV results for feature ablation, `log1p + StandardScaler`, collinear wing pruning, and 9-class sensitivity checks (Table I).
* `results/tables/m3_model_comparison.csv` — Unified 5-fold `GridSearchCV` results across 6 models (`DummyClassifier`, `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, `MLPClassifier`) under SKF and SGKF (Tables II & III).
* `results/figures/fig5_m3_controlled_experiments.png` — Controlled ablation, scaling, pruning, and 9-class sensitivity plot.
* `results/figures/fig6_m3_model_comparison.png` — Model Macro F1 comparison and taxonomic overfitting gap plot.
* `results/figures/fig7_mlp_class_error_analysis.png` — Out-of-fold SGKF confusion matrix and per-class F1 vs. support plot for the champion `MLPClassifier`.
