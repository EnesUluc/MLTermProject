# CENG463 – Group 7: Avian Trophic Niche Prediction from Morphology (AVONET)

This repository contains the reproducible Milestone M2, M3 and M4 pipelines for **Group 7**. We predict a bird species’ trophic niche from beak and body measurements and compare random cross-validation with validation on unseen taxonomic families.

**The final test set was evaluated once in M4.** To reproduce the final results from saved predictions, complete steps 1–2 and 5 below. Do not repeat the `freeze` or `evaluate` commands.

## Project Structure

```text
AvonetModel/
├── data/                            # Created locally for the AVONET CSV
├── results/
│   ├── figures/                     # M2 exploratory plots and M3 diagnostics
│   ├── tables/                      # Data audit, baseline CV and model comparisons
│   ├── protocol.json                # Frozen M4 settings and SHA-256 checksums
│   ├── final/                       # Test predictions, metrics and error analysis
│   └── analysis/                    # Paired class and family comparisons
├── src/
│   ├── data_utils.py                # Figshare download and input validation
│   ├── audit_and_eda.py             # Training-only data audit and four EDA plots
│   ├── split_and_baseline.py        # Family-grouped holdout and baseline CV
│   ├── run_m2.py                    # Runs all M2 stages
│   ├── features_and_pipelines.py    # Beak ratios, log1p and standardization
│   ├── m3_controlled_experiments.py # Feature, scaling and sensitivity experiments
│   ├── m3_model_comparison.py       # Six classifiers under SKF and SGKF
│   ├── m3_mlp_error_analysis.py     # Out-of-fold MLP predictions and diagnostics
│   ├── develop.py                   # Runs M2 and M3 in sequence
│   ├── verify.py                    # Checks development tables and figures
│   ├── test_protocol.py             # Tests the evaluation lock on synthetic data
│   └── final.py                     # M4 rehearsal, model lock, evaluation and reporting
├── figures.py                       # Builds M4 comparisons from saved results
├── report.pdf                       # IEEE two-column final report
├── AI_USAGE.md                      # M1–M4 AI-use disclosure
├── requirements.txt                 # Pinned Python dependencies
└── README.md
```

## Dataset Access

The pipeline uses `AVONET1_BirdLife.csv` from **AVONET** (Tobias et al., 2022, *Ecology Letters*, CC BY 4.0).

* [Figshare dataset](https://doi.org/10.6084/m9.figshare.16586228) · [Download ELEData.zip](https://ndownloader.figshare.com/files/38429873)
* The raw dataset is excluded from the archive. If `data/AVONET1_BirdLife.csv` is missing, `fetch_avonet_data()` downloads the archive and extracts the CSV from `ELEData/TraitData/`. For offline use, copy the original CSV into `data/` before running the development pipeline.
* Expected SHA-256 of the original CSV: `04d61b64277da09fa4be7663d14c3ea81cf11d54d0987f412b4cc1b887e3abe3`. Re-saving the file in a spreadsheet editor can change this checksum.

## Setup and Reproduction

1. Create and activate a Python 3.12 virtual environment (reference version 3.12.16):

   **macOS / Linux**

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```

   **Windows PowerShell**

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Check the evaluation protocol and rehearse the metrics on a development fold:

   ```bash
   python src/test_protocol.py
   python src/final.py check
   ```

4. Reproduce M2 and M3 outputs and verify the regenerated files:

   ```bash
   python src/develop.py
   python src/verify.py
   ```

   `develop.py` runs `run_m2.py`, `m3_controlled_experiments.py`, `m3_mlp_error_analysis.py` and `m3_model_comparison.py` in that order. The full grid search can take several minutes. To check the supplied development outputs without retraining, run only `python src/verify.py`.

5. Reproduce M4 tables and figures from the archived predictions and protocol:

   ```bash
   python src/final.py report
   python figures.py
   ```

   These commands require no raw data or model fitting. Keep `results/protocol.json` and `results/final/predictions.csv` unchanged.


## Expected Outputs

### Milestone M2

* `results/tables/training_audit.csv`, `feature_summary.csv` and `class_distribution.csv` — Quality checks, statistics for 11 morphological measurements and counts across 10 trophic niches.
* `results/tables/split_summary.csv` — Development set of 8,957 species from 191 families and locked test set of 2,042 species from 52 families, with zero shared families (Table I).
* `results/tables/m2_baseline_cv_results.csv` — Five-fold baseline scores under `StratifiedKFold` (SKF) and `StratifiedGroupKFold` (SGKF), grouped by `Family1`.
* `results/figures/fig1_*.png` through `fig4_*.png` — Four exploratory plots. The original M2 plots used all rows. The final report uses development-only plots, including `fig2_log_transform.png` and `fig3_correlation_heatmap.png` (Figs. 1–2).

### Milestone M3

* `results/tables/m3_controlled_experiments.csv` and `results/figures/fig5_m3_controlled_experiments.png` — Feature ablation, scaling, wing pruning and nine-class sensitivity checks (Table III). All controlled logistic experiments use Newton–Cholesky because L-BFGS encountered convergence issues on raw traits.
* `results/tables/m3_model_comparison.csv` and `results/figures/fig6_m3_model_comparison.png` — Six classifiers under SKF and SGKF, including mean scores, standard deviations and training–validation gaps (Table IV). Table II lists the search grids defined in `src/m3_model_comparison.py`.
* `results/tables/mlp_grouped_folds.csv`, `mlp_oof.csv`, `oof_confusion.csv` and `results/figures/fig7_mlp_class_error_analysis.png` — MLP fold scores (Table V), pooled out-of-fold class metrics and confusion matrix.

The selected MLP achieved **0.3665 ± 0.0498 Macro F1** across grouped folds. Pooling all out-of-fold predictions before calculating Macro F1 gives **0.4113**. The report uses the fold mean for model selection and pooled predictions for class diagnostics. Search budgets varied across models, and tuning and validation shared folds.

### Milestone M4

* `results/protocol.json` — The frozen pipeline uses 11 measurements and three beak ratios, `log1p`, `StandardScaler` and an MLP with hidden layers `(128, 64)`, `alpha=0.01`, early stopping and seed 42.
* `results/final/predictions.csv` — One row per held-out species with the true label and predictions from the MLP, majority classifier and 11-feature logistic baseline.
* `results/final/metrics.csv` — Test scores and paired 95% confidence intervals from 5,000 family-level bootstrap samples (Table VI).
* `results/final/class_scores.csv`, `family.csv` and `errors.csv` — Per-class precision, recall and F1 (Table VII), family accuracy and misclassified species.
* `results/final/MLP_counts.csv`, `Majority_counts.csv`, `LogReg11_counts.csv` and `confusion.png` — Confusion counts for all three classifiers and the normalized MLP heatmap (Fig. 4).
* `results/analysis/class_contrasts.csv`, `contrast.pdf`, `families.csv` and `families.pdf` — Paired class and family comparisons generated by `figures.py` (Figs. 3 and 5).

| Model | Macro F1 | Weighted F1 | Accuracy |
|---|---:|---:|---:|
| Majority | 0.0761 | 0.3564 | 52.06% |
| Logistic Regression (11 features) | 0.4248 | 0.5796 | 62.73% |
| MLP (14 features) | 0.4484 | 0.6837 | 70.27% |

The test set contains nine of the ten training classes. Scavenger has no test examples, so it is excluded from the Macro F1 average. The MLP’s Macro F1 advantage over logistic regression was 0.0236, with a paired 95% interval of −0.0551 to 0.1108. The interval includes zero.
