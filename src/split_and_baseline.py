"""Family-grouped holdout split, leak-free pipeline, and M2 baseline evaluation."""

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score, accuracy_score

from data_utils import (
    RANDOM_STATE,
    BEAK_COLS,
    MORPH_COLS,
    TARGET_COL,
    GROUP_COL,
    get_project_root,
    load_clean_avonet,
)


def create_family_holdout_split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Partition the dataset into an ~80% train/CV set and a locked ~20% final test set
    using StratifiedGroupKFold grouped by Family1 (resolving M1 instructor feedback).
    """
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(
        sgkf.split(df[MORPH_COLS], df[TARGET_COL], groups=df[GROUP_COL])
    )

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # Strict leakage guard: zero taxonomic family overlap between train and locked test
    train_fams = set(train_df[GROUP_COL])
    test_fams = set(test_df[GROUP_COL])
    overlap = train_fams.intersection(test_fams)
    assert len(overlap) == 0, f"Family leakage detected: {len(overlap)} shared families!"

    from hashlib import sha256
    identity = train_df[["Species1", GROUP_COL, TARGET_COL]].to_csv(index=False, lineterminator="\n")
    if (overlap or len(test_df) != 2042 or test_df[GROUP_COL].nunique() != 52
            or sha256(identity.encode()).hexdigest() !=
            "2247dab51f106d6350f3b8bd2c1a9f62ecc90275051f47c7f568fc6d3d46548f"):
        raise ValueError("Unexpected split. Check AVONET file and scikit-learn version.")
    return train_df, test_df


def build_linear_pipeline() -> Pipeline:
    """Build a leak-free preprocessing + default L2 LogisticRegression pipeline."""
    return Pipeline([
        ("log1p", FunctionTransformer(np.log1p, validate=False)),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])


def get_scoring_dict() -> dict:
    """Return task-appropriate multi-class evaluation scorers with safe zero_division."""
    return {
        "macro_f1": make_scorer(f1_score, average="macro", pos_label=None, zero_division=0),
        "weighted_f1": make_scorer(f1_score, average="weighted", pos_label=None, zero_division=0),
        "macro_prec": make_scorer(precision_score, average="macro", pos_label=None, zero_division=0),
        "macro_rec": make_scorer(recall_score, average="macro", pos_label=None, zero_division=0),
        "accuracy": make_scorer(accuracy_score),
    }


def evaluate_m2_baselines(train_df: pd.DataFrame, tables_dir) -> pd.DataFrame:
    """
    Evaluate simple M2 baselines exclusively on the ~80% training split
    under both StratifiedKFold(5) and StratifiedGroupKFold(5).
    """
    y_train = train_df[TARGET_COL]
    groups_train = train_df[GROUP_COL]
    scoring = get_scoring_dict()

    cv_schemes = {
        "StratifiedKFold (5-fold)": (
            StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
            None,
        ),
        "StratifiedGroupKFold (5-fold, Family1)": (
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
            groups_train,
        ),
    }

    baselines = [
        ("Dummy (Most Frequent)", MORPH_COLS, DummyClassifier(strategy="most_frequent")),
        ("Dummy (Stratified)", MORPH_COLS, DummyClassifier(strategy="stratified", random_state=RANDOM_STATE)),
        ("LogReg (Beak-Only, 4 feats)", BEAK_COLS, build_linear_pipeline()),
        ("LogReg (All Morph, 11 feats)", MORPH_COLS, build_linear_pipeline()),
    ]

    results = []
    for cv_name, (cv_obj, grp) in cv_schemes.items():
        for model_name, feat_cols, estimator in baselines:
            X_sub = train_df[feat_cols]
            scores = cross_validate(
                estimator,
                X_sub,
                y_train,
                cv=cv_obj,
                groups=grp,
                scoring=scoring,
                n_jobs=-1, error_score="raise",
            )
            row = {
                "CV_Scheme": cv_name,
                "Baseline_Model": model_name,
                "Macro_F1_Mean": round(scores["test_macro_f1"].mean(), 4),
                "Macro_F1_Std": round(scores["test_macro_f1"].std(), 4),
                "Weighted_F1_Mean": round(scores["test_weighted_f1"].mean(), 4),
                "Weighted_F1_Std": round(scores["test_weighted_f1"].std(), 4),
                "Macro_Prec_Mean": round(scores["test_macro_prec"].mean(), 4),
                "Macro_Rec_Mean": round(scores["test_macro_rec"].mean(), 4),
                "Accuracy_Mean": round(scores["test_accuracy"].mean(), 4),
                "Accuracy_Std": round(scores["test_accuracy"].std(), 4),
            }
            results.append(row)

    res_df = pd.DataFrame(results)
    res_df.to_csv(tables_dir / "m2_baseline_cv_results.csv", index=False)
    return res_df


def run_split_and_baseline() -> None:
    """Execute the family-grouped holdout split and M2 CV baseline checks."""
    root = get_project_root()
    tables_dir = root / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    df_model, _ = load_clean_avonet()
    train_df, test_df = create_family_holdout_split(df_model)

    print("=" * 72)
    print("FAMILY-GROUPED HOLDOUT SPLIT SUMMARY (LOCKED TEST SET)")
    print("=" * 72)
    print(
        f"Train/CV set : {len(train_df):,} species ({100*len(train_df)/len(df_model):.1f}%) | "
        f"{train_df[GROUP_COL].nunique()} families | {train_df[TARGET_COL].nunique()} classes"
    )
    print(
        f"Locked Test  : {len(test_df):,} species ({100*len(test_df)/len(df_model):.1f}%) | "
        f"{test_df[GROUP_COL].nunique()} families | {test_df[TARGET_COL].nunique()} classes"
    )
    print("Shared families between Train and Locked Test: 0 (verified via assert)")

    # Save partition summary table
    split_summary = pd.DataFrame({
        "Trophic_Niche": df_model[TARGET_COL].value_counts().index,
        "Total_Count": df_model[TARGET_COL].value_counts().values,
        "Train_Count": [int((train_df[TARGET_COL] == c).sum()) for c in df_model[TARGET_COL].value_counts().index],
        "Locked_Test_Count": [int((test_df[TARGET_COL] == c).sum()) for c in df_model[TARGET_COL].value_counts().index],
    })
    split_summary.to_csv(tables_dir / "split_summary.csv", index=False)
    print("\n--- Class Counts Across Train/CV vs. Locked Test ---")
    print(split_summary.to_string(index=False))

    print("\n" + "=" * 72)
    print("M2 BASELINE 5-FOLD CV RESULTS (ON ~80% TRAIN SET ONLY)")
    print("=" * 72)
    res_df = evaluate_m2_baselines(train_df, tables_dir)

    # Compact display with mean +/- std
    display_df = pd.DataFrame({
        "CV_Scheme": res_df["CV_Scheme"],
        "Baseline_Model": res_df["Baseline_Model"],
        "Macro_F1": res_df.apply(lambda r: f"{r['Macro_F1_Mean']:.3f} ± {r['Macro_F1_Std']:.3f}", axis=1),
        "Weighted_F1": res_df.apply(lambda r: f"{r['Weighted_F1_Mean']:.3f} ± {r['Weighted_F1_Std']:.3f}", axis=1),
        "Macro_Prec": res_df["Macro_Prec_Mean"].map(lambda v: f"{v:.3f}"),
        "Macro_Rec": res_df["Macro_Rec_Mean"].map(lambda v: f"{v:.3f}"),
        "Accuracy": res_df.apply(lambda r: f"{r['Accuracy_Mean']:.3f} ± {r['Accuracy_Std']:.3f}", axis=1),
    })
    print(display_df.to_string(index=False))
    print(f"\n[OK] Saved baseline tables to {tables_dir}")


if __name__ == "__main__":
    run_split_and_baseline()