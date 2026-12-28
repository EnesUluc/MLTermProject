import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_validate,
)
from features_and_pipelines import NicheMLP as MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from data_utils import (
    GROUP_COL,
    MORPH_COLS,
    RANDOM_STATE,
    TARGET_COL,
    get_project_root,
    load_clean_avonet,
)
from features_and_pipelines import build_pipeline
from split_and_baseline import create_family_holdout_split, get_scoring_dict


def get_model_configs():
    return {
        "Dummy (Most Frequent)": {
            "estimator": DummyClassifier(strategy="most_frequent"),
            "param_grid": None,
        },
        "LogisticRegression": {
            "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            "param_grid": {
                "clf__C": [0.1, 1.0, 10.0],
                "clf__class_weight": [None, "balanced"],
            },
        },
        "DecisionTree": {
            "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "clf__max_depth": [5, 10, 15, None],
                "clf__min_samples_leaf": [1, 5, 10],
                "clf__class_weight": [None, "balanced"],
            },
        },
        "RandomForest": {
            "estimator": RandomForestClassifier(
                n_estimators=200, random_state=RANDOM_STATE, n_jobs=1
            ),
            "param_grid": {
                "clf__max_depth": [10, 20, None],
                "clf__min_samples_leaf": [1, 5],
                "clf__class_weight": [None, "balanced"],
            },
        },
        "HistGradientBoosting": {
            "estimator": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "clf__max_depth": [5, 10, None],
                "clf__learning_rate": [0.05, 0.1],
                "clf__l2_regularization": [0.0, 1.0],
            },
        },
        "MLP": {
            "estimator": MLPClassifier(
                max_iter=500, early_stopping=True, random_state=RANDOM_STATE
            ),
            "param_grid": {
                "clf__hidden_layer_sizes": [(64,), (128, 64)],
                "clf__alpha": [0.0001, 0.01],
            },
        },
    }


def evaluate_model(model_name, config, X, y, groups, cv_name, cv, scoring):
    pipe = build_pipeline(config["estimator"], add_ratios=True, use_scaling=True)
    param_grid = config["param_grid"]
    cv_groups = groups if cv_name == "StratifiedGroupKFold" else None

    if param_grid is None:
        best_params = {}
        scores = cross_validate(
            pipe,
            X,
            y,
            cv=cv,
            groups=cv_groups,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1, error_score="raise",
        )
    else:
        search = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring=scoring["macro_f1"],
            cv=cv,
            n_jobs=-1, error_score="raise",
            refit=True,
        )
        search.fit(X, y, groups=cv_groups)
        best_params = search.best_params_

        scores = cross_validate(
            search.best_estimator_,
            X,
            y,
            cv=cv,
            groups=cv_groups,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1, error_score="raise",
        )

    return {
        "Model": model_name,
        "CV_Scheme": cv_name,
        "Tuned": param_grid is not None,
        "Macro_F1_Mean": round(scores["test_macro_f1"].mean(), 4),
        "Macro_F1_Std": round(scores["test_macro_f1"].std(), 4),
        "Train_Macro_F1_Mean": round(scores["train_macro_f1"].mean(), 4),
        "Overfit_Gap": round(
            scores["train_macro_f1"].mean() - scores["test_macro_f1"].mean(), 4
        ),
        "Weighted_F1_Mean": round(scores["test_weighted_f1"].mean(), 4),
        "Weighted_F1_Std": round(scores["test_weighted_f1"].std(), 4),
        "Macro_Prec_Mean": round(scores["test_macro_prec"].mean(), 4),
        "Macro_Rec_Mean": round(scores["test_macro_rec"].mean(), 4),
        "Accuracy_Mean": round(scores["test_accuracy"].mean(), 4),
        "Accuracy_Std": round(scores["test_accuracy"].std(), 4),
        "Best_Params": json.dumps(best_params),
    }


def main():
    root = get_project_root()
    tables_dir = root / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    df_model, _ = load_clean_avonet()
    train_df, _ = create_family_holdout_split(df_model)

    X = train_df[MORPH_COLS]
    y = train_df[TARGET_COL]
    groups = train_df[GROUP_COL]
    scoring = get_scoring_dict()

    cv_schemes = [
        (
            "StratifiedKFold",
            StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        ),
        (
            "StratifiedGroupKFold",
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        ),
    ]

    results = []
    configs = get_model_configs()

    for cv_name, cv in cv_schemes:
        for model_name, config in configs.items():
            print(f"[RUN] {cv_name} -> {model_name} ...")
            row = evaluate_model(
                model_name, config, X, y, groups, cv_name, cv, scoring
            )
            results.append(row)

    out_path = tables_dir / "m3_model_comparison.csv"
    df = pd.DataFrame(results)
    df.to_csv(out_path, index=False)
    print(f"[OK] Saved {len(results)} rows to {out_path}")

    fig_dir = root / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 8.5,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.8,
        "figure.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.1))
    model_order = [
        "Dummy (Most Frequent)", "DecisionTree", "HistGradientBoosting",
        "LogisticRegression", "RandomForest", "MLP"
    ]
    short_labels = ["Dummy", "Decision\nTree", "HistGB", "LogReg", "Random\nForest", "MLP"]
    x = np.arange(len(model_order))
    w = 0.36

    # Panel (a): Macro F1
    skf_sub = df[df["CV_Scheme"] == "StratifiedKFold"].set_index("Model").loc[model_order]
    sgkf_sub = df[df["CV_Scheme"] == "StratifiedGroupKFold"].set_index("Model").loc[model_order]

    b1 = axes[0].bar(
        x - w / 2, skf_sub["Macro_F1_Mean"], w,
        yerr=skf_sub["Macro_F1_Std"], capsize=3,
        color="#64748b", label="StratifiedKFold (5-fold)"
    )
    sgkf_colors = ["#0f766e" if m != "MLP" else "#b45309" for m in model_order]
    b2 = axes[0].bar(
        x + w / 2, sgkf_sub["Macro_F1_Mean"], w,
        yerr=sgkf_sub["Macro_F1_Std"], capsize=3,
        color=sgkf_colors, label="StratifiedGroupKFold (Family1)"
    )

    for bar, val, std in zip(b1, skf_sub["Macro_F1_Mean"], skf_sub["Macro_F1_Std"]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + std + 0.015, f"{val:.2f}",
                     ha="center", va="bottom", fontsize=6.5, color="#334155")
    for bar, val, std, m in zip(b2, sgkf_sub["Macro_F1_Mean"], sgkf_sub["Macro_F1_Std"], model_order):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + std + 0.015, f"{val:.2f}",
                     ha="center", va="bottom", fontsize=6.5,
                     color="#b45309" if m == "MLP" else "#0f766e", fontweight="bold")

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels)
    axes[0].set_ylabel("Macro F1 Score")
    axes[0].set_ylim(0, 0.90)
    axes[0].set_title("(a) Model Macro F1: Random vs. Family Split")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper left", frameon=True)

    # Panel (b): Overfitting Gap
    gap_order = ["LogisticRegression", "DecisionTree", "RandomForest", "HistGradientBoosting", "MLP"]
    gap_labels = ["LogReg", "Decision\nTree", "Random\nForest", "HistGB", "MLP"]
    xg = np.arange(len(gap_order))

    skf_g = df[df["CV_Scheme"] == "StratifiedKFold"].set_index("Model").loc[gap_order]
    sgkf_g = df[df["CV_Scheme"] == "StratifiedGroupKFold"].set_index("Model").loc[gap_order]

    bg1 = axes[1].bar(xg - w / 2, skf_g["Overfit_Gap"], w, color="#64748b", label="SKF Gap")
    gap_colors = ["#b91c1c" if m != "MLP" else "#b45309" for m in gap_order]
    bg2 = axes[1].bar(xg + w / 2, sgkf_g["Overfit_Gap"], w, color=gap_colors, label="SGKF Gap (Family Overfit)")

    for bar, val in zip(bg1, skf_g["Overfit_Gap"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.2f}",
                     ha="center", va="bottom", fontsize=6.5, color="#334155")
    for bar, val, m in zip(bg2, sgkf_g["Overfit_Gap"], gap_order):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.2f}",
                     ha="center", va="bottom", fontsize=6.5,
                     color="#b45309" if m == "MLP" else "#991b1b", fontweight="bold")

    axes[1].set_xticks(xg)
    axes[1].set_xticklabels(gap_labels)
    axes[1].set_ylabel("Overfit Gap (Train − Val Macro F1)")
    axes[1].set_ylim(0, 0.80)
    axes[1].set_title("(b) Taxonomic Overfitting Gap")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper left", frameon=True)

    plt.tight_layout()
    fig_path = fig_dir / "fig6_m3_model_comparison.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved figure to {fig_path}")


if __name__ == "__main__":
    main()
