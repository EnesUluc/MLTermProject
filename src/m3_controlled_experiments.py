import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate

from data_utils import (
    RANDOM_STATE,
    BEAK_COLS,
    BODY_COLS,
    MORPH_COLS,
    TARGET_COL,
    GROUP_COL,
    get_project_root,
    load_clean_avonet,
)
from split_and_baseline import create_family_holdout_split, get_scoring_dict
from features_and_pipelines import PRUNED_COLS, build_pipeline


def evaluate_experiment(name, group, X, y, groups, cv_name, cv, add_ratios, use_scaling):
    model = LogisticRegression(solver="newton-cholesky", max_iter=1000, random_state=RANDOM_STATE)
    pipe = build_pipeline(model, add_ratios=add_ratios, use_scaling=use_scaling)
    scoring = get_scoring_dict()

    scores = cross_validate(
        pipe,
        X,
        y,
        cv=cv,
        groups=groups if cv_name == "StratifiedGroupKFold" else None,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1, error_score="raise",
    )

    return {
        "Experiment_Group": group,
        "Experiment_Name": name,
        "CV_Scheme": cv_name,
        "N_Classes": y.nunique(),
        "N_Features_In": X.shape[1],
        "Add_Ratios": add_ratios,
        "Use_Scaling": use_scaling,
        "Macro_F1_Mean": round(scores["test_macro_f1"].mean(), 4),
        "Macro_F1_Std": round(scores["test_macro_f1"].std(), 4),
        "Train_Macro_F1_Mean": round(scores["train_macro_f1"].mean(), 4),
        "Overfit_Gap": round(scores["train_macro_f1"].mean() - scores["test_macro_f1"].mean(), 4),
        "Weighted_F1_Mean": round(scores["test_weighted_f1"].mean(), 4),
        "Weighted_F1_Std": round(scores["test_weighted_f1"].std(), 4),
        "Macro_Prec_Mean": round(scores["test_macro_prec"].mean(), 4),
        "Macro_Rec_Mean": round(scores["test_macro_rec"].mean(), 4),
        "Accuracy_Mean": round(scores["test_accuracy"].mean(), 4),
        "Accuracy_Std": round(scores["test_accuracy"].std(), 4),
    }


def main():
    root = get_project_root()
    tables_dir = root / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    df_model, _ = load_clean_avonet()
    train_df, _ = create_family_holdout_split(df_model)

    y_full = train_df[TARGET_COL]
    groups_full = train_df[GROUP_COL]

    cv_schemes = [
        ("StratifiedKFold", StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)),
        ("StratifiedGroupKFold", StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)),
    ]

    results = []

    ablation_configs = [
        ("Beak-Only (4)", BEAK_COLS, False),
        ("Body-Only (7)", BODY_COLS, False),
        ("All-Morph (11)", MORPH_COLS, False),
        ("All-Morph + Ratios (14)", MORPH_COLS, True),
    ]
    for exp_name, cols, add_ratios in ablation_configs:
        for cv_name, cv in cv_schemes:
            results.append(
                evaluate_experiment(
                    exp_name, "1_Feature_Ablation", train_df[cols], y_full, groups_full,
                    cv_name, cv, add_ratios=add_ratios, use_scaling=True
                )
            )

    rep_configs = [
        ("Raw (11)", MORPH_COLS, False),
        ("log1p + StandardScaler (11)", MORPH_COLS, True),
        ("Pruned Wings (9, Scaled)", PRUNED_COLS, True),
    ]
    for exp_name, cols, use_scaling in rep_configs:
        for cv_name, cv in cv_schemes:
            results.append(
                evaluate_experiment(
                    exp_name, "2_Representation_and_Pruning", train_df[cols], y_full, groups_full,
                    cv_name, cv, add_ratios=False, use_scaling=use_scaling
                )
            )

    no_scav_df = train_df[train_df[TARGET_COL] != "Scavenger"].reset_index(drop=True)
    for cv_name, cv in cv_schemes:
        results.append(
            evaluate_experiment(
                "All-Morph + Ratios (14) - 9 Classes", "3_Sensitivity_9_Classes",
                no_scav_df[MORPH_COLS], no_scav_df[TARGET_COL], no_scav_df[GROUP_COL],
                cv_name, cv, add_ratios=True, use_scaling=True
            )
        )

    out_path = tables_dir / "m3_controlled_experiments.csv"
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
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.8,
        "figure.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)
    colors = {"StratifiedKFold": "#4a5568", "StratifiedGroupKFold": "#0f766e"}

    ablation_order = [
        "Beak-Only (4)",
        "Body-Only (7)",
        "All-Morph (11)",
        "All-Morph + Ratios (14)",
    ]
    ablation_labels = ["Beak\n(4)", "Body\n(7)", "All\n(11)", "All + Ratios\n(14)"]
    x_a = np.arange(len(ablation_order))
    w = 0.36

    for idx, (cv_name, label) in enumerate([
        ("StratifiedKFold", "StratifiedKFold (5-fold)"),
        ("StratifiedGroupKFold", "StratifiedGroupKFold (Family1)"),
    ]):
        sub = df[(df["Experiment_Group"] == "1_Feature_Ablation") & (df["CV_Scheme"] == cv_name)]
        sub = sub.set_index("Experiment_Name").loc[ablation_order]
        offset = -w / 2 if idx == 0 else w / 2
        bars = axes[0].bar(
            x_a + offset, sub["Macro_F1_Mean"], w,
            yerr=sub["Macro_F1_Std"], capsize=3,
            color=colors[cv_name], label=label
        )
        for bar, val, std in zip(bars, sub["Macro_F1_Mean"], sub["Macro_F1_Std"]):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2, val + std + 0.015, f"{val:.3f}",
                ha="center", va="bottom", fontsize=6.5,
                color=colors[cv_name], fontweight="bold" if idx == 1 else "normal"
            )

    axes[0].set_xticks(x_a)
    axes[0].set_xticklabels(ablation_labels)
    axes[0].set_ylabel("Macro F1 Score")
    axes[0].set_ylim(0, 0.72)
    axes[0].set_title("(a) Feature Ablation (LogReg)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper left", frameon=True)

    rep_order = [
        "Raw (11)",
        "Pruned Wings (9, Scaled)",
        "log1p + StandardScaler (11)",
        "All-Morph + Ratios (14) - 9 Classes",
    ]
    rep_labels = ["Raw\n(11)", "Pruned\nWings (9)", "Scaled\nAll (11)", "9-Class\n(No Scav.)"]
    x_b = np.arange(len(rep_order))

    for idx, cv_name in enumerate(["StratifiedKFold", "StratifiedGroupKFold"]):
        sub = df[df["CV_Scheme"] == cv_name].set_index("Experiment_Name").loc[rep_order]
        offset = -w / 2 if idx == 0 else w / 2
        bars = axes[1].bar(
            x_b + offset, sub["Macro_F1_Mean"], w,
            yerr=sub["Macro_F1_Std"], capsize=3,
            color=colors[cv_name]
        )
        for bar, val, std in zip(bars, sub["Macro_F1_Mean"], sub["Macro_F1_Std"]):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2, val + std + 0.015, f"{val:.3f}",
                ha="center", va="bottom", fontsize=6.5,
                color=colors[cv_name], fontweight="bold" if idx == 1 else "normal"
            )

    axes[1].set_xticks(x_b)
    axes[1].set_xticklabels(rep_labels)
    axes[1].set_title("(b) Representation, Pruning & Sensitivity")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig_path = fig_dir / "fig5_m3_controlled_experiments.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved figure to {fig_path}")


if __name__ == "__main__":
    main()