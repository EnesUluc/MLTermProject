import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from features_and_pipelines import NicheMLP as MLPClassifier
from sklearn.metrics import confusion_matrix, classification_report, f1_score

from data_utils import (
    RANDOM_STATE,
    MORPH_COLS,
    TARGET_COL,
    GROUP_COL,
    get_project_root,
    load_clean_avonet,
)
from split_and_baseline import create_family_holdout_split
from features_and_pipelines import build_pipeline

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "figure.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

root = get_project_root()
fig_dir = root / "results" / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)

df_model, _ = load_clean_avonet()
train_df, _ = create_family_holdout_split(df_model)

X = train_df[MORPH_COLS]
y = train_df[TARGET_COL]
groups = train_df[GROUP_COL]

clf = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    alpha=0.01,
    max_iter=500,
    early_stopping=True,
    random_state=RANDOM_STATE
)
pipe = build_pipeline(clf, add_ratios=True, use_scaling=True)

print("[INFO] Computing 5-fold cross-validated predictions via StratifiedGroupKFold...")
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
y_pred = cross_val_predict(pipe, X, y, cv=sgkf, groups=groups, n_jobs=-1)

classes = sorted(y.unique())
cm = confusion_matrix(y, y_pred, labels=classes)
tables = fig_dir.parent / "tables"
tables.mkdir(exist_ok=True, parents=True)
pd.DataFrame(cm, index=classes, columns=classes).to_csv(tables/"oof_confusion.csv")
folds = []
for fold, (fit, val) in enumerate(sgkf.split(X, y, groups)):
    if set(groups.iloc[fit]) & set(groups.iloc[val]):
        raise ValueError("Family overlap in grouped CV")
    actual, predicted = y.iloc[val], y_pred[val]
    folds.append(dict(fold=fold, species=len(val), families=groups.iloc[val].nunique(),
                      observed_classes=actual.nunique(), scored_classes=len(set(actual)|set(predicted)),
                      macro_f1=f1_score(actual, predicted, average="macro", zero_division=0),
                      weighted_f1=f1_score(actual, predicted, average="weighted", zero_division=0),
                      accuracy=(actual==predicted).mean()))
pd.DataFrame(folds).to_csv(tables/"mlp_grouped_folds.csv", index=False)
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

report = classification_report(y, y_pred, output_dict=True)
class_f1s = {c: report[c]['f1-score'] for c in classes}
class_counts = {c: int(report[c]['support']) for c in classes}
pd.DataFrame({k:v for k,v in report.items() if isinstance(v, dict)}).T.to_csv(fig_dir.parent / "tables" / "mlp_oof.csv")

fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), constrained_layout=True)

im = axes[0].imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
axes[0].set_xticks(np.arange(len(classes)))
axes[0].set_yticks(np.arange(len(classes)))
axes[0].set_xticklabels(classes, rotation=45, ha="right", fontsize=6.8)
axes[0].set_yticklabels(classes, fontsize=6.8)
axes[0].set_xlabel("Predicted Niche")
axes[0].set_ylabel("True Niche")
axes[0].set_title("(a) MLP Confusion Matrix (Normalized, SGKF)")

for i in range(len(classes)):
    for j in range(len(classes)):
        val = cm_norm[i, j]
        if val > 0.005:
            text_color = "white" if val > 0.5 else "black"
            axes[0].text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=5.5)

cbar = fig.colorbar(im, ax=axes[0], shrink=0.75, pad=0.02)
cbar.ax.tick_params(labelsize=6.5)

sorted_classes = sorted(classes, key=lambda c: class_f1s[c], reverse=True)
f1_vals = [class_f1s[c] for c in sorted_classes]

x = np.arange(len(sorted_classes))
color_palette = ["#0f766e" if f > 0.35 else "#b45309" if c == "Scavenger" else "#475569" for f, c in zip(f1_vals, sorted_classes)]

bars = axes[1].barh(x, f1_vals, color=color_palette, height=0.68)
axes[1].set_yticks(x)
axes[1].set_yticklabels([f"{c} (n={class_counts[c]})" for c in sorted_classes], fontsize=6.8)
axes[1].set_xlabel("Class-Specific F1-Score")
axes[1].set_xlim(0, 1.0)
axes[1].grid(axis="x", linestyle="--", alpha=0.35)
axes[1].set_title("(b) Per-Class F1-Score vs. Support (SGKF)")
axes[1].invert_yaxis()

for bar, f1 in zip(bars, f1_vals):
    axes[1].text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2, f"{f1:.2f}",
                 va="center", ha="left", fontsize=6.5, fontweight="bold" if f1 > 0.4 else "normal")

pooled_f1 = np.mean(f1_vals)
axes[1].axvline(pooled_f1, color="#b91c1c", linestyle=":", lw=1.2, label=f"Pooled F1 ({pooled_f1:.3f})")
axes[1].legend(frameon=True, loc="lower right", fontsize=7)

out_path = fig_dir / "fig7_mlp_class_error_analysis.png"
fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
plt.close(fig)

print(f"[OK] Saved error analysis plot to {out_path}")