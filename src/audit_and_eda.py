"""Dataset quality audit and IEEE-ready EDA visualizations for AVONET (M2)."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from data_utils import (
    MORPH_COLS,
    TARGET_COL,
    GROUP_COL,
    ID_COL,


)


def run_quality_audit(df: pd.DataFrame, meta: pd.DataFrame, tables_dir) -> pd.DataFrame:
    """Run data quality checks (duplicates, conflicts, zeros, outliers, inference, families)."""
    print("=" * 65)
    print("DATASET QUALITY AUDIT")
    print("=" * 65)

    # 1. Exact duplicate rows and duplicate species identifiers
    exact_dups = df.duplicated().sum()
    species_dups = df[ID_COL].duplicated().sum()

    # 2. Identical morphological feature vectors & conflicting target labels
    feat_dups = df.duplicated(subset=MORPH_COLS, keep=False).sum()
    conflict_groups = (
        df.groupby(MORPH_COLS)[TARGET_COL]
        .nunique()
        .loc[lambda s: s > 1]
    )

    print(f"Exact duplicate rows                : {exact_dups}")
    print(f"Duplicate species names ({ID_COL})   : {species_dups}")
    print(f"Rows sharing identical 11 features  : {feat_dups}")
    print(f"Conflicting-label feature duplicates: {len(conflict_groups)}")

    # 3. Negative or zero values (checking for invalid/placeholder codes)
    neg_counts = (df[MORPH_COLS] < 0).sum()
    zero_counts = (df[MORPH_COLS] == 0).sum()
    print(f"\nNegative morphological values (any) : {int(neg_counts.sum())}")
    zero_nonzero = zero_counts[zero_counts > 0]
    if len(zero_nonzero) > 0:
        print("Zero morphological values found:")
        for col, cnt in zero_nonzero.items():
            print(f"  - {col}: {cnt}")
    else:
        print("Zero morphological values (any)     : 0")

    # 4. Descriptive statistics, skewness, and IQR outlier percentages
    rows = []
    for col in MORPH_COLS:
        s = df[col]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        outliers = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()
        rows.append({
            "Feature": col,
            "Min": round(s.min(), 2),
            "Median": round(s.median(), 2),
            "Mean": round(s.mean(), 2),
            "Max": round(s.max(), 2),
            "Skewness": round(s.skew(), 2),
            "IQR_Outliers": int(outliers),
            "IQR_Outlier_Pct": round(100.0 * outliers / len(s), 2),
        })
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(tables_dir / "feature_summary.csv", index=False)

    print("\n--- Feature Summary (saved to results/tables/feature_summary.csv) ---")
    print(summary_df.to_string(index=False))

    # 5. Trait inference metadata (for Limitations section)
    if "Inference" in meta.columns:
        inf_counts = meta["Inference"].value_counts(dropna=False)
        inf_pct = 100.0 * (meta["Inference"] != "NO").mean()
        print("\n--- AVONET Inference Metadata ---")
        print(inf_counts.to_string())
        print(f"Species with inferred traits (Inference != 'NO'): {inf_pct:.2f}%")

    # 6. Family size distribution & Scavenger family concentration
    fam_sizes = df[GROUP_COL].value_counts()
    print("\n--- Taxonomic Family Distribution (Family1) ---")
    print(f"Total families             : {len(fam_sizes)}")
    print(f"Singleton families (n = 1) : {(fam_sizes == 1).sum()}")
    print(f"Median / Mean species/fam  : {fam_sizes.median():.1f} / {fam_sizes.mean():.1f}")
    print(f"Top 5 largest families     : {fam_sizes.head(5).to_dict()}")

    scav = df.loc[df[TARGET_COL] == "Scavenger", GROUP_COL].value_counts()
    print(f"\nScavenger (n={scav.sum()}) family breakdown: {scav.to_dict()}")

    # Save class distribution table
    cls_counts = df[TARGET_COL].value_counts()
    cls_df = pd.DataFrame({
        "Trophic_Niche": cls_counts.index,
        "Count": cls_counts.values,
        "Percentage": (100.0 * cls_counts.values / len(df)).round(2),
        "Unique_Families": [
            df.loc[df[TARGET_COL] == c, GROUP_COL].nunique() for c in cls_counts.index
        ],
    })
    cls_df.to_csv(tables_dir / "class_distribution.csv", index=False)
    print("\n--- Target Class & Family Coverage ---")
    print(cls_df.to_string(index=False))

    pd.DataFrame([dict(species=len(df), families=len(fam_sizes), duplicate_rows=exact_dups,
                       duplicate_names=species_dups, repeated_trait_rows=feat_dups,
                       conflicting_groups=len(conflict_groups), inferred=(meta["Inference"]=="YES").sum(),
                       missing=df.isna().sum().sum(), nonpositive=(df[MORPH_COLS]<=0).sum().sum())]
                 ).to_csv(tables_dir/"training_audit.csv", index=False)
    return summary_df


def configure_ieee_plot_style() -> None:
    """Apply clean, publication-grade typography suitable for IEEE 2-column PDFs."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def generate_eda_figures(df: pd.DataFrame, fig_dir) -> None:
    """Generate 4 purposeful, IEEE-ready EDA figures."""
    configure_ieee_plot_style()

    # Figure 1: Target Class Imbalance (Horizontal Bar Chart)
    counts = df[TARGET_COL].value_counts()
    pcts = 100.0 * counts / len(df)

    fig, ax = plt.subplots(figsize=(5.5, 3.4), constrained_layout=True)
    colors = ["#0f766e" if i == 0 else "#475569" for i in range(len(counts))]
    colors[-1] = "#b45309"  # Highlight rarest class (Scavenger)
    bars = ax.barh(counts.index[::-1], counts.values[::-1], color=colors[::-1], height=0.72)

    ax.set_xlabel("Number of Bird Species")
    ax.set_title(f"Training set (N = {len(df):,})")
    ax.set_xlim(0, counts.max() * 1.24)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    for bar, cnt, pct in zip(bars, counts.values[::-1], pcts.values[::-1]):
        ax.text(
            bar.get_width() + 70,
            bar.get_y() + bar.get_height() / 2,
            f"{cnt:,} ({pct:.1f}%)",
            va="center",
            fontsize=8,
        )
    fig.savefig(fig_dir / "fig1_class_distribution.png", dpi=300)
    plt.close(fig)

    # Figure 2: Right Skewness Before vs. After log1p Transformation
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.0), constrained_layout=True)
    pairs = [
        ("Mass", "Body Mass (g)"),
        ("Beak.Length_Culmen", "Beak Length – Culmen (mm)"),
    ]
    for row_idx, (col, label) in enumerate(pairs):
        raw_vals = df[col]
        log_vals = np.log1p(raw_vals)

        axes[row_idx, 0].hist(raw_vals, bins=45, color="#64748b", edgecolor="white", linewidth=0.4)
        axes[row_idx, 0].set_title(f"Raw {label} (skew = {raw_vals.skew():.2f})")
        axes[row_idx, 0].set_ylabel("Species Count")

        axes[row_idx, 1].hist(log_vals, bins=45, color="#0f766e", edgecolor="white", linewidth=0.4)
        axes[row_idx, 1].set_title(f"log1p({col}) (skew = {log_vals.skew():.2f})")

    fig.savefig(fig_dir / "fig2_log_transform.png", dpi=300)
    plt.close(fig)

    # Figure 3: Correlation Heatmap (on log1p-transformed morphological features)
    short_names = {
        "Beak.Length_Culmen": "Beak.Culmen",
        "Beak.Length_Nares": "Beak.Nares",
        "Beak.Width": "Beak.Width",
        "Beak.Depth": "Beak.Depth",
        "Tarsus.Length": "Tarsus",
        "Wing.Length": "Wing",
        "Kipps.Distance": "Kipps",
        "Secondary1": "Secondary1",
        "Hand-Wing.Index": "HWI",
        "Tail.Length": "Tail",
        "Mass": "Mass",
    }
    corr = np.log1p(df[MORPH_COLS]).rename(columns=short_names).corr()

    fig, ax = plt.subplots(figsize=(6.4, 5.2), constrained_layout=True)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        annot_kws={"size": 7.5},
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Pearson Correlation Matrix of log1p-Transformed Traits")
    fig.savefig(fig_dir / "fig3_correlation_heatmap.png", dpi=300)
    plt.close(fig)

    # Figure 4: Family Size Distribution & Beak Morphology Space
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), constrained_layout=True)

    # Panel A: Family sizes (motivates StratifiedGroupKFold)
    fam_sizes = df[GROUP_COL].value_counts()
    axes[0].hist(fam_sizes, bins=35, color="#334155", edgecolor="white", linewidth=0.4)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Species per Taxonomic Family")
    axes[0].set_ylabel("Number of Families (log scale)")
    axes[0].set_title(f"(a) Family sizes ({df[GROUP_COL].nunique()} families)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Beak Length vs. Depth across 4 distinct dietary niches
    focus_classes = ["Invertivore", "Granivore", "Nectarivore", "Vertivore"]
    palette = {
        "Invertivore": "#94a3b8",
        "Granivore": "#d97706",
        "Nectarivore": "#0f766e",
        "Vertivore": "#b91c1c",
    }
    sub = df[df[TARGET_COL].isin(focus_classes)]
    for cls in focus_classes:
        grp = sub[sub[TARGET_COL] == cls]
        axes[1].scatter(
            np.log1p(grp["Beak.Length_Culmen"]),
            np.log1p(grp["Beak.Depth"]),
            s=8,
            alpha=0.45 if cls == "Invertivore" else 0.65,
            color=palette[cls],
            label=cls,
            edgecolors="none",
        )
    axes[1].set_xlabel("log1p(Beak.Length_Culmen)")
    axes[1].set_ylabel("log1p(Beak.Depth)")
    axes[1].set_title("(b) Beak Geometry Across 4 Trophic Niches")
    axes[1].legend(frameon=True, markerscale=1.8, loc="upper left")
    axes[1].grid(linestyle="--", alpha=0.3)

    fig.savefig(fig_dir / "fig4_family_and_beak_space.png", dpi=300)
    plt.close(fig)

    print(f"\n[OK] Saved 4 IEEE-ready figures to {fig_dir}")


