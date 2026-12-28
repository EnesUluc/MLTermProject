"""Single entry-point script to reproduce all Milestone M2 audits, figures, and baselines."""

from data_utils import get_project_root, load_clean_avonet
from audit_and_eda import run_quality_audit, generate_eda_figures
from split_and_baseline import run_split_and_baseline


def main() -> None:
    root = get_project_root()
    fig_dir = root / "results" / "figures"
    tables_dir = root / "results" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    print("[STEP 1/3] Loading and cleaning AVONET1_BirdLife.csv...")
    df_model, df_meta = load_clean_avonet()

    print("[STEP 2/3] Running dataset quality audit and generating 4 EDA figures...")
    from split_and_baseline import create_family_holdout_split
    train, _ = create_family_holdout_split(df_model)
    meta = df_meta.set_index("Species1").loc[train["Species1"]].reset_index()
    run_quality_audit(train, meta, tables_dir)
    generate_eda_figures(train, fig_dir)

    print("[STEP 3/3] Running family-grouped holdout split and M2 baseline CV...")
    run_split_and_baseline()

    print("\n[DONE] All M2 tables and figures have been reproduced successfully.")


if __name__ == "__main__":
    main()