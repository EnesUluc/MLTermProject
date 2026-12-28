"""Data fetching, cleaning, and schema definition for the AVONET M2 pipeline."""

from pathlib import Path
import urllib.request
import zipfile
import pandas as pd

# --- Fixed Schema (Imports all files M2/M3/M4) ---
RANDOM_STATE = 42

AVONET_FIGSHARE_URL = "https://ndownloader.figshare.com/files/38429873"
ZIP_INTERNAL_PATH = "ELEData/TraitData/AVONET1_BirdLife.csv"

BEAK_COLS = [
    "Beak.Length_Culmen",
    "Beak.Length_Nares",
    "Beak.Width",
    "Beak.Depth",
]

BODY_COLS = [
    "Tarsus.Length",
    "Wing.Length",
    "Kipps.Distance",
    "Secondary1",
    "Hand-Wing.Index",
    "Tail.Length",
    "Mass",
]

MORPH_COLS = BEAK_COLS + BODY_COLS  # 11 continuous morphological features (X)
TARGET_COL = "Trophic.Niche"        # Multi-class target variable (y)
GROUP_COL = "Family1"               # Grouping variable for StratifiedGroupKFold
ID_COL = "Species1"                 # Species identifier (for error analysis only)
AUDIT_META_COLS = ["Inference", "Total.individuals"]  # For EDA/limitations only


def get_project_root() -> Path:
    """Returns the project root directory (parent of src/) in a platform-independent way."""
    return Path(__file__).resolve().parent.parent


def fetch_avonet_data(data_dir: Path | None = None) -> Path:
    """Download AVONET1_BirdLife.csv from Figshare if not already present locally."""
    if data_dir is None:
        data_dir = get_project_root() / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    csv_path = data_dir / "AVONET1_BirdLife.csv"
    if csv_path.exists():
        return csv_path

    zip_path = data_dir / "ELEData.zip"
    print(f"[INFO] Downloading AVONET archive from Figshare to {zip_path}...")
    urllib.request.urlretrieve(AVONET_FIGSHARE_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open(ZIP_INTERNAL_PATH) as src, open(csv_path, "wb") as dst:
            dst.write(src.read())

    zip_path.unlink()
    print(f"[OK] Extracted {csv_path.name} to {data_dir}")
    return csv_path


def load_raw_avonet() -> pd.DataFrame:
    """Load the raw AVONET1_BirdLife.csv table (all 37 columns)."""
    csv_path = fetch_avonet_data()
    from hashlib import sha256
    expected = "04d61b64277da09fa4be7663d14c3ea81cf11d54d0987f412b4cc1b887e3abe3"
    if sha256(csv_path.read_bytes()).hexdigest() != expected:
        raise ValueError("Use the original Group 7 CSV without re-saving it.")
    return pd.read_csv(csv_path)


def load_clean_avonet() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return the cleaned modeling table and separate audit metadata.

    Returns:
        df_model: Columns [ID_COL, GROUP_COL, TARGET_COL] + MORPH_COLS
                  with rows missing TARGET_COL removed.
        df_meta: Audit-only  metadata columns for the same rows
                 (never passed into ML models).
    """
    raw_df = load_raw_avonet()

    # Drop rows with missing target labels (Trophic.Niche)
    valid_mask = raw_df[TARGET_COL].notna()
    clean_df = raw_df.loc[valid_mask].reset_index(drop=True)

    keep_cols = [ID_COL, GROUP_COL, TARGET_COL] + MORPH_COLS
    df_model = clean_df[keep_cols].copy()
    df_meta = clean_df[[ID_COL] + AUDIT_META_COLS].copy()

    # Integrity check: zero missing values allowed in modeling columns
    assert df_model.isna().sum().sum() == 0, "Unexpected NaN values in df_model!"
    return df_model, df_meta


if __name__ == "__main__":
    raw = load_raw_avonet()
    model_df, meta_df = load_clean_avonet()
    dropped_cols = sorted(set(raw.columns) - set(model_df.columns))

    print(f"Raw shape         : {raw.shape}")
    print(f"Clean model shape : {model_df.shape}")
    print(f"Dropped rows      : {len(raw) - len(model_df)} (missing {TARGET_COL})")
    print(f"Unique families   : {model_df[GROUP_COL].nunique()}")
    print(f"Unique classes    : {model_df[TARGET_COL].nunique()}")
    print(f"Dropped columns ({len(dropped_cols)}): {dropped_cols}")