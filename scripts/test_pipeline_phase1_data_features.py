# test_pipeline_phase1.py
import os
import sys


# Make sure Python can find your src package.
sys.path.append(os.path.abspath("src"))

from data.load_data import load_data
from data.preprocess import preprocess_data
from features.build_features import build_features


# === CONFIG ===
DATA_PATH = "data/raw/Customer-Churn-Records.csv"
TARGET_COL = "Exited"
DROP_COLS = [
    "RowNumber",
    "Surname",
    "Complain",
    "Satisfaction Score",
]


def main():
    print("=== Testing Phase 1: Load -> Preprocess -> Build Features ===")

    # 1. Load Data
    print("\n[1] Loading data...")
    df = load_data(DATA_PATH)
    print(f"Data loaded. Shape: {df.shape}")
    print(df.head(3))

    # 2. Preprocess
    print("\n[2] Preprocessing data...")
    df_clean = preprocess_data(df, target_col=TARGET_COL)
    df_clean = df_clean.drop(columns=[col for col in DROP_COLS if col in df_clean.columns])
    print(f"Data after preprocessing. Shape: {df_clean.shape}")
    print(df_clean.head(3))

    assert TARGET_COL in df_clean.columns, f"{TARGET_COL} missing after preprocessing"
    assert df_clean[TARGET_COL].isna().sum() == 0, f"{TARGET_COL} has NaNs after preprocessing"
    assert set(df_clean[TARGET_COL].unique()) <= {0, 1}, f"{TARGET_COL} must contain only 0 and 1"

    # 3. Build Features
    print("\n[3] Building features...")
    df_features = build_features(df_clean, target_col=TARGET_COL)
    print(f"Data after feature engineering. Shape: {df_features.shape}")
    print(df_features.head(3))

    assert TARGET_COL in df_features.columns, f"{TARGET_COL} missing after feature engineering"
    assert df_features.drop(columns=[TARGET_COL]).select_dtypes(include=["object"]).empty, (
        "Feature dataframe still contains object columns"
    )

    print("\nPhase 1 pipeline completed successfully!")


if __name__ == "__main__":
    main()
