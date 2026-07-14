import os
import sys
from pathlib import Path

import pandas as pd


# Make src importable when this script is run from the project root or scripts/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

RAW = PROJECT_ROOT / "data" / "raw" / "Customer-Churn-Records.csv"
OUT = PROJECT_ROOT / "data" / "processed" / "bank_churn_processed.csv"
TARGET_COL = "Exited"

DROP_COLS = [
    "RowNumber",
    "CustomerId",
    "Surname",
    "Complain",
    "Satisfaction Score",
]

FEATURE_COLS = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Point Earned",
    "Card Type_GOLD",
    "Card Type_PLATINUM",
    "Card Type_SILVER",
    "Geography_Germany",
    "Geography_Spain",
]


def prepare_processed_data(
    raw_path: os.PathLike = RAW,
    out_path: os.PathLike = OUT,
) -> pd.DataFrame:
    """Prepare the bank churn CSV for model training.

    Args:
        raw_path: Path to the raw Customer-Churn-Records.csv file.
        out_path: Path where the processed CSV should be saved.

    Returns:
        The processed dataframe with encoded features and the Exited target.
    """
    df = pd.read_csv(raw_path)
    df.columns = df.columns.str.strip()

    df = df.drop(columns=[col for col in DROP_COLS if col in df.columns])

    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in raw data")

    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    assert df[TARGET_COL].isna().sum() == 0, "Exited has NaNs after preprocessing"
    assert set(df[TARGET_COL].unique()) <= {0, 1}, "Exited must contain only 0 and 1"

    if "Gender" in df.columns:
        df["Gender"] = (
            df["Gender"]
            .astype(str)
            .str.strip()
            .map({"Female": 0, "Male": 1})
        )

    numeric_cols = [
        "CreditScore",
        "Gender",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
        "Point Earned",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df = pd.get_dummies(df, columns=["Card Type", "Geography"], drop_first=True)

    for col in df.select_dtypes(include=["bool"]).columns:
        df[col] = df[col].astype(int)

    expected_cols = FEATURE_COLS + [TARGET_COL]
    df = df.reindex(columns=expected_cols, fill_value=0)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"Processed dataset saved to {out_path} | Shape: {df.shape}")
    return df


if __name__ == "__main__":
    prepare_processed_data()
