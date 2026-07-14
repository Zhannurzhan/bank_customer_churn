from typing import List, Tuple

import pandas as pd


REQUIRED_COLUMNS = [
    "RowNumber",
    "CustomerId",
    "Surname",
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Exited",
    "Complain",
    "Satisfaction Score",
    "Card Type",
    "Point Earned",
]

CATEGORY_RULES = {
    "Geography": {"France", "Germany", "Spain"},
    "Gender": {"Female", "Male"},
    "Card Type": {"DIAMOND", "GOLD", "PLATINUM", "SILVER"},
}

BINARY_COLUMNS = ["HasCrCard", "IsActiveMember", "Exited", "Complain"]

RANGE_RULES = {
    "CreditScore": (300, 900),
    "Age": (18, 100),
    "Tenure": (0, 10),
    "Balance": (0, None),
    "NumOfProducts": (1, 4),
    "EstimatedSalary": (0, None),
    "Satisfaction Score": (1, 5),
    "Point Earned": (0, 1000),
}


def _add_failure(failures: List[str], check_name: str, detail: str) -> None:
    failures.append(f"{check_name}: {detail}")


def _check_required_columns(df: pd.DataFrame, failures: List[str]) -> None:
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        _add_failure(failures, "missing_columns", ", ".join(missing))


def _check_not_null(df: pd.DataFrame, failures: List[str]) -> None:
    for col in REQUIRED_COLUMNS:
        if col in df.columns and df[col].isna().any():
            missing_count = int(df[col].isna().sum())
            _add_failure(failures, "null_values", f"{col} has {missing_count} null values")


def _check_categories(df: pd.DataFrame, failures: List[str]) -> None:
    for col, allowed_values in CATEGORY_RULES.items():
        if col not in df.columns:
            continue

        values = set(df[col].dropna().astype(str).str.strip())
        invalid_values = sorted(values - allowed_values)
        if invalid_values:
            _add_failure(
                failures,
                "invalid_categories",
                f"{col} has invalid values: {invalid_values}",
            )


def _check_binary_columns(df: pd.DataFrame, failures: List[str]) -> None:
    for col in BINARY_COLUMNS:
        if col not in df.columns:
            continue

        values = set(pd.to_numeric(df[col], errors="coerce").dropna().astype(int))
        invalid_values = sorted(values - {0, 1})
        if invalid_values:
            _add_failure(
                failures,
                "invalid_binary_values",
                f"{col} has invalid values: {invalid_values}",
            )


def _check_numeric_ranges(df: pd.DataFrame, failures: List[str]) -> None:
    for col, (min_value, max_value) in RANGE_RULES.items():
        if col not in df.columns:
            continue

        values = pd.to_numeric(df[col], errors="coerce")
        if values.isna().any():
            bad_count = int(values.isna().sum())
            _add_failure(failures, "non_numeric_values", f"{col} has {bad_count} non-numeric values")
            continue

        if min_value is not None and (values < min_value).any():
            _add_failure(failures, "below_minimum", f"{col} has values below {min_value}")

        if max_value is not None and (values > max_value).any():
            _add_failure(failures, "above_maximum", f"{col} has values above {max_value}")


def _check_identifier_quality(df: pd.DataFrame, failures: List[str]) -> None:
    if "CustomerId" in df.columns and df["CustomerId"].duplicated().any():
        duplicate_count = int(df["CustomerId"].duplicated().sum())
        _add_failure(
            failures,
            "duplicate_customer_ids",
            f"CustomerId has {duplicate_count} duplicate values",
        )


def validate_bank_data(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Validate the raw bank churn dataset before preprocessing and training.

    Args:
        df: Raw bank churn dataframe loaded from Customer-Churn-Records.csv.

    Returns:
        A tuple of (is_valid, failed_checks). is_valid is True when all checks pass.
    """
    print("Starting bank churn data validation...")

    df = df.copy()
    df.columns = df.columns.str.strip()

    failures: List[str] = []
    _check_required_columns(df, failures)
    _check_not_null(df, failures)
    _check_categories(df, failures)
    _check_binary_columns(df, failures)
    _check_numeric_ranges(df, failures)
    _check_identifier_quality(df, failures)

    if failures:
        print(f"Data validation FAILED: {len(failures)} checks failed")
        for failure in failures:
            print(f" - {failure}")
        return False, failures

    print("Data validation PASSED")
    return True, []


def validate_telco_data(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Backward-compatible wrapper for older pipeline code.

    The bank project was copied from the Telco project, so some scripts may still
    import validate_telco_data. Keep the old function name working while routing
    to the correct bank validation rules.
    """
    return validate_bank_data(df)
