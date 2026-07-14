"""Inference helpers for the bank churn model."""

from pathlib import Path

import numpy as np
import xgboost as xgb


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR_CANDIDATES = [
    Path("/app/model"),
    PROJECT_ROOT / "src" / "serving" / "model",
    PROJECT_ROOT
    / "notebooks"
    / "mlruns"
    / "1"
    / "models"
    / "m-3b58f68a0f1246ca83e3389641479663"
    / "artifacts",
    PROJECT_ROOT
    / "mlruns"
    / "2"
    / "models"
    / "m-0e414511860548dca897f41648096628"
    / "artifacts",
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
    "Geography_Germany",
    "Geography_Spain",
    "Card Type_GOLD",
    "Card Type_PLATINUM",
    "Card Type_SILVER",
]

GENDER_MAP = {"Female": 0, "Male": 1}


def _load_model() -> xgb.Booster:
    for model_dir in MODEL_DIR_CANDIDATES:
        model_path = model_dir / "model.ubj"
        if model_path.exists():
            model = xgb.Booster()
            model.load_model(model_path)
            return model

    searched = ", ".join(str(path) for path in MODEL_DIR_CANDIDATES)
    raise FileNotFoundError(f"No XGBoost model.ubj found. Searched: {searched}")


model = _load_model()


def _number(value, default=0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _serve_transform(input_dict: dict) -> list[float]:
    """Transform raw bank customer data into ordered model features."""
    gender = str(input_dict.get("Gender", "")).strip()
    geography = str(input_dict.get("Geography", "")).strip()
    card_type = str(input_dict.get("Card Type", "")).strip()

    features = {
        "CreditScore": _number(input_dict.get("CreditScore")),
        "Gender": GENDER_MAP.get(gender, 0),
        "Age": _number(input_dict.get("Age")),
        "Tenure": _number(input_dict.get("Tenure")),
        "Balance": _number(input_dict.get("Balance")),
        "NumOfProducts": _number(input_dict.get("NumOfProducts")),
        "HasCrCard": _number(input_dict.get("HasCrCard")),
        "IsActiveMember": _number(input_dict.get("IsActiveMember")),
        "EstimatedSalary": _number(input_dict.get("EstimatedSalary")),
        "Point Earned": _number(input_dict.get("Point Earned")),
        "Geography_Germany": 1.0 if geography == "Germany" else 0.0,
        "Geography_Spain": 1.0 if geography == "Spain" else 0.0,
        "Card Type_GOLD": 1.0 if card_type == "GOLD" else 0.0,
        "Card Type_PLATINUM": 1.0 if card_type == "PLATINUM" else 0.0,
        "Card Type_SILVER": 1.0 if card_type == "SILVER" else 0.0,
    }

    return [features[col] for col in FEATURE_COLS]


def predict(input_dict: dict) -> str:
    """Predict whether a bank customer is likely to exit."""
    row = np.array([_serve_transform(input_dict)], dtype=float)
    dmatrix = xgb.DMatrix(row, feature_names=FEATURE_COLS)

    try:
        probability = float(model.predict(dmatrix)[0])
    except Exception as exc:
        raise RuntimeError(f"Model prediction failed: {exc}") from exc

    return "Likely to exit" if probability >= 0.5 else "Not likely to exit"
