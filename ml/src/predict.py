
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "ml"
    / "artifacts"
    / "expiry_risk_model.joblib"
)

FEATURES = [
    "days_to_expiry",
    "quantity_remaining",
    "avg_daily_sales_7d",
    "expected_demand_before_expiry",
    "unit_price",
    "unit_cost",
    "discount_pct",
]


def load_model():
    """Load the trained expiry-risk model."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Expiry-risk model not found. Train the model first."
        )

    return joblib.load(MODEL_PATH)


def predict_expiry_risk(batch_data):
    """
    Predict expiry risk for one or more inventory batches.

    batch_data must contain all required model features.
    """
    if isinstance(batch_data, dict):
        data = pd.DataFrame([batch_data])
    else:
        data = pd.DataFrame(batch_data)

    missing = [
        feature for feature in FEATURES
        if feature not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required features: {missing}"
        )

    for feature in FEATURES:
        data[feature] = pd.to_numeric(
            data[feature], errors="coerce"
        )

    if data[FEATURES].isna().all(axis=1).any():
        raise ValueError(
            "At least one batch has no valid feature values."
        )

    model = load_model()

    predictions = model.predict(data[FEATURES])
    probabilities = model.predict_proba(
        data[FEATURES]
    )[:, 1]

    results = []

    for prediction, probability in zip(
        predictions, probabilities
    ):
        results.append({
            "expiry_risk": int(prediction),
            "risk_probability": round(
                float(probability), 4
            ),
            "risk_level": (
                "High" if prediction == 1 else "Low"
            ),
        })

    return results


if __name__ == "__main__":
    # Example inventory batch for testing
    sample_batch = {
        "days_to_expiry": 2,
        "quantity_remaining": 80,
        "avg_daily_sales_7d": 15,
        "expected_demand_before_expiry": 30,
        "unit_price": 45,
        "unit_cost": 28,
        "discount_pct": 5,
    }

    result = predict_expiry_risk(sample_batch)

    print("Sample batch prediction:")
    print(result)
