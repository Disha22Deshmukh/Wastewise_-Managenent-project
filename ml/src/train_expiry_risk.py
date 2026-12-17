
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# Project folders
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = (
    PROJECT_ROOT
    / "ml"
    / "data"
    / "raw"
    / "inventory_batches - inventory_batches.csv"
)
ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"

TARGET = "expiry_risk_label"

FEATURES = [
    "days_to_expiry",
    "quantity_remaining",
    "avg_daily_sales_7d",
    "expected_demand_before_expiry",
    "unit_price",
    "unit_cost",
    "discount_pct",
]


def main():
    print("Loading inventory batch dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = FEATURES + [TARGET]
    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Convert required columns to numeric values
    for column in required_columns:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    # Remove rows without a valid target
    df = df.dropna(subset=[TARGET]).copy()

    # Keep only valid binary target labels
    df = df[df[TARGET].isin([0, 1])].copy()
    df[TARGET] = df[TARGET].astype(int)

    # Remove duplicate rows
    df = df.drop_duplicates()

    if len(df) < 20:
        raise ValueError(
            "Not enough valid records to train the model."
        )

    print(f"Valid records: {len(df)}")
    print("\nExpiry risk label distribution:")
    print(df[TARGET].value_counts())

    if df[TARGET].nunique() != 2:
        raise ValueError(
            "Training requires both risk classes: 0 and 1."
        )

    X = df[FEATURES]
    y = df[TARGET]

    # Stratified split preserves the class proportions
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # Fill missing values and scale numeric features
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        (
                            "imputer",
                            SimpleImputer(strategy="median"),
                        ),
                        ("scaler", StandardScaler()),
                    ]
                ),
                FEATURES,
            )
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    print("\nTraining expiry-risk model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("\nModel evaluation")
    print("----------------")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")

    if y_test.nunique() == 2:
        print(
            f"ROC-AUC: {roc_auc_score(y_test, probabilities):.4f}"
        )

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    # Save model and metadata
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = ARTIFACTS_DIR / "expiry_risk_model.joblib"
    metadata_path = ARTIFACTS_DIR / "expiry_risk_metrics.json"

    joblib.dump(model, model_path)

    metrics = {
        "model": "LogisticRegression",
        "target": TARGET,
        "features": FEATURES,
        "records_used": int(len(df)),
        "training_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "roc_auc": (
            float(roc_auc_score(y_test, probabilities))
            if y_test.nunique() == 2
            else None
        ),
        "classification_report": classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0,
        ),
    }

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nTraining completed.")
    print(f"Saved model: {model_path}")
    print(f"Saved metrics: {metadata_path}")


if __name__ == "__main__":
    main()
