
from pathlib import Path

import joblib
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "demand_forecast_model.joblib"
)

DATA_PATH = (
    PROJECT_ROOT
    / "ml"
    / "data"
    / "raw"
    / "perishable_inventory - perishable_inventory.csv"
)


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Forecast model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def predict_product_demand(product_id, forecast_days=7):
    if not isinstance(forecast_days, int) or forecast_days < 1:
        raise ValueError("forecast_days must be a positive integer.")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])

    product_data = df[
        df["product_id"].astype(str) == str(product_id)
    ].sort_values("date").copy()

    if len(product_data) < 8:
        raise ValueError(
            "Not enough historical sales data for this product."
        )

    model = load_model()

    # Use the last observed sales history.
    sales_history = product_data["units_sold"].astype(float).tolist()
    last_date = product_data["date"].max()

    results = []

    for day in range(1, forecast_days + 1):
        forecast_date = last_date + pd.Timedelta(days=day)

        day_of_week = forecast_date.dayofweek

        features = pd.DataFrame([{
            "product_id": product_id,
            "day_of_week": day_of_week,
            "day_of_month": forecast_date.day,
            "month": forecast_date.month,
            "is_weekend": int(day_of_week >= 5),
            "sales_lag_1": sales_history[-1],
            "sales_lag_7": sales_history[-7],
            "sales_avg_7d": sum(sales_history[-7:]) / 7,
        }])

        predicted_sales = max(
            0,
            float(model.predict(features)[0])
        )

        results.append({
            "date": forecast_date.strftime("%Y-%m-%d"),
            "predicted_units": round(predicted_sales, 2)
        })

        # Feed prediction into history for the next forecast day.
        sales_history.append(predicted_sales)

    return {
        "product_id": product_id,
        "forecast_days": forecast_days,
        "forecast": results,
        "total_predicted_units": round(
            sum(item["predicted_units"] for item in results), 2
        )
    }
