import sys
from pathlib import Path
import json
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ML_SRC_PATH = PROJECT_ROOT / "ml" / "src"

# Add ML source folder BEFORE importing prediction modules
sys.path.insert(0, str(ML_SRC_PATH))

# Import ML prediction functions
from predict import predict_expiry_risk
from predict_forecast import predict_product_demand


# Dataset paths
INVENTORY_DATA_PATH = (
    PROJECT_ROOT
    / "ml"
    / "data"
    / "raw"
    / "inventory_batches - inventory_batches.csv"
)

PRODUCTS_DATA_PATH = (
    PROJECT_ROOT
    / "ml"
    / "data"
    / "raw"
    / "products - products.csv"
)

PERISHABLE_DATA_PATH = (
    PROJECT_ROOT
    / "ml"
    / "data"
    / "raw"
    / "perishable_inventory - perishable_inventory.csv"
)

DISCOUNT_DATA_PATH = (
    PROJECT_ROOT / "ml" / "data" / "raw"
    / "discount_scenarios_simulated - discount_scenarios_simulated.csv"
)

DEMAND_METRICS_PATH = PROJECT_ROOT / "artifacts" / "demand_forecast_metrics.json"

RISK_METRICS_PATH = PROJECT_ROOT / "ml" / "artifacts" / "expiry_risk_metrics.json"


app = FastAPI(
    title="WasteWise AI",
    description="AI-powered Perishable Inventory Management System",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {
        "message": "Welcome to WasteWise AI Backend!",
        "status": "Running successfully"
    }

@app.get("/health")
def health_check():
    return {"status": "healthy"}

class ExpiryRiskRequest(BaseModel):
    days_to_expiry: float
    quantity_remaining: float
    avg_daily_sales_7d: float
    expected_demand_before_expiry: float
    unit_price: float
    unit_cost: float
    discount_pct: float

@app.get("/api/inventory/batches")
def get_inventory_batches():
    try:
        if not INVENTORY_DATA_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail="Inventory CSV file not found"
            )

        df = pd.read_csv(INVENTORY_DATA_PATH)

        # Return the first 100 inventory batches
        batches = df.head(100).fillna("").to_dict(
            orient="records"
        )

        return {
            "success": True,
            "total_batches": len(df),
            "returned_batches": len(batches),
            "batches": batches
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

@app.post("/api/risk/predict")
def predict_risk(request: ExpiryRiskRequest):
    try:
        result = predict_expiry_risk(
            request.model_dump()
        )
        return {
            "success": True,
            "prediction": result[0]
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@app.get("/api/products")
def get_products():
    try:
        if not PRODUCTS_DATA_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail="Products CSV file not found"
            )

        df = pd.read_csv(PRODUCTS_DATA_PATH)

        products = df.fillna("").to_dict(
            orient="records"
        )

        return {
            "success": True,
            "total_products": len(products),
            "products": products
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
class DemandForecastRequest(BaseModel):
    product_id: int
    forecast_days: int = 7


@app.post("/api/forecast/run")
def run_demand_forecast(request: DemandForecastRequest):
    try:
        if request.forecast_days not in [7, 14, 30]:
            raise HTTPException(
                status_code=400,
                detail="Forecast period must be 7, 14, or 30 days."
            )

        result = predict_product_demand(
            request.product_id,
            request.forecast_days
        )

        return {
            "success": True,
            "prediction": result
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
    
@app.get("/api/reports/waste")
def get_waste_report():
    try:
        if not PERISHABLE_DATA_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail="Perishable inventory CSV file not found"
            )

        df = pd.read_csv(PERISHABLE_DATA_PATH)

        df["waste_units"] = pd.to_numeric(
            df["waste_units"],
            errors="coerce"
        ).fillna(0)

        total_waste = float(df["waste_units"].sum())

        product_waste = (
            df.groupby("product_id")["waste_units"]
            .sum()
            .reset_index()
            .sort_values("waste_units", ascending=False)
        )

        return {
            "success": True,
            "data_type": "simulated_historical_data",
            "total_waste_units": total_waste,
            "total_records": len(df),
            "product_waste": product_waste.to_dict(
                orient="records"
            )
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )



        return {
            "success": True,
            "data_type": "simulated_historical_data",
            "total_waste_units": total_waste,
            "total_records": len(df),
            "product_waste": product_waste.to_dict(
                orient="records"
            )
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

@app.get("/api/models/metrics")
def get_model_metrics():
    try:
        if not DEMAND_METRICS_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail="Demand forecast metrics file not found"
            )

        if not RISK_METRICS_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail="Expiry risk metrics file not found"
            )

        with open(DEMAND_METRICS_PATH, "r") as file:
            demand_metrics = json.load(file)

        with open(RISK_METRICS_PATH, "r") as file:
            risk_metrics = json.load(file)

        return {
            "success": True,
            "data_type": "historical_simulated_data",
            "demand_forecast": demand_metrics,
            "expiry_risk": risk_metrics
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

@app.get("/api/recommendations/discounts")
def get_discount_recommendations():
    try:
        if not DISCOUNT_DATA_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail="Discount scenarios CSV file not found"
            )

        df = pd.read_csv(DISCOUNT_DATA_PATH)

        recommendations = df.head(20).fillna("").to_dict(
            orient="records"
        )

        return {
            "success": True,
            "data_type": "simulated_discount_scenarios",
            "total_scenarios": len(df),
            "returned_scenarios": len(recommendations),
            "recommendations": recommendations
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

@app.get("/api/sales/history")
def get_sales_history():
    try:
        if not PERISHABLE_DATA_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail="Sales history data file not found"
            )

        df = pd.read_csv(PERISHABLE_DATA_PATH)

        sales_columns = [
            "product_id",
            "date",
            "category",
            "units_sold",
            "unit_price",
            "discount_pct"
        ]

        # The CSV uses units_sold as its sales quantity.
        missing_columns = [
            column for column in sales_columns
            if column not in df.columns
        ]

        if missing_columns:
            raise HTTPException(
                status_code=500,
                detail=f"Missing columns: {missing_columns}"
            )

        sales = (
            df[sales_columns]
            .sort_values("date", ascending=False)
            .head(100)
            .fillna("")
            .to_dict(orient="records")
        )

        return {
            "success": True,
            "data_type": "historical_simulated_sales",
            "total_records": len(df),
            "returned_records": len(sales),
            "sales": sales
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        ) 