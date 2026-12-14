
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# Locate the project and saved model
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "artifacts" / "best_model.joblib"

# Load the selected model once when the API starts
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}. "
        "Run python -m src.select_best first."
    )

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="House Price Prediction API",
    description="Predicts house price per unit area using the best MLflow model.",
    version="1.0.0"
)


class HouseFeatures(BaseModel):
    transaction_date: float = Field(..., description="Transaction date")
    house_age: float = Field(..., ge=0, description="Age of the house in years")
    distance_to_mrt: float = Field(..., ge=0, description="Distance to nearest MRT station")
    convenience_stores: int = Field(..., ge=0, description="Number of nearby convenience stores")
    latitude: float = Field(..., description="Property latitude")
    longitude: float = Field(..., description="Property longitude")


@app.get("/")
def home():
    return {
        "message": "House Price Prediction API is running.",
        "model": "Selected Random Forest - Experiment 3"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/predict")
def predict(features: HouseFeatures):

    try:
        # Match the exact feature names and order used during training
        input_data = pd.DataFrame([{
            "X1 transaction date": features.transaction_date,
            "X2 house age": features.house_age,
            "X3 distance to the nearest MRT station": features.distance_to_mrt,
            "X4 number of convenience stores": features.convenience_stores,
            "X5 latitude": features.latitude,
            "X6 longitude": features.longitude
        }])

        prediction = model.predict(input_data)

        return {
            "predicted_price_per_unit_area": round(float(prediction[0]), 2),
            "unit": "dataset price units per square metre"
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
