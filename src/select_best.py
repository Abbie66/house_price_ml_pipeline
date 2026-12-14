
from pathlib import Path
import json

import mlflow
import mlflow.sklearn
import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

TRACKING_URI = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
EXPERIMENT_NAME = "House Price Prediction"


def select_best_model():

    mlflow.set_tracking_uri(TRACKING_URI)

    print("\nSearching MLflow experiments...")

    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["metrics.RMSE ASC"],
        max_results=100
    )

    if runs.empty:
        raise RuntimeError("No completed MLflow runs were found.")

    # Select the run with the lowest RMSE
    best_run = runs.iloc[0]
    best_run_id = best_run["run_id"]

    print("\n========== BEST MODEL ==========")
    print("Run ID:", best_run_id)
    print("Run name:", best_run.get("tags.mlflow.runName", "Unknown"))
    print("RMSE:", best_run["metrics.RMSE"])
    print("MAE:", best_run["metrics.MAE"])
    print("R2:", best_run["metrics.R2"])

    # Load the model logged in MLflow
    model_uri = f"runs:/{best_run_id}/model"

    print("\nLoading selected model...")
    best_model = mlflow.sklearn.load_model(model_uri)

    # Save a deployment copy
    model_path = ARTIFACT_DIR / "best_model.joblib"
    joblib.dump(best_model, model_path)

    # Save selection details
    details = {
        "experiment_name": EXPERIMENT_NAME,
        "best_run_id": best_run_id,
        "model_uri": model_uri,
        "selection_metric": "RMSE",
        "best_rmse": float(best_run["metrics.RMSE"]),
        "mae": float(best_run["metrics.MAE"]),
        "r2": float(best_run["metrics.R2"]),
        "model_path": str(model_path)
    }

    details_path = ARTIFACT_DIR / "best_model.json"

    with open(details_path, "w") as file:
        json.dump(details, file, indent=4)

    print("\nBest model saved successfully.")
    print("Model:", model_path)
    print("Details:", details_path)


if __name__ == "__main__":
    select_best_model()
