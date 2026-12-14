
from pathlib import Path

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "real_estate.csv"
MLFLOW_PATH = PROJECT_ROOT / "mlruns"

TARGET = "Y house price of unit area"

FEATURES = [
    "X1 transaction date",
    "X2 house age",
    "X3 distance to the nearest MRT station",
    "X4 number of convenience stores",
    "X5 latitude",
    "X6 longitude"
]


# --------------------------------------------------
# 2. EXPERIMENT CONFIGURATIONS
# --------------------------------------------------

EXPERIMENTS = [
    {
        "name": "Random Forest - Experiment 1",
        "n_estimators": 50,
        "max_depth": 5,
        "min_samples_split": 2
    },
    {
        "name": "Random Forest - Experiment 2",
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_split": 2
    },
    {
        "name": "Random Forest - Experiment 3",
        "n_estimators": 200,
        "max_depth": 15,
        "min_samples_split": 4
    }
]


# --------------------------------------------------
# 3. LOAD AND PREPARE DATA
# --------------------------------------------------

def load_data():

    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print("Dataset loaded successfully.")
    print("Total records:", len(df))
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    return X_train, X_test, y_train, y_test


# --------------------------------------------------
# 4. TRAIN AND TRACK EXPERIMENTS
# --------------------------------------------------

def train_experiments():

    # Configure local MLflow tracking
    mlflow.set_tracking_uri(MLFLOW_PATH.as_uri())

    # Configure MLflow to use SQLite tracking
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    
    # Create or select experiment
    mlflow.set_experiment("House Price Prediction")

    X_train, X_test, y_train, y_test = load_data()

    results = []

    for config in EXPERIMENTS:

        print("\n====================================")
        print("Running:", config["name"])
        print("====================================")

        with mlflow.start_run(run_name=config["name"]):

            # Create model
            model = RandomForestRegressor(
                n_estimators=config["n_estimators"],
                max_depth=config["max_depth"],
                min_samples_split=config["min_samples_split"],
                random_state=42,
                n_jobs=-1
            )

            # Train
            model.fit(X_train, y_train)

            # Predict
            predictions = model.predict(X_test)

            # Evaluate
            mae = mean_absolute_error(y_test, predictions)

            rmse = np.sqrt(
                mean_squared_error(y_test, predictions)
            )

            r2 = r2_score(y_test, predictions)

            # Log parameters
            mlflow.log_param("model_type", "RandomForestRegressor")
            mlflow.log_param("n_estimators", config["n_estimators"])
            mlflow.log_param("max_depth", config["max_depth"])
            mlflow.log_param(
                "min_samples_split",
                config["min_samples_split"]
            )
            mlflow.log_param("test_size", 0.20)
            mlflow.log_param("random_state", 42)
            mlflow.log_param("features", ",".join(FEATURES))

            # Log metrics
            mlflow.log_metric("MAE", mae)
            mlflow.log_metric("RMSE", rmse)
            mlflow.log_metric("R2", r2)

            # Log trained model artifact
            mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                input_example=X_train.head(5),
                skops_trusted_types=["sklearn.tree._tree.Tree"]
            )

            results.append({
                "experiment": config["name"],
                "run_id": mlflow.active_run().info.run_id,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2
            })

            print("MAE:", round(mae, 4))
            print("RMSE:", round(rmse, 4))
            print("R2:", round(r2, 4))

    # Display comparison
    results_df = pd.DataFrame(results)

    print("\n====================================")
    print("EXPERIMENT COMPARISON")
    print("====================================")

    print(
        results_df.sort_values("RMSE").to_string(index=False)
    )

    # Save results
    results_df.to_csv(
        PROJECT_ROOT / "artifacts" / "experiment_results.csv",
        index=False
    )

    print("\nAll experiments completed.")
    print("Results saved to artifacts/experiment_results.csv")


if __name__ == "__main__":
    train_experiments()
