# End-to-End House Price Prediction Pipeline

An end-to-end machine learning project integrating **Apache Airflow, MLflow, and FastAPI** to train, evaluate, track, automatically select, and serve a house price prediction model.

## 1. Project Overview

This project implements an automated machine learning pipeline using the UCI Real Estate Valuation dataset.

The pipeline:
- Loads and explores real estate data.
- Trains three Random Forest regression models using different hyperparameter combinations.
- Tracks experiments, parameters, evaluation metrics, and model artifacts using MLflow.
- Uses Apache Airflow to orchestrate model training and automatic model selection.
- Selects the best-performing model based on Root Mean Squared Error (RMSE).
- Serves predictions through a FastAPI REST API.

## 2. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Apache Airflow
- MLflow
- FastAPI
- Uvicorn
- Joblib
- Matplotlib
- UCI Machine Learning Repository

## 3. Dataset

**Dataset:** UCI Real Estate Valuation

Source: https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set

The dataset contains 414 records and six input features.

| Feature | Description |
|---|---|
| X1 | Transaction date |
| X2 | House age |
| X3 | Distance to nearest MRT station |
| X4 | Number of convenience stores |
| X5 | Latitude |
| X6 | Longitude |

**Target:** Y house price of unit area.

The dataset was divided into:
- 80% training data (331 records).
- 20% testing data (83 records).

The split uses `random_state=42` for reproducibility.

## 4. Exploratory Data Analysis

Exploratory data analysis was performed before model training.

The analysis included:
- Dataset structure and data types.
- Missing-value and duplicate checks.
- Descriptive statistics.
- Target-variable distribution.
- Feature correlations.
- Feature distributions and relationships with the target.
- Potential target outlier inspection.

The analysis identified distance to the nearest MRT station as negatively correlated with house price per unit area, while the number of convenience stores showed a positive correlation.

The generated visualizations are stored in `reports/figures/`.

## 5. Model Training and Hyperparameter Experiments

A Random Forest Regressor was used for the regression task.

Three separate hyperparameter configurations were evaluated:

| Hyperparameter | Experiment 1 | Experiment 2 | Experiment 3 |
|---|---:|---:|---:|
| n_estimators | 50 | 100 | 200 |
| max_depth | 5 | 10 | 15 |
| min_samples_split | 2 | 2 | 4 |
| random_state | 42 | 42 | 42 |

Each configuration was logged as a separate MLflow run.

The evaluation metrics were:
- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- R-squared (R²).

## 6. MLflow Experiment Tracking

MLflow was used to track:
- Model type and hyperparameters.
- Training and testing configuration.
- MAE, RMSE, and R² metrics.
- Trained model artifacts.

The experiment is named **House Price Prediction**.

The local tracking database uses SQLite.

To launch the MLflow interface:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open:

http://127.0.0.1:5000

## 7. Best Model Selection

The `src/select_best.py` script queries the MLflow experiment and selects the model with the lowest RMSE.

The best-performing model from the initial three experiments was:

**Random Forest - Experiment 3**

| Metric | Result |
|---|---:|
| MAE | 3.8367 |
| RMSE | 5.5764 |
| R² | 0.8146 |

The selected model is saved as:

- `artifacts/best_model.joblib`
- `artifacts/best_model.json`

Experiment results are also saved in `artifacts/experiment_results.csv`.

## 8. Apache Airflow Orchestration

Apache Airflow orchestrates the machine learning workflow through the DAG:

`house_price_prediction_pipeline`

The DAG contains two sequential tasks:

1. `train_models`: Executes the three model training experiments and logs them to MLflow.
2. `select_best_model`: Queries MLflow, identifies the best run, and saves the selected model.

The tasks execute in sequence:

```text
train_models
     |
     v
select_best_model
```

The DAG is configured for manual triggering with `schedule=None`.

## 9. FastAPI Model Serving

The FastAPI application loads the selected model from `artifacts/best_model.joblib`.

Available endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Model health check |
| POST | `/predict` | Predict house price per unit area |

### Start the API

Activate the project's Python environment and run:

```bash
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Open the interactive API documentation:

http://127.0.0.1:8000/docs

### Example prediction request

```json
{
  "transaction_date": 2013.5,
  "house_age": 15,
  "distance_to_mrt": 800,
  "convenience_stores": 5,
  "latitude": 24.98,
  "longitude": 121.54
}
```

### Example prediction response

```json
{
  "predicted_price_per_unit_area": 43.47,
  "unit": "dataset price units per square metre"
}
```

This example demonstrates inference using a new datapoint supplied to the API.

The prediction is expressed in the target variable's original dataset units; it is not a directly converted currency quotation.

## 10. Project Structure

```text
house-price-ml-pipeline/
│
├── airflow/
│   └── dags/
│       └── house_price_pipeline.py
│
├── api/
│   ├── __init__.py
│   └── main.py
│
├── artifacts/
│   ├── best_model.joblib
│   ├── best_model.json
│   └── experiment_results.csv
│
├── data/
│   └── real_estate.csv
│
├── reports/
│   └── figures/
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── train.py
│   └── select_best.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 11. Installation and Execution

The following instructions assume a Linux or WSL environment.

Clone the repository:

```bash
git clone https://github.com/Abbie66/house_price_ml_pipeline.git
cd house-price-ml-pipeline
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset:

```bash
python -m src.data_loader
```

Run exploratory data analysis:

```bash
python -m src.eda
```

Train the three experiments:

```bash
python -m src.train
```

Select and save the best model:

```bash
python -m src.select_best
```

Start the FastAPI application:

```bash
uvicorn api.main:app --reload
```

**Airflow note:** Airflow uses a separate environment and must be installed and configured separately. Configure `AIRFLOW_HOME` and the DAG folder before starting Airflow. The DAG invokes the project's `.venv` Python interpreter.

## 12. Limitations

- The dataset contains 414 observations, so the evaluation results should be interpreted as preliminary.
- The experiment uses a fixed train/test split rather than repeated cross-validation.
- The model predicts the dataset's price-per-unit-area target; it does not provide a guaranteed current market valuation.
- The API is demonstrated locally and is not publicly hosted.

## 13. Author

Developed as an academic machine learning pipeline project demonstrating experiment tracking, workflow orchestration, automated model selection, and API-based model serving.
