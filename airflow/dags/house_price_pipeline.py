
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.providers.standard.operators.bash import BashOperator


# Automatically locate the project root.
PROJECT_DIR = Path(__file__).resolve().parents[2]
PROJECT_PYTHON = PROJECT_DIR / ".venv" / "bin" / "python"


default_args = {
    "owner": "student",
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}


with DAG(
    dag_id="house_price_prediction_pipeline",
    description="Train house price models and automatically select the best model.",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["machine-learning", "house-price"],
) as dag:

    train_models = BashOperator(
        task_id="train_models",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"{PROJECT_PYTHON} -m src.train"
        ),
    )

    select_best_model = BashOperator(
        task_id="select_best_model",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"{PROJECT_PYTHON} -m src.select_best"
        ),
    )

    train_models >> select_best_model
