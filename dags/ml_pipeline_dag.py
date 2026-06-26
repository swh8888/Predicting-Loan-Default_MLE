"""End-to-end ML pipeline DAG.

Orchestrates the full credit-default pipeline:

    bronze -> silver -> gold -> train -> inference -> monitoring

Each task is a PythonOperator that calls into the pipeline modules. The data
stages build every monthly snapshot in the configured range, so a single DAG
run produces the complete time series the monitoring stage visualises. All
stages are idempotent (overwrite writes), so the DAG is safe to re-run and to
backfill across time.

To demonstrate behaviour across time, trigger the DAG once; the inference and
monitoring stages emit one gold partition per month plus the monitoring charts.
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator


# The pipeline package lives under /opt/airflow (added to PYTHONPATH in compose).
def _bronze():
    from scripts.data_pipeline.run_data_pipeline import run_bronze
    run_bronze()


def _silver():
    from scripts.data_pipeline.run_data_pipeline import run_silver
    run_silver()


def _gold():
    from scripts.data_pipeline.run_data_pipeline import run_gold
    run_gold()


def _train():
    from scripts.ml_pipeline.train import train
    train()


def _inference():
    from scripts.ml_pipeline.inference import run_inference
    run_inference()


def _monitoring():
    from scripts.ml_pipeline.monitoring import run_monitoring
    run_monitoring()


default_args = {
    "owner": "ml_engineering",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="ml_pipeline",
    description="End-to-end loan default ML pipeline: train, infer, monitor.",
    default_args=default_args,
    start_date=datetime(2023, 1, 1),
    schedule_interval="@monthly",
    catchup=False,
    max_active_runs=1,
    tags=["cs611", "ml", "credit-default"],
) as dag:

    bronze_task = PythonOperator(task_id="bronze", python_callable=_bronze)
    silver_task = PythonOperator(task_id="silver", python_callable=_silver)
    gold_task = PythonOperator(task_id="gold", python_callable=_gold)
    train_task = PythonOperator(task_id="train", python_callable=_train)
    inference_task = PythonOperator(task_id="inference", python_callable=_inference)
    monitoring_task = PythonOperator(task_id="monitoring", python_callable=_monitoring)

    bronze_task >> silver_task >> gold_task >> train_task >> inference_task >> monitoring_task
