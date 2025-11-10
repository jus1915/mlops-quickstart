from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.providers.http.operators.http import SimpleHttpOperator
import os

default_args = {
    "owner": "phm",
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
}

# 매 6시간 (테스트면 */1 * * * * 로 1분)
with DAG(
    dag_id="phm_retrain",
    default_args=default_args,
    start_date=datetime(2025, 11, 10),
    schedule_interval="0 */1 * * *",
    catchup=False,
    tags=["phm","anomaly"],
) as dag:

    make_patches = BashOperator(
        task_id="make_patches",
        bash_command=(
            "cd /opt/airflow/daq_project && "
            "python make_mag128_patches.py "
            "--ndjson-root data --parquet-root parquet_data "
            "--devices realtime --days-back 2 --fs-required 1280 "
            "--win-sec 0.5 --hop-sec 0.25 --target-len 128 "
            "--max-patches 200000 --out-npy data/train_patches_128.npy --out-meta data/train_meta.csv"
        ),
        env={
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "MLFLOW_TRACKING_URI": os.environ.get("MLFLOW_TRACKING_URI",""),
            "MLFLOW_EXPERIMENT": os.environ.get("MLFLOW_EXPERIMENT","phm-anomaly"),
        }
    )

    retrain = BashOperator(
        task_id="retrain_daily",
        bash_command="cd /opt/airflow/daq_project && python retrain_daily.py",
        env={
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "MLFLOW_TRACKING_URI": os.environ.get("MLFLOW_TRACKING_URI",""),
            "MLFLOW_EXPERIMENT": os.environ.get("MLFLOW_EXPERIMENT","phm-anomaly"),
            "MLFLOW_MODEL_NAME": os.environ.get("MLFLOW_MODEL_NAME","ae_mag128"),
        }
    )

    promote = BashOperator(
        task_id="promote_if_ok",
        bash_command=(
            "cd /opt/airflow/daq_project && "
            "python promote_if_ok.py "
            "--min-count 50000 --max-mean 0.6 --max-p99 1.2 "
            "--min-improve-p95 0.05 --max-threshold-delta 0.2"
        )
    )

    reload_server = SimpleHttpOperator(
        task_id="reload_server",
        http_conn_id="accel_api",  # Airflow Connections에서 베이스 URL 등록
        endpoint="/admin/reload_model",
        method="POST",
        log_response=True
    )

    make_patches >> retrain >> promote >> reload_server
