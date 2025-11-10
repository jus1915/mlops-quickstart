from __future__ import annotations

from datetime import timedelta

from airflow import DAG
from airflow.decorators import get_current_context, task
from airflow.utils.dates import days_ago


with DAG(
    dag_id="ae_retrain_every_6h",
    description="Trains and registers an autoencoder every six hours.",
    schedule="0 */6 * * *",
    start_date=days_ago(1),
    catchup=False,
    tags=["mlops", "mlflow", "demo"],
    default_args={
        "owner": "mlops",
        "retries": 1,
        "retry_delay": timedelta(minutes=5),
    },
    params={
        "latent_dim": 8,
        "model_name": "demo_autoencoder",
    },
) as dag:

    @task(task_id="train_and_register")
    def train_and_register_task():
        from mlflow_pyfunc_ae import TrainingConfig, train_and_register

        context = get_current_context()
        cfg = TrainingConfig(
            model_name=context["params"]["model_name"],
            latent_dim=context["params"]["latent_dim"],
            tracking_uri=None,
        )
        return train_and_register(cfg)

    @task(task_id="maybe_promote")
    def maybe_promote(result: dict):
        from promote_if_ok import promote_model_if_better

        decision = promote_model_if_better(
            model_name=result["model_name"],
            model_version=result["model_version"],
            run_id=result["run_id"],
            metric_name="val_rmse",
            higher_is_better=False,
        )
        return decision.as_dict()

    maybe_promote(train_and_register_task())
