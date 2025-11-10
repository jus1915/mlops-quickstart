from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import cloudpickle
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.models.signature import infer_signature
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _coerce_frame(data: Any) -> pd.DataFrame:
    """Normalize different payloads into a DataFrame for the model."""
    if isinstance(data, pd.DataFrame):
        return data
    if isinstance(data, dict):
        return pd.DataFrame(data)
    if isinstance(data, (list, tuple)):
        return pd.DataFrame(data)
    raise TypeError(f"Unsupported payload type for inference: {type(data)!r}")


def _evaluate_reconstruction(pipeline: Pipeline, frame: pd.DataFrame) -> Dict[str, float]:
    encoded = pipeline.transform(frame)
    reconstructed = pipeline.inverse_transform(encoded)
    mse = mean_squared_error(frame.values, reconstructed)
    rmse = float(np.sqrt(mse))
    return {"rmse": rmse}


DEFAULT_MODEL_NAME = "demo_autoencoder"


@dataclass
class TrainingConfig:
    """Configuration used while training/logging the autoencoder."""

    model_name: str = DEFAULT_MODEL_NAME
    latent_dim: int = 8
    test_size: float = 0.2
    random_state: int = 21
    tracking_uri: Optional[str] = None


class PCAAutoencoder(mlflow.pyfunc.PythonModel):
    """Simple PyFunc model that wraps a PCA-based autoencoder."""

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        with open(context.artifacts["pipeline"], "rb") as handle:
            self.pipeline: Pipeline = cloudpickle.load(handle)

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input: Any,
    ) -> pd.DataFrame:
        frame = _coerce_frame(model_input)
        encoded = self.pipeline.transform(frame)
        reconstructed = self.pipeline.inverse_transform(encoded)
        reconstruction_error = np.mean(np.square(frame.values - reconstructed), axis=1)
        return pd.DataFrame(
            {"reconstruction_error": reconstruction_error},
            index=frame.index,
        )


def _load_tabular_frame() -> pd.DataFrame:
    """Loads a deterministic public dataset to keep the example simple."""
    dataset = load_breast_cancer(as_frame=True)
    return dataset.data.astype("float32")


def train_and_register(config: TrainingConfig) -> Dict[str, Any]:
    """Train the PyFunc model, log it to MLflow, and register a new version."""

    if config.tracking_uri:
        mlflow.set_tracking_uri(config.tracking_uri)

    full_frame = _load_tabular_frame()
    train_frame, test_frame = train_test_split(
        full_frame,
        test_size=config.test_size,
        random_state=config.random_state,
    )

    latent_dim = max(1, min(config.latent_dim, train_frame.shape[1] - 1))
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=latent_dim, random_state=config.random_state)),
        ],
    )
    pipeline.fit(train_frame)

    train_metrics = _evaluate_reconstruction(pipeline, train_frame)
    test_metrics = _evaluate_reconstruction(pipeline, test_frame)
    metrics = {
        "train_rmse": train_metrics["rmse"],
        "val_rmse": test_metrics["rmse"],
    }

    with mlflow.start_run(run_name="autoencoder-training") as active_run:
        mlflow.log_params(
            {
                "latent_dim": latent_dim,
                "test_size": config.test_size,
                "random_state": config.random_state,
            },
        )
        mlflow.log_metrics(metrics)
        mlflow.log_text(json.dumps(asdict(config), indent=2), artifact_file="training_config.json")

        with tempfile.TemporaryDirectory() as tmp_dir:
            pipeline_path = Path(tmp_dir, "pipeline.pkl")
            with open(pipeline_path, "wb") as handle:
                cloudpickle.dump(pipeline, handle)

            signature = infer_signature(
                model_input=train_frame.head(10),
                model_output=pipeline.inverse_transform(pipeline.transform(train_frame.head(10))),
            )

            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=PCAAutoencoder(),
                artifacts={"pipeline": str(pipeline_path)},
                input_example=train_frame.head(5),
                signature=signature,
            )

        model_uri = f"runs:/{active_run.info.run_id}/model"
        registered_model = mlflow.register_model(model_uri=model_uri, name=config.model_name)

    return {
        "model_name": config.model_name,
        "model_uri": model_uri,
        "model_version": int(registered_model.version),
        "run_id": active_run.info.run_id,
        "metrics": metrics,
    }


def load_model(model_uri: Optional[str] = None) -> mlflow.pyfunc.PyFuncModel:
    """Utility used by the API server to load the latest production model."""

    fallback_name = os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME)
    final_uri = model_uri or os.getenv("MODEL_URI", f"models:/{fallback_name}/Production")
    return mlflow.pyfunc.load_model(model_uri=final_uri)


if __name__ == "__main__":
    cfg = TrainingConfig(
        model_name=os.getenv("MODEL_NAME", "demo_autoencoder"),
        latent_dim=int(os.getenv("LATENT_DIM", "8")),
        test_size=float(os.getenv("TEST_SIZE", "0.2")),
        random_state=int(os.getenv("RANDOM_STATE", "21")),
        tracking_uri=os.getenv("MLFLOW_TRACKING_URI"),
    )
    result = train_and_register(cfg)
    print(json.dumps(result, indent=2))
