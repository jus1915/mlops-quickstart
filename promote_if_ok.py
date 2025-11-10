from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any, Dict

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient


@dataclass
class PromotionDecision:
    model_name: str
    model_version: int
    promoted: bool
    candidate_metric: float
    incumbent_metric: float | None
    stage: str = "Production"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "promoted": self.promoted,
            "candidate_metric": self.candidate_metric,
            "incumbent_metric": self.incumbent_metric,
            "stage": self.stage,
        }


def _resolve_metric(metric_name: str, run_id: str) -> float:
    client = MlflowClient()
    run = client.get_run(run_id)
    try:
        return float(run.data.metrics[metric_name])
    except KeyError as exc:  # pragma: no cover - defensive
        raise MlflowException(
            f"Metric '{metric_name}' was not logged for run {run_id}. "
            "Double-check the training step.",
        ) from exc


def promote_model_if_better(
    *,
    model_name: str,
    run_id: str,
    model_version: int,
    metric_name: str = "val_rmse",
    higher_is_better: bool = False,
    stage: str = "Production",
) -> PromotionDecision:
    """
    Promote the candidate model to the requested stage if it beats the current champion.
    """

    client = MlflowClient()
    candidate_metric = _resolve_metric(metric_name, run_id)

    live_versions = client.get_latest_versions(model_name, stages=[stage])
    incumbent_metric = None

    if live_versions:
        incumbent_run_id = live_versions[0].run_id
        incumbent_metric = _resolve_metric(metric_name, incumbent_run_id)

    is_better = (
        candidate_metric > incumbent_metric
        if higher_is_better and incumbent_metric is not None
        else candidate_metric < incumbent_metric
        if incumbent_metric is not None
        else True
    )

    if is_better:
        client.transition_model_version_stage(
            name=model_name,
            version=model_version,
            stage=stage,
            archive_existing_versions=True,
        )
        promoted = True
    else:
        promoted = False

    return PromotionDecision(
        model_name=model_name,
        model_version=model_version,
        promoted=promoted,
        candidate_metric=candidate_metric,
        incumbent_metric=incumbent_metric,
        stage=stage,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Promote an MLflow model if it beats the incumbent metric.",
    )
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-version", required=True, type=int)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--metric-name", default="val_rmse")
    parser.add_argument("--higher-is-better", action="store_true")
    parser.add_argument("--stage", default="Production")
    return parser.parse_args()


if __name__ == "__main__":
    mlflow.set_tracking_uri(mlflow.get_tracking_uri())
    args = _parse_args()
    decision = promote_model_if_better(
        model_name=args.model_name,
        model_version=args.model_version,
        run_id=args.run_id,
        metric_name=args.metric_name,
        higher_is_better=args.higher_is_better,
        stage=args.stage,
    )
    print(json.dumps(decision.as_dict(), indent=2))
