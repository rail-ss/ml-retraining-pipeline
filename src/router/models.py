"""Models A and B from the MLflow Model Registry.

Stages are the source of truth (Issue 4): Production is model A, Staging is model B.
Each model is loaded by its version number, so a stage change between the lookup and the
load cannot swap the model. The classification threshold is the `threshold` parameter of
the training run. A check prediction on a synthetic profile verifies the pyfunc contract and
that the model applies exactly this threshold.
"""

import logging
from dataclasses import dataclass, field
from math import isfinite

import mlflow
import pandas as pd
from mlflow import MlflowClient

from src.data.prepare import FEATURES
from src.registry.gate import validate_output
from src.registry.lifecycle import CHALLENGER, CHAMPION, MODEL_NAME, PENDING, PRODUCTION, STAGING
from src.training.data import inputs

log = logging.getLogger(__name__)

TRAINING = ("sample", "version", "date", "split_seed", "scenario", "intensity")
# Synthetic profile, not a customer (same as the input example of the logged model).
CHECK = {**dict.fromkeys(FEATURES, 1), "AGE": 35, "LIMIT_BAL": 50000.5}


class ModelUnavailable(RuntimeError):
    """No usable Production model: the service cannot predict."""


@dataclass(frozen=True)
class LoadedModel:
    variant: str
    name: str
    version: int
    run_id: str
    stage: str
    threshold: float
    training: dict
    model: object = field(repr=False, compare=False)

    def predict(self, frame: pd.DataFrame) -> tuple[float, int]:
        output = validate_output(self.model.predict(frame.copy()), frame.index, self.threshold)
        return float(output["probability"].iloc[0]), int(output["prediction"].iloc[0])

    def describe(self) -> dict:
        return dict(name=self.name, version=self.version, run_id=self.run_id, stage=self.stage,
                    threshold=self.threshold, training=self.training)


@dataclass(frozen=True)
class Models:
    a: LoadedModel
    b: LoadedModel | None
    warnings: tuple = ()

    @property
    def mode(self) -> str:
        return "ab" if self.b is not None else "a_only"


def pyfunc_loader(tracking_uri: str):
    def load(uri: str):
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)
        return mlflow.pyfunc.load_model(uri)
    return load


def _single(versions: list, stage: str, required: bool):
    found = [v for v in versions if v.current_stage == stage]
    if len(found) > 1:
        raise ModelUnavailable(f"{stage} holds versions {sorted(int(v.version) for v in found)}; "
                               "expected one. Reconcile the registry before reloading")
    if not found and required:
        raise ModelUnavailable(f"No {stage} version of the registered model")
    return found[0] if found else None


def _threshold(params: dict, version) -> float:
    try:
        value = float(params["threshold"])
    except (KeyError, ValueError):
        raise ModelUnavailable(f"Version {version.version}: the training run has no numeric "
                               "threshold parameter") from None
    if not isfinite(value) or not 0 < value < 1:
        raise ModelUnavailable(f"Version {version.version}: threshold {value} outside (0, 1)")
    return value


def _load(client, loader, name: str, version, variant: str) -> LoadedModel:
    if version.status != "READY":
        raise ModelUnavailable(f"Version {version.version} has status {version.status}")
    params = client.get_run(version.run_id).data.params
    threshold = _threshold(params, version)
    model = loader(f"models:/{name}/{version.version}")
    loaded = LoadedModel(variant, name, int(version.version), version.run_id,
                         version.current_stage, threshold,
                         {k: params.get(k) for k in TRAINING}, model)
    try:
        loaded.predict(inputs(pd.DataFrame([CHECK])))
    except Exception as exc:  # any failure of the pyfunc model makes it unusable
        raise ModelUnavailable(f"Version {version.version} failed the check prediction: {exc}") from exc
    return loaded


def load_models(client: MlflowClient, loader, name: str = MODEL_NAME) -> Models:
    """Production is required, Staging optional. Raises ModelUnavailable or MLflow errors."""
    versions = list(client.search_model_versions(f"name='{name}'"))
    production = _single(versions, PRODUCTION, required=True)
    staging = _single(versions, STAGING, required=False)
    a = _load(client, loader, name, production, "A")
    b = None if staging is None else _load(client, loader, name, staging, "B")
    model = client.get_registered_model(name)
    warnings = []
    for alias, loaded in ((CHAMPION, a), (CHALLENGER, b)):
        target = model.aliases.get(alias)
        expected = None if loaded is None else str(loaded.version)
        if (None if target is None else str(target)) != expected:
            warnings.append(f"alias {alias} -> {target}, stage gives {expected}; stages are used")
    if PENDING in model.tags:
        warnings.append("the registry has an unfinished operation (pending_operation); "
                        "stages may change, reload after it is resolved")
    for text in warnings:
        log.warning(text)
    return Models(a, b, tuple(warnings))
