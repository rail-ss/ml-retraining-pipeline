"""Score Production and the candidate on one independent slice of Current.

The slice is the holdout part of the grouped partition of drifted Current, the same
partition `retrain(sample="current")` uses. Its rows never enter the candidate's fit,
CV, tuning or threshold search. The training rows of both models are reconstructed
from their MLflow run parameters: no user_id may be shared with the slice, and slice
rows whose 22-feature input vector also occurs in either model's training data are
excluded for both models before scoring.
"""

import hashlib
import os
from dataclasses import dataclass, replace
from pathlib import Path

import mlflow
import pandas as pd
import requests
from mlflow.exceptions import MlflowException
from sklearn.metrics import f1_score, roc_auc_score

from src.data.prepare import FEATURES, SEED
from src.data.scenarios import apply_drift
from src.drift.storage import load_batch
from src.registry.gate import validate_output
from src.training.data import inputs, partition, training_data

SAMPLE = "current_holdout"
# Failures of the tracking server or the network say nothing about the model itself.
TRANSIENT = (MlflowException, ConnectionError, TimeoutError, requests.exceptions.RequestException)


class IndependenceError(ValueError):
    """Training rows of a model cannot be shown to be disjoint from the evaluation slice."""


class EvaluationInputError(ValueError):
    """The report does not describe the data the candidate was trained on."""


class EvaluationUnavailable(RuntimeError):
    """Temporary failure: no decision is recorded and the gate can be retried."""


def _digest(frame: pd.DataFrame) -> str:
    return hashlib.sha256(frame.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def profiles(frame: pd.DataFrame) -> set:
    """Model input vectors (22 features) as hashable tuples."""
    return set(frame[list(FEATURES)].itertuples(index=False, name=None))


@dataclass(frozen=True)
class EvaluationSample:
    frame: pd.DataFrame  # user_id, the 22 features and default, in evaluation order
    parts: dict  # clean Reference, Current and A/B of the pinned dataset version
    dataset: dict  # version and SHA-256 of each split from the drift report
    meta: dict

    @property
    def ids(self) -> set:
        return set(self.frame["user_id"])

    def excluding(self, seen: set) -> "EvaluationSample":
        """Drop rows whose input vector is in `seen`, keeping order; record the count."""
        mask = pd.Series([row in seen for row in
                          self.frame[list(FEATURES)].itertuples(index=False, name=None)],
                         index=self.frame.index)
        frame = self.frame[~mask].reset_index(drop=True)
        if set(frame["default"]) != {0, 1}:
            raise ValueError("The evaluation slice needs both classes")
        meta = dict(self.meta, rows=len(frame), defaults=int(frame["default"].sum()),
                    sha256=_digest(frame), excluded_profiles=int(mask.sum()))
        return replace(self, frame=frame, meta=meta)


def _current(parts: dict, scenario: str, intensity: float, seed: int) -> pd.DataFrame:
    """Drifted Current exactly as training_data builds it, keeping user_id for audits."""
    shifted = apply_drift(parts["current"], scenario, intensity, random_state=seed)
    return inputs(shifted).assign(default=shifted["default"].astype(int),
                                  user_id=shifted["user_id"].to_numpy())


def evaluation_sample(report_path, session_id: int = SEED, version: str | None = None):
    """Holdout of drifted Current from one dated drift report, verified by checksums.

    With `version`, a report that now points to another dataset version is refused.
    """
    path = Path(report_path)
    frame, meta = training_data(path, "current", version)  # applies the scenario once
    parts, report = load_batch(path.parent.parent, meta["date"])
    if report["dataset"]["version"] != meta["version"]:
        raise ValueError("Drift report changed while reading")
    current = _current(parts, report["scenario"], report["intensity"], report["random_state"])
    if not current.drop(columns="user_id").equals(frame):
        raise ValueError("Cannot align user_id with the training frame")
    holdout = partition(current, session_id)[2]
    holdout = holdout[["user_id", *FEATURES, "default"]]
    if set(holdout["default"]) != {0, 1}:
        raise ValueError("The evaluation slice needs both classes")
    if not set(holdout["user_id"]).isdisjoint(parts["ab"]["user_id"]):
        raise ValueError("A/B rows in the evaluation slice")
    digest = _digest(holdout)
    meta = dict(sample=SAMPLE, report=path.as_posix(), version=meta["version"],
                date=meta["date"], scenario=report["scenario"], intensity=report["intensity"],
                split_seed=report["random_state"], session_id=session_id,
                current_sha256=meta["sha256"], holdout_rows=len(holdout),
                holdout_defaults=int(holdout["default"].sum()), holdout_sha256=digest,
                rows=len(holdout), defaults=int(holdout["default"].sum()), sha256=digest,
                excluded_profiles=0)
    return EvaluationSample(holdout, parts, report["dataset"], meta)


def training_rows(params: dict, sample: EvaluationSample) -> pd.DataFrame:
    """user_id and model inputs of every row that could have influenced the model."""
    kind, digest = params.get("sample"), params.get("sha256")
    if kind not in ("reference", "current") or sample.dataset["sha256"].get(kind) != digest:
        raise IndependenceError(
            f"Training data (sample={kind}, sha256={digest}) is not a split of dataset "
            f"version {sample.dataset['version']}")
    if kind == "reference":
        # The whole Reference split, in the representation the model received:
        # a superset of the fitted rows that also covers the Issue 3 holdout.
        reference = sample.parts["reference"]
        return inputs(reference).assign(user_id=reference["user_id"].to_numpy())
    try:
        frame = _current(sample.parts, params["scenario"], float(params["intensity"]),
                         int(params["split_seed"]))
        train, reserve, _, _ = partition(frame, int(params["session_id"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise IndependenceError(f"Cannot rebuild the Current training rows: {exc}") from exc
    return pd.concat([train, reserve], ignore_index=True)


def training_ids(params: dict, sample: EvaluationSample) -> set:
    return set(training_rows(params, sample)["user_id"])


def threshold(params: dict) -> float | None:
    value = params.get("threshold")
    return None if value is None else float(value)


def score(model, sample: EvaluationSample, cutoff: float | None) -> dict:
    """F1 of class 1 from the model's own 0/1 predictions, ROC-AUC from P(default=1)."""
    features = sample.frame[list(FEATURES)]
    output = validate_output(model.predict(features.copy()), features.index, cutoff)
    y = sample.frame["default"].to_numpy()
    return dict(f1=float(f1_score(y, output["prediction"].to_numpy(), pos_label=1)),
                roc_auc=float(roc_auc_score(y, output["probability"].to_numpy())))


def load_pyfunc(uri: str):
    tracking = os.environ["MLFLOW_TRACKING_URI"]
    mlflow.set_tracking_uri(tracking)
    mlflow.set_registry_uri(tracking)
    return mlflow.pyfunc.load_model(uri)


def _check_candidate_data(params: dict, sample: EvaluationSample) -> None:
    """A Current-trained candidate must be evaluated on its own drifted holdout."""
    if params.get("sample") != "current":
        return
    try:
        context = (params["scenario"], float(params["intensity"]), int(params["split_seed"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise IndependenceError(f"Incomplete Current training parameters: {exc}") from exc
    meta = sample.meta
    expected = (meta["scenario"], float(meta["intensity"]), int(meta["split_seed"]))
    if context != expected:
        raise EvaluationInputError(f"Candidate was trained on Current with {context}, the "
                                   f"report describes {expected}")
    if (str(meta["holdout_rows"]) != params.get("holdout_rows")
            or str(meta["holdout_defaults"]) != params.get("holdout_defaults")):
        raise IndependenceError("Evaluation slice differs from the logged candidate holdout")


def comparison_sample(candidate_run, production_run, report_path, data_version=None):
    """Single ordered sample for the gate and paired diagnostics, plus candidate errors."""
    params, reference = candidate_run.data.params, production_run.data.params
    try:
        seed = int(params.get("session_id", SEED))
    except ValueError:
        seed = SEED
    sample = evaluation_sample(report_path, seed, data_version)
    production_rows = training_rows(reference, sample)
    production_overlap = len(sample.ids & set(production_rows["user_id"]))
    if production_overlap:
        raise IndependenceError(
            f"{production_overlap} evaluation rows were used to train Production")
    seen, error, overlap = profiles(production_rows), None, None
    try:
        _check_candidate_data(params, sample)  # a changed input stops before any decision
        candidate_rows = training_rows(params, sample)
    except IndependenceError as exc:
        error = f"unverifiable_training_data: {exc}"
    else:
        overlap = len(sample.ids & set(candidate_rows["user_id"]))
        if overlap:
            error = (f"evaluation_overlap: {overlap} evaluation rows were used to train "
                     "the candidate")
        else:
            seen |= profiles(candidate_rows)
    return sample.excluding(seen), error, overlap


def compare(*, candidate_run, production_run, candidate_uri: str, production_uri: str,
            report_path, data_version: str | None = None, loader=load_pyfunc) -> dict:
    """Return candidate defects. Invalid inputs and unavailable evidence raise instead."""
    params, reference = candidate_run.data.params, production_run.data.params
    sample, error, overlap = comparison_sample(candidate_run, production_run, report_path,
                                              data_version)
    result = dict(sample=sample.meta, production=score(loader(production_uri), sample,
                                                        threshold(reference)),
                  production_overlap=0, candidate=None, candidate_overlap=overlap,
                  candidate_error=error)
    if error:
        return result
    try:
        model = loader(candidate_uri)
    except TRANSIENT as exc:
        raise EvaluationUnavailable(f"Candidate artifact temporarily unavailable: "
                                    f"{type(exc).__name__}: {exc}") from exc
    except Exception as exc:  # the stored artifact itself cannot be deserialized
        result["candidate_error"] = f"load_failed: {type(exc).__name__}: {str(exc)[:300]}"
        return result
    try:
        result["candidate"] = score(model, sample, threshold(params))
    except Exception as exc:  # crashing or malformed inference disqualifies the candidate
        result["candidate_error"] = f"invalid_predictions: {type(exc).__name__}: {str(exc)[:300]}"
    return result
