"""Pure quality-gate rules. No MLflow calls: the decision depends only on its arguments."""

import json
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd

CONFIG = Path(__file__).with_name("quality_gate.json")
METRICS = ("f1", "roc_auc")
# Absorbs binary rounding of differences such as 0.69 - 0.70, far below any reported digit.
EPSILON = 1e-12


class InvalidPrediction(ValueError):
    """A model output violates the probability / prediction contract."""


@dataclass(frozen=True)
class Decision:
    passed: bool
    reason: str
    deltas: dict  # candidate - production per metric, None if not computable


def load_config(path: Path = CONFIG) -> dict:
    """Read allowed metric drops. Each tolerance is a finite number in [0, 1)."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {f"{metric}_tolerance" for metric in METRICS}
    if not isinstance(config, dict) or set(config) != expected:
        raise ValueError(f"Quality gate config needs exactly {sorted(expected)}")
    for key, value in config.items():
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) \
                or not 0 <= value < 1:
            raise ValueError(f"Invalid {key}: expected a finite number in [0, 1)")
    return {key: float(value) for key, value in config.items()}


def valid_metric(value) -> bool:
    return (not isinstance(value, bool) and isinstance(value, Real) and isfinite(value)
            and 0 <= value <= 1)


def decide(candidate: dict, production: dict, config: dict) -> Decision:
    """Admit the candidate only if no metric drops by more than its tolerance.

    Invalid Production metrics make the comparison impossible and raise ValueError.
    Missing, non-finite or out-of-range candidate metrics reject the candidate.
    """
    for metric in METRICS:
        if not valid_metric(production.get(metric)):
            raise ValueError(f"Invalid Production {metric}: {production.get(metric)!r}")
    invalid = [metric for metric in METRICS if not valid_metric(candidate.get(metric))]
    if invalid:
        return Decision(False, "invalid_metrics: candidate " + ", ".join(
            f"{metric}={candidate.get(metric)!r}" for metric in invalid),
            dict.fromkeys(METRICS))
    deltas = {metric: float(candidate[metric]) - float(production[metric]) for metric in METRICS}
    failed = []
    for metric in METRICS:
        tolerance = config[f"{metric}_tolerance"]
        if deltas[metric] < -tolerance - EPSILON:
            failed.append(f"{metric}_below_tolerance: candidate {candidate[metric]:.6f} < "
                          f"production {production[metric]:.6f} - {tolerance:g}")
    if failed:
        return Decision(False, "; ".join(failed), deltas)
    return Decision(True, "passed: " + ", ".join(
        f"{metric} delta {deltas[metric]:+.6f} >= -{config[f'{metric}_tolerance']:g}"
        for metric in METRICS), deltas)


def validate_output(output, index: pd.Index, threshold: float | None = None) -> pd.DataFrame:
    """Check the pyfunc contract: one row per input row, finite P(default=1) and 0/1 labels."""
    if (not isinstance(output, pd.DataFrame) or not output.columns.is_unique
            or not {"probability", "prediction"}.issubset(output.columns)):
        raise InvalidPrediction("Expected a DataFrame with probability and prediction columns")
    if len(output) != len(index) or not output.index.equals(index):
        raise InvalidPrediction("Output rows differ from input rows")
    probability, prediction = output["probability"], output["prediction"]
    if probability.dtype.kind not in "iuf" or prediction.dtype.kind not in "biuf":
        raise InvalidPrediction("Non-numeric probability or prediction")
    scores = probability.to_numpy(dtype=float)
    labels = prediction.to_numpy(dtype=float)
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise InvalidPrediction("Probabilities must be finite and within [0, 1]")
    if not np.isin(labels, (0, 1)).all():
        raise InvalidPrediction("Predictions must be 0 or 1")
    if threshold is not None and not np.array_equal(labels, (scores >= threshold).astype(float)):
        raise InvalidPrediction(f"Predictions disagree with the model threshold {threshold}")
    return pd.DataFrame({"probability": scores, "prediction": labels.astype("int64")}, index=index)
