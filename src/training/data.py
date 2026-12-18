"""Training inputs are pinned by the drift report, never by directory order."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import PredefinedSplit, StratifiedGroupKFold

from src.data.prepare import CATEGORICAL, FEATURES, validate_features, validate_seed
from src.data.scenarios import apply_drift
from src.drift.storage import load_batch

NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]
DTYPES = {f: "int64" if f in (*CATEGORICAL, "AGE") else "float64" for f in FEATURES}
FOLDS = 5


def inputs(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or not frame.columns.is_unique or not set(FEATURES).issubset(frame):
        raise ValueError("Missing or repeated features, or empty sample")
    return validate_features(frame[list(FEATURES)]).astype(DTYPES)


def training_data(data_path, sample: str, version: str | None):
    path = Path(data_path)
    if sample not in ("reference", "current"):
        raise ValueError("Only reference and current are training sources")
    day = path.stem.removeprefix("drift_")
    if path.name != f"drift_{day}.json" or path.parent.name != "reports":
        raise ValueError("Expected reports/drift_YYYY-MM-DD.json")
    parts, report = load_batch(path.parent.parent, day)
    dataset = report["dataset"]
    if version is not None and version != dataset["version"]:
        raise ValueError("Dataset version changed")
    scenario, intensity = report["scenario"], report["intensity"]
    frame = parts[sample]
    # Issue 2 stores clean Current. Reproduce the transformation exactly once.
    if sample == "current":
        frame = apply_drift(frame, scenario, intensity, random_state=report["random_state"])
    if "default" not in frame or set(frame["default"]) != {0, 1}:
        raise ValueError("Expected both binary classes")
    meta = dict(sample=sample, version=dataset["version"], sha256=dataset["sha256"][sample],
                date=day, split_seed=report["random_state"], scenario=scenario,
                intensity=intensity, drift_applied=sample == "current" and scenario != "none",
                split_sizes={k: len(v) for k, v in parts.items()})
    return inputs(frame).assign(default=frame["default"].astype(int)), meta


def grouped_folds(frame: pd.DataFrame, seed: int) -> PredefinedSplit:
    """Assign each feature profile to a single fold, independent of its labels."""
    validate_seed(seed)
    y = frame["default"]
    groups = frame.groupby(list(FEATURES), sort=False).ngroup().to_numpy()
    # Randomize group IDs before stratification, keeping class counts attached.
    groups = np.random.default_rng(seed).permutation(groups.max() + 1)[groups]
    assignment = np.full(len(y), -1)
    for i, (train, valid) in enumerate(StratifiedGroupKFold(FOLDS).split(frame, y, groups)):
        if any(set(y.iloc[idx]) != {0, 1} for idx in (train, valid)):
            raise ValueError("Need both classes in every fold")
        assignment[valid] = i
    return PredefinedSplit(assignment)


def partition(frame: pd.DataFrame, seed: int):
    def separate(data):
        train, test = next(grouped_folds(data, seed).split())
        return (data.iloc[idx].reset_index(drop=True) for idx in (train, test))

    development, holdout = separate(frame)
    train, reserve = separate(development)
    return train, reserve, holdout, grouped_folds(train, seed)
