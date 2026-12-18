"""Batch entry point. The Airflow caller may supply its own logical date and paths."""

import argparse
import json
import os
from datetime import date, datetime, timezone
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.prepare import CATEGORICAL, FEATURES, RAW, SEED, load_data, split_data, validate_features
from src.data.scenarios import apply_drift
from src.drift.psi import calibrate, psi
from src.drift.storage import save_batch

CONFIG = Path(__file__).with_name("thresholds.json")


def load_thresholds(path: Path = CONFIG) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != {
            "moderate", "significant", "key_features", "min_features"}:
        raise ValueError("Invalid PSI configuration fields")
    if "PSI_THRESHOLD" in os.environ:
        config["significant"] = float(os.environ["PSI_THRESHOLD"])
    low, high = config["moderate"], config["significant"]
    keys, count = config["key_features"], config["min_features"]
    if (not all(type(t) in (float, int) and isfinite(t) for t in (low, high))
            or not 0 < low < high or not isinstance(keys, list)
            or not all(k in FEATURES for k in keys) or len(keys) != len(set(keys))
            or type(count) is not int or not 1 <= count <= len(keys)):
        raise ValueError("Invalid PSI thresholds or key features")
    return config


def decide(feature_psi: dict[str, float], score_psi: float | None = None, *,
           config_path: Path = CONFIG) -> dict:
    config = load_thresholds(config_path)

    def detail(value):
        if not isfinite(value) or value < 0:
            raise ValueError("Expected finite non-negative PSI")
        level = "none" if value < config["moderate"] else "moderate"
        if value > config["significant"]:
            level = "significant"
        return {"psi": float(value), "level": level}

    if set(feature_psi) != set(FEATURES):
        raise ValueError("Expected PSI for every model feature and no other columns")
    features = {key: detail(value) for key, value in feature_psi.items()}
    score = None if score_psi is None else detail(score_psi)
    flagged = [key for key in config["key_features"] if features[key]["level"] == "significant"]
    reasons = []
    if len(flagged) >= config["min_features"]:
        reasons.append("key_features")
    if score is not None and score["level"] == "significant":
        reasons.append("score")
    return {
        "drift": bool(reasons), "reasons": reasons or ["criteria_not_met"],
        "features": features, "significant_keys": flagged,
        "significant_features": [k for k, v in features.items() if v["level"] == "significant"],
        "score": score, "score_available": score is not None, "thresholds": config,
    }


def check_drift(reference: pd.DataFrame, current: pd.DataFrame, *,
                reference_scores=None, current_scores=None, config_path: Path = CONFIG) -> dict:
    """Scores, if supplied, must follow the exact row order of the two input frames."""
    for frame in (reference, current):
        if not frame.columns.is_unique or not {"user_id", *FEATURES}.issubset(frame):
            raise ValueError("Missing or repeated input columns")
        if frame["user_id"].isna().any() or not frame["user_id"].is_unique:
            raise ValueError("Missing or repeated user_id")
    if reference["user_id"].isin(current["user_id"]).any():
        raise ValueError("Reference and Current overlap")
    reference, current = validate_features(reference), validate_features(current)
    score_psi = None
    if reference_scores is not None or current_scores is not None:
        scores = []
        for sample, values in ((reference, reference_scores), (current, current_scores)):
            array = np.asarray(values, dtype=float)
            if array.shape != (len(sample),) or not np.isfinite(array).all():
                raise ValueError("Provide one finite score per row of both samples")
            scores.append(array)
        score_psi = psi(*scores)
    values = {name: psi(reference[name], current[name], categorical=name in CATEGORICAL)
              for name in FEATURES}
    result = decide(values, score_psi, config_path=config_path)
    # Label drift is a separate diagnostic and never contributes a model feature vote.
    result["target_psi"] = None
    if "default" in reference and "default" in current:
        if not all(frame["default"].isin([0, 1]).all() for frame in (reference, current)):
            raise ValueError("Expected binary labels")
        result["target_psi"] = psi(reference["default"], current["default"], categorical=True)
    result.update(reference_size=len(reference), current_size=len(current))
    return result


def run(scenario: str = "none", intensity: float = 0, *, raw_path: Path = RAW,
        output_root: Path = Path("."), run_date: str | None = None,
        random_state: int = SEED, config_path: Path = CONFIG, bootstrap: int = 0,
        reference_scores=None, current_scores=None) -> dict:
    """Persist clean splits and a dated report. Pass scores in post-scenario row order."""
    day = datetime.now(timezone.utc).date() if run_date is None else date.fromisoformat(run_date)
    parts = split_data(load_data(raw_path), random_state)
    reference, current = parts["reference"], parts["current"]
    shifted = apply_drift(current, scenario, intensity, random_state=random_state)
    report = check_drift(reference, shifted, config_path=config_path,
                         reference_scores=reference_scores, current_scores=current_scores)
    report.update(date=day.isoformat(), scenario=scenario, intensity=float(intensity),
                  random_state=random_state, current_default_rate=float(shifted["default"].mean()))
    if bootstrap:
        report["calibration"] = calibrate(reference, len(shifted), repeats=bootstrap,
                                          random_state=random_state)
    return save_batch(parts, report, Path(output_root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-path", type=Path, default=RAW)
    parser.add_argument("--output-root", type=Path, default=Path("."))
    parser.add_argument("--config-path", type=Path, default=CONFIG)
    parser.add_argument("--run-date")
    parser.add_argument("--random-state", type=int, default=SEED)
    parser.add_argument("--scenario", default="none")
    parser.add_argument("--intensity", type=float, default=0)
    parser.add_argument("--bootstrap", type=int, default=0)
    result = run(**vars(parser.parse_args()))
    print(json.dumps({key: result[key] for key in ("date", "scenario", "drift", "significant_keys")}))
