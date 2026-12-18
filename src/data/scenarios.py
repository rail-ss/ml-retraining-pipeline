"""Controlled changes to Current only. Intensities have scenario-specific units."""

from math import ceil, floor, isfinite
from numbers import Real

import numpy as np
import pandas as pd

from .prepare import BILLS, SEED, validate_seed


def _resample_target(df, rate, seed):
    """Keep the increasing class and subsample its complement without replacement."""
    if not 0 < rate < 1 or set(df["default"]) != {0, 1}:
        raise ValueError("class_balance needs both classes and a target share in (0, 1)")
    y = df["default"].to_numpy()
    keep = int(rate >= y.mean())
    fixed = np.flatnonzero(y == keep)
    pool = np.flatnonzero(y != keep)
    desired = rate if keep else 1 - rate
    exact = len(fixed) * (1 - desired) / desired
    candidates = {min(len(pool), n) for n in (floor(exact), ceil(exact))}
    count = min(candidates, key=lambda n: (abs(len(fixed) / (len(fixed) + n) - desired), -n))
    if not count:
        raise ValueError("Requested balance would remove an entire class")
    sampled = np.random.default_rng(seed).permutation(pool)[:count]
    return df.iloc[np.sort(np.concatenate([fixed, sampled]))].reset_index(drop=True)


def apply_drift(df: pd.DataFrame, scenario: str, intensity: float, *,
                random_state: int = SEED) -> pd.DataFrame:
    """Return a copy. Units are years, relative increase or desired default rate."""
    validate_seed(random_state)
    if df.empty:
        raise ValueError("Empty Current")
    if isinstance(intensity, bool) or not isinstance(intensity, Real) or not isfinite(intensity):
        raise ValueError("Expected finite numeric intensity")
    if scenario == "class_balance":
        return _resample_target(df, intensity, random_state)
    result = df.copy(deep=True)
    if scenario == "none":
        if intensity != 0:
            raise ValueError("Use zero intensity for none")
    elif scenario == "age_shift":
        if not float(intensity).is_integer() or not 0 <= intensity <= 120:
            raise ValueError("Expected non-negative whole years")
        result["AGE"] = result["AGE"].astype(float) + intensity
        if not result["AGE"].between(0, 120).all():
            raise ValueError("Shifted age outside [0, 120]")
        result["AGE"] = result["AGE"].astype(df["AGE"].dtype)
    elif scenario == "limit_shift":
        if not 0 <= intensity <= 1:
            raise ValueError("Expected a relative increase between 0 and 1")
        for column in ("LIMIT_BAL", *BILLS):
            result[column] = df[column] * (1.0 + intensity)
            if not np.isfinite(result[column]).all():
                raise ValueError("Non-finite shifted amount")
    else:
        raise ValueError(f"Unknown drift scenario: {scenario}")
    return result
