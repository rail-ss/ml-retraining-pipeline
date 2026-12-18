"""Reference-fitted partitions shared by point estimates and null simulations."""

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from src.data.prepare import CATEGORICAL, FEATURES, SEED, category_codes, validate_seed

EPSILON = 1e-6


def _series(values):
    if np.ndim(values) != 1:
        raise ValueError("Expected a one-dimensional sample")
    series = pd.Series(values, copy=False)
    if series.empty or series.isna().any():
        raise ValueError("PSI needs non-empty samples without missing values")
    if series.isin([np.inf, -np.inf]).any():
        raise ValueError("PSI requires finite values")
    return series


def _codes(reference, current, bins, categorical):
    if type(bins) is not int or bins < 2:
        raise ValueError("bins must be an integer >= 2")
    ref, cur = _series(reference), _series(current)
    if categorical is None:
        categorical = ref.name in CATEGORICAL or not is_numeric_dtype(ref)
    if categorical:
        if ref.name in CATEGORICAL or cur.name in CATEGORICAL:
            ref, cur = category_codes(ref), category_codes(cur)
        codes, _ = pd.factorize(pd.concat([ref, cur], ignore_index=True))
        return codes[:len(ref)], codes[len(ref):]
    if not is_numeric_dtype(ref) or not is_numeric_dtype(cur):
        raise ValueError("Numeric PSI requires numeric samples")
    values = ref.to_numpy(dtype=float)
    other = cur.to_numpy(dtype=float)
    if values.min() == values.max():
        # A constant Reference has no interior cuts. Separate equal vs changed.
        return np.zeros(len(values), dtype=int), (other != values[0]).astype(int)
    # Empirical quantiles are observed values, avoiding empty interpolated bins.
    cuts = np.unique(np.quantile(values, np.arange(1, bins) / bins, method="inverted_cdf"))
    # Right-closed intervals. If every quantile equals the maximum, retain
    # a split immediately before that mass instead of collapsing to a single bin.
    if cuts.size == 1 and cuts[0] == values.max():
        cuts = np.nextafter(cuts, -np.inf)
    else:
        cuts = cuts[cuts < values.max()]
    return np.searchsorted(cuts, values), np.searchsorted(cuts, other)


def _shares(codes, size):
    shares = np.bincount(codes, minlength=size) / len(codes)
    shares[shares == 0] = EPSILON
    return shares / shares.sum()


def _distance(p, q):
    return float(np.sum((q - p) * np.log(q / p)))


def psi(reference, current, bins: int = 10, *, categorical: bool | None = None) -> float:
    """Compare distributions with the same right-closed bins or union of categories."""
    ref, cur = _codes(reference, current, bins, categorical)
    size = int(max(ref.max(), cur.max())) + 1
    return _distance(_shares(ref, size), _shares(cur, size))


def calibrate(reference: pd.DataFrame, current_size: int, *, repeats: int = 1000,
              random_state: int = SEED, bins: int = 10) -> dict:
    """Resample whole rows only from Reference, keeping its empirical bins fixed."""
    if type(repeats) is not int or repeats < 2 or type(current_size) is not int or current_size < 1:
        raise ValueError("Expected at least two replicates and a positive sample size")
    validate_seed(random_state)
    rng = np.random.default_rng(random_state)
    encoded = {}
    for name in FEATURES:
        values = reference[name]
        codes, _ = _codes(values, values, bins, name in CATEGORICAL)
        encoded[name] = codes, _shares(codes, int(codes.max()) + 1)
    maxima = np.empty(repeats)
    for i in range(repeats):
        rows = rng.integers(len(reference), size=current_size)
        maxima[i] = max(_distance(p, _shares(codes[rows], len(p))) for codes, p in encoded.values())
    return {"repeats": repeats, "random_state": random_state, "current_size": current_size,
            "bins": bins, "max_psi_p95": float(np.quantile(maxima, 0.95)),
            "max_psi_p99": float(np.quantile(maxima, 0.99))}
