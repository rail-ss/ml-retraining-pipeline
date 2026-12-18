"""Binary metrics, fold summaries and deterministic OOF threshold selection."""

import numpy as np
from scipy.stats import t
from sklearn.metrics import f1_score, roc_auc_score


def interval(values) -> dict:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Need at least two finite fold scores")
    mean, std = float(x.mean()), float(x.std(ddof=1))
    # Approximation only: CV folds have overlapping training sets.
    width = t.ppf(.975, len(x) - 1) * std / np.sqrt(len(x))
    return dict(mean=mean, std=std, low=mean - width, high=mean + width)


def probability(model, features):
    classes = list(model.classes_)
    if len(classes) != 2 or set(classes) != {0, 1}:
        raise ValueError("Expected binary classes 0, 1")
    proba = np.asarray(model.predict_proba(features))
    if (proba.shape != (len(features), 2) or not np.isfinite(proba).all()
            or (proba < 0).any() or (proba > 1).any()
            or not np.allclose(proba.sum(axis=1), 1)):
        raise ValueError("Invalid probabilities")
    return proba[:, classes.index(1)].astype(float)


def choose_threshold(y, scores):
    grid = np.arange(1, 100) / 100
    curve = [float(f1_score(y, scores >= cut, pos_label=1)) for cut in grid]
    # Ties prefer the smallest distance to 0.50, then the smaller threshold.
    best = max(range(len(grid)), key=lambda i: (curve[i], -abs(i - 49)))
    return float(grid[best]), dict(threshold=grid.tolist(), f1=curve)


def evaluate(y, scores, threshold):
    return dict(auc=float(roc_auc_score(y, scores)),
                f1_at_05=float(f1_score(y, scores >= .5, pos_label=1)),
                f1=float(f1_score(y, scores >= threshold, pos_label=1)))


def choose_variant(before, after):
    if not np.isfinite([before, after]).all():
        raise ValueError("Missing CV F1")
    return "tuned" if after > before else "original"
