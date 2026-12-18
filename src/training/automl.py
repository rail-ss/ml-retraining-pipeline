"""PyCaret selection and diagnostics on one fixed, group-disjoint CV plan."""

import numpy as np
from sklearn.base import clone

from src.training.metrics import choose_variant, interval, probability

CANDIDATES = ("lr", "rf", "et", "lightgbm", "catboost", "xgboost")
BUDGET = 7
# Three bounded configurations per family, without large default search spaces.
GRIDS = {
    "lr": {"C": [.05, .2, 5.]},
    "rf": {"min_samples_leaf": [2, 5, 10]},
    "et": {"min_samples_leaf": [2, 5, 10]},
    "lightgbm": {"num_leaves": [7, 15, 23]},
    "catboost": {"depth": [4, 5, 6], "iterations": [300]},
    "xgboost": {"max_depth": [2, 3, 4]},
}


def fold_metrics(table):
    rows = table.drop(index=["Mean", "Std"], errors="ignore")
    if list(map(str, rows.index)) != list("01234"):
        raise ValueError("Expected five validation rows from PyCaret")
    result = {}
    for key in ("F1", "AUC"):
        values = rows[key].to_numpy(dtype=float)
        if not ((values >= 0) & (values <= 1)).all():
            raise ValueError("Invalid CV scores")
        result.update({f"{key.lower()}_{i}": v for i, v in enumerate(values)})
        result.update({f"{key.lower()}_{k}": v for k, v in interval(values).items()})
    return result


def compare(exp, folds):
    available = exp.models()
    missing = set(CANDIDATES).difference(available.index)
    if missing:
        raise RuntimeError(f"Missing PyCaret estimators {sorted(missing)}. Check pinned packages.")
    top = exp.compare_models(include=list(CANDIDATES), sort="F1", n_select=3, fold=folds,
                             budget_time=BUDGET, errors="raise", round=10, verbose=False)
    table = exp.pull().copy()
    skipped = set(CANDIDATES).difference(table.index)
    if skipped or len(top) != 3:
        raise RuntimeError(f"Incomplete comparison (budget {BUDGET} min): {sorted(skipped)}")
    if not np.isfinite(table[["F1", "AUC"]].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite comparison")
    return top, table


def select(exp, folds, top, ranking):
    results = {}
    for name, model in zip(ranking, top):
        exp.create_model(clone(model), fold=folds, round=10, verbose=False)
        results[name] = fold_metrics(exp.pull().copy())
    best = ranking[0]
    tuned = exp.tune_model(clone(top[0]), fold=folds, optimize="F1", n_iter=3,
                           custom_grid=GRIDS[best], choose_better=False, round=10, verbose=False)
    results["tuned"] = fold_metrics(exp.pull().copy())
    variant = choose_variant(results[best]["f1_mean"], results["tuned"]["f1_mean"])
    return tuned, variant, results


def out_of_fold(exp, model, folds):
    x, y = exp.X_train, exp.y_train
    scores = np.full(len(y), np.nan)
    for train, valid in folds.split():
        # Clone the entire transformation chain, dropping any setup-time fit.
        pipeline = clone(exp.pipeline)
        pipeline.steps.append(("classifier", clone(model)))
        pipeline.fit(x.iloc[train], y.iloc[train])
        if np.isfinite(scores[valid]).any():
            raise ValueError("Repeated OOF prediction")
        scores[valid] = probability(pipeline, x.iloc[valid])
    if not np.isfinite(scores).all():
        raise ValueError("Incomplete OOF coverage")
    return scores
