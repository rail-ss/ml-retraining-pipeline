"""One PyCaret setup run owns the deployable model and all selection evidence."""

import os
from time import perf_counter

import mlflow
import numpy as np
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from src.data.prepare import CATEGORICAL, FEATURES, SEED
from src.training.automl import BUDGET, CANDIDATES, GRIDS, compare, out_of_fold, select
from src.training.data import FOLDS, NUMERIC, partition, training_data
from src.training.features import credit_history
from src.training.metrics import choose_threshold, evaluate
from src.training.model import log_pipeline, predict

EXPERIMENT = "credit-default-training"


def _metrics(prefix, values):
    mlflow.log_metrics({f"{prefix}_{name}": float(value) for name, value in values.items()})


def _track_split(meta, samples, folds):
    for name, sample in samples.items():
        meta[name + "_rows"] = len(sample)
        meta[name + "_defaults"] = int(sample["default"].sum())
    meta["fold_rows"] = np.bincount(folds.test_fold).tolist()
    mlflow.log_params(meta)


def same_rows(x_train, y_train, train) -> bool:
    """True if PyCaret kept the rows, their order and their values.

    setup stores features downcast (float32, int8), so non-integer amounts, e.g. after
    limit_shift, are compared at float32 precision. An integer storage type must hold
    every value exactly: truncated fractions or overflow fail, as do other float types.
    """
    if list(x_train.columns) != list(FEATURES):
        return False
    expected = train[list(FEATURES)].astype(x_train.dtypes.to_dict())
    for f in FEATURES:
        stored = x_train[f].dtype
        if np.issubdtype(stored, np.integer):
            if not np.array_equal(expected[f].to_numpy(dtype=float),
                                  train[f].to_numpy(dtype=float)):
                return False
        elif stored not in (np.float32, np.float64):
            return False
    return (np.array_equal(x_train.to_numpy(), expected.to_numpy())
            and np.array_equal(y_train.to_numpy(), train["default"].to_numpy()))


def _train(data_path, run_name, sample, version, session_id, started):
    from pycaret.classification import ClassificationExperiment

    timings = {}
    last = started

    def mark(name):
        nonlocal last
        now = perf_counter()
        timings[f"seconds_{name}"] = now - last
        last = now

    frame, meta = training_data(data_path, sample, version)
    train, reserve, holdout, cv = partition(frame, session_id)
    mark("prepare")
    setup = dict(target="default", session_id=session_id, fold_strategy="stratifiedkfold",
                 fold=FOLDS, log_experiment=True, experiment_name=EXPERIMENT,
                 numeric_features=NUMERIC, categorical_features=list(CATEGORICAL),
                 verbose=False, html=False, n_jobs=1, normalize=True, memory=False,
                 system_log=False, imputation_type=None, index=False)
    exp = ClassificationExperiment()
    exp.setup(data=train, test_data=reserve, **setup, custom_pipeline_position=0,
              custom_pipeline=[("history", FunctionTransformer(credit_history))])
    # PyCaret starts its own setup run even if a run already exists.
    parent = mlflow.active_run()
    if parent is None or parent.data.tags.get("mlflow.parentRunId"):
        raise RuntimeError("Missing PyCaret setup run")
    run_id = parent.info.run_id
    mlflow.set_tag("mlflow.runName", run_name)
    mlflow.log_params(setup)
    mlflow.log_params(dict(custom_pipeline="credit_history", custom_pipeline_position=0))
    mlflow.log_params(dict(candidates=list(CANDIDATES), budget_time=BUDGET, sort="F1",
                           n_select=3, cv="StratifiedGroupKFold / PredefinedSplit",
                           n_iter=3, features=list(FEATURES), threshold_grid="0.01:0.01:0.99"))
    _track_split(meta, dict(source=frame, train=train, reserve=reserve, holdout=holdout), cv)
    if not same_rows(exp.X_train, exp.y_train, train):
        raise RuntimeError("PyCaret reordered training data")
    mark("setup")

    top, table = compare(exp, cv)
    mlflow.log_text(table.to_csv(index_label="algorithm"), "comparison.csv")
    mark("compare")
    best = table.index[0]
    tuned, variant, results = select(exp, cv, top, list(table.index[:3]))
    chosen = tuned if variant == "tuned" else top[0]
    reason = "CV F1 improved" if variant == "tuned" else "No strict CV F1 improvement"
    for label, metrics in results.items():
        _metrics(label, metrics)
    selected_cv = results["tuned" if variant == "tuned" else best]
    _metrics("cv", selected_cv)
    mlflow.log_params(dict(algorithm=best, variant=variant, reason=reason, grid=GRIDS[best]))
    for name, estimator in (("original", top[0]), ("tuned", tuned)):
        mlflow.log_dict({k: repr(v) for k, v in estimator.get_params().items()}, name + ".json")
    mark("tune_and_folds")

    scores = out_of_fold(exp, chosen, cv)
    for i, (_, valid) in enumerate(cv.split()):
        check = evaluate(exp.y_train.iloc[valid], scores[valid], .5)
        if not np.isclose(check["auc"], selected_cv[f"auc_{i}"], rtol=0, atol=1e-8):
            raise ValueError("PyCaret AUC differs from held-out positive probabilities")
    threshold, curve = choose_threshold(exp.y_train, scores)
    _metrics("oof", evaluate(exp.y_train, scores, threshold))
    mlflow.log_dict(curve, "threshold.json")
    mlflow.log_param("threshold", threshold)
    mark("oof")

    final = exp.finalize_model(chosen)
    actual = predict(final, holdout, threshold)
    _metrics("holdout", evaluate(holdout["default"], actual["probability"], threshold))
    mark("finalize_evaluate")
    if mlflow.active_run().info.run_id != run_id:
        raise RuntimeError("Unexpected active run after finalization")
    log_pipeline(exp, final, threshold)
    mark("log_model")
    loaded = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
    restored = loaded.predict(holdout[list(FEATURES)])
    np.testing.assert_allclose(actual.probability, restored.probability, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(actual.prediction, restored.prediction)
    mark("reload")
    mlflow.log_metrics(dict(timings, seconds_total=perf_counter() - started))
    return run_id


def retrain(data_path, run_name, *, sample="reference", version=None, session_id=SEED) -> str:
    """Train from a dated drift report. Return the finished MLflow setup run ID."""
    started = perf_counter()
    if not isinstance(run_name, str) or not run_name.strip():
        raise ValueError("Expected a run name")
    if (not os.getenv("MLFLOW_TRACKING_URI", "").startswith(("http://", "https://"))
            or mlflow.active_run() is not None):
        raise RuntimeError("Need a tracking server and no active run")
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(EXPERIMENT)
    try:
        with threadpool_limits(limits=1):
            run_id = _train(data_path, run_name, sample, version, session_id, started)
    except BaseException:
        while mlflow.active_run() is not None:
            mlflow.end_run(status="FAILED")
        raise
    mlflow.end_run()
    return run_id
