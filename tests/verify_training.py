"""Check two trusted local runs in a fresh process, without a PyCaret session."""

import argparse
import json
from collections import Counter

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

CANDIDATES = {"lr", "rf", "et", "catboost", "lightgbm", "xgboost"}


def verify(client, run_id, report):
    run = client.get_run(run_id)
    params, metrics = run.data.params, run.data.metrics
    assert run.info.status == "FINISHED" and "mlflow.parentRunId" not in run.data.tags
    assert {"session_id", "version", "sha256", "scenario", "intensity", "threshold",
            "algorithm", "variant", "reason", "budget_time", "features"} <= params.keys()
    assert {"schema.json", "comparison.csv", "original.json", "tuned.json", "threshold.json",
            "model"} <= {a.path for a in client.list_artifacts(run_id)}
    assert {"model/MLmodel", "model/requirements.txt", "model/input_example.json"} <= {
        a.path for a in client.list_artifacts(run_id, "model")}
    comparison = pd.read_csv(client.download_artifacts(run_id, "comparison.csv"), index_col=0)
    assert set(comparison.index) == CANDIDATES
    assert comparison.index[0] == params["algorithm"]
    children = client.search_runs([run.info.experiment_id],
                                  f"tags.mlflow.parentRunId = '{run_id}'")
    assert all(r.info.status == "FINISHED" for r in children)
    assert Counter(r.data.tags["Source"] for r in children) == {
        "compare_models": 6, "create_model": 3, "tune_model": 1, "finalize_model": 1}
    model = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
    # These imports must also work from packaged code when PYTHONPATH is empty.
    from src.training.data import DTYPES, inputs, partition, training_data
    from src.training.metrics import interval

    assert model.metadata.signature.inputs.input_names() == list(DTYPES)
    assert model.metadata.signature.outputs.input_names() == ["probability", "prediction"]
    assert model.metadata.metadata["threshold"] == float(params["threshold"])
    for label in [*comparison.index[:3], "tuned", "cv"]:
        for metric in ("f1", "auc"):
            key = f"{label}_{metric}_"
            values = [metrics[key + str(i)] for i in range(5)]
            for suffix, value in interval(values).items():
                np.testing.assert_allclose(value, metrics[key + suffix], atol=1e-10)
    data, meta = training_data(report, "reference", params["version"])
    assert params["sha256"] == meta["sha256"] and params["sample"] == "reference"
    _, _, holdout, _ = partition(data, int(params["session_id"]))
    y = holdout["default"]
    x = inputs(holdout)
    result = model.predict(x)
    scores = result["probability"]
    assert len(result) == len(x) and np.isfinite(scores).all() and scores.between(0, 1).all()
    np.testing.assert_array_equal(result.prediction, scores >= float(params["threshold"]))
    np.testing.assert_allclose(metrics["holdout_auc"], roc_auc_score(y, scores))
    np.testing.assert_allclose(metrics["holdout_f1"], f1_score(y, result.prediction, pos_label=1))
    np.testing.assert_allclose(metrics["holdout_f1_at_05"], f1_score(y, scores >= .5))
    reversed_x = x.iloc[::-1].assign(user_id=99)
    pd.testing.assert_frame_equal(model.predict(reversed_x), result.iloc[::-1])
    current, _ = training_data(report, "current", params["version"])
    current = inputs(current)
    current["LIMIT_BAL"] += .25
    current_scores = model.predict(current).probability
    assert len(current_scores) == len(current) and current_scores.between(0, 1).all()
    print("CHECK", run_id, "holdout", len(x), "current", len(current), "children", len(children))
    return params, metrics, comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report")
    parser.add_argument("run_ids", nargs=2)
    args = parser.parse_args()
    if len(set(args.run_ids)) != 2:
        parser.error("Provide two distinct training runs")
    client = mlflow.MlflowClient()
    (p, m, c), (p2, m2, c2) = [verify(client, rid, args.report) for rid in args.run_ids]
    for key in ("session_id", "version", "sha256", "algorithm", "variant", "threshold"):
        assert p[key] == p2[key], key
    assert m.keys() == m2.keys()
    delta = max(abs(m[k] - m2[k]) for k in m if not k.startswith("seconds_"))
    assert delta <= 1e-3
    pd.testing.assert_frame_equal(c.drop(columns="TT (Sec)"), c2.drop(columns="TT (Sec)"),
                                  atol=.001, rtol=0)
    print("CHECK", json.dumps(dict(max_delta=delta, algorithm=p["algorithm"],
                                   threshold=p["threshold"], f1=m["holdout_f1"],
                                   auc=m["holdout_auc"])))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run verification without Python optimization")
    main()
