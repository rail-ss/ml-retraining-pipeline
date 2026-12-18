from types import SimpleNamespace
from unittest.mock import Mock

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.data.prepare import FEATURES
from src.training import run
from src.training.automl import compare
from src.training.data import inputs
from src.training.model import DefaultModel, predict


def test_serialization_and_threshold(tmp_path):
    frame = pd.DataFrame(1, index=[3, 1, 5, 2], columns=FEATURES)
    frame["AGE"] = [20, 22, 32, 35]
    frame["LIMIT_BAL"] = [10.5, 12.5, 14., 18.]
    estimator = LogisticRegression().fit(inputs(frame), [0, 0, 1, 1])
    path = tmp_path / "model.pkl"
    joblib.dump(estimator, path)
    threshold = estimator.predict_proba(inputs(frame))[1, 1]
    model = DefaultModel(threshold)
    model.load_context(SimpleNamespace(artifacts={"pipeline": path}))
    result = model.predict(None, frame.assign(user_id=99))
    pd.testing.assert_frame_equal(result, predict(estimator, frame, threshold))
    assert result.index.equals(frame.index)
    assert result.loc[1, "prediction"] == 1
    assert np.all(result.prediction == (result.probability >= threshold))


def test_unavailable_algorithm():
    exp = Mock()
    exp.models.return_value = pd.DataFrame(index=["lr", "rf", "et", "lightgbm", "xgboost"])
    with pytest.raises(RuntimeError, match="catboost"):
        compare(exp, None)
    exp.compare_models.assert_not_called()


@pytest.fixture
def tracking(monkeypatch):
    client = Mock()
    client.active_run.return_value = None
    monkeypatch.setattr(run, "mlflow", client)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    return client


def test_unreachable_server(monkeypatch, tracking):
    tracking.set_experiment.side_effect = ConnectionError("unavailable")
    train = Mock()
    monkeypatch.setattr(run, "_train", train)
    with pytest.raises(ConnectionError):
        run.retrain("report", "test")
    train.assert_not_called()


def test_training_error_marks_runs_failed(monkeypatch, tracking):
    tracking.active_run.side_effect = [None, "nested", "parent", None]
    monkeypatch.setattr(run, "_train", Mock(side_effect=RuntimeError("fit failed")))
    with pytest.raises(RuntimeError, match="fit failed"):
        run.retrain("report", "test")
    assert tracking.end_run.call_count == 2
    tracking.end_run.assert_called_with(status="FAILED")


def test_returns_run_id(monkeypatch, tracking):
    monkeypatch.setattr(run, "_train", Mock(return_value="f" * 32))
    assert run.retrain("report", "test") == "f" * 32
    tracking.end_run.assert_called_once_with()


def test_no_local_fallback(monkeypatch, tracking):
    monkeypatch.delenv("MLFLOW_TRACKING_URI")
    with pytest.raises(RuntimeError):
        run.retrain("report", "test")
    tracking.set_experiment.assert_not_called()
