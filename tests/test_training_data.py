import numpy as np
import pandas as pd
import pytest

from src.data.prepare import FEATURES
from src.drift.storage import save_batch
from src.training.data import DTYPES, grouped_folds, inputs, partition, training_data


@pytest.fixture
def sample():
    frame = pd.DataFrame(1, index=range(500), columns=FEATURES)
    frame["AGE"] = 34
    frame["LIMIT_BAL"] = np.arange(len(frame)) + 1001
    frame["default"] = np.arange(len(frame)) % 3 == 0
    frame["default"] = frame["default"].astype(int)
    frame["user_id"] = frame.index
    frame["SEX"] = 2
    return frame


def test_features_and_types(sample):
    result = inputs(sample.assign(ID=7, extra=5))
    assert tuple(result.columns) == FEATURES
    assert result.dtypes.astype(str).to_dict() == DTYPES
    assert result["LIMIT_BAL"].dtype == np.float64
    assert not {"ID", "SEX", "extra", "user_id", "default"}.intersection(result)


@pytest.mark.parametrize("column,value", [("AGE", 15), ("LIMIT_BAL", np.inf),
                                           ("PAY_AMT1", -1), ("EDUCATION", 1.2)])
def test_bad_input(sample, column, value):
    with pytest.raises(ValueError):
        inputs(sample.assign(**{column: value}))


def test_missing_input(sample):
    with pytest.raises(ValueError):
        inputs(sample.drop(columns="PAY_0"))


def publish(root, sample):
    data = dict(reference=sample.iloc[:250], current=sample.iloc[250:400], ab=sample.iloc[400:])
    return save_batch(data, dict(date="2026-12-18", scenario="limit_shift", intensity=.35,
                                 random_state=42), root)["dataset"]


def test_version_and_shift(tmp_path, sample):
    dataset = publish(tmp_path, sample)
    path = tmp_path / "reports/drift_2026-12-18.json"
    reference, meta = training_data(path, "reference", dataset["version"])
    assert meta["sha256"] == dataset["sha256"]["reference"]
    assert not meta["drift_applied"] and reference.LIMIT_BAL.iloc[0] == 1001
    current, meta = training_data(path, "current", None)
    assert meta["drift_applied"] and current.LIMIT_BAL.iloc[0] == pytest.approx(1251 * 1.35)
    with pytest.raises(ValueError, match="version"):
        training_data(path, "reference", "other")
    with pytest.raises(ValueError, match="Only"):
        training_data(path, "ab", None)
    csv = tmp_path / "data/processed" / dataset["version"] / "reference.csv"
    csv.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checksum"):
        training_data(path, "reference", None)


def test_grouped_split_and_folds(sample):
    sample.loc[1:12, "LIMIT_BAL"] = 1001
    train, reserve, independent, folds = partition(sample, 42)
    again = partition(sample, 42)
    for left, right in zip([train, reserve, independent], again):
        pd.testing.assert_frame_equal(left, right)
    np.testing.assert_array_equal(folds.test_fold, again[-1].test_fold)
    parts = [reserve, independent] + [train.iloc[v] for _, v in folds.split()]
    assert len(parts) == 7
    merged = pd.concat(parts)
    assert len(merged) == merged.user_id.nunique() == len(sample)
    assert sum(part.LIMIT_BAL.nunique() for part in parts) == sample.LIMIT_BAL.nunique()
    assert all(set(part.default) == {0, 1} for part in parts)


def test_single_class_cv(sample):
    with pytest.raises(ValueError):
        grouped_folds(sample.assign(default=0), 42)
