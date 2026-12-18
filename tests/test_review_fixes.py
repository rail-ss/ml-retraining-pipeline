"""Failure injection, public input schema and drift decision regressions."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.prepare import CATEGORICAL, FEATURES, STATUS, clean_data, split_data
from src.data.scenarios import apply_drift
from src.drift import storage
from src.drift.check import check_drift
from src.drift.psi import psi

DAY = "2026-12-18"


@pytest.fixture
def data():
    rows = np.arange(500)
    df = pd.DataFrame({name: rows + 1 for name in FEATURES})
    for name in STATUS:
        df[name] = rows % 5 - 2
    df["BILL_AMT1"] -= 10
    return clean_data(df.assign(ID=rows, AGE=20 + rows % 40, EDUCATION=rows % 4 + 1,
                                MARRIAGE=rows % 3 + 1, SEX=1,
                                **{"default payment next month": rows % 5 == 0}))


def publish(root, parts, seed):
    return storage.save_batch(parts, {"date": DAY, "random_state": seed}, root)


def assert_snapshot(root, expected, report):
    parts, actual = storage.load_batch(root, DAY)
    assert actual == report
    assert pd.concat(parts.values()).user_id.is_unique
    folder = root / "data/processed" / report["dataset"]["version"]
    for name in storage.NAMES:
        pd.testing.assert_frame_equal(parts[name], expected[name])
        content = (folder / f"{name}.csv").read_bytes()
        assert hashlib.sha256(content).hexdigest() == actual["dataset"]["sha256"][name]


@pytest.mark.parametrize("stage", [*storage.NAMES, "report", "replace", "interrupt"])
def test_failed_publication_preserves_snapshot_and_allows_retry(data, tmp_path, monkeypatch, stage):
    old, new = split_data(data, 42), split_data(data, 7)
    first = publish(tmp_path, old, 42)
    path = tmp_path / "reports" / f"drift_{DAY}.json"
    original = path.read_bytes()

    def deny(*args, **kwargs):
        raise PermissionError("locked")

    def interrupt(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        if stage in storage.NAMES:
            patch.setattr(new[stage], "to_csv", deny)
        elif stage == "report":
            patch.setattr(json, "dump", deny)
        else:
            patch.setattr(Path, "replace", interrupt if stage == "interrupt" else deny)
        with pytest.raises(KeyboardInterrupt if stage == "interrupt" else PermissionError):
            publish(tmp_path, new, 7)
    assert path.read_bytes() == original
    assert_snapshot(tmp_path, old, first)
    second = publish(tmp_path, new, 7)
    assert first["dataset"]["version"] != second["dataset"]["version"]
    assert_snapshot(tmp_path, new, second)


def test_reader_pins_version_during_publication(tmp_path, data, monkeypatch):
    old, new = split_data(data, 42), split_data(data, 7)
    first = publish(tmp_path, old, 42)
    read = Path.read_bytes
    versions = []

    def racing_read(path):
        if path.name == "current.csv" and not versions:
            versions.append(None)
            versions[0] = publish(tmp_path, new, 7)
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", racing_read)
    assert_snapshot(tmp_path, old, first)
    assert_snapshot(tmp_path, new, versions[0])


def test_real_directory_conflict_on_second_file(tmp_path, data, monkeypatch):
    old, new = split_data(data), split_data(data, 7)
    first = publish(tmp_path, old, 42)
    write = new["reference"].to_csv

    def create_obstacle(stream, **kwargs):
        write(stream, **kwargs)
        Path(stream.name).with_name("current.csv").mkdir()

    with monkeypatch.context() as patch:
        patch.setattr(new["reference"], "to_csv", create_obstacle)
        with pytest.raises(OSError):
            publish(tmp_path, new, 7)
    assert_snapshot(tmp_path, old, first)
    assert_snapshot(tmp_path, new, publish(tmp_path, new, 7))


def test_mixed_or_unversioned_files_are_rejected(tmp_path, data):
    parts = split_data(data)
    report = publish(tmp_path, parts, 42)
    folder = tmp_path / "data/processed" / report["dataset"]["version"]
    split_data(data, 7)["current"].to_csv(folder / "current.csv", index=False)
    with pytest.raises(ValueError, match="Checksum"):
        storage.load_batch(tmp_path, DAY)
    path = tmp_path / "reports" / f"drift_{DAY}.json"
    path.write_text(json.dumps({"date": DAY}))
    with pytest.raises(ValueError, match="version"):
        storage.load_batch(tmp_path, DAY)
    with pytest.raises(ValueError, match="user_id"):
        publish(tmp_path, {**parts, "current": parts["reference"]}, 42)


@pytest.mark.parametrize("dtype", [str, "string", "Int64", "category", float])
def test_equivalent_codes_on_either_side(data, dtype):
    parts = split_data(data)
    ref, cur = parts["reference"], parts["current"]
    baseline = check_drift(ref, cur)
    for names in (("PAY_0", "PAY_2", "PAY_3"), CATEGORICAL):
        converted = cur.astype(dict.fromkeys(names, dtype))
        before = converted.copy()
        assert check_drift(ref, converted) == baseline
        assert check_drift(ref.astype(dict.fromkeys(names, dtype)), cur) == baseline
        pd.testing.assert_frame_equal(converted, before)


@pytest.mark.parametrize("name", CATEGORICAL)
def test_named_categories_preserve_distinctions(name):
    ref = pd.Series([1, 1, 2], name=name)
    assert psi(ref, pd.Series([" 1 ", "+1.0", "02"], name=name)) == 0
    assert psi(ref, pd.Series(["1", "3", "3"], name=name)) > 0
    assert psi(["01"], ["1"], categorical=True) > 0


@pytest.mark.parametrize("column,bad", [
    ("PAY_0", "1.5"), ("PAY_2", True), ("PAY_3", -3), ("PAY_4", "1e0"),
    ("PAY_5", pd.NA), ("PAY_6", "10"), ("PAY_0", 2**64 - 1),
    ("EDUCATION", 0), ("MARRIAGE", "4"),
    ("AGE", -2), ("AGE", 44.5), ("LIMIT_BAL", 0), ("PAY_AMT1", -1),
    ("BILL_AMT1", np.inf),
])
def test_check_validates_both_frames(data, column, bad):
    parts = split_data(data)
    ref, cur = parts["reference"], parts["current"]
    with pytest.raises(ValueError):
        check_drift(ref, cur.assign(**{column: bad}))
    with pytest.raises(ValueError):
        check_drift(ref.assign(**{column: bad}), cur)


def test_unseen_valid_codes_and_scaled_amounts(data):
    parts = split_data(data)
    ref, cur = parts["reference"], parts["current"]
    shifted = apply_drift(cur, "limit_shift", .035).assign(PAY_0="9")
    assert check_drift(ref, shifted)["features"]["PAY_0"]["level"] == "significant"


@pytest.mark.parametrize("keys,score,expected", [
    (0, None, ["criteria_not_met"]), (2, None, ["criteria_not_met"]),
    (3, None, ["key_features"]), (3, 0., ["key_features"]),
    (2, 1., ["score"]), (3, 1., ["key_features", "score"]),
])
def test_score_and_votes_are_independent(data, keys, score, expected):
    cur = data.assign(user_id="other-" + data.user_id, default=1)
    for name in STATUS[:keys]:
        cur[name] = "9"
    scores = {} if score is None else dict(reference_scores=np.zeros(len(data)),
                                          current_scores=np.full(len(cur), score))
    result = check_drift(data, cur, **scores)
    assert result["target_psi"] > .2
    assert result["reasons"] == expected
    assert result["drift"] is (expected != ["criteria_not_met"])
    assert result["score_available"] is (score is not None)


def test_crossing_a_cut_can_reduce_psi():
    # One value crosses from an overrepresented interval into the deficient one.
    ref = [10, 10, 20, 20]
    cur = np.array([4, 5, 9.7, 12])
    assert psi(ref, cur * 1.03, bins=2) > psi(ref, cur * 1.04, bins=2) == 0
