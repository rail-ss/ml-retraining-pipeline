"""Unit tests use small fixtures only. Real-data measurements live in verify_psi.py."""

import json
from math import log

import numpy as np
import pandas as pd
import pytest

from src.data.prepare import BILLS, FEATURES, STATUS, clean_data, split_data
from src.data.scenarios import apply_drift
from src.drift import check, storage
from src.drift.psi import calibrate, psi


@pytest.fixture(autouse=True)
def clear_compose_threshold(monkeypatch):
    monkeypatch.delenv("PSI_THRESHOLD", raising=False)


@pytest.fixture
def raw():
    n = 500
    df = pd.DataFrame({name: np.arange(n) + 1 for name in FEATURES})
    df["ID"] = np.arange(n) + 1
    df["AGE"] = np.arange(n) % 40 + 20
    df["SEX"] = 1
    for column in STATUS:
        df[column] = np.arange(n) % 11 - 2
    df["EDUCATION"] = np.resize([0, 1, 5, 6, 3], n)
    df["MARRIAGE"] = np.arange(n) % 4
    df["default payment next month"] = np.arange(n) % 5 == 0
    return df


@pytest.fixture
def parts(raw):
    return split_data(clean_data(raw))


def test_clean_split_and_no_leakage(raw, parts):
    data = clean_data(raw)
    assert set(data["EDUCATION"]) == {1, 3, 4}
    assert set(data["MARRIAGE"]) == {1, 2, 3}
    assert set(data) == {*FEATURES, "SEX", "user_id", "default"}
    assert len(FEATURES) == 22 and not {"ID", "default", "user_id", "SEX"} & set(FEATURES)
    assert [len(x) for x in parts.values()] == [250, 100, 150]
    assert pd.concat(parts.values())["user_id"].is_unique
    for name, split in split_data(clean_data(raw.iloc[::-1])).items():
        pd.testing.assert_frame_equal(split, parts[name])
        assert split["default"].mean() == pytest.approx(0.2)
    assert not parts["current"].equals(split_data(data, 7)["current"])


def test_identical_profiles_stay_together_even_with_different_labels(raw):
    data = clean_data(raw)
    data.loc[1:3, list(FEATURES)] = data.loc[0, list(FEATURES)].to_numpy()
    data.loc[1, "SEX"] = 2
    parts = split_data(data)
    assert sorted(frame.user_id.isin(data.user_id[:4]).sum() for frame in parts.values()) == [0, 0, 4]
    assert [frame["default"].sum() for frame in parts.values()] == [50, 20, 30]


def test_invalid_source(raw):
    with pytest.raises(ValueError):
        clean_data(raw.assign(ID=1))
    with pytest.raises(ValueError):
        clean_data(raw.assign(AGE=np.nan))
    with pytest.raises(ValueError):
        clean_data(raw.drop(columns="PAY_0"))


def test_scenarios_preserve_semantics(parts):
    cur = parts["current"]
    before = cur.copy()
    assert apply_drift(cur, "none", 0).equals(before)
    older = apply_drift(cur, "age_shift", 5)
    assert (older["AGE"] == cur["AGE"] + 5).all()
    assert older.drop(columns="AGE").equals(cur.drop(columns="AGE"))
    scaled = apply_drift(cur, "limit_shift", 0.5)
    for name in ("LIMIT_BAL", *BILLS):
        np.testing.assert_allclose(scaled[name], cur[name] * 1.5)
    assert scaled["PAY_AMT1"].equals(cur["PAY_AMT1"])
    for rate in (0.1, 0.5):
        sample = apply_drift(cur, "class_balance", rate)
        assert sample["default"].mean() == pytest.approx(rate, abs=0.01)
        assert sample["user_id"].is_unique
        assert sample.equals(cur[cur.user_id.isin(sample.user_id)].reset_index(drop=True))
        assert sample.equals(apply_drift(cur, "class_balance", rate))
    assert cur.equals(before)


@pytest.mark.parametrize("scenario,level", [
    ("age_shift", 0.1), ("limit_shift", -1), ("class_balance", 1),
    ("none", 1), ("age_shift", float("inf")), ("unknown", 1)])
def test_bad_scenario(parts, scenario, level):
    with pytest.raises(ValueError):
        apply_drift(parts["current"], scenario, level)


def test_psi_formula_and_tails():
    assert psi([0, 1], [0, 0, 0, 1]) == pytest.approx(0.25 * log(3))
    # The empirical median is 4. Both tails must contribute to the two bins.
    assert psi(range(10), [-99, 1, 2, 99], bins=2) == pytest.approx(0.25 * log(3))
    assert psi(["a", "b"], ["b", "a"]) == 0
    assert 0 < psi(["a"], ["b"]) < float("inf")
    assert psi([1] * 20, [1]) == 0
    assert psi([1] * 20, [2]) > 0
    tied = [0] * 90 + list(range(1, 21))
    assert psi(tied, tied) == 0
    assert psi(tied, [0] * 10 + list(range(1, 21))) > 0
    mostly_max = list(range(20)) + [100] * 200
    assert psi(mostly_max, list(range(20))) > 0
    status = pd.Series(range(12), name="PAY_0")
    assert psi(status, status + 1) == psi(status, status + 1, categorical=True)


@pytest.mark.parametrize("bad", [[], [np.nan], [np.inf]])
def test_psi_missing(bad):
    with pytest.raises(ValueError):
        psi([1], bad)


@pytest.mark.parametrize("scenario,column,levels", [
    ("age_shift", "AGE", (2, 5, 8)), ("limit_shift", "LIMIT_BAL", (0.1, 0.4, 0.9)),
    ("class_balance", "default", (0.3, 0.5, 0.7))])
def test_sensitivity(raw, scenario, column, levels):
    data = clean_data(raw)
    values = [psi(data[column], apply_drift(data, scenario, x)[column]) for x in levels]
    assert 0 < values[0] < values[1] < values[2]


def test_decision_boundaries_and_configuration(tmp_path):
    values = dict.fromkeys(FEATURES, 0.0)
    values.update(AGE=0.1, LIMIT_BAL=0.2, PAY_0=0.3, PAY_2=0.4)
    result = check.decide(values, 0.2)
    assert result["drift"] is False
    assert result["features"]["AGE"]["level"] == result["score"]["level"] == "moderate"
    assert result["features"]["LIMIT_BAL"]["level"] == "moderate"
    assert check.decide(values, 0.20001)["drift"] is True
    assert check.decide({**values, "AGE": 0.21})["drift"] is True
    config = tmp_path / "custom.json"
    config.write_text(json.dumps(dict(moderate=0.2, significant=0.35,
                                      min_features=1, key_features=["PAY_2"])))
    assert check.decide(values, config_path=config)["drift"] is True
    config.write_text(json.dumps(dict(moderate=0.3, significant=0.2,
                                      min_features=1, key_features=["default"])))
    with pytest.raises(ValueError):
        check.decide(values, config_path=config)


def test_scores_and_overlap(parts):
    ref, cur = parts["reference"], parts["current"]
    assert check.check_drift(ref, cur)["score"] is None
    # Unit-test inputs, never used for measurements or persisted.
    result = check.check_drift(ref, cur, reference_scores=np.zeros(len(ref)),
                               current_scores=np.ones(len(cur)))
    assert result["score"]["level"] == "significant" and result["drift"] is True
    for kwargs in ({"current_scores": [1]}, {"reference_scores": np.zeros(len(ref))}):
        with pytest.raises(ValueError):
            check.check_drift(ref, cur, **kwargs)
    with pytest.raises(ValueError, match="overlap"):
        check.check_drift(ref, ref)


def test_bootstrap(parts):
    ref = parts["reference"]
    a = calibrate(ref, 100, repeats=10)
    assert a == calibrate(ref, 100, repeats=10)
    assert 0 <= a["max_psi_p95"] <= a["max_psi_p99"]


def test_batch_and_report(tmp_path, monkeypatch, raw):
    monkeypatch.setattr(check, "load_data", lambda path: clean_data(raw))
    result = check.run("age_shift", 5, output_root=tmp_path, run_date="2026-01-02", bootstrap=3)
    path = tmp_path / "reports" / "drift_2026-01-02.json"
    assert json.loads(path.read_text(encoding="utf-8")) == result
    assert result["scenario"] == "age_shift" and result["score"] is None
    assert result["intensity"] == 5 and set(result["features"]) == set(FEATURES)
    saved, published = storage.load_batch(tmp_path, result["date"])
    assert published == result
    for name, original in split_data(clean_data(raw)).items():
        pd.testing.assert_frame_equal(saved[name], original)


def test_denied_output(tmp_path, monkeypatch, parts):
    def denied(**kwargs):
        raise PermissionError
    monkeypatch.setattr(storage, "NamedTemporaryFile", denied)
    with pytest.raises(PermissionError, match="output_root"):
        storage.save_batch(parts, {"date": "2026-01-02"}, tmp_path)


def test_read_workbook_header_and_recoding(raw, monkeypatch):
    def read_excel(path, *, header, engine):
        assert path == "sample.xls" and header == 1 and engine == "xlrd"
        return raw.rename(columns={"AGE": " Age ", "EDUCATION": "education "})

    before = raw.copy()
    monkeypatch.setattr(pd, "read_excel", read_excel)
    df = check.load_data("sample.xls")
    pd.testing.assert_frame_equal(raw, before)
    assert df.EDUCATION[:5].tolist() == [4, 1, 4, 4, 3]
    assert df.MARRIAGE[:4].tolist() == [3, 1, 2, 3]
    assert df["default"].tolist() == raw["default payment next month"].astype(int).tolist()
    assert df.PAY_0.equals(raw.PAY_0)


@pytest.mark.parametrize("column,value", [
    ("LIMIT_BAL", 0), ("PAY_2", 10), ("PAY_AMT1", -1), ("AGE", 23.5),
    ("MARRIAGE", 4), ("EDUCATION", 7), ("SEX", 0), ("default payment next month", 2),
])
def test_domain_validation(raw, column, value):
    with pytest.raises(ValueError):
        clean_data(raw.assign(**{column: value}))


def test_class_balance_rejects_impossible_sample(parts):
    cur = parts["current"]
    with pytest.raises(ValueError):
        apply_drift(cur, "class_balance", .99999)
    with pytest.raises(ValueError):
        apply_drift(cur[cur["default"] == 1], "class_balance", .6)
    with pytest.raises(ValueError):
        split_data(cur, random_state=None)


@pytest.mark.parametrize("bad", [0, 1, True, 2.5])
def test_invalid_bins(bad):
    with pytest.raises(ValueError):
        psi([1, 2], [1, 2], bins=bad)


def test_category_union_and_smoothing():
    # Equal middle category, one lost and one new. Both smoothed sides sum to one.
    expected = 2 * (.5 - 1e-6) / (1 + 1e-6) * log(.5 / 1e-6)
    assert psi(["a", "b"], ["b", "c"]) == pytest.approx(expected)
    assert psi([1, 2], [2, 3], categorical=True) == pytest.approx(expected)
    with pytest.raises(ValueError):
        psi(["a", "b"], ["c", None])
    with pytest.raises(ValueError):
        psi([1, 2], [[1, 2]])


def test_score_only_and_target_diagnostic(parts):
    ref = parts["reference"]
    cur = ref.assign(user_id="cur-" + ref.user_id, default=1, SEX=2)
    result = check.check_drift(ref, cur)
    assert result["target_psi"] > .2 and not result["drift"]
    assert not result["score_available"] and result["score"] is None
    assert result["reasons"] == ["criteria_not_met"]
    assert all(v["psi"] == 0 for v in result["features"].values())
    scored = check.check_drift(ref, cur.drop(columns="default"),
                               reference_scores=np.linspace(0, .4, len(ref)),
                               current_scores=np.linspace(.6, 1, len(cur)))
    assert scored["score_available"] and scored["target_psi"] is None
    assert scored["drift"] and scored["reasons"] == ["score"]
    assert not scored["significant_features"]
    with pytest.raises(ValueError):
        check.check_drift(ref, cur, reference_scores=np.full(len(ref), np.nan),
                          current_scores=np.zeros(len(cur)))


def test_compose_threshold_and_feature_votes(monkeypatch):
    values = dict.fromkeys(FEATURES, 0.0)
    values.update(AGE=.22, PAY_0=.3, PAY_2=.35, EDUCATION=.99)
    assert check.decide(values)["reasons"] == ["key_features"]
    monkeypatch.setenv("PSI_THRESHOLD", "0.22")
    result = check.decide(values)
    assert result["thresholds"]["significant"] == .22
    assert result["significant_keys"] == ["PAY_0", "PAY_2"]
    assert "EDUCATION" in result["significant_features"]
    assert not result["drift"]
    monkeypatch.setenv("PSI_THRESHOLD", "nan")
    with pytest.raises(ValueError):
        check.decide(values)


def test_batch_calibrates_actual_size_and_preserves_current(raw, monkeypatch, tmp_path):
    monkeypatch.setattr(check, "load_data", lambda path: clean_data(raw))
    report = check.run("class_balance", .5, output_root=tmp_path, bootstrap=5)
    assert report["current_size"] == report["calibration"]["current_size"] == 40
    assert report["current_default_rate"] == .5
    assert len(storage.load_batch(tmp_path, report["date"])[0]["current"]) == 100
    json.dumps(report, allow_nan=False)


def test_invalid_json_does_not_replace_previous_results(parts, tmp_path):
    report = {"date": "2026-01-02", "value": 1.0}
    published = storage.save_batch(parts, report, tmp_path)
    with pytest.raises(ValueError):
        storage.save_batch(parts, {**report, "value": float("inf")}, tmp_path)
    path = tmp_path / "reports/drift_2026-01-02.json"
    assert json.loads(path.read_text()) == published
    assert not list(tmp_path.rglob(".drift-*"))
