"""Contract tests for the acceptance script, independent of the UCI workbook."""

import json

import pytest

from src.data.prepare import FEATURES
import verify_sensitivity as c3


@pytest.fixture
def grid():
    # All rows are synthetic. Include a local dip and a sub-threshold 40% point.
    age = {i: {"psi": {"AGE": i / 20}} for i in range(42)}
    limit = {i: {"psi": dict.fromkeys(c3.FINANCE, i / 200)} for i in range(101)}
    limit[4]["psi"]["LIMIT_BAL"] = .01
    balance = {i: {"actual_rate": i / 100, "target_psi": abs(i / 100 - .22)}
               for i in range(1, 100)}
    return {"none": {0: {"psi": dict.fromkeys(FEATURES, 0.)}},
            "age_shift": age, "limit_shift": limit, "class_balance": balance}


def test_local_dip_and_40_below_threshold_are_allowed(grid):
    results = c3.evaluate(grid, .2212)
    assert results["approved_c3"] and not results["original_c3"]
    assert all(results["controls"].values())
    assert not results["trends"]["LIMIT_BAL"]["strict"]
    assert results["trends"]["LIMIT_BAL"]["decreases"] == [
        {"from": 3, "to": 4, "before": .015, "after": .01}]
    assert results["trends"]["default_down"]["rho"] == pytest.approx(1)
    assert results["trends"]["default_up"]["rho"] == pytest.approx(1)


@pytest.mark.parametrize("scenario,level,key,value", [
    ("none", 0, "PAY_AMT6", .1), ("age_shift", 5, "AGE", .2),
    ("limit_shift", 35, "BILL_AMT6", 0.), ("class_balance", 45, None, .2),
])
def test_control_failures_are_fatal(grid, scenario, level, key, value):
    row = grid[scenario][level]
    if key:
        row["psi"][key] = value
    else:
        row["target_psi"] = value
    assert not c3.evaluate(grid, .2212)["approved_c3"]


@pytest.mark.parametrize("scenario,level", [
    ("class_balance", 40), ("age_shift", 41), ("limit_shift", 57),
])
def test_incomplete_grid_is_an_error(grid, scenario, level):
    del grid[scenario][level]
    with pytest.raises(ValueError, match="Incomplete"):
        c3.evaluate(grid, .2212)


@pytest.mark.parametrize("key", c3.FINANCE)
def test_every_financial_series_has_to_pass(grid, key):
    for level, row in grid["limit_shift"].items():
        row["psi"][key] = (101 - level) / 200
    assert not c3.evaluate(grid, .2212)["approved_c3"]


def test_both_trend_conditions_are_required():
    # A positive global rank association cannot compensate for equal end medians.
    tied = c3.describe(range(8), [1, 3, 0, 0, 4, 4, 1, 3])
    assert tied["rho"] > 0 and tied["first_median"] == tied["last_median"]
    assert not tied["passed"]
    inverse = c3.describe(range(8), [6, 1, 3, 5, 4, 0, 7, 2])
    assert inverse["rho"] <= 0 and inverse["last_median"] > inverse["first_median"]
    assert not inverse["passed"]
    assert not c3.describe(range(8), [1] * 8)["passed"]


def test_cli_saves_failed_result_and_returns_nonzero(grid, monkeypatch, tmp_path):
    grid["age_shift"][5]["psi"]["AGE"] = .2
    result = c3.evaluate(grid, .2212)
    monkeypatch.setattr(c3, "experiment", lambda: result)
    out = tmp_path / "c3.json"
    monkeypatch.setattr("sys.argv", ["verify_sensitivity.py", "--output", str(out)])
    with pytest.raises(SystemExit) as exc:
        c3.main()
    assert exc.value.code == 1
    assert json.loads(out.read_text()) == result
