"""Traffic emulator and group checks against a real HTTP server with test models."""

import csv
import threading

import numpy as np
import pandas as pd
import pytest
from werkzeug.serving import make_server

from src.data.prepare import CODES, FEATURES, PAYMENTS
from src.drift.storage import save_batch
from src.router import balance, simulate_traffic
from src.router.app import Settings, create_app
from tests.test_router import FakeClient, Loader

DAY = "2026-12-18"


def batch(root, sizes=(60, 40, 300), seed=0):
    rng = np.random.default_rng(seed)
    parts, start = {}, 0
    for name, n in zip(("reference", "current", "ab"), sizes):
        frame = pd.DataFrame({"user_id": [f"u{i:05d}" for i in range(start, start + n)],
                              "SEX": rng.integers(1, 3, n)})
        for feature in FEATURES:
            if feature in CODES:
                frame[feature] = rng.choice(list(CODES[feature]), n)
            elif feature == "AGE":
                frame[feature] = rng.integers(21, 70, n)
            elif feature == "LIMIT_BAL":
                frame[feature] = rng.integers(1, 50, n) * 10_000.0
            elif feature in PAYMENTS:
                frame[feature] = rng.integers(0, 5000, n).astype(float)
            else:
                frame[feature] = rng.integers(-500, 50_000, n).astype(float)
        frame["default"] = np.r_[[0, 1], rng.integers(0, 2, n - 2)]
        parts[name], start = frame, start + n
    return save_batch(parts, {"date": DAY, "random_state": 42}, root)


@pytest.fixture
def served(tmp_path):
    root, logs = tmp_path / "root", tmp_path / "logs"
    report = batch(root)
    client = FakeClient({1: "Production", 2: "Staging"})
    app = create_app(Settings("http://unused", salt="sim-salt", traffic_b=0.3, log_dir=logs),
                     client=client, loader=Loader(client))
    server = make_server("127.0.0.1", 0, app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.port}", root, logs, report, client
    server.shutdown()


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_simulation_logs_every_answer_and_keeps_labels_apart(served):
    url, root, logs, report, _ = served
    summary = simulate_traffic.simulate(url, root, DAY, logs)
    assert summary["sent"] == summary["succeeded"] == 300 and summary["failed"] == 0
    assert summary["variant_mismatches"] == 0 and summary["config_version"] == 1
    assert summary["ab_sha256"] == report["dataset"]["sha256"]["ab"]
    requests, truth = read(logs / "ab_requests.csv"), read(logs / "ab_ground_truth.csv")
    assert len(requests) == len(truth) == 300 and "default" not in requests[0]
    assert {r["request_id"] for r in requests} == {t["request_id"] for t in truth}
    by_id = {r["request_id"]: r for r in requests}
    assert all(by_id[t["request_id"]]["user_id"] == t["user_id"] for t in truth)
    assert (logs / f"ab_simulation_{summary['simulation_id']}.json").exists()

    result = balance.groups(logs, root, DAY, 1)
    assert result["complete"] and result["assignment_mismatches"] == 0
    assert result["counts"]["A"] + result["counts"]["B"] == 300
    assert set(result["balance"]) == {"AGE", "LIMIT_BAL", "SEX", "default"}
    assert result["completeness"]["differing_from_source"] == dict.fromkeys(
        [*FEATURES, "SEX", "default"], 0)
    text = balance.render([result, balance.split("sim-salt", [0.3, 0.5], 2000)])
    assert "конфигурация 1" in text and "u0" not in text  # aggregates only


def test_each_configuration_is_analysed_separately(served):
    url, root, logs, _, _ = served
    simulate_traffic.simulate(url, root, DAY, logs, limit=100)
    simulate_traffic.call(url, "/config", {"traffic_b": 0.5})
    second = simulate_traffic.simulate(url, root, DAY, logs, limit=100)
    assert second["config_version"] == 2 and second["effective_traffic_b"] == 0.5
    first, other = balance.groups(logs, root, DAY, 1), balance.groups(logs, root, DAY, 2)
    assert sum(first["counts"].values()) == sum(other["counts"].values()) == 100
    assert first["srm"]["expected_share_b"] == 0.3 and other["srm"]["expected_share_b"] == 0.5


def test_a_missing_log_line_is_detected(served):
    url, root, logs, _, _ = served
    simulate_traffic.simulate(url, root, DAY, logs, limit=20)
    path = logs / "ab_requests.csv"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(lines[:-1]), encoding="utf-8")
    result = balance.groups(logs, root, DAY, 1)
    assert not result["complete"] and result["completeness"]["missing_in_log"] == 1


def test_config_change_during_simulation_keeps_the_label(served, monkeypatch):
    url, root, logs, _, _ = served
    real, sent = simulate_traffic.call, {"n": 0}

    def call(address, path, payload=None, timeout=30):
        if path == "/predict":
            sent["n"] += 1
            if sent["n"] == 6:  # someone changes the share between two requests
                real(address, "/config", {"traffic_b": 0.5})
        return real(address, path, payload, timeout)
    monkeypatch.setattr(simulate_traffic, "call", call)
    summary = simulate_traffic.simulate(url, root, DAY, logs, limit=50)
    assert summary["sent"] == summary["succeeded"] == 6 and "changed from 1 to 2" in summary["stopped"]
    assert summary["succeeded_by_config"] == {"1": 5, "2": 1}
    requests, truth = read(logs / "ab_requests.csv"), read(logs / "ab_ground_truth.csv")
    labels = {t["request_id"]: t["config_version"] for t in truth}
    assert {r["request_id"]: r["config_version"] for r in requests} == labels


def test_swapped_assignment_fails_the_check(served):
    url, root, logs, _, _ = served
    simulate_traffic.simulate(url, root, DAY, logs, limit=100)
    assert balance.groups(logs, root, DAY, 1)["passed"]
    frame = pd.read_csv(logs / "ab_requests.csv", dtype=str, keep_default_na=False)
    a, b = frame.index[frame["variant"] == "A"][0], frame.index[frame["variant"] == "B"][0]
    frame.loc[[a, b], "variant"] = ["B", "A"]  # group sizes stay the same
    frame.to_csv(logs / "ab_requests.csv", index=False, lineterminator="\n")
    result = balance.groups(logs, root, DAY, 1)
    assert result["assignment_mismatches"] == 2 and result["srm"]["passed"] and not result["passed"]
    assert not result["assignment_passed"]


@pytest.mark.parametrize("share", [0.0, 1.0])
def test_one_empty_group_is_explained(served, share):
    url, root, logs, _, _ = served
    simulate_traffic.call(url, "/config", {"traffic_b": share})
    simulate_traffic.simulate(url, root, DAY, logs, limit=20)
    result = balance.groups(logs, root, DAY, 2)
    assert result["passed"] and not result["balance_applicable"] and "cannot be compared" in result["note"]
    assert "Сравнение групп невозможно" in balance.render([result])


def test_models_of_another_split_are_refused(served):
    url, root, logs, _, client = served
    original = client.get_run
    client.get_run = lambda run_id: _seed(original(run_id), "7")
    simulate_traffic.call(url, "/reload", {})
    with pytest.raises(simulate_traffic.SimulationError, match="split_seed '7'"):
        simulate_traffic.simulate(url, root, DAY, logs, limit=5)
    assert not (logs / "ab_ground_truth.csv").exists()


def _seed(run, seed):
    run.data.params["split_seed"] = seed
    return run


def test_sticky_check_over_http(served):
    url, *_ = served
    result = balance.sticky(url, "sticky-check-0001", 200)
    assert result["passed"] and result["failures"] == 0 and len(result["outcomes"]) == 1
