"""A/B router: assignment, validation, model loading, configuration, log and statistics.

MLflow is replaced by a test double; the real registry is checked on the test stand.
"""

import csv
import json
import threading
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.data.prepare import FEATURES
from src.router import journal, routing
from src.router.app import DEFAULT_SALT, Settings, create_app
from src.router.balance import split
from src.router.journal import COLUMNS, RequestLog
from src.router.models import CHECK

NAME = "credit-default-model"


class FakeModel:
    def __init__(self, version, threshold, fail=False, wrong_threshold=False):
        self.version, self.threshold = version, threshold
        self.fail, self.wrong_threshold, self.inputs = fail, wrong_threshold, []

    def predict(self, frame):
        assert list(frame.columns) == list(FEATURES)
        self.inputs.append(frame.copy())
        if self.fail:
            raise RuntimeError("model crashed")
        p = (frame["AGE"].to_numpy() % 37) / 37 * 0.9 + 0.01 * self.version
        cut = 0.99 if self.wrong_threshold else self.threshold
        return pd.DataFrame({"probability": p, "prediction": (p >= cut).astype("int64")},
                            index=frame.index)


class FakeClient:
    def __init__(self, stages, thresholds=None, aliases=None, tags=None):
        self.stages = dict(stages)
        self.thresholds = thresholds or {}
        self.aliases = aliases
        self.tags = tags or {}
        self.error = None

    def search_model_versions(self, query):
        assert query == f"name='{NAME}'"
        if self.error:
            raise self.error
        return [SimpleNamespace(name=NAME, version=str(v), current_stage=s, run_id=f"{v:032x}",
                                status="READY") for v, s in self.stages.items()]

    def get_run(self, run_id):
        version = int(run_id, 16)
        params = {"threshold": str(self.thresholds.get(version, 0.3)), "sample": "reference",
                  "split_seed": "42", "version": "d" * 32}
        return SimpleNamespace(data=SimpleNamespace(params=params))

    def get_registered_model(self, name):
        aliases = self.aliases
        if aliases is None:
            aliases = {{"Production": "champion", "Staging": "challenger"}[s]: str(v)
                       for v, s in self.stages.items() if s in ("Production", "Staging")}
        return SimpleNamespace(aliases=aliases, tags=self.tags)


class Loader:
    def __init__(self, client, flags=None):
        self.client, self.flags, self.models, self.calls = client, flags or {}, {}, []

    def __call__(self, uri):
        self.calls.append(uri)
        version = int(uri.rsplit("/", 1)[1])
        model = FakeModel(version, float(self.client.get_run(f"{version:032x}").data.params["threshold"]),
                          **self.flags.get(version, {}))
        self.models[version] = model
        return model


def make(tmp_path, stages=None, share=0.3, client=None):
    client = client or FakeClient(stages if stages is not None else {1: "Production", 2: "Staging"})
    loader = Loader(client)
    app = create_app(Settings("http://unused", salt="test-salt", traffic_b=share,
                              log_dir=tmp_path), client=client, loader=loader)
    return app.test_client(), client, loader


def body(user="u00001", **changes):
    features = {**CHECK, **changes.pop("features", {})}
    return {"user_id": user, "features": features, "audit": {"SEX": 2}, **changes}


def rows(tmp_path):
    with (tmp_path / "ab_requests.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def user_in(salt, low, high):
    """A user whose bucket lies in [low, high)."""
    return next(f"user-{i}" for i in range(10_000) if low <= routing.bucket(salt, f"user-{i}") < high)


# Assignment ---------------------------------------------------------------------------
def test_bucket_is_the_formula_of_the_issue():
    for user in ("u00000", "u12345", "split-09999"):
        expected = int(sha256(f"salt-1:{user}".encode("utf-8")).hexdigest(), 16) % 100
        assert routing.bucket("salt-1", user) == expected


def test_shares_zero_and_one_and_whole_percent():
    ids = [f"id-{i}" for i in range(2000)]
    assert {routing.variant("s", u, 0) for u in ids} == {"A"}
    assert {routing.variant("s", u, 1) for u in ids} == {"B"}
    # 0.07 * 100 == 7.000000000000001: bucket 7 must stay in A.
    seven = user_in("s", 7, 8)
    assert routing.variant("s", seven, 0.07) == "A"
    assert routing.variant("s", user_in("s", 6, 7), 0.07) == "B"


def test_proportions_on_10000_users():
    result = split(DEFAULT_SALT, [0.3, 0.5], 10_000)
    assert result["passed"]
    for config in result["configurations"]:
        assert abs(config["deviation_pp"]) <= 2 and config["srm"]["p_value"] > 0.01
        assert sum(config["counts"].values()) == 10_000


@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan"), float("inf"), True, "0.3", None, 0.305,
                                   pytest.param(10 ** 400, id="huge-int")])
def test_invalid_shares(value):
    with pytest.raises(ValueError):
        routing.traffic_share(value)


@pytest.mark.parametrize("value", ["", "-x", "a b", "x" * 65, "ü", 5, None])
def test_invalid_names(value):
    with pytest.raises(ValueError):
        routing.check_name(value, "user_id")


# Prediction and log -----------------------------------------------------------------
def test_predict_returns_and_logs_the_chosen_model(tmp_path):
    api, _, loader = make(tmp_path)
    user = user_in("test-salt", 0, 30)
    answer = api.post("/predict", json=body(user, features={"AGE": 40})).get_json()
    model = loader.models[2]
    assert answer["variant"] == "B" and answer["model_version"] == 2
    assert answer["probability"] == pytest.approx(40 % 37 / 37 * 0.9 + 0.02)
    assert answer["prediction"] == int(answer["probability"] >= 0.3)
    assert answer["threshold"] == 0.3 and answer["config_version"] == 1
    sent = model.inputs[-1]
    assert list(sent.columns) == list(FEATURES) and "SEX" not in sent and "user_id" not in sent
    [row] = rows(tmp_path)
    assert list(row) == list(COLUMNS)
    assert row["request_id"] == answer["request_id"] and row["user_id"] == user
    assert row["variant"] == "B" and row["model_version"] == "2" and row["SEX"] == "2"
    assert row["model_run_id"] == f"{2:032x}" and row["config_version"] == "1"
    assert float(row["score"]) == answer["probability"] and int(row["prediction"]) == answer["prediction"]
    assert float(row["AGE"]) == 40 and float(row["latency_ms"]) >= 0
    assert all(row[k] != "" for k in COLUMNS) and "default" not in row


def test_1000_repeats_stay_in_one_variant(tmp_path):
    api, _, _ = make(tmp_path)
    answers = [api.post("/predict", json=body("u04242")).get_json() for _ in range(1000)]
    assert len({(a["variant"], a["model_version"], a["config_version"]) for a in answers}) == 1
    assert answers[0]["variant"] == routing.variant("test-salt", "u04242", 0.3)
    assert len({a["request_id"] for a in answers}) == 1000
    stats = api.get("/stats").get_json()
    assert stats["requests"] == 1000 and len(rows(tmp_path)) == 1000
    assert stats["variants"][answers[0]["variant"]]["users"] == 1


BAD = [
    ({"user_id": None}, "user_id"),
    ({"user_id": 17}, "user_id"),
    ({"user_id": "a b"}, "user_id"),
    ({"features": {"SEX": 1}}, "unexpected in features: SEX"),
    ({"default": 1}, "unexpected in request: default"),
    ({"features": {"AGE": "35"}}, "finite JSON numbers: AGE"),
    ({"features": {"LIMIT_BAL": True}}, "finite JSON numbers: LIMIT_BAL"),
    ({"features": {"EDUCATION": 7}}, "Unknown code in EDUCATION"),
    ({"features": {"PAY_0": 1.5}}, "PAY_0"),
    ({"features": {"AGE": 17}}, "Invalid age"),
    ({"features": {"AGE": 35.5}}, "Invalid age"),
    ({"features": {"LIMIT_BAL": 0}}, "Invalid age, limit or payment"),
    ({"features": {"PAY_AMT1": -1}}, "Invalid age, limit or payment"),
    ({"audit": {}}, "missing in audit: SEX"),
    ({"audit": {"SEX": 3}}, "audit.SEX"),
    ({"audit": {"SEX": "1"}}, "audit.SEX"),
    ({"audit": {"SEX": 1.0}}, "audit.SEX"),
]


@pytest.mark.parametrize("change,message", BAD)
def test_invalid_requests_get_400(tmp_path, change, message):
    api, _, _ = make(tmp_path)
    request = body()
    for key, value in change.items():
        if key == "features":
            request["features"] = {**request["features"], **value}
        elif key == "audit":
            request["audit"] = value
        else:
            request[key] = value
    response = api.post("/predict", json=request)
    assert response.status_code == 400 and message in response.get_json()["error"]
    assert not (tmp_path / "ab_requests.csv").exists()


def test_missing_feature_and_raw_bodies_get_400(tmp_path):
    api, _, _ = make(tmp_path)
    request = body()
    del request["features"]["PAY_6"]
    assert "missing in features: PAY_6" in api.post("/predict", json=request).get_json()["error"]
    text = json.dumps(body()).replace("35", "NaN", 1)
    for data in (text, text.replace("NaN", "Infinity"), text.replace("NaN", "1e400"), "[1]",
                 "{not json"):
        response = api.post("/predict", data=data, content_type="application/json")
        assert response.status_code == 400, data
    response = api.post("/predict", data=json.dumps(body()), content_type="text/plain")
    assert response.status_code == 400
    assert not (tmp_path / "ab_requests.csv").exists()


def test_unknown_route_and_method_are_json(tmp_path):
    api, _, _ = make(tmp_path)
    assert api.get("/nothing").status_code == 404 and "error" in api.get("/nothing").get_json()
    response = api.get("/predict")
    assert response.status_code == 405 and "error" in response.get_json()


# Configuration ----------------------------------------------------------------------
def test_share_changes_without_restart_and_versions_split_stats(tmp_path):
    api, _, _ = make(tmp_path, share=0.3)
    user = user_in("test-salt", 30, 50)
    assert api.post("/predict", json=body(user)).get_json()["variant"] == "A"
    answer = api.post("/config", json={"traffic_b": 0.5}).get_json()
    assert answer["changed"] and answer["config_version"] == 2 and answer["traffic_b"] == 0.5
    second = api.post("/predict", json=body(user)).get_json()
    assert second["variant"] == "B" and second["config_version"] == 2
    assert api.post("/config", json={"traffic_b": 0.5}).get_json()["changed"] is False
    assert api.get("/config").get_json()["config_version"] == 2
    current = api.get("/stats").get_json()
    assert current["config_version"] == 2 and current["requests"] == 1
    assert current["variants"]["B"]["requests"] == 1 and current["expected_share_b"] == 0.5
    first = api.get("/stats?config_version=1").get_json()
    assert first["requests"] == 1 and first["variants"]["A"]["requests"] == 1
    assert first["current"] is False and first["config"]["traffic_b"] == 0.3
    assert current["requests_by_config"] == {"1": 1, "2": 1}
    history = [json.loads(x) for x in (tmp_path / "ab_configs.jsonl").read_text().splitlines()]
    assert [(h["config_version"], h["traffic_b"], h["reason"]) for h in history] == [
        (1, 0.3, "start"), (2, 0.5, "config")]


@pytest.mark.parametrize("payload", [{"traffic_b": 1.5}, {"traffic_b": "0.5"}, {"traffic_b": 0.333},
                                     {"share": 0.5}, {"traffic_b": 0.5, "salt": "x"}, [0.5]])
def test_invalid_config_is_rejected(tmp_path, payload):
    api, _, _ = make(tmp_path)
    assert api.post("/config", json=payload).status_code == 400
    assert api.get("/config").get_json()["config_version"] == 1


def test_huge_integer_share_gets_400(tmp_path):
    api, _, _ = make(tmp_path)
    response = api.post("/config", data='{"traffic_b": 1' + "0" * 400 + "}",
                        content_type="application/json")
    assert response.status_code == 400 and "traffic_b" in response.get_json()["error"]


def test_stats_arguments(tmp_path):
    api, _, _ = make(tmp_path)
    assert api.get("/stats?config_version=abc").status_code == 400
    assert api.get("/stats?config_version=0").status_code == 400
    assert api.get("/stats?config_version=%C2%B2").status_code == 400  # '²' passes isdigit()
    assert api.get("/stats?config_version=9").status_code == 404


# Registry states --------------------------------------------------------------------
def test_without_staging_only_a_serves(tmp_path):
    api, _, _ = make(tmp_path, {1: "Production", 2: "Archived"}, share=1.0)
    health = api.get("/health").get_json()
    assert health["ready"] and health["mode"] == "a_only" and health["models"]["B"] is None
    config = api.get("/config").get_json()
    assert config["traffic_b"] == 1.0 and config["effective_traffic_b"] == 0.0
    assert config["model_b"] is None
    answers = [api.post("/predict", json=body(f"u{i:05d}")).get_json() for i in range(50)]
    assert {(a["variant"], a["model_version"], a["mode"]) for a in answers} == {("A", 1, "a_only")}
    stats = api.get("/stats").get_json()
    assert stats["mode"] == "a_only" and stats["expected_share_b"] == 0.0
    assert stats["variants"]["A"]["requests"] == 50


def test_without_production_the_service_is_up_but_not_ready(tmp_path):
    api, _, _ = make(tmp_path, {})
    health = api.get("/health")
    assert health.status_code == 200
    state = health.get_json()
    assert state["status"] == "ok" and not state["ready"] and state["mode"] == "unavailable"
    assert "No Production version" in state["error"]
    assert api.post("/predict", json=body()).status_code == 503
    assert api.post("/config", json={"traffic_b": 0.5}).status_code == 503
    assert api.get("/config").get_json()["config_version"] is None
    assert api.get("/stats").get_json()["requests"] == 0
    assert not (tmp_path / "ab_configs.jsonl").exists()


def test_reload_switches_models_and_records_a_configuration(tmp_path):
    api, client, loader = make(tmp_path, {1: "Production"})
    assert api.get("/health").get_json()["mode"] == "a_only"
    client.stages[3] = "Staging"
    state = api.post("/reload").get_json()
    assert state["reloaded"] and state["mode"] == "ab" and state["models"]["B"]["version"] == 3
    assert state["config_version"] == 2
    assert loader.calls[-1] == f"models:/{NAME}/3"  # loaded by version, not by stage
    assert api.post("/reload").get_json()["config_version"] == 2  # nothing changed
    user = user_in("test-salt", 0, 30)
    assert api.post("/predict", json=body(user)).get_json()["model_version"] == 3


def test_failed_reload_keeps_the_served_models(tmp_path):
    api, client, _ = make(tmp_path)
    client.error = ConnectionError("tracking server down")
    response = api.post("/reload")
    assert response.status_code == 503
    state = response.get_json()
    assert state["reloaded"] is False and "tracking server down" in state["error"]
    assert state["models"]["A"]["version"] == 1 and state["ready"]
    assert api.post("/predict", json=body()).status_code == 200


def test_failing_model_b_is_not_replaced_by_a(tmp_path):
    client = FakeClient({1: "Production", 2: "Staging"})
    api, _, loader = make(tmp_path, client=client)
    loader.models[2].fail = True
    response = api.post("/predict", json=body(user_in("test-salt", 0, 30)))
    assert response.status_code == 503 and "Model B (version 2) failed" in response.get_json()["error"]
    assert len(loader.models[1].inputs) == 1  # only the check prediction at load
    assert not (tmp_path / "ab_requests.csv").exists()


def test_model_contract_and_registry_problems_block_loading(tmp_path):
    client = FakeClient({1: "Production"})
    loader = Loader(client)
    loader.flags[1] = {"wrong_threshold": True}
    app = create_app(Settings("http://unused", log_dir=tmp_path / "w"), client=client, loader=loader)
    state = app.test_client().get("/health").get_json()
    assert not state["ready"] and "disagree with the model threshold" in state["error"]
    api, _, _ = make(tmp_path / "p", {1: "Production", 4: "Production"})
    assert "Production holds versions [1, 4]" in api.get("/health").get_json()["error"]
    api, _, _ = make(tmp_path / "x", client=FakeClient({1: "Production"}, thresholds={1: 1.5}))
    assert "threshold 1.5 outside" in api.get("/health").get_json()["error"]


def test_alias_mismatch_and_pending_operation_are_reported(tmp_path):
    client = FakeClient({1: "Production", 2: "Staging"}, aliases={"champion": "2"},
                        tags={"pending_operation": "{}"})
    api, _, _ = make(tmp_path, client=client)
    health = api.get("/health").get_json()
    assert health["ready"] and health["models"]["A"]["version"] == 1
    text = " ".join(health["warnings"])
    assert "alias champion -> 2" in text and "challenger -> None" in text
    assert "pending_operation" in text


# Durability of the log --------------------------------------------------------------
def failing_fsync(monkeypatch, times=1):
    """os.fsync of the journals fails `times` times: write and flush before it are real."""
    real, left = journal.os.fsync, {"n": times}

    def fsync(fd):
        if left["n"]:
            left["n"] -= 1
            raise OSError(5, "I/O error at fsync")
        return real(fd)
    monkeypatch.setattr(journal.os, "fsync", fsync)


def config_versions(tmp_path):
    lines = (tmp_path / "ab_configs.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["config_version"] for line in lines]


def test_fsync_failure_leaves_no_line_and_no_answer(tmp_path, monkeypatch):
    api, _, _ = make(tmp_path)
    assert api.post("/predict", json=body("u1")).status_code == 200
    failing_fsync(monkeypatch)
    response = api.post("/predict", json=body("u2"))
    assert response.status_code == 500 and "request_id" not in response.get_json()
    assert [r["user_id"] for r in rows(tmp_path)] == ["u1"]  # the written line was undone
    assert api.post("/predict", json=body("u3")).status_code == 200
    assert api.get("/stats").get_json()["requests"] == len(rows(tmp_path)) == 2
    api, _, _ = make(tmp_path)  # restart: the file and the counters still agree
    assert api.get("/stats").get_json()["requests"] == 2


def test_undo_failure_stops_writes_until_recovery(tmp_path, monkeypatch):
    api, _, _ = make(tmp_path)
    assert api.post("/predict", json=body("u1")).status_code == 200
    failing_fsync(monkeypatch)
    monkeypatch.setattr(journal.os, "ftruncate", lambda fd, size: (_ for _ in ()).throw(OSError("ro")))
    assert api.post("/predict", json=body("u2")).status_code == 503
    health = api.get("/health").get_json()
    assert not health["ready"] and "could not be cut back" in health["error"]
    assert api.post("/predict", json=body("u3")).status_code == 503
    assert api.post("/config", json={"traffic_b": 0.5}).status_code == 503
    assert api.get("/stats").status_code == 503
    monkeypatch.undo()
    assert [r["user_id"] for r in rows(tmp_path)] == ["u1", "u2"]  # u2 got no answer
    path = tmp_path / "ab_requests.csv"  # recovery: remove the unconfirmed line, restart
    path.write_text("".join(path.read_text(encoding="utf-8").splitlines(keepends=True)[:-1]),
                    encoding="utf-8")
    api, _, _ = make(tmp_path)
    assert api.get("/health").get_json()["ready"] and api.get("/stats").get_json()["requests"] == 1


def test_unsaved_reload_keeps_models_share_and_version(tmp_path, monkeypatch):
    api, client, _ = make(tmp_path)
    user_b = user_in("test-salt", 0, 30)
    client.stages.update({2: "Archived", 3: "Staging"})
    failing_fsync(monkeypatch)
    state = api.post("/reload")
    assert state.status_code == 503 and "not saved" in state.get_json()["error"]
    health = api.get("/health").get_json()
    assert health["ready"] and health["models"]["B"]["version"] == 2
    assert health["config_version"] == api.get("/config").get_json()["config_version"] == 1
    answer = api.post("/predict", json=body(user_b)).get_json()
    assert (answer["model_version"], answer["config_version"]) == (2, 1)
    assert {r["model_version"] for r in rows(tmp_path)} == {"2"}
    assert config_versions(tmp_path) == [1]
    state = api.post("/reload").get_json()  # the cause is gone
    assert state["reloaded"] and state["config_version"] == 2 and state["models"]["B"]["version"] == 3
    assert api.post("/predict", json=body(user_b)).get_json()["model_version"] == 3


def test_unsaved_share_is_not_applied_later(tmp_path, monkeypatch):
    api, _, _ = make(tmp_path)
    failing_fsync(monkeypatch)
    assert api.post("/config", json={"traffic_b": 0.5}).status_code == 500
    assert api.get("/config").get_json()["traffic_b"] == 0.3
    state = api.post("/reload").get_json()  # a later reload keeps the saved share
    assert state["reloaded"] and state["config_version"] == 1
    assert api.get("/config").get_json()["traffic_b"] == 0.3
    assert api.post("/config", json={"traffic_b": 0.5}).get_json()["config_version"] == 2
    assert config_versions(tmp_path) == [1, 2]  # no number is used twice
    api, _, _ = make(tmp_path, share=0.5)  # restart
    assert api.get("/health").get_json()["ready"]
    assert api.get("/config").get_json()["config_version"] == 2


def test_restart_keeps_counts_versions_and_drops_a_cut_line(tmp_path):
    api, _, _ = make(tmp_path)
    for i in range(5):
        api.post("/predict", json=body(f"u{i:05d}"))
    api.post("/config", json={"traffic_b": 0.5})
    with (tmp_path / "ab_requests.csv").open("a", encoding="utf-8") as stream:
        stream.write("2026-12-20T00:00:00.000+00:00,abc,1,u9")  # interrupted write
    api, _, _ = make(tmp_path, share=0.5)
    assert api.get("/config").get_json()["config_version"] == 2  # same settings, same version
    assert api.get("/stats?config_version=1").get_json()["requests"] == 5
    assert len(rows(tmp_path)) == 5
    api, _, _ = make(tmp_path, share=0.3)
    assert api.get("/config").get_json()["config_version"] == 3


def test_foreign_log_header_blocks_predictions(tmp_path):
    (tmp_path / "ab_requests.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    api, _, _ = make(tmp_path)
    health = api.get("/health").get_json()
    assert not health["ready"] and "another header" in health["error"]
    assert api.post("/predict", json=body()).status_code == 503
    assert (tmp_path / "ab_requests.csv").read_text(encoding="utf-8") == "a,b\n1,2\n"


def test_concurrent_appends_keep_whole_lines(tmp_path):
    log = RequestLog(tmp_path / "ab_requests.csv")
    template = {k: 1 for k in COLUMNS}

    def write(worker):
        for i in range(200):
            log.append(dict(template, request_id=f"{worker}-{i}", user_id=f"w{worker}",
                            variant="AB"[worker % 2], config_version=1))
    threads = [threading.Thread(target=write, args=(w,)) for w in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = rows(tmp_path)
    assert len(lines) == 1600 and len({r["request_id"] for r in lines}) == 1600
    assert all(len(r) == len(COLUMNS) and None not in r.values() for r in lines)
    assert log.stats(1)["requests"] == 1600
    assert RequestLog(tmp_path / "ab_requests.csv").stats(1)["variants"]["B"]["users"] == 4


def test_check_profile_is_valid_and_synthetic():
    frame = pd.DataFrame([CHECK])
    assert list(frame.columns) == list(FEATURES) and np.isfinite(frame.to_numpy(float)).all()
