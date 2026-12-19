"""Regression tests for interrupted MLflow operations and the gate's paired sample."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest
import verify_registry as verify
from mlflow.exceptions import MlflowException
from registry_support import ScoreModel, publish
from test_registry_evaluation import runs
from test_registry_lifecycle import (
    BASE, NAME, RUNS, approved, client, gate, history_of, measured, staged, state,
)
from verify_registry_recovery import interrupt, unsent

from src.registry import __main__ as cli
from src.registry import evaluation, lifecycle as l

PASS = dict(f1=.5, roc_auc=.75)
FAIL = dict(f1=.1, roc_auc=.3)


def chain(client, measured):
    staged(client, measured)
    l.promote_to_production(2, client=client)
    gate(client, RUNS[2], PASS, measured)
    l.promote_to_production(3, client=client)


def assert_current(client, production, staging=None):
    current = state(client)
    assert current["pending_operation"] is None
    assert current["stages"][l.PRODUCTION] == [production]
    assert current["stages"][l.STAGING] == ([] if staging is None else [staging])
    expected = {"champion": production}
    if staging:
        expected["challenger"] = staging
    assert current["aliases"] == expected


@pytest.mark.parametrize("after", [False, True])
@pytest.mark.parametrize("method,key", [
    ("set_registered_model_tag", l.PENDING),
    ("attempt", None),
    ("transition_model_version_stage", None),
    ("set_model_version_tag", "promotion_basis"),
    ("set_model_version_tag", "stage_history"),
    ("set_registered_model_tag", "transition_seq"),
    ("update_model_version", None),
    ("set_registered_model_alias", l.CHAMPION),
    ("set_registered_model_tag", "rollback.attempt1"),
    ("delete_registered_model_tag", l.PENDING),
])
def test_one_key_one_transition(client, measured, method, key, after):
    chain(client, measured)
    before = client.calls.count("transition_model_version_stage")
    failure = (unsent(client, after=after) if method == "attempt"
               else interrupt(client, method, after=after, key=key))
    with failure:
        l.rollback(client=client, operation_id="attempt1")
    used = "attempt1"
    retry = lambda: l.rollback(client=client, operation_id="attempt1")  # noqa: E731
    if (method, after) == ("transition_model_version_stage", True):
        resolve_lost_reply(client, retry)
    elif (method, after) in (("transition_model_version_stage", False), ("attempt", True)):
        # Not executed, but nothing proves it: the operator attests and the key is spent.
        resolve_not_sent(client, retry)
        with pytest.raises(l.OperationDiscarded):
            retry()
        used = "attempt1-new"
    l.recover(client=client)
    result = l.rollback(client=client, operation_id=used)
    assert result["version"] == 2 and result["previous_production"] == 3
    assert l.recover(client=client)["recovered"] is None
    assert l.rollback(client=client, operation_id=used) == dict(result, resumed=True)
    assert client.calls.count("transition_model_version_stage") == before + 1
    assert_current(client, 2)
    assert l.rollback(client=client, operation_id="attempt2")["version"] == 1
    with pytest.raises(l.RegistryStateError, match="superseded"):
        l.rollback(client=client, operation_id=used)
    assert_current(client, 1)


def resolve_lost_reply(client, retry):
    """A lost transition reply is indistinguishable from a manual move of the same versions.

    Retries stop with OperationUnknown and send nothing. Here the test itself witnessed the
    server call, which is the independent evidence an operator would need.
    """
    count = client.calls.count("transition_model_version_stage")
    for action in (retry, lambda: l.recover(client=client)):
        with pytest.raises(l.OperationUnknown):
            action()
    assert client.calls.count("transition_model_version_stage") == count
    op = json.loads(client.get_registered_model(NAME).tags[l.PENDING])["id"]
    return l.resolve_unknown(op, applied=True, evidence="test: server call returned",
                             client=client)


def resolve_not_sent(client, retry):
    """A failed request or a lost attempt mark: nothing proves non-execution."""
    count = client.calls.count("transition_model_version_stage")
    for action in (retry, lambda: l.recover(client=client)):
        with pytest.raises(l.OperationUnknown):
            action()
    assert client.calls.count("transition_model_version_stage") == count
    op = json.loads(client.get_registered_model(NAME).tags[l.PENDING])["id"]
    result = l.resolve_unknown(op, applied=False, evidence="test: request blocked",
                               client=client)
    assert result["discarded"] and client.calls.count("transition_model_version_stage") == count
    return result


def test_lost_last_response_unkeyed(client, measured):
    chain(client, measured)
    with interrupt(client, "delete_registered_model_tag", after=True):
        l.rollback(client=client)
    assert_current(client, 2)
    assert l.rollback(client=client) == dict(version=2, previous_production=3, resumed=True)
    assert_current(client, 2)
    assert l.rollback(client=client)["version"] == 1


def test_ack_response_lost_after_unkeyed_success(client, measured):
    chain(client, measured)
    real = client.set_registered_model_tag

    def write(name, key, value):
        real(name, key, value)
        if key == l.UNCONFIRMED and value == "{}":
            raise MlflowException("lost acknowledgement")

    with patch.object(client, "set_registered_model_tag", write):
        assert l.rollback(client=client)["version"] == 2
    assert_current(client, 2)


def test_pending_key_cannot_be_substituted(client, measured):
    chain(client, measured)
    with unsent(client):
        l.rollback(client=client, operation_id="original")
    with pytest.raises(l.RegistryStateError, match="pending"):
        l.rollback(client=client, operation_id="different")
    assert state(client)["stages"][l.PRODUCTION] == [3]
    assert l.rollback(client=client, operation_id="original")["resumed"]
    assert_current(client, 2)


@pytest.mark.parametrize("missing", [l.PENDING, "rollback.probe"])
def test_missing_durable_write_never_acknowledges_rollback(client, measured, missing):
    chain(client, measured)
    real = client.set_registered_model_tag

    def write(name, key, value):
        if key != missing:
            real(name, key, value)

    with patch.object(client, "set_registered_model_tag", write), pytest.raises(l.RegistryStateError):
        l.rollback(client=client, operation_id="probe")
    if missing == l.PENDING:
        assert_current(client, 3)
    else:
        assert state(client)["pending_operation"] == "rollback"
    assert l.rollback(client=client, operation_id="probe")["version"] == 2
    assert_current(client, 2)


def test_cli_validates_key_before_any_mutation(client, monkeypatch):
    monkeypatch.setattr(l, "_client", lambda _: client)
    with pytest.raises(ValueError, match="operation_id"):
        cli.main(["rollback", "--reason", "test", "--operation-id", "bad/key"])
    assert not client.calls


@pytest.mark.parametrize("action", ["promote", "rollback", "keyed"])
def test_discard_never_reports_success(client, measured, action):
    staged(client, measured)
    l.register_model(RUNS[2], client=client)
    if action != "promote":
        l.promote_to_production(2, client=client)

    def request():
        if action == "promote":
            return l.promote_to_production(2, client=client)
        key = "cancelled" if action == "keyed" else None
        return l.rollback(client=client, operation_id=key)

    with unsent(client):
        request()
    client.transition_model_version_stage(NAME, "3", l.STAGING, True)
    with pytest.raises(l.OperationDiscarded):
        request()
    assert_current(client, 1 if action == "promote" else 2, 3)
    if action == "keyed":
        with pytest.raises(l.OperationDiscarded):
            request()
        assert_current(client, 2, 3)


def interrupted_gate(client, measured, metrics):
    l.initialize_baseline(BASE, client=client)
    l.register_model(RUNS[1], client=client)
    l.register_model(RUNS[2], client=client)
    measured[RUNS[1]] = metrics
    with interrupt(client, "set_model_version_tag", key="gate_decision", after=True):
        l.evaluate_candidate(2, "r", client=client)
    client.transition_model_version_stage(NAME, "3", l.PRODUCTION, True)


@pytest.mark.parametrize("metrics", [PASS, FAIL])
def test_applied_gate_is_not_replayed_against_another_production(client, measured, metrics):
    interrupted_gate(client, measured, metrics)
    client.set_registered_model_alias(NAME, l.CHAMPION, "3")
    with patch.object(client, "set_registered_model_alias",
                      wraps=client.set_registered_model_alias) as aliases:
        assert l.recover(client=client)["discarded"]
        assert l.recover(client=client)["recovered"] is None
        aliases.assert_not_called()
    assert_current(client, 3)
    mv = client.get_model_version(NAME, "2")
    assert mv.current_stage == l.NONE and mv.tags["gate_decision"] == l.NOT_EVALUATED
    assert l.history(mv)[-1]["op"] == "gate_invalidated"
    assert json.loads(mv.tags["discarded_operation"])["status"] == "discarded"
    measured[RUNS[1]] = FAIL
    result = l.evaluate_candidate(2, "r", client=client)
    assert result["stage"] == l.ARCHIVED and result["compared_production_version"] == "3"


@pytest.mark.parametrize("after", [False, True])
@pytest.mark.parametrize("method,key", [
    ("set_model_version_tag", "discarded_operation"),
    ("set_model_version_tag", "gate_decision"),
    ("transition_model_version_stage", None),
    ("set_model_version_tag", "stage_history"),
    ("set_registered_model_tag", "transition_seq"),
    ("set_registered_model_alias", l.CHAMPION),
    ("delete_registered_model_tag", l.PENDING),
])
def test_discard_itself_is_recoverable(client, measured, method, key, after):
    interrupted_gate(client, measured, PASS)
    with interrupt(client, method, after=after, key=key):
        l.recover(client=client)
    if (method, after) == ("transition_model_version_stage", False):
        # The compensation was attempted and failed: the version still in Staging may as
        # well have been moved and assigned again. The operator answers, nothing moves.
        count = client.calls.count("transition_model_version_stage")
        with pytest.raises(l.OperationUnknown, match="compensation"):
            l.recover(client=client)
        review = json.loads(client.get_registered_model(NAME).tags[l.REVIEW])
        assert review["question"] == "compensation" and review["status"] == "unknown"
        result = l.resolve_unknown(review["id"], applied=False, evidence="server log",
                                   client=client)
        assert result["discarded"] and result["compensation"] == "manual"
        assert client.calls.count("transition_model_version_stage") == count
        assert_current(client, 3, 2)
        mv = client.get_model_version(NAME, "2")
        assert mv.tags["gate_decision"] == l.NOT_EVALUATED
        assert [e["op"] for e in l.history(mv)] == ["register", "gate_passed"]
        with pytest.raises(l.InvalidTransition):
            l.promote_to_production(2, client=client)
        return
    l.recover(client=client)
    assert l.recover(client=client)["recovered"] is None
    assert_current(client, 3)
    events = l.history(client.get_model_version(NAME, "2"))
    assert [e["op"] for e in events] == ["register", "gate_passed", "gate_invalidated"]
    assert int(client.get_registered_model(NAME).tags["transition_seq"]) == events[-1]["seq"]


def test_resume_counter_after_compensation_event(client, measured):
    interrupted_gate(client, measured, PASS)
    planned = json.loads(client.get_registered_model(NAME).tags[l.PENDING])
    seq = planned["events"][-1]["seq"] + 1
    with interrupt(client, "set_registered_model_tag", key=str(seq)):
        l.recover(client=client)
    assert l.recover(client=client)["discarded"]
    assert int(client.get_registered_model(NAME).tags["transition_seq"]) == seq
    assert_current(client, 3)
    assert [op for _, op, _ in history_of(client)].count("gate_invalidated") == 1


@pytest.mark.parametrize("later", ["promotion", "rollback", "same_stages"])
def test_obsolete_journal_cannot_undo_newer_events(client, measured, later):
    l.initialize_baseline(BASE, client=client)
    # The plan's deletion, not the earlier one of the registration record.
    with interrupt(client, "delete_registered_model_tag", key=l.PENDING):
        gate(client, RUNS[1], PASS, measured)
    old = client.get_registered_model(NAME).tags[l.PENDING]
    l.recover(client=client)
    if later == "same_stages":
        gate(client, RUNS[2], FAIL, measured)
    else:
        l.promote_to_production(2, client=client)
        if later == "rollback":
            l.rollback(client=client, operation_id="newer")
        gate(client, RUNS[2], PASS, measured)
    expected, events = state(client), history_of(client)
    client.set_registered_model_tag(NAME, l.PENDING, old)
    assert l.recover(client=client)["discarded"]
    assert l.recover(client=client)["recovered"] is None
    assert state(client) == expected and history_of(client) == events
    trace = json.loads(client.get_model_version(NAME, "2").tags["discarded_operation"])
    assert trace["reason"] == "superseded"


def test_recheck_before_planning_after_slow_scoring(client, measured):
    l.initialize_baseline(BASE, client=client)
    l.register_model(RUNS[1], client=client)
    l.register_model(RUNS[2], client=client)
    measured[RUNS[1]] = PASS
    compare = evaluation.compare

    def change(**kwargs):
        client.transition_model_version_stage(NAME, "3", l.PRODUCTION, True)
        client.set_registered_model_alias(NAME, l.CHAMPION, "3")
        return compare(**kwargs)

    with patch.object(evaluation, "compare", change), pytest.raises(l.RegistryStateError):
        l.evaluate_candidate(2, "r", client=client)
    assert_current(client, 3)
    assert state(client)["stages"][l.NONE] == [2]


def test_gate_for_previous_production_cannot_be_promoted(client, measured):
    staged(client, measured)
    l.promote_to_production(2, client=client)
    gate(client, RUNS[2], PASS, measured)
    l.rollback(client=client, operation_id="return")
    with pytest.raises(l.InvalidTransition, match="different Production"):
        l.promote_to_production(3, client=client)
    assert_current(client, 1, 3)


@pytest.mark.parametrize("method,key", [
    ("create_registered_model", None),
    ("create_model_version", None),
    ("set_model_version_tag", "model_version"),
    ("set_model_version_tag", "stage_history"),
    ("set_registered_model_tag", l.PENDING),
    ("transition_model_version_stage", None),
    ("set_model_version_tag", "role"),
    ("set_registered_model_alias", l.CHAMPION),
    ("delete_registered_model_tag", l.PENDING),
])
def test_initialize_after_lost_response(client, method, key):
    if method == "create_model_version":
        # I4-26: a lost create reply is settled from the registry within the same call.
        real = client.create_model_version

        def lost(*args, **kwargs):
            real(*args, **kwargs)
            raise MlflowException("injected registry failure")

        with patch.object(client, method, lost):
            assert l.initialize_baseline(BASE, client=client) == 1
    else:
        with interrupt(client, method, after=True, key=key):
            l.initialize_baseline(BASE, client=client)
    if method == "transition_model_version_stage":
        resolve_lost_reply(client, lambda: l.initialize_baseline(BASE, client=client))
    assert l.initialize_baseline(BASE, client=client) == 1
    assert_current(client, 1)
    assert client.calls.count("create_model_version") == 1
    assert [op for _, op, _ in history_of(client)] == ["register", "initialize"]


def test_paired_uses_gate_rows_labels_order_and_digest(tmp_path, monkeypatch):
    path, dataset = publish(tmp_path)
    sample = evaluation.evaluation_sample(path, 42)
    prod, cand = runs(dataset, sample)
    real_rows = evaluation.training_rows
    real_sample = evaluation.comparison_sample
    frames = []

    def shared(params, data):
        rows = real_rows(params, data)
        if params["sample"] == "reference":
            overlap = sample.frame.iloc[[3]].drop(columns="default").assign(user_id=-1)
            rows = pd.concat([rows, overlap], ignore_index=True)
        return rows

    def capture(*args, **kwargs):
        result = real_sample(*args, **kwargs)
        frames.append(result[0].frame.copy())
        return result

    monkeypatch.setattr(evaluation, "training_rows", shared)
    monkeypatch.setattr(evaluation, "comparison_sample", capture)
    models = {"1": ScoreModel(), "2": ScoreModel("bad")}

    def loader(uri):
        return models[uri.split("/")[-1]]

    result = evaluation.compare(candidate_run=cand, production_run=prod, production_uri="1",
                                candidate_uri="2", report_path=path, loader=loader)
    meta = result["sample"]
    assert meta["excluded_profiles"] == 1
    tags = dict(compared_production_run_id=prod.info.run_id, eval_sha256=meta["sha256"],
                eval_holdout_sha256=meta["holdout_sha256"], eval_data_version=meta["version"])
    ids = {"1": prod.info.run_id, "2": cand.info.run_id}
    api = SimpleNamespace(get_model_version=lambda n, i: SimpleNamespace(run_id=ids[i], tags=tags),
                          get_run={prod.info.run_id: prod, cand.info.run_id: cand}.__getitem__)
    monkeypatch.setattr(verify, "client", lambda: api)
    monkeypatch.setattr(evaluation, "load_pyfunc", loader)
    args = SimpleNamespace(name=NAME, production="1", candidate="2", report=path, repeats=10)
    boot = verify.paired(args)
    pd.testing.assert_frame_equal(frames[0], frames[1])
    for key, role in (("1", "production"), ("2", "candidate")):
        pd.testing.assert_frame_equal(*models[key].seen)
        assert boot["metrics"][key] == pytest.approx(result[role])
    assert (boot["rows"], boot["defaults"]) == (meta["rows"], meta["defaults"])
    assert boot["eval_sha256"] == meta["sha256"] and not boot["historical"]
    tags["eval_sha256"] = meta["holdout_sha256"]
    assert verify.paired(args)["historical"]
    tags["eval_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="digest"):
        verify.paired(args)
