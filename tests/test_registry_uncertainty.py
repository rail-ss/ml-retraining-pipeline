"""Paired recovery scenarios: stages alone never decide whether a request was executed.

Each pair differs only in what happened on the server. Pairs that leave identical
evidence must give the same safe outcome, OperationUnknown, with nothing changed.
A failed transition request ("blocked") is such a case too: a client error does not
prove that the server never received the request. Only a plan whose attempt mark was
never stored ("unsent") is provably unsent.
"""

import json

import pytest
from registry_support import FakeClient
from test_registry_lifecycle import NAME, RUNS, approved, client, gate, history_of, measured, staged
from test_registry_recovery import PASS, assert_current, chain
from verify_registry_recovery import interrupt, unsent

import src.registry as api
from src.registry import __main__ as cli
from src.registry import lifecycle as l

OPS = ["promote", "rollback"]


def prepare(client, measured, op):
    """promote: P1, S2, target 2. rollback: P2, v1 archived, target 1 (I4-21)."""
    staged(client, measured)
    if op == "rollback":
        api.promote_to_production(2, reason="AB", client=client)
        return 1, 2
    return 2, 1


def request(client, op, key="rk1"):
    if op == "promote":
        return api.promote_to_production(2, reason="AB", client=client)
    return api.rollback(reason="incident", operation_id=key, client=client)


def operator(client, version, stage=l.PRODUCTION):
    """A manual change through the raw client, aliases mirrored as an operator would."""
    client.transition_model_version_stage(NAME, str(version), stage, archive_existing_versions=True)
    current = l._context(l._versions(client, NAME))
    l._sync_aliases(client, NAME, current["production"], current["staging"])


def scenario(client, measured, op, kind):
    target, previous = prepare(client, measured, op)
    before = stages_and_aliases(client)
    executed = kind in ("lost_reply", "restored")
    if kind == "unsent":
        failure = unsent(client)
    elif kind == "mark_lost":
        failure = unsent(client, after=True)
    else:
        failure = interrupt(client, "transition_model_version_stage", after=executed)
    with failure:
        request(client, op)
    if kind == "manual_same":
        operator(client, target)
    if kind == "restored":
        operator(client, previous)
        if op == "promote":
            operator(client, target, l.STAGING)
        assert stages_and_aliases(client) == before
    return target, previous


def stages_and_aliases(client):
    state = api.registry_state(client=client)
    return state["stages"], state["aliases"]


def records(client):
    """Everything a retry could change, except the open question it may add."""
    model = client.get_registered_model(NAME)
    versions = {v: (mv.current_stage, mv.tags, mv.description, mv.last_updated_timestamp)
                for v, mv in client.models[NAME].versions.items()}
    return {k: v for k, v in model.tags.items() if k != l.REVIEW}, model.aliases, versions


def sent(client):
    return client.calls.count("transition_model_version_stage")


def pending_id(client):
    return json.loads(client.get_registered_model(NAME).tags[l.PENDING])["id"]


def other_operations(client, measured):
    yield lambda: api.recover(client=client)
    yield lambda: api.register_model(RUNS[4], client=client)
    yield lambda: api.evaluate_candidate(2, "r", client=client)
    yield lambda: api.rollback(reason="new decision", operation_id="rk2", client=client)


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("kind", ["lost_reply", "manual_same", "restored", "blocked", "mark_lost"])
def test_indistinguishable_pairs_stop_with_unknown(client, measured, op, kind):
    """Pairs 1/2 (executed vs manual equivalent), 3 (executed, then undone) and 4 (a failed
    request or a lost attempt mark: not executed, yet indistinguishable from a lost reply)."""
    target, _ = scenario(client, measured, op, kind)
    saved, count = records(client), sent(client)
    for _ in range(3):
        with pytest.raises(api.OperationUnknown):
            request(client, op)
    for action in other_operations(client, measured):
        with pytest.raises(api.OperationUnknown):
            action()
    assert records(client) == saved and sent(client) == count
    mv = client.get_model_version(NAME, str(target))
    for tag in ("production_transition", "discarded_operation"):
        assert tag not in mv.tags
    assert mv.tags.get("promotion_basis") != ("AB" if op == "promote" else "rollback: incident")
    assert all(e["op"] != op or e["to"] != l.PRODUCTION for e in l.history(mv))
    review = json.loads(client.get_registered_model(NAME).tags[l.REVIEW])
    assert review["status"] == "unknown" and review["id"] == pending_id(client)
    assert "rollback.rk1" not in client.get_registered_model(NAME).tags


@pytest.mark.parametrize("op", OPS)
def test_unsent_request_with_unchanged_registry_is_retried_once(client, measured, op):
    """No attempt mark stored: provably not executed, original state kept: a safe retry."""
    target, previous = scenario(client, measured, op, "unsent")
    count = sent(client)
    result = request(client, op)
    assert result["resumed"] and result["version"] == target and "context_changed" not in result
    assert sent(client) == count + 1
    assert_current(client, target)
    assert request(client, op)["version"] == target and sent(client) == count + 1


@pytest.mark.parametrize("op", OPS)
def test_unsent_request_with_changed_registry_is_discarded_with_proof(client, measured, op):
    """No attempt mark: never executed. The changed context forbids a late first send."""
    target, previous = prepare(client, measured, op)
    extra = api.register_model(RUNS[4], client=client)
    with unsent(client):
        request(client, op)
    operator(client, extra, l.PRODUCTION)
    with pytest.raises(api.OperationDiscarded):
        request(client, op)
    trace = json.loads(client.get_model_version(NAME, str(target)).tags["discarded_operation"])
    assert trace["applied"] is False and trace["basis"] == "not_sent"
    assert_current(client, extra, 2 if op == "promote" else None)


def test_restarts_never_repeat_the_rollback(client, measured):
    """I4-21: P2 -> P1 executed, reply lost, P2 restored by hand, the same key again."""
    scenario(client, measured, "rollback", "restored")
    count = sent(client)
    for _ in range(3):
        restarted = FakeClient(client.runs.values())  # a new process, same registry
        restarted.models = client.models
        with pytest.raises(api.OperationUnknown):
            api.rollback(reason="incident", operation_id="rk1", client=restarted)
        with pytest.raises(api.OperationUnknown):
            api.recover(client=restarted)
        assert sent(restarted) == 0
    assert sent(client) == count
    assert api.registry_state(client=client)["stages"][l.PRODUCTION] == [2]
    with pytest.raises(api.OperationConflict):  # the original target cannot be swapped
        api.rollback(reason="other", operation_id="rk1", client=client)


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("kind", ["lost_reply", "manual_same", "restored", "blocked"])
def test_resolution_as_not_executed(client, measured, op, kind):
    target, _ = scenario(client, measured, op, kind)
    production = api.registry_state(client=client)["stages"][l.PRODUCTION]
    count, events = sent(client), history_of(client)
    with pytest.raises(api.OperationUnknown):
        request(client, op)
    op_id = pending_id(client)
    result = api.resolve_unknown(op_id, applied=False, evidence="ticket OPS-1", client=client)
    assert result["discarded"] and result["status"] == "discarded"
    assert sent(client) == count and history_of(client) == events
    assert api.registry_state(client=client)["stages"][l.PRODUCTION] == production
    mv = client.get_model_version(NAME, str(target))
    trace = json.loads(mv.tags["discarded_operation"])
    assert (trace["applied"], trace["basis"], trace["evidence"]) == (False, "attested", "ticket OPS-1")
    assert "production_transition" not in mv.tags
    review = json.loads(client.get_registered_model(NAME).tags[l.REVIEW])
    assert review["status"] == "attested" and review["applied"] is False
    with pytest.raises(api.OperationConflict):  # resolved once, never again
        api.resolve_unknown(op_id, applied=True, evidence="ticket OPS-2", client=client)
    if op == "rollback":
        receipt = json.loads(client.get_registered_model(NAME).tags["rollback.rk1"])
        assert receipt["status"] == "discarded" and receipt["evidence"] == "ticket OPS-1"
        for _ in range(2):
            with pytest.raises(api.OperationDiscarded):
                request(client, op)
        assert sent(client) == count
        if production == [2]:  # a deliberate new rollback stays possible
            assert request(client, op, key="rk2")["version"] == 1
            assert sent(client) == count + 1
    elif production == [2]:  # the operator made the move: reported, not claimed
        assert request(client, op) == dict(version=2, previous_production=None, changed=False)
        assert mv.tags.get("promotion_basis") is None


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("kind", ["lost_reply", "manual_same", "restored"])
def test_resolution_as_executed(client, measured, op, kind):
    target, previous = scenario(client, measured, op, kind)
    production = api.registry_state(client=client)["stages"][l.PRODUCTION]
    count = sent(client)
    with pytest.raises(api.OperationUnknown):
        request(client, op)
    result = api.resolve_unknown(pending_id(client), applied=True, evidence="server log 42",
                                 client=client)
    current = production == [target]
    assert result["status"] == ("completed" if current else "applied_superseded")
    assert sent(client) == count
    assert api.registry_state(client=client)["stages"][l.PRODUCTION] == production
    mv = client.get_model_version(NAME, str(target))
    marker = json.loads(mv.tags["production_transition"])
    assert marker["basis"] == "attested" and marker["evidence"] == "server log 42"
    assert sum(e["op"] == op and e["to"] == l.PRODUCTION for e in l.history(mv)) == 1
    for _ in range(2):
        if current:
            assert request(client, op)["version"] == target
        else:
            with pytest.raises(api.OperationSuperseded):
                request(client, op)
    assert sent(client) == count
    if op == "rollback":
        receipt = json.loads(client.get_registered_model(NAME).tags["rollback.rk1"])
        assert receipt["evidence"] == "server log 42"


def test_lost_confirmation_is_unknown(client, measured):
    """The reply arrived but its durable confirmation did not: still no proof."""
    prepare(client, measured, "rollback")
    real = client.set_registered_model_tag

    def write(name, key, value):
        if key == l.PENDING and '"applied":true' in value:
            raise api.RegistryError("confirmation lost")
        real(name, key, value)

    client.set_registered_model_tag = write
    with pytest.raises(api.RegistryError):
        request(client, "rollback")
    client.set_registered_model_tag = real
    with pytest.raises(api.OperationUnknown):
        request(client, "rollback")
    assert api.resolve_unknown(pending_id(client), applied=True, evidence="client log",
                               client=client)["status"] == "completed"
    assert request(client, "rollback")["resumed"]
    assert_current(client, 1)


@pytest.mark.parametrize("field", ["attempt", "untouched"])
def test_plan_of_an_earlier_release_is_never_retried(client, measured, field):
    """A journal without the attempt mark protocol carries no proof of non-execution;
    without recorded timestamps a first send is never allowed either."""
    prepare(client, measured, "rollback")
    with unsent(client):
        request(client, "rollback")
    intent = json.loads(client.get_registered_model(NAME).tags[l.PENDING])
    intent.pop(field)
    client.set_registered_model_tag(NAME, l.PENDING, json.dumps(intent))
    count = sent(client)
    if field == "attempt":
        with pytest.raises(api.OperationUnknown):
            request(client, "rollback")
    else:
        with pytest.raises(api.OperationDiscarded):
            request(client, "rollback")
    assert sent(client) == count


def test_unknown_gate_is_resolved_without_a_new_decision(client, measured):
    staged(client, measured)
    measured[RUNS[2]] = PASS
    version = api.register_model(RUNS[2], client=client)
    with interrupt(client, "transition_model_version_stage", after=True):
        api.evaluate_candidate(version, "r", client=client)
    with pytest.raises(api.OperationUnknown):
        api.evaluate_candidate(version, "r", client=client)
    result = api.resolve_unknown(pending_id(client), applied=True, evidence="gate log",
                                 client=client)
    assert result["status"] == "completed"
    assert api.evaluate_candidate(version, "r", client=client)["gate_decision"] == "passed"
    assert_current(client, 1, version)


def test_superseded_promotion_is_not_repeated(client, measured):
    scenario(client, measured, "promote", "restored")
    with pytest.raises(api.OperationUnknown):
        request(client, "promote")
    api.resolve_unknown(pending_id(client), applied=True, evidence="server log", client=client)
    count = sent(client)
    for _ in range(2):
        with pytest.raises(api.OperationSuperseded):
            request(client, "promote")
    assert sent(client) == count
    assert_current(client, 1, 2)


def test_resolve_validates_input(client, measured):
    scenario(client, measured, "rollback", "lost_reply")
    with pytest.raises(api.OperationUnknown):
        request(client, "rollback")
    saved = records(client), client.get_registered_model(NAME).tags[l.REVIEW]
    for applied, evidence in ((True, " "), ("yes", "log"), (True, "x" * 501), (True, None)):
        with pytest.raises(ValueError):
            api.resolve_unknown(pending_id(client), applied=applied, evidence=evidence,
                                client=client)
    with pytest.raises(api.OperationConflict):
        api.resolve_unknown("other", applied=True, evidence="log", client=client)
    assert (records(client), client.get_registered_model(NAME).tags[l.REVIEW]) == saved


def test_resolve_needs_an_unknown_operation(client, measured):
    chain(client, measured)
    with unsent(client):
        request(client, "rollback")
    with pytest.raises(api.OperationConflict):  # a plan, but no open question about it
        api.resolve_unknown(pending_id(client), applied=True, evidence="log", client=client)
    assert request(client, "rollback")["resumed"]


def test_cli_resolve(monkeypatch):
    calls = []
    monkeypatch.setattr(cli.registry, "resolve_unknown",
                        lambda op, applied, evidence, name: calls.append((op, applied, evidence, name)))
    cli.main(["resolve", "abc", "--applied", "no", "--evidence", "ticket 7"])
    cli.main(["--name", "m-it", "resolve", "abc", "--applied", "yes", "--evidence", "log"])
    assert calls == [("abc", False, "ticket 7", NAME), ("abc", True, "log", "m-it")]
    with pytest.raises(SystemExit):
        cli.main(["resolve", "abc", "--applied", "maybe", "--evidence", "x"])
