"""I4-22 ... I4-25: a logical operation is executed at most once, whatever is retried.

A retry of a promotion never becomes a new promotion, an old compensation never undoes a
later assignment, and equal timestamps never count as proof that nothing happened.
"""

import json

import pytest
from registry_support import FakeClient
from test_registry_lifecycle import NAME, RUNS, approved, client, gate, measured, staged  # noqa: F401
from test_registry_recovery import PASS, assert_current, interrupted_gate
from verify_registry_recovery import interrupt, unsent

import src.registry as api
from src.registry import lifecycle as l


def sent(client):
    return client.calls.count("transition_model_version_stage")


def tags(client):
    return client.get_registered_model(NAME).tags


def pending_id(client):
    return json.loads(tags(client)[l.PENDING])["id"]


def review(client):
    return json.loads(tags(client)[l.REVIEW])


def operator(client, version, stage, alias=None):
    """A manual change through the raw MLflow client, outside src.registry."""
    client.transition_model_version_stage(NAME, str(version), stage, archive_existing_versions=True)
    if alias:
        client.set_registered_model_alias(NAME, alias, str(version))


def promote(client, key=None, version=2, reason="AB"):
    return api.promote_to_production(version, reason=reason, operation_id=key, client=client)


def promotions(client, version=2):
    return [e for e in l.history(client.get_model_version(NAME, str(version)))
            if e["op"] == "promote"]


def restore_p1_s2(client):
    operator(client, 1, l.PRODUCTION, l.CHAMPION)
    operator(client, 2, l.STAGING, l.CHALLENGER)
    assert_current(client, 1, 2)


def restarted(client):
    """A new process: a new client object on the same registry."""
    other = FakeClient(client.runs.values())
    other.models, other.clock = client.models, client.clock
    return other


# I4-22: promotion -------------------------------------------------------------------

@pytest.mark.parametrize("key", [None, "ab-1"])
def test_lost_last_reply_and_manual_return_never_promote_again(client, measured, key):
    """I4-22 as reported: the promotion completed, the plan deletion reply was lost and the
    operator returned P1/S2. The same call again changes nothing."""
    staged(client, measured)
    with interrupt(client, "delete_registered_model_tag", after=True, key=l.PENDING):
        promote(client, key)
    assert state_production(client) == [2] and l.PENDING not in tags(client)
    restore_p1_s2(client)
    count = sent(client)
    for retry in (lambda: promote(client, key), lambda: promote(restarted(client), key)):
        with pytest.raises(api.OperationSuperseded):
            retry()
    assert sent(client) == count
    assert_current(client, 1, 2)
    assert len(promotions(client)) == 1


def state_production(client):
    return api.registry_state(client=client)["stages"][l.PRODUCTION]


def test_keyed_retry_returns_the_stored_result(client, measured):
    staged(client, measured)
    with interrupt(client, "delete_registered_model_tag", after=True, key=l.PENDING):
        promote(client, "ab-1")
    receipt = json.loads(tags(client)["promote.ab-1"])
    assert receipt["status"] == "completed" and receipt["result"]["version"] == 2
    count = sent(client)
    for other in (client, restarted(client)):
        assert promote(other, "ab-1") == dict(version=2, previous_production=1, changed=True,
                                              resumed=True)
    assert sent(client) == count and len(promotions(client)) == 1
    assert_current(client, 2)


def test_lost_transition_reply_is_unknown_then_completed_once(client, measured):
    staged(client, measured)
    with interrupt(client, "transition_model_version_stage", after=True):
        promote(client, "ab-1")
    count = sent(client)
    for retry in (lambda: promote(client, "ab-1"), lambda: promote(client, "ab-2"),
                  lambda: promote(client), lambda: api.recover(client=client)):
        with pytest.raises(api.OperationUnknown):  # a new key never bypasses the question
            retry()
    assert sent(client) == count
    result = api.resolve_unknown(pending_id(client), applied=True, evidence="server log",
                                 client=client)
    assert result["status"] == "completed" and sent(client) == count
    assert promote(client, "ab-1")["resumed"] and sent(client) == count
    assert_current(client, 2)
    assert len(promotions(client)) == 1


def test_old_key_after_a_later_promotion(client, measured):
    staged(client, measured)
    promote(client, "ab-1")
    gate(client, RUNS[2], PASS, measured)
    promote(client, "ab-2", version=3)
    count = sent(client)
    for other in (client, restarted(client)):
        with pytest.raises(api.OperationSuperseded):
            promote(other, "ab-1")
    with pytest.raises(api.OperationSuperseded):
        promote(client)  # unkeyed repeat of the old decision
    assert sent(client) == count
    assert_current(client, 3)


def test_keyed_promotion_superseded_by_rollback(client, measured):
    staged(client, measured)
    promote(client, "ab-1")
    api.rollback(reason="incident", operation_id="rk1", client=client)
    count = sent(client)
    for _ in range(2):
        with pytest.raises(api.OperationSuperseded):
            promote(client, "ab-1")
    with pytest.raises(api.OperationSuperseded):
        promote(restarted(client), "ab-1")
    assert sent(client) == count
    assert_current(client, 1)


@pytest.mark.parametrize("stage", ["pending", "completed"])
def test_same_key_with_other_parameters_is_a_conflict(client, measured, stage):
    staged(client, measured)
    if stage == "pending":
        with interrupt(client, "transition_model_version_stage", after=True):
            promote(client, "ab-1")
    else:
        promote(client, "ab-1")
    saved, count = dict(tags(client)), sent(client)
    for change in (dict(reason="other"), dict(version=3)):
        with pytest.raises(api.OperationConflict, match="ab-1"):
            promote(client, "ab-1", **change)
    assert tags(client) == saved and sent(client) == count


def test_new_key_is_a_new_deliberate_promotion(client, measured):
    staged(client, measured)
    with interrupt(client, "delete_registered_model_tag", after=True, key=l.PENDING):
        promote(client, "ab-1")
    restore_p1_s2(client)
    with pytest.raises(api.OperationSuperseded):
        promote(client, "ab-1")
    with pytest.raises(api.OperationSuperseded):
        promote(client)  # unkeyed: cannot be told from a late retry
    count = sent(client)
    assert promote(client, "ab-2")["changed"] and sent(client) == count + 1
    assert promote(client, "ab-2")["resumed"] and sent(client) == count + 1
    assert_current(client, 2)
    assert len(promotions(client)) == 2


def test_unkeyed_calls_in_unambiguous_situations(client, measured):
    staged(client, measured)
    assert promote(client) == dict(version=2, previous_production=1, changed=True)
    count = sent(client)
    assert promote(client) == dict(version=2, previous_production=None, changed=False)
    assert sent(client) == count  # already in Production: nothing to repeat


def test_discarded_keyed_promotion_stays_discarded(client, measured):
    staged(client, measured)
    extra = api.register_model(RUNS[3], client=client)
    with unsent(client):
        promote(client, "ab-1")
    operator(client, extra, l.STAGING)
    count = sent(client)
    for _ in range(2):
        with pytest.raises(api.OperationDiscarded):
            promote(client, "ab-1")
    assert json.loads(tags(client)["promote.ab-1"])["status"] == "discarded"
    assert sent(client) == count


def test_invalid_promotion_key(client, measured):
    staged(client, measured)
    for key in ("", "a b", "x" * 97, 7):
        with pytest.raises(ValueError):
            promote(client, key)
    assert_current(client, 1, 2)


# I4-23: gate compensation -----------------------------------------------------------

def compensated_with_lost_reply(client, measured):
    """Gate S2 applied, Production replaced by P3, compensation S2 -> None executed with
    its reply lost: the plan stays open."""
    interrupted_gate(client, measured, PASS)
    with interrupt(client, "transition_model_version_stage", after=True):
        api.recover(client=client)
    assert client.get_model_version(NAME, "2").current_stage == l.NONE
    trace = json.loads(client.get_model_version(NAME, "2").tags["discarded_operation"])
    assert trace["compensation"] == "attempted"
    client.set_registered_model_alias(NAME, l.CHAMPION, "3")


def test_compensation_never_undoes_a_later_staging_of_the_same_version(client, measured):
    """I4-23 as reported: v2 assigned to Staging again after the compensation."""
    compensated_with_lost_reply(client, measured)
    operator(client, 2, l.STAGING, l.CHALLENGER)
    count = sent(client)
    for retry in (lambda: api.recover(client=client), lambda: api.recover(client=restarted(client))):
        with pytest.raises(api.OperationUnknown, match="compensation"):
            retry()
    with pytest.raises(api.OperationUnknown):  # a new decision never bypasses the question
        api.rollback(reason="x", operation_id="rk9", client=client)
    assert sent(client) == count
    found = api.registry_state(client=client)
    assert (found["stages"][l.PRODUCTION], found["stages"][l.STAGING]) == ([3], [2])
    assert found["aliases"] == {"champion": 3, "challenger": 2}
    assert review(client)["question"] == "compensation"
    result = api.resolve_unknown(review(client)["id"], applied=True, evidence="server log",
                                 client=client)
    assert result["compensation"] == "done" and sent(client) == count
    assert_current(client, 3, 2)
    assert api.recover(client=client)["recovered"] is None
    events = [e["op"] for e in l.history(client.get_model_version(NAME, "2"))]
    assert events == ["register", "gate_passed", "gate_invalidated"]


@pytest.mark.parametrize("later", ["other", "none"])
def test_lost_compensation_reply_completes_without_a_request(client, measured, later):
    compensated_with_lost_reply(client, measured)
    if later == "other":
        operator(client, 1, l.STAGING, l.CHALLENGER)  # another version, assigned by hand
    count = sent(client)
    result = api.recover(client=client)
    assert result["discarded"] and result["compensation"] == "done"
    assert sent(client) == count
    assert_current(client, 3, 1 if later == "other" else None)
    trace = json.loads(client.get_model_version(NAME, "2").tags["discarded_operation"])
    assert trace["compensation_basis"] == "found_none"
    # A repeat of the completed compensation changes nothing.
    saved = dict(tags(client)), client.get_model_version(NAME, "2").tags.copy()
    assert api.recover(client=client)["recovered"] is None
    assert (dict(tags(client)), client.get_model_version(NAME, "2").tags) == saved
    assert sent(client) == count


def test_unknown_compensation_resolved_as_not_executed(client, measured):
    interrupted_gate(client, measured, PASS)
    with interrupt(client, "transition_model_version_stage"):  # failed request
        api.recover(client=client)
    count = sent(client)
    with pytest.raises(api.OperationUnknown):
        api.recover(client=client)
    result = api.resolve_unknown(review(client)["id"], applied=False, evidence="server log",
                                 client=client)
    assert result["compensation"] == "manual" and sent(client) == count
    assert_current(client, 3, 2)
    mv = client.get_model_version(NAME, "2")
    assert mv.tags["gate_decision"] == l.NOT_EVALUATED
    with pytest.raises(api.InvalidTransition):
        promote(client)


def test_attested_gate_is_withdrawn_without_moving_the_version(client, measured):
    """I4-23, related: resolve_unknown never moves a version."""
    staged(client, measured)
    measured[RUNS[2]] = PASS
    version = api.register_model(RUNS[2], client=client)
    extra = api.register_model(RUNS[3], client=client)
    with interrupt(client, "transition_model_version_stage", after=True):
        api.evaluate_candidate(version, "r", client=client)
    operator(client, extra, l.PRODUCTION, l.CHAMPION)
    with pytest.raises(api.OperationUnknown):
        api.recover(client=client)
    count = sent(client)
    result = api.resolve_unknown(pending_id(client), applied=True, evidence="gate log",
                                 client=client)
    assert result["status"] == "discarded" and result["compensation"] == "manual"
    assert sent(client) == count
    assert_current(client, extra, version)
    assert client.get_model_version(NAME, str(version)).tags["gate_decision"] == l.NOT_EVALUATED


def test_version_written_after_the_gate_is_not_compensated(client, measured):
    """The gate reply was seen, but the version was written since: not the gate's state."""
    interrupted_gate(client, measured, PASS)
    operator(client, 2, l.NONE)
    operator(client, 2, l.STAGING)
    count = sent(client)
    result = api.recover(client=client)
    assert result["compensation"] == "manual" and sent(client) == count
    assert api.registry_state(client=client)["stages"][l.STAGING] == [2]


def test_first_compensation_moves_only_the_gate_version(client, measured):
    interrupted_gate(client, measured, PASS)
    client.set_registered_model_alias(NAME, l.CHAMPION, "3")
    count = sent(client)
    result = api.recover(client=client)
    assert result["compensation"] == "done" and sent(client) == count + 1
    assert_current(client, 3)
    trace = json.loads(client.get_model_version(NAME, "2").tags["discarded_operation"])
    assert (trace["compensation"], trace["compensation_basis"]) == ("done", "confirmed")
    assert api.recover(client=client)["recovered"] is None and sent(client) == count + 1



@pytest.mark.parametrize("touched", [False, True])
def test_compensation_decided_but_not_sent_is_checked_again(client, measured, touched):
    """The process stops after journaling `move`, before the attempt mark."""
    interrupted_gate(client, measured, PASS)
    client.set_registered_model_alias(NAME, l.CHAMPION, "3")
    marked = lambda args: '"compensation":"attempted"' in args[3]  # noqa: E731
    with interrupt(client, "set_model_version_tag", key="discarded_operation", match=marked):
        api.recover(client=client)
    trace = json.loads(client.get_model_version(NAME, "2").tags["discarded_operation"])
    assert trace["compensation"] == "move"
    if touched:  # written again by hand: no longer the state the gate produced
        operator(client, 2, l.NONE)
        operator(client, 2, l.STAGING, l.CHALLENGER)
    count = sent(client)
    result = api.recover(client=client)
    assert result["compensation"] == ("manual" if touched else "done")
    assert sent(client) == count + (0 if touched else 1)
    assert api.registry_state(client=client)["stages"][l.STAGING] == ([2] if touched else [])

# I4-24, I4-25: timestamps -----------------------------------------------------------

def frozen_rollback(client, measured, *, restore):
    """P2 -> P1 executed with its reply lost; every write gets the same millisecond."""
    client.step = 0  # a controlled clock, as in the review's SQL-store probe
    staged(client, measured)
    promote(client)
    with interrupt(client, "transition_model_version_stage", after=True):
        api.rollback(reason="incident", operation_id="rk1", client=client)
    plan = json.loads(tags(client)[l.PENDING])
    if restore:
        operator(client, 2, l.PRODUCTION, l.CHAMPION)
    assert all(client.get_model_version(NAME, v).last_updated_timestamp == t
               for v, t in plan["untouched"].items())  # equal stamps for different events
    return plan


@pytest.mark.parametrize("restore", [False, True])
def test_equal_timestamps_are_not_proof(client, measured, restore):
    frozen_rollback(client, measured, restore=restore)
    count = sent(client)
    for _ in range(2):
        with pytest.raises(api.OperationUnknown):
            api.rollback(reason="incident", operation_id="rk1", client=client)
    assert sent(client) == count
    assert review(client)["timestamps"] == {"1": "unchanged", "2": "unchanged"}
    assert state_production(client) == [2 if restore else 1]


def test_change_and_return_is_unknown(client, measured):
    staged(client, measured)
    promote(client)
    with interrupt(client, "transition_model_version_stage", after=True):
        api.rollback(reason="incident", operation_id="rk1", client=client)
    operator(client, 2, l.PRODUCTION, l.CHAMPION)  # the operator undoes it
    count = sent(client)
    with pytest.raises(api.OperationUnknown):
        api.rollback(reason="incident", operation_id="rk1", client=client)
    assert set(review(client)["timestamps"].values()) == {"changed"}
    assert sent(client) == count and state_production(client) == [2]


def test_missing_timestamp_is_diagnosed_not_a_crash(client, measured):
    staged(client, measured)
    promote(client)
    with unsent(client):  # provably never sent
        api.rollback(reason="incident", operation_id="rk1", client=client)
    for mv in client.models[NAME].versions.values():
        mv.last_updated_timestamp = None
    count = sent(client)
    with pytest.raises(api.OperationDiscarded):  # never a first send without the check
        api.rollback(reason="incident", operation_id="rk1", client=client)
    assert sent(client) == count and state_production(client) == [2]
    assert l._stamps(client, NAME, dict(untouched={"1": 5})) == {"1": "unavailable"}


def test_missing_timestamp_with_an_attempt_is_unknown(client, measured):
    staged(client, measured)
    promote(client)
    with interrupt(client, "transition_model_version_stage"):
        api.rollback(reason="incident", operation_id="rk1", client=client)
    for mv in client.models[NAME].versions.values():
        mv.last_updated_timestamp = None
    with pytest.raises(api.OperationUnknown):
        api.rollback(reason="incident", operation_id="rk1", client=client)
    assert set(review(client)["timestamps"].values()) == {"unavailable"}
