"""Production conflicts must never silently become another rollback."""

import json

import pytest
from test_registry_lifecycle import NAME, RUNS, approved, client, gate, history_of, measured, staged
from test_registry_recovery import PASS, assert_current, chain, resolve_lost_reply
from verify_registry_recovery import interrupt, unsent

import src.registry as api
from src.registry import lifecycle as l


def tags(c):
    return c.get_registered_model(NAME).tags


def external(c, number, stage=l.STAGING):
    c.transition_model_version_stage(NAME, str(number), stage, archive_existing_versions=True)


def rollback(c, reason="incident", key="k"):
    return api.rollback(client=c, reason=reason, operation_id=key)


@pytest.mark.parametrize("promote", [True, False])
@pytest.mark.parametrize("point", [
    ("set_model_version_tag", "production_transition"),
    ("set_model_version_tag", "promotion_basis"),
    ("set_model_version_tag", "stage_history"),
    ("set_registered_model_tag", "transition_seq"),
    ("update_model_version", None),
    ("set_registered_model_alias", "champion"),
    ("set_registered_model_alias", "challenger"),
])
def test_applied_move_with_new_staging_survives_more_interruptions(client, measured, promote, point):
    if promote:
        staged(client, measured)
    else:
        chain(client, measured)
    extra = api.register_model(RUNS[3], client=client)

    def request():
        if promote:
            return api.promote_to_production(2, client=client, reason="AB")
        return rollback(client)

    with interrupt(client, "transition_model_version_stage", after=True):
        request()
    external(client, extra)
    count = client.calls.count("transition_model_version_stage")
    # The lost reply is unknown until attested; completion may itself be interrupted.
    with interrupt(client, point[0], key=point[1], after=True):
        resolve_lost_reply(client, request)
    result = request()
    assert result["version"] == 2 and result["context_changed"] and result["resumed"]
    assert request()["context_changed"]
    assert api.recover(client=client)["recovered"] is None
    assert_current(client, 2, extra)
    assert client.calls.count("transition_model_version_stage") == count
    mv = client.get_model_version(NAME, "2")
    basis = "AB" if promote else "rollback: incident"
    assert mv.tags["promotion_basis"] == basis and basis in mv.description
    assert mv.tags["promoted_at"] and "discarded_operation" not in mv.tags
    marker = json.loads(mv.tags["production_transition"])
    assert marker["status"] == "completed_with_conflict" and marker["basis"] == "attested"
    assert sum(e["op"] == ("promote" if promote else "rollback") and e["to"] == l.PRODUCTION
               for e in l.history(mv)) == 1
    if not promote:
        assert json.loads(tags(client)["rollback.k"])["status"] == "completed_with_conflict"
        assert rollback(client, key="next")["version"] == 1
        with pytest.raises(api.OperationSuperseded):
            request()
        assert_current(client, 1, extra)


@pytest.mark.parametrize("applied", [True, False])
def test_third_production_without_evidence_requires_explicit_resolution(client, measured, applied):
    chain(client, measured)
    # applied=False: the attempt mark was never stored, so the request was never sent.
    with (interrupt(client, "transition_model_version_stage", after=True) if applied
          else unsent(client)):
        rollback(client)
    external(client, 1, l.PRODUCTION)
    client.set_registered_model_alias(NAME, l.CHAMPION, "1")
    before = history_of(client)
    actual = client.get_model_version(NAME, "1")
    count = client.calls.count("transition_model_version_stage")
    if not applied:
        # No attempt mark, so the request provably never ran.
        with pytest.raises(api.OperationDiscarded):
            rollback(client)
        trace = json.loads(client.get_model_version(NAME, "2").tags["discarded_operation"])
        assert trace["applied"] is False and trace["basis"] == "not_sent"
        assert history_of(client) == before and client.get_model_version(NAME, "1") == actual
        assert client.calls.count("transition_model_version_stage") == count
        assert_current(client, 1)
        return
    for action in (lambda: rollback(client), lambda: api.recover(client=client)):
        with pytest.raises(api.OperationUnknown):
            action()
    op = json.loads(tags(client)[l.PENDING])["id"]
    assert json.loads(tags(client)[l.REVIEW])["status"] == "unknown"
    assert "rollback.k" not in tags(client) and history_of(client) == before
    with pytest.raises(api.OperationConflict):
        api.resolve_unknown("wrong", applied=applied, evidence="observer", client=client)
    with pytest.raises(ValueError):
        api.resolve_unknown(op, applied=applied, evidence="", client=client)
    with pytest.raises(api.RegistryStateError):
        rollback(client, key="new")
    result = api.resolve_unknown(op, applied=applied, evidence="test observer", client=client)
    assert result["discarded"] is not applied
    with pytest.raises(api.OperationSuperseded if applied else api.OperationDiscarded):
        rollback(client)
    assert client.get_model_version(NAME, "1") == actual
    assert client.calls.count("transition_model_version_stage") == count
    assert_current(client, 1)
    assert len(history_of(client)) == len(before) + (2 if applied else 0)


def test_uncertainty_is_sticky_even_if_initial_stages_reappear(client, measured):
    chain(client, measured)
    with interrupt(client, "transition_model_version_stage", after=True):
        rollback(client)
    external(client, 1, l.PRODUCTION)
    with pytest.raises(api.OperationUnknown):
        rollback(client)
    external(client, 3, l.PRODUCTION)
    with pytest.raises(api.OperationUnknown):
        rollback(client)
    assert api.registry_state(client=client)["stages"][l.PRODUCTION] == [3]


@pytest.mark.parametrize("key", ["production_transition", "promotion_basis", "stage_history"])
def test_witnessed_transition_superseded_by_manual_production(client, measured, key):
    chain(client, measured)
    with interrupt(client, "set_model_version_tag", key=key, after=True):
        rollback(client)
    external(client, 1, l.PRODUCTION)
    client.set_registered_model_alias(NAME, l.CHAMPION, "1")
    one = client.get_model_version(NAME, "1")
    for _ in range(2):
        with pytest.raises(api.OperationSuperseded):
            rollback(client)
    assert_current(client, 1)
    assert one == client.get_model_version(NAME, "1")
    two = client.get_model_version(NAME, "2")
    assert two.tags["promotion_basis"] == "rollback: incident"
    assert "rollback: incident" in two.description and "stage Archived" in two.description
    assert l.history(two)[-1]["to"] == l.PRODUCTION  # no invented manual exit
    assert json.loads(tags(client)["rollback.k"])["status"] == "applied_superseded"


def test_unkeyed_receipt_acknowledged_only_by_exact_id(client, measured):
    staged(client, measured)
    api.promote_to_production(2, client=client)
    with interrupt(client, "delete_registered_model_tag", after=True):
        api.rollback(client=client)
    saved = tags(client)[l.UNCONFIRMED]
    op = json.loads(saved)["id"]
    with pytest.raises(api.RegistryStateError):
        api.acknowledge_rollback(op, client=client)
    gate(client, RUNS[2], PASS, measured)
    api.promote_to_production(3, client=client)
    for _ in range(2):
        with pytest.raises(api.OperationSuperseded, match=op):
            api.rollback(client=client)
    with pytest.raises(api.OperationConflict):
        api.acknowledge_rollback("another", client=client)
    assert tags(client)[l.UNCONFIRMED] == saved
    assert api.acknowledge_rollback(op, client=client)["acknowledged"] == op
    assert tags(client)["rollback_acknowledged"] == saved
    assert_current(client, 3)
    assert api.rollback(client=client)["version"] == 1


def test_unknown_receipt_is_never_acknowledged(client, measured):
    chain(client, measured)
    with interrupt(client, "delete_registered_model_tag", after=True):
        api.rollback(client=client)
    receipt = json.loads(tags(client)[l.UNCONFIRMED])
    receipt["status"] = "unknown"
    client.set_registered_model_tag(NAME, l.UNCONFIRMED, json.dumps(receipt))
    with pytest.raises(api.OperationUnknown):
        api.acknowledge_rollback(receipt["id"], client=client)
    assert json.loads(tags(client)[l.UNCONFIRMED]) == receipt


@pytest.mark.parametrize("alias", ["champion", "challenger"])
def test_external_alias_drift_needs_operator(client, measured, alias):
    chain(client, measured)
    rollback(client)
    client.set_registered_model_alias(NAME, alias, "3")
    snapshot = api.registry_state(client=client), history_of(client), tags(client)
    with pytest.raises(api.RegistryStateError, match=alias):
        rollback(client)
    with pytest.raises(api.RegistryStateError, match=alias):
        api.recover(client=client)
    assert snapshot == (api.registry_state(client=client), history_of(client), tags(client))
    if alias == "champion":
        client.set_registered_model_alias(NAME, alias, "2")
    else:
        client.delete_registered_model_alias(NAME, alias)
    assert rollback(client)["resumed"]


def test_reason_part_of_key_before_and_after_completion(client, measured):
    chain(client, measured)
    reason = "a" * 170
    with unsent(client):
        rollback(client, reason)
    for _ in range(2):
        saved = tags(client)
        with pytest.raises(api.OperationConflict, match="reason"):
            rollback(client, reason + "b")
        assert tags(client) == saved
        assert rollback(client, reason)["version"] == 2
    assert client.get_model_version(NAME, "2").tags["promotion_basis"] == "rollback: " + reason


def test_public_errors():
    for error in (api.OperationUnknown, api.OperationConflict, api.OperationSuperseded,
                  api.OperationDiscarded):
        assert issubclass(error, api.RegistryStateError)
    for error in (api.InvalidTransition, api.NoRollbackTarget, api.RegistryStateError):
        assert issubclass(error, api.RegistryError)
    assert api.EvaluationUnavailable is l.EvaluationUnavailable
    assert issubclass(api.EvaluationInputError, ValueError)
    assert issubclass(api.IndependenceError, ValueError)


def test_retry_must_not_execute_someone_elses_pending_promotion(client, measured):
    chain(client, measured)
    rollback(client)
    gate(client, RUNS[3], PASS, measured)
    with interrupt(client, "transition_model_version_stage"):
        api.promote_to_production(4, client=client)
    saved = tags(client)
    with pytest.raises(api.RegistryStateError):
        rollback(client)
    assert tags(client) == saved
    assert api.registry_state(client=client)["stages"][l.PRODUCTION] == [2]


def test_late_plan_after_unrelated_registration_keeps_confirmed_target(client, measured):
    chain(client, measured)
    with interrupt(client, "delete_registered_model_tag"):
        rollback(client)
    old = tags(client)[l.PENDING]
    rollback(client)
    api.register_model(RUNS[3], client=client)
    client.set_registered_model_tag(NAME, l.PENDING, old)
    assert api.recover(client=client)["status"] == "completed_with_conflict"
    assert rollback(client)["version"] == 2
    assert_current(client, 2)


def test_late_unkeyed_plan_never_overwrites_newer_receipt(client, measured):
    chain(client, measured)
    with interrupt(client, "delete_registered_model_tag"):
        api.rollback(client=client)
    old = tags(client)[l.PENDING]
    api.rollback(client=client)
    with interrupt(client, "delete_registered_model_tag", after=True):
        api.rollback(client=client)
    saved = tags(client)[l.UNCONFIRMED]
    client.set_registered_model_tag(NAME, l.PENDING, old)
    assert api.recover(client=client)["status"] == "applied_superseded"
    assert tags(client)[l.UNCONFIRMED] == saved
    assert api.rollback(client=client)["resumed"]
    assert_current(client, 1)
