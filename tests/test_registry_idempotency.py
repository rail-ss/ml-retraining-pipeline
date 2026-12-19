"""I4-26, I4-27: one registration per run and one bound key per promotion decision.

A create request is sent once without transport retries, a reply that is not seen is
settled from the registry by run and source, several versions of one run are reported.
A keyed promotion that needed no transition still binds its key.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import pytest
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from registry_support import FakeClient
from test_registry_lifecycle import (BASE, NAME, RUNS, approved, client, gate,  # noqa: F401
                                     measured, staged)
from test_registry_recovery import PASS, assert_current
from verify_registry_recovery import interrupt

import src.registry as api
from src.registry import lifecycle as l


def creates(client):
    return client.calls.count("create_model_version")


def sent(client):
    return client.calls.count("transition_model_version_stage")


def tags(client):
    return client.get_registered_model(NAME).tags


def versions_of(client, run_id):
    return sorted(int(v.version) for v in client.search_model_versions(
        f"name='{NAME}' and run_id='{run_id}'"))


def complete(client, version, run_id):
    mv = client.get_model_version(NAME, str(version))
    assert mv.tags["model_version"] == str(version) and run_id in mv.description
    assert [e["op"] for e in l.history(mv)] == ["register"]


def restarted(client):
    other = FakeClient(client.runs.values())
    other.models, other.clock = client.models, client.clock
    return other


def lost_reply(client, method="create_model_version"):
    """The request is executed by the server, its reply never reaches the caller."""
    real = getattr(client, method)

    def request(*args, **kwargs):
        real(*args, **kwargs)
        raise MlflowException("reply lost")

    return patch.object(client, method, request)


# I4-26: registration -------------------------------------------------------------

def test_lost_create_reply_returns_the_one_version(client):
    api.register_model(BASE, client=client)
    with lost_reply(client):
        assert api.register_model(RUNS[1], client=client) == 2
    for other in (client, restarted(client)):
        assert api.register_model(RUNS[1], client=other) == 2
    assert creates(client) == 2 and versions_of(client, RUNS[1]) == [2]
    complete(client, 2, RUNS[1])
    assert l.REGISTRATION not in tags(client)


def test_unknown_create_is_never_repeated(client):
    """No reply and no version: nothing is created again until the operator decides."""
    api.register_model(BASE, client=client)
    client.fail["create_model_version"] = MlflowException("connection reset")
    with pytest.raises(api.OperationUnknown):
        api.register_model(RUNS[1], client=client)
    record = json.loads(tags(client)[l.REGISTRATION])
    for retry in (lambda: api.register_model(RUNS[1], client=client),
                  lambda: api.register_model(RUNS[2], client=client),
                  lambda: api.register_model(RUNS[1], client=restarted(client)),
                  lambda: api.recover(client=client)):
        with pytest.raises(api.OperationUnknown, match=record["id"]):
            retry()
    assert creates(client) == 2
    with pytest.raises(api.OperationConflict):
        api.resolve_unknown(record["id"], applied=True, evidence="no", client=client)
    result = api.resolve_unknown(record["id"], applied=False, evidence="server log: no create",
                                 client=client)
    assert result["status"] == "discarded" and l.REGISTRATION not in tags(client)
    assert json.loads(tags(client)["registration_review"])["evidence"] == "server log: no create"
    assert api.register_model(RUNS[1], client=client) == 2
    assert creates(client) == 3 and versions_of(client, RUNS[1]) == [2]
    complete(client, 2, RUNS[1])


def test_late_version_settles_the_unknown_registration(client):
    api.register_model(BASE, client=client)
    client.fail["create_model_version"] = MlflowException("timeout")
    with pytest.raises(api.OperationUnknown):
        api.register_model(RUNS[1], client=client)
    record = json.loads(tags(client)[l.REGISTRATION])
    # The lost request reaches the server after all.
    client.create_model_version(NAME, record["source"], run_id=RUNS[1], tags={})
    with pytest.raises(api.OperationConflict):  # no longer unknown
        api.resolve_unknown(record["id"], applied=False, evidence="late", client=client)
    assert api.recover(client=client) == dict(name=NAME, recovered="register",
                                              run_id=RUNS[1], version=2)
    assert api.register_model(RUNS[1], client=client) == 2
    complete(client, 2, RUNS[1])


def test_failed_record_means_nothing_was_sent(client):
    api.register_model(BASE, client=client)
    client.fail[("set_registered_model_tag", l.REGISTRATION)] = MlflowException("down")
    with pytest.raises(api.RegistryError):
        api.register_model(RUNS[1], client=client)
    assert creates(client) == 1 and l.REGISTRATION not in tags(client)
    assert api.register_model(RUNS[1], client=client) == 2 and creates(client) == 2


@pytest.mark.parametrize("failure", [("set_model_version_tag", "model_version"),
                                     ("set_model_version_tag", "stage_history"),
                                     "update_model_version",
                                     ("delete_registered_model_tag", None)])
def test_crash_after_create_returns_the_same_version(client, failure):
    api.register_model(BASE, client=client)
    if failure[0] == "delete_registered_model_tag":
        with interrupt(client, "delete_registered_model_tag", key=l.REGISTRATION):
            api.register_model(RUNS[1], client=client)
    else:
        client.fail[failure] = MlflowException("process stopped")
        with pytest.raises(api.RegistryError):
            api.register_model(RUNS[1], client=client)
    assert api.register_model(RUNS[1], client=restarted(client)) == 2
    assert creates(client) == 2 and versions_of(client, RUNS[1]) == [2]
    complete(client, 2, RUNS[1])
    assert l.REGISTRATION not in tags(client)


@pytest.mark.parametrize("kind", ["two_versions", "other_source"])
def test_several_versions_are_reported_not_chosen(client, kind):
    api.register_model(BASE, client=client)
    source = f"mlflow-artifacts:/1/{RUNS[1]}/artifacts/model"
    client.create_model_version(NAME, source, run_id=RUNS[1], tags={})
    if kind == "two_versions":
        client.create_model_version(NAME, source, run_id=RUNS[1], tags={})
    else:
        client.models[NAME].versions[2].source = "s3://elsewhere/model"
    before = {k: vars(v).copy() for k, v in client.models[NAME].versions.items()}
    for _ in range(2):
        with pytest.raises(api.RegistryStateError, match="nothing is chosen"):
            api.register_model(RUNS[1], client=client)
    assert {k: vars(v) for k, v in client.models[NAME].versions.items()} == before
    assert creates(client) == (3 if kind == "two_versions" else 2)


class _Server(BaseHTTPRequestHandler):
    """Loopback stand-in of the tracking server: counts every POST that arrives."""

    posts, mode = [], "503"

    def do_POST(self):  # noqa: N802
        body = self.rfile.read(int(self.headers["Content-Length"]))
        type(self).posts.append((self.path, json.loads(body)))
        if self.mode == "drop":
            self.connection.close()  # the request arrived, no reply is ever sent
            return
        self.send_response(503)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.mark.parametrize("mode", ["503", "drop"])
def test_create_request_reaches_the_server_once(mode):
    """Real requests/urllib3 stack: no transport retry of the create POST."""
    _Server.posts, _Server.mode = [], mode
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        uri = f"http://127.0.0.1:{server.server_address[1]}"
        real = MlflowClient(tracking_uri=uri, registry_uri=uri)
        with pytest.raises(MlflowException):
            l._create_once(real, "m", "mlflow-artifacts:/1/r/artifacts/model", "r" * 32,
                           {"role": "candidate"})
    finally:
        server.shutdown()
    assert _Server.posts == [(l.CREATE_ENDPOINT, {
        "name": "m", "source": "mlflow-artifacts:/1/r/artifacts/model", "run_id": "r" * 32,
        "tags": [{"key": "role", "value": "candidate"}]})]


# I4-27: a keyed promotion without a transition ------------------------------------

def promote(client, key, version=2, reason="AB"):
    return api.promote_to_production(version, reason=reason, operation_id=key, client=client)


def unchanged(client):
    """P2 after the promotion `ok`; `same` asks for the current Production version."""
    promote(client, "ok")
    count = sent(client)
    assert promote(client, "same") == dict(version=2, previous_production=None, changed=False)
    assert sent(client) == count
    receipt = json.loads(tags(client)["promote.same"])
    assert receipt["status"] == "unchanged" and receipt["result"]["changed"] is False
    return count


def promote_events(client, version):
    return [e for e in l.history(client.get_model_version(NAME, str(version)))
            if e["op"] == "promote"]


def test_unchanged_promotion_binds_its_key(client, measured):
    staged(client, measured)
    count = unchanged(client)
    for other in (client, restarted(client)):
        assert promote(other, "same") == dict(version=2, previous_production=None,
                                              changed=False, resumed=True)
    for kwargs in (dict(reason="other"), dict(version=1), dict(version=3, reason="different")):
        with pytest.raises(api.OperationConflict):
            promote(client, "same", **kwargs)
    assert sent(client) == count and len(promote_events(client, 2)) == 1
    assert_current(client, 2)


@pytest.mark.parametrize("later", ["promotion", "manual_restore", "rollback_back"])
def test_bound_key_never_moves_production_later(client, measured, later):
    staged(client, measured)
    unchanged(client)
    if later == "manual_restore":
        client.transition_model_version_stage(NAME, "1", l.PRODUCTION, True)
        client.set_registered_model_alias(NAME, l.CHAMPION, "1")
        client.transition_model_version_stage(NAME, "2", l.STAGING, True)
        client.set_registered_model_alias(NAME, l.CHALLENGER, "2")
        expected = (1, 2)
    else:
        gate(client, RUNS[2], PASS, measured)
        promote(client, "next", version=3)
        expected = (3, None)
        if later == "rollback_back":  # v2 is Production again, by a later decision
            api.rollback(reason="incident", operation_id="rk1", client=client)
            expected = (2, None)
    with pytest.raises(api.OperationConflict):
        promote(client, "same", version=3, reason="different")
    count = sent(client)
    for other in (client, restarted(client)):
        with pytest.raises(api.OperationSuperseded):
            promote(other, "same")
    assert sent(client) == count
    assert_current(client, *expected)
    assert json.loads(tags(client)["promote.same"])["status"] == "unchanged"


@pytest.mark.parametrize("after", [True, False])
def test_receipt_of_an_unchanged_promotion_survives_a_lost_reply(client, measured, after):
    staged(client, measured)
    promote(client, "ok")
    count = sent(client)
    with interrupt(client, "set_registered_model_tag", after=after, key="promote.same"):
        promote(client, "same")
    assert ("promote.same" in tags(client)) is after
    result = promote(client, "same")
    assert result["changed"] is False and result.get("resumed", False) is after
    assert promote(client, "same")["resumed"] and sent(client) == count
    with pytest.raises(api.OperationConflict):
        promote(client, "same", reason="other")


def test_new_key_after_a_bound_one_is_a_new_decision(client, measured):
    staged(client, measured)
    unchanged(client)
    client.transition_model_version_stage(NAME, "1", l.PRODUCTION, True)
    client.transition_model_version_stage(NAME, "2", l.STAGING, True)
    client.set_registered_model_alias(NAME, l.CHAMPION, "1")
    client.set_registered_model_alias(NAME, l.CHALLENGER, "2")
    count = sent(client)
    assert promote(client, "again")["changed"] and sent(client) == count + 1
    assert promote(client, "again")["resumed"] and sent(client) == count + 1
    assert len(promote_events(client, 2)) == 2  # two decisions, two real transitions
