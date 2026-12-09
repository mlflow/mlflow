# Unit tests for the issue authorization validators' request-body handling.

import json
from types import SimpleNamespace

import flask
import pytest

import mlflow.server.auth as a
from mlflow.protos.issues_pb2 import Issue as ProtoIssue


def _run(monkeypatch, validator, body, *, can_update=False, can_read=False):
    monkeypatch.setattr(a, "authenticate_request", lambda: SimpleNamespace(username="u"))
    monkeypatch.setattr(
        a,
        "_get_experiment_permission",
        lambda eid, user: SimpleNamespace(can_update=can_update, can_read=can_read),
    )
    app = flask.Flask(__name__)
    with app.test_request_context(data=body, content_type="application/json"):
        return validator()


def test_create_issue_handles_double_encoded_body(monkeypatch):
    # Older clients post JSON double-encoded as a string; the validator must decode it like
    # the handler does instead of raising AttributeError (a 500) on the str.
    double_encoded = json.dumps(json.dumps({"experiment_id": "e1"}))
    assert _run(monkeypatch, a.validate_can_create_issue, double_encoded, can_update=True) is True
    assert _run(monkeypatch, a.validate_can_create_issue, double_encoded, can_update=False) is False


def test_search_issues_handles_double_encoded_body(monkeypatch):
    double_encoded = json.dumps(json.dumps({"experiment_id": "e1"}))
    assert _run(monkeypatch, a.validate_can_search_issues, double_encoded, can_read=True) is True
    assert _run(monkeypatch, a.validate_can_search_issues, double_encoded, can_read=False) is False


def test_issue_validators_deny_empty_body(monkeypatch):
    # No experiment_id to scope against -> fail closed rather than crash.
    assert _run(monkeypatch, a.validate_can_create_issue, "", can_update=True) is False
    assert _run(monkeypatch, a.validate_can_search_issues, "", can_read=True) is False


def test_issue_run_provenance_is_redacted(monkeypatch):
    monkeypatch.setattr(a, "_denied_sibling_tiers", lambda *_: {a.RESOURCE_TYPE_RUN})
    issues = [ProtoIssue(source_run_id="run-1"), ProtoIssue()]
    assert a._withhold_denied_issue_source_runs(issues, "u") is True
    assert not issues[0].HasField("source_run_id")
    assert not issues[1].HasField("source_run_id")


def _run_detect_issues(
    monkeypatch,
    body,
    *,
    can_create=True,
    can_search=True,
    can_use=False,
    searches=None,
):
    secret_checks = []
    monkeypatch.setattr(
        a, "_authorize_create_in_experiment", lambda eid, created, extra=(): can_create
    )

    def authorize_trace_search(experiment_ids, *filter_strings):
        if searches is not None:
            searches.append((experiment_ids, filter_strings))
        return can_search

    monkeypatch.setattr(a, "_authorize_trace_search", authorize_trace_search)

    def read_the_store():
        # The schedule's model and secret belong to the scheduled runs, so the experiment, which
        # holds them, is never read to authorize a request.
        raise AssertionError("validate_can_detect_issues read the tracking store")

    monkeypatch.setattr(a, "_get_tracking_store", read_the_store)

    def secret_permission(secret_id):
        secret_checks.append(secret_id)
        return SimpleNamespace(can_use=can_use)

    monkeypatch.setattr(a, "_get_gateway_secret_permission", secret_permission)
    app = flask.Flask(__name__)
    with app.test_request_context(data=json.dumps(body), content_type="application/json"):
        return a.validate_can_detect_issues(), secret_checks


def test_detect_issues_requires_creating_a_run_in_the_experiment(monkeypatch):
    body = {"experiment_id": "e1", "model": "gateway:/e"}
    assert _run_detect_issues(monkeypatch, body, can_create=True) == (True, [])
    assert _run_detect_issues(monkeypatch, body, can_create=False) == (False, [])
    assert _run_detect_issues(monkeypatch, {}, can_create=True) == (False, [])


def test_detect_issues_requires_searching_the_experiments_traces(monkeypatch):
    # The job searches and reads the traces straight from the store, so the request is held to
    # what a trace search with the same filter requires.
    body = {"experiment_id": "e1", "model": "gateway:/e", "filter_string": "tags.env = 'prod'"}
    searches = []
    assert _run_detect_issues(monkeypatch, body, searches=searches) == (True, [])
    assert searches == [(["e1"], ("tags.env = 'prod'",))]
    assert _run_detect_issues(monkeypatch, body, can_search=False) == (False, [])


def test_detect_issues_requires_use_on_a_secret_named_in_the_request(monkeypatch):
    # A secret named in the request is decrypted for the run.
    body = {"experiment_id": "e1", "model": "openai:/gpt-5", "secret_id": "s-2"}
    assert _run_detect_issues(monkeypatch, body, can_use=False) == (False, ["s-2"])
    assert _run_detect_issues(monkeypatch, body, can_use=True) == (True, ["s-2"])


@pytest.mark.parametrize(
    "body",
    [
        {"experiment_id": "e1", "model": "openai:/gpt-5"},
        {"experiment_id": "e1", "model": "gateway:/e"},
        # A request without a model passes here and is refused by the handler, which requires one.
        {"experiment_id": "e1"},
    ],
    ids=["provider_model", "gateway_model", "no_model"],
)
def test_detect_issues_checks_no_secret_when_the_request_names_none(monkeypatch, body):
    # The server's own key and a gateway endpoint's credential aren't the caller's to be checked
    # for. Neither is the secret saved in the detection schedule, which a run never uses.
    assert _run_detect_issues(monkeypatch, body) == (True, [])


def _run_cancel_detection(monkeypatch, *, can_update=True, run=True):
    monkeypatch.setattr(a, "authenticate_request", lambda: SimpleNamespace(username="u"))

    def authorize_run(action):
        # A missing run resolves to no requirement, which denies.
        return run and action == "update" and can_update

    monkeypatch.setattr(a, "_authorize_run", authorize_run)
    app = flask.Flask(__name__)
    with app.test_request_context(
        "/api/3.0/mlflow/issues/detection-runs/r1/cancel", method="POST", json={"run_id": "r1"}
    ):
        return a.validate_can_cancel_issue_detection_run()


def test_cancel_issue_detection_run_requires_update_on_the_run(monkeypatch):
    assert _run_cancel_detection(monkeypatch, can_update=True) is True
    assert _run_cancel_detection(monkeypatch, can_update=False) is False


def test_cancel_issue_detection_run_denies_a_missing_run(monkeypatch):
    assert _run_cancel_detection(monkeypatch, run=False) is False


def test_detect_issues_requires_that_assessments_are_not_denied(monkeypatch):
    # The job reads and logs assessments through the store, so the run's create carries the
    # assessment tier, inheriting the experiment when no assessment grant exists.
    creates = []

    def authorize_create(experiment_id, created_type, extra=()):
        creates.append((experiment_id, created_type, list(extra)))
        return True

    monkeypatch.setattr(a, "authenticate_request", lambda: SimpleNamespace(username="u"))
    monkeypatch.setattr(a, "_authorize_create_in_experiment", authorize_create)
    monkeypatch.setattr(a, "_authorize_trace_search", lambda *_: True)
    app = flask.Flask(__name__)
    body = json.dumps({"experiment_id": "e1", "model": "gateway:/e"})
    with app.test_request_context(data=body, content_type="application/json"):
        assert a.validate_can_detect_issues() is True
    assert creates == [
        (
            "e1",
            a.RESOURCE_TYPE_RUN,
            [
                a.Requirement(
                    a.RESOURCE_TYPE_ASSESSMENT,
                    "*",
                    "read",
                    fallback_if_no_grant=((a.RESOURCE_TYPE_EXPERIMENT, "e1"),),
                )
            ],
        )
    ]
