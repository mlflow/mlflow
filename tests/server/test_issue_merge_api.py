import hmac
import json
from unittest import mock

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from mlflow.server import auth, issue_merge_api

WEBHOOK_PATH = issue_merge_api.ISSUE_MERGE_WEBHOOK_PATH
GITHUB_REPO = "https://github.com/example/project"
SECRET = "test-webhook-secret"


@pytest.fixture
def webhook(monkeypatch):
    monkeypatch.setenv("MLFLOW_ISSUE_MERGE_WEBHOOK_SECRET", SECRET)
    monkeypatch.setenv("MLFLOW_ISSUE_MERGE_WEBHOOK_REPOSITORY", GITHUB_REPO)
    monkeypatch.setenv("MLFLOW_ISSUE_MERGE_WEBHOOK_EXPERIMENT_ID", "1")
    monkeypatch.setenv("MLFLOW_BASIC_AUTH_FAIL_CLOSED", "true")
    resolver = mock.Mock()
    monkeypatch.setattr(issue_merge_api, "_resolve_target_issues", resolver)

    app = FastAPI()
    app.include_router(issue_merge_api.issue_merge_router)

    @app.get("/gateway/mlflow/v1/models")
    async def list_models():
        pytest.fail("The models route requires MLflow authentication")

    auth.add_fastapi_permission_middleware(app)
    return TestClient(app), resolver


def _github_delivery(*, merged=True, repository=GITHUB_REPO):
    body = json.dumps({
        "action": "closed",
        "pull_request": {"merged": merged, "number": 42},
        "repository": {"html_url": repository},
    }).encode()
    return body, {
        "X-GitHub-Event": "pull_request",
        "X-Hub-Signature-256": "sha256=" + hmac.digest(SECRET.encode(), body, "sha256").hex(),
    }


def test_signed_github_merge_with_basic_auth_enabled(webhook):
    client, resolver = webhook
    body, headers = _github_delivery()
    assert client.post(WEBHOOK_PATH, content=body, headers=headers).status_code == 204
    resolver.assert_called_once_with(issue_merge_api._MergeTarget(GITHUB_REPO, 1, True), 42)
    assert client.get("/gateway/mlflow/v1/models").status_code == 401


@pytest.mark.parametrize("signature", [None, "sha256=invalid"])
def test_github_rejects_invalid_signature(webhook, signature):
    client, resolver = webhook
    headers = {"X-Hub-Signature-256": signature} if signature else {}
    assert client.post(WEBHOOK_PATH, content=b"{}", headers=headers).status_code == 401
    resolver.assert_not_called()


@pytest.mark.parametrize(
    ("merged", "repository"), [(False, GITHUB_REPO), (True, GITHUB_REPO + "-other")]
)
def test_github_ignores_other_events(webhook, merged, repository):
    client, resolver = webhook
    body, headers = _github_delivery(merged=merged, repository=repository)
    assert client.post(WEBHOOK_PATH, content=body, headers=headers).status_code == 204
    resolver.assert_not_called()


def test_gitlab_rejects_wrong_token(webhook, monkeypatch):
    client, resolver = webhook
    monkeypatch.setenv(
        "MLFLOW_ISSUE_MERGE_WEBHOOK_REPOSITORY", "https://gitlab.com/example/project"
    )
    assert client.post(WEBHOOK_PATH, headers={"X-Gitlab-Token": "invalid"}).status_code == 401
    resolver.assert_not_called()


def test_webhook_body_limit_and_missing_secret(webhook, monkeypatch):
    client, resolver = webhook
    headers = {"X-Hub-Signature-256": "sha256=invalid"}
    body = b"x" * (issue_merge_api._MAX_WEBHOOK_BODY_BYTES + 1)
    assert client.post(WEBHOOK_PATH, content=body, headers=headers).status_code == 413
    monkeypatch.delenv("MLFLOW_ISSUE_MERGE_WEBHOOK_SECRET")
    assert client.post(WEBHOOK_PATH).status_code == 404
    resolver.assert_not_called()
