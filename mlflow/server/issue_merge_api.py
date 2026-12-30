import hmac
import json
import os
from dataclasses import dataclass

import anyio
from fastapi import APIRouter, HTTPException, Request, Response

from mlflow.environment_variables import (
    MLFLOW_ENABLE_WORKSPACES,
    MLFLOW_ISSUE_MERGE_WEBHOOK_EXPERIMENT_ID,
    MLFLOW_ISSUE_MERGE_WEBHOOK_REPOSITORY,
    MLFLOW_ISSUE_MERGE_WEBHOOK_SECRET,
    MLFLOW_ISSUE_MERGE_WEBHOOK_WORKSPACE,
)
from mlflow.exceptions import MlflowException
from mlflow.server.constants import ARTIFACTS_ONLY_ENV_VAR
from mlflow.server.handlers import _get_tracking_store
from mlflow.server.workspace_helpers import resolve_workspace_from_header
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.utils.issue_utils import read_issue_pull_request_link
from mlflow.utils.workspace_context import ServerWorkspaceContext

ISSUE_MERGE_WEBHOOK_PATH = "/api/3.0/mlflow/issues/merge-webhook"
issue_merge_router = APIRouter()
_MAX_WEBHOOK_BODY_BYTES = 1024 * 1024


@dataclass(frozen=True)
class _MergeTarget:
    repository: str
    experiment_id: int
    is_github: bool

    @property
    def url_prefix(self) -> str:
        return self.repository + ("/pull/" if self.is_github else "/-/merge_requests/")


def _configured_target() -> _MergeTarget:
    repository = MLFLOW_ISSUE_MERGE_WEBHOOK_REPOSITORY.get()
    experiment_id = MLFLOW_ISSUE_MERGE_WEBHOOK_EXPERIMENT_ID.get()
    if not repository or experiment_id is None:
        raise HTTPException(status_code=404)
    target = _MergeTarget(
        repository.rstrip("/"), experiment_id, repository.startswith("https://github.com/")
    )
    try:
        read_issue_pull_request_link(f"{target.url_prefix}1")
    except MlflowException:
        raise HTTPException(status_code=503, detail="Invalid issue merge webhook target") from None
    return target


async def _authenticated_event(request: Request, is_github: bool, secret: str) -> dict[str, object]:
    expected = secret.encode()
    provided = request.headers.get(
        "X-Hub-Signature-256" if is_github else "X-Gitlab-Token", ""
    ).encode()
    if not provided or (not is_github and not hmac.compare_digest(expected, provided)):
        raise HTTPException(status_code=401)

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _MAX_WEBHOOK_BODY_BYTES:
            raise HTTPException(status_code=413)
        body.extend(chunk)

    if is_github:
        signature = b"sha256=" + hmac.digest(expected, body, "sha256").hex().encode()
        if not hmac.compare_digest(signature, provided):
            raise HTTPException(status_code=401)

    try:
        event = json.loads(body)
    except (ValueError, RecursionError):
        raise HTTPException(status_code=400, detail="Invalid merge webhook payload") from None
    if not isinstance(event, dict):
        raise HTTPException(status_code=400, detail="Invalid merge webhook payload")
    return event


def _confirmed_merge_number(
    request: Request, event: dict[str, object], target: _MergeTarget
) -> int | None:
    if target.is_github:
        if (
            request.headers.get("X-GitHub-Event") != "pull_request"
            or event.get("action") != "closed"
        ):
            return None
        change = event.get("pull_request")
        project = event.get("repository")
        if not isinstance(change, dict) or change.get("merged") is not True:
            return None
        project_url = project.get("html_url") if isinstance(project, dict) else None
        if not isinstance(project_url, str) or project_url.lower() != target.repository.lower():
            return None
        number = change.get("number")
    else:
        if event.get("object_kind") != "merge_request":
            return None
        change = event.get("object_attributes")
        project = event.get("project")
        if (
            not isinstance(change, dict)
            or change.get("action") != "merge"
            or change.get("state") != "merged"
        ):
            return None
        if not isinstance(project, dict) or project.get("web_url") != target.repository:
            return None
        number = change.get("iid")
    return number if type(number) is int and 0 < number < 2**53 else None


def _resolve_target_issues(target: _MergeTarget, number: int) -> None:
    store = _get_tracking_store()
    if not isinstance(store, SqlAlchemyStore):
        raise HTTPException(
            status_code=503, detail="Issue merge events require a SQL tracking store"
        )
    workspace = None
    if MLFLOW_ENABLE_WORKSPACES.get():
        workspace = resolve_workspace_from_header(MLFLOW_ISSUE_MERGE_WEBHOOK_WORKSPACE.get())
    with ServerWorkspaceContext(workspace.name if workspace else None):
        store.resolve_issues_for_merged_pull_request(
            target.experiment_id, f"{target.url_prefix}{number}"
        )


@issue_merge_router.post(ISSUE_MERGE_WEBHOOK_PATH)
async def handle_issue_merge_webhook(request: Request):
    if os.environ.get(ARTIFACTS_ONLY_ENV_VAR):
        raise HTTPException(status_code=503)
    if not (secret := MLFLOW_ISSUE_MERGE_WEBHOOK_SECRET.get()):
        raise HTTPException(status_code=404)
    target = _configured_target()
    event = await _authenticated_event(request, target.is_github, secret)
    if number := _confirmed_merge_number(request, event, target):
        await anyio.to_thread.run_sync(_resolve_target_issues, target, number)
    return Response(status_code=204)
