"""
Native FastAPI artifact upload and download endpoints.

When MLflow runs under uvicorn/FastAPI (the default), these endpoints handle
artifact upload and download requests directly via ASGI, bypassing the WSGI
bridge and avoiding full-body buffering. This enables true streaming for large
artifact transfers.

When MLflow runs under gunicorn/waitress (Flask-only), the Flask handlers in
handlers.py serve these same URL patterns as the natural fallback.
"""

import asyncio
import json
import logging
import os
import posixpath
import tempfile

import anyio
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.types import Receive, Scope, Send

from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import ENDPOINT_NOT_FOUND
from mlflow.server.artifact_transfer import (
    reject_proxied_artifact_download,
    reject_proxied_artifact_upload,
)
from mlflow.store.artifact.artifact_repo import StreamUploadMixin
from mlflow.store.tracking.skill_registry.artifact_paths import is_skill_upload_namespace
from mlflow.utils.mime_type_utils import _guess_mime_type
from mlflow.utils.uri import validate_path_is_safe

_logger = logging.getLogger(__name__)

artifact_router = APIRouter()


class _TempFileResponse(FileResponse):
    """A ``FileResponse`` that removes its temporary directory once sending ends."""

    def __init__(self, path: str, tmp_dir: tempfile.TemporaryDirectory, **kwargs):
        super().__init__(path, **kwargs)
        self._tmp_dir = tmp_dir

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # `finally` (not a background task) so the directory is also removed when the
        # client disconnects mid-download. The shield keeps cancellation from skipping it.
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(self._tmp_dir.cleanup)


def _is_serving_proxied_artifacts() -> bool:
    from mlflow.server import SERVE_ARTIFACTS_ENV_VAR

    return os.environ.get(SERVE_ARTIFACTS_ENV_VAR, "false") == "true"


def _get_artifact_repo():
    from mlflow.server import ARTIFACTS_DESTINATION_ENV_VAR
    from mlflow.server.handlers import _get_artifact_repo_mlflow_artifacts

    if ARTIFACTS_DESTINATION_ENV_VAR not in os.environ:
        raise HTTPException(status_code=503, detail="Artifact serving is not configured.")
    return _get_artifact_repo_mlflow_artifacts()


def _artifact_serving_disabled_response() -> JSONResponse:
    # 404 rather than 503: the client retries 503 as a transient failure.
    e = MlflowException(
        "Artifact serving is disabled. Run `mlflow server` with `--serve-artifacts` to enable.",
        error_code=ENDPOINT_NOT_FOUND,
    )
    return JSONResponse(
        status_code=e.get_http_status_code(), content=json.loads(e.serialize_as_json())
    )


def _get_workspace_scoped_path(artifact_path: str) -> str:
    from mlflow.server.handlers import _get_workspace_scoped_repo_path_if_enabled

    return _get_workspace_scoped_repo_path_if_enabled(artifact_path)


def _content_disposition(filename: str) -> str:
    from mlflow.server.handlers import _content_disposition_attachment

    return _content_disposition_attachment(filename)


@artifact_router.get(
    "/api/2.0/mlflow-artifacts/artifacts/{artifact_path:path}",
    dependencies=[Depends(reject_proxied_artifact_download)],
)
@artifact_router.get(
    "/ajax-api/2.0/mlflow-artifacts/artifacts/{artifact_path:path}",
    dependencies=[Depends(reject_proxied_artifact_download)],
)
async def download_artifact(artifact_path: str):
    if not _is_serving_proxied_artifacts():
        return _artifact_serving_disabled_response()

    try:
        artifact_path = validate_path_is_safe(artifact_path)
        artifact_path = _get_workspace_scoped_path(artifact_path)
        artifact_repo = _get_artifact_repo()

        if (local_path := artifact_repo.get_local_path(artifact_path)) is not None:
            abs_path = os.path.abspath(local_path)
            if os.path.isdir(abs_path):
                raise HTTPException(
                    status_code=400,
                    detail=f"Artifact path refers to a directory, not a file: '{artifact_path}'",
                )
            filename = os.path.basename(artifact_path)
            mime_type = _guess_mime_type(abs_path)
            return FileResponse(
                abs_path,
                headers={
                    "Content-Type": mime_type,
                    "Content-Disposition": _content_disposition(filename),
                    "X-Content-Type-Options": "nosniff",
                    "Cache-Control": "no-cache",
                },
            )

        tmp_dir = tempfile.TemporaryDirectory()
        try:
            dst = os.path.abspath(
                await asyncio.to_thread(
                    artifact_repo.download_artifacts, artifact_path, tmp_dir.name
                )
            )
        except Exception:
            tmp_dir.cleanup()
            raise

        if os.path.isdir(dst):
            await asyncio.to_thread(tmp_dir.cleanup)
            raise HTTPException(
                status_code=400,
                detail=f"Artifact path refers to a directory, not a file: '{artifact_path}'",
            )

        # FileResponse honors Range requests, matching the Flask handler.
        return _TempFileResponse(
            dst,
            tmp_dir,
            headers={
                "Content-Type": _guess_mime_type(dst),
                "Content-Disposition": _content_disposition(os.path.basename(artifact_path)),
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "no-cache",
            },
        )
    except HTTPException:
        raise
    except MlflowException as e:
        return JSONResponse(
            status_code=e.get_http_status_code(),
            content=json.loads(e.serialize_as_json()),
        )


@artifact_router.put(
    "/api/2.0/mlflow-artifacts/artifacts/{artifact_path:path}",
    dependencies=[Depends(reject_proxied_artifact_upload)],
)
@artifact_router.put(
    "/ajax-api/2.0/mlflow-artifacts/artifacts/{artifact_path:path}",
    dependencies=[Depends(reject_proxied_artifact_upload)],
)
async def upload_artifact(artifact_path: str, request: Request):
    if not _is_serving_proxied_artifacts():
        return _artifact_serving_disabled_response()

    try:
        artifact_path = validate_path_is_safe(artifact_path)
        if is_skill_upload_namespace(artifact_path):
            raise HTTPException(
                status_code=403,
                detail="Skill upload content is immutable; register a new version instead",
            )
        artifact_path = _get_workspace_scoped_path(artifact_path)
        head, tail = posixpath.split(artifact_path)

        if not tail:
            raise HTTPException(
                status_code=400,
                detail="Artifact path must include a filename (cannot end with '/').",
            )

        artifact_repo = _get_artifact_repo()

        if isinstance(artifact_repo, StreamUploadMixin):
            await artifact_repo.log_artifact_from_async_stream(
                request.stream(),
                tail,
                artifact_path=head or None,
            )
        else:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = os.path.join(tmp_dir, tail)
                with open(tmp_path, "wb") as f:
                    async for chunk in request.stream():
                        await asyncio.to_thread(f.write, chunk)
                await asyncio.to_thread(
                    artifact_repo.log_artifact, tmp_path, artifact_path=head or None
                )

        # Match the Flask handler, which returns an empty `UploadArtifact.Response` as JSON.
        return JSONResponse(content={})
    except MlflowException as e:
        return JSONResponse(
            status_code=e.get_http_status_code(),
            content=json.loads(e.serialize_as_json()),
        )
