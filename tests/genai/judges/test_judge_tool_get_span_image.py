import base64
import io
import json
from typing import Any
from unittest import mock

import pytest
import requests
from databricks.sdk.errors import NotFound, PermissionDenied

import mlflow
from mlflow.genai.judges.tools.get_span_image import (
    _ATTACHMENT_REF_RE,
    GetSpanImageTool,
    SpanImageResult,
)
from mlflow.tracing.attachments import Attachment
from mlflow.tracing.client import TracingClient
from mlflow.tracing.utils.copy import copy_trace_to_experiment
from mlflow.types.llm import ToolDefinition

# 1x1 PNG-ish bytes; content is opaque to the tool, which only base64-encodes it.
_IMAGE_BYTES = b"\x89PNG\r\n\x1a\n fake red png content"
_AUDIO_BYTES = b"RIFF fake wav content"


def _make_trace_with_attachments(inputs: dict[str, Any], outputs: dict[str, Any] | None = None):
    # Persist a real trace whose span carries the given attachments, then reload it
    # so the inputs/outputs hold mlflow-attachment:// refs (as autolog would produce).
    with mlflow.start_span(name="span-with-image") as span:
        span.set_inputs(inputs)
        if outputs is not None:
            span.set_outputs(outputs)
        trace_id = span.trace_id

    mlflow.flush_trace_async_logging()
    trace = mlflow.get_trace(trace_id)
    return trace, trace.data.spans[0].span_id


def test_get_span_image_tool_name():
    assert GetSpanImageTool().name == "get_span_image"


def test_get_span_image_tool_get_definition():
    definition = GetSpanImageTool().get_definition()

    assert isinstance(definition, ToolDefinition)
    assert definition.function.name == "get_span_image"
    assert "mlflow-attachment://" in definition.function.description
    assert "following user message" in definition.function.description
    assert definition.function.parameters.required == ["span_id"]
    assert "attachment_index" in definition.function.parameters.properties
    assert definition.type == "function"


def test_get_span_image_invoke_success():
    trace, span_id = _make_trace_with_attachments({
        "prompt": "describe",
        "image": Attachment(content_type="image/png", content_bytes=_IMAGE_BYTES),
    })

    result = GetSpanImageTool().invoke(trace, span_id)

    assert isinstance(result, SpanImageResult)
    assert result.span_id == span_id
    assert result.content_type == "image/png"
    assert result.data_url.startswith("data:image/png;base64,")

    encoded = result.data_url.split(",", 1)[1]
    assert base64.b64decode(encoded) == _IMAGE_BYTES


def test_get_span_image_reads_a_copied_trace_from_the_original():
    original, _ = _make_trace_with_attachments({
        "image": Attachment(content_type="image/png", content_bytes=_IMAGE_BYTES),
    })
    # `mlflow.genai.evaluate` copies traces from another experiment like this.
    copied_id = copy_trace_to_experiment(original.to_dict())
    mlflow.flush_trace_async_logging()
    copied = mlflow.get_trace(copied_id)
    assert copied.info.trace_id != original.info.trace_id

    result = GetSpanImageTool().invoke(copied, copied.data.spans[0].span_id)

    assert isinstance(result, SpanImageResult)
    assert base64.b64decode(result.data_url.split(",", 1)[1]) == _IMAGE_BYTES


def test_get_span_image_reports_a_failed_download_without_the_signed_url():
    trace, span_id = _make_trace_with_attachments({
        "image": Attachment(content_type="image/png", content_bytes=_IMAGE_BYTES),
    })
    # The judge model is sent the tool's error, so it can't hold the signed storage URL.
    response = requests.Response()
    response.status_code = 403
    response.reason = "Forbidden"
    repo = mock.MagicMock()
    repo.download_trace_attachment.side_effect = requests.HTTPError(
        "403 Client Error: Forbidden for url: https://bucket/file?X-Amz-Signature=abc123",
        response=response,
    )

    with mock.patch.object(TracingClient, "_get_artifact_repo_for_trace", return_value=repo):
        result = GetSpanImageTool().invoke(trace, span_id)

    assert result.startswith("Error: Can't read attachment ")
    assert result.endswith(": 403 Forbidden")
    assert "X-Amz-Signature" not in result


def test_get_span_image_invoke_selects_attachment_index():
    first = b"first image bytes"
    second = b"second image bytes"
    trace, span_id = _make_trace_with_attachments({
        "a": Attachment(content_type="image/png", content_bytes=first),
        "b": Attachment(content_type="image/png", content_bytes=second),
    })

    # Both indices must resolve to a distinct, correctly-decoded image.
    r0 = GetSpanImageTool().invoke(trace, span_id, attachment_index=0)
    r1 = GetSpanImageTool().invoke(trace, span_id, attachment_index=1)

    assert isinstance(r0, SpanImageResult)
    assert isinstance(r1, SpanImageResult)
    decoded = {base64.b64decode(r.data_url.split(",", 1)[1]) for r in (r0, r1)}
    assert decoded == {first, second}


def test_get_span_image_invoke_span_not_found():
    trace, _ = _make_trace_with_attachments({
        "image": Attachment(content_type="image/png", content_bytes=_IMAGE_BYTES)
    })

    result = GetSpanImageTool().invoke(trace, "nonexistent-span")

    assert isinstance(result, str)
    assert "not found" in result


def test_get_span_image_invoke_no_attachment():
    trace, span_id = _make_trace_with_attachments({"prompt": "no image here"})

    result = GetSpanImageTool().invoke(trace, span_id)

    assert isinstance(result, str)
    assert "no mlflow-attachment" in result


def test_get_span_image_invoke_default_skips_non_image_before_image():
    # A non-image attachment sitting before an image one must not shadow the image on
    # the default (no explicit index) call.
    trace, span_id = _make_trace_with_attachments({
        "audio": Attachment(content_type="audio/wav", content_bytes=_AUDIO_BYTES),
        "image": Attachment(content_type="image/png", content_bytes=_IMAGE_BYTES),
    })

    result = GetSpanImageTool().invoke(trace, span_id)

    assert isinstance(result, SpanImageResult)
    assert result.content_type == "image/png"
    assert base64.b64decode(result.data_url.split(",", 1)[1]) == _IMAGE_BYTES


def test_get_span_image_invoke_default_no_image_among_non_images():
    trace, span_id = _make_trace_with_attachments({
        "audio": Attachment(content_type="audio/wav", content_bytes=_AUDIO_BYTES)
    })

    result = GetSpanImageTool().invoke(trace, span_id)

    assert isinstance(result, str)
    assert "no image attachment found" in result


def test_get_span_image_invoke_explicit_index_at_non_image_errors():
    # An explicit index pointing at a non-image ref still reports the non-image error,
    # even when an image ref exists elsewhere in the span.
    trace, span_id = _make_trace_with_attachments({
        "audio": Attachment(content_type="audio/wav", content_bytes=_AUDIO_BYTES),
        "image": Attachment(content_type="image/png", content_bytes=_IMAGE_BYTES),
    })

    # Find the index of the non-image ref so the assertion is order-independent.
    span = next(s for s in trace.data.spans if s.span_id == span_id)
    refs = _ATTACHMENT_REF_RE.findall(json.dumps(span.to_dict(), default=str))
    audio_index = next(
        i for i, ref in enumerate(refs) if Attachment.parse_ref(ref)["content_type"] == "audio/wav"
    )

    result = GetSpanImageTool().invoke(trace, span_id, attachment_index=audio_index)

    assert isinstance(result, str)
    assert "not an image" in result
    assert "audio/wav" in result


def test_get_span_image_invoke_attachment_index_out_of_range():
    trace, span_id = _make_trace_with_attachments({
        "image": Attachment(content_type="image/png", content_bytes=_IMAGE_BYTES)
    })

    result = GetSpanImageTool().invoke(trace, span_id, attachment_index=5)

    assert isinstance(result, str)
    assert "out of range" in result


def test_get_span_image_invoke_rejects_oversized_image(monkeypatch):
    # Build the trace uncapped (the cap also applies at write time), then set a cap
    # smaller than the image bytes -> the tool rejects at fetch rather than inlining it.
    trace, span_id = _make_trace_with_attachments({
        "image": Attachment(content_type="image/png", content_bytes=_IMAGE_BYTES)
    })
    monkeypatch.setenv("MLFLOW_TRACE_MAX_ATTACHMENT_SIZE", str(len(_IMAGE_BYTES) - 1))

    result = GetSpanImageTool().invoke(trace, span_id)

    assert isinstance(result, str)
    assert "exceeding" in result
    assert str(len(_IMAGE_BYTES)) in result


def test_get_span_image_invoke_rejects_oversized_before_download(monkeypatch):
    # The ref advertises the attachment size, so an oversized image is rejected WITHOUT
    # ever downloading it (DoS/memory guard). Patch the downloader to fail if called.
    trace, span_id = _make_trace_with_attachments({
        "image": Attachment(content_type="image/png", content_bytes=_IMAGE_BYTES)
    })
    monkeypatch.setenv("MLFLOW_TRACE_MAX_ATTACHMENT_SIZE", str(len(_IMAGE_BYTES) - 1))

    from mlflow.store.artifact.local_artifact_repo import LocalArtifactRepository

    def _fail_download(self, path):
        raise AssertionError("download_trace_attachment must not be called for oversized image")

    monkeypatch.setattr(LocalArtifactRepository, "download_trace_attachment", _fail_download)

    result = GetSpanImageTool().invoke(trace, span_id)

    assert isinstance(result, str)
    assert "exceeding" in result


def test_get_span_image_invoke_under_limit_returns_image(monkeypatch):
    # Cap larger than the image -> normal success, cap not triggered.
    trace, span_id = _make_trace_with_attachments({
        "image": Attachment(content_type="image/png", content_bytes=_IMAGE_BYTES)
    })
    monkeypatch.setenv("MLFLOW_TRACE_MAX_ATTACHMENT_SIZE", str(len(_IMAGE_BYTES) + 1000))

    result = GetSpanImageTool().invoke(trace, span_id)

    assert isinstance(result, SpanImageResult)
    assert base64.b64decode(result.data_url.split(",", 1)[1]) == _IMAGE_BYTES


def test_get_span_image_invoke_finite_default_cap_applies_when_env_unset(monkeypatch):
    # With the env var unset the read path still caps via the finite default; shrink the
    # default to prove it rejects an image that is under no explicit env limit.
    monkeypatch.delenv("MLFLOW_TRACE_MAX_ATTACHMENT_SIZE", raising=False)
    trace, span_id = _make_trace_with_attachments({
        "image": Attachment(content_type="image/png", content_bytes=_IMAGE_BYTES)
    })
    monkeypatch.setattr(
        "mlflow.genai.judges.tools.get_span_image._DEFAULT_MAX_IMAGE_BYTES",
        len(_IMAGE_BYTES) - 1,
    )

    result = GetSpanImageTool().invoke(trace, span_id)

    assert isinstance(result, str)
    assert "exceeding" in result


def test_get_span_image_invoke_no_env_limit_under_default_returns_image(monkeypatch):
    # Env unset + image well under the finite default -> normal success.
    monkeypatch.delenv("MLFLOW_TRACE_MAX_ATTACHMENT_SIZE", raising=False)
    trace, span_id = _make_trace_with_attachments({
        "image": Attachment(content_type="image/png", content_bytes=_IMAGE_BYTES)
    })

    result = GetSpanImageTool().invoke(trace, span_id)

    assert isinstance(result, SpanImageResult)
    assert base64.b64decode(result.data_url.split(",", 1)[1]) == _IMAGE_BYTES


_VOLUME_PATH = "/Volumes/main/claims/photos/claim_1.png"


def _mock_volume_files(content: bytes = _IMAGE_BYTES, size: int | None = None):
    # The Files API is an external Databricks service, so it's the one thing mocked here.
    files = mock.MagicMock()
    files.get_metadata.return_value = mock.MagicMock(
        content_length=len(content) if size is None else size
    )
    files.download.return_value = mock.MagicMock(contents=io.BytesIO(content))
    return files


def test_get_span_image_reads_volume_file_through_files_api():
    trace, span_id = _make_trace_with_attachments({
        "photo": Attachment.from_uc_volume(_VOLUME_PATH)
    })
    files = _mock_volume_files()

    with mock.patch.object(TracingClient, "_volume_files", files):
        result = GetSpanImageTool().invoke(trace, span_id)

    assert isinstance(result, SpanImageResult)
    assert result.content_type == "image/png"
    assert base64.b64decode(result.data_url.split(",", 1)[1]) == _IMAGE_BYTES
    files.get_metadata.assert_called_once_with(_VOLUME_PATH)
    files.download.assert_called_once_with(_VOLUME_PATH)


def test_get_span_image_reads_volume_file_referenced_in_markdown():
    ref = Attachment.from_uc_volume(_VOLUME_PATH).ref("tr-123")
    trace, span_id = _make_trace_with_attachments(
        {"question": "What does the claim photo show?"},
        outputs={"answer": f"Here it is: ![claim photo]({ref}). It shows a dented door."},
    )
    files = _mock_volume_files()

    with mock.patch.object(TracingClient, "_volume_files", files):
        result = GetSpanImageTool().invoke(trace, span_id)

    assert isinstance(result, SpanImageResult)
    assert base64.b64decode(result.data_url.split(",", 1)[1]) == _IMAGE_BYTES
    files.download.assert_called_once_with(_VOLUME_PATH)


def test_get_span_image_rejects_large_volume_file_whose_ref_understates_its_size(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACE_MAX_ATTACHMENT_SIZE", "100")
    ref = Attachment(content_type="image/png", content_bytes=b"x").ref(
        "tr-123", volume_path=_VOLUME_PATH
    )
    assert Attachment.parse_ref(ref)["size"] == 1
    trace, span_id = _make_trace_with_attachments({"photo": ref})
    files = _mock_volume_files(size=5000)

    with mock.patch.object(TracingClient, "_volume_files", files):
        result = GetSpanImageTool().invoke(trace, span_id)

    assert "5000 bytes, exceeding the 100 byte limit" in result
    files.download.assert_not_called()


def test_get_span_image_rejects_large_volume_file_before_downloading(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACE_MAX_ATTACHMENT_SIZE", "100")
    trace, span_id = _make_trace_with_attachments({
        "photo": Attachment.from_uc_volume(_VOLUME_PATH)
    })
    files = _mock_volume_files(size=5000)

    with mock.patch.object(TracingClient, "_volume_files", files):
        result = GetSpanImageTool().invoke(trace, span_id)

    assert result.startswith("Error: image attachment")
    assert "5000 bytes, exceeding the 100 byte limit" in result
    files.download.assert_not_called()


@pytest.mark.parametrize(
    ("failing_call", "error", "expected"),
    [
        (
            "get_metadata",
            PermissionDenied("denied"),
            "needs READ VOLUME on the Unity Catalog Volume main.claims.photos",
        ),
        (
            "get_metadata",
            NotFound("missing"),
            "wasn't found in the Unity Catalog Volume main.claims.photos",
        ),
        (
            "download",
            PermissionDenied("denied"),
            "needs READ VOLUME on the Unity Catalog Volume main.claims.photos",
        ),
    ],
)
def test_get_span_image_reports_volume_read_errors(failing_call, error, expected):
    trace, span_id = _make_trace_with_attachments({
        "photo": Attachment.from_uc_volume(_VOLUME_PATH)
    })
    files = _mock_volume_files()
    getattr(files, failing_call).side_effect = error

    with mock.patch.object(TracingClient, "_volume_files", files):
        result = GetSpanImageTool().invoke(trace, span_id)

    assert result.startswith(f"Error: Can't read {_VOLUME_PATH}: ")
    assert expected in result
