import contextlib
import io
import threading
from unittest import mock

import pytest
import requests
from databricks.sdk.errors import PermissionDenied

import mlflow
from mlflow.entities.trace_state import TraceState
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import PERMISSION_DENIED
from mlflow.tracing.attachments import Attachment
from mlflow.tracing.client import TracingClient
from mlflow.tracing.constant import TraceMetadataKey
from mlflow.tracing.utils.copy import copy_trace_to_experiment
from mlflow.utils.mlflow_tags import MLFLOW_ARTIFACT_LOCATION
from mlflow.version import IS_TRACING_SDK_ONLY

from tests.tracing.helper import skip_when_testing_trace_sdk

if not IS_TRACING_SDK_ONLY:
    from mlflow.server import handlers
    from mlflow.server.constants import ARTIFACTS_DESTINATION_ENV_VAR, SERVE_ARTIFACTS_ENV_VAR


def test_attachment_roundtrip_with_local_tracking():
    image_bytes = b"\x89PNG\r\n\x1a\n fake png content"
    audio_bytes = b"RIFF fake wav content"

    with mlflow.start_span(name="integration-span") as span:
        span.set_inputs({
            "prompt": "describe this",
            "image": Attachment(content_type="image/png", content_bytes=image_bytes),
        })
        span.set_outputs({
            "audio": Attachment(content_type="audio/wav", content_bytes=audio_bytes),
            "text": "a cat",
        })
        trace_id = span.trace_id

    # Retrieve the trace and verify reference URIs are stored
    mlflow.flush_trace_async_logging()
    trace = mlflow.get_trace(trace_id)
    root_span = trace.data.spans[0]

    assert root_span.inputs["prompt"] == "describe this"
    assert root_span.outputs["text"] == "a cat"

    image_ref = root_span.inputs["image"]
    audio_ref = root_span.outputs["audio"]

    image_parsed = Attachment.parse_ref(image_ref)
    audio_parsed = Attachment.parse_ref(audio_ref)

    assert image_parsed["content_type"] == "image/png"
    assert image_parsed["trace_id"] == trace_id
    assert audio_parsed["content_type"] == "audio/wav"
    assert audio_parsed["trace_id"] == trace_id

    # Verify the attachment files were written to the artifact repo
    from mlflow.tracing.client import TracingClient

    tracking_uri = mlflow.get_tracking_uri()
    client = TracingClient(tracking_uri)
    trace_info = client.get_trace_info(trace_id)
    artifact_repo = client._get_artifact_repo_for_trace(trace_info)

    stored_image = artifact_repo.download_trace_attachment(image_parsed["attachment_id"])
    stored_audio = artifact_repo.download_trace_attachment(audio_parsed["attachment_id"])

    assert stored_image == image_bytes
    assert stored_audio == audio_bytes


@skip_when_testing_trace_sdk
def test_attachment_upload_inside_server_with_proxied_artifact_root(tmp_path, monkeypatch):
    # Inside the tracking server (e.g. AI Gateway usage tracking), the tracking URI is the
    # backend store URI and the trace artifact location is `mlflow-artifacts:`.
    monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "true")
    monkeypatch.setenv(ARTIFACTS_DESTINATION_ENV_VAR, str(tmp_path))
    mlflow.set_experiment(
        experiment_id=mlflow.create_experiment("exp", artifact_location="mlflow-artifacts:/exp")
    )
    image_bytes = b"\x89PNG\r\n\x1a\n fake png content"

    with mock.patch("mlflow.tracing.export.mlflow_v3._logger.warning") as mock_warning:
        with mlflow.start_span(name="span") as span:
            span.set_inputs({
                "image": Attachment(content_type="image/png", content_bytes=image_bytes)
            })
        mlflow.flush_trace_async_logging()

    mock_warning.assert_not_called()
    trace = mlflow.get_trace(span.trace_id)
    assert trace.info.tags[MLFLOW_ARTIFACT_LOCATION].startswith("mlflow-artifacts:/exp/")
    attachment_id = Attachment.parse_ref(trace.data.spans[0].inputs["image"])["attachment_id"]
    artifact_repo = handlers._get_trace_artifact_repo(trace.info)
    assert artifact_repo.download_trace_attachment(attachment_id) == image_bytes


def _volume_ref(volume_path):
    attachment = Attachment(content_type="image/png", content_bytes=b"img")
    return attachment.ref("tr-123", volume_path=volume_path)


def _logged_referenced_volumes(trace_id):
    mlflow.flush_trace_async_logging()
    metadata = mlflow.get_trace(trace_id).info.trace_metadata
    prefix = TraceMetadataKey.REFERENCED_VOLUME_PREFIX
    keys = [key for key in metadata if key.startswith(prefix)]
    assert all(metadata[key] == "1" for key in keys)
    return sorted(key.removeprefix(prefix) for key in keys)


def test_trace_records_volumes_its_references_point_to():
    with mlflow.start_span(name="root") as root:
        root.set_inputs({"photo": _volume_ref("/Volumes/main/claims/photos/a.png")})
        with mlflow.start_span(name="model") as child:
            child.set_inputs({
                "messages": [{"content": [_volume_ref("/Volumes/main/agents/media/tr/b.png")]}]
            })
            child.set_outputs({"image": _volume_ref("/Volumes/main/claims/photos/c.png")})

    assert _logged_referenced_volumes(root.trace_id) == ["main.agents.media", "main.claims.photos"]


def test_setting_inputs_again_drops_volumes_no_longer_referenced():
    with mlflow.start_span(name="root") as root:
        root.set_inputs({"photo": _volume_ref("/Volumes/main/claims/photos/a.png")})
        with mlflow.start_span(name="model") as child:
            child.set_inputs({"image": _volume_ref("/Volumes/main/agents/media/tr/b.png")})
            child.set_inputs({"image": _volume_ref("/Volumes/main/claims/photos/a.png")})

    assert _logged_referenced_volumes(root.trace_id) == ["main.claims.photos"]


def test_trace_records_volumes_of_references_inside_text_and_dict_keys():
    photo = _volume_ref("/Volumes/main/claims/photos/a.png")
    media = _volume_ref("/Volumes/main/agents/media/tr/b.png")
    with mlflow.start_span(name="root") as root:
        root.set_inputs({"note": f"see {photo} for the damage", "by_ref": {media: "chart"}})

    assert _logged_referenced_volumes(root.trace_id) == ["main.agents.media", "main.claims.photos"]


def test_volume_stays_recorded_when_another_span_recomputes_during_an_update(monkeypatch):
    import mlflow.entities.span as span_module

    find_referenced_volumes = span_module._find_referenced_volumes
    with mlflow.start_span(name="root") as root:
        root.set_inputs({"photo": _volume_ref("/Volumes/main/claims/photos/a.png")})
        with mlflow.start_span(name="model") as child:
            # Another span combines the trace's Volumes while the root's references are being
            # found again, as a parallel span update could.
            def find_while_another_span_recomputes(serialized):
                child._update_trace_referenced_volumes()
                return find_referenced_volumes(serialized)

            monkeypatch.setattr(
                span_module, "_find_referenced_volumes", find_while_another_span_recomputes
            )
            root.set_inputs({"photo": _volume_ref("/Volumes/main/claims/photos/a.png")})
            monkeypatch.setattr(span_module, "_find_referenced_volumes", find_referenced_volumes)

    assert _logged_referenced_volumes(root.trace_id) == ["main.claims.photos"]


def test_trace_without_volume_references_records_no_volumes():
    with mlflow.start_span(name="root") as span:
        span.set_inputs({
            "image": Attachment(content_type="image/png", content_bytes=b"img"),
            "note": "see /Volumes/main/claims/photos/a.png",
        })

    assert _logged_referenced_volumes(span.trace_id) == []


def test_volume_name_too_long_for_its_metadata_key_is_skipped(monkeypatch):
    monkeypatch.setattr("mlflow.entities.span._referenced_volume_name_warning_logged", False)
    long_volume = "v" * 220
    with (
        mock.patch("mlflow.entities.span._logger.warning") as mock_warning,
        mlflow.start_span(name="root") as span,
    ):
        span.set_inputs({
            "photos": [
                _volume_ref(f"/Volumes/main/claims/{long_volume}/a.png"),
                _volume_ref("/Volumes/main/claims/photos/b.png"),
            ]
        })

    assert _logged_referenced_volumes(span.trace_id) == ["main.claims.photos"]
    mock_warning.assert_called_once()
    assert f"main.claims.{long_volume}" in mock_warning.call_args[0][0]


def test_volume_file_reference_on_trace_outside_uc_is_kept_with_a_warning(monkeypatch):
    monkeypatch.setattr("mlflow.entities.span._volume_file_reference_warning_logged", False)
    path = "/Volumes/main/claims/photos/claim_1.png"
    with (
        mock.patch("mlflow.entities.span._logger.warning") as mock_warning,
        mlflow.start_span(name="root") as span,
    ):
        span.set_inputs({
            "photo": Attachment.from_uc_volume(path),
            "scan": Attachment.from_uc_volume("/Volumes/main/claims/scans/claim_1.pdf"),
        })
        uploads = dict(span._attachments)

    assert uploads == {}
    mock_warning.assert_called_once()
    assert "stored in Unity Catalog" in mock_warning.call_args[0][0]
    mlflow.flush_trace_async_logging()
    stored = mlflow.get_trace(span.trace_id).data.spans[0].inputs
    assert Attachment.parse_ref(stored["photo"])["volume_path"] == path
    assert _logged_referenced_volumes(span.trace_id) == ["main.claims.photos", "main.claims.scans"]


def _log_trace_with_attachments():
    image, audio, pdf = b"image bytes", b"audio bytes", b"%PDF pdf bytes"
    with mlflow.start_span(name="root") as root:
        root.set_inputs({"image": Attachment(content_type="image/png", content_bytes=image)})
        root.set_outputs({"audio": Attachment(content_type="audio/wav", content_bytes=audio)})
        with mlflow.start_span(name="child") as child:
            child.set_inputs({
                "report": Attachment(content_type="application/pdf", content_bytes=pdf)
            })
    mlflow.flush_trace_async_logging()
    return root, child, {"image/png": image, "audio/wav": audio, "application/pdf": pdf}


def test_get_trace_attachments_downloads_attachments_from_every_span():
    root, child, expected = _log_trace_with_attachments()

    attachments = mlflow.get_trace_attachments(root.trace_id)

    assert {(a.span_id, a.content_type) for a in attachments} == {
        (root.span_id, "image/png"),
        (root.span_id, "audio/wav"),
        (child.span_id, "application/pdf"),
    }
    for attachment in attachments:
        assert attachment.content == expected[attachment.content_type]
        assert attachment.error is None
        assert attachment.volume_path is None
        assert Attachment.parse_ref(attachment.ref)["content_type"] == attachment.content_type


def test_get_trace_attachments_accepts_a_trace_and_one_span():
    root, child, expected = _log_trace_with_attachments()
    trace = mlflow.get_trace(root.trace_id)

    attachments = mlflow.get_trace_attachments(trace, span_id=child.span_id)

    assert [(a.span_id, a.content) for a in attachments] == [
        (child.span_id, expected["application/pdf"])
    ]


def test_get_trace_attachments_rejects_unknown_trace_and_span():
    root, _, _ = _log_trace_with_attachments()

    with pytest.raises(MlflowException, match="Span 'missing' not found in trace"):
        mlflow.get_trace_attachments(root.trace_id, span_id="missing")
    with pytest.raises(MlflowException, match="tr-0000"):
        mlflow.get_trace_attachments("tr-0000")


def test_get_trace_attachments_raises_the_error_that_stopped_the_trace_from_loading():
    error = MlflowException("no SELECT on the spans table", error_code=PERMISSION_DENIED)
    with (
        mock.patch.object(TracingClient, "get_trace", side_effect=error),
        pytest.raises(MlflowException, match="no SELECT on the spans table") as exc_info,
    ):
        mlflow.get_trace_attachments("tr-0000")

    assert exc_info.value is error


_SIGNED_URL = "https://bucket.s3.amazonaws.com/file?X-Amz-Signature=abc123"


def _storage_error(status_code):
    response = requests.Response()
    response.status_code = status_code
    response.reason = "Forbidden"
    return requests.HTTPError(
        f"{status_code} Client Error: Forbidden for url: {_SIGNED_URL}. Response text: <Error/>",
        response=response,
    )


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (_storage_error(403), "403 Forbidden"),
        (requests.ConnectionError(f"Max retries exceeded with url: {_SIGNED_URL}"), "Connection"),
    ],
    ids=["http-error", "connection-error"],
)
def test_get_trace_attachments_errors_leave_out_the_signed_url(error, reason):
    root, _, _ = _log_trace_with_attachments()
    trace = mlflow.get_trace(root.trace_id)

    repo = mock.MagicMock()
    repo.download_trace_attachment.side_effect = error
    with mock.patch.object(TracingClient, "_get_artifact_repo_for_trace", return_value=repo):
        attachments = mlflow.get_trace_attachments(trace)
    # The trace's own data is downloaded with a signed URL too.
    with (
        mock.patch.object(TracingClient, "get_trace", side_effect=error),
        pytest.raises(MlflowException, match=f"Can't load trace 'tr-0000': {reason}") as exc_info,
    ):
        mlflow.get_trace_attachments("tr-0000")

    assert len(attachments) == 3
    for message in [exc_info.value.message, *(a.error for a in attachments)]:
        assert reason in message
        assert "X-Amz-Signature" not in message
        assert "<Error/>" not in message


@pytest.mark.parametrize("app_catches_it", [True, False])
def test_trace_is_saved_when_get_trace_attachments_raises_inside_it(app_catches_it):
    with (
        pytest.raises(MlflowException, match="tr-0000")
        if not app_catches_it
        else contextlib.nullcontext()
    ):
        with mlflow.start_span(name="app") as span:
            span.set_inputs({"question": "hi"})
            try:
                mlflow.get_trace_attachments("tr-0000")
            except MlflowException:
                if not app_catches_it:
                    raise
    mlflow.flush_trace_async_logging()

    trace = mlflow.get_trace(span.trace_id)
    assert trace.data.spans[0].inputs == {"question": "hi"}
    assert trace.info.state == (TraceState.OK if app_catches_it else TraceState.ERROR)


def test_get_trace_attachments_waits_for_pending_trace_writes(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "true")
    read_attempted = threading.Event()
    start_trace = TracingClient.start_trace
    get_trace = TracingClient.get_trace

    def start_trace_after_first_read(self, *args, **kwargs):
        assert read_attempted.wait(timeout=30)
        return start_trace(self, *args, **kwargs)

    def get_trace_and_signal(self, *args, **kwargs):
        try:
            return get_trace(self, *args, **kwargs)
        finally:
            read_attempted.set()

    # Hold the write back until the first read has missed, so the result needs the flush.
    with (
        mock.patch.object(TracingClient, "start_trace", start_trace_after_first_read),
        mock.patch.object(TracingClient, "get_trace", get_trace_and_signal),
    ):
        with mlflow.start_span(name="root") as span:
            span.set_inputs({"image": Attachment(content_type="image/png", content_bytes=b"png")})
        attachments = mlflow.get_trace_attachments(span.trace_id)

    assert [a.content for a in attachments] == [b"png"]


def test_get_trace_attachments_reads_a_copied_trace_from_the_original():
    root, _, expected = _log_trace_with_attachments()
    copied_id = copy_trace_to_experiment(mlflow.get_trace(root.trace_id).to_dict())
    mlflow.flush_trace_async_logging()
    copied = mlflow.get_trace(copied_id)
    assert copied.info.trace_id != root.trace_id

    with mock.patch.object(
        TracingClient, "get_trace_info", autospec=True, side_effect=TracingClient.get_trace_info
    ) as mock_get_trace_info:
        attachments = mlflow.get_trace_attachments(copied)

    assert {a.content_type: a.content for a in attachments} == expected
    assert [a.error for a in attachments] == [None, None, None]
    # The original is looked up once, not once per attachment.
    assert [c.args[1] for c in mock_get_trace_info.call_args_list] == [root.trace_id]


def test_get_trace_attachments_reads_a_merged_trace_from_both_traces():
    source, _, expected = _log_trace_with_attachments()
    with mlflow.start_span(name="parent") as parent:
        parent.set_inputs({"own": Attachment(content_type="image/gif", content_bytes=b"gif")})
        mlflow.add_trace(mlflow.get_trace(source.trace_id))
    mlflow.flush_trace_async_logging()

    attachments = mlflow.get_trace_attachments(parent.trace_id)

    assert {a.content_type: a.content for a in attachments} == expected | {"image/gif": b"gif"}
    assert all(a.error is None for a in attachments)


def test_get_trace_attachments_reports_a_copied_trace_whose_original_was_deleted():
    root, _, _ = _log_trace_with_attachments()
    trace = mlflow.get_trace(root.trace_id)
    copied_id = copy_trace_to_experiment(trace.to_dict())
    mlflow.flush_trace_async_logging()
    TracingClient().delete_traces(trace.info.experiment_id, trace_ids=[root.trace_id])

    attachments = mlflow.get_trace_attachments(copied_id)

    assert len(attachments) == 3
    for attachment in attachments:
        assert attachment.content is None
        assert f"from the artifact location of trace '{root.trace_id}'" in attachment.error


def test_get_trace_attachments_reports_errors_per_attachment():
    readable_path = "/Volumes/main/claims/photos/claim_1.png"
    denied_path = "/Volumes/main/claims/scans/claim_1.pdf"
    with mlflow.start_span(name="root") as span:
        # A reference whose file was never stored with the trace.
        missing_ref = Attachment(content_type="image/png", content_bytes=b"x").ref(span.trace_id)
        span.set_inputs({
            "stored": Attachment(content_type="image/png", content_bytes=b"stored bytes"),
            "missing": missing_ref,
            "readable": Attachment.from_uc_volume(readable_path),
            "denied": Attachment.from_uc_volume(denied_path),
        })
    mlflow.flush_trace_async_logging()

    # The Files API is an external Databricks service, so it's mocked here.
    files = mock.MagicMock()

    def download(path):
        if path != readable_path:
            raise PermissionDenied("denied")
        return mock.MagicMock(contents=io.BytesIO(b"volume bytes"))

    files.download.side_effect = download
    with mock.patch.object(TracingClient, "_volume_files", files):
        attachments = mlflow.get_trace_attachments(span.trace_id)

    by_ref = {a.ref: a for a in attachments}
    assert len(attachments) == 4
    stored = next(a for a in attachments if a.content == b"stored bytes")
    assert stored.error is None
    assert by_ref[missing_ref].content is None
    assert by_ref[missing_ref].error.startswith("Can't read attachment ")
    readable = next(a for a in attachments if a.volume_path == readable_path)
    assert (readable.content, readable.error) == (b"volume bytes", None)
    denied = next(a for a in attachments if a.volume_path == denied_path)
    assert denied.content is None
    assert "needs READ VOLUME on the Unity Catalog Volume main.claims.scans" in denied.error


def test_get_trace_attachments_downloads_a_file_referenced_twice_once():
    path = "/Volumes/main/claims/photos/claim_1.png"
    with mlflow.start_span(name="root") as root:
        root.set_inputs({"photo": Attachment.from_uc_volume(path)})
        with mlflow.start_span(name="child") as child:
            child.set_inputs({"photo": Attachment.from_uc_volume(path)})
    mlflow.flush_trace_async_logging()
    files = mock.MagicMock()
    files.download.return_value = mock.MagicMock(contents=io.BytesIO(b"volume bytes"))

    with mock.patch.object(TracingClient, "_volume_files", files):
        attachments = mlflow.get_trace_attachments(root.trace_id)

    assert [(a.span_id, a.content) for a in attachments] == [
        (root.span_id, b"volume bytes"),
        (child.span_id, b"volume bytes"),
    ]
    files.download.assert_called_once_with(path)
