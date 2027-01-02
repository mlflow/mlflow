import mimetypes
import re
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePath
from urllib.parse import parse_qs, urlencode, urlparse

from mlflow.exceptions import MlflowException
from mlflow.utils.annotations import experimental

_VOLUMES_PATH_PREFIX = "/Volumes/"
# Finds `mlflow-attachment://` references anywhere in text, such as a serialized span. A reference
# only holds characters its query can carry unescaped, so it ends at others, such as the `)` closing
# a markdown link. A trailing `.`, `:` or `?` is left out too, since it ends the sentence around it.
_ATTACHMENT_REF_RE = re.compile(r"mlflow-attachment://[\w\-.~%+=&?/:]*[\w\-~%+=&/]", re.ASCII)


def _volume_full_name(volume_path: str) -> str | None:
    """
    Return the full name (``catalog.schema.volume``) of the Unity Catalog Volume that a file
    path such as ``/Volumes/main/agents/media/photo.png`` is in, or None if the path isn't a file
    in a Volume.
    """
    if not volume_path.startswith(_VOLUMES_PATH_PREFIX):
        return None
    parts = volume_path[len(_VOLUMES_PATH_PREFIX) :].split("/")
    # `.` and `..` segments are rejected because they'd point outside the Volume named by the
    # first three segments.
    if len(parts) < 4 or not all(parts) or any(part in {".", ".."} for part in parts):
        return None
    return ".".join(parts[:3])


def _check_volume_file_path(path: str, name: str) -> None:
    if _volume_full_name(path) is None:
        raise MlflowException.invalid_parameter_value(
            f"{name} must be the path of a file in a Unity Catalog Volume, such as "
            f"/Volumes/<catalog>/<schema>/<volume>/<file>. Got: {path!r}"
        )


class Attachment:
    """
    Represents a binary attachment (image, audio, PDF, etc.) that can be logged
    as part of a trace span's inputs or outputs.

    When an Attachment is set as a span input/output value, it is automatically:
    1. Replaced with a reference URI in the span data
    2. Uploaded as a separate artifact file alongside the trace data

    An attachment created with :py:meth:`from_uc_volume` points at a file that's already in a
    Unity Catalog Volume instead, so nothing is uploaded.
    """

    def __init__(self, *, content_type: str, content_bytes: bytes):
        self._id = str(uuid.uuid4())
        self._content_type = content_type
        self._content_bytes = content_bytes
        self._volume_path: str | None = None

    @classmethod
    def from_file(cls, path: str | Path, content_type: str | None = None) -> "Attachment":
        path = Path(path)
        if content_type is None:
            guessed, _ = mimetypes.guess_type(str(path))
            content_type = guessed or "application/octet-stream"
        return cls(content_type=content_type, content_bytes=path.read_bytes())

    @classmethod
    @experimental(version="3.20.0")
    def from_uc_volume(cls, path: str | Path, content_type: str | None = None) -> "Attachment":
        """
        Reference a file that's already in a Unity Catalog Volume, without reading or uploading
        it.

        Set the result as a span input or output like any other attachment. The span stores a
        reference to the file, and whoever reads the trace loads the file from the Volume with
        their own Unity Catalog permissions. MLflow doesn't check that the file exists when the
        span is logged, and never changes or deletes it.

        These references are for traces stored in Unity Catalog. On other traces, the reference
        is still written, with a warning, but readers of the trace may not be able to load the
        file.

        Args:
            path: The file's path in the Volume, such as
                ``/Volumes/main/claims/photos/claim_123.png``.
            content_type: The file's MIME type. If not set, it's guessed from the file extension,
                or ``application/octet-stream`` if the extension isn't known.

        .. code-block:: python
            :caption: Example

            import mlflow
            from mlflow.tracing.attachments import Attachment

            with mlflow.start_span(name="review_claim") as span:
                photo = Attachment.from_uc_volume("/Volumes/main/claims/photos/claim_123.png")
                span.set_inputs({"photo": photo})
        """
        # Strings are checked as passed: converting them to a path first would hide an empty or `.`
        # segment from the check.
        if isinstance(path, PurePath):
            path = path.as_posix()
        _check_volume_file_path(path, "path")
        if content_type is None:
            guessed, _ = mimetypes.guess_type(path)
            content_type = guessed or "application/octet-stream"
        # The file isn't read, so there are no bytes to hold.
        attachment = cls(content_type=content_type, content_bytes=b"")
        attachment._volume_path = path
        return attachment

    @property
    def id(self) -> str:
        return self._id

    @property
    def content_type(self) -> str:
        return self._content_type

    @property
    def content_bytes(self) -> bytes:
        """The attachment's bytes, or ``b""`` for one created with :py:meth:`from_uc_volume`."""
        return self._content_bytes

    @property
    def volume_path(self) -> str | None:
        """The Volume file this attachment points at, if made with :py:meth:`from_uc_volume`."""
        return self._volume_path

    def ref(self, trace_id: str, *, volume_path: str | None = None) -> str:
        """
        Return the ``mlflow-attachment://`` reference that stands in for this attachment in span
        data.

        Args:
            trace_id: ID of the trace the attachment belongs to.
            volume_path: For an attachment stored in a Unity Catalog Volume, the file's path, such
                as ``/Volumes/main/agents/media/photo.png``. Readers fetch the file from this path
                instead of the trace's artifact location.
        """
        params = {"content_type": self._content_type, "trace_id": trace_id}
        # A referenced Volume file isn't read, so its size isn't known.
        if self._volume_path is None:
            params["size"] = str(len(self._content_bytes))
        if volume_path is None:
            volume_path = self._volume_path
        if volume_path is not None:
            _check_volume_file_path(volume_path, "volume_path")
            params["volume_path"] = volume_path
        return f"mlflow-attachment://{self._id}?{urlencode(params)}"

    @staticmethod
    def parse_ref(ref_uri: str) -> dict[str, str | int | None] | None:
        parsed = urlparse(ref_uri)
        if parsed.scheme != "mlflow-attachment":
            return None
        params = parse_qs(parsed.query)
        attachment_id = parsed.hostname
        content_type = params.get("content_type", [None])[0]
        trace_id = params.get("trace_id", [None])[0]
        if not attachment_id or not content_type or not trace_id:
            return None
        size_str = params.get("size", [None])[0]
        try:
            size = int(size_str) if size_str else None
        except ValueError:
            size = None
        if size is not None and size <= 0:
            size = None
        volume_path = params.get("volume_path", [None])[0]
        if volume_path is not None and _volume_full_name(volume_path) is None:
            return None
        return {
            "attachment_id": attachment_id,
            "content_type": content_type,
            "trace_id": trace_id,
            "size": size,
            "volume_path": volume_path,
        }


@dataclass(frozen=True)
class TraceAttachment:
    """
    An attachment that a span of a trace references, as returned by
    :py:func:`mlflow.get_trace_attachments`.

    Args:
        span_id: ID of the span that references the attachment.
        ref: The ``mlflow-attachment://`` reference in the span.
        content_type: The attachment's MIME type.
        volume_path: The Unity Catalog Volume file the attachment is stored in, or ``None`` for
            an attachment stored in the trace's artifact location.
        content: The attachment's bytes, or ``None`` if it couldn't be read.
        error: Why the attachment couldn't be read, or ``None`` if it was.
    """

    span_id: str
    ref: str
    content_type: str
    volume_path: str | None
    content: bytes | None
    error: str | None
