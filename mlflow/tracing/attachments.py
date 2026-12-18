import mimetypes
import uuid
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qs, urlencode, urlparse

from mlflow.exceptions import MlflowException

_VOLUMES_PATH_PREFIX = "/Volumes/"
# Who manages a file in a Unity Catalog Volume that a reference points to: "mlflow" for media
# MLflow stored there itself, "customer" for an existing file of the user's.
_VOLUME_FILE_OWNERS = ("mlflow", "customer")


def _volume_full_name(volume_path: str) -> str | None:
    """
    Return the full name (``catalog.schema.volume``) of the Unity Catalog Volume that a file
    path such as ``/Volumes/main/agents/media/photo.png`` is in, or None if the path isn't a file
    in a Volume.
    """
    if not volume_path.startswith(_VOLUMES_PATH_PREFIX):
        return None
    parts = volume_path[len(_VOLUMES_PATH_PREFIX) :].split("/")
    if len(parts) < 4 or not all(parts):
        return None
    return ".".join(parts[:3])


class Attachment:
    """
    Represents a binary attachment (image, audio, PDF, etc.) that can be logged
    as part of a trace span's inputs or outputs.

    When an Attachment is set as a span input/output value, it is automatically:
    1. Replaced with a reference URI in the span data
    2. Uploaded as a separate artifact file alongside the trace data
    """

    def __init__(self, *, content_type: str, content_bytes: bytes):
        self._id = str(uuid.uuid4())
        self._content_type = content_type
        self._content_bytes = content_bytes

    @classmethod
    def from_file(cls, path: str | Path, content_type: str | None = None) -> "Attachment":
        path = Path(path)
        if content_type is None:
            guessed, _ = mimetypes.guess_type(str(path))
            content_type = guessed or "application/octet-stream"
        return cls(content_type=content_type, content_bytes=path.read_bytes())

    @property
    def id(self) -> str:
        return self._id

    @property
    def content_type(self) -> str:
        return self._content_type

    @property
    def content_bytes(self) -> bytes:
        return self._content_bytes

    def ref(
        self,
        trace_id: str,
        *,
        volume_path: str | None = None,
        owner: Literal["mlflow", "customer"] | None = None,
    ) -> str:
        """
        Return the ``mlflow-attachment://`` reference that stands in for this attachment in span
        data.

        Args:
            trace_id: ID of the trace the attachment belongs to.
            volume_path: For an attachment stored in a Unity Catalog Volume, the file's path, such
                as ``/Volumes/main/agents/media/photo.png``. Readers fetch the file from this path
                instead of the trace's artifact location.
            owner: Required with ``volume_path``. ``"mlflow"`` if MLflow stored the file, or
                ``"customer"`` if the reference points to an existing file of the user's.
        """
        params = {
            "content_type": self._content_type,
            "trace_id": trace_id,
            "size": str(len(self._content_bytes)),
        }
        if volume_path is not None or owner is not None:
            if volume_path is None or _volume_full_name(volume_path) is None:
                raise MlflowException.invalid_parameter_value(
                    "volume_path must be the path of a file in a Unity Catalog Volume, such as "
                    f"/Volumes/<catalog>/<schema>/<volume>/<file>. Got: {volume_path!r}"
                )
            if owner not in _VOLUME_FILE_OWNERS:
                raise MlflowException.invalid_parameter_value(
                    f"owner must be 'mlflow' or 'customer' when volume_path is set. Got: {owner!r}"
                )
            params["volume_path"] = volume_path
            params["owner"] = owner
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
        owner = params.get("owner", [None])[0]
        if (volume_path is not None or owner is not None) and (
            volume_path is None
            or _volume_full_name(volume_path) is None
            or owner not in _VOLUME_FILE_OWNERS
        ):
            return None
        return {
            "attachment_id": attachment_id,
            "content_type": content_type,
            "trace_id": trace_id,
            "size": size,
            "volume_path": volume_path,
            "owner": owner,
        }
