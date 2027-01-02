"""
Utilities for validating user inputs such as metric names and parameter names.
"""

import contextlib
import inspect
import ipaddress
import json
import logging
import math
import numbers
import os
import pathlib
import posixpath
import re
import socket
import stat
import threading
import urllib.parse
from fnmatch import fnmatch
from typing import Any, Iterator

import requests

from mlflow.entities import Dataset, DatasetInput, InputTag, Param, RunTag
from mlflow.entities.model_registry.prompt_version import PROMPT_TEXT_TAG_KEY
from mlflow.entities.webhook import WebhookEvent
from mlflow.environment_variables import (
    _MLFLOW_WEBHOOK_ALLOW_PRIVATE_IPS,
    _MLFLOW_WEBHOOK_ALLOWED_SCHEMES,
    MLFLOW_ARTIFACT_LOCATION_MAX_LENGTH,
    MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS,
    MLFLOW_GATEWAY_API_BASE_ALLOWED_SCHEMES,
    MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE,
    MLFLOW_ICON_URL_ALLOW_PRIVATE_IPS,
    MLFLOW_ICON_URL_ALLOWED_DOMAINS,
    MLFLOW_ICON_URL_ALLOWED_SCHEMES,
    MLFLOW_TRUNCATE_LONG_VALUES,
)
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE
from mlflow.utils.os import is_windows
from mlflow.utils.string_utils import is_string_type

_logger = logging.getLogger(__name__)

_MAX_REGISTRY_ICONS_PER_LIST = 100
_MAX_MCP_TOOLS_PER_LIST = 1000
_HOSTNAME_RESOLUTION_TIMEOUT_SECONDS = 5.0
_MAX_CONCURRENT_HOSTNAME_RESOLUTIONS = 8
_HOSTNAME_RESOLUTION_SEMAPHORE = threading.BoundedSemaphore(_MAX_CONCURRENT_HOSTNAME_RESOLUTIONS)

# Regex for valid run IDs: must be an alphanumeric string of length 1 to 256.
_RUN_ID_REGEX = re.compile(r"^[a-zA-Z0-9][\w\-]{0,255}$")

# Regex: starting with an alphanumeric, optionally followed by up to 63 characters
# including alphanumerics, underscores, or dashes.
_EXPERIMENT_ID_REGEX = re.compile(r"^[a-zA-Z0-9][\w\-]{0,63}$")

# Regex for valid registered model alias names: may only contain alphanumerics,
# underscores, and dashes.
_REGISTERED_MODEL_ALIAS_REGEX = re.compile(r"^[\w\-]*$")

# Regex for valid registered model alias to prevent conflict with version aliases.
_REGISTERED_MODEL_ALIAS_VERSION_REGEX = re.compile(r"^[vV]\d+$")

# The reserver "latest" alias name
_REGISTERED_MODEL_ALIAS_LATEST = "latest"

_BAD_ALIAS_CHARACTERS_MESSAGE = (
    "Names may only contain alphanumerics, underscores (_), and dashes (-)."
)

_MISSING_KEY_NAME_MESSAGE = "A key name must be provided."

MAX_PARAMS_TAGS_PER_BATCH = 100
MAX_METRICS_PER_BATCH = 1000
MAX_DATASETS_PER_BATCH = 1000
MAX_ENTITIES_PER_BATCH = 1000
MAX_DATASET_RECORDS_PER_UPSERT = 10_000
MAX_BATCH_LOG_REQUEST_SIZE = int(1e6)
MAX_PARAM_VAL_LENGTH = 6000
MAX_TAG_VAL_LENGTH = 8000
MAX_EXPERIMENT_NAME_LENGTH = 500
MAX_EXPERIMENT_TAG_KEY_LENGTH = 250
MAX_EXPERIMENT_TAG_VAL_LENGTH = 20000
MAX_CUSTOM_VIEWS_PER_EXPERIMENT = 50
MAX_ENTITY_KEY_LENGTH = 250
MAX_MODEL_REGISTRY_TAG_KEY_LENGTH = 250
MAX_MODEL_REGISTRY_TAG_VALUE_LENGTH = 100_000
MAX_EXPERIMENTS_LISTED_PER_PAGE = 50000
MAX_DATASET_NAME_SIZE = 500
MAX_DATASET_DIGEST_SIZE = 36
# 1MB -1, the db limit for MEDIUMTEXT column is 16MB, but
# we restrict to 1MB because user might log lots of datasets
# to a single run, 16MB increases burden on db
MAX_DATASET_SCHEMA_SIZE = 1048575
MAX_DATASET_SOURCE_SIZE = 65535  # 64KB -1 (the db limit for TEXT column)
MAX_DATASET_PROFILE_SIZE = 16777215  # 16MB -1 (the db limit for MEDIUMTEXT column)
MAX_INPUT_TAG_KEY_SIZE = 255
MAX_INPUT_TAG_VALUE_SIZE = 500
MAX_REGISTERED_MODEL_ALIAS_LENGTH = 255
MAX_TRACE_TAG_KEY_LENGTH = 250
MAX_TRACE_TAG_VAL_LENGTH = 8000
MAX_TRACE_ARCHIVAL_RETENTION_LENGTH = 32
MAX_USERNAME_LENGTH = 255
MAX_ROLE_NAME_LENGTH = 255
MAX_ROLE_DESCRIPTION_LENGTH = 1024
_TRACE_ARCHIVAL_RETENTION_REGEX = re.compile(r"^[1-9][0-9]*[mhd]$")

PARAM_VALIDATION_MSG = """

The cause of this error is typically due to repeated calls
to an individual run_id event logging.

Incorrect Example:
---------------------------------------
with mlflow.start_run():
    mlflow.log_param("depth", 3)
    mlflow.log_param("depth", 5)
---------------------------------------

Which will throw an MlflowException for overwriting a
logged parameter.

Correct Example:
---------------------------------------
with mlflow.start_run():
    with mlflow.start_run(nested=True):
        mlflow.log_param("depth", 3)
    with mlflow.start_run(nested=True):
        mlflow.log_param("depth", 5)
---------------------------------------

Which will create a new nested run for each individual
model and prevent parameter key collisions within the
tracking store."""


def invalid_value(path, value, message=None):
    """
    Compose a standardized error message for invalid parameter values.
    """
    formattedValue = json.dumps(value, sort_keys=True, separators=(",", ":"))

    if message:
        return f"Invalid value {formattedValue} for parameter '{path}' supplied: {message}"
    else:
        return f"Invalid value {formattedValue} for parameter '{path}' supplied."


def missing_value(path):
    return f"Missing value for required parameter '{path}'."


def not_integer_value(path, value):
    return f"Parameter '{path}' must be an integer, got '{value}'."


def exceeds_maximum_length(path, limit):
    return f"'{path}' exceeds the maximum length of {limit} characters"


def _validate_trace_archival_retention_string(
    value: Any, *, parameter_name: str | None = None
) -> str:
    if not is_string_type(value):
        if parameter_name is not None:
            raise MlflowException.invalid_parameter_value(
                f"Invalid value for '{parameter_name}'. Expected a duration in the form "
                "`<int><unit>`, where unit is one of 'm', 'h', or 'd' (for example '30d' or "
                "'12h')."
            )
        raise MlflowException.invalid_parameter_value(
            "Trace archival retention must be in the form `<int><unit>`, "
            "where unit is one of 'm', 'h', or 'd'."
        )

    trimmed = value.strip()
    if len(trimmed) > MAX_TRACE_ARCHIVAL_RETENTION_LENGTH:
        if parameter_name is not None:
            raise MlflowException.invalid_parameter_value(
                f"Invalid value for '{parameter_name}'. Maximum length is 32 characters."
            )
        raise MlflowException.invalid_parameter_value(
            "Trace archival duration must be at most 32 characters."
        )

    if _TRACE_ARCHIVAL_RETENTION_REGEX.fullmatch(trimmed) is None:
        if parameter_name is not None:
            raise MlflowException.invalid_parameter_value(
                f"Invalid value for '{parameter_name}'. Expected a duration in the form "
                "`<int><unit>`, where unit is one of 'm', 'h', or 'd' (for example '30d' or "
                "'12h')."
            )
        raise MlflowException.invalid_parameter_value(
            "Trace archival retention must be in the form `<int><unit>`, "
            "where unit is one of 'm', 'h', or 'd'."
        )

    return trimmed


def _validate_trace_archival_location(value: Any, *, parameter_name: str | None = None) -> str:
    if not is_string_type(value):
        if parameter_name is not None:
            raise MlflowException.invalid_parameter_value(
                f"Invalid value for '{parameter_name}'. Expected a URI string."
            )
        raise MlflowException.invalid_parameter_value(
            "Trace archival location must be a URI string."
        )

    trimmed = value.strip()
    parsed = urllib.parse.urlparse(trimmed)
    if not parsed.scheme:
        if parameter_name is not None:
            raise MlflowException.invalid_parameter_value(
                f"Invalid value for '{parameter_name}'. Expected a URI string."
            )
        raise MlflowException.invalid_parameter_value(
            "Trace archival location must be a URI string."
        )
    if parsed.scheme == "mlflow-artifacts":
        if parameter_name is not None:
            raise MlflowException.invalid_parameter_value(
                f"Invalid value for '{parameter_name}'. Trace archival location cannot use "
                "the proxy-only `mlflow-artifacts:` scheme."
            )
        raise MlflowException.invalid_parameter_value(
            "Trace archival location cannot use the proxy-only `mlflow-artifacts:` scheme."
        )
    return trimmed


def _storage_location_key(uri: str) -> tuple[str, tuple[str, ...]]:
    # Imported lazily to avoid a module import cycle through `mlflow.utils.databricks_utils`.
    from mlflow.utils.file_utils import local_file_uri_to_path

    parsed = urllib.parse.urlparse(uri)
    scheme = parsed.scheme.lower()
    # A one-letter scheme is a Windows drive letter, not a URI scheme.
    if scheme in ("", "file") or (is_windows() and len(scheme) == 1):
        path = os.path.normcase(os.path.realpath(local_file_uri_to_path(uri)))
        return "file", pathlib.PurePath(path).parts
    netloc = parsed.netloc.lower()
    path = parsed.path
    if scheme in ("s3", "gs"):
        # Empty and `.` segments are a literal part of the object key, except for the separators
        # after the bucket and before the appended artifact path.
        key = path.removeprefix("/").removesuffix("/")
        # `s3://bucket//` has the key prefix `/`, unlike `s3://bucket/`.
        segments = tuple(key.split("/")) if key or path.startswith("//") else ()
        return f"{scheme}://{netloc}", segments
    if scheme in ("r2", "b2"):
        netloc = netloc.removesuffix(":443")
    elif scheme in ("wasbs", "abfss"):
        # `wasbs://<container>@<account>.blob.<suffix>` and
        # `abfss://<container>@<account>.dfs.<suffix>` address the same storage.
        path = path.removeprefix("/")
        if scheme == "abfss":
            # `AzureDataLakeArtifactRepository` percent-decodes the path.
            path = urllib.parse.unquote(path).lstrip("/")
        scheme = "azure"
        container, _, netloc = netloc.removesuffix(":443").rpartition("@")
        netloc = re.sub(r"^([^.]*)\.(?:privatelink\.)?(?:blob|dfs)\.", r"\1.", netloc)
        # Requests go to `https://<account>/<container>/<path>` with `..` resolved as in any URL:
        # it can leave the container, and it cancels an empty segment (`a//../b` is `a/b`).
        resolved = []
        for segment in f"{container}/{path}".split("/"):
            if segment == "..":
                del resolved[-1:]
            elif segment != ".":
                resolved.append(segment)
        path = "/".join(resolved)
    elif scheme in ("ftp", "sftp", "hdfs", "viewfs"):
        # Imported lazily to avoid a module import cycle.
        from mlflow.store.artifact.host_policy import host_addressed_uri_targets
        from mlflow.store.artifact.sftp_artifact_repo import _lookup_ssh_config

        # Ignore the user, which does not select different storage, fill in the default port, and
        # treat `viewfs` as `hdfs`, which reaches the same service.
        ((scheme, hostname, port),) = host_addressed_uri_targets(uri)
        if scheme in ("ftp", "sftp"):
            hostname = hostname or "localhost"
        elif scheme == "hdfs":
            # The Hadoop client connects to the default NameNode port if the URI omits it.
            port = port or 8020
        if scheme == "sftp":
            # `SFTPArtifactRepository` applies `~/.ssh/config`. Without paramiko, it cannot connect.
            with contextlib.suppress(ImportError):
                ssh_config = _lookup_ssh_config(hostname)
                hostname = ssh_config.get("hostname", hostname).lower()
                if parsed.port is None:
                    port = int(ssh_config.get("port", port))
        netloc = f"{hostname}:{port}"
        # These are file systems, which resolve `..`.
        path = posixpath.normpath(f"/{path}")
    segments = tuple(segment for segment in path.split("/") if segment not in ("", "."))
    return f"{scheme}://{netloc}", segments


def _validate_trace_archival_location_outside_artifacts_destination(
    location: str, artifacts_destination: str, *, parameter_name: str
) -> None:
    """
    Reject a trace archival location that is inside, equal to, or contains the server's
    artifacts destination. The artifact proxy serves everything under the destination and
    authorizes paths by their leading segments, which do not name the workspace or experiment
    that archived traces belong to.
    """
    # `runs` and `models` resolve to the artifact location of a run or model, which can be inside
    # the destination and, for model aliases and stages, can change after this check. `http` and
    # `https` can address the server's own artifact proxy, which writes to the destination.
    scheme = urllib.parse.urlparse(location).scheme
    if scheme in ("runs", "models", "http", "https"):
        raise MlflowException.invalid_parameter_value(
            f"Invalid value for '{parameter_name}'. Trace archival location {location!r} cannot "
            f"use the `{scheme}:` scheme when the server proxies artifacts, because it can resolve "
            "to a path inside `--artifacts-destination`. Use the URI of a storage location."
        )

    location_scope, location_segments = _storage_location_key(location)
    destination_scope, destination_segments = _storage_location_key(artifacts_destination)
    common = min(len(location_segments), len(destination_segments))
    if (
        location_scope == destination_scope
        and location_segments[:common] == destination_segments[:common]
    ):
        raise MlflowException.invalid_parameter_value(
            f"Invalid value for '{parameter_name}'. Trace archival location {location!r} "
            "overlaps the artifacts destination that the server proxies "
            "(`--artifacts-destination`). Use a trace archival location outside it."
        )


def _validate_trace_archival_repository_support(
    value: Any, *, parameter_name: str | None = None, artifacts_destination: str | None = None
) -> str:
    """
    Validate that archived traces can be stored at a location.

    Args:
        value: The trace archival location.
        parameter_name: Name of the setting to report in errors.
        artifacts_destination: The destination that the server proxies. Defaults to the one in the
            environment of a running server.
    """
    location = _validate_trace_archival_location(value, parameter_name=parameter_name)
    parameter_name = parameter_name or "trace_archival_location"

    # Imported lazily to avoid a module import cycle.
    from mlflow.store.artifact.host_policy import (
        _SERVER_ARTIFACTS_DESTINATION_ENV_VAR,
        _SERVER_SERVE_ARTIFACTS_ENV_VAR,
    )

    if artifacts_destination is None and os.environ.get(_SERVER_SERVE_ARTIFACTS_ENV_VAR) == "true":
        artifacts_destination = os.environ.get(_SERVER_ARTIFACTS_DESTINATION_ENV_VAR)
    # Check this before building the repository, which looks up the run or model of a `runs:/` or
    # `models:/` location.
    if artifacts_destination:
        _validate_trace_archival_location_outside_artifacts_destination(
            location, artifacts_destination, parameter_name=parameter_name
        )

    # Imported lazily to avoid a module import cycle with artifact repository validation helpers.
    from mlflow.store.artifact.artifact_repo import ArtifactRepository
    from mlflow.store.artifact.artifact_repository_registry import get_artifact_repository
    from mlflow.store.artifact.databricks_artifact_repo import DatabricksArtifactRepository
    from mlflow.store.artifact.dbfs_artifact_repo import DbfsRestArtifactRepository

    artifact_repo = get_artifact_repository(location)
    if isinstance(artifact_repo, DatabricksArtifactRepository):
        raise MlflowException.invalid_parameter_value(
            f"Invalid value for '{parameter_name}'. Trace archival location {location!r} "
            "resolves to a Databricks trace artifact repository that does not support "
            "archived trace reads."
        )
    if isinstance(artifact_repo, DbfsRestArtifactRepository) or (
        type(artifact_repo).delete_artifacts is ArtifactRepository.delete_artifacts
    ):
        raise MlflowException.invalid_parameter_value(
            f"Invalid value for '{parameter_name}'. Trace archival location {location!r} "
            "resolves to an artifact repository that does not support deleting archived payloads."
        )
    return location


def _parse_trace_archival_duration_config(
    value: str | None,
    *,
    duration_key: str,
    expected_type: str | None = None,
    allow_missing_duration: bool = False,
) -> str | None:
    if value is None:
        return None

    try:
        payload = json.loads(value)
    except Exception as e:
        raise MlflowException.invalid_parameter_value(
            "Trace archival config must be encoded as a JSON object."
        ) from e

    if not isinstance(payload, dict):
        raise MlflowException.invalid_parameter_value(
            "Trace archival config must be encoded as a JSON object."
        )

    if expected_type is not None and payload.get("type") != expected_type:
        raise MlflowException.invalid_parameter_value(
            f"Trace archival config must use type '{expected_type}'."
        )

    duration_value = payload.get(duration_key)
    if duration_value is None and allow_missing_duration:
        return None

    return _validate_trace_archival_retention_string(duration_value)


def _validate_trace_experiment_tag(key: str, value: Any) -> None:
    # Import lazily to avoid coupling the generic validation module to tracing at import time.
    from mlflow.tracing.constant import TraceExperimentTagKey

    if key == TraceExperimentTagKey.ARCHIVAL_RETENTION:
        _parse_trace_archival_duration_config(
            value,
            duration_key="value",
            expected_type="duration",
        )
    elif key == TraceExperimentTagKey.ARCHIVE_NOW:
        _parse_trace_archival_duration_config(
            value,
            duration_key="older_than",
            allow_missing_duration=True,
        )


def append_to_json_path(currentPath, value):
    if not currentPath:
        return value

    if value.startswith("["):
        return f"{currentPath}{value}"

    return f"{currentPath}.{value}"


def bad_path_message(name):
    return (
        "Names may be treated as files in certain cases, and must not resolve to other names"
        f" when treated as such. This name would resolve to {posixpath.normpath(name)!r}"
    )


def validate_param_and_metric_name(name):
    # In windows system valid param and metric names: may only contain slashes, alphanumerics,
    # underscores, periods, dashes, and spaces.
    if is_windows():
        return re.fullmatch(r"^[/\w.\- ]*$", name)

    # For other system valid param and metric names: may only contain slashes, alphanumerics,
    # underscores, periods, dashes, colons, and spaces.
    return re.fullmatch(r"^[/\w.\- :]*$", name)


def bad_character_message():
    # Valid param and metric names may only contain slashes, alphanumerics, underscores,
    # periods, dashes, colons, and spaces. For windows param and metric names can not contain colon
    msg = (
        "Names may only contain alphanumerics, underscores (_), dashes (-), periods (.),"
        " spaces ( ){} and slashes (/)."
    )
    return msg.format("") if is_windows() else msg.format(", colon(:)")


def path_not_unique(name):
    norm = posixpath.normpath(name)
    return norm != str(name) or norm in (".", "..") or norm.startswith(("../", "/"))


def _validate_file_store_key(name, path="key"):
    # The file stores save metric, param and tag keys as files. Windows drops trailing spaces and
    # periods from path segments, so a key such as "x. " names the same file as "x", and
    # "foo/.. " names the folder that holds the keys. `path_not_unique` only applies POSIX rules.
    if is_windows() and any(segment.rstrip(" .") != segment for segment in name.split("/")):
        raise MlflowException(
            invalid_value(
                path,
                name,
                "On Windows, names may not have a path segment ending in a space or period.",
            ),
            INVALID_PARAMETER_VALUE,
        )


def _validate_metric_name(name, path="name"):
    """Check that `name` is a valid metric name and raise an exception if it isn't."""
    if name is None:
        raise MlflowException(
            invalid_value(path, name, f"Metric name cannot be None. {_MISSING_KEY_NAME_MESSAGE}"),
            error_code=INVALID_PARAMETER_VALUE,
        )
    if not validate_param_and_metric_name(name):
        raise MlflowException(
            invalid_value(path, name, bad_character_message()),
            INVALID_PARAMETER_VALUE,
        )
    if path_not_unique(name):
        raise MlflowException(
            invalid_value(path, name, bad_path_message(name)),
            INVALID_PARAMETER_VALUE,
        )


def _is_numeric(value):
    """
    Returns True if the passed-in value is numeric.
    """
    # Note that `isinstance(bool_value, numbers.Number)` returns `True` because `bool` is a
    # subclass of `int`.
    return not isinstance(value, bool) and isinstance(value, numbers.Number)


def _validate_metric(key, value, timestamp, step, path=""):
    """
    Check that a metric with the specified key, value, timestamp, and step is valid and raise an
    exception if it isn't.
    """
    _validate_metric_name(key, append_to_json_path(path, "name"))

    # If invocated via log_metric, no prior validation of the presence of the value was done.
    if value is None:
        raise MlflowException(
            missing_value(append_to_json_path(path, "value")),
            INVALID_PARAMETER_VALUE,
        )

    # value must be a Number
    # since bool is an instance of Number check for bool additionally
    if not _is_numeric(value):
        raise MlflowException(
            invalid_value(
                append_to_json_path(path, "value"),
                value,
                f"(timestamp={timestamp}). "
                f"Please specify value as a valid double (64-bit floating point)",
            ),
            INVALID_PARAMETER_VALUE,
        )

    if not isinstance(timestamp, numbers.Number) or timestamp < 0:
        raise MlflowException(
            invalid_value(
                append_to_json_path(path, "timestamp"),
                timestamp,
                f"metric '{key}' (value={value}). "
                f"Timestamp must be a nonnegative long (64-bit integer) ",
            ),
            INVALID_PARAMETER_VALUE,
        )

    if not isinstance(step, numbers.Number):
        raise MlflowException(
            invalid_value(
                append_to_json_path(path, "step"),
                step,
                f"metric '{key}' (value={value}). Step must be a valid long (64-bit integer).",
            ),
            INVALID_PARAMETER_VALUE,
        )

    _validate_length_limit("Metric name", MAX_ENTITY_KEY_LENGTH, key)


def _validate_param(key, value, path=""):
    """
    Check that a param with the specified key & value is valid and raise an exception if it
    isn't.
    """
    _validate_param_name(key, append_to_json_path(path, "key"))
    return Param(
        _validate_length_limit("Param key", MAX_ENTITY_KEY_LENGTH, key),
        _validate_length_limit("Param value", MAX_PARAM_VAL_LENGTH, value, truncate=True),
    )


def _validate_tag(key, value, path=""):
    """
    Check that a tag with the specified key & value is valid and raise an exception if it isn't.
    """
    _validate_tag_name(key, append_to_json_path(path, "key"))
    return RunTag(
        _validate_length_limit(append_to_json_path(path, "key"), MAX_ENTITY_KEY_LENGTH, key),
        _validate_length_limit(
            append_to_json_path(path, "value"), MAX_TAG_VAL_LENGTH, value, truncate=True
        ),
    )


def _validate_experiment_tag(key, value):
    """
    Check that a tag with the specified key & value is valid and raise an exception if it isn't.
    """
    _validate_tag_name(key)
    _validate_length_limit("key", MAX_EXPERIMENT_TAG_KEY_LENGTH, key)
    _validate_length_limit("value", MAX_EXPERIMENT_TAG_VAL_LENGTH, value)
    _validate_trace_experiment_tag(key, value)


def _validate_registered_model_tag(key, value):
    """
    Check that a tag with the specified key & value is valid and raise an exception if it isn't.
    """
    _validate_tag_name(key)
    _validate_length_limit("key", MAX_MODEL_REGISTRY_TAG_KEY_LENGTH, key)
    _validate_length_limit("value", MAX_MODEL_REGISTRY_TAG_VALUE_LENGTH, value)


def _validate_model_version_tag(key, value):
    """
    Check that a tag with the specified key & value is valid and raise an exception if it isn't.
    """
    _validate_tag_name(key)
    _validate_tag_value(value)
    _validate_length_limit("key", MAX_MODEL_REGISTRY_TAG_KEY_LENGTH, key)

    # Check prompt text tag particularly for showing friendly error message
    if key == PROMPT_TEXT_TAG_KEY and len(value) > MAX_MODEL_REGISTRY_TAG_VALUE_LENGTH:
        raise MlflowException.invalid_parameter_value(
            f"Prompt text exceeds max length of {MAX_MODEL_REGISTRY_TAG_VALUE_LENGTH} characters.",
        )

    _validate_length_limit("value", MAX_MODEL_REGISTRY_TAG_VALUE_LENGTH, value)


def _validate_param_keys_unique(params):
    """Ensures that duplicate param keys are not present in the `log_batch()` params argument"""
    unique_keys = []
    dupe_keys = []
    for param in params:
        if param.key not in unique_keys:
            unique_keys.append(param.key)
        else:
            dupe_keys.append(param.key)

    if dupe_keys:
        raise MlflowException(
            f"Duplicate parameter keys have been submitted: {dupe_keys}. Please ensure "
            "the request contains only one param value per param key.",
            INVALID_PARAMETER_VALUE,
        )


def _validate_param_name(name, path="key"):
    """Check that `name` is a valid parameter name and raise an exception if it isn't."""
    if name is None:
        raise MlflowException(
            invalid_value(path, "", _MISSING_KEY_NAME_MESSAGE),
            error_code=INVALID_PARAMETER_VALUE,
        )
    if not validate_param_and_metric_name(name):
        raise MlflowException(
            invalid_value(path, name, bad_character_message()),
            INVALID_PARAMETER_VALUE,
        )
    if path_not_unique(name):
        raise MlflowException(
            invalid_value(path, name, bad_path_message(name)),
            INVALID_PARAMETER_VALUE,
        )


def _validate_tag_name(name, path="key"):
    """Check that `name` is a valid tag name and raise an exception if it isn't."""
    # Reuse param & metric check.
    if name is None:
        raise MlflowException(
            missing_value(path),
            error_code=INVALID_PARAMETER_VALUE,
        )
    if not validate_param_and_metric_name(name):
        raise MlflowException(
            invalid_value(path, name, bad_character_message()),
            INVALID_PARAMETER_VALUE,
        )
    if path_not_unique(name):
        raise MlflowException(
            invalid_value(path, name, bad_path_message(name)),
            INVALID_PARAMETER_VALUE,
        )


def _validate_length_limit(entity_name, limit, value, *, truncate=False):
    if value is None:
        return None

    if len(value) <= limit:
        return value

    if truncate and MLFLOW_TRUNCATE_LONG_VALUES.get():
        _logger.warning(
            f"{entity_name} '{value[:100]}...' ({len(value)} characters) is truncated to "
            f"{limit} characters to meet the length limit."
        )
        return value[:limit]

    raise MlflowException(
        exceeds_maximum_length(entity_name, limit),
        error_code=INVALID_PARAMETER_VALUE,
    )


def _validate_text_field(field: str, value: str | None, limit: int) -> None:
    """Reject values the database would refuse, so callers get a 400 instead of a DB error."""
    if value is None:
        return
    if "\x00" in value:
        raise MlflowException.invalid_parameter_value(
            f"'{field}' cannot contain NUL (0x00) characters"
        )
    _validate_length_limit(field, limit, value)


def _validate_run_id(run_id, path="run_id"):
    """Check that `run_id` is a valid run ID and raise an exception if it isn't."""
    if _RUN_ID_REGEX.fullmatch(run_id) is None:
        raise MlflowException(invalid_value(path, run_id), error_code=INVALID_PARAMETER_VALUE)


def _validate_experiment_id(exp_id):
    """Check that `experiment_id`is a valid string or None, raise an exception if it isn't."""
    if exp_id is not None and _EXPERIMENT_ID_REGEX.fullmatch(exp_id) is None:
        raise MlflowException(
            f"Invalid experiment ID: '{exp_id}'", error_code=INVALID_PARAMETER_VALUE
        )


def _parse_experiment_id(experiment_id: str | int) -> int:
    """Parse a non-None experiment ID into an integer."""
    try:
        return int(experiment_id)
    except (ValueError, TypeError):
        raise MlflowException(
            f"Invalid experiment ID '{experiment_id}'. Experiment ID must be a valid integer.",
            error_code=INVALID_PARAMETER_VALUE,
        )


def _parse_experiment_ids(experiment_ids: list[str | int]) -> list[int]:
    """Parse non-None experiment IDs into integers."""
    return [_parse_experiment_id(experiment_id) for experiment_id in experiment_ids]


def _validate_batch_limit(entity_name, limit, length):
    if length > limit:
        error_msg = (
            f"A batch logging request can contain at most {limit} {entity_name}. "
            f"Got {length} {entity_name}. Please split up {entity_name} across multiple"
            " requests and try again."
        )
        raise MlflowException(error_msg, error_code=INVALID_PARAMETER_VALUE)


def _validate_batch_log_limits(metrics, params, tags):
    """Validate that the provided batched logging arguments are within expected limits."""
    _validate_batch_limit(entity_name="metrics", limit=MAX_METRICS_PER_BATCH, length=len(metrics))
    _validate_batch_limit(entity_name="params", limit=MAX_PARAMS_TAGS_PER_BATCH, length=len(params))
    _validate_batch_limit(entity_name="tags", limit=MAX_PARAMS_TAGS_PER_BATCH, length=len(tags))
    total_length = len(metrics) + len(params) + len(tags)
    _validate_batch_limit(
        entity_name="metrics, params, and tags",
        limit=MAX_ENTITIES_PER_BATCH,
        length=total_length,
    )


def _validate_batch_log_data(metrics, params, tags):
    for index, metric in enumerate(metrics):
        path = f"metrics[{index}]"
        _validate_metric(metric.key, metric.value, metric.timestamp, metric.step, path=path)
    return (
        metrics,
        [_validate_param(p.key, p.value, path=f"params[{idx}]") for (idx, p) in enumerate(params)],
        [_validate_tag(t.key, t.value, path=f"tags[{idx}]") for (idx, t) in enumerate(tags)],
    )


def _validate_batch_log_api_req(json_req):
    if len(json_req) > MAX_BATCH_LOG_REQUEST_SIZE:
        error_msg = (
            "Batched logging API requests must be at most {limit} bytes, got a "
            "request of size {size}."
        ).format(limit=MAX_BATCH_LOG_REQUEST_SIZE, size=len(json_req))
        raise MlflowException(error_msg, error_code=INVALID_PARAMETER_VALUE)


def _validate_experiment_name(experiment_name):
    """Check that `experiment_name` is a valid string and raise an exception if it isn't."""
    if experiment_name is None or (is_string_type(experiment_name) and not experiment_name.strip()):
        raise MlflowException(
            f"Invalid experiment name: '{experiment_name}'",
            error_code=INVALID_PARAMETER_VALUE,
        )

    if not is_string_type(experiment_name):
        raise MlflowException(
            f"Invalid experiment name: {experiment_name}. Expects a string.",
            error_code=INVALID_PARAMETER_VALUE,
        )

    if len(experiment_name) > MAX_EXPERIMENT_NAME_LENGTH:
        raise MlflowException.invalid_parameter_value(
            exceeds_maximum_length("name", MAX_EXPERIMENT_NAME_LENGTH)
        )


def _validate_experiment_id_type(experiment_id):
    """
    Check that a user-provided experiment_id is either a string, int, or None and raise an
    exception if it isn't.
    """
    if experiment_id is not None and not isinstance(experiment_id, (str, int)):
        raise MlflowException(
            f"Invalid experiment id: {experiment_id} of type {type(experiment_id)}. "
            "Must be one of str, int, or None.",
            error_code=INVALID_PARAMETER_VALUE,
        )


def _validate_list_param(param_name: str, param_value: Any, allow_none: bool = False) -> None:
    """
    Validate that a parameter is a list and raise a helpful error if it isn't.

    Args:
        param_name: Name of the parameter being validated (e.g., "experiment_ids")
        param_value: The value to validate
        allow_none: If True, None is allowed. If False, None is treated as invalid.

    Raises:
        MlflowException: If the parameter is not a list (and not None when allow_none=True)
    """
    if allow_none and param_value is None:
        return

    if not isinstance(param_value, list):
        raise MlflowException.invalid_parameter_value(
            f"{param_name} must be a list, got {type(param_value).__name__}. "
            f"Did you mean to use {param_name}=[{param_value!r}]?"
        )


def _validate_model_name(model_name: str) -> None:
    if model_name is None or model_name.strip() == "":
        raise MlflowException(missing_value("name"), error_code=INVALID_PARAMETER_VALUE)
    invalid_chars = ("/", ":")
    if any(c in model_name for c in invalid_chars):
        raise MlflowException(
            f"Invalid model name '{model_name}'. Names cannot contain '/' or ':'.",
            error_code=INVALID_PARAMETER_VALUE,
        )
    if path_not_unique(model_name):
        raise MlflowException(
            invalid_value("name", model_name, bad_path_message(model_name)),
            INVALID_PARAMETER_VALUE,
        )


def _validate_model_renaming(model_new_name: str) -> None:
    if model_new_name is None or str(model_new_name).strip() == "":
        raise MlflowException(missing_value("new_name"), error_code=INVALID_PARAMETER_VALUE)
    _validate_model_name(model_new_name)


def _validate_model_version(model_version):
    try:
        return int(model_version)
    except ValueError:
        raise MlflowException(
            not_integer_value("version", model_version), error_code=INVALID_PARAMETER_VALUE
        )


def _validate_alias_name(alias, resource_type="Registered model"):
    if alias is None or alias == "":
        raise MlflowException(
            f"{resource_type} alias name cannot be empty.", INVALID_PARAMETER_VALUE
        )
    if not _REGISTERED_MODEL_ALIAS_REGEX.fullmatch(alias):
        raise MlflowException(
            f"Invalid alias name: '{alias}'. {_BAD_ALIAS_CHARACTERS_MESSAGE}",
            INVALID_PARAMETER_VALUE,
        )
    _validate_length_limit(
        f"{resource_type} alias name",
        MAX_REGISTERED_MODEL_ALIAS_LENGTH,
        alias,
    )


def _validate_alias_name_reserved(alias):
    if alias.lower() == "latest":
        raise MlflowException(
            "'latest' alias name (case insensitive) is reserved.",
            INVALID_PARAMETER_VALUE,
        )
    if _REGISTERED_MODEL_ALIAS_VERSION_REGEX.fullmatch(alias):
        raise MlflowException(
            f"Version alias name '{alias}' is reserved.",
            INVALID_PARAMETER_VALUE,
        )


MAX_SKILL_NAME_LENGTH = 64
MAX_ORGANIZATION_NAME_LENGTH = 64
MAX_SKILL_VERSION = 2_147_483_647
_MAX_BULK_REGISTER_SKILLS = 500

# Skill names: lowercase ASCII letters, digits, and single hyphens; alphanumeric first
# and last characters; no consecutive hyphens.
_SKILL_NAME_REGEX = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
# Organization names additionally allow single periods between alphanumeric groups.
_ORGANIZATION_NAME_REGEX = re.compile(r"^[a-z0-9]+([-.][a-z0-9]+)*$")


def _validate_skill_name(name):
    if not name:
        raise MlflowException.invalid_parameter_value("Skill name must not be empty.")
    if _SKILL_NAME_REGEX.fullmatch(name) is None:
        raise MlflowException.invalid_parameter_value(
            f"Invalid skill name {name!r}. Names must be 1-64 lowercase ASCII letters, digits, "
            "and hyphens; cannot begin or end with a hyphen; and cannot contain consecutive "
            "hyphens."
        )
    _validate_length_limit("Skill name", MAX_SKILL_NAME_LENGTH, name)


def _validate_organization_name(organization):
    if organization == "":
        return
    if (
        not isinstance(organization, str)
        or _ORGANIZATION_NAME_REGEX.fullmatch(organization) is None
    ):
        raise MlflowException.invalid_parameter_value(
            f"Invalid organization name {organization!r}. Organizations must be 1-64 lowercase "
            "ASCII letters, digits, hyphens, and periods; must have alphanumeric first and last "
            "characters; and cannot contain consecutive hyphens or periods."
        )
    _validate_length_limit("Organization name", MAX_ORGANIZATION_NAME_LENGTH, organization)


def _parse_skill_identities(identities: list[str] | None) -> list[tuple[str, str]] | None:
    """Validate a search selector and resolve ``name`` or ``@organization/name`` identities."""
    if identities is None:
        return None
    if not isinstance(identities, list) or any(not isinstance(key, str) for key in identities):
        raise MlflowException.invalid_parameter_value(
            "include_skill_identities must be a list of Skill identity strings."
        )
    result = []
    for identity in identities:
        organization = ""
        name = identity
        if identity.startswith("@"):
            organization, separator, name = identity[1:].partition("/")
            if not separator or not organization:
                raise MlflowException.invalid_parameter_value(
                    "Skill identities must be 'name' or '@organization/name'."
                )
        _validate_organization_name(organization)
        _validate_skill_name(name)
        result.append((organization, name))
    return result


def _validate_skill_version(version):
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or not 1 <= version <= MAX_SKILL_VERSION
    ):
        raise MlflowException.invalid_parameter_value(
            f"Skill version must be a positive integer <= {MAX_SKILL_VERSION}, got {version!r}."
        )


def _validate_skill_alias(alias, *, allow_latest=False):
    _validate_alias_name(alias, resource_type="Skill")
    if not (allow_latest and alias.lower() == "latest"):
        _validate_alias_name_reserved(alias)


def _validate_skill_tag(key, value):
    _validate_tag_name(key)
    _validate_tag_value(value)
    return RunTag(
        _validate_length_limit("key", MAX_MODEL_REGISTRY_TAG_KEY_LENGTH, key),
        _validate_length_limit("value", MAX_MODEL_REGISTRY_TAG_VALUE_LENGTH, value),
    )


def _validate_experiment_artifact_location(artifact_location):
    if artifact_location is not None and artifact_location.startswith("runs:"):
        raise MlflowException(
            f"Artifact location cannot be a runs:/ URI. Given: '{artifact_location}'",
            error_code=INVALID_PARAMETER_VALUE,
        )


def _validate_db_type_string(db_type):
    """validates db_type parsed from DB URI is supported"""
    from mlflow.store.db.db_types import DATABASE_ENGINES

    if db_type not in DATABASE_ENGINES:
        error_msg = (
            f"Invalid database engine: '{db_type}'. "
            f"Supported database engines are {', '.join(DATABASE_ENGINES)}"
        )
        raise MlflowException(error_msg, INVALID_PARAMETER_VALUE)


def _validate_model_version_or_stage_exists(version, stage):
    if version and stage:
        raise MlflowException("version and stage cannot be set together", INVALID_PARAMETER_VALUE)

    if not (version or stage):
        raise MlflowException("version or stage must be set", INVALID_PARAMETER_VALUE)


def _validate_tag_value(value):
    if value is None:
        raise MlflowException("Tag value cannot be None", INVALID_PARAMETER_VALUE)


def _validate_dataset_inputs(dataset_inputs: list[DatasetInput]):
    for dataset_input in dataset_inputs:
        _validate_dataset(dataset_input.dataset)
        _validate_input_tags(dataset_input.tags)


def _validate_dataset(dataset: Dataset):
    if dataset is None:
        raise MlflowException("Dataset cannot be None", INVALID_PARAMETER_VALUE)
    if dataset.name is None:
        raise MlflowException("Dataset name cannot be None", INVALID_PARAMETER_VALUE)
    if dataset.digest is None:
        raise MlflowException("Dataset digest cannot be None", INVALID_PARAMETER_VALUE)
    if dataset.source_type is None:
        raise MlflowException("Dataset source_type cannot be None", INVALID_PARAMETER_VALUE)
    if dataset.source is None:
        raise MlflowException("Dataset source cannot be None", INVALID_PARAMETER_VALUE)
    if len(dataset.name) > MAX_DATASET_NAME_SIZE:
        raise MlflowException(
            exceeds_maximum_length("name", MAX_DATASET_NAME_SIZE),
            INVALID_PARAMETER_VALUE,
        )
    if len(dataset.digest) > MAX_DATASET_DIGEST_SIZE:
        raise MlflowException(
            exceeds_maximum_length("digest", MAX_DATASET_DIGEST_SIZE),
            INVALID_PARAMETER_VALUE,
        )
    if len(dataset.source) > MAX_DATASET_SOURCE_SIZE:
        raise MlflowException(
            exceeds_maximum_length("source", MAX_DATASET_SOURCE_SIZE),
            INVALID_PARAMETER_VALUE,
        )
    if dataset.schema is not None and len(dataset.schema) > MAX_DATASET_SCHEMA_SIZE:
        raise MlflowException(
            exceeds_maximum_length("schema", MAX_DATASET_SCHEMA_SIZE),
            INVALID_PARAMETER_VALUE,
        )
    if dataset.profile is not None and len(dataset.profile) > MAX_DATASET_PROFILE_SIZE:
        raise MlflowException(
            exceeds_maximum_length("profile", MAX_DATASET_PROFILE_SIZE),
            INVALID_PARAMETER_VALUE,
        )


def _validate_input_tags(input_tags: list[InputTag]):
    for input_tag in input_tags:
        _validate_input_tag(input_tag)


def _validate_input_tag(input_tag: InputTag):
    if input_tag is None:
        raise MlflowException("InputTag cannot be None", INVALID_PARAMETER_VALUE)
    if input_tag.key is None:
        raise MlflowException("InputTag key cannot be None", INVALID_PARAMETER_VALUE)
    if input_tag.value is None:
        raise MlflowException("InputTag value cannot be None", INVALID_PARAMETER_VALUE)
    if len(input_tag.key) > MAX_INPUT_TAG_KEY_SIZE:
        raise MlflowException(
            exceeds_maximum_length("key", MAX_INPUT_TAG_KEY_SIZE),
            INVALID_PARAMETER_VALUE,
        )
    if len(input_tag.value) > MAX_INPUT_TAG_VALUE_SIZE:
        raise MlflowException(
            exceeds_maximum_length("value", MAX_INPUT_TAG_VALUE_SIZE),
            INVALID_PARAMETER_VALUE,
        )


def _validate_username(username):
    if username is None or username == "":
        raise MlflowException("Username cannot be empty.", INVALID_PARAMETER_VALUE)


def _validate_password(password) -> None:
    if password is None or len(password) < 12:
        raise MlflowException.invalid_parameter_value("Password must be at least 12 characters.")


def validate_delete_traces_parameters(
    max_timestamp_millis: int | None = None,
    max_traces: int | None = None,
    trace_ids: list[str] | None = None,
) -> None:
    """Validate deletion criteria shared by trace store implementations."""
    if max_timestamp_millis is None and not trace_ids:
        raise MlflowException.invalid_parameter_value(
            "Either `max_timestamp_millis` or `trace_ids` must be specified.",
        )
    if max_timestamp_millis is not None and trace_ids:
        raise MlflowException.invalid_parameter_value(
            "Only one of `max_timestamp_millis` and `trace_ids` can be specified.",
        )
    if trace_ids and max_traces is not None:
        raise MlflowException.invalid_parameter_value(
            "`max_traces` can't be specified if `trace_ids` is specified.",
        )
    if max_traces is not None and max_traces <= 0:
        raise MlflowException.invalid_parameter_value(
            f"`max_traces` must be a positive integer, received {max_traces}.",
        )


def _validate_trace_tag(key, value):
    _validate_tag_name(key)
    key = _validate_length_limit("key", MAX_TRACE_TAG_KEY_LENGTH, key)
    value = _validate_length_limit("value", MAX_TRACE_TAG_VAL_LENGTH, value, truncate=True)
    return key, value


def _validate_experiment_artifact_location_length(artifact_location: str):
    max_length = MLFLOW_ARTIFACT_LOCATION_MAX_LENGTH.get()
    if len(artifact_location) > max_length:
        raise MlflowException(
            "Invalid artifact path length. The length of the artifact path cannot be "
            f"greater than {max_length} characters. To configure this limit, please set the "
            "MLFLOW_ARTIFACT_LOCATION_MAX_LENGTH environment variable.",
            INVALID_PARAMETER_VALUE,
        )


def _validate_logged_model_name(name: str | None) -> None:
    if name is None:
        return

    bad_chars = ("/", ":", ".", "%", '"', "'")
    if not name or any(c in name for c in bad_chars):
        raise MlflowException(
            f"Invalid model name ({name!r}) provided. Model name must be a non-empty string "
            f"and cannot contain the following characters: {bad_chars}",
            INVALID_PARAMETER_VALUE,
        )


_WEBHOOK_NAME_REGEX = re.compile(
    r"^(?=.{1,63}$)"  # Total length between 1 and 63 characters
    r"[a-z0-9]"  # Must start with letter or digit
    r"([a-z0-9._-]*[a-z0-9])?$",  # Optional middle + end with letter/digit
    re.IGNORECASE,
)


def _validate_webhook_name(name: str) -> None:
    if not isinstance(name, str):
        raise MlflowException.invalid_parameter_value(
            f"Webhook name must be a string, got {type(name).__name__!r}"
        )

    if not _WEBHOOK_NAME_REGEX.fullmatch(name):
        raise MlflowException.invalid_parameter_value(
            f"Webhook name {name!r} is invalid. It must start and end with a letter or digit, "
            "be less than 63 characters long, and contain only letters, digits, dots (.), "
            "underscores (_), and hyphens (-)."
        )


_NAT64_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")


def _embedded_ipv4(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Decode IPv6 transition formats that carry an embedded IPv4 address.

    This normalizes IPv6-transition addresses (IPv4-mapped, 6to4, NAT64) to their
    embedded IPv4 address so that a wrapped private/CGNAT/link-local address cannot
    masquerade as global.
    """
    if isinstance(ip, ipaddress.IPv6Address):
        embedded = ip.ipv4_mapped or ip.sixtofour
        if embedded is None and ip in _NAT64_PREFIX:
            embedded = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if embedded is not None:
            return embedded
    return ip


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Check if an IP is public, accounting for IPv6-transition address formats."""
    return _embedded_ipv4(ip).is_global


def _is_ip_literal_like(hostname: str) -> bool:
    """Mirror aiohttp's heuristic for hosts it dials as IP literals without a DNS lookup."""
    return ":" in hostname or hostname.replace(".", "").isdigit()


def _validate_canonical_ip_literal(hostname: str, field_name: str) -> None:
    """Reject numeric hosts that are not canonical IP literals.

    ``socket`` maps legacy spellings like ``127.1`` or ``0177.0.0.1`` onto an address at
    connect time, and validators may parse them differently (``0177.0.0.1`` is loopback to
    ``inet_aton`` but ``177.0.0.1`` to ``getaddrinfo``).
    """
    if not _is_ip_literal_like(hostname):
        return
    try:
        ipaddress.ip_address(hostname)
    except ValueError as e:
        raise MlflowException.invalid_parameter_value(
            f"{field_name} host {hostname!r} is not a canonical IP address literal."
        ) from e


def _resolve_hostname_with_timeout(hostname: str, field_name: str):
    acquired = _HOSTNAME_RESOLUTION_SEMAPHORE.acquire(timeout=_HOSTNAME_RESOLUTION_TIMEOUT_SECONDS)
    if not acquired:
        raise MlflowException.invalid_parameter_value(
            f"Timed out waiting to resolve {field_name} hostname {hostname!r} because "
            "too many hostname resolutions are already in progress"
        )

    result: dict[str, Any] = {}

    def _resolve():
        try:
            result["addr_infos"] = socket.getaddrinfo(hostname, None)
        except Exception as e:
            result["error"] = e
        finally:
            _HOSTNAME_RESOLUTION_SEMAPHORE.release()

    thread = threading.Thread(target=_resolve, daemon=True, name="mlflow-hostname-resolution")
    thread.start()
    thread.join(timeout=_HOSTNAME_RESOLUTION_TIMEOUT_SECONDS)
    if thread.is_alive():
        raise MlflowException.invalid_parameter_value(
            f"Timed out resolving {field_name} hostname {hostname!r} after "
            f"{_HOSTNAME_RESOLUTION_TIMEOUT_SECONDS:g} seconds"
        )
    if "error" in result:
        raise result["error"]
    return result["addr_infos"]


def _validate_hostname_resolves_to_public_ips(hostname: str, field_name: str) -> None:
    try:
        addr_infos = _resolve_hostname_with_timeout(hostname, field_name)
    except (socket.gaierror, UnicodeError, ValueError) as e:
        raise MlflowException.invalid_parameter_value(
            f"Cannot resolve {field_name} hostname {hostname!r}: {e}"
        ) from e

    for addr_info in addr_infos:
        try:
            ip = ipaddress.ip_address(addr_info[4][0])
        except ValueError as e:
            raise MlflowException.invalid_parameter_value(
                f"{field_name} hostname {hostname!r} resolved to an invalid IP address: {e}"
            ) from e
        if not _is_public_ip(ip):
            raise MlflowException.invalid_parameter_value(
                f"{field_name} must not resolve to a non-public IP address. "
                f"{hostname!r} resolves to {ip}."
            )


def _validate_public_https_url(
    url: str,
    field_name: str = "URL",
    allowed_schemes: list[str] | tuple[str, ...] | set[str] = ("https",),
    allow_private_ips: bool = False,
) -> None:
    if not isinstance(url, str):
        raise MlflowException.invalid_parameter_value(
            f"{field_name} must be a string, got {type(url).__name__!r}"
        )

    if not url.strip():
        raise MlflowException.invalid_parameter_value(
            f"{field_name} cannot be empty or just whitespace: {url!r}"
        )

    try:
        parsed_url = urllib.parse.urlparse(url)
    except ValueError as e:
        raise MlflowException.invalid_parameter_value(f"Invalid {field_name} {url!r}: {e!r}") from e

    normalized_allowed_schemes = {scheme.lower() for scheme in allowed_schemes}
    if parsed_url.scheme not in normalized_allowed_schemes:
        scheme_list = ", ".join(f"{scheme!r}" for scheme in sorted(normalized_allowed_schemes))
        raise MlflowException.invalid_parameter_value(
            f"Invalid {field_name} scheme: {parsed_url.scheme!r}. Allowed schemes are: "
            f"{scheme_list}."
        )

    if parsed_url.username or parsed_url.password:
        raise MlflowException.invalid_parameter_value(
            f"{field_name} must not include embedded credentials: {url!r}"
        )

    hostname = parsed_url.hostname
    if not hostname:
        raise MlflowException.invalid_parameter_value(
            f"{field_name} must include a hostname: {url!r}"
        )

    _validate_canonical_ip_literal(hostname, field_name)

    if not allow_private_ips:
        _validate_hostname_resolves_to_public_ips(hostname, field_name)


def _validate_gateway_traffic_weights(
    weights: list[float], *, require_positive_total: bool = True
) -> None:
    if any(not math.isfinite(weight) or weight < 0 for weight in weights) or (
        require_positive_total and not any(weight > 0 for weight in weights)
    ):
        requirement = " with a positive total" if require_positive_total else ""
        raise MlflowException.invalid_parameter_value(
            f"Routing weights must be finite, non-negative weights{requirement}."
        )


def _validate_gateway_api_base(url: str) -> None:
    """Validate an AI Gateway secret's ``api_base``: public HTTPS only by default.

    The gateway sends requests to this URL, so it follows the webhook and icon URL SSRF
    policy. ``MLFLOW_GATEWAY_API_BASE_ALLOWED_SCHEMES`` and
    ``MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS`` relax it.
    """
    _validate_public_https_url(
        url,
        field_name="Gateway secret api_base",
        allowed_schemes=MLFLOW_GATEWAY_API_BASE_ALLOWED_SCHEMES.get(),
        allow_private_ips=MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS.get(),
    )


# LiteLLM keyword arguments that choose where a request is sent. The LiteLLM provider spreads
# a secret's ``auth_config`` into litellm kwargs, so each of these is as sensitive as
# ``api_base``: ``base_url`` is litellm's alias for ``api_base``, ``model_list`` and
# ``fallbacks`` carry per-deployment ``api_base`` values, ``custom_llm_provider`` swaps
# the provider and with it the default endpoint, and the ``aws_*_endpoint`` options override
# the AWS endpoints litellm would otherwise derive from the region. ``sagemaker_base_url``
# replaces the whole SageMaker runtime URL, which litellm then SigV4-signs with the stored AWS
# credentials. OAuth destinations such as ``gigachat_auth_url``, ``oauth_token_url`` (the
# token endpoint for litellm's client-credentials flow) and ``anthropic_keycloak_token_url``
# (the Keycloak token endpoint for litellm's Anthropic workload identity federation) receive
# provider credentials and must follow the same policy, as must ``token_exchange_endpoint`` (the
# token endpoint for litellm's Microsoft 365 Copilot provider). watsonx reads its host from
# ``url``, or from the ``url`` inside ``wx_credentials`` / ``watsonx_credentials``.
GATEWAY_DESTINATION_KEYS = frozenset({
    "api_base",
    "base_url",
    "model_list",
    "fallbacks",
    "custom_llm_provider",
    "aws_bedrock_runtime_endpoint",
    "aws_sts_endpoint",
    "sagemaker_base_url",
    "gigachat_auth_url",
    "oauth_token_url",
    "anthropic_keycloak_token_url",
    "token_exchange_endpoint",
    "url",
    "wx_credentials",
    "watsonx_credentials",
    # Maps a model to the model LiteLLM calls instead after a context-window error.
    "context_window_fallback_dict",
})
# ``api_base`` is the one validated way to choose the upstream, so the aliases are rejected in
# ``auth_config`` and nothing egress-controlling may hide in the encrypted, unvalidated
# ``secret_value`` map. ``model`` would replace the model definition's provider and model name.
_GATEWAY_AUTH_CONFIG_RESERVED_KEYS = (GATEWAY_DESTINATION_KEYS | {"model"}) - {"api_base"}
_GATEWAY_SECRET_VALUE_RESERVED_KEYS = GATEWAY_DESTINATION_KEYS | {"model"}


# Keys whose value becomes part of a provider's request host, such as
# ``bedrock-runtime.{aws_region_name}.amazonaws.com``. The native providers and LiteLLM both build
# hosts this way, so each value must be a bare region name.
# ``vertex_ai_location`` is litellm's alias for ``vertex_location``.
GATEWAY_REGION_KEYS = frozenset({
    "aws_region_name",
    "vertex_location",
    "vertex_ai_location",
    "oci_region",
})


def _validate_region_name(value: Any, field_name: str, *, show_value: bool = True) -> Any:
    """Raise ``ValueError`` unless ``value`` is unset or a bare region name like ``us-east-1``."""
    if value is None or value == "":
        return value
    if not (isinstance(value, str) and re.fullmatch(r"[a-z0-9-]+", value)):
        got = f"; got {value!r}" if show_value else ""
        raise ValueError(
            f"{field_name} must contain only lowercase letters, digits, and hyphens{got}"
        )
    return value


def _validate_gateway_region_keys(
    config: dict[str, Any] | None, source: str, *, show_value: bool = True
) -> None:
    for key in sorted(GATEWAY_REGION_KEYS & set(config or {})):
        try:
            _validate_region_name(config[key], f"{source} {key!r}", show_value=show_value)
        except ValueError as e:
            raise MlflowException.invalid_parameter_value(str(e)) from None


# LiteLLM sends Snowflake requests to ``https://{account_id}.snowflakecomputing.com``, and
# releases before 1.83.13 insert ``account_id`` unchecked, so a value such as ``host:443/path#``
# would choose the host. Snowflake account identifiers (``myorg-myaccount``, or a legacy locator
# such as ``xy12345.us-east-1``) only use these characters.
GATEWAY_SNOWFLAKE_ACCOUNT_KEYS = frozenset({"account_id"})


def _validate_snowflake_account_id(value: Any, field_name: str, *, show_value: bool = True) -> Any:
    """Raise ``ValueError`` unless ``value`` is unset or a bare Snowflake account identifier."""
    if value is None or value == "":
        return value
    if not (isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", value)):
        got = f"; got {value!r}" if show_value else ""
        raise ValueError(
            f"{field_name} must contain only letters, digits, underscores, hyphens, and "
            f"periods{got}"
        )
    return value


def _validate_gateway_snowflake_account_keys(
    config: dict[str, Any] | None, source: str, *, show_value: bool = True
) -> None:
    for key in sorted(GATEWAY_SNOWFLAKE_ACCOUNT_KEYS & set(config or {})):
        try:
            _validate_snowflake_account_id(config[key], f"{source} {key!r}", show_value=show_value)
        except ValueError as e:
            raise MlflowException.invalid_parameter_value(str(e)) from None


# Keys holding a Google Cloud service account key: the native Vertex AI provider reads
# ``vertex_credentials`` and LiteLLM also accepts ``vertex_ai_credentials``.
GATEWAY_VERTEX_CREDENTIAL_KEYS = frozenset({"vertex_credentials", "vertex_ai_credentials"})


def _is_google_auth_url(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = urllib.parse.urlparse(value)
        hostname = parsed.hostname
        # Reading the port raises ValueError when it is malformed.
        parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme == "https"
        and parsed.username is None
        and hostname is not None
        and re.fullmatch(r"[a-z0-9.-]+", hostname) is not None
        and (hostname == "accounts.google.com" or hostname.endswith(".googleapis.com"))
    )


# The token endpoints a service account key can name: the current one, its mTLS host, its
# Private Service Connect hosts (``oauth2-<endpoint>.p.googleapis.com``) and the one older keys
# carry. The whole URL is matched, not just the host, because google-auth follows redirects and
# other paths on these hosts can redirect elsewhere, such as the OAuth authorization endpoint
# on accounts.google.com.
_GOOGLE_TOKEN_URL_REGEX = re.compile(
    r"https://(oauth2(\.mtls|-[a-z0-9-]+\.p)?\.googleapis\.com/token"
    r"|accounts\.google\.com/o/oauth2/token)"
)


def _is_google_token_url(value: Any) -> bool:
    return isinstance(value, str) and _GOOGLE_TOKEN_URL_REGEX.fullmatch(value) is not None


def _validate_vertex_service_account_info(info: Any, field_name: str) -> None:
    """Raise unless ``info`` is a service account key whose URLs all point to Google.

    google-auth sends the signed token request to ``token_uri`` through ``requests``, outside
    the gateway's SSRF-guarded transport and with redirects followed, so a stored key must not
    choose where it goes: ``token_uri`` must be one of Google's token endpoints, which don't
    redirect. It is required, since google-auth can't load a key without it. Every other
    ``*_uri``/``*_url`` field must be on a Google host, and other credential types are refused
    because they carry further URLs and local file sources.
    """
    if not isinstance(info, dict) or info.get("type") != "service_account":
        raise MlflowException.invalid_parameter_value(
            f'{field_name} must be a service account key: a JSON object with "type": '
            '"service_account"'
        )
    if not _is_google_token_url(info.get("token_uri")):
        raise MlflowException.invalid_parameter_value(
            f"{field_name} field 'token_uri' must be a Google OAuth token endpoint, such as "
            "https://oauth2.googleapis.com/token"
        )
    for key in sorted(k for k in info if k.endswith(("_uri", "_url"))):
        if not _is_google_auth_url(info[key]):
            raise MlflowException.invalid_parameter_value(
                f"{field_name} field {key!r} must be an https URL on accounts.google.com or "
                "*.googleapis.com"
            )


# Service account keys are a few KiB.
_MAX_VERTEX_CREDENTIALS_FILE_BYTES = 64 * 1024


def _read_vertex_credentials_file(path: str) -> str:
    # O_NONBLOCK keeps opening a FIFO from waiting for a writer. Only regular files are read,
    # and only up to a bound, so a FIFO or a device such as /dev/zero can't stall the server
    # or exhaust its memory.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Not a regular file")
        with os.fdopen(fd, "rb", closefd=False) as f:
            data = f.read(_MAX_VERTEX_CREDENTIALS_FILE_BYTES + 1)
    finally:
        os.close(fd)
    if len(data) > _MAX_VERTEX_CREDENTIALS_FILE_BYTES:
        raise ValueError("File too large")
    return data.decode("utf-8")


def _load_gateway_vertex_credentials(
    value: Any, field_name: str, *, allow_file: bool = True
) -> dict[str, Any]:
    """Parse and validate a Vertex AI service account key.

    The key is given inline. A file path is read only when
    ``MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE`` is ``true``, as for API keys, since the server
    would otherwise load files from its own filesystem on a caller's behalf. Pass
    ``allow_file=False`` when the caller can't replace the value with the returned document: a
    path left in place is read again later, without these checks. Values are never echoed,
    since they hold private keys.
    """
    info = value
    if isinstance(value, str):
        try:
            info = json.loads(value)
        # A plain ValueError covers integers over the digit limit, which aren't a
        # JSONDecodeError, and deeply nested input raises RecursionError.
        except (ValueError, RecursionError):
            if not (allow_file and MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE.get()):
                raise MlflowException.invalid_parameter_value(
                    f"{field_name} must contain the service account key JSON itself, not a "
                    "file path"
                ) from None
            try:
                info = json.loads(_read_vertex_credentials_file(value))
            except (OSError, ValueError, RecursionError):
                raise MlflowException.invalid_parameter_value(
                    f"{field_name} must be a service account key JSON or a path to a JSON file"
                ) from None
    _validate_vertex_service_account_info(info, field_name)
    return info


def _validate_gateway_vertex_credentials(
    config: dict[str, Any] | None, source: str, *, allow_file: bool = True
) -> None:
    for key in sorted(GATEWAY_VERTEX_CREDENTIAL_KEYS & set(config or {})):
        if config[key]:
            _load_gateway_vertex_credentials(
                config[key], f"{source} {key!r}", allow_file=allow_file
            )


# Options that name a file LiteLLM reads from the server's filesystem.
GATEWAY_CREDENTIAL_FILE_KEYS = frozenset({"oci_key_file"})


def _validate_gateway_credential_file_keys(config: dict[str, Any] | None, source: str) -> None:
    """Refuse credential file paths unless ``MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE`` is set.

    As for API keys and Vertex AI service account keys, the server doesn't read files from its
    own filesystem on a caller's behalf unless the deployment opted in. The path is never echoed.
    """
    if MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE.get():
        return
    if keys := sorted(k for k in GATEWAY_CREDENTIAL_FILE_KEYS & set(config or {}) if config[k]):
        raise MlflowException.invalid_parameter_value(
            f"{source} must not contain {', '.join(map(repr, keys))}: a file path is only read "
            f"when {MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE.name} is 'true' on the MLflow "
            "server. For a gateway endpoint, remove 'oci_key_file' and store the key's content "
            "as 'oci_key' in a gateway secret's secret_value. MLflow stores auth_config "
            "unencrypted and returns it through the API."
        )


def _validate_gateway_secret_auth_config(
    auth_config: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Validate a gateway secret's ``auth_config`` on write and return a normalized copy.

    ``api_base`` is the only key naming an outbound target. A blank value is dropped rather
    than stored, since providers fall back to their default by truthiness.
    """
    if not auth_config:
        return None
    normalized = dict(auth_config)
    if reserved := sorted(_GATEWAY_AUTH_CONFIG_RESERVED_KEYS & set(normalized)):
        raise MlflowException.invalid_parameter_value(
            f"auth_config must not contain {', '.join(map(repr, reserved))}: these LiteLLM "
            "options choose where the gateway sends requests. Set the upstream with "
            "'api_base', which is validated."
        )
    # auth_config is stored unencrypted and returned by the secret APIs, and a service account
    # key holds a private key.
    if credential_keys := sorted(GATEWAY_VERTEX_CREDENTIAL_KEYS & set(normalized)):
        raise MlflowException.invalid_parameter_value(
            f"auth_config must not contain {', '.join(map(repr, credential_keys))}: "
            "auth_config is stored unencrypted and returned by the API. Put the service account "
            "key in secret_value."
        )
    _validate_gateway_region_keys(normalized, "auth_config")
    _validate_gateway_snowflake_account_keys(normalized, "auth_config")
    _validate_gateway_credential_file_keys(normalized, "auth_config")
    if auth_url := normalized.get("auth_url"):
        _validate_gateway_api_base(auth_url)
    api_base = normalized.get("api_base")
    if isinstance(api_base, str):
        api_base = api_base.strip()
    if not api_base:
        normalized.pop("api_base", None)
        return normalized
    _validate_gateway_api_base(api_base)
    normalized["api_base"] = api_base
    return normalized


def _validate_gateway_secret_value(secret_value: dict[str, Any] | None) -> None:
    """Reject ``secret_value`` keys that would steer gateway egress (see reserved keys)."""
    if not secret_value:
        return
    if reserved := sorted(_GATEWAY_SECRET_VALUE_RESERVED_KEYS & set(secret_value)):
        raise MlflowException.invalid_parameter_value(
            f"secret_value must not contain {', '.join(map(repr, reserved))}: these keys "
            "choose where the gateway sends requests. Set the upstream with 'api_base' in "
            "auth_config, where it is validated."
        )
    # The LiteLLM provider merges secret_value into its kwargs too. Values aren't echoed, since
    # they sit next to secrets.
    _validate_gateway_region_keys(secret_value, "secret_value", show_value=False)
    _validate_gateway_snowflake_account_keys(secret_value, "secret_value", show_value=False)
    _validate_gateway_vertex_credentials(secret_value, "secret_value")
    _validate_gateway_credential_file_keys(secret_value, "secret_value")


# Options holding JSON schemas. Names inside them, such as a property called ``url``, are not
# LiteLLM options.
_JSON_SCHEMA_OPTION_KEYS = frozenset({"response_format", "tools", "functions"})
# Names that LiteLLM doesn't use as a destination inside those options.
_SCHEMA_PROPERTY_KEYS = frozenset({
    "url",
    "api_key",
    "token_exchange_endpoint",
    "wx_credentials",
    "watsonx_credentials",
    "context_window_fallback_dict",
})


def _find_destination_keys(value: Any) -> set[str]:
    return {key for key, _ in _iter_key_values(value, GATEWAY_DESTINATION_KEYS)}


def _iter_key_values(
    value: Any,
    keys: frozenset[str],
    skip: frozenset[str] = frozenset(),
    schema_skip: frozenset[str] = frozenset(),
) -> Iterator[tuple[str, Any]]:
    """Yield ``(key, value)`` for every one of ``keys`` nested anywhere in ``value``, except inside
    the values of the keys in ``skip``. ``schema_skip`` adds to ``skip`` inside JSON schema options.

    ``dict()`` also accepts a list of two-item pairs, which is how nested option maps such as
    trulens' ``completion_kwargs`` are materialized, so those are read too. Inside JSON schema
    options, ``_SCHEMA_PROPERTY_KEYS`` are ordinary property names and are skipped.
    """
    if isinstance(value, dict):
        for key, nested in value.items():
            if key in keys:
                yield key, nested
            if key not in skip:
                is_schema = key in _JSON_SCHEMA_OPTION_KEYS
                nested_keys = keys - _SCHEMA_PROPERTY_KEYS if is_schema else keys
                nested_skip = skip | schema_skip if is_schema else skip
                yield from _iter_key_values(nested, nested_keys, nested_skip, schema_skip)
    elif isinstance(value, list):
        for nested in value:
            nested_keys = keys
            nested_skip = skip
            if isinstance(nested, list) and len(nested) == 2 and isinstance(nested[0], str):
                if nested[0] in keys:
                    yield nested[0], nested[1]
                if nested[0] in _JSON_SCHEMA_OPTION_KEYS:
                    nested_keys = keys - _SCHEMA_PROPERTY_KEYS
                    nested_skip = skip | schema_skip
            yield from _iter_key_values(nested, nested_keys, nested_skip, schema_skip)


def _validate_model_is_not_url(model: Any, field_name: str, remedy: str) -> None:
    """LiteLLM sends some providers' requests to the model name when it is a URL. The value is left
    out of the error, which can be logged for stored rows.
    """
    if isinstance(model, str) and re.search(r"https?://", model, re.IGNORECASE):
        raise MlflowException.invalid_parameter_value(
            f"{field_name} must be a model name, not a URL. {remedy}"
        )


def _validate_gateway_model_name(provider: str, model_name: str) -> None:
    _validate_model_is_not_url(
        f"{provider}/{model_name}",
        "The model definition's provider and model_name",
        "Set the endpoint's URL as 'api_base' in the gateway secret's auth_config instead.",
    )


def _validate_api_key_is_not_json_object(options: dict[str, Any] | None, source: str) -> None:
    """LiteLLM's SAP provider reads an ``api_key`` that is a JSON object as a service key, which
    names the hosts to call.
    """
    for _, value in _iter_key_values(options, frozenset({"api_key"})):
        # LiteLLM also reads a service key that was encoded as JSON twice.
        while isinstance(value, str):
            try:
                value = json.loads(value)
            except (ValueError, RecursionError):
                break
        if isinstance(value, dict):
            raise MlflowException.invalid_parameter_value(
                f"{source} 'api_key' must not be a JSON object. For SAP AI Core, use a gateway "
                "endpoint ('gateway:/<name>') or set the AICORE_SERVICE_KEY environment variable "
                "on the server."
            )


# LiteLLM validates a response against the request's JSON schema (``post_call_processing`` in
# ``litellm/utils.py``) when ``enable_json_schema_validation`` is True, in the request or as
# ``litellm.enable_json_schema_validation``, or when a ``json_object`` response format has
# ``enforce_validation`` set to True.
_SCHEMA_VALIDATION_OPTIONS = frozenset({"enable_json_schema_validation", "enforce_validation"})
_RESPONSE_SCHEMA_KEYS = frozenset({
    "schema",
    "response_schema",
    "responseSchema",
    "response_json_schema",
    "responseJsonSchema",
})
# Top-level LLM options that carry content or tool definitions rather than a response schema.
_NON_RESPONSE_SCHEMA_OPTIONS = frozenset({"messages", "input", "contents", "tools"})
# LLM options that can replace a call's ``stream`` or make LiteLLM return a complete response.
_NON_STREAMING_OPTIONS = frozenset({"stream", "complete_response", "fallbacks"})


def _litellm_validates_response_schemas(disabled_by_request: bool) -> bool:
    try:
        import litellm
    except ImportError:
        return False
    if litellm.enable_json_schema_validation is not True:
        return False
    if not disabled_by_request:
        return True
    # Since 1.82.1, LiteLLM has a parameter that lets a request turn the global setting off.
    try:
        parameters = inspect.signature(litellm.completion).parameters
    except (TypeError, ValueError):
        return True
    return "enable_json_schema_validation" not in parameters


# The keyword that identifies a schema, by its `$schema`. Drafts 3 and 4 spell `$id` as `id`.
_JSON_SCHEMA_ID_KEYWORDS = {None: "$id"} | {
    f"{draft}{suffix}": "id" if draft.endswith(("-03/schema", "-04/schema")) else "$id"
    for draft in (
        "http://json-schema.org/draft-03/schema",
        "http://json-schema.org/draft-04/schema",
        "http://json-schema.org/draft-06/schema",
        "http://json-schema.org/draft-07/schema",
        "https://json-schema.org/draft/2019-09/schema",
        "https://json-schema.org/draft/2020-12/schema",
    )
    for suffix in ("", "#")
}
# An absolute URL that every supported jsonschema version uses as written when it resolves a local
# reference: no fragment, `;` or empty or dot path segment, and no trailing punctuation.
_PLAIN_JSON_SCHEMA_ID = re.compile(
    r"(urn:[\w:.-]*|[a-z][a-z0-9+.-]*:///?(?![/.]|.*(//|/\.(?!\w)))[\w.~:/?@%+,=&!-]*)[\w!]#?",
    re.ASCII,
)


def _iter_dicts(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        yield value
        value = value.values()
    elif not isinstance(value, list):
        return
    for nested in value:
        yield from _iter_dicts(nested)


def _validate_local_json_schema(schema: Any, field_name: str) -> None:
    """Require a JSON schema to be self-contained: local references, resolved against the schema
    itself.
    """
    schemas = list(_iter_dicts(schema))

    def find(*keywords: str) -> list[tuple[bool, str, str]]:
        # Only strings are keywords: an object property of the same name maps to a schema.
        return [
            (s is schema, keyword, s[keyword])
            for s in schemas
            for keyword in keywords
            if isinstance(s.get(keyword), str)
        ]

    for _, keyword, ref in find("$ref", "$dynamicRef"):
        if not ref.startswith("#"):
            raise MlflowException.invalid_parameter_value(
                f"Invalid JSON schema in {field_name!r}: when response schema validation "
                f"is enabled, the {keyword!r} keyword must be a local reference that "
                "starts with '#', such as '#/$defs/Name'."
            )

    dialect = schema.get("$schema") if isinstance(schema, dict) else None
    if dialect is None or isinstance(dialect, str):
        root_keyword = _JSON_SCHEMA_ID_KEYWORDS.get(dialect)
    else:
        root_keyword = None
    # With an unknown or nested dialect, either keyword can be an identifier.
    has_nested_dialect = any(not is_root for is_root, _, _ in find("$schema"))
    ids = find("$id", "id") if root_keyword is None or has_nested_dialect else find(root_keyword)
    # Identifiers only change how references are resolved, and only matter if one is a URL.
    if not find("$ref", "$dynamicRef", "$recursiveRef") or not any(":" in i for _, _, i in ids):
        return
    for is_root, keyword, value in ids:
        if (
            not is_root
            or (keyword != root_keyword and (root_keyword is not None or has_nested_dialect))
            or (":" in value and not _PLAIN_JSON_SCHEMA_ID.fullmatch(value))
        ):
            raise MlflowException.invalid_parameter_value(
                f"Invalid JSON schema in {field_name!r}: when response schema validation is "
                f"enabled, a schema that contains references can only use the {keyword!r} keyword "
                "at its top level, with a plain absolute URL that has no fragment or trailing "
                "slash, such as 'https://example.com/schema.json'. Remove or change the "
                f"{keyword!r} keyword."
            )


def _litellm_only_streams(options: dict[str, Any]) -> bool:
    """Whether LiteLLM never completes the response of a call with ``options`` and ``stream=True``.

    LiteLLM doesn't validate a streamed response. To run a hosted tool, such as file search, it can
    complete the response first and then stream the result, so only the caller's own tools count.
    """
    tools = options.get("tools") or []
    options = {
        k: v for k, v in options.items() if k not in _NON_RESPONSE_SCHEMA_OPTIONS | {"stream"}
    }
    return (
        # A response schema can have properties with the same names as these options.
        not any(_iter_key_values(options, _NON_STREAMING_OPTIONS, skip=_RESPONSE_SCHEMA_KEYS))
        and isinstance(tools, list)
        and all(
            isinstance(tool, dict) and tool.get("type", "function") in ("function", "custom")
            for tool in tools
        )
    )


def _validate_response_schemas(
    options: dict[str, Any] | None, *, request_can_disable: bool = False, stream: bool = False
) -> None:
    """Require the response schemas in LLM options to be self-contained if they will be used to
    validate the response. Nothing is checked when response schema validation is off.

    Set ``request_can_disable`` only if LiteLLM applies a top-level
    ``enable_json_schema_validation`` in ``options`` to the call, so that False turns off its
    global setting.

    Set ``stream`` only if the call is made with ``stream=True``, whatever ``options`` contains.
    """
    if stream and _litellm_only_streams(options or {}):
        return
    options = {k: v for k, v in (options or {}).items() if k not in _NON_RESPONSE_SCHEMA_OPTIONS}
    schemas = list(_iter_key_values(options, _RESPONSE_SCHEMA_KEYS))
    if not schemas:
        return
    settings = list(_iter_key_values(options, _SCHEMA_VALIDATION_OPTIONS))
    # Nested values count too: one in `fallbacks`, even None, replaces the top-level value.
    disabled = (
        request_can_disable
        and options.get("enable_json_schema_validation") is False
        and all(v is False for k, v in settings if k == "enable_json_schema_validation")
    )
    if any(v is True for _, v in settings) or _litellm_validates_response_schemas(disabled):
        for key, schema in schemas:
            _validate_local_json_schema(schema, key)


def _iter_third_party_scorer_data(value: Any) -> Iterator[dict[str, Any]]:
    """Yield every ``third_party_scorer_data`` mapping nested anywhere in a serialized scorer.

    Containers such as ensembles (``ensemble_scorer_data.scorers``) and MemAlign judges
    (``memory_augmented_judge_data.base_judge``) embed whole serialized scorers that
    ``Scorer.model_validate`` rebuilds recursively, so the walk does not assume a fixed shape.
    """
    if isinstance(value, dict):
        data = value.get("third_party_scorer_data")
        if isinstance(data, dict):
            yield data
        for nested in value.values():
            yield from _iter_third_party_scorer_data(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _iter_third_party_scorer_data(nested)


def _validate_third_party_scorer_data(
    serialized_scorer: dict[str, Any], *, show_value: bool = True
) -> None:
    """Reject third-party scorer ``kwargs`` that would steer the judge's outbound requests.

    ``third_party_scorer_data`` is rebuilt by reflective instantiation and its ``kwargs`` reach
    the wrapped library's LLM client unchanged: the TruLens LiteLLM fallback forwards them into
    every ``litellm.completion()`` call, so ``api_base`` and its aliases let a caller pick the
    host the server connects to. The server is the trust boundary for these payloads, so the
    gateway destination keys are rejected here at any nesting depth (``completion_kwargs``,
    ``model_kwargs``, ...) and inside any wrapping scorer. Providers build request hosts from
    the region keys, so those must be bare region names at any nesting depth too, and Vertex AI
    service account keys must pass ``_load_gateway_vertex_credentials``. Snowflake's
    ``account_id`` becomes part of the host too, so it must be a bare account identifier.
    ``show_value=False`` leaves a rejected region or account value out of the error message.
    """
    for data in _iter_third_party_scorer_data(serialized_scorer):
        kwargs = data.get("kwargs")
        # Deserialization runs `dict(kwargs or {})`, so only a mapping (or null) is a valid shape.
        if kwargs is not None and not isinstance(kwargs, dict):
            raise MlflowException.invalid_parameter_value(
                "third_party_scorer_data.kwargs must be a JSON object, got "
                f"{type(kwargs).__name__}."
            )
        if found := sorted(_find_destination_keys(kwargs)):
            raise MlflowException.invalid_parameter_value(
                f"third_party_scorer_data.kwargs must not contain {', '.join(map(repr, found))}: "
                "these options choose where the scorer's LLM client sends requests. Configure "
                "the judge endpoint on the server instead, for example through a gateway "
                "endpoint ('gateway:/<name>') or the provider's environment variables."
            )
        for key, value in _iter_key_values(kwargs, GATEWAY_REGION_KEYS):
            try:
                _validate_region_name(
                    value, f"third_party_scorer_data.kwargs {key!r}", show_value=show_value
                )
            except ValueError as e:
                raise MlflowException.invalid_parameter_value(str(e)) from None
        for key, value in _iter_key_values(kwargs, GATEWAY_SNOWFLAKE_ACCOUNT_KEYS):
            try:
                _validate_snowflake_account_id(
                    value, f"third_party_scorer_data.kwargs {key!r}", show_value=show_value
                )
            except ValueError as e:
                raise MlflowException.invalid_parameter_value(str(e)) from None
        # The kwargs reach the scorer's LLM client as stored, so a path is never accepted here.
        for key, value in _iter_key_values(kwargs, GATEWAY_VERTEX_CREDENTIAL_KEYS):
            if value:
                _load_gateway_vertex_credentials(
                    value, f"third_party_scorer_data.kwargs {key!r}", allow_file=False
                )
        # A schema property or example field of the same name is data, not an option.
        for key, value in _iter_key_values(
            kwargs, GATEWAY_CREDENTIAL_FILE_KEYS, schema_skip=_SCHEMA_DATA_KEYS
        ):
            _validate_gateway_credential_file_keys({key: value}, "third_party_scorer_data.kwargs")
        _validate_api_key_is_not_json_object(kwargs, "third_party_scorer_data.kwargs")
        _validate_response_schemas(kwargs)


# Serialized judges whose data carries ``inference_params``: ``InstructionsJudge`` (``make_judge``)
# and the built-in scorers.
_JUDGE_PYDANTIC_DATA_FIELDS = ("instructions_judge_pydantic_data", "builtin_scorer_pydantic_data")


def _iter_judge_pydantic_data(value: Any) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``(field, data)`` for every judge's data nested anywhere in a serialized scorer.

    Like ``_iter_third_party_scorer_data``, this reaches judges wrapped by ensembles and MemAlign.
    """
    if isinstance(value, dict):
        for field in _JUDGE_PYDANTIC_DATA_FIELDS:
            data = value.get(field)
            if isinstance(data, dict):
                yield field, data
        for nested in value.values():
            yield from _iter_judge_pydantic_data(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _iter_judge_pydantic_data(nested)


# Destination keys that only LiteLLM reads.
_LITELLM_DESTINATION_KEYS = frozenset({
    "context_window_fallback_dict",
    "token_exchange_endpoint",
    "url",
    "watsonx_credentials",
    "wx_credentials",
})


def _can_use_litellm(serialized_scorer: Any) -> bool:
    """Whether the judges in a serialized scorer may call their models with LiteLLM.

    False only if the scorer consists of judges whose every model is from a provider that MLflow
    calls itself. Some judges run a nested judge on their own model, so one other model is enough.
    """
    judges = [data for _, data in _iter_judge_pydantic_data(serialized_scorer)]
    if (
        not judges
        or any("model" not in data for data in judges)
        # These can fall back to LiteLLM for any provider.
        or any(True for _ in _iter_third_party_scorer_data(serialized_scorer))
    ):
        return True
    models = _iter_key_values(
        serialized_scorer, frozenset({"model"}), schema_skip=_SCHEMA_DATA_KEYS
    )
    return not all(_is_called_without_litellm(model) for _, model in models)


def _is_called_without_litellm(model_uri: Any) -> bool:
    try:
        from mlflow.gateway.config import Provider
        from mlflow.genai.judges.adapters.gateway_adapter import GatewayAdapter
        from mlflow.metrics.genai.model_utils import _parse_model_uri

        provider, _ = _parse_model_uri(model_uri)
        # Judges pick their client the same way. An AI Gateway endpoint ("gateway") can itself use
        # LiteLLM, and so can a provider from a plugin.
        return (
            GatewayAdapter.is_applicable(model_uri=model_uri, prompt=[])
            and provider in Provider.values()
            and provider != Provider.LITELLM
        )
    except (AttributeError, ImportError, MlflowException):
        return False


def _validate_judge_inference_params(
    serialized_scorer: dict[str, Any], *, show_value: bool = True
) -> None:
    """Reject judge ``inference_params`` that set where the judge's requests are sent.

    The LiteLLM judge adapter merges ``inference_params`` into the ``litellm.completion()``
    kwargs last, so they would take precedence over the endpoint the server configured. The
    judge endpoint is configured on the server, so the gateway destination keys rejected for
    third-party scorer kwargs are rejected here too, at any nesting depth and inside any
    wrapping scorer. Providers build request hosts from the region keys, so those must be bare
    region names, Snowflake's ``account_id`` must be a bare account identifier, and Vertex AI
    service account keys must pass ``_load_gateway_vertex_credentials``. ``show_value=False``
    leaves a rejected region or account value out of the error message. Options that only LiteLLM
    reads are checked if the scorer can use it.
    """
    can_use_litellm = _can_use_litellm(serialized_scorer)
    for field, data in _iter_judge_pydantic_data(serialized_scorer):
        params = data.get("inference_params")
        # The adapter applies these with `dict.update`, which also accepts a list of key/value
        # pairs, so only a mapping (or null) is a valid shape.
        if params is not None and not isinstance(params, dict):
            raise MlflowException.invalid_parameter_value(
                f"{field}.inference_params must be a JSON object, got {type(params).__name__}."
            )
        found = _find_destination_keys(params)
        if not can_use_litellm:
            found -= _LITELLM_DESTINATION_KEYS
        if found := sorted(found):
            raise MlflowException.invalid_parameter_value(
                f"{field}.inference_params must not contain {', '.join(map(repr, found))}: "
                "these options choose where the judge's LLM client sends requests. Configure "
                "the judge endpoint on the server instead, for example through a gateway "
                "endpoint ('gateway:/<name>') or the provider's environment variables."
            )
        _validate_gateway_region_keys(params, f"{field}.inference_params", show_value=show_value)
        _validate_gateway_snowflake_account_keys(
            params, f"{field}.inference_params", show_value=show_value
        )
        # Like third-party scorer kwargs, these are used as stored, so a path is never accepted.
        _validate_gateway_vertex_credentials(params, f"{field}.inference_params", allow_file=False)
        if can_use_litellm:
            _validate_gateway_credential_file_keys(params, f"{field}.inference_params")
            _validate_api_key_is_not_json_object(params, f"{field}.inference_params")
            _validate_response_schemas(params, request_can_disable=True)


_SCORER_MODEL_KEYS = frozenset({"model", "embedding_model"})
# Inside JSON schema options, the keys whose values are schemas or example data, where ``model`` is
# not the model to call. A tool's own ``model`` is still checked.
_SCHEMA_DATA_KEYS = _RESPONSE_SCHEMA_KEYS | {"parameters", "input_schema", "input_examples"}
_MODEL_URL_REMEDY = (
    "To call a custom endpoint, use a gateway endpoint ('gateway:/<name>') whose secret sets "
    "'api_base'."
)


def _validate_scorer_destination_options(
    serialized_scorer: Any, *, show_value: bool = True
) -> None:
    """Reject a serialized scorer whose options set where its LLM client sends requests.

    Runs the third-party scorer ``kwargs``, judge ``inference_params`` and model checks. Pass
    ``show_value=False`` when checking a stored scorer whose error is logged, so that rejected
    stored values stay out of the server logs.
    """
    _validate_third_party_scorer_data(serialized_scorer, show_value=show_value)
    _validate_judge_inference_params(serialized_scorer, show_value=show_value)
    # MemAlign always embeds with LiteLLM.
    model_keys = (
        _SCORER_MODEL_KEYS
        if _can_use_litellm(serialized_scorer)
        else _SCORER_MODEL_KEYS - {"model"}
    )
    for key, value in _iter_key_values(
        serialized_scorer, model_keys, schema_skip=_SCHEMA_DATA_KEYS
    ):
        _validate_model_is_not_url(value, f"The scorer's {key!r}", _MODEL_URL_REMEDY)


# LLM options a prompt optimization job may set for its reflection model. Endpoints and credentials
# come from the server or a gateway endpoint instead.
_PROMPT_OPTIMIZER_LLM_OPTIONS = GATEWAY_REGION_KEYS | {
    "frequency_penalty",
    "max_completion_tokens",
    "max_retries",
    "max_tokens",
    "num_retries",
    "presence_penalty",
    "reasoning_effort",
    "seed",
    "stop",
    "temperature",
    "thinking",
    "timeout",
    "top_k",
    "top_p",
}


def _validate_prompt_optimizer_config(optimizer_config: Any) -> None:
    """Allow only common generation settings in a prompt optimization job's LLM options."""

    def check_object(value: Any, field: str) -> dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise MlflowException.invalid_parameter_value(
                f"{field} must be a JSON object, got {type(value).__name__}."
            )
        return value

    config = check_object(optimizer_config, "optimizer_config_json")
    _validate_model_is_not_url(
        config.get("reflection_model"), "'reflection_model'", _MODEL_URL_REMEDY
    )
    gepa_kwargs = check_object(config.get("gepa_kwargs"), "gepa_kwargs")
    for field, value in (
        ("lm_kwargs", config.get("lm_kwargs")),
        ("gepa_kwargs.reflection_lm_kwargs", gepa_kwargs.get("reflection_lm_kwargs")),
    ):
        params = check_object(value, field)
        if unsupported := sorted(set(params) - _PROMPT_OPTIMIZER_LLM_OPTIONS):
            raise MlflowException.invalid_parameter_value(
                f"{field} does not support {', '.join(map(repr, unsupported))} in prompt "
                "optimization jobs. Supported options: "
                f"{', '.join(sorted(_PROMPT_OPTIMIZER_LLM_OPTIONS))}. Configure "
                "endpoints and credentials on the server or through a gateway endpoint."
            )
        _validate_gateway_region_keys(params, field)
        region = params.get("aws_region_name")
        if region and not re.fullmatch(r"[a-z]{2,4}(-[a-z]+)+-[0-9]+", region):
            raise MlflowException.invalid_parameter_value(
                f"{field} 'aws_region_name' must be an AWS region such as 'us-east-1'; "
                f"got {region!r}"
            )


def _validate_icon_url(url: str) -> None:
    """Validate a registry icon URL on write/update requests.

    Default behavior accepts only public HTTPS targets. This follows the
    existing webhook pattern for scheme and private-IP controls, with an
    optional hostname allowlist layered on top for stricter deployments.

    Operators can further configure:
    - ``MLFLOW_ICON_URL_ALLOWED_SCHEMES`` to allow schemes like ``http``
    - ``MLFLOW_ICON_URL_ALLOW_PRIVATE_IPS=true`` to allow localhost /
      loopback / private-network targets
    - ``MLFLOW_ICON_URL_ALLOWED_DOMAINS`` for a strict hostname allowlist
    """
    allowed_schemes = MLFLOW_ICON_URL_ALLOWED_SCHEMES.get()
    allow_private_ips = MLFLOW_ICON_URL_ALLOW_PRIVATE_IPS.get()
    _validate_public_https_url(
        url,
        field_name="Icon URL",
        allowed_schemes=allowed_schemes,
        allow_private_ips=allow_private_ips,
    )

    allowed_domains = MLFLOW_ICON_URL_ALLOWED_DOMAINS.get()
    if not allowed_domains:
        return

    hostname = urllib.parse.urlparse(url).hostname
    if not hostname:
        raise MlflowException.invalid_parameter_value(f"Icon URL must include a hostname: {url!r}")

    normalized_hostname = hostname.lower()
    normalized_allowed_domains = [pattern.lower() for pattern in allowed_domains]
    if not any(fnmatch(normalized_hostname, pattern) for pattern in normalized_allowed_domains):
        raise MlflowException.invalid_parameter_value(
            f"Icon URL host {hostname!r} is not in the allowed domain list: "
            f"{', '.join(allowed_domains)}."
        )


def _validate_icon_mime_type(mime_type: str | None) -> None:
    if mime_type is None:
        return

    if not isinstance(mime_type, str):
        raise MlflowException.invalid_parameter_value(
            f"Invalid icon mimeType {mime_type!r}. Allowed values must use the 'image/*' media "
            "type."
        )

    normalized = mime_type.strip().lower()
    if not normalized.startswith("image/") or normalized == "image/":
        raise MlflowException.invalid_parameter_value(
            f"Invalid icon mimeType {mime_type!r}. Allowed values must use the 'image/*' "
            "media type."
        )


def _validate_list_max_length(items: list[Any], field_name: str, max_length: int) -> None:
    if len(items) > max_length:
        raise MlflowException.invalid_parameter_value(
            f"Invalid {field_name}. It must contain at most {max_length} items."
        )


def _validate_mcp_initial_status(status: Any, field_name: str = "status") -> None:
    normalized_status = getattr(status, "value", status)
    if normalized_status not in {"draft", "active"}:
        raise MlflowException.invalid_parameter_value(
            f"Initial MCP server registration {field_name} must be 'draft' or 'active'."
        )


def _validate_icon_payloads(icons: Any, field_name: str = "icons") -> None:
    if icons is None:
        return

    if not isinstance(icons, list):
        raise MlflowException.invalid_parameter_value(f"Invalid {field_name}. Expected a list.")

    _validate_list_max_length(icons, field_name, _MAX_REGISTRY_ICONS_PER_LIST)

    for idx, icon in enumerate(icons):
        icon_field_name = f"{field_name}[{idx}]"
        if not isinstance(icon, dict):
            raise MlflowException.invalid_parameter_value(
                f"Invalid {icon_field_name}. Expected an object."
            )
        if "src" not in icon:
            raise MlflowException.invalid_parameter_value(
                f"Invalid {icon_field_name}. Missing required key 'src'."
            )

        _validate_icon_url(icon["src"])
        _validate_icon_mime_type(icon.get("mimeType"))


def _strip_mcp_icon_response_fields(
    icons: list[dict[str, Any]] | None,
    field_name: str = "icons",
) -> list[dict[str, Any]] | None:
    """Sanitize response-only icon fields before persisting write payloads.

    ``source="server"`` is ignored (stripped) so clients can echo resolved server
    icons on update. ``source="version"`` is rejected because writing it would
    persist a version-resolved icon as an explicit server override.
    """
    if icons is None:
        return None

    sanitized: list[dict[str, Any]] = []
    for idx, icon in enumerate(icons):
        if not isinstance(icon, dict):
            sanitized.append(icon)
            continue

        source = icon.get("source")
        if source == "version":
            raise MlflowException.invalid_parameter_value(
                f"Invalid {field_name}[{idx}].source: 'version' is response-only and "
                "cannot be written. Writing it would persist a version-resolved icon "
                "as a server override. Omit source, or send source='server' when "
                "echoing a server icon."
            )

        # Ignore response-only source="server" (and drop any other source key).
        sanitized.append({key: value for key, value in icon.items() if key != "source"})
    return sanitized


def _validate_mcp_tool_payloads(tools: Any, field_name: str = "tools") -> None:
    if tools is None:
        return

    if not isinstance(tools, list):
        raise MlflowException.invalid_parameter_value(f"Invalid {field_name}. Expected a list.")

    _validate_list_max_length(tools, field_name, _MAX_MCP_TOOLS_PER_LIST)


def _validate_webhook_url(url: str) -> None:
    if not isinstance(url, str):
        raise MlflowException.invalid_parameter_value(
            f"Webhook URL must be a string, got {type(url).__name__!r}"
        )

    if not url.strip():
        raise MlflowException.invalid_parameter_value(
            f"Webhook URL cannot be empty or just whitespace: {url!r}"
        )

    try:
        parsed_url = urllib.parse.urlparse(url)
    except ValueError as e:
        raise MlflowException.invalid_parameter_value(f"Invalid webhook URL {url!r}: {e!r}") from e
    schemes = _MLFLOW_WEBHOOK_ALLOWED_SCHEMES.get()
    if parsed_url.scheme not in schemes:
        raise MlflowException.invalid_parameter_value(
            f"Invalid webhook URL scheme: {parsed_url.scheme!r}. "
            f"Allowed schemes are: {', '.join(schemes)}."
        )

    # urllib3 (used by requests for delivery) ends the authority at a backslash while
    # urllib.parse does not, so the two would disagree on which host the URL targets.
    if "\\" in parsed_url.netloc:
        raise MlflowException.invalid_parameter_value(
            f"Webhook URL must not contain a backslash in its network location: {url!r}"
        )

    if not parsed_url.hostname:
        raise MlflowException.invalid_parameter_value(
            f"Webhook URL must include a hostname: {url!r}"
        )

    delivery_hostname = _get_webhook_delivery_hostname(url)
    if not _MLFLOW_WEBHOOK_ALLOW_PRIVATE_IPS.get():
        _validate_hostname_resolves_to_public_ips(delivery_hostname, "Webhook URL")


def _get_webhook_delivery_hostname(url: str) -> str | None:
    # Webhooks are delivered with requests, which normalizes the host before connecting
    # (e.g. IDNA 2008 encoding and percent-encoding), so the name it resolves can differ
    # from `urllib.parse.urlparse(url).hostname`. Validate the name requests will use.
    prepared = requests.PreparedRequest()
    # Malformed URLs can surface as a plain ValueError from urllib3 rather than a
    # RequestException; report both as invalid input instead of a server error.
    try:
        prepared.prepare_url(url, None)
        return urllib.parse.urlparse(prepared.url).hostname
    except (requests.exceptions.RequestException, ValueError) as e:
        raise MlflowException.invalid_parameter_value(f"Invalid webhook URL {url!r}: {e!r}") from e


def _validate_webhook_events(events: list[WebhookEvent]) -> None:
    if (
        not events
        or not isinstance(events, list)
        or not all(isinstance(e, WebhookEvent) for e in events)
    ):
        raise MlflowException.invalid_parameter_value(
            f"Webhook events must be a non-empty list of WebhookEvent objects: {events}."
        )


def _resolve_experiment_ids_and_locations(
    experiment_ids: list[str] | None, locations: list[str] | None
) -> list[str]:
    if experiment_ids:
        if locations:
            raise MlflowException.invalid_parameter_value(
                "`experiment_ids` is deprecated, use `locations` instead."
            )
        else:
            locations = experiment_ids
    if not locations:
        return locations

    if invalid_experiment_ids := [location for location in locations if "." in location]:
        invalid_exp_ids_str = ", ".join(invalid_experiment_ids)
        if len(invalid_exp_ids_str) > 20:
            invalid_exp_ids_str = invalid_exp_ids_str[:20] + "..."
        raise MlflowException.invalid_parameter_value(
            "Locations must be a list of experiment IDs. "
            f"Found invalid experiment IDs: {invalid_exp_ids_str}."
        )

    return locations
