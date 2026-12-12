from __future__ import annotations

import re

from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    INVALID_PARAMETER_VALUE,
    PERMISSION_DENIED,
    RESOURCE_DOES_NOT_EXIST,
    TEMPORARILY_UNAVAILABLE,
    UNAUTHENTICATED,
)

# ``user:password@`` inside a URL.
_USERINFO_PATTERN = re.compile(r"(?<=://)[^/@\s]+@")
# The user part of an scp-style git URL such as ``user:token@host:org/repo.git``.
_SCP_USERINFO_PATTERN = re.compile(r"(?<![\w/])([^\s/@]+)(@(?=[\w.-]+:))?")
# Bearer / Basic tokens that transport libraries sometimes echo into messages. Neither scheme
# imposes a minimum length, so any token after the scheme word is redacted.
_AUTH_TOKEN_PATTERN = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]+")
# The query string of any URL: presigned links carry their signature or token there. Schemes
# are case-insensitive, so ``HTTPS://`` must be caught as well.
_URL_QUERY_PATTERN = re.compile(r"(?i)(https?://[^\s'\"?#<>]+)(\?[^\s'\"#<>]*)?")
# The query string of a bare request target such as ``/cdn/skills.zip?X-Amz-Signature=...``:
# urllib3 connection errors name the target without its scheme and host ("Max retries exceeded
# with url: /path?query"), so a signed redirect URL would otherwise slip past the pattern above.
# The lookbehind skips paths inside a full URL, which that pattern has already handled.
_REQUEST_TARGET_QUERY_PATTERN = re.compile(r"(?<![\w.:/-])(/[^\s'\"?#<>]*)(\?[^\s'\"#<>]*)?")


def _redact_scp_userinfo(match: re.Match) -> str:
    userinfo = match[1]
    stripped = userinfo.lstrip(":")
    _, separator, password = stripped.partition(":")
    if match[2] is None or not separator or not password:
        return match[0]
    return userinfo[: len(userinfo) - len(stripped)] + "***@"


def _redact_query(match: re.Match) -> str:
    return match[1] + "?***" if match[2] is not None else match[0]


def redact_credentials(text: str) -> str:
    """Remove URL userinfo, URL query strings, and auth tokens from ``text``."""
    text = _USERINFO_PATTERN.sub("***@", text)
    # Match whole candidates even when their closing delimiter is absent. Requiring
    # it would retry an unbounded match at every possible start in malformed text.
    text = _SCP_USERINFO_PATTERN.sub(_redact_scp_userinfo, text)
    text = _URL_QUERY_PATTERN.sub(_redact_query, text)
    text = _REQUEST_TARGET_QUERY_PATTERN.sub(_redact_query, text)
    return _AUTH_TOKEN_PATTERN.sub(r"\1 ***", text)


def display_path(value: str) -> str:
    """Render a path for an error message even when it holds undecodable bytes."""
    return value.encode("utf-8", "backslashreplace").decode("utf-8")


def content_unreadable(path: object, error: OSError) -> MlflowException:
    """Error for skill content on disk that cannot be read; permission problems keep their code."""
    code = PERMISSION_DENIED if isinstance(error, PermissionError) else INVALID_PARAMETER_VALUE
    return MlflowException(
        f"Cannot read skill content at '{display_path(str(path))}': {error.strerror or error}",
        error_code=code,
    )


def invalid_content(message: str) -> MlflowException:
    """Error for content that violates the skill content rules (paths, entry types, size)."""
    return MlflowException(redact_credentials(message), error_code=INVALID_PARAMETER_VALUE)


def error_code_for_http_status(status: int) -> int:
    if status == 401:
        return UNAUTHENTICATED
    if status == 403:
        return PERMISSION_DENIED
    if status in (404, 410):
        return RESOURCE_DOES_NOT_EXIST
    if status >= 500 or status == 429:
        return TEMPORARILY_UNAVAILABLE
    return RESOURCE_DOES_NOT_EXIST


def source_unavailable(
    source: str, detail: str, *, error_code: int = RESOURCE_DOES_NOT_EXIST
) -> MlflowException:
    """
    Error for a source that could not be fetched, preserving the underlying reason.

    ``error_code`` distinguishes authentication, permission, availability, and not-found
    failures so callers such as the CLI can map them to distinct exit statuses.
    """
    return MlflowException(
        f"Failed to fetch skill content from '{redact_credentials(source)}': "
        f"{redact_credentials(detail)}",
        error_code=error_code,
    )
