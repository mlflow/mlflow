"""Bounded, best-effort sanitization for persisted run diagnostics."""

import re

from mlflow.environment_variables import MLFLOW_RUN_ERROR_CAPTURE_MODE
from mlflow.utils.uri import redact_uri_credentials
from mlflow.utils.validation import MAX_TAG_VAL_LENGTH

# Bound scheme matching so large non-URL messages do not cause quadratic scans.
_URL = re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]{0,31}://(?:[^\s<>\"@]*@)?[^\s<>\"']+")
_QUOTED_VALUE = (
    r"\"(?:\\[\s\S]|[^\"\\])*(?:\"|\\?$)|"
    r"'(?:\\[\s\S]|[^'\\])*(?:'|\\?$)"
)
_AUTHORIZATION = re.compile(
    r"(?i)((?<![a-z0-9])authorization[\"']?\s*[:=]\s*)"
    r"(?:\[REDACTED\]|" + _QUOTED_VALUE + r"|[^\r\n}\]]+)"
)
_CREDENTIAL = re.compile(
    r"(?i)((?<![a-z0-9])(?:api[_-]?key|access[_-]?token|refresh[_-]?token|token|password|passwd|"
    r"secret|client[_-]?secret|aws[_-]?secret[_-]?access[_-]?key)[\"']?\s*[:=]\s*)"
    r"(?:\[REDACTED\]|" + _QUOTED_VALUE + r"|[^\s,;}\]]+)"
)
_PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)",
    re.DOTALL,
)
_API_TOKEN = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|dapi[0-9a-fA-F]{32})\b")


def redact_run_error(message: str) -> str:
    # Oversized input is omitted rather than truncated before redaction, which
    # could expose a partial credential that no longer matches its pattern.
    if len(message) > MAX_TAG_VAL_LENGTH * 8:
        return "Exception message omitted: exceeds diagnostic size limit"
    message = _PRIVATE_KEY.sub("[REDACTED PRIVATE KEY]", message)
    message = _URL.sub(lambda match: redact_uri_credentials(match.group()), message)
    message = _AUTHORIZATION.sub(lambda match: f"{match[1]}[REDACTED]", message)
    message = _CREDENTIAL.sub(lambda match: f"{match[1]}[REDACTED]", message)
    message = _API_TOKEN.sub("[REDACTED]", message)
    if len(message) > MAX_TAG_VAL_LENGTH:
        message = message[: MAX_TAG_VAL_LENGTH - 3] + "..."
    return message


def format_run_error(exc_type: type[BaseException], exception: BaseException) -> str | None:
    mode = MLFLOW_RUN_ERROR_CAPTURE_MODE.get()
    if mode == "disabled":
        return None
    error_type = exc_type.__name__
    if mode != "message":
        return error_type
    try:
        return redact_run_error(f"{error_type}: {exception}")
    except Exception:
        # Do not log the exception chain: it may contain the unredacted message.
        return error_type
