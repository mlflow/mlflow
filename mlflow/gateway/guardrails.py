from __future__ import annotations

import abc
import asyncio
import dataclasses
import functools
import json
import logging
import math
import urllib.parse
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Any

import aiohttp
import anyio
from fastapi import HTTPException
from packaging.version import Version

import mlflow
from mlflow.entities import SpanType
from mlflow.entities.assessment import Feedback
from mlflow.entities.gateway_guardrail import (
    GatewayGuardrail,
    GuardrailAction,
    GuardrailStage,
)
from mlflow.exceptions import MlflowException
from mlflow.gateway.constants import MLFLOW_GATEWAY_GUARDRAIL_DEPTH_HEADER
from mlflow.gateway.providers.utils import run_tracked_call_in_thread, send_request
from mlflow.genai.judges.utils import CategoricalRating
from mlflow.genai.utils.gateway_utils import server_gateway_uri
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE, INVALID_STATE
from mlflow.utils.validation import _validate_scorer_destination_options
from mlflow.utils.workspace_context import get_request_workspace
from mlflow.utils.workspace_utils import WORKSPACE_HEADER_NAME

if TYPE_CHECKING:
    from mlflow.genai.scorers import Scorer

_logger = logging.getLogger(__name__)

# In practice scorers return bool or str (e.g. "yes"/"no"), but Feedback and
# list[Feedback] are also supported for richer structured output.
ScorerResult = bool | str | Feedback | list[Feedback]


# A ``gateway:/`` judge blocks its thread on an HTTP call back into this server, and serving
# that call can need asyncio's default thread pool (authentication, DNS). A judge whose
# endpoint has a guardrail of its own waits for another judge thread, so any cap on judge
# threads can deadlock the worker; the cost is one thread per in-flight guarded request.
@functools.cache
def _judge_threads() -> anyio.CapacityLimiter:
    return anyio.CapacityLimiter(math.inf)


# Header added to internal sanitization requests so the gateway can skip guardrails
# on the call, preventing recursive guardrail execution loops.
_SANITIZE_BYPASS_HEADER = "X-MLflow-Guardrail-Bypass"
_MAX_RATIONALE_LEN = 500

# aiohttp's ``server_hostname`` request argument exists since 3.9.
_AIOHTTP_VERSION = Version(aiohttp.__version__)

# Only forward these headers to internal sanitization calls — forwarding all
# incoming headers (e.g. Content-Length) can cause failures. The inbound Host is set
# separately (see ``JudgeGuardrail._sanitize``).
_ALLOWED_AUTH_HEADERS = frozenset({"authorization"})

_SANITIZE_SYSTEM_PROMPT = """\
You are a content sanitizer. You will receive a JSON payload and an issue description.
Fix the issue by modifying the content using the following rules:
- Replace content that cannot be safely rephrased (e.g. sensitive data, PII, credentials)
  with [REDACTED].
- Rewrite content that can be made acceptable (e.g. soften hostile tone, remove bias,
  generalize specifics).
Preserve the payload structure and overall intent. Do not add new fields or change the schema.
Return ONLY a valid JSON object with the same schema as the input payload.

Issue: {rationale}

Input payload:
{payload_json}"""


@contextmanager
def _guardrail_span(name: str, span_type: str):
    with mlflow.start_span(name=name, span_type=span_type) as span:
        try:
            yield span
        except asyncio.CancelledError:
            # Cancellation bypasses start_span's Exception handler.
            span.set_status("ERROR")
            raise


class GuardrailViolation(MlflowException):
    """Raised when a guardrail blocks a request or response."""

    def __init__(self, guardrail_name: str, rationale: str) -> None:
        self.guardrail_name = guardrail_name
        self.rationale = rationale
        super().__init__(
            f"Guardrail '{guardrail_name}' blocked: {rationale}",
            error_code=INVALID_PARAMETER_VALUE,
        )


class UnsupportedGuardrailScorerError(MlflowException):
    """Raised when a guardrail is configured with a custom ``@scorer`` scorer.

    A guardrail runs its scorer in the server process, which never executes custom scorer code.
    This is a configuration error that must fail the request rather than silently drop the
    guardrail, so an endpoint never serves traffic without a guardrail it is configured to run.
    """

    def __init__(self, guardrail_name: str, reason: str | None = None) -> None:
        reason = reason or (
            "uses a custom scorer defined with the @scorer decorator, which gateway guardrails do "
            "not support. Replace it with a built-in scorer or a judge created with make_judge, "
            "or remove it from this endpoint."
        )
        super().__init__(f"Guardrail '{guardrail_name}' {reason}", error_code=INVALID_STATE)


class Guardrail(abc.ABC):
    """Base interface for gateway guardrails.

    A guardrail inspects and optionally transforms request/response payloads.
    Subclasses must implement ``process_request`` and ``process_response``.
    """

    @abc.abstractmethod
    async def process_request(
        self,
        request: dict[str, Any],
        auth_headers: dict[str, str] | None = None,
        usage_tracking: bool = False,
    ) -> dict[str, Any]:
        """Process an incoming request payload before LLM invocation.

        Args:
            request: The chat request payload as a dict.
            auth_headers: Optional HTTP headers to forward when making
                internal calls (a ``gateway:/`` judge, or sanitization).
            usage_tracking: If True, emit MLflow tracing spans for this
                guardrail execution.

        Returns:
            The (possibly modified) request payload.

        Raises:
            GuardrailViolation: If the guardrail blocks the request.
        """

    @abc.abstractmethod
    async def process_response(
        self,
        request: dict[str, Any],
        response: dict[str, Any],
        auth_headers: dict[str, str] | None = None,
        usage_tracking: bool = False,
    ) -> dict[str, Any]:
        """Process an outgoing response payload after LLM invocation.

        Args:
            request: The original request payload.
            response: The chat response payload as a dict.
            auth_headers: Optional HTTP headers to forward when making
                internal calls (a ``gateway:/`` judge, or sanitization).
            usage_tracking: If True, emit MLflow tracing spans for this
                guardrail execution.

        Returns:
            The (possibly modified) response payload.

        Raises:
            GuardrailViolation: If the guardrail blocks the response.
        """


class JudgeGuardrail(Guardrail):
    """Guardrail backed by an MLflow scorer/judge.

    Runs the judge on the request (BEFORE stage) or response (AFTER stage).
    For VALIDATION actions, blocks if the judge returns a failing value.
    For SANITIZATION actions, delegates to ``_sanitize`` (implemented in a
    future PR that wires guardrails into the gateway request flow).

    Args:
        scorer: An MLflow ``Scorer`` instance (e.g. from ``get_scorer``).
        stage: Whether this guardrail runs BEFORE or AFTER LLM invocation.
        action: Whether the guardrail validates (blocks) or sanitizes (modifies).
        name: Human-readable name for error messages.
        action_llm_url: Base URL of this server for the sanitization call. ``_sanitize``
            appends the action endpoint's invocations path.
        gateway_uri: URL at which this server reaches itself. ``gateway:/`` judge models
            are routed here, because inside the server the tracking URI is the backend store.
        host_header: ``Host`` header of the request being guarded, sent on the sanitization
            call so the server's Host allowlist and TLS certificate apply as they did to that
            request.
        depth: Number of guardrail judges above the request being guarded.
    """

    def __init__(
        self,
        scorer: Scorer,
        stage: GuardrailStage,
        action: GuardrailAction,
        name: str,
        action_llm_url: str | None = None,
        action_endpoint_name: str | None = None,
        gateway_uri: str | None = None,
        host_header: str | None = None,
        depth: int = 0,
    ) -> None:
        self.scorer = scorer
        self.stage = stage
        self.action = action
        self.name = name
        self.action_llm_url = action_llm_url
        self.action_endpoint_name = action_endpoint_name
        self.gateway_uri = gateway_uri
        self.host_header = host_header
        self.depth = depth

    def _invoke_judge(
        self,
        *,
        inputs: dict[str, Any] | None = None,
        outputs: dict[str, Any] | None = None,
        auth_headers: dict[str, str] | None = None,
    ) -> ScorerResult:
        kwargs: dict[str, Any] = {}
        if inputs is not None:
            kwargs["inputs"] = inputs
        if outputs is not None:
            kwargs["outputs"] = outputs
        # A judge on a gateway:/ model calls that endpoint over HTTP, which traces the call
        # under its own tracing mode (see `_sanitize` for why exclusion isn't propagated).
        with server_gateway_uri(self.gateway_uri, auth_headers, guardrail_depth=self.depth + 1):
            return self.scorer(**kwargs)

    async def _invoke_untraced_judge(
        self,
        inputs: dict[str, Any],
        outputs: dict[str, Any] | None = None,
        auth_headers: dict[str, str] | None = None,
    ) -> ScorerResult:
        call = functools.partial(
            self._invoke_judge, inputs=inputs, outputs=outputs, auth_headers=auth_headers
        )
        # AnyIO shields a direct await in a cancel scope until the thread finishes (seen on
        # 3.6.2, 4.0.0 and 4.16); the wrapping task returns at once, as asyncio.to_thread did.
        return await asyncio.create_task(anyio.to_thread.run_sync(call, limiter=_judge_threads()))

    async def _invoke_traced_judge(
        self,
        inputs: dict[str, Any],
        outputs: dict[str, Any] | None = None,
        auth_headers: dict[str, str] | None = None,
    ) -> ScorerResult:
        with _guardrail_span("judge", SpanType.EVALUATOR) as span:
            result = await run_tracked_call_in_thread(
                lambda: self._invoke_judge(
                    inputs=inputs, outputs=outputs, auth_headers=auth_headers
                ),
                limiter=_judge_threads(),
            )
            passed = self._is_passing(result)
            span.set_outputs({"passed": passed, "rationale": self._get_rationale(result)})
            return result

    def _is_passing(self, result: ScorerResult) -> bool:
        """Determine whether the judge result indicates a pass.

        When the result is a ``Feedback``, reads ``.value``. For plain
        scalars, interprets the value directly. String values are compared
        against ``CategoricalRating.YES``.
        """
        if isinstance(result, list):
            return all(self._is_passing(f) for f in result)
        if isinstance(result, Feedback):
            value = result.value
        elif isinstance(result, (bool, str)):
            value = result
        else:
            raise TypeError(
                f"Scorer returned an unexpected value type {type(result).__name__!r}; "
                "expected bool, str, Feedback, or list[Feedback]."
            )

        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() == CategoricalRating.YES.value
        raise TypeError(
            f"Scorer or Feedback returned an unexpected value type {type(value).__name__!r}; "
            "expected bool or str."
        )

    def _get_rationale(self, result: ScorerResult) -> str:
        if isinstance(result, Feedback):
            raw = result.rationale or str(result.value)
        elif isinstance(result, list):
            failing = [self._get_rationale(f) for f in result if not self._is_passing(f)]
            raw = "; ".join(failing) if failing else ""
        else:
            raw = str(result)
        return raw[:_MAX_RATIONALE_LEN]

    def _tls_server_hostname(self, url: str) -> str | None:
        # When the server terminates TLS itself, its certificate names the host clients connect
        # to, not the server's own address, so verify it against the guarded request's host.
        if not url.startswith("https://") or not self.host_header:
            return None
        if _AIOHTTP_VERSION < Version("3.9"):
            raise GuardrailViolation(
                self.name,
                "Sanitization on a server that terminates TLS itself needs aiohttp>=3.9 (found "
                f"{aiohttp.__version__}). Upgrade aiohttp, or terminate TLS in a proxy in front "
                "of the server.",
            )
        unusable = "Sanitization could not use the request's host for the TLS check."
        try:
            hostname = urllib.parse.urlsplit(f"//{self.host_header}").hostname
            # ssl IDNA-encodes the name for the TLS check; reject one it can't encode here.
            encoded = (hostname or "").encode("idna")
        except ValueError as e:
            raise GuardrailViolation(self.name, unusable) from e
        # ssl raises TypeError on a NUL byte; also cap the name at DNS's 253 characters.
        if b"\x00" in encoded or len(encoded.removesuffix(b".")) > 253:
            raise GuardrailViolation(self.name, unusable)
        return hostname

    async def _sanitize(
        self,
        payload: dict[str, Any],
        rationale: str,
        auth_headers: dict[str, str] | None = None,
        usage_tracking: bool = False,
        payload_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send the full payload to the action endpoint LLM for rewriting.

        Posts a chat request to the action endpoint's invocations route on this server
        (``action_llm_url`` plus the endpoint path).

        When ``payload_schema`` is provided the sanitization request includes a
        ``response_format`` constraint so the action LLM returns a JSON object
        that matches the schema.  Pass ``None`` (the default) for passthrough or
        request-side payloads where no schema constraint is needed.
        """
        if not self.action_endpoint_name:
            raise GuardrailViolation(
                self.name,
                "Sanitization requires an action endpoint but none was configured.",
            )
        if not self.action_llm_url:
            raise GuardrailViolation(
                self.name,
                "Sanitization calls this server's own address, but the server reported no TCP "
                "address (for example, it listens on a unix socket).",
            )

        url = self.action_llm_url
        # Like a judge on a gateway:/ model, the action endpoint traces this call under its
        # own tracing mode, so content exclusion on the guarded endpoint does not carry
        # over. It is not propagated on purpose: any client could send the same marker to
        # hide its own requests from an endpoint that keeps full traces.
        path = f"gateway/{self.action_endpoint_name}/mlflow/invocations"
        body: dict[str, Any] = {
            "messages": [
                {
                    "role": "user",
                    "content": _SANITIZE_SYSTEM_PROMPT.format(
                        rationale=rationale,
                        payload_json=json.dumps(payload, indent=2),
                    ),
                },
            ],
        }
        if payload_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "sanitized_payload",
                    "strict": False,
                    "schema": payload_schema,
                },
            }

        headers = (
            {k: v for k, v in auth_headers.items() if k.lower() in _ALLOWED_AUTH_HEADERS}
            if auth_headers
            else {}
        )
        # Bypass guardrails on the sanitization call to prevent recursive loops.
        headers[_SANITIZE_BYPASS_HEADER] = "1"
        headers[MLFLOW_GATEWAY_GUARDRAIL_DEPTH_HEADER] = str(self.depth + 1)
        # Resolve the action endpoint in the guarded request's workspace. Without the header,
        # the server resolves the name in the default workspace.
        if ws := get_request_workspace():
            headers[WORKSPACE_HEADER_NAME] = ws
        if self.host_header:
            headers["Host"] = self.host_header
        server_hostname = self._tls_server_hostname(url)

        span_ctx = (
            _guardrail_span("sanitization", SpanType.LLM) if usage_tracking else nullcontext()
        )
        with span_ctx as san_span:
            if san_span is not None:
                san_span.set_inputs({"payload": payload, "rationale": rationale})

            try:
                # This calls back into this server's own gateway route, which is commonly
                # bound to localhost, so the upstream SSRF guard (meant for user-supplied
                # provider hosts) must not apply here.
                resp_json = await send_request(
                    headers=headers,
                    base_url=url,
                    path=path,
                    payload=body,
                    ssrf_protect=False,
                    server_hostname=server_hostname,
                )
            except HTTPException as e:
                raise GuardrailViolation(
                    self.name, f"Sanitization request failed: {e.detail}"
                ) from e
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                _logger.warning(
                    "Sanitization request for guardrail %r failed", self.name, exc_info=True
                )
                raise GuardrailViolation(
                    self.name, "Sanitization request could not reach the action endpoint."
                ) from e

            try:
                content = resp_json["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as e:
                raise GuardrailViolation(
                    self.name,
                    "Sanitization LLM response is missing 'choices[0].message.content'.",
                ) from e

            try:
                result = json.loads(content)
            except (json.JSONDecodeError, TypeError) as e:
                raise GuardrailViolation(
                    self.name,
                    "Sanitization LLM returned invalid JSON.",
                ) from e

            if san_span is not None:
                san_span.set_outputs(result)
            return result

    async def _enforce(
        self,
        payload: dict[str, Any],
        result: ScorerResult,
        auth_headers: dict[str, str] | None,
        usage_tracking: bool = False,
        payload_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Block or sanitize *payload* based on *result*.

        Raises ``GuardrailViolation`` for VALIDATION action, or delegates to
        ``_sanitize`` for SANITIZATION action.  Returns *payload* unchanged
        when the judge passes.
        """
        if self._is_passing(result):
            return payload

        rationale = self._get_rationale(result)

        if self.action == GuardrailAction.VALIDATION:
            raise GuardrailViolation(self.name, rationale)

        return await self._sanitize(
            payload,
            rationale,
            auth_headers=auth_headers,
            usage_tracking=usage_tracking,
            payload_schema=payload_schema,
        )

    async def process_request(
        self,
        request: dict[str, Any],
        auth_headers: dict[str, str] | None = None,
        usage_tracking: bool = False,
        payload_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.stage == GuardrailStage.AFTER:
            return request

        if not usage_tracking:
            result = await self._invoke_untraced_judge(request, auth_headers=auth_headers)
            return await self._enforce(request, result, auth_headers, payload_schema=payload_schema)

        with _guardrail_span(f"guardrail/{self.name}", SpanType.GUARDRAIL) as gspan:
            gspan.set_inputs(request)
            result = await self._invoke_traced_judge(request, auth_headers=auth_headers)
            output = await self._enforce(
                request,
                result,
                auth_headers,
                usage_tracking=usage_tracking,
                payload_schema=payload_schema,
            )
            gspan.set_outputs(output)
            return output

    async def process_response(
        self,
        request: dict[str, Any],
        response: dict[str, Any],
        auth_headers: dict[str, str] | None = None,
        usage_tracking: bool = False,
        payload_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.stage == GuardrailStage.BEFORE:
            return response

        if not usage_tracking:
            result = await self._invoke_untraced_judge(request, response, auth_headers=auth_headers)
            return await self._enforce(
                response, result, auth_headers, payload_schema=payload_schema
            )

        with _guardrail_span(f"guardrail/{self.name}", SpanType.GUARDRAIL) as gspan:
            gspan.set_inputs({"request": request, "response": response})
            result = await self._invoke_traced_judge(request, response, auth_headers=auth_headers)
            output = await self._enforce(
                response,
                result,
                auth_headers,
                usage_tracking=usage_tracking,
                payload_schema=payload_schema,
            )
            gspan.set_outputs(output)
            return output

    @classmethod
    def from_entity(
        cls,
        entity: GatewayGuardrail,
        *,
        gateway_uri: str | None = None,
        host_header: str | None = None,
        depth: int = 0,
    ) -> JudgeGuardrail:
        """Convert a ``GatewayGuardrail`` entity into a callable ``JudgeGuardrail``.

        Deserializes the scorer stored in ``entity.scorer`` (a ``ScorerVersion``)
        back into a live ``Scorer`` instance.

        Args:
            entity: A ``GatewayGuardrail`` entity containing a ``ScorerVersion``.
            gateway_uri: URL at which this server reaches itself, used by ``gateway:/``
                judge models and, with ``entity.action_endpoint_name``, by sanitization.
            host_header: ``Host`` header of the request being guarded, sent on the
                sanitization call.
            depth: Number of guardrail judges above the request being guarded.

        Returns:
            A ``JudgeGuardrail`` ready to process requests/responses.
        """
        from mlflow.genai.scorers import Scorer  # lazy: heavy transitive deps
        from mlflow.genai.scorers.base import _serialized_scorer_is_custom_code

        action_llm_url = gateway_uri if entity.action_endpoint_name else None

        # A guardrail runs its scorer in the server process. Custom scorers defined with the
        # @scorer decorator would execute their stored source here, so they are not supported as
        # guardrails (this also covers one registered before guardrail creation rejected them).
        if _serialized_scorer_is_custom_code(entity.scorer.serialized_scorer):
            raise UnsupportedGuardrailScorerError(entity.name)

        # A scorer registered before the server checked its options can still carry them.
        serialized_data = entity.scorer.serialized_scorer
        if dataclasses.is_dataclass(serialized_data):
            serialized_data = dataclasses.asdict(serialized_data)
        try:
            _validate_scorer_destination_options(serialized_data, show_value=False)
        except MlflowException as e:
            raise UnsupportedGuardrailScorerError(
                entity.name,
                f"cannot run its scorer: {e.message} Register a new version of the scorer and "
                "recreate the guardrail with it, or remove the guardrail from this endpoint.",
            ) from None

        return cls(
            scorer=Scorer.model_validate(entity.scorer.serialized_scorer),
            stage=entity.stage,
            action=entity.action,
            name=entity.name,
            action_llm_url=action_llm_url,
            action_endpoint_name=entity.action_endpoint_name,
            gateway_uri=gateway_uri,
            host_header=host_header,
            depth=depth,
        )
