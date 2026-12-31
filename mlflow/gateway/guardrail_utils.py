from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException, Request
from pydantic import BaseModel

from mlflow.entities.gateway_guardrail import GuardrailStage
from mlflow.gateway.constants import (
    MLFLOW_GATEWAY_AUTH_HEADER,
    MLFLOW_GATEWAY_GUARDRAIL_DEPTH_HEADER,
)
from mlflow.gateway.guardrails import JudgeGuardrail, UnsupportedGuardrailScorerError
from mlflow.gateway.schemas import chat
from mlflow.server.asgi_utils import get_server_self_url
from mlflow.tracking.request_auth.assistant_delegation_request_auth_provider import (
    ASSISTANT_DELEGATION_HEADER,
)
from mlflow.types.chat import ChatCompletionResponse

if TYPE_CHECKING:
    from mlflow.store.tracking.gateway.entities import GatewayEndpointConfig
    from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore

_logger = logging.getLogger(__name__)

# Guardrail judges on gateway:/ models call endpoints that can have guardrails of their own. Past
# this many levels the judges are assumed to call each other's endpoints in a cycle.
_MAX_GUARDRAIL_DEPTH = 3

# Request headers that carry the caller's credentials: MLflow's own auth reads the first three on
# gateway routes, and a third-party auth app may use a session cookie.
_CALLER_CREDENTIAL_HEADERS = (
    MLFLOW_GATEWAY_AUTH_HEADER.lower(),
    ASSISTANT_DELEGATION_HEADER.lower(),
    "authorization",
    "cookie",
)


def load_guardrails(
    store: SqlAlchemyStore,
    endpoint_config: GatewayEndpointConfig,
    request: Request,
) -> list[JudgeGuardrail]:
    """Load guardrails for an endpoint and convert to callable JudgeGuardrail instances."""
    # Configs are returned ordered by execution_order ASC (nulls last), then guardrail_id.
    configs = store.list_endpoint_guardrail_configs(endpoint_config.endpoint_id)
    if not configs:
        return []

    depth = _get_guardrail_depth(request)
    if depth >= _MAX_GUARDRAIL_DEPTH:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Guardrails of endpoint '{endpoint_config.endpoint_name}' were called from "
                f"{depth} nested guardrail judges. Check for guardrail judges that call each "
                "other's endpoints."
            ),
        )

    # Guardrail self-calls go to the server's own address.
    gateway_uri = get_server_self_url(request)
    host_header = request.headers.get("host")
    guardrails = []
    for config in configs:
        if config.guardrail is None:
            continue
        try:
            resolved_scorer = store.resolve_endpoint_in_scorer(config.guardrail.scorer)
            guardrail = dataclasses.replace(config.guardrail, scorer=resolved_scorer)
            guardrails.append(
                JudgeGuardrail.from_entity(
                    guardrail, gateway_uri=gateway_uri, host_header=host_header, depth=depth
                )
            )
        except UnsupportedGuardrailScorerError:
            # A custom-scorer guardrail can never run in the server, so this is a lasting
            # configuration error rather than a transient load failure. Fail the request instead
            # of skipping, so the endpoint does not keep serving traffic without the guardrail.
            _logger.error(
                "Guardrail %s on endpoint %s uses an unsupported custom scorer; failing request",
                config.guardrail_id,
                endpoint_config.endpoint_id,
            )
            raise
        except Exception:
            _logger.warning(
                "Failed to load guardrail %s, skipping", config.guardrail_id, exc_info=True
            )
    return guardrails


def _get_guardrail_depth(request: Request) -> int:
    # The header is client input: a value it can't parse, or a negative one, must not let
    # guardrails nest deeper than the limit.
    try:
        return max(int(request.headers.get(MLFLOW_GATEWAY_GUARDRAIL_DEPTH_HEADER, 0)), 0)
    except ValueError:
        return 0


def extract_auth_headers(headers: dict[str, str]) -> dict[str, str]:
    """Return only the caller's credential headers, for internal guardrail calls."""
    return {
        k.lower(): v for k, v in headers.items() if v and k.lower() in _CALLER_CREDENTIAL_HEADERS
    }


async def run_pre_llm_guardrails(
    guardrails: list[JudgeGuardrail],
    payload_dict: dict[str, Any],
    auth_headers: dict[str, str] | None = None,
    usage_tracking: bool = False,
    payload_model: type[BaseModel] | None = None,
) -> dict[str, Any]:
    """Run pre-LLM guardrails on the request payload. Returns the (possibly modified) dict."""
    pre_llm_guardrails = [g for g in guardrails if g.stage == GuardrailStage.BEFORE]
    if not pre_llm_guardrails:
        return payload_dict

    # Generating the JSON schema takes milliseconds, so only do it when a guardrail runs.
    schema = payload_model.model_json_schema() if payload_model else None
    for guardrail in pre_llm_guardrails:
        payload_dict = await guardrail.process_request(
            payload_dict,
            auth_headers=auth_headers,
            usage_tracking=usage_tracking,
            payload_schema=schema,
        )
    return payload_dict


async def run_post_llm_guardrails(
    guardrails: list[JudgeGuardrail],
    request_payload: dict[str, Any],
    response: chat.ResponsePayload,
    auth_headers: dict[str, str] | None = None,
    usage_tracking: bool = False,
) -> chat.ResponsePayload:
    """Run post-LLM guardrails on the response. Returns the (possibly modified) response.

    Note: post-LLM guardrails are skipped for streaming responses. Configure guardrails
    that must run on all responses to use the pre-LLM stage, or disable streaming on the endpoint.
    """
    post_llm_guardrails = [g for g in guardrails if g.stage == GuardrailStage.AFTER]
    if not post_llm_guardrails:
        return response

    response_dict = response.model_dump()
    schema = ChatCompletionResponse.model_json_schema()
    for guardrail in post_llm_guardrails:
        response_dict = await guardrail.process_response(
            request_payload,
            response_dict,
            auth_headers=auth_headers,
            usage_tracking=usage_tracking,
            payload_schema=schema,
        )
    return chat.ResponsePayload(**response_dict)


async def run_post_llm_guardrails_passthrough(
    guardrails: list[JudgeGuardrail],
    request_payload: dict[str, Any],
    response: dict[str, Any],
    auth_headers: dict[str, str] | None = None,
    usage_tracking: bool = False,
) -> dict[str, Any]:
    """Run post-LLM guardrails for passthrough endpoints.

    Like ``run_post_llm_guardrails`` but accepts and returns a plain ``dict``
    instead of a ``chat.ResponsePayload``. No ``response_format`` schema constraint
    is applied since passthrough responses are provider-specific formats.

    Note: post-LLM guardrails are skipped for streaming responses. Configure
    guardrails that must run on all responses to use the pre-LLM stage, or
    disable streaming on the endpoint.
    """
    for guardrail in guardrails:
        if guardrail.stage != GuardrailStage.AFTER:
            continue
        response = await guardrail.process_response(
            request_payload, response, auth_headers=auth_headers, usage_tracking=usage_tracking
        )
    return response
