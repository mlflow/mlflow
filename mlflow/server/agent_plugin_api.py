from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.datastructures import UploadFile

from mlflow.entities.mcp_access_endpoint import MCPAccessEndpoint
from mlflow.entities.mcp_server import MCPRemoteTransportType
from mlflow.exceptions import MlflowException
from mlflow.server.agent_plugin_import import import_plugin
from mlflow.server.skill_registry_api import (
    _MAX_MULTIPART_FIELDS,
    _MAX_MULTIPART_FILES,
    _MAX_REGISTRATION_METADATA_SIZE,
    SkillVersionResponse,
    _ensure_tracking_server_enabled,
    _request_with_multipart_size_limit,
    _skill_source_response_fields,
    _validate_registration_metadata_size,
)


def get_agent_plugin_api_route_prefixes() -> tuple[str, ...]:
    from mlflow.server.handlers import _add_static_prefix

    return tuple(
        _add_static_prefix(f"/{prefix}/3.0/mlflow/agent-plugins") for prefix in ("ajax-api", "api")
    )


def is_agent_plugin_api_path(path: str) -> bool:
    return any(
        path == prefix or path.startswith(f"{prefix}/")
        for prefix in get_agent_plugin_api_route_prefixes()
    )


class MemberSkillDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    subpath: str
    description: str | None = None
    digest: str | None = None


class MCPAccessEndpointPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    endpoint_id: str | None = None
    server_name: str | None = None
    server_version: str | None = None
    server_alias: str | None = None
    url: str | None = None
    transport_type: MCPRemoteTransportType | None = None
    client_config: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_form(self):
        if self.endpoint_id is not None:
            if not self.endpoint_id or self.model_fields_set != {"endpoint_id"}:
                raise ValueError(
                    "An existing endpoint reference must contain only a nonempty endpoint_id."
                )
        elif self.client_config is None and self.url is None:
            raise ValueError("A new endpoint requires client_config or a remote URL.")
        return self

    def to_entity(self) -> MCPAccessEndpoint:
        return MCPAccessEndpoint(id=self.endpoint_id, **self.model_dump(exclude={"endpoint_id"}))


class ImportRegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plugin_json: dict[str, Any]
    version: str | None = None
    organization: str = ""
    member_skills: list[MemberSkillDefinition] = Field(default_factory=list)
    mcp_servers: dict[str, MCPAccessEndpointPayload] = Field(default_factory=dict)
    source_type: str | None = None
    source: str | None = None
    ref: str | None = None
    subpath: str | None = None
    status: str = "active"
    status_reason: str | None = None


class MCPAccessEndpointReference(BaseModel):
    endpoint_id: str


class AgentPluginVersionResponse(BaseModel):
    name: str
    version: str
    organization: str = ""
    workspace: str | None = None
    plugin_json: dict[str, Any]
    source_type: str
    source: str | None = None
    ref: str | None = None
    subpath: str | None = None
    status: str
    status_reason: str | None = None
    skills: list[str] = Field(default_factory=list)
    mcp_servers: dict[str, MCPAccessEndpointReference] = Field(default_factory=dict)
    aliases: list[str] = Field(default_factory=list)
    tags: dict[str, str] = Field(default_factory=dict)
    created_by: str | None = None
    last_updated_by: str | None = None
    creation_timestamp: int | None = None
    last_updated_timestamp: int | None = None

    @classmethod
    def from_entity(cls, entity):
        source, ref, subpath = _skill_source_response_fields(entity.source)
        return cls(
            **{
                key: getattr(entity, key)
                for key in (
                    "name",
                    "version",
                    "organization",
                    "workspace",
                    "plugin_json",
                    "status_reason",
                    "skills",
                    "aliases",
                    "tags",
                    "created_by",
                    "last_updated_by",
                    "creation_timestamp",
                    "last_updated_timestamp",
                )
            },
            source_type=str(entity.source_type),
            source=source,
            ref=ref,
            subpath=subpath,
            status=str(entity.status),
            mcp_servers={
                key: MCPAccessEndpointReference(endpoint_id=value.id)
                for key, value in entity.mcp_servers.items()
            },
        )


class ImportedSkillVersionResponse(SkillVersionResponse):
    status_reason: str | None = None

    @classmethod
    def from_entity(cls, entity):
        return (
            super().from_entity(entity).model_copy(update={"status_reason": entity.status_reason})
        )


class ImportRegisterResponse(BaseModel):
    plugin_version: AgentPluginVersionResponse
    member_skill_versions: list[ImportedSkillVersionResponse] = Field(default_factory=list)


def _metadata(value: bytes | str) -> ImportRegisterRequest:
    _validate_registration_metadata_size(value)
    try:
        return ImportRegisterRequest.model_validate_json(value)
    except ValueError:
        # Pydantic errors include submitted values, which may contain endpoint credentials.
        raise MlflowException.invalid_parameter_value("Invalid plugin import metadata.") from None


@asynccontextmanager
async def _parse_import_request(request):
    content_type = request.headers.get("content-type", "").split(";", 1)[0].lower()
    if content_type == "application/json":
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            _validate_registration_metadata_size(bytes(body))
        yield _metadata(bytes(body)), None
        return
    if content_type != "multipart/form-data":
        raise MlflowException.invalid_parameter_value(
            "Plugin import requires an application/json or multipart/form-data request."
        )
    request = _request_with_multipart_size_limit(request)
    async with request.form(
        max_files=_MAX_MULTIPART_FILES, max_fields=_MAX_MULTIPART_FIELDS
    ) as form:
        if len(form.multi_items()) != 2 or set(form) != {"metadata", "content"}:
            raise MlflowException.invalid_parameter_value(
                "Multipart import requires exactly one metadata part and one content file."
            )
        metadata = form["metadata"]
        content = form["content"]
        if not isinstance(content, UploadFile):
            raise MlflowException.invalid_parameter_value("Import content must be a file part.")
        if isinstance(metadata, UploadFile):
            metadata = await metadata.read(_MAX_REGISTRATION_METADATA_SIZE + 1)
        yield _metadata(metadata), content.file


def _import_openapi_extra():
    schema = ImportRegisterRequest.model_json_schema()
    definitions = schema.pop("$defs", {})

    def inline(value):
        if isinstance(value, dict):
            if "$ref" in value:
                return inline(definitions[value["$ref"].rsplit("/", 1)[1]])
            return {key: inline(item) for key, item in value.items()}
        if isinstance(value, list):
            return [inline(item) for item in value]
        return value

    return {
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {"schema": inline(schema)},
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["metadata", "content"],
                        "properties": {
                            "metadata": {
                                "type": "string",
                                "description": "ImportRegisterRequest JSON",
                            },
                            "content": {"type": "string", "format": "binary"},
                        },
                    }
                },
            },
        }
    }


agent_plugin_router = APIRouter(
    tags=["Agent Plugin Registry"], dependencies=[Depends(_ensure_tracking_server_enabled)]
)


@agent_plugin_router.post(
    "/import", response_model=ImportRegisterResponse, openapi_extra=_import_openapi_extra()
)
async def import_agent_plugin(request: Request) -> ImportRegisterResponse:
    from mlflow.server.handlers import _get_tracking_store

    async with _parse_import_request(request) as (metadata, content):
        plugin, skills = await asyncio.to_thread(
            import_plugin,
            _get_tracking_store(),
            metadata,
            content=content,
            created_by=getattr(request.state, "username", None),
        )
    return ImportRegisterResponse(
        plugin_version=AgentPluginVersionResponse.from_entity(plugin),
        member_skill_versions=[ImportedSkillVersionResponse.from_entity(skill) for skill in skills],
    )
