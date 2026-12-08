from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path, Query, Request
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)
from starlette.convertors import Convertor, register_url_convertor
from starlette.datastructures import UploadFile

from mlflow.entities.agent_plugin import AgentPlugin
from mlflow.entities.agent_plugin_version import AgentPluginVersion
from mlflow.entities.mcp_access_endpoint import MCPAccessEndpoint
from mlflow.entities.mcp_server import MCPRemoteTransportType
from mlflow.entities.skill import SkillStatus
from mlflow.entities.skill_source import GitSource, MlflowSource, OCISource, ZipSource
from mlflow.exceptions import MlflowException
from mlflow.server.agent_plugin_import import import_plugin
from mlflow.server.skill_registry_api import (
    _MAX_MULTIPART_FIELDS,
    _MAX_MULTIPART_FILES,
    _MAX_REGISTRATION_METADATA_SIZE,
    SkillVersionResponse,
    _ensure_tracking_server_enabled,
    _request_with_multipart_size_limit,
    _validate_registration_metadata_size,
)
from mlflow.store.tracking import NOT_SET
from mlflow.utils.semver_utils import parse_semver
from mlflow.utils.validation import (
    _MAX_REGISTRY_ICONS_PER_LIST,
    _validate_agent_plugin_name,
    _validate_icon_mime_type,
    _validate_icon_url,
    _validate_organization_name,
)

_AGENT_PLUGIN_NAME_PATH_REGEX = r"[^@/][^/]*"
_AGENT_PLUGIN_NAME_PATH_PATTERN = rf"^{_AGENT_PLUGIN_NAME_PATH_REGEX}$"


class _AgentPluginNameConvertor(Convertor):
    regex = _AGENT_PLUGIN_NAME_PATH_REGEX

    def convert(self, value: str) -> str:
        return value

    def to_string(self, value: str) -> str:
        return value


register_url_convertor("agent_plugin_name", _AgentPluginNameConvertor())


AgentPluginNamePath = Annotated[str, Path(pattern=_AGENT_PLUGIN_NAME_PATH_PATTERN)]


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


class _BaseAgentPluginIconPayload(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    src: str
    sizes: list[str] | None = None
    mimeType: str | None = None
    theme: str | None = None

    @model_serializer(mode="plain")
    def serialize(self) -> dict[str, Any]:
        icon = dict(self.model_extra or {})
        icon["src"] = self.src
        if self.sizes is not None:
            icon["sizes"] = self.sizes
        if self.mimeType is not None:
            icon["mimeType"] = self.mimeType
        if self.theme is not None:
            icon["theme"] = self.theme
        return icon


class AgentPluginIconRequestPayload(_BaseAgentPluginIconPayload):
    @field_validator("src")
    @classmethod
    def _validate_src(cls, value: str) -> str:
        _validate_icon_url(value)
        return value

    @field_validator("mimeType")
    @classmethod
    def _validate_mime_type(cls, value: str | None) -> str | None:
        _validate_icon_mime_type(value)
        return None if value is None else value.strip().lower()


class AgentPluginIconResponsePayload(_BaseAgentPluginIconPayload):
    """Icon payload used when returning a stored Agent Plugin."""


class CreateAgentPluginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    organization: str = ""
    description: str | None = None
    icons: list[AgentPluginIconRequestPayload] | None = Field(
        default=None, max_length=_MAX_REGISTRY_ICONS_PER_LIST
    )


class UpdateAgentPluginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str | None = None
    icons: list[AgentPluginIconRequestPayload] | None = Field(
        default=None, max_length=_MAX_REGISTRY_ICONS_PER_LIST
    )


class AgentPluginAliasResponse(BaseModel):
    alias: str
    version: str


class AgentPluginResponse(BaseModel):
    name: str
    organization: str = ""
    workspace: str | None = None
    description: str | None = None
    icons: list[AgentPluginIconResponsePayload] | None = None
    status: str | None = None
    latest_version: str | None = None
    source_type: str | None = None
    asset_counts: dict[str, int] = Field(default_factory=lambda: {"skills": 0, "mcp_servers": 0})
    aliases: list[AgentPluginAliasResponse] = Field(default_factory=list)
    tags: dict[str, str] = Field(default_factory=dict)
    created_by: str | None = None
    last_updated_by: str | None = None
    creation_timestamp: int | None = None
    last_updated_timestamp: int | None = None

    @classmethod
    def from_entity(cls, entity: AgentPlugin) -> "AgentPluginResponse":
        source_type = getattr(entity, "source_type", None)
        asset_counts = getattr(entity, "asset_counts", None) or {}
        return cls(
            name=entity.name,
            organization=entity.organization,
            workspace=entity.workspace,
            description=entity.description,
            icons=(
                None
                if entity.icons is None
                else [AgentPluginIconResponsePayload.model_validate(icon) for icon in entity.icons]
            ),
            status=str(entity.status) if entity.status else None,
            latest_version=entity.latest_version,
            source_type=str(source_type) if source_type else None,
            asset_counts={"skills": 0, "mcp_servers": 0, **asset_counts},
            aliases=[
                AgentPluginAliasResponse(alias=alias, version=version)
                for alias, version in entity.aliases.items()
            ],
            tags=entity.tags,
            created_by=entity.created_by,
            last_updated_by=entity.last_updated_by,
            creation_timestamp=entity.creation_timestamp,
            last_updated_timestamp=entity.last_updated_timestamp,
        )


class SearchAgentPluginsResponse(BaseModel):
    agent_plugins: list[AgentPluginResponse]
    next_page_token: str | None = None


class SetAgentPluginTagRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    value: str


class SetAgentPluginAliasRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    alias: str
    version: str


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


class CreateAgentPluginVersionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str | None = None
    plugin_json: dict[str, Any] | None = None
    skills: list[str] | None = None
    mcp_servers: dict[str, MCPAccessEndpointPayload] | None = None
    source_type: str | None = None
    source: str | None = None
    ref: str | None = None
    subpath: str | None = None
    status: str = SkillStatus.ACTIVE.value
    status_reason: str | None = None


class RegisterAgentPluginRequest(CreateAgentPluginVersionRequest):
    name: str | None = None
    organization: str = ""


class UpdateAgentPluginVersionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str | None = None
    status_reason: str | None = None


def _agent_plugin_source_response_fields(
    source: GitSource | OCISource | ZipSource | MlflowSource | str | None,
) -> tuple[str | None, str | None, str | None]:
    if isinstance(source, GitSource):
        return source.url, source.ref, source.subpath
    if isinstance(source, OCISource):
        return source.image, None, source.subpath
    if isinstance(source, ZipSource):
        return source.url, None, source.subpath
    if isinstance(source, MlflowSource):
        return source.artifact_path, None, source.subpath
    return source, None, None


class MemberSkillDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    subpath: str
    description: str | None = None
    digest: str | None = None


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
    """Backward-compatible name for the ID-only import response reference."""

    endpoint_id: str


# Keep the public contract name while preserving the import response schema.
AgentPluginMCPServerResponse = MCPAccessEndpointReference


class AgentPluginVersionResponse(BaseModel):
    name: str
    version: str
    organization: str = ""
    workspace: str | None = None
    plugin_json: dict[str, Any]
    source_type: str | None = None
    source: str | None = None
    ref: str | None = None
    subpath: str | None = None
    status: str = SkillStatus.ACTIVE.value
    status_reason: str | None = None
    skills: list[str] = Field(default_factory=list)
    mcp_servers: dict[str, AgentPluginMCPServerResponse] = Field(default_factory=dict)
    aliases: list[str] = Field(default_factory=list)
    tags: dict[str, str] = Field(default_factory=dict)
    created_by: str | None = None
    last_updated_by: str | None = None
    creation_timestamp: int | None = None
    last_updated_timestamp: int | None = None

    @classmethod
    def from_entity(cls, entity: AgentPluginVersion) -> "AgentPluginVersionResponse":
        source, ref, subpath = _agent_plugin_source_response_fields(entity.source)
        return cls(
            name=entity.name,
            version=entity.version,
            organization=entity.organization,
            workspace=entity.workspace,
            plugin_json=entity.plugin_json,
            source_type=str(entity.source_type) if entity.source_type else None,
            source=source,
            ref=ref,
            subpath=subpath,
            status=str(entity.status),
            status_reason=entity.status_reason,
            skills=entity.skills,
            aliases=entity.aliases,
            tags=entity.tags,
            created_by=entity.created_by,
            last_updated_by=entity.last_updated_by,
            creation_timestamp=entity.creation_timestamp,
            last_updated_timestamp=entity.last_updated_timestamp,
            mcp_servers={
                name: AgentPluginMCPServerResponse(endpoint_id=endpoint.id)
                for name, endpoint in entity.mcp_servers.items()
            },
        )


class SearchAgentPluginVersionsResponse(BaseModel):
    agent_plugin_versions: list[AgentPluginVersionResponse]
    next_page_token: str | None = None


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


def _validate_agent_plugin_path_identity(organization: str, name: str) -> None:
    _validate_organization_name(organization)
    _validate_agent_plugin_name(name)


def _icons_to_entities(
    icons: list[AgentPluginIconRequestPayload] | None,
) -> list[dict[str, Any]] | None:
    if icons is None:
        return None
    return [icon.model_dump(exclude_none=True) for icon in icons]


def _mcp_servers_to_entities(
    mcp_servers: dict[str, MCPAccessEndpointPayload] | None,
) -> dict[str, MCPAccessEndpoint] | None:
    if mcp_servers is None:
        return None
    return {name: endpoint.to_entity() for name, endpoint in mcp_servers.items()}


@agent_plugin_router.post("", response_model=AgentPluginResponse)
def create_agent_plugin(body: CreateAgentPluginRequest, request: Request) -> AgentPluginResponse:
    from mlflow.server.handlers import _get_tracking_store

    _validate_agent_plugin_path_identity(body.organization, body.name)
    plugin = _get_tracking_store().create_agent_plugin(
        name=body.name,
        organization=body.organization,
        description=body.description,
        icons=_icons_to_entities(body.icons),
        created_by=getattr(request.state, "username", None),
    )
    return AgentPluginResponse.from_entity(plugin)


@agent_plugin_router.get("", response_model=SearchAgentPluginsResponse)
def search_agent_plugins(
    filter_string: str | None = Query(None),
    max_results: int = Query(100),
    order_by: list[str] | None = Query(None),
    page_token: str | None = Query(None),
) -> SearchAgentPluginsResponse:
    from mlflow.server.handlers import _get_tracking_store

    results = _get_tracking_store().search_agent_plugins(
        filter_string=filter_string,
        max_results=max_results,
        order_by=order_by,
        page_token=page_token,
    )
    return SearchAgentPluginsResponse(
        agent_plugins=[AgentPluginResponse.from_entity(plugin) for plugin in results],
        next_page_token=results.token,
    )


def _get_agent_plugin(name: str, organization: str = "") -> AgentPluginResponse:
    from mlflow.server.handlers import _get_tracking_store

    _validate_agent_plugin_path_identity(organization, name)
    return AgentPluginResponse.from_entity(
        _get_tracking_store().get_agent_plugin(name=name, organization=organization)
    )


@agent_plugin_router.get("/@{organization}/{name}", response_model=AgentPluginResponse)
def get_organization_agent_plugin(
    organization: str,
    name: AgentPluginNamePath,
) -> AgentPluginResponse:
    return _get_agent_plugin(name=name, organization=organization)


@agent_plugin_router.get("/{name:agent_plugin_name}", response_model=AgentPluginResponse)
def get_agent_plugin(name: AgentPluginNamePath) -> AgentPluginResponse:
    return _get_agent_plugin(name=name)


def _update_agent_plugin(
    name: str,
    body: UpdateAgentPluginRequest,
    request: Request,
    organization: str = "",
) -> AgentPluginResponse:
    from mlflow.server.handlers import _get_tracking_store

    _validate_agent_plugin_path_identity(organization, name)
    description = body.description if "description" in body.model_fields_set else NOT_SET
    icons = _icons_to_entities(body.icons) if "icons" in body.model_fields_set else NOT_SET
    plugin = _get_tracking_store().update_agent_plugin(
        name=name,
        organization=organization,
        description=description,
        icons=icons,
        last_updated_by=getattr(request.state, "username", None),
    )
    return AgentPluginResponse.from_entity(plugin)


@agent_plugin_router.patch("/@{organization}/{name}", response_model=AgentPluginResponse)
def update_organization_agent_plugin(
    organization: str,
    name: AgentPluginNamePath,
    body: UpdateAgentPluginRequest,
    request: Request,
) -> AgentPluginResponse:
    return _update_agent_plugin(
        name=name,
        organization=organization,
        body=body,
        request=request,
    )


@agent_plugin_router.patch("/{name:agent_plugin_name}", response_model=AgentPluginResponse)
def update_agent_plugin(
    name: AgentPluginNamePath,
    body: UpdateAgentPluginRequest,
    request: Request,
) -> AgentPluginResponse:
    return _update_agent_plugin(name=name, body=body, request=request)


def _set_agent_plugin_tag(
    name: str,
    key: str,
    value: str,
    organization: str = "",
) -> dict[str, Any]:
    from mlflow.server.handlers import _get_tracking_store

    _validate_agent_plugin_path_identity(organization, name)
    _get_tracking_store().set_agent_plugin_tag(
        name=name,
        key=key,
        value=value,
        organization=organization,
    )
    return {}


def _delete_agent_plugin_tag(
    name: str,
    key: str,
    organization: str = "",
) -> dict[str, Any]:
    from mlflow.server.handlers import _get_tracking_store

    _validate_agent_plugin_path_identity(organization, name)
    _get_tracking_store().delete_agent_plugin_tag(
        name=name,
        key=key,
        organization=organization,
    )
    return {}


def _set_agent_plugin_version_tag(
    name: str,
    version: str,
    key: str,
    value: str,
    organization: str = "",
) -> dict[str, Any]:
    from mlflow.server.handlers import _get_tracking_store

    _validate_agent_plugin_path_identity(organization, name)
    parse_semver(version, param_name="agent plugin version")
    _get_tracking_store().set_agent_plugin_version_tag(
        name=name,
        version=version,
        key=key,
        value=value,
        organization=organization,
    )
    return {}


def _delete_agent_plugin_version_tag(
    name: str,
    version: str,
    key: str,
    organization: str = "",
) -> dict[str, Any]:
    from mlflow.server.handlers import _get_tracking_store

    _validate_agent_plugin_path_identity(organization, name)
    parse_semver(version, param_name="agent plugin version")
    _get_tracking_store().delete_agent_plugin_version_tag(
        name=name,
        version=version,
        key=key,
        organization=organization,
    )
    return {}


def _set_agent_plugin_alias(
    name: str,
    alias: str,
    version: str,
    organization: str = "",
) -> dict[str, Any]:
    from mlflow.server.handlers import _get_tracking_store

    _validate_agent_plugin_path_identity(organization, name)
    parse_semver(version, param_name="agent plugin version")
    _get_tracking_store().set_agent_plugin_alias(
        name=name,
        alias=alias,
        version=version,
        organization=organization,
    )
    return {}


def _get_agent_plugin_version_by_alias(
    name: str,
    alias: str,
    organization: str = "",
) -> AgentPluginVersionResponse:
    from mlflow.server.handlers import _get_tracking_store

    _validate_agent_plugin_path_identity(organization, name)
    return AgentPluginVersionResponse.from_entity(
        _get_tracking_store().get_agent_plugin_version_by_alias(
            name=name,
            alias=alias,
            organization=organization,
        )
    )


def _delete_agent_plugin_alias(
    name: str,
    alias: str,
    organization: str = "",
) -> dict[str, Any]:
    from mlflow.server.handlers import _get_tracking_store

    _validate_agent_plugin_path_identity(organization, name)
    _get_tracking_store().delete_agent_plugin_alias(
        name=name,
        alias=alias,
        organization=organization,
    )
    return {}


def _delete_agent_plugin_version(
    name: str,
    version: str,
    request: Request,
    status_reason: str | None = None,
    organization: str = "",
) -> dict[str, Any]:
    from mlflow.server.handlers import _get_tracking_store

    _validate_agent_plugin_path_identity(organization, name)
    parse_semver(version, param_name="agent plugin version")
    _get_tracking_store().delete_agent_plugin_version(
        name=name,
        version=version,
        organization=organization,
        status_reason=status_reason,
        last_updated_by=getattr(request.state, "username", None),
    )
    return {}


def _delete_agent_plugin(
    name: str,
    cascade: bool = False,
    organization: str = "",
) -> dict[str, Any]:
    from mlflow.server.skill_registry.deletion import delete_agent_plugin

    _validate_agent_plugin_path_identity(organization, name)
    delete_agent_plugin(
        name=name,
        organization=organization,
        cascade=cascade,
    )
    return {}


@agent_plugin_router.post("/@{organization}/{name}/tags")
def set_organization_agent_plugin_tag(
    organization: str,
    name: AgentPluginNamePath,
    body: SetAgentPluginTagRequest,
) -> dict[str, Any]:
    return _set_agent_plugin_tag(
        name=name,
        organization=organization,
        key=body.key,
        value=body.value,
    )


@agent_plugin_router.delete("/@{organization}/{name}/tags/{key:path}")
def delete_organization_agent_plugin_tag(
    organization: str,
    name: AgentPluginNamePath,
    key: str,
) -> dict[str, Any]:
    return _delete_agent_plugin_tag(name=name, organization=organization, key=key)


@agent_plugin_router.post("/@{organization}/{name}/versions/{version}/tags")
def set_organization_agent_plugin_version_tag(
    organization: str,
    name: AgentPluginNamePath,
    version: str,
    body: SetAgentPluginTagRequest,
) -> dict[str, Any]:
    return _set_agent_plugin_version_tag(
        name=name,
        organization=organization,
        version=version,
        key=body.key,
        value=body.value,
    )


@agent_plugin_router.delete("/@{organization}/{name}/versions/{version}/tags/{key:path}")
def delete_organization_agent_plugin_version_tag(
    organization: str,
    name: AgentPluginNamePath,
    version: str,
    key: str,
) -> dict[str, Any]:
    return _delete_agent_plugin_version_tag(
        name=name,
        organization=organization,
        version=version,
        key=key,
    )


@agent_plugin_router.post("/{name:agent_plugin_name}/tags")
def set_agent_plugin_tag(
    name: AgentPluginNamePath, body: SetAgentPluginTagRequest
) -> dict[str, Any]:
    return _set_agent_plugin_tag(name=name, key=body.key, value=body.value)


@agent_plugin_router.delete("/{name:agent_plugin_name}/tags/{key:path}")
def delete_agent_plugin_tag(name: AgentPluginNamePath, key: str) -> dict[str, Any]:
    return _delete_agent_plugin_tag(name=name, key=key)


@agent_plugin_router.post("/{name:agent_plugin_name}/versions/{version}/tags")
def set_agent_plugin_version_tag(
    name: AgentPluginNamePath,
    version: str,
    body: SetAgentPluginTagRequest,
) -> dict[str, Any]:
    return _set_agent_plugin_version_tag(
        name=name,
        version=version,
        key=body.key,
        value=body.value,
    )


@agent_plugin_router.delete("/{name:agent_plugin_name}/versions/{version}/tags/{key:path}")
def delete_agent_plugin_version_tag(
    name: AgentPluginNamePath,
    version: str,
    key: str,
) -> dict[str, Any]:
    return _delete_agent_plugin_version_tag(name=name, version=version, key=key)


@agent_plugin_router.post("/{name:agent_plugin_name}/aliases")
def set_agent_plugin_alias(
    name: AgentPluginNamePath,
    body: SetAgentPluginAliasRequest,
) -> dict[str, Any]:
    return _set_agent_plugin_alias(name=name, alias=body.alias, version=body.version)


@agent_plugin_router.post("/@{organization}/{name}/aliases")
def set_organization_agent_plugin_alias(
    organization: str,
    name: AgentPluginNamePath,
    body: SetAgentPluginAliasRequest,
) -> dict[str, Any]:
    return _set_agent_plugin_alias(
        name=name,
        organization=organization,
        alias=body.alias,
        version=body.version,
    )


@agent_plugin_router.get(
    "/{name:agent_plugin_name}/aliases/{alias}", response_model=AgentPluginVersionResponse
)
def get_agent_plugin_version_by_alias(
    name: AgentPluginNamePath,
    alias: str,
) -> AgentPluginVersionResponse:
    return _get_agent_plugin_version_by_alias(name=name, alias=alias)


@agent_plugin_router.get(
    "/@{organization}/{name}/aliases/{alias}", response_model=AgentPluginVersionResponse
)
def get_organization_agent_plugin_version_by_alias(
    organization: str,
    name: AgentPluginNamePath,
    alias: str,
) -> AgentPluginVersionResponse:
    return _get_agent_plugin_version_by_alias(
        name=name,
        organization=organization,
        alias=alias,
    )


@agent_plugin_router.delete("/{name:agent_plugin_name}/aliases/{alias}")
def delete_agent_plugin_alias(name: AgentPluginNamePath, alias: str) -> dict[str, Any]:
    return _delete_agent_plugin_alias(name=name, alias=alias)


@agent_plugin_router.delete("/@{organization}/{name}/aliases/{alias}")
def delete_organization_agent_plugin_alias(
    organization: str,
    name: AgentPluginNamePath,
    alias: str,
) -> dict[str, Any]:
    return _delete_agent_plugin_alias(name=name, organization=organization, alias=alias)


@agent_plugin_router.delete("/{name:agent_plugin_name}/versions/{version}")
def delete_agent_plugin_version(
    name: AgentPluginNamePath,
    version: str,
    request: Request,
    status_reason: str | None = Query(None),
) -> dict[str, Any]:
    return _delete_agent_plugin_version(
        name=name,
        version=version,
        request=request,
        status_reason=status_reason,
    )


@agent_plugin_router.delete("/@{organization}/{name}/versions/{version}")
def delete_organization_agent_plugin_version(
    organization: str,
    name: AgentPluginNamePath,
    version: str,
    request: Request,
    status_reason: str | None = Query(None),
) -> dict[str, Any]:
    return _delete_agent_plugin_version(
        name=name,
        organization=organization,
        version=version,
        request=request,
        status_reason=status_reason,
    )


@agent_plugin_router.delete("/{name:agent_plugin_name}")
def delete_agent_plugin(
    name: AgentPluginNamePath,
    cascade: bool = Query(False),
) -> dict[str, Any]:
    return _delete_agent_plugin(name=name, cascade=cascade)


@agent_plugin_router.delete("/@{organization}/{name}")
def delete_organization_agent_plugin(
    organization: str,
    name: AgentPluginNamePath,
    cascade: bool = Query(False),
) -> dict[str, Any]:
    return _delete_agent_plugin(
        name=name,
        organization=organization,
        cascade=cascade,
    )


def _create_agent_plugin_version(
    name: str,
    body: CreateAgentPluginVersionRequest,
    request: Request,
    organization: str = "",
) -> AgentPluginVersionResponse:
    from mlflow.server.handlers import _get_tracking_store

    _validate_agent_plugin_path_identity(organization, name)
    version = _get_tracking_store().create_agent_plugin_version(
        name=name,
        organization=organization,
        version=body.version,
        plugin_json=body.plugin_json,
        skills=body.skills,
        mcp_servers=_mcp_servers_to_entities(body.mcp_servers),
        source_type=body.source_type,
        source=body.source,
        ref=body.ref,
        subpath=body.subpath,
        status=body.status,
        status_reason=body.status_reason,
        created_by=getattr(request.state, "username", None),
    )
    return AgentPluginVersionResponse.from_entity(version)


@agent_plugin_router.post(
    "/@{organization}/{name}/versions", response_model=AgentPluginVersionResponse
)
def create_organization_agent_plugin_version(
    organization: str,
    name: AgentPluginNamePath,
    body: CreateAgentPluginVersionRequest,
    request: Request,
) -> AgentPluginVersionResponse:
    return _create_agent_plugin_version(
        name=name,
        organization=organization,
        body=body,
        request=request,
    )


@agent_plugin_router.post(
    "/{name:agent_plugin_name}/versions", response_model=AgentPluginVersionResponse
)
def create_agent_plugin_version(
    name: AgentPluginNamePath,
    body: CreateAgentPluginVersionRequest,
    request: Request,
) -> AgentPluginVersionResponse:
    return _create_agent_plugin_version(name=name, body=body, request=request)


def _get_agent_plugin_version(
    name: str, version: str, organization: str = ""
) -> AgentPluginVersionResponse:
    from mlflow.server.handlers import _get_tracking_store

    _validate_agent_plugin_path_identity(organization, name)
    parse_semver(version, param_name="agent plugin version")
    return AgentPluginVersionResponse.from_entity(
        _get_tracking_store().get_agent_plugin_version(
            name=name,
            version=version,
            organization=organization,
        )
    )


@agent_plugin_router.get(
    "/@{organization}/{name}/versions/{version}", response_model=AgentPluginVersionResponse
)
def get_organization_agent_plugin_version(
    organization: str,
    name: AgentPluginNamePath,
    version: str,
) -> AgentPluginVersionResponse:
    return _get_agent_plugin_version(name=name, version=version, organization=organization)


@agent_plugin_router.get(
    "/{name:agent_plugin_name}/versions/{version}", response_model=AgentPluginVersionResponse
)
def get_agent_plugin_version(name: AgentPluginNamePath, version: str) -> AgentPluginVersionResponse:
    return _get_agent_plugin_version(name=name, version=version)


def _search_agent_plugin_versions(
    name: str,
    organization: str = "",
    filter_string: str | None = None,
    max_results: int = 100,
    order_by: list[str] | None = None,
    page_token: str | None = None,
) -> SearchAgentPluginVersionsResponse:
    from mlflow.server.handlers import _get_tracking_store

    _validate_agent_plugin_path_identity(organization, name)
    results = _get_tracking_store().search_agent_plugin_versions(
        name=name,
        organization=organization,
        filter_string=filter_string,
        max_results=max_results,
        order_by=order_by,
        page_token=page_token,
    )
    return SearchAgentPluginVersionsResponse(
        agent_plugin_versions=[
            AgentPluginVersionResponse.from_entity(version) for version in results
        ],
        next_page_token=results.token,
    )


@agent_plugin_router.get(
    "/@{organization}/{name}/versions", response_model=SearchAgentPluginVersionsResponse
)
def search_organization_agent_plugin_versions(
    organization: str,
    name: AgentPluginNamePath,
    filter_string: str | None = Query(None),
    max_results: int = Query(100),
    order_by: list[str] | None = Query(None),
    page_token: str | None = Query(None),
) -> SearchAgentPluginVersionsResponse:
    return _search_agent_plugin_versions(
        name=name,
        organization=organization,
        filter_string=filter_string,
        max_results=max_results,
        order_by=order_by,
        page_token=page_token,
    )


@agent_plugin_router.get(
    "/{name:agent_plugin_name}/versions", response_model=SearchAgentPluginVersionsResponse
)
def search_agent_plugin_versions(
    name: AgentPluginNamePath,
    filter_string: str | None = Query(None),
    max_results: int = Query(100),
    order_by: list[str] | None = Query(None),
    page_token: str | None = Query(None),
) -> SearchAgentPluginVersionsResponse:
    return _search_agent_plugin_versions(
        name=name,
        filter_string=filter_string,
        max_results=max_results,
        order_by=order_by,
        page_token=page_token,
    )


def _update_agent_plugin_version(
    name: str,
    version: str,
    body: UpdateAgentPluginVersionRequest,
    request: Request,
    organization: str = "",
) -> AgentPluginVersionResponse:
    from mlflow.server.handlers import _get_tracking_store

    _validate_agent_plugin_path_identity(organization, name)
    parse_semver(version, param_name="agent plugin version")
    status = body.status if "status" in body.model_fields_set else NOT_SET
    status_reason = body.status_reason if "status_reason" in body.model_fields_set else NOT_SET
    updated = _get_tracking_store().update_agent_plugin_version(
        name=name,
        version=version,
        organization=organization,
        status=status,
        status_reason=status_reason,
        last_updated_by=getattr(request.state, "username", None),
    )
    return AgentPluginVersionResponse.from_entity(updated)


@agent_plugin_router.patch(
    "/@{organization}/{name}/versions/{version}", response_model=AgentPluginVersionResponse
)
def update_organization_agent_plugin_version(
    organization: str,
    name: AgentPluginNamePath,
    version: str,
    body: UpdateAgentPluginVersionRequest,
    request: Request,
) -> AgentPluginVersionResponse:
    return _update_agent_plugin_version(
        name=name,
        version=version,
        organization=organization,
        body=body,
        request=request,
    )


@agent_plugin_router.patch(
    "/{name:agent_plugin_name}/versions/{version}", response_model=AgentPluginVersionResponse
)
def update_agent_plugin_version(
    name: AgentPluginNamePath,
    version: str,
    body: UpdateAgentPluginVersionRequest,
    request: Request,
) -> AgentPluginVersionResponse:
    return _update_agent_plugin_version(
        name=name,
        version=version,
        body=body,
        request=request,
    )


def _register_agent_plugin(
    body: RegisterAgentPluginRequest, request: Request
) -> AgentPluginVersionResponse:
    from mlflow.server.handlers import _get_tracking_store

    name = body.name if body.name is not None else (body.plugin_json or {}).get("name")
    if not isinstance(name, str):
        raise MlflowException.invalid_parameter_value(
            "A plugin name is required either in the request or plugin_json."
        )
    version = _get_tracking_store().register_agent_plugin(
        name=name,
        organization=body.organization,
        version=body.version,
        plugin_json=body.plugin_json,
        skills=body.skills,
        mcp_servers=_mcp_servers_to_entities(body.mcp_servers),
        source_type=body.source_type,
        source=body.source,
        ref=body.ref,
        subpath=body.subpath,
        status=body.status,
        status_reason=body.status_reason,
        created_by=getattr(request.state, "username", None),
    )
    return AgentPluginVersionResponse.from_entity(version)


@agent_plugin_router.post("/register", response_model=AgentPluginVersionResponse)
def register_agent_plugin(
    body: RegisterAgentPluginRequest, request: Request
) -> AgentPluginVersionResponse:
    return _register_agent_plugin(body=body, request=request)
