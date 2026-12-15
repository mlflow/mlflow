from dataclasses import dataclass

from mlflow.demo.base import BaseDemoGenerator, DemoFeature, DemoResult
from mlflow.entities.mcp_server import MCPServer, MCPStatus, MCPTool
from mlflow.tracking.client import MlflowClient

DEMO_MCP_SERVER_NAME = "org.mlflow.demo/support-knowledge-base"

_SEARCH_ARTICLES = MCPTool(
    name="search_support_articles",
    description="Find support articles that match a customer question.",
    input_schema={
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    },
    annotations={"readOnlyHint": True},
)
_GET_ARTICLE = MCPTool(
    name="get_support_article",
    description="Read a support article by ID.",
    input_schema={
        "type": "object",
        "properties": {"article_id": {"type": "string"}},
        "required": ["article_id"],
    },
    annotations={"readOnlyHint": True},
)


@dataclass(frozen=True)
class _DemoVersion:
    number: str
    status: MCPStatus
    tools: tuple[MCPTool, ...]
    alias: str | None = None


@dataclass(frozen=True)
class _DemoServer:
    name: str
    description: str
    versions: tuple[_DemoVersion, ...]
    preview_description: str | None = None

    def matches_description(self, description: str | None) -> bool:
        return description is not None and description in (
            self.description,
            self.preview_description,
        )


DEMO_MCP_SERVERS = (
    _DemoServer(
        name=DEMO_MCP_SERVER_NAME,
        description="Demo MCP server with a sample customer support knowledge base tool.",
        versions=(
            _DemoVersion("1.0.0", MCPStatus.DEPRECATED, (_SEARCH_ARTICLES,)),
            _DemoVersion(
                "1.1.0",
                MCPStatus.ACTIVE,
                (_SEARCH_ARTICLES, _GET_ARTICLE),
                alias="stable",
            ),
            _DemoVersion(
                "1.2.0",
                MCPStatus.DRAFT,
                (
                    _SEARCH_ARTICLES,
                    _GET_ARTICLE,
                    MCPTool(
                        name="list_support_categories",
                        description="List the categories used to organize support articles.",
                        input_schema={"type": "object", "properties": {}},
                        annotations={"readOnlyHint": True},
                    ),
                ),
            ),
        ),
    ),
    _DemoServer(
        name="org.mlflow.demo/appointment-booking",
        description="Demo MCP server for booking customer support appointments.",
        preview_description="Draft MCP server for booking customer support appointments.",
        versions=(
            _DemoVersion(
                "0.1.0",
                MCPStatus.ACTIVE,
                (
                    MCPTool(
                        name="book_appointment",
                        description="Reserve a support appointment for an available time slot.",
                        input_schema={
                            "type": "object",
                            "properties": {"slot_id": {"type": "string"}},
                            "required": ["slot_id"],
                        },
                        annotations={"readOnlyHint": False},
                    ),
                ),
            ),
        ),
    ),
)


class MCPServersDemoGenerator(BaseDemoGenerator):
    name = DemoFeature.MCP_SERVERS
    version = 1

    def generate(self) -> DemoResult:
        client = MlflowClient()
        existing = self._get_servers(client)
        entity_ids = []
        for demo in DEMO_MCP_SERVERS:
            server = existing.get(demo.name)
            if server is None:
                server = client.create_mcp_server(demo.name, description=demo.description)
            if server.description != demo.description:
                continue
            if server.latest_version is None:
                for version in demo.versions:
                    self._create_version(client, demo, version)
            entity_ids.append(demo.name)

        return DemoResult(self.name, entity_ids, "#/mcp-registry")

    @staticmethod
    def _create_version(client: MlflowClient, demo: _DemoServer, version: _DemoVersion) -> None:
        client.create_mcp_server_version(
            server_json={
                "name": demo.name,
                "version": version.number,
                "description": demo.description,
            },
            status=MCPStatus.ACTIVE if version.status == MCPStatus.DEPRECATED else version.status,
            tools=list(version.tools),
        )
        if version.status == MCPStatus.DEPRECATED:
            client.update_mcp_server_version(demo.name, version.number, status=version.status)
        if version.alias:
            client.set_mcp_server_alias(demo.name, version.alias, version.number)
        if version.status == MCPStatus.ACTIVE:
            client.create_mcp_access_endpoint(
                server_name=demo.name,
                url=f"https://mcp.example.com/{demo.name.split('/')[-1]}",
                server_version=version.number,
            )

    @staticmethod
    def _get_servers(client: MlflowClient) -> dict[str, MCPServer]:
        names = ", ".join(f"'{demo.name}'" for demo in DEMO_MCP_SERVERS)
        return {
            server.name: server
            for server in client.search_mcp_servers(filter_string=f"name IN ({names})")
        }

    def _data_exists(self) -> bool:
        return bool(self._get_servers(MlflowClient()))

    def delete_demo(self) -> None:
        client = MlflowClient()
        demos = {demo.name: demo for demo in DEMO_MCP_SERVERS}
        for server in self._get_servers(client).values():
            demo = demos[server.name]
            if not demo.matches_description(server.description):
                continue
            for version in client.search_mcp_server_versions(server.name):
                if version.status == MCPStatus.ACTIVE:
                    client.update_mcp_server_version(
                        server.name, version.version, status=MCPStatus.DRAFT
                    )
            client.delete_mcp_server(server.name)
