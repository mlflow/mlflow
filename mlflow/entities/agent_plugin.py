from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mlflow.entities.skill import RegistryIcon, SkillStatus, _aliases_to_dict
from mlflow.entities.skill_source import SkillSourceType
from mlflow.exceptions import MlflowException
from mlflow.utils.annotations import experimental
from mlflow.utils.workspace_utils import resolve_entity_workspace_name


@experimental(version="3.19.0")
@dataclass
class AgentPlugin:
    name: str
    organization: str = ""
    description: str | None = None
    # mutable presentation metadata; returned as stored (null when unset)
    icons: list[RegistryIcon] | None = None
    workspace: str | None = None
    status: SkillStatus | None = None  # read-only, derived by producers
    tags: dict[str, str] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)  # read-only (alias -> version string)
    latest_version: str | None = None  # read-only
    source_type: SkillSourceType | None = None  # read-only, derived from latest version
    # read-only, derived from latest version
    asset_counts: dict[str, int] = field(default_factory=lambda: {"skills": 0, "mcp_servers": 0})
    created_by: str | None = None
    last_updated_by: str | None = None
    creation_timestamp: int | None = None
    last_updated_timestamp: int | None = None

    def __post_init__(self):
        self.workspace = resolve_entity_workspace_name(self.workspace)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentPlugin:
        if not isinstance(data, dict):
            raise MlflowException.invalid_parameter_value(
                "Failed to parse AgentPlugin response: expected a dictionary"
            )
        try:
            return cls(
                name=data["name"],
                organization=data.get("organization", ""),
                description=data.get("description"),
                icons=data.get("icons"),
                workspace=data.get("workspace"),
                status=SkillStatus(data["status"]) if data.get("status") else None,
                tags=data.get("tags") or {},
                aliases=_aliases_to_dict(data.get("aliases")),
                latest_version=data.get("latest_version"),
                source_type=(
                    SkillSourceType(data["source_type"]) if data.get("source_type") else None
                ),
                asset_counts=data.get("asset_counts") or {"skills": 0, "mcp_servers": 0},
                created_by=data.get("created_by"),
                last_updated_by=data.get("last_updated_by"),
                creation_timestamp=data.get("creation_timestamp"),
                last_updated_timestamp=data.get("last_updated_timestamp"),
            )
        except KeyError as e:
            raise MlflowException.invalid_parameter_value(
                f"Failed to parse AgentPlugin response: missing required field {e}"
            ) from None
        except (ValueError, TypeError, MlflowException) as e:
            raise MlflowException.invalid_parameter_value(
                f"Failed to parse AgentPlugin response: {e}"
            ) from None
