import os
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from mlflow.demo.base import BaseDemoGenerator, DemoFeature, DemoResult
from mlflow.entities.skill import Skill
from mlflow.entities.skill_source import GitSource
from mlflow.entities.skill_version import SkillVersion
from mlflow.genai.skill_content.archive import package_skill_tree
from mlflow.tracking.client import MlflowClient
from mlflow.utils.credentials import get_default_host_creds
from mlflow.utils.server_info import SERVER_INFO_ARTIFACT_SERVING_ENABLED, fetch_server_info
from mlflow.utils.uri import is_http_uri

DEMO_SKILL_ORGANIZATION = "mlflow-demo"
DEMO_SKILL_NAME = "claude-code-tracing-status"
DEMO_SETUP_SKILL_NAME = "claude-code-tracing-setup"
_CLAUDE_CODE_REF = "6abe3cd42c08cc5ba8d87319cfdd210c53296dc9"
_CLAUDE_CODE_SKILLS = "libs/typescript/integrations/claude-code/skills"
_BUNDLED_SETUP_SKILL = Path(__file__).resolve().parents[1] / "resources" / "skills" / "setup"


@dataclass(frozen=True)
class _DemoVersion:
    ref: str
    digest: str
    status: Literal["active", "draft"] = "active"
    alias: str | None = None


@dataclass(frozen=True)
class _DemoSkill:
    name: str
    organization: str
    description: str
    subpath: str
    versions: tuple[_DemoVersion, ...]
    local_content: Path | None = None

    @property
    def identity(self) -> str:
        return f"@{self.organization}/{self.name}" if self.organization else self.name


DEMO_SKILLS = (
    _DemoSkill(
        name=DEMO_SKILL_NAME,
        organization=DEMO_SKILL_ORGANIZATION,
        description="Demo skill that reports the MLflow tracing configuration for Claude Code.",
        subpath=f"{_CLAUDE_CODE_SKILLS}/status",
        versions=(
            _DemoVersion(
                ref=_CLAUDE_CODE_REF,
                digest="d46fe9859c7d13ff9542dc0f014a7a8da9a67f8cbfcb7fdf29af32f1233c9ba1",
            ),
        ),
    ),
    _DemoSkill(
        name=DEMO_SETUP_SKILL_NAME,
        organization="",
        description="Set up MLflow tracing for Claude Code. Preview the setup steps in SKILL.md.",
        subpath=f"{_CLAUDE_CODE_SKILLS}/setup",
        versions=(
            _DemoVersion(
                ref=_CLAUDE_CODE_REF,
                digest="afdf5d30f0c201505afd3bf60aca90a4c5b786c9be8a4b622d22595b50e73b1e",
            ),
        ),
        local_content=_BUNDLED_SETUP_SKILL,
    ),
    _DemoSkill(
        name="python-style",
        organization=DEMO_SKILL_ORGANIZATION,
        description="Apply the MLflow project's Python coding and testing conventions.",
        subpath=".claude/skills/python-style",
        versions=(
            _DemoVersion(
                ref="3fcdea5611a52d512873b1fd971cea35ca16a8ea",
                digest="de98c3051b5ef9c2ebd7b0a9cb616889637cc4e654b906398b7f1f34c6daa550",
                alias="stable",
            ),
            _DemoVersion(
                ref="4ce81c441a6d980c86f45ec66209b0d3b6b205c7",
                digest="02828c77ba44114120a8c481e3eb3e6d7687e77a0a6cb9c9053fb10017d51bfd",
                status="draft",
            ),
        ),
    ),
)


class SkillsDemoGenerator(BaseDemoGenerator):
    name = DemoFeature.SKILLS
    version = 1

    def generate(self) -> DemoResult:
        client = MlflowClient()
        existing = self._get_skills(client)
        entity_ids = []
        for demo in DEMO_SKILLS:
            skill = existing.get((demo.organization, demo.name))
            if skill is None:
                skill = client.create_skill(
                    name=demo.name, organization=demo.organization, description=demo.description
                )
            if skill.description != demo.description:
                continue
            if skill.latest_version is None:
                for spec in demo.versions:
                    version = self._create_version(client, demo, spec)
                    if spec.alias:
                        client.set_skill_alias(
                            name=demo.name,
                            organization=demo.organization,
                            alias=spec.alias,
                            version=version.version,
                        )
            entity_ids.append(demo.identity)

        return DemoResult(self.name, entity_ids, "#/skills")

    @staticmethod
    def _create_version(client: MlflowClient, demo: _DemoSkill, spec: _DemoVersion) -> SkillVersion:
        in_server = _is_server_request()
        if demo.local_content is not None and _can_upload_skill(client.tracking_uri, in_server):
            with TemporaryDirectory() as tmp:
                archive = package_skill_tree(demo.local_content, Path(tmp) / "skill.tar.gz")
                if in_server:
                    # The server-side demo uses the tracking backend directly.
                    from mlflow.server.skill_registry import (
                        SkillVersionRegistration,
                        register_skill_version,
                    )

                    with archive.open("rb") as content:
                        return register_skill_version(
                            SkillVersionRegistration(
                                name=demo.name,
                                organization=demo.organization,
                                digest=spec.digest,
                                status=spec.status,
                            ),
                            content=content,
                            multipart=True,
                            expected_parent_exists=True,
                        )
                return client.create_skill_version(
                    name=demo.name,
                    organization=demo.organization,
                    source=str(archive),
                    digest=spec.digest,
                    status=spec.status,
                )

        return client.create_skill_version(
            name=demo.name,
            organization=demo.organization,
            source=GitSource(
                url="https://github.com/mlflow/mlflow.git",
                ref=spec.ref,
                subpath=demo.subpath,
            ),
            digest=spec.digest,
            status=spec.status,
        )

    @staticmethod
    def _get_skills(client: MlflowClient) -> dict[tuple[str, str], Skill]:
        identities = [demo.identity for demo in DEMO_SKILLS]
        return {
            (skill.organization, skill.name): skill
            for skill in client.search_skills(include_skill_identities=identities)
        }

    def _data_exists(self) -> bool:
        return bool(self._get_skills(MlflowClient()))

    def delete_demo(self) -> None:
        client = MlflowClient()
        if _is_server_request():
            from mlflow.server.skill_registry.deletion import delete_skill
        else:
            delete_skill = client.delete_skill
        descriptions = {(demo.organization, demo.name): demo.description for demo in DEMO_SKILLS}
        for (organization, name), skill in self._get_skills(client).items():
            if skill.description == descriptions[organization, name]:
                delete_skill(name=name, organization=organization)


def _is_server_request() -> bool:
    # Keep the existing-server CLI usable without importing the Flask application.
    is_serving_request = getattr(sys.modules.get("mlflow.server"), "_is_serving_request", None)
    return is_serving_request is not None and is_serving_request()


def _can_upload_skill(tracking_uri: str, in_server: bool) -> bool:
    if in_server:
        from mlflow.server.constants import ARTIFACTS_DESTINATION_ENV_VAR
        from mlflow.server.skill_registry.artifacts import is_serving_artifacts

        return is_serving_artifacts() and bool(os.environ.get(ARTIFACTS_DESTINATION_ENV_VAR))
    if not is_http_uri(tracking_uri):
        return False
    info = fetch_server_info(get_default_host_creds(tracking_uri))
    return (info.data or {}).get(SERVER_INFO_ARTIFACT_SERVING_ENABLED) is True
