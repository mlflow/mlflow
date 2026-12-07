from dataclasses import dataclass
from typing import Literal

from mlflow.demo.base import BaseDemoGenerator, DemoFeature, DemoResult
from mlflow.entities.skill import Skill
from mlflow.entities.skill_source import GitSource
from mlflow.tracking.client import MlflowClient

DEMO_SKILL_ORGANIZATION = "mlflow-demo"
DEMO_SKILL_NAME = "claude-code-tracing-status"
_CLAUDE_CODE_REF = "6abe3cd42c08cc5ba8d87319cfdd210c53296dc9"
_CLAUDE_CODE_SKILLS = "libs/typescript/integrations/claude-code/skills"
_RETIRED_SKILL_DESCRIPTIONS = {
    (DEMO_SKILL_ORGANIZATION, "analyze-ci"): (
        "Summarize failures in GitHub Actions jobs and identify the relevant logs."
    ),
}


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

    @property
    def identity(self) -> str:
        return f"@{self.organization}/{self.name}" if self.organization else self.name


_SKILLS = (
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
        name="demo-claude-code-tracing-setup",
        organization="",
        description="Configure MLflow tracing for a Claude Code project.",
        subpath=f"{_CLAUDE_CODE_SKILLS}/setup",
        versions=(
            _DemoVersion(
                ref=_CLAUDE_CODE_REF,
                digest="afdf5d30f0c201505afd3bf60aca90a4c5b786c9be8a4b622d22595b50e73b1e",
                status="draft",
            ),
        ),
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
    version = 3

    def generate(self) -> DemoResult:
        client = MlflowClient()
        existing = self._get_skills(client)
        entity_ids = []
        for demo in _SKILLS:
            skill = existing.get((demo.organization, demo.name))
            if skill is None:
                skill = client.create_skill(
                    name=demo.name, organization=demo.organization, description=demo.description
                )
            if skill.description != demo.description:
                continue
            if skill.latest_version is None:
                for spec in demo.versions:
                    version = client.create_skill_version(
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
    def _get_skills(client: MlflowClient) -> dict[tuple[str, str], Skill]:
        identities = [demo.identity for demo in _SKILLS]
        identities.extend(f"@{org}/{name}" for org, name in _RETIRED_SKILL_DESCRIPTIONS)
        return {
            (skill.organization, skill.name): skill
            for skill in client.search_skills(include_skill_identities=identities)
        }

    def _data_exists(self) -> bool:
        return bool(self._get_skills(MlflowClient()))

    def delete_demo(self) -> None:
        client = MlflowClient()
        descriptions = _RETIRED_SKILL_DESCRIPTIONS | {
            (demo.organization, demo.name): demo.description for demo in _SKILLS
        }
        for (organization, name), skill in self._get_skills(client).items():
            if skill.description == descriptions[organization, name]:
                client.delete_skill(name=name, organization=organization)
