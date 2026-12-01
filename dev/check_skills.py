import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import yaml

# https://agentskills.io/specification#frontmatter
NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
NAME_MAX = 64
DESCRIPTION_MAX = 1024

PROJECT_SKILLS_DIR = Path(__file__).resolve().parents[1] / ".claude" / "skills"


class InvalidSkillError(Exception):
    pass


def parse_frontmatter(text: str) -> dict[str, Any] | None:
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---\n", 4)
    if end == -1:
        return None
    data = yaml.safe_load(text[4:end]) or {}
    return data if isinstance(data, dict) else None


@dataclass(frozen=True)
class Skill:
    path: Path
    frontmatter: dict[str, Any]

    @classmethod
    def from_path(cls, path: Path) -> Self:
        text = path.read_text(encoding="utf-8")
        try:
            fm = parse_frontmatter(text)
        except yaml.YAMLError as e:
            raise InvalidSkillError(f"malformed frontmatter YAML: {e}") from e
        if fm is None:
            raise InvalidSkillError("missing frontmatter")
        return cls(path, fm)

    @property
    def is_project(self) -> bool:
        return self.path.resolve().is_relative_to(PROJECT_SKILLS_DIR)


def validate_name(skill: Skill) -> list[str]:
    name = skill.frontmatter.get("name")
    parent = skill.path.parent.name
    if not name:
        return ["missing or empty `name`"]
    if not isinstance(name, str) or not NAME_RE.fullmatch(name) or len(name) > NAME_MAX:
        return [
            f"invalid `name`: must be 1-{NAME_MAX} lowercase alphanumeric/hyphen chars, "
            "no leading/trailing or consecutive hyphens"
        ]
    if name != parent:
        return [f"`name` {name!r} does not match parent directory {parent!r}"]
    return []


def validate_description(skill: Skill) -> list[str]:
    description = skill.frontmatter.get("description")
    if not description:
        return ["missing or empty `description`"]
    if not isinstance(description, str) or len(description) > DESCRIPTION_MAX:
        return [f"invalid `description`: must be 1-{DESCRIPTION_MAX} characters"]
    return []


def validate_allowed_tools(skill: Skill) -> list[str]:
    if "allowed-tools" in skill.frontmatter:
        return ["remove `allowed-tools`: auto mode handles tool permissions"]
    return []


def validate_invocation_policy(skill: Skill) -> list[str]:
    if skill.frontmatter.get("disable-model-invocation") is not True:
        return []
    policy_path = skill.path.parent / "agents" / "openai.yaml"
    if not policy_path.is_file():
        return ["missing `agents/openai.yaml` for disabled model invocation"]
    try:
        policy = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        return [f"malformed `agents/openai.yaml`: {e}"]
    if not isinstance(policy, dict) or not isinstance(policy.get("policy"), dict):
        return ["`agents/openai.yaml` must contain `policy.allow_implicit_invocation: false`"]
    if policy["policy"].get("allow_implicit_invocation") is not False:
        return ["`agents/openai.yaml` must set `policy.allow_implicit_invocation` to boolean false"]
    return []


Validator = Callable[[Skill], list[str]]

COMMON_VALIDATORS: list[Validator] = [
    validate_name,
    validate_description,
    validate_allowed_tools,
]
# Skills under `.claude/skills`, used to develop this repository.
PROJECT_VALIDATORS: list[Validator] = [*COMMON_VALIDATORS, validate_invocation_policy]
# Skills anywhere else, shipped to users as part of a package.
PACKAGE_VALIDATORS: list[Validator] = [*COMMON_VALIDATORS]


def check(path: Path) -> list[str]:
    try:
        skill = Skill.from_path(path)
    except InvalidSkillError as e:
        return [str(e)]
    validators = PROJECT_VALIDATORS if skill.is_project else PACKAGE_VALIDATORS
    return [e for v in validators for e in v(skill)]


def main(argv: list[str]) -> bool:
    failed = False
    for arg in argv:
        for err in check(Path(arg)):
            print(f"{arg}: {err}", file=sys.stderr)
            failed = True
    return failed


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
