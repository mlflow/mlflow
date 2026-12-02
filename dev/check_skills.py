import re
import subprocess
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


def validate_disable_model_invocation(skill: Skill) -> list[str]:
    if not isinstance(skill.frontmatter.get("disable-model-invocation"), bool):
        return ["`disable-model-invocation` must be explicitly set to `true` or `false`"]
    return []


def validate_allow_implicit_invocation(skill: Skill) -> list[str]:
    policy_path = skill.path.parent / "agents" / "openai.yaml"
    if not policy_path.is_file():
        return ["missing `agents/openai.yaml`"]
    try:
        policy = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        return [f"malformed `agents/openai.yaml`: {e}"]
    match policy:
        case {"policy": {"allow_implicit_invocation": bool(allowed)}}:
            pass
        case _:
            return [
                "`agents/openai.yaml` must explicitly set `policy.allow_implicit_invocation` "
                "to `true` or `false`"
            ]
    disabled = skill.frontmatter.get("disable-model-invocation")
    if isinstance(disabled, bool) and allowed == disabled:
        return [
            f"`policy.allow_implicit_invocation: {str(allowed).lower()}` in `agents/openai.yaml` "
            f"contradicts `disable-model-invocation: {str(disabled).lower()}`"
        ]
    return []


Validator = Callable[[Skill], list[str]]

COMMON_VALIDATORS: list[Validator] = [
    validate_name,
    validate_description,
    validate_allowed_tools,
]
# Skills under `.claude/skills`, used to develop this repository.
PROJECT_VALIDATORS: list[Validator] = [
    *COMMON_VALIDATORS,
    validate_disable_model_invocation,
    validate_allow_implicit_invocation,
]
# Skills anywhere else, shipped to users as part of a package.
PACKAGE_VALIDATORS: list[Validator] = [*COMMON_VALIDATORS]


def check(path: Path) -> list[str]:
    try:
        skill = Skill.from_path(path)
    except InvalidSkillError as e:
        return [str(e)]
    validators = PROJECT_VALIDATORS if skill.is_project else PACKAGE_VALIDATORS
    return [e for v in validators for e in v(skill)]


def list_skill_paths() -> list[Path]:
    out = subprocess.check_output(["git", "ls-files", "--", ":(glob)**/SKILL.md"], text=True)
    return [Path(p) for p in out.splitlines()]


def main() -> bool:
    failed = False
    for path in list_skill_paths():
        for err in check(path):
            print(f"{path}: {err}", file=sys.stderr)
            failed = True
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
