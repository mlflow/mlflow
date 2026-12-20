import importlib.util
import io
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / ".claude/skills/feature-verify/scripts/feature_map.py"
# Well-formed, but not a commit in this repository.
SHA = "a1" * 20
README = "# Map\n\n## Features\n\n- [Search runs](./search-runs.md) covers run search.\n"
FEATURE = f"""---
last_proven: "{SHA}"
paths:
  - mlflow/server/js/src
---

# Search runs

Search lets a user filter the runs in an experiment.

## Sub-features

- `search-filter` Filters runs by a metric expression.
- `search-empty` (incident: https://github.com/mlflow/mlflow/issues/1) Shows an empty state.

## How to get to it (user POV)

- Type in the search box on the experiment page.

## Driving it with agent-browser

Preconditions:

- An experiment with two runs.

- `search-filter`: Run `agent-browser fill ...`. One run remains.
- `search-empty`: Run `agent-browser fill ...`. The empty state appears.

## Gotchas

- Results update after a debounce.
"""


@pytest.fixture(scope="module")
def feature_map() -> ModuleType:
    spec = importlib.util.spec_from_file_location("feature_map", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def features_dir(tmp_path: Path) -> Path:
    (tmp_path / "README.md").write_text(README)
    (tmp_path / "search-runs.md").write_text(FEATURE)
    return tmp_path


def test_shipped_map_is_valid(feature_map: ModuleType) -> None:
    # CI clones too shallowly to contain last_proven commits.
    assert feature_map.validate(feature_map.FEATURES_DIR, check_commits=False) == []


def test_valid_feature_passes(feature_map: ModuleType, features_dir: Path) -> None:
    assert feature_map.validate(features_dir, check_commits=False) == []


def test_real_commit_passes(feature_map: ModuleType, features_dir: Path) -> None:
    head = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    (features_dir / "search-runs.md").write_text(FEATURE.replace(SHA, head))
    assert feature_map.validate(features_dir, check_commits=True) == []


def test_unknown_commit_is_reported(feature_map: ModuleType, features_dir: Path) -> None:
    assert feature_map.validate(features_dir, check_commits=True) == [
        f"search-runs.md: last_proven {SHA} is not a commit in this repository"
    ]


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        (f'"{SHA}"', '"abc"', "search-runs.md: last_proven must be a 40-character commit SHA"),
        (
            "mlflow/server/js/src\n",
            "mlflow/not-a-path\n",
            "search-runs.md: path mlflow/not-a-path does not exist",
        ),
        (
            "mlflow/server/js/src\n",
            "./mlflow/server/js/src\n",
            "search-runs.md: path ./mlflow/server/js/src must be a normalized "
            "repository-relative path",
        ),
        (
            "## Gotchas",
            "## Notes",
            "search-runs.md: H2 sections must be exactly, in order: Sub-features, "
            "How to get to it (user POV), Driving it with <harness>, Gotchas",
        ),
        (
            "Preconditions:\n",
            "Setup:\n",
            "search-runs.md: Driving it with agent-browser must start with Preconditions:",
        ),
        (
            "- `search-empty`:",
            "- **Empty.**",
            "search-runs.md: sub-feature `search-empty` has no driving bullet",
        ),
        (
            "issues/1)",
            "pull/1)",
            "search-runs.md: incident for `search-empty` must be an mlflow/mlflow issue URL",
        ),
        (
            "- `search-filter` Filters",
            "- search-filter Filters",
            "search-runs.md: sub-feature must look like - `id` description: "
            "- search-filter Filters runs by a metric expression.",
        ),
        (
            "- `search-empty` (incident",
            "- `search-filter` (incident",
            "search-runs.md: duplicate sub-feature `search-filter`",
        ),
        (
            "mlflow/server/js/src\n",
            ".\n",
            "search-runs.md: path . must be a normalized repository-relative path",
        ),
        (
            "mlflow/server/js/src\n",
            "../mlflow/mlflow\n",
            "search-runs.md: path ../mlflow/mlflow must be a normalized repository-relative path",
        ),
        (
            "(incident: https://github.com/mlflow/mlflow/issues/1)",
            "(incident: https://github.com/mlflow/mlflow/pull/1 )",
            "search-runs.md: sub-feature must look like - `id` description: - `search-empty` "
            "(incident: https://github.com/mlflow/mlflow/pull/1 ) Shows an empty state.",
        ),
        (
            "- `search-empty`: Run",
            "- Unlike `search-empty`, run",
            "search-runs.md: sub-feature `search-empty` has no driving bullet",
        ),
        (
            "- `search-empty`:",
            "The `search-empty` case:",
            "search-runs.md: sub-feature `search-empty` has no driving bullet",
        ),
        (
            "- Results update after a debounce.\n",
            "- Results update after a debounce.\n\n## Sub-features\n",
            "search-runs.md: H2 sections must be exactly, in order: Sub-features, "
            "How to get to it (user POV), Driving it with <harness>, Gotchas",
        ),
        (
            "  - mlflow/server/js/src\n",
            "  - [unclosed\n",
            "search-runs.md: missing or invalid YAML front matter",
        ),
        (
            "\n# Search runs\n",
            "\nSearch runs\n",
            "search-runs.md: the first line after the front matter must be an H1 title",
        ),
    ],
)
def test_contract_violations_are_reported(
    feature_map: ModuleType, features_dir: Path, old: str, new: str, expected: str
) -> None:
    file = features_dir / "search-runs.md"
    assert old in FEATURE
    file.write_text(FEATURE.replace(old, new, 1))
    assert expected in feature_map.validate(features_dir, check_commits=False)


@pytest.mark.parametrize(
    ("name", "text", "expected"),
    [
        ("Search.md", FEATURE, "Search.md: file name must be a lowercase, hyphenated feature id"),
        (
            "search-runs.md",
            "# Search runs\n",
            "search-runs.md: missing or invalid YAML front matter",
        ),
        ("search-runs.md", "---\n- a\n---\n", "search-runs.md: front matter must be a mapping"),
    ],
)
def test_unreadable_features_are_reported(
    feature_map: ModuleType, features_dir: Path, name: str, text: str, expected: str
) -> None:
    (features_dir / "search-runs.md").unlink()
    (features_dir / name).write_text(text)
    assert expected in feature_map.validate(features_dir, check_commits=False)


def test_index_must_match_files(feature_map: ModuleType, features_dir: Path) -> None:
    (features_dir / "search-runs.md").rename(features_dir / "run-search.md")
    (features_dir / "README.md").write_text(README + "- [Again](./search-runs.md)\n")
    assert feature_map.validate(features_dir, check_commits=False) == [
        "README.md: Features lists search-runs.md more than once",
        "README.md: Features links to missing search-runs.md",
        "README.md: Features does not list run-search.md",
    ]


def test_index_needs_a_features_section(feature_map: ModuleType, features_dir: Path) -> None:
    (features_dir / "README.md").write_text("# Map\n")
    assert feature_map.validate(features_dir, check_commits=False) == [
        "README.md: missing the Features section"
    ]


def test_match_splits_mapped_and_unmapped_paths(
    feature_map: ModuleType, features_dir: Path
) -> None:
    changed = ["mlflow/server/js/src/a.tsx", "mlflow/server/js/srcx/b.tsx", "mlflow/tracking/c.py"]
    assert feature_map.match(features_dir, changed) == {
        "features": ["search-runs"],
        "unmapped": ["mlflow/server/js/srcx/b.tsx", "mlflow/tracking/c.py"],
    }


def test_match_warns_about_files_it_cannot_load(
    feature_map: ModuleType, features_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (features_dir / "broken.md").write_text("---\npaths: [unclosed\n---\n")
    feature_map.match(features_dir, ["mlflow/tracking/c.py"])
    assert "Warning: broken.md: missing or invalid YAML front matter" in capsys.readouterr().err


def test_match_rejects_empty_input(
    feature_map: ModuleType, features_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["feature_map.py", "--features-dir", str(features_dir), "match"]
    with mock.patch.object(sys, "argv", argv), mock.patch.object(sys, "stdin", io.StringIO("")):
        assert feature_map.main() == 1
    assert "No changed paths given" in capsys.readouterr().err


def test_index_accepts_links_without_a_dot_slash(
    feature_map: ModuleType, features_dir: Path
) -> None:
    readme = features_dir / "README.md"
    readme.write_text(readme.read_text().replace("](./search-runs.md)", "](search-runs.md)"))
    assert feature_map.validate(features_dir, check_commits=False) == []


def test_fenced_lines_are_not_structure(feature_map: ModuleType, features_dir: Path) -> None:
    feature = features_dir / "search-runs.md"
    fenced = "- Results update after a debounce.\n\n```markdown\n## Not a heading\n- `x`\n```\n"
    feature.write_text(feature.read_text().replace("- Results update after a debounce.\n", fenced))
    assert feature_map.validate(features_dir, check_commits=False) == []
