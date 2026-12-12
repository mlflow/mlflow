import subprocess
import sys
from pathlib import Path

import pytest

from dev.remove_runllm import LOADER

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="RunLLM CLI output assertions expect POSIX path separators"
)

SCRIPT_PATH = "dev/remove_runllm.py"

RUNLLM_LOADER = """\
document.addEventListener("DOMContentLoaded", function () {
  var script = document.createElement("script");
  script.src = "https://widget.runllm.com";
  document.head.appendChild(script);
});
"""
CONFIG = "scripts: [{ src: baseUrl + 'js/runllm.js', async: true }],\n"
SEARCH_BOX = "export default () => <button onClick={() => window.runllm.open()} />;\n"

HEADER_PAGE = """\
import TileCard from '@site/src/components/TileCard';
import SearchBox from '@site/src/components/SearchBox';

<div className="hero-text">
  <h1>Build with MLflow GenAI</h1>
  <p>Learn how to get started.</p>

  <SearchBox placeholder="What do you want to know about MLflow?" />
</div>
"""
HEADER_PAGE_AFTER = """\
import TileCard from '@site/src/components/TileCard';

<div className="hero-text">
  <h1>Build with MLflow GenAI</h1>
  <p>Learn how to get started.</p>
</div>
"""
SECTION_PAGE = """\
import SearchBox from '@site/src/components/SearchBox';
import Platform from "@site/src/content/platform.mdx"

## Running Anywhere

<Platform />

## Ask AI About MLflow

<SearchBox placeholder="What do you want to know about MLflow?" />

## Community
"""
SECTION_PAGE_AFTER = """\
import Platform from "@site/src/content/platform.mdx"

## Running Anywhere

<Platform />

## Community
"""


def make_docs(root: Path, genai_page: str) -> Path:
    docs = root / "docs"
    files = {
        "static/js/runllm.js": RUNLLM_LOADER,
        "api_reference/source/_static/runllm.js": RUNLLM_LOADER,
        "docusaurus.config.ts": CONFIG,
        "docs/genai/index.mdx": genai_page,
        "src/components/SearchBox/index.tsx": SEARCH_BOX,
    }
    for name, text in files.items():
        (docs / name).parent.mkdir(parents=True, exist_ok=True)
        (docs / name).write_text(text)
    return docs


def run(docs: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, SCRIPT_PATH, *args, str(docs)], capture_output=True, text=True
    )


@pytest.mark.parametrize(
    ("page", "page_after"),
    [(HEADER_PAGE, HEADER_PAGE_AFTER), (SECTION_PAGE, SECTION_PAGE_AFTER)],
    ids=["box-in-header", "box-in-own-section"],
)
def test_removes_runllm(tmp_path: Path, page: str, page_after: str) -> None:
    docs = make_docs(tmp_path, page)

    result = run(docs)

    assert result.returncode == 0, result.stderr
    assert result.stdout == (
        "Removed RunLLM from this build of the docs:\n"
        "- api_reference/source/_static/runllm.js now loads https://mlflow.org/ask-mlflow.js\n"
        "- static/js/runllm.js now loads https://mlflow.org/ask-mlflow.js\n"
        '- Removed the "Ask AI" box from docs/genai/index.mdx\n'
        "- Deleted src/components/SearchBox, which nothing uses anymore\n"
    )
    assert (docs / "static/js/runllm.js").read_text() == LOADER
    assert (docs / "api_reference/source/_static/runllm.js").read_text() == LOADER
    assert (docs / "docs/genai/index.mdx").read_text() == page_after
    assert not (docs / "src/components/SearchBox").exists()
    assert (docs / "docusaurus.config.ts").read_text() == CONFIG


def test_leaves_docs_without_runllm_alone(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    (docs / "docs/genai").mkdir(parents=True)
    (docs / "docs/genai/index.mdx").write_text(SECTION_PAGE_AFTER)

    result = run(docs)

    assert result.returncode == 0, result.stderr
    assert result.stdout == "No RunLLM in the docs, nothing to change.\n"
    assert (docs / "docs/genai/index.mdx").read_text() == SECTION_PAGE_AFTER


def test_fails_with_instructions_on_a_layout_it_does_not_know(tmp_path: Path) -> None:
    page = SECTION_PAGE.replace("<SearchBox placeholder=", "<SearchBox\n  placeholder=")
    docs = make_docs(tmp_path, page)

    result = run(docs, "--ref", "branch-3.4")

    assert result.returncode == 1
    assert "docs/docs/genai/index.mdx:1: import SearchBox from" in result.stderr
    assert "docs/src/components/SearchBox/index.tsx:1: export default" in result.stderr
    assert "On a new branch from branch-3.4, remove or change the lines above." in result.stderr
    assert "Open a pull request into branch-3.4 and merge it." in result.stderr
    assert (docs / "docs/genai/index.mdx").read_text() == page
    assert (docs / "src/components/SearchBox/index.tsx").read_text() == SEARCH_BOX
