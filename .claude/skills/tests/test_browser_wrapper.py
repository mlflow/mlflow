import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WRAPPER = ROOT / ".claude/skills/feature-verify/scripts/browser.sh"


def test_browser_wrapper_owns_the_invocation(tmp_path: Path) -> None:
    stub = tmp_path / "agent-browser"
    stub.write_text('#!/usr/bin/env sh\nprintf "%s\\n" "$@"\n')
    stub.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}
    # From outside the repository: the wrapper must still resolve its own checkout's init script.
    done = subprocess.run(
        [str(WRAPPER), "open", "http://localhost:3000/"],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    args = done.stdout.splitlines()
    assert args[:5] == ["--session", "verify", "--input-mode", "human", "--init-script"]
    assert args[5] == str(WRAPPER.parents[3] / "scripts" / "browser-init.js")
    assert args[6:] == ["open", "http://localhost:3000/"]
