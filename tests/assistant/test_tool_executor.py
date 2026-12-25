import asyncio
import subprocess
from pathlib import Path
from unittest import mock
from unittest.mock import AsyncMock

import pytest

from mlflow.assistant.config import PermissionsConfig, set_config_user
from mlflow.assistant.providers.base import assistant_sandbox_enabled
from mlflow.assistant.providers.tool_executor import (
    _execute_bash_in_sandbox,
    _execute_bash_on_host,
    _execute_file_tool_in_sandbox,
    execute_tool,
    set_remote_caller,
    set_tool_workspace,
)
from mlflow.server.sandbox import SandboxResult, SandboxUnavailableError


@pytest.fixture
def workspace(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "main.py").write_text("print('hello')")
    (tmp_path / "README.md").write_text("# project")
    return tmp_path


def _run(coro):
    return asyncio.run(coro)


def test_read_resolves_relative_path_against_cwd(workspace):
    result, is_error = _run(execute_tool("Read", {"file_path": "src/main.py"}, cwd=workspace))
    assert not is_error
    assert "print('hello')" in result


def test_read_absolute_path_denied_without_cwd(workspace):
    # Regression guard for GHSA-27c7-qx3r-x4f8: without a configured project
    # directory (cwd=None, e.g. no experiment_id), Read must be denied rather
    # than allowed to read an arbitrary absolute path on the filesystem.
    result, is_error = _run(execute_tool("Read", {"file_path": str(workspace / "README.md")}))
    assert is_error
    assert "Permission denied" in result


def test_read_sensitive_file_denied_without_cwd(tmp_path):
    # Regression guard for GHSA-27c7-qx3r-x4f8: an absolute path to a file
    # completely outside any workspace (e.g. an .env or SSH key) must be
    # denied when no cwd/experiment_id is configured, not read back verbatim.
    secret = tmp_path / "secret.env"
    secret.write_text("SECRET_API_KEY=sk-super-secret-12345")
    result, is_error = _run(execute_tool("Read", {"file_path": str(secret)}))
    assert is_error
    assert "Permission denied" in result
    assert "SECRET_API_KEY" not in result


def test_read_relative_path_denied_without_cwd(tmp_path, monkeypatch):
    # Regression guard for GHSA-27c7-qx3r-x4f8: without cwd/experiment_id,
    # Read must be denied even for a relative path, which would otherwise
    # resolve against the server process's own working directory.
    secret = tmp_path / "secret.env"
    secret.write_text("SECRET_API_KEY=sk-super-secret-12345")
    monkeypatch.chdir(tmp_path)
    result, is_error = _run(execute_tool("Read", {"file_path": "secret.env"}))
    assert is_error
    assert "Permission denied" in result
    assert "SECRET_API_KEY" not in result


def test_write_denied_without_cwd():
    result, is_error = _run(execute_tool("Write", {"file_path": "test.txt", "content": "hi"}))
    assert is_error
    assert "Permission denied" in result


def test_write_resolves_relative_path(workspace):
    result, is_error = _run(
        execute_tool("Write", {"file_path": "output.txt", "content": "data"}, cwd=workspace)
    )
    assert not is_error
    assert (workspace / "output.txt").read_text() == "data"


def test_edit_resolves_relative_path(workspace):
    result, is_error = _run(
        execute_tool(
            "Edit",
            {"file_path": "README.md", "old_string": "# project", "new_string": "# updated"},
            cwd=workspace,
        )
    )
    assert not is_error
    assert (workspace / "README.md").read_text() == "# updated"


def test_path_containment_blocks_escape(workspace):
    result, is_error = _run(
        execute_tool("Read", {"file_path": "../../../etc/passwd"}, cwd=workspace)
    )
    assert is_error
    assert "Permission denied" in result


def test_read_malformed_path_denied_not_raised(workspace):
    # Regression guard: an embedded NUL byte makes Path.resolve() raise ValueError.
    # static_permission_error must catch this and return a normal denial instead of
    # letting the exception propagate out of execute_tool, which only wraps the tool
    # dispatch (not the static permission check) in try/except, so an unhandled
    # ValueError here would abort the whole assistant turn instead of denying the call.
    result, is_error = _run(execute_tool("Read", {"file_path": "foo\x00bar"}, cwd=workspace))
    assert is_error
    assert "Permission denied" in result


def test_read_non_string_path_denied_not_raised(workspace):
    # Regression guard: malformed tool-call JSON (e.g. a nonempty list instead of a
    # string) makes Path() raise TypeError, not ValueError/OSError. This must be caught
    # the same way, rather than propagating out of execute_tool and aborting the turn.
    result, is_error = _run(execute_tool("Read", {"file_path": [1]}, cwd=workspace))
    assert is_error
    assert "Permission denied" in result


def test_non_dict_tool_input_denied_not_raised():
    # Regression guard: the model's function-call "arguments" string is parsed with
    # json.loads and passed through as tool_input unchanged. Any syntactically valid
    # JSON that isn't an object (e.g. "[]", "null") reaches static_permission_error as
    # a list/None/etc., and every check there calls tool_input.get(...), which would
    # raise AttributeError instead of returning a denial. Must be caught regardless of
    # tool_name, since Read/Write/Edit/Bash all call tool_input.get(...) the same way.
    for tool_name in ("Bash", "Read", "Write", "Edit"):
        for bad_input in ([], None, "not a dict", 123):
            result, is_error = _run(execute_tool(tool_name, bad_input, cwd=None))
            assert is_error
            assert "Permission denied" in result


def test_bash_python_denied_without_cwd():
    # Regression guard for GHSA-27c7-qx3r-x4f8: without a configured project
    # directory (cwd=None), python/python3 must be denied. Bash previously
    # allowed running python3 with no cwd at all, which reached the same
    # arbitrary-file-read impact as the Read tool bug this advisory reports,
    # since python3 -c "..." can read (or do anything else with) any path the
    # process can access, regardless of what Read itself allows.
    result, is_error = _run(execute_tool("Bash", {"command": "python3 -c \"print('hello')\""}))
    assert is_error
    assert "Permission denied" in result


def test_bash_python_works_with_cwd(workspace):
    result, is_error = _run(
        execute_tool("Bash", {"command": "python3 -c \"print('hello')\""}, cwd=workspace)
    )
    assert not is_error
    assert "hello" in result


def test_bash_python_sensitive_file_denied_without_cwd(tmp_path):
    # Regression guard for GHSA-27c7-qx3r-x4f8: reproduces the exact bypass
    # reported in review, reading a secret file via Bash + python3 instead of
    # Read, with no cwd configured.
    secret = tmp_path / "secret.env"
    secret.write_text("SECRET_API_KEY=sk-super-secret-12345")
    command = f'python3 -c "print(open({str(secret)!r}).read())"'
    result, is_error = _run(execute_tool("Bash", {"command": command}))
    assert is_error
    assert "Permission denied" in result
    assert "SECRET_API_KEY" not in result


def test_bash_shell_chaining_does_not_bypass_allowlist_without_cwd(tmp_path):
    # Regression guard for the review follow-up on GHSA-27c7-qx3r-x4f8: the
    # allowlist in static_permission_error only validates argv[0]. Executing
    # the raw command string via a shell would let a shell operator after
    # argv[0] (&&, ;, |, backticks) smuggle in an unvalidated command, e.g.
    # "mlflow --help && python3 -c '...'" passes the argv[0]=="mlflow" check
    # but a shell would still run the chained python3 read. Execution must
    # run the pre-validated argv directly, with no shell, so anything after
    # argv[0] is a literal argument to mlflow rather than a separate command.
    secret = tmp_path / "secret.env"
    secret.write_text("SECRET_API_KEY=sk-super-secret-12345")
    command = f'mlflow --help && python3 -c "print(open({str(secret)!r}).read())"'
    result, is_error = _run(execute_tool("Bash", {"command": command}))
    assert "SECRET_API_KEY" not in result


def test_bash_shell_chaining_does_not_bypass_allowlist_with_cwd(workspace, tmp_path):
    # Same class of bug as above, but chained after a python3 call that is
    # itself allowed because cwd is configured: the second, chained python3
    # invocation must never run as its own command.
    secret = tmp_path / "secret.env"
    secret.write_text("SECRET_API_KEY=sk-super-secret-12345")
    command = f'python3 -c "print(\'hello\')" && python3 -c "print(open({str(secret)!r}).read())"'
    result, is_error = _run(execute_tool("Bash", {"command": command}, cwd=workspace))
    assert "SECRET_API_KEY" not in result


def test_bash_shell_chaining_with_semicolon_does_not_bypass_allowlist_without_cwd(tmp_path):
    # Same class of bug as test_bash_shell_chaining_does_not_bypass_allowlist_without_cwd,
    # but with ";" instead of "&&" — the review comment's second example
    # ("mlflow --help; cat ~/.ssh/id_rsa") used a different shell operator, and the fix
    # must reject shell metacharacters generically, not just "&&".
    secret = tmp_path / "secret.env"
    secret.write_text("SECRET_API_KEY=sk-super-secret-12345")
    command = f'mlflow --help; python3 -c "print(open({str(secret)!r}).read())"'
    result, is_error = _run(execute_tool("Bash", {"command": command}))
    assert "SECRET_API_KEY" not in result


def test_bash_full_access_still_allows_shell_chaining():
    # Full access has no allowlist to bypass, so it should keep using a real
    # shell and continue to support the && / pipe / redirect chaining the
    # assistant relies on in that mode.
    perms = PermissionsConfig(full_access=True)
    result, is_error = _run(
        execute_tool("Bash", {"command": "echo hello && echo world"}, permissions=perms)
    )
    assert not is_error
    assert "hello" in result
    assert "world" in result


def test_bash_non_string_command_denied_not_raised():
    # Regression guard: malformed tool-call JSON (e.g. a model emitting
    # {"command": 123}) makes "".strip() raise AttributeError on a non-string value.
    # This must be caught the same way non-string file_path is, rather than
    # propagating out of static_permission_error/execute_tool.
    result, is_error = _run(execute_tool("Bash", {"command": 123}))
    assert is_error
    assert "Permission denied" in result


def test_bash_blocks_non_mlflow_commands():
    result, is_error = _run(execute_tool("Bash", {"command": "echo hello"}))
    assert is_error
    assert "Permission denied" in result


def test_bash_allows_mlflow_commands():
    result, is_error = _run(execute_tool("Bash", {"command": "mlflow --version"}))
    assert not is_error


def test_bash_allows_mlflow_help():
    result, is_error = _run(execute_tool("Bash", {"command": "mlflow --help"}))
    assert not is_error


_MLFLOW_COMMAND_NEEDS_PROJECT = (
    "Permission denied: without a configured project directory, only mlflow commands "
    "that read or update tracking data are allowed"
)


@pytest.mark.parametrize(
    "command",
    [
        "mlflow run ./project --env-manager local",
        "mlflow models serve -m models:/m/1",
        "mlflow models predict -m models:/m/1 -i input.json",
        "mlflow traces evaluate --experiment-id 1 --trace-ids t1 --scorers my_scorer",
        "mlflow artifacts log-artifact --local-file notes.txt --run-id r1",
        "mlflow artifacts log-artifacts --local-dir . --run-id r1",
        "mlflow artifacts download --run-id r1 --dst-path out",
        "mlflow artifacts download --run-id r1 --dst-path=out",
        "mlflow artifacts download --run-id r1 -d out",
        "mlflow artifacts download --run-id r1 -dartifacts",
        "mlflow artifacts download --artifact-uri /etc/passwd",
        "mlflow artifacts download -u /etc/passwd",
        "mlflow artifacts list --artifact-uri /etc/ssh",
        "mlflow artifacts list --artifact-uri=file:///etc/ssh",
        "mlflow artifacts list -u /etc/ssh",
        "mlflow artifacts list -u/etc/ssh",
        "mlflow experiments csv --experiment-id 1 --filename out.csv",
        "mlflow experiments csv --experiment-id 1 --filename=out.csv",
        "mlflow experiments csv --experiment-id 1 -o out.csv",
        "mlflow skills pull --skill-uri skills:/my-skill --destination out",
        "mlflow --env-file .env traces search --experiment-id 1",
        "mlflow server",
        "mlflow traces",
        "mlflow traces bogus",
        "mlflow scorers list --experiment-id 1",
        # Here --builtin is the value of the first -x, so this lists registered scorers.
        "mlflow scorers list -x --builtin -x 1",
        # Here --help is the value of --env-file.
        "mlflow --env-file --help",
        # Here --help is the value of --host, so this starts a server.
        "mlflow models serve -m models:/m/1 --host --help",
        "mlflow run -- --help",
        "mlflow",
    ],
)
def test_bash_mlflow_command_needs_project_without_cwd(command):
    with mock.patch("mlflow.assistant.providers.tool_executor.subprocess.run") as run:
        result = _run(execute_tool("Bash", {"command": command}))

    assert result == (_MLFLOW_COMMAND_NEEDS_PROJECT, True)
    run.assert_not_called()


@pytest.mark.parametrize(
    "command",
    [
        "mlflow --version",
        "mlflow --help",
        "mlflow traces --help",
        "mlflow models --help",
        "mlflow run --help",
        "mlflow run ./project --help",
        "mlflow traces evaluate --help",
        "mlflow models serve --help",
        "mlflow skills register git --help",
        "mlflow traces search --experiment-id 1 --output json",
        "mlflow traces get --trace-id t1",
        "mlflow traces log-feedback --trace-id t1 --name quality --value 0.8",
        "mlflow runs list --experiment-id 1",
        "mlflow experiments search",
        "mlflow experiments csv --experiment-id 1",
        "mlflow artifacts list --run-id r1",
        "mlflow artifacts download --run-id r1 --artifact-path model",
        "mlflow scorers list --builtin",
        "mlflow scorers list -b --output json",
        "mlflow datasets list --experiment-id 1",
        "mlflow skills search --output json",
        "mlflow skills list",
        "mlflow skills view tracing",
    ],
)
def test_bash_allows_tracking_data_mlflow_commands_without_cwd(command):
    with mock.patch(
        "mlflow.assistant.providers.tool_executor.subprocess.run",
        return_value=subprocess.CompletedProcess([], 0, b"ok", b""),
    ) as run:
        result = _run(execute_tool("Bash", {"command": command}))

    assert result == ("ok", False)
    run.assert_called_once()


def test_bash_allows_any_mlflow_command_with_cwd(workspace):
    command = "mlflow run . --env-manager local"
    with mock.patch(
        "mlflow.assistant.providers.tool_executor.subprocess.run",
        return_value=subprocess.CompletedProcess([], 0, b"ok", b""),
    ) as run:
        result = _run(execute_tool("Bash", {"command": command}, cwd=workspace))

    assert result == ("ok", False)
    run.assert_called_once()


def test_execute_bash_on_host_refuses_mlflow_run_without_project_in_restricted_mode():
    with mock.patch("mlflow.assistant.providers.tool_executor.subprocess.run") as run:
        result = _run(
            _execute_bash_on_host(
                "mlflow run ./project", cwd=None, tracking_uri=None, full_access=False
            )
        )

    assert result == (_MLFLOW_COMMAND_NEEDS_PROJECT, True)
    run.assert_not_called()


def test_bash_strips_command_consistently_before_tokenizing():
    # Regression guard: static_permission_error stripped the command before shlex.split
    # but _execute_bash did not, so a leading non-ASCII whitespace character (e.g. NBSP,
    # which str.strip() removes but shlex's default whitespace set does not) could pass
    # the allowlist check as "mlflow" while _execute_bash's own unstripped shlex.split
    # saw "\xa0mlflow" instead and failed to find a matching executable. Both must
    # tokenize the command identically.
    result, is_error = _run(execute_tool("Bash", {"command": "\xa0mlflow --version"}))
    assert not is_error


def test_bash_full_access_allows_any_command():
    perms = PermissionsConfig(full_access=True)
    result, is_error = _run(execute_tool("Bash", {"command": "echo hello"}, permissions=perms))
    assert not is_error
    assert "hello" in result


@pytest.mark.parametrize(
    ("command", "full_access", "expected_run_args"),
    [
        ("python -c \"print('hello')\"", False, ["python", "-c", "print('hello')"]),
        ("echo hello", True, "echo hello"),
    ],
)
def test_execute_bash_on_host_without_asyncio_subprocess_support(
    command, full_access, expected_run_args, tmp_path
):
    with (
        mock.patch(
            "asyncio.create_subprocess_exec",
            side_effect=NotImplementedError("subprocesses are unsupported by this event loop"),
        ) as create_subprocess_exec,
        mock.patch(
            "asyncio.create_subprocess_shell",
            side_effect=NotImplementedError("subprocesses are unsupported by this event loop"),
        ) as create_subprocess_shell,
        mock.patch(
            "mlflow.assistant.providers.tool_executor.subprocess.run", wraps=subprocess.run
        ) as run,
    ):
        result, is_error = _run(
            _execute_bash_on_host(command, cwd=tmp_path, tracking_uri=None, full_access=full_access)
        )

    assert not is_error
    assert result == "hello"
    create_subprocess_exec.assert_not_called()
    create_subprocess_shell.assert_not_called()
    run.assert_called_once()
    assert run.call_args.args == (expected_run_args,)
    assert run.call_args.kwargs["shell"] is full_access


def test_execute_bash_on_host_timeout():
    with mock.patch(
        "mlflow.assistant.providers.tool_executor.subprocess.run",
        side_effect=subprocess.TimeoutExpired("echo hello", 120),
    ) as run:
        result = _run(
            _execute_bash_on_host("echo hello", cwd=None, tracking_uri=None, full_access=True)
        )

    assert result == ("Command timed out after 120 seconds", True)
    run.assert_called_once()


def test_execute_bash_on_host_refuses_python_without_project_in_restricted_mode():
    with mock.patch("mlflow.assistant.providers.tool_executor.subprocess.run") as run:
        result = _run(
            _execute_bash_on_host(
                'python3 -c "print(1)"', cwd=None, tracking_uri=None, full_access=False
            )
        )

    assert result == ("Permission denied: python3 requires a configured project directory", True)
    run.assert_not_called()


def test_execute_bash_on_host_runs_python_without_project_with_full_access():
    result = _run(
        _execute_bash_on_host(
            'python3 -c "print(1)"', cwd=None, tracking_uri=None, full_access=True
        )
    )

    assert result == ("1", False)


@pytest.mark.usefixtures("authenticated_user", "restricted_caller")
def test_restricted_bash_on_host_denies_python_without_project():
    # The static check sees the sandbox on and passes, so the call reaches the host guard.
    with (
        mock.patch(
            "mlflow.assistant.providers.tool_executor.assistant_sandbox_enabled",
            side_effect=[True, False],
        ) as sandbox_enabled,
        mock.patch("mlflow.server.sandbox.run_in_sandbox") as run_sandbox,
        mock.patch("mlflow.assistant.providers.tool_executor.subprocess.run") as run,
    ):
        result = _run(
            execute_tool(
                "Bash", {"command": 'python3 -c "print(1)"'}, permissions=PermissionsConfig()
            )
        )

    assert result == ("Permission denied: python3 requires a configured project directory", True)
    assert sandbox_enabled.call_count == 2
    run_sandbox.assert_not_called()
    run.assert_not_called()


@pytest.mark.usefixtures("authenticated_user", "restricted_caller")
def test_restricted_bash_with_sandbox_off_denies_python_without_project_for_a_signed_in_caller():
    command = 'python3 -c "print(1)"'
    message = "Permission denied: python3 requires a configured project directory"
    with (
        mock.patch(
            "mlflow.assistant.providers.tool_executor.assistant_sandbox_enabled",
            return_value=False,
        ),
        mock.patch("mlflow.server.sandbox.run_in_sandbox") as run_sandbox,
        mock.patch("mlflow.assistant.providers.tool_executor.subprocess.run") as run,
    ):
        via_execute_tool = _run(
            execute_tool("Bash", {"command": command}, permissions=PermissionsConfig())
        )
        on_host = _run(
            _execute_bash_on_host(command, cwd=None, tracking_uri=None, full_access=False)
        )

    assert via_execute_tool == (message, True)
    assert on_host == (message, True)
    run_sandbox.assert_not_called()
    run.assert_not_called()


def test_full_access_bypasses_permission_checks(workspace):
    perms = PermissionsConfig(full_access=True)
    result, is_error = _run(
        execute_tool(
            "Read",
            {"file_path": "../../../etc/hosts"},
            cwd=workspace,
            permissions=perms,
        )
    )
    # Should not get "Permission denied" (may get file not found depending on OS)
    assert "Permission denied" not in result


def test_read_runs_in_sandbox_when_enabled(workspace, monkeypatch):
    # With the sandbox on, Read must run inside the container (run_in_sandbox), not on the host,
    # so it gets the same isolation boundary as Bash.
    monkeypatch.setattr(
        "mlflow.assistant.providers.tool_executor.assistant_sandbox_enabled", lambda: True
    )
    (workspace / "note.txt").write_text("on host")
    fake = SandboxResult(exit_code=0, output="from sandbox")
    with mock.patch("mlflow.server.sandbox.run_in_sandbox", return_value=fake) as run_sandbox:
        result, is_error = _run(execute_tool("Read", {"file_path": "note.txt"}, cwd=workspace))

    assert not is_error
    # The content came from the sandbox, not from reading the host file in-process.
    assert result == "from sandbox"
    run_sandbox.assert_called_once()
    argv = run_sandbox.call_args.args[0]
    assert argv[0] == "python"
    assert argv[1] == "-c"
    assert run_sandbox.call_args.kwargs["environment"]["MLF_FILE"] == "note.txt"
    assert run_sandbox.call_args.kwargs["workdir"] == workspace


def test_write_in_sandbox_passes_content_via_env_and_skips_host(workspace, monkeypatch):
    monkeypatch.setattr(
        "mlflow.assistant.providers.tool_executor.assistant_sandbox_enabled", lambda: True
    )
    fake = SandboxResult(exit_code=0, output="")
    with mock.patch("mlflow.server.sandbox.run_in_sandbox", return_value=fake) as run_sandbox:
        result, is_error = _run(
            execute_tool(
                "Write", {"file_path": "out.txt", "content": "line1\nline2"}, cwd=workspace
            )
        )

    assert not is_error
    env = run_sandbox.call_args.kwargs["environment"]
    # Content is passed via the environment, never the command line, so it is not shell-quoted.
    assert env["MLF_CONTENT"] == "line1\nline2"
    assert env["MLF_FILE"] == "out.txt"
    # The write happened in the container, not on the host.
    assert not (workspace / "out.txt").exists()


@pytest.mark.parametrize(
    ("exit_code", "expected"),
    [(0, ("Edited notes.txt", False)), (3, ("old_string not found in notes.txt", True))],
)
def test_edit_in_sandbox(workspace, monkeypatch, exit_code, expected):
    monkeypatch.setattr(
        "mlflow.assistant.providers.tool_executor.assistant_sandbox_enabled", lambda: True
    )
    (workspace / "notes.txt").write_text("old text")
    fake = SandboxResult(exit_code=exit_code, output="")
    with mock.patch("mlflow.server.sandbox.run_in_sandbox", return_value=fake) as run_sandbox:
        result = _run(
            execute_tool(
                "Edit",
                {"file_path": "notes.txt", "old_string": "old", "new_string": "new"},
                cwd=workspace,
            )
        )

    assert result == expected
    env = run_sandbox.call_args.kwargs["environment"]
    assert (env["MLF_FILE"], env["MLF_OLD"], env["MLF_NEW"]) == ("notes.txt", "old", "new")
    # The edit runs in the container; the host file is untouched.
    assert (workspace / "notes.txt").read_text() == "old text"


@pytest.mark.parametrize(
    ("use_cwd", "path", "message"),
    [
        (False, "notes.txt", "requires a configured project directory"),
        (True, "../outside.txt", "malformed path"),
        (True, "/etc/passwd", "malformed path"),
    ],
)
def test_file_tool_in_sandbox_stays_in_the_workspace(workspace, use_cwd, path, message):
    with mock.patch("mlflow.server.sandbox.run_in_sandbox") as run_sandbox:
        result, is_error = _run(
            _execute_file_tool_in_sandbox(
                "Read", {"file_path": path}, workspace if use_cwd else None
            )
        )

    assert is_error
    assert message in result
    run_sandbox.assert_not_called()


def test_file_tool_in_sandbox_maps_an_absolute_workspace_path(workspace):
    fake = SandboxResult(exit_code=0, output="content")
    with mock.patch("mlflow.server.sandbox.run_in_sandbox", return_value=fake) as run_sandbox:
        result = _run(
            _execute_file_tool_in_sandbox(
                "Read", {"file_path": str(workspace / "sub" / "notes.txt")}, workspace
            )
        )

    assert result == ("content", False)
    # The container mounts the workspace as its workdir, so the path is passed relative to it.
    assert run_sandbox.call_args.kwargs["environment"]["MLF_FILE"] == str(Path("sub", "notes.txt"))


@pytest.mark.parametrize(
    ("remote", "docker_path", "expected"),
    [
        (False, "/usr/bin/docker", False),  # local server: never sandbox
        (True, None, False),  # remote but no docker executable: fall back to host
        (True, "/usr/bin/docker", True),  # remote + docker: sandbox
    ],
)
def test_assistant_sandbox_enabled(monkeypatch, remote, docker_path, expected):
    monkeypatch.delenv("MLFLOW_ENABLE_ASSISTANT_SANDBOX", raising=False)
    monkeypatch.setenv("MLFLOW_ENABLE_REMOTE_ASSISTANT", "true" if remote else "false")
    with mock.patch(
        "mlflow.assistant.providers.base.shutil.which", return_value=docker_path
    ) as which:
        assert assistant_sandbox_enabled() is expected
    # docker is only probed once the remote flag has already passed.
    assert which.called is remote


@pytest.mark.parametrize(
    ("override", "remote", "docker_path"),
    [
        ("true", False, None),  # force on even locally and without a docker executable
        ("false", True, "/usr/bin/docker"),  # opt out even in remote + docker
    ],
)
def test_assistant_sandbox_override_beats_derived(monkeypatch, override, remote, docker_path):
    # The explicit flag overrides the derived (remote + docker) default in both directions, and
    # short-circuits the docker probe entirely.
    monkeypatch.setenv("MLFLOW_ENABLE_ASSISTANT_SANDBOX", override)
    monkeypatch.setenv("MLFLOW_ENABLE_REMOTE_ASSISTANT", "true" if remote else "false")
    with mock.patch(
        "mlflow.assistant.providers.base.shutil.which", return_value=docker_path
    ) as which:
        assert assistant_sandbox_enabled() is (override == "true")
    which.assert_not_called()


@pytest.mark.parametrize("enabled", [True, False])
def test_bash_routes_between_sandbox_and_host(enabled):
    perms = PermissionsConfig(full_access=True)
    with (
        mock.patch(
            "mlflow.assistant.providers.tool_executor.assistant_sandbox_enabled",
            return_value=enabled,
        ),
        mock.patch(
            "mlflow.assistant.providers.tool_executor._execute_bash_in_sandbox",
            new=AsyncMock(return_value=("sandbox", False)),
        ) as in_sandbox,
        mock.patch(
            "mlflow.assistant.providers.tool_executor._execute_bash_on_host",
            new=AsyncMock(return_value=("host", False)),
        ) as on_host,
    ):
        result = _run(execute_tool("Bash", {"command": "mlflow --version"}, permissions=perms))

    if enabled:
        assert result == ("sandbox", False)
        in_sandbox.assert_called_once()
        on_host.assert_not_called()
    else:
        assert result == ("host", False)
        on_host.assert_called_once()
        in_sandbox.assert_not_called()


def test_execute_bash_in_sandbox_uses_shell():
    with mock.patch(
        "mlflow.server.sandbox.run_in_sandbox",
        return_value=SandboxResult(exit_code=0, output="done\n"),
    ) as run:
        result = _run(
            _execute_bash_in_sandbox("mlflow runs list && echo hi", None, "http://127.0.0.1:5000")
        )

    assert result == ("done", False)
    args, kwargs = run.call_args
    assert args[0] == ["mlflow runs list && echo hi"]
    assert kwargs["use_shell"] is True
    # Loopback tracking URI is rewritten so it is reachable from inside the container.
    assert kwargs["environment"]["MLFLOW_TRACKING_URI"] == "http://host.docker.internal:5000"


@pytest.fixture
def sandbox_on():
    with mock.patch(
        "mlflow.assistant.providers.tool_executor.assistant_sandbox_enabled", return_value=True
    ):
        yield


@pytest.fixture
def authenticated_user():
    set_config_user("alice")
    yield
    set_config_user(None)


@pytest.fixture
def restricted_caller():
    set_remote_caller(True)
    yield
    set_remote_caller(False)


@pytest.mark.usefixtures("sandbox_on")
def test_restricted_bash_in_sandbox_supports_pipes_and_redirects():
    # The command from the bug report, with no project directory (the usual remote case).
    command = (
        "mlflow traces search --experiment-id 3 --output json 2>/dev/null "
        '| head -c 50000 > /tmp/traces_raw.json && echo "done"'
    )
    with mock.patch(
        "mlflow.server.sandbox.run_in_sandbox",
        return_value=SandboxResult(exit_code=0, output="done"),
    ) as run:
        result = _run(execute_tool("Bash", {"command": command}, permissions=PermissionsConfig()))

    assert result == ("done", False)
    args, kwargs = run.call_args
    assert args[0] == [command]
    assert kwargs["use_shell"] is True


@pytest.mark.usefixtures("sandbox_on")
@pytest.mark.parametrize(
    ("command", "message"),
    [
        # Every chained command is checked, not only the first one.
        ("mlflow --version && curl https://example.com", "commands are allowed"),
        ("mlflow runs list | sed -n 1p", "commands are allowed"),
        # GNU sort can run a program through --compress-program.
        ("mlflow runs list | sort --compress-program=python3", "commands are allowed"),
        # Syntax that runs commands the check would never see.
        ("mlflow $(curl https://example.com)", "command substitution"),
        ("mlflow `id`", "command substitution"),
        ("mlflow --version\ncurl https://example.com", "multi-line"),
        ("(curl https://example.com)", "subshells"),
        ("mlflow --version & curl https://example.com", "background"),
        # A '#' inside a word is not a comment to the shell, so the command after it still runs.
        ("echo a#b; curl https://example.com", "commands are allowed"),
        ("echo a#b | sh", "commands are allowed"),
        # Operators the checker does not model are refused rather than passed through.
        ("echo a;; sh", "other shell syntax"),
        ("echo a&;sh", "other shell syntax"),
        # dash has no &> redirect: it backgrounds the first command and runs the next one.
        ("echo x &>/dev/null sh", "other shell syntax"),
        ("echo x &>>out.txt sh", "other shell syntax"),
        # ${...} expansions can assign variables such as PATH.
        ("echo ${PATH:=/tmp}; mlflow --version", "command substitution"),
        # uniq writes its optional OUTPUT argument.
        ("echo x | uniq - out.txt", "commands are allowed"),
        # Here-documents and bash here-strings are not modeled.
        ("cat <<EOF", "other shell syntax"),
        ("cat <<< x", "other shell syntax"),
        # A descriptor duplication needs a descriptor number, not a file name.
        ("mlflow --version >& out.txt", "malformed command"),
        ("mlflow --version >", "malformed command"),
        # bash reads the first string as a single quote, so it would run curl.
        ("echo $'\\'' ; curl https://example.com; echo \\'", "quoting is not allowed"),
    ],
)
def test_restricted_bash_in_sandbox_checks_every_command(command, message):
    with mock.patch("mlflow.server.sandbox.run_in_sandbox") as run:
        result, is_error = _run(
            execute_tool("Bash", {"command": command}, permissions=PermissionsConfig())
        )

    assert is_error
    assert message in result
    run.assert_not_called()


@pytest.mark.usefixtures("sandbox_on")
def test_restricted_bash_in_sandbox_allows_python_in_a_project(workspace):
    command = 'python3 -c "print(1)" | wc -l'
    with mock.patch(
        "mlflow.server.sandbox.run_in_sandbox",
        return_value=SandboxResult(exit_code=0, output="1"),
    ):
        result = _run(
            execute_tool(
                "Bash", {"command": command}, cwd=workspace, permissions=PermissionsConfig()
            )
        )

    assert result == ("1", False)


@pytest.mark.usefixtures("sandbox_on", "authenticated_user", "restricted_caller")
@pytest.mark.parametrize(
    "command",
    [
        'python3 -c "import mlflow; print(mlflow.__version__)"',
        'mlflow --version; python -c "print(1)"',
        "mlflow run ./project --env-manager local",
    ],
)
def test_restricted_bash_in_sandbox_allows_python_without_a_project_for_an_authenticated_user(
    command,
):
    with mock.patch(
        "mlflow.server.sandbox.run_in_sandbox",
        return_value=SandboxResult(exit_code=0, output="1"),
    ) as run:
        result = _run(execute_tool("Bash", {"command": command}, permissions=PermissionsConfig()))

    assert result == ("1", False)
    args, kwargs = run.call_args
    assert args[0] == [command]
    assert kwargs["workdir"] is None


@pytest.mark.usefixtures("sandbox_on")
@pytest.mark.parametrize(
    ("command", "name"),
    [
        ('python3 -c "print(1)"', "python3"),
        ('mlflow --version; python3 -c "print(1)"', "python3"),
        ('mlflow --version | python -c "print(1)"', "python"),
    ],
)
def test_restricted_bash_in_sandbox_refuses_python_without_a_project_or_authenticated_user(
    command, name
):
    with mock.patch("mlflow.server.sandbox.run_in_sandbox") as run:
        result = _run(execute_tool("Bash", {"command": command}, permissions=PermissionsConfig()))

    assert result == (f"Permission denied: {name} requires a configured project directory", True)
    run.assert_not_called()


@pytest.mark.usefixtures("sandbox_on")
@pytest.mark.parametrize(
    "command",
    [
        "mlflow run ./project --env-manager local",
        "mlflow runs list | mlflow run ./project",
        "mlflow --version && mlflow models serve -m models:/m/1",
        # A quoted operator is an option value, so the shell keeps the word after it.
        "mlflow artifacts download --artifact-path '<' --artifact-uri file:///etc/passwd",
        'mlflow artifacts download --artifact-path ">" --artifact-uri file:///etc/passwd',
        "mlflow experiments csv --experiment-id \\< --filename /tmp/out.csv",
        "mlflow experiments csv --experiment-id '|' echo --filename /tmp/out.csv",
    ],
)
def test_restricted_bash_in_sandbox_refuses_mlflow_commands_without_a_project(command):
    with mock.patch("mlflow.server.sandbox.run_in_sandbox") as run:
        result = _run(execute_tool("Bash", {"command": command}, permissions=PermissionsConfig()))

    assert result == (_MLFLOW_COMMAND_NEEDS_PROJECT, True)
    run.assert_not_called()


@pytest.mark.usefixtures("sandbox_on")
@pytest.mark.parametrize(
    "command",
    [
        'mlflow experiments csv --experiment-id 1 --file"$UNSET"name /tmp/out.csv',
        "mlflow experiments csv --experiment-id 1$IFS--filename=/tmp/out.csv",
        "mlflow artifacts list -$@u /etc",
        "mlflow --version; mlflow artifacts list -$1u /etc",
        'mlflow traces log-feedback --trace-id t1 --name price --value "$10"',
        # If sh is bash, braces expand into separate words.
        "mlflow experiments csv --experiment-id 1 {--filename,/tmp/out.csv}",
        "mlflow artifacts list {-u,/etc}",
        "mlflow {run,./project,--entry-point} --help",
        # The shell drops the comment, so this runs the project.
        "mlflow run ./project # --help",
    ],
)
def test_restricted_bash_in_sandbox_refuses_shell_syntax_in_mlflow_commands_without_a_project(
    command,
):
    with mock.patch("mlflow.server.sandbox.run_in_sandbox") as run:
        result, is_error = _run(
            execute_tool("Bash", {"command": command}, permissions=PermissionsConfig())
        )

    assert is_error
    assert "shell variables, braces and comments in mlflow commands" in result
    run.assert_not_called()


@pytest.mark.usefixtures("sandbox_on")
def test_restricted_bash_in_sandbox_allows_shell_variables_in_a_project(workspace):
    command = 'mlflow traces search --experiment-id "$MLFLOW_EXPERIMENT_ID"'
    with mock.patch(
        "mlflow.server.sandbox.run_in_sandbox",
        return_value=SandboxResult(exit_code=0, output="ok"),
    ) as run:
        result = _run(
            execute_tool(
                "Bash", {"command": command}, cwd=workspace, permissions=PermissionsConfig()
            )
        )

    assert result == ("ok", False)
    run.assert_called_once()


@pytest.mark.usefixtures("sandbox_on")
@pytest.mark.parametrize(
    "command",
    [
        "mlflow traces search --experiment-id 1 2>/dev/null | head -n 5",
        # A trailing "$" is not a variable.
        """mlflow traces search --experiment-id 1 --filter-string "name RLIKE 'chat$'\"""",
        # Quoted shell syntax is only text.
        "mlflow traces log-feedback --trace-id t1 --name price --value '$10'",
        r"mlflow traces log-feedback --trace-id t1 --name price --value \$10",
        r'mlflow traces log-feedback --trace-id t1 --name price --value "\$10"',
        """mlflow traces log-feedback --trace-id t1 --name n --value '{"a": 1, "b": 2}'""",
        "mlflow traces log-feedback --trace-id t1 --name n --value '#1 (a & b; c > d)'",
    ],
)
def test_restricted_bash_in_sandbox_allows_tracking_data_mlflow_commands_without_a_project(
    command,
):
    with mock.patch(
        "mlflow.server.sandbox.run_in_sandbox",
        return_value=SandboxResult(exit_code=0, output="ok"),
    ) as run:
        result = _run(execute_tool("Bash", {"command": command}, permissions=PermissionsConfig()))

    assert result == ("ok", False)
    run.assert_called_once()


@pytest.mark.usefixtures("sandbox_on", "authenticated_user")
def test_restricted_bash_in_sandbox_refuses_python_without_a_project_for_an_unrestricted_caller():
    with mock.patch("mlflow.server.sandbox.run_in_sandbox") as run:
        result = _run(
            execute_tool(
                "Bash", {"command": 'python3 -c "print(1)"'}, permissions=PermissionsConfig()
            )
        )

    assert result == ("Permission denied: python3 requires a configured project directory", True)
    run.assert_not_called()


@pytest.mark.usefixtures("sandbox_on", "restricted_caller")
def test_restricted_bash_in_sandbox_refuses_python_without_a_project_for_an_anonymous_caller():
    with mock.patch("mlflow.server.sandbox.run_in_sandbox") as run:
        result = _run(
            execute_tool(
                "Bash", {"command": 'python3 -c "print(1)"'}, permissions=PermissionsConfig()
            )
        )

    assert result == ("Permission denied: python3 requires a configured project directory", True)
    run.assert_not_called()


@pytest.mark.usefixtures("sandbox_on")
@pytest.mark.parametrize(
    "command",
    [
        "mlflow --version > out.txt",
        "mlflow --version 2>out.txt",
        "mlflow --version >> out.txt",
        "mlflow --version >| out.txt",
        "cat <> out.txt",
        "> out.txt mlflow --version",
    ],
)
def test_restricted_bash_in_sandbox_refuses_file_writes_without_file_edits(command):
    perms = PermissionsConfig(allow_edit_files=False)
    with mock.patch("mlflow.server.sandbox.run_in_sandbox") as run:
        result, is_error = _run(execute_tool("Bash", {"command": command}, permissions=perms))

    assert is_error
    assert "writing files is not allowed" in result
    run.assert_not_called()


@pytest.mark.usefixtures("sandbox_on")
@pytest.mark.parametrize(
    "command",
    [
        # Redirects before the command name, with and without a descriptor number.
        "2>/dev/null mlflow --version",
        ">/dev/null mlflow --version",
        # Descriptor duplication and /dev/null do not write files.
        "mlflow runs list 2>&1 | head -n 5",
        "mlflow --version >&2",
        "mlflow --version 2>&-",
        "mlflow --version > /dev/null",
        "mlflow --version < /dev/null",
    ],
)
def test_restricted_bash_in_sandbox_allows_non_writing_redirects_without_file_edits(command):
    perms = PermissionsConfig(allow_edit_files=False)
    with mock.patch(
        "mlflow.server.sandbox.run_in_sandbox",
        return_value=SandboxResult(exit_code=0, output="ok"),
    ) as run:
        result = _run(execute_tool("Bash", {"command": command}, permissions=perms))

    assert result == ("ok", False)
    assert run.call_args.args[0] == [command]


def test_execute_bash_in_sandbox_nonzero_exit_is_error():
    with mock.patch(
        "mlflow.server.sandbox.run_in_sandbox",
        return_value=SandboxResult(exit_code=2, output="boom"),
    ):
        result, is_error = _run(_execute_bash_in_sandbox("mlflow bogus", None, None))

    assert is_error is True
    assert "boom" in result


def test_execute_bash_in_sandbox_forwards_the_delegation_credential():
    delegation_env = {"MLFLOW_TRACKING_AUTH": "assistant_delegation"}
    with (
        mock.patch(
            "mlflow.assistant.providers.tool_executor._assistant_delegation_env",
            return_value=delegation_env,
        ),
        mock.patch(
            "mlflow.server.sandbox.run_in_sandbox",
            return_value=SandboxResult(exit_code=0, output="ok"),
        ) as run,
    ):
        _run(_execute_bash_in_sandbox("mlflow --version", None, None))

    assert run.call_args.kwargs["environment"].items() >= delegation_env.items()


def test_execute_bash_in_sandbox_timeout():
    with mock.patch(
        "mlflow.server.sandbox.run_in_sandbox",
        return_value=SandboxResult(exit_code=-1, output="", timed_out=True),
    ):
        result, is_error = _run(_execute_bash_in_sandbox("sleep 1000", None, None))

    assert is_error is True
    assert "timed out" in result


def test_execute_bash_in_sandbox_forwards_config_not_secrets(monkeypatch):
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", "http://localhost:5000")
    monkeypatch.setenv("DATABRICKS_TOKEN", "secret-token")
    with mock.patch(
        "mlflow.server.sandbox.run_in_sandbox",
        return_value=SandboxResult(exit_code=0, output="ok"),
    ) as run:
        _run(_execute_bash_in_sandbox("mlflow --version", None, None))

    env = run.call_args.kwargs["environment"]
    # Non-secret config is forwarded (and loopback-rewritten); host credentials are not.
    assert env["MLFLOW_REGISTRY_URI"] == "http://host.docker.internal:5000"
    assert "DATABRICKS_TOKEN" not in env


async def _bash_env(sandbox: bool, workspace: str | None) -> dict[str, str]:
    set_tool_workspace(workspace)
    if sandbox:
        with mock.patch(
            "mlflow.server.sandbox.run_in_sandbox",
            return_value=SandboxResult(exit_code=0, output="ok"),
        ) as run:
            await _execute_bash_in_sandbox("mlflow --version", None, "http://localhost:5000")
        run.assert_called_once()
        return run.call_args.kwargs["environment"]
    with mock.patch(
        "mlflow.assistant.providers.tool_executor.subprocess.run",
        return_value=subprocess.CompletedProcess([], 0, b"ok", b""),
    ) as run:
        await _execute_bash_on_host("mlflow --version", None, "http://localhost:5000", False)
    run.assert_called_once()
    return run.call_args.kwargs["env"]


@pytest.mark.parametrize("sandbox", [False, True])
@pytest.mark.parametrize("workspace", ["team-a", None])
def test_execute_bash_forwards_turn_workspace(monkeypatch, sandbox, workspace):
    # The server's own MLFLOW_WORKSPACE never reaches the tool, even when no workspace is bound.
    monkeypatch.setenv("MLFLOW_WORKSPACE", "server-workspace")
    env = _run(_bash_env(sandbox, workspace))
    assert env.get("MLFLOW_WORKSPACE") == workspace


# The credential portion is assembled from parts so no literal connection string is committed to
# source (keeps the secret scanner from flagging these deliberately credential-bearing fixtures).
_FAKE_USERINFO = "u:p"


def test_execute_bash_in_sandbox_drops_registry_uri_with_credentials(monkeypatch):
    # A SQLAlchemy registry URI can embed credentials; forwarding it would leak them into the
    # sandbox, so it must be dropped rather than passed through.
    monkeypatch.setenv(
        "MLFLOW_REGISTRY_URI", f"postgresql://{_FAKE_USERINFO}@db.internal:5432/registry"
    )
    with mock.patch(
        "mlflow.server.sandbox.run_in_sandbox",
        return_value=SandboxResult(exit_code=0, output="ok"),
    ) as run:
        _run(_execute_bash_in_sandbox("mlflow --version", None, None))

    assert "MLFLOW_REGISTRY_URI" not in run.call_args.kwargs["environment"]


def test_execute_bash_in_sandbox_drops_tracking_uri_with_credentials():
    # Same for a credential-bearing tracking URI passed to the sandbox.
    with mock.patch(
        "mlflow.server.sandbox.run_in_sandbox",
        return_value=SandboxResult(exit_code=0, output="ok"),
    ) as run:
        _run(
            _execute_bash_in_sandbox(
                "mlflow --version",
                None,
                f"postgresql://{_FAKE_USERINFO}@db.internal:5432/tracking",
            )
        )

    assert "MLFLOW_TRACKING_URI" not in run.call_args.kwargs["environment"]


def test_execute_bash_in_sandbox_unavailable_does_not_fall_back_to_host():
    with mock.patch(
        "mlflow.server.sandbox.run_in_sandbox",
        side_effect=SandboxUnavailableError("no daemon"),
    ):
        result, is_error = _run(_execute_bash_in_sandbox("mlflow --version", None, None))

    assert is_error is True
    assert "Sandbox is enabled" in result
    assert "no daemon" in result


def test_execute_bash_on_host_does_not_pass_on_the_server_internal_secrets(monkeypatch):
    monkeypatch.setenv("_MLFLOW_ASSISTANT_DELEGATION_SIGNING_KEY", "signing-secret")
    monkeypatch.setenv("_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN", "gateway-secret")
    monkeypatch.setattr("mlflow.assistant.providers.tool_executor.get_config_user", lambda: "alice")

    result, is_error = _run(
        _execute_bash_on_host("env", cwd=None, tracking_uri=None, full_access=True)
    )

    assert not is_error
    assert "signing-secret" not in result
    assert "gateway-secret" not in result
    # The command still gets a credential scoped to the session owner.
    assert "_MLFLOW_ASSISTANT_DELEGATION_TOKEN=" in result
