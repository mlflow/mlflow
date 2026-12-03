import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.agent.setup_sh_test_utils import run_interactive

# These tests drive the interactive wizard through a POSIX pseudo-terminal (`pty`), which is
# unavailable on Windows.
pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="setup.sh wizard tests require a POSIX pseudo-terminal"
)

SETUP_SCRIPT = Path(__file__).parents[2] / "mlflow" / "agent" / "setup" / "setup.sh"


def _write_mock_databricks_cli(path: Path) -> None:
    """Create a response-driven stand-in for the external Databricks CLI process.

    The setup wizard runs in a child shell, so Python mocks cannot intercept its
    `databricks` commands. This executable reads command-prefix responses supplied by
    each test, records every invocation, and fails on commands the test did not declare.

    Args:
        path: Location where the executable should be written.
    """
    path.write_text(
        f"#!{sys.executable}\n"
        + r"""import fcntl
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
calls_path = Path(os.environ["DATABRICKS_TEST_CALLS"])
with calls_path.open("a") as calls:
    calls.write(json.dumps({
        "args": args,
        "host": os.environ.get("DATABRICKS_HOST"),
        "profile": os.environ.get("DATABRICKS_CONFIG_PROFILE"),
    }) + "\n")

if "--host" in args and args[:2] != ["auth", "login"]:
    print(f"unknown flag: --host for {' '.join(args[:2])}", file=sys.stderr)
    raise SystemExit(2)

routes = json.loads(Path(os.environ["DATABRICKS_TEST_ROUTES"]).read_text())
state_path = Path(os.environ["DATABRICKS_TEST_STATE"])

for index, route in enumerate(routes):
    prefix = route["args"]
    if args[: len(prefix)] != prefix:
        continue

    responses = route.get("responses", [route])
    # Killing a background loader in setup.sh stops only its subshell, so a previous mock
    # can still be updating the state when the next one starts. Serialize the update and
    # replace the file atomically so a reader never sees it truncated.
    with open(f"{state_path}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        response_index = state.get(str(index), 0)
        state[str(index)] = response_index + 1
        tmp_path = state_path.with_name(f"{state_path.name}.tmp")
        tmp_path.write_text(json.dumps(state))
        tmp_path.replace(state_path)
    response = responses[min(response_index, len(responses) - 1)]

    if stdout := response.get("stdout"):
        print(stdout)
    if stderr := response.get("stderr"):
        print(stderr, file=sys.stderr)
    raise SystemExit(response.get("returncode", 0))

print(f"Unexpected Databricks CLI invocation: {' '.join(args)}", file=sys.stderr)
raise SystemExit(2)
"""
    )
    path.chmod(0o755)


@dataclass
class DatabricksTestConfig:
    """Filesystem paths and environment for a Databricks setup test."""

    project: Path
    env: dict[str, str]
    calls_path: Path
    prompt_path: Path
    routes_path: Path


@pytest.fixture
def databricks_config(tmp_path: Path) -> DatabricksTestConfig:
    """Create an isolated project and external command configuration.

    Args:
        tmp_path: Pytest-managed directory for the project, commands, and recorded data.

    Returns:
        Paths and environment for running the setup script against declared CLI responses.
    """
    project = tmp_path / "project"
    project.mkdir()
    subprocess.run(["git", "init", "--quiet"], cwd=project, check=True)

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _write_mock_databricks_cli(fake_bin / "databricks")

    prompt_path = tmp_path / "agent-prompt.txt"
    codex = fake_bin / "codex"
    codex.write_text('#!/bin/sh\nprintf \'%s\' "$1" > "$MLFLOW_TEST_PROMPT_PATH"\n')
    codex.chmod(0o755)

    calls_path = tmp_path / "databricks-calls.jsonl"
    calls_path.touch()
    routes_path = tmp_path / "databricks-routes.json"
    config_path = tmp_path / "databrickscfg"
    config_path.write_text("[DEFAULT]\nhost = https://workspace.example.com\n")
    env = os.environ.copy()
    for name in (
        "DATABRICKS_CONFIG_PROFILE",
        "DATABRICKS_HOST",
        "MLFLOW_TRACKING_URI",
        "_MLFLOW_TESTING_TELEMETRY",
    ):
        env.pop(name, None)
    env.update({
        "DATABRICKS_CONFIG_FILE": str(config_path),
        "DATABRICKS_TEST_CALLS": str(calls_path),
        "DATABRICKS_TEST_ROUTES": str(routes_path),
        "DATABRICKS_TEST_STATE": str(tmp_path / "databricks-state.json"),
        "HOME": str(tmp_path / "home"),
        "MLFLOW_TEST_PROMPT_PATH": str(prompt_path),
        "NO_COLOR": "1",
        "PATH": os.pathsep.join([str(fake_bin), "/usr/bin", "/bin", "/usr/sbin", "/sbin"]),
        "TERM": "dumb",
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
    })
    return DatabricksTestConfig(project, env, calls_path, prompt_path, routes_path)


def _base_routes(
    *,
    token_responses: list[dict[str, object]] | None = None,
    current_user: str | None = None,
):
    """Return responses for CLI setup, profile discovery, and authentication checks.

    Args:
        token_responses: Sequential responses for authentication checks. The final
            response is reused if the command is called additional times.
        current_user: User identity encoded in the mock OAuth token, if any.

    Returns:
        Route declarations consumed by the mock Databricks CLI.
    """
    if token_responses is None:
        token_stdout = (
            '{"access_token":"header.eyJzdWIiOiJ0ZXN0QGV4YW1wbGUuY29tIn0.signature"}'
            if current_user == "test@example.com"
            else "{}"
        )
        token_responses = [{"stdout": token_stdout}]

    return [
        {
            "args": ["auth", "profiles"],
            "stdout": "Name Host Valid\nDEFAULT https://workspace.example.com YES",
        },
        {
            "args": ["auth", "token"],
            "responses": token_responses,
        },
    ]


def _new_experiment_routes(
    *,
    catalog_json: str,
    schema_json: str,
    catalog: str,
    schema: str,
):
    """Return responses used to create an experiment and its UC trace destination.

    Args:
        catalog_json: Response from listing Unity Catalog catalogs.
        schema_json: Response from listing schemas in the selected catalog.
        catalog: Catalog returned after creating the trace destination.
        schema: Schema returned after creating the trace destination.

    Returns:
        Route declarations consumed by the mock Databricks CLI.
    """
    return [
        {"args": ["experiments", "get-by-name"], "returncode": 1},
        {"args": ["experiments", "create-experiment"], "stdout": '{"experiment_id":"new-id"}'},
        {"args": ["experiments", "set-experiment-tag"], "stdout": "{}"},
        {"args": ["catalogs", "list"], "stdout": catalog_json},
        {"args": ["schemas", "list"], "stdout": schema_json},
        {
            "args": ["api", "post", "/api/5.0/mlflow/tracing/locations"],
            "stdout": json.dumps({
                "catalog_name": catalog,
                "schema_name": schema,
                "table_prefix": "new-id",
            }),
        },
        {
            "args": [
                "api",
                "post",
                "/api/5.0/mlflow/experiments/new-id/trace-location:link",
            ],
            "stdout": "{}",
        },
    ]


def _set_routes(config: DatabricksTestConfig, routes: list[dict[str, object]]) -> None:
    """Write the CLI responses for one setup invocation.

    Args:
        config: Test configuration containing the route file path.
        routes: Ordered command-prefix routes and their responses.
    """
    config.routes_path.write_text(json.dumps(routes))


def _read_calls(config: DatabricksTestConfig) -> list[list[str]]:
    """Read Databricks CLI argument arrays recorded during setup.

    Args:
        config: Test configuration containing the call log path.

    Returns:
        One argument array for each Databricks CLI invocation.
    """
    return [invocation["args"] for invocation in _read_invocations(config)]


def _read_invocations(config: DatabricksTestConfig) -> list[dict[str, object]]:
    """Read CLI arguments and Databricks selector environment variables.

    Args:
        config: Test configuration containing the call log path.

    Returns:
        One invocation record for each Databricks CLI command.
    """
    return [json.loads(line) for line in config.calls_path.read_text().splitlines()]


def _run_setup(config: DatabricksTestConfig, *args: str) -> subprocess.CompletedProcess[str]:
    """Run the setup script non-interactively against configured CLI responses.

    Args:
        config: Test configuration containing the project and process environment.
        args: Command-line arguments forwarded to the setup script.

    Returns:
        Completed setup process with captured output.
    """
    return subprocess.run(
        [str(SETUP_SCRIPT), *args],
        cwd=config.project,
        env=config.env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def _experiment_json(*, trace_destination: str | None) -> str:
    """Build a get-experiment response with optional UC trace storage.

    Args:
        trace_destination: Existing `catalog.schema.table_prefix`, or None for workspace storage.

    Returns:
        Serialized Databricks get-experiment response.
    """
    tags = []
    if trace_destination:
        tags.append({
            "key": "mlflow.experiment.databricksTraceDestinationPath",
            "value": trace_destination,
        })
    return json.dumps({
        "experiment": {
            "experiment_id": "existing-id",
            "name": "/Users/test/existing",
            "tags": tags,
        }
    })


def _json_body(call: list[str]) -> dict[str, object]:
    """Parse the JSON value following a Databricks CLI `--json` flag.

    Args:
        call: Recorded Databricks CLI argument array.

    Returns:
        Parsed JSON request body.
    """
    return json.loads(call[call.index("--json") + 1])


@pytest.mark.parametrize("warehouse_id", [None, "warehouse-1"])
@pytest.mark.timeout(30)
def test_interactive_databricks_setup_creates_uc_experiment(
    databricks_config: DatabricksTestConfig,
    warehouse_id: str | None,
):
    _set_routes(
        databricks_config,
        _base_routes(current_user="test@example.com")
        + _new_experiment_routes(
            catalog_json='{"catalogs":[{"name":"test_catalog"}]}',
            schema_json='{"schemas":[{"name":"test_schema"}]}',
            catalog="test_catalog",
            schema="test_schema",
        ),
    )
    command = [str(SETUP_SCRIPT)]
    if warehouse_id:
        command.extend(["--warehouse-id", warehouse_id])

    exit_code, output = run_interactive(
        command,
        databricks_config.project,
        databricks_config.env,
        [
            ("DEFAULT    workspace.example.com", b"\r"),
            ("test_catalog", b"\x1b[B\r"),
            ("test_schema", b"\x1b[B\r"),
        ],
    )

    assert exit_code == 0, output
    assert "Where should MLflow store traces?" not in output
    assert "Choose a coding agent" not in output
    assert "Choose an MLflow experiment" not in output
    assert "New experiment path" not in output
    assert "Choose a SQL warehouse" not in output
    assert "Enter a warehouse ID" not in output
    calls = _read_calls(databricks_config)
    create_experiment_call = next(
        call for call in calls if call[:2] == ["experiments", "create-experiment"]
    )
    assert re.fullmatch(
        r"/Users/test@example\.com/project-\d{8}-\d{6}-\d+", create_experiment_call[2]
    )
    assert not any(call[:2] == ["experiments", "get-by-name"] for call in calls)
    assert not any(call[:2] == ["current-user", "me"] for call in calls)
    assert not any(call[:2] == ["warehouses", "list"] for call in calls)
    assert any(call[:2] == ["catalogs", "list"] for call in calls)
    assert any(call[:3] == ["schemas", "list", "test_catalog"] for call in calls)
    prompt = databricks_config.prompt_path.read_text()
    assert "- Experiment ID: new-id" in prompt
    assert 'experiment_id="new-id"' in prompt
    assert 'catalog_name="test_catalog"' in prompt
    assert 'schema_name="test_schema"' in prompt
    assert 'table_prefix="new-id"' in prompt
    if warehouse_id:
        create_call = next(
            call
            for call in calls
            if call[:3] == ["api", "post", "/api/5.0/mlflow/tracing/locations"]
        )
        assert _json_body(create_call) == {
            "uc_table_prefix": {
                "catalog_name": "test_catalog",
                "schema_name": "test_schema",
                "table_prefix": "new-id",
            },
            "sql_warehouse_id": warehouse_id,
        }
        assert any(
            call[:3] == ["api", "post", "/api/5.0/mlflow/experiments/new-id/trace-location:link"]
            for call in calls
        )
        assert "- Unity Catalog trace destination: test_catalog.test_schema.new-id" in prompt
        assert f"MLFLOW_TRACING_SQL_WAREHOUSE_ID={warehouse_id}" in prompt
    else:
        assert not any(call[:2] == ["api", "post"] for call in calls)
        assert "- Unity Catalog destination to configure: test_catalog.test_schema.new-id" in prompt
        assert "Discover available SQL warehouses" in prompt
        assert "MLFLOW_TRACING_SQL_WAREHOUSE_ID" in prompt
        assert "trace_location=UnityCatalog(" in prompt


@pytest.mark.timeout(30)
def test_experiment_name_flag_reuses_existing_experiment(
    databricks_config: DatabricksTestConfig,
):
    _set_routes(
        databricks_config,
        _base_routes()
        + [
            {
                "args": ["experiments", "get-by-name"],
                "stdout": _experiment_json(trace_destination=None),
            }
        ],
    )

    result = _run_setup(
        databricks_config,
        "--profile",
        "DEFAULT",
        "--experiment-name",
        "/Users/test/existing",
        "--agent",
        "codex",
    )

    assert result.returncode == 0, result.stderr
    calls = _read_calls(databricks_config)
    get_by_name_call = next(call for call in calls if call[:2] == ["experiments", "get-by-name"])
    assert get_by_name_call[2] == "/Users/test/existing"
    assert not any(call[:2] == ["experiments", "create-experiment"] for call in calls)
    assert not any(call[:2] == ["current-user", "me"] for call in calls)
    assert "- Experiment ID: existing-id" in databricks_config.prompt_path.read_text()


@pytest.mark.parametrize("warehouse_id", [None, "warehouse-1"])
@pytest.mark.timeout(30)
def test_existing_uc_experiment_preserves_destination_without_relinking(
    databricks_config: DatabricksTestConfig,
    warehouse_id: str | None,
):
    _set_routes(
        databricks_config,
        _base_routes()
        + [
            {
                "args": ["experiments", "get-experiment"],
                "stdout": _experiment_json(trace_destination="catalog.schema.custom-prefix"),
            },
        ],
    )
    args = ["--profile", "DEFAULT", "--experiment-id", "existing-id", "--agent", "codex"]
    if warehouse_id:
        args.extend(["--warehouse-id", warehouse_id])

    result = _run_setup(databricks_config, *args)

    assert result.returncode == 0, result.stderr
    calls = _read_calls(databricks_config)
    assert not any(call[:2] == ["api", "post"] for call in calls)
    assert not any(call[:2] == ["warehouses", "list"] for call in calls)
    assert not any(call[:2] == ["experiments", "create-experiment"] for call in calls)
    assert not any(call[:2] == ["catalogs", "list"] for call in calls)
    get_experiment_call = next(
        call for call in calls if call[:2] == ["experiments", "get-experiment"]
    )
    assert get_experiment_call[2] == "existing-id"
    prompt = databricks_config.prompt_path.read_text()
    assert "- Unity Catalog trace destination: catalog.schema.custom-prefix" in prompt
    assert 'table_prefix="custom-prefix"' in prompt
    if warehouse_id:
        assert f"MLFLOW_TRACING_SQL_WAREHOUSE_ID={warehouse_id}" in prompt
    else:
        assert "Discover available SQL warehouses" in prompt
        assert "MLFLOW_TRACING_SQL_WAREHOUSE_ID" in prompt


@pytest.mark.timeout(30)
def test_default_experiment_name_uses_current_user_api_when_token_has_no_identity(
    databricks_config: DatabricksTestConfig,
):
    _set_routes(
        databricks_config,
        _base_routes()
        + [{"args": ["current-user", "me"], "stdout": '{"userName":"test@example.com"}'}]
        + _new_experiment_routes(
            catalog_json='{"catalogs":[]}',
            schema_json='{"schemas":[]}',
            catalog="test_catalog",
            schema="test_schema",
        ),
    )

    result = _run_setup(
        databricks_config,
        "--profile",
        "DEFAULT",
        "--uc-schema",
        "test_catalog.test_schema",
        "--agent",
        "codex",
    )

    assert result.returncode == 0, result.stderr
    calls = _read_calls(databricks_config)
    assert any(call[:2] == ["current-user", "me"] for call in calls)
    assert not any(call[:2] == ["experiments", "get-by-name"] for call in calls)
    create_experiment_call = next(
        call for call in calls if call[:2] == ["experiments", "create-experiment"]
    )
    assert re.fullmatch(
        r"/Users/test@example\.com/project-\d{8}-\d{6}-\d+", create_experiment_call[2]
    )
    assert not any(call[:2] == ["warehouses", "list"] for call in calls)
    assert not any(call[:2] == ["api", "post"] for call in calls)
    prompt = databricks_config.prompt_path.read_text()
    assert "- Unity Catalog destination to configure: test_catalog.test_schema.new-id" in prompt


@pytest.mark.parametrize("current_user_response", [{"stdout": "{}"}, {"returncode": 1}])
@pytest.mark.timeout(30)
def test_default_experiment_requires_name_flag_when_current_user_is_unavailable(
    databricks_config: DatabricksTestConfig,
    current_user_response: dict[str, object],
):
    _set_routes(
        databricks_config,
        _base_routes() + [{"args": ["current-user", "me"], **current_user_response}],
    )

    result = _run_setup(
        databricks_config,
        "--profile",
        "DEFAULT",
        "--uc-schema",
        "test_catalog.test_schema",
        "--agent",
        "codex",
    )

    assert result.returncode != 0
    assert "--experiment-name" in result.stderr
    assert "--experiment-id" in result.stderr
    calls = _read_calls(databricks_config)
    assert any(call[:2] == ["current-user", "me"] for call in calls)
    assert not any(call[0] == "experiments" for call in calls)
    assert not databricks_config.prompt_path.exists()


@pytest.mark.timeout(30)
def test_existing_workspace_experiment_skips_uc_configuration(
    databricks_config: DatabricksTestConfig,
):
    _set_routes(
        databricks_config,
        _base_routes()
        + [
            {
                "args": ["experiments", "get-experiment"],
                "stdout": _experiment_json(trace_destination=None),
            }
        ],
    )

    result = _run_setup(
        databricks_config,
        "--profile",
        "DEFAULT",
        "--experiment-id",
        "existing-id",
        "--agent",
        "codex",
    )

    assert result.returncode == 0, result.stderr
    assert "Existing experiment uses workspace storage" in result.stderr
    calls = _read_calls(databricks_config)
    assert not any(call[:2] == ["warehouses", "list"] for call in calls)
    assert not any(call[:2] == ["api", "post"] for call in calls)
    assert "UnityCatalog" not in databricks_config.prompt_path.read_text()


@pytest.mark.timeout(30)
def test_authentication_fallback_uses_host_and_profile_flags(
    databricks_config: DatabricksTestConfig,
):
    _set_routes(
        databricks_config,
        _base_routes(token_responses=[{"returncode": 1}, {"stdout": "{}"}])
        + [
            {"args": ["auth", "login"], "stdout": "{}"},
            {
                "args": ["experiments", "get-experiment"],
                "stdout": _experiment_json(trace_destination=None),
            },
        ],
    )

    exit_code, output = run_interactive(
        [
            str(SETUP_SCRIPT),
            "--profile",
            "DEFAULT",
            "--experiment-id",
            "existing-id",
            "--agent",
            "codex",
        ],
        databricks_config.project,
        databricks_config.env,
        [],
    )

    assert exit_code == 0, output
    assert [
        "auth",
        "login",
        "--host",
        "https://workspace.example.com",
        "--profile",
        "DEFAULT",
    ] in _read_calls(databricks_config)


@pytest.mark.timeout(30)
def test_host_only_workspace_propagates_environment(databricks_config: DatabricksTestConfig):
    routes = _base_routes(token_responses=[{"returncode": 1}, {"stdout": "{}"}])
    routes[0]["stdout"] = "Name Host Valid\nDEFAULT https://other.example.com YES"
    _set_routes(
        databricks_config,
        routes
        + [
            {"args": ["auth", "login"], "stdout": "{}"},
            {
                "args": ["experiments", "get-experiment"],
                "stdout": _experiment_json(trace_destination=None),
            },
        ],
    )
    env = databricks_config.env | {"DATABRICKS_CONFIG_PROFILE": "AMBIENT"}

    exit_code, output = run_interactive(
        [
            str(SETUP_SCRIPT),
            "--workspace-url",
            "https://workspace.example.com",
            "--experiment-id",
            "existing-id",
            "--agent",
            "codex",
        ],
        databricks_config.project,
        env,
        [],
    )

    assert exit_code == 0, output
    invocations = _read_invocations(databricks_config)
    token_calls = [call for call in invocations if call["args"][:2] == ["auth", "token"]]
    assert token_calls
    assert all(call["host"] == "https://workspace.example.com" for call in token_calls)
    assert all(call["profile"] == "" for call in token_calls)
    login_call = next(call for call in invocations if call["args"][:2] == ["auth", "login"])
    assert login_call["args"] == [
        "auth",
        "login",
        "--host",
        "https://workspace.example.com",
    ]
    assert login_call["profile"] == ""
    experiment_call = next(
        call for call in invocations if call["args"][:2] == ["experiments", "get-experiment"]
    )
    assert experiment_call["host"] == "https://workspace.example.com"
    assert experiment_call["profile"] == ""


@pytest.mark.parametrize("warehouse_id", [None, "manual-warehouse"])
@pytest.mark.timeout(30)
def test_manual_uc_schema_entry(
    databricks_config: DatabricksTestConfig,
    warehouse_id: str | None,
):
    _set_routes(
        databricks_config,
        _base_routes()
        + _new_experiment_routes(
            catalog_json='{"catalogs":[]}',
            schema_json='{"schemas":[]}',
            catalog="manual_catalog",
            schema="manual_schema",
        ),
    )

    command = [
        str(SETUP_SCRIPT),
        "--profile",
        "DEFAULT",
        "--experiment-name",
        "/Users/test/manual",
        "--agent",
        "codex",
    ]
    if warehouse_id:
        command.extend(["--warehouse-id", warehouse_id])

    exit_code, output = run_interactive(
        command,
        databricks_config.project,
        databricks_config.env,
        [
            ("Enter catalog.schema", b"manual_catalog.manual_schema\r"),
        ],
    )

    assert exit_code == 0, output
    calls = _read_calls(databricks_config)
    get_by_name_call = next(call for call in calls if call[:2] == ["experiments", "get-by-name"])
    assert get_by_name_call[2] == "/Users/test/manual"
    create_experiment_call = next(
        call for call in calls if call[:2] == ["experiments", "create-experiment"]
    )
    assert create_experiment_call[2] == "/Users/test/manual"
    assert not any(call[:2] == ["warehouses", "list"] for call in calls)
    if warehouse_id:
        create_call = next(
            call
            for call in calls
            if call[:3] == ["api", "post", "/api/5.0/mlflow/tracing/locations"]
        )
        assert _json_body(create_call) == {
            "uc_table_prefix": {
                "catalog_name": "manual_catalog",
                "schema_name": "manual_schema",
                "table_prefix": "new-id",
            },
            "sql_warehouse_id": warehouse_id,
        }
    else:
        assert not any(call[:2] == ["api", "post"] for call in calls)
        prompt = databricks_config.prompt_path.read_text()
        assert (
            "Unity Catalog destination to configure: manual_catalog.manual_schema.new-id" in prompt
        )
        assert "Discover available SQL warehouses" in prompt
