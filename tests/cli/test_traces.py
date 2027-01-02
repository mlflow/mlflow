import contextlib
import copy
import io
import json
import logging
from unittest import mock

import pytest
from click.testing import CliRunner

from mlflow.cli.traces import commands
from mlflow.entities import (
    AssessmentSourceType,
    Expectation,
    MlflowExperimentLocation,
    Trace,
    TraceData,
    TraceInfo,
    TraceLocation,
    TraceLocationType,
    TraceState,
)
from mlflow.store.entities.paged_list import PagedList


@pytest.fixture(autouse=True)
def suppress_logging():
    """Suppress logging for all tests."""
    # Suppress logging
    original_root = logging.root.level
    original_mlflow = logging.getLogger("mlflow").level
    original_alembic = logging.getLogger("alembic").level

    logging.root.setLevel(logging.CRITICAL)
    logging.getLogger("mlflow").setLevel(logging.CRITICAL)
    logging.getLogger("alembic").setLevel(logging.CRITICAL)

    yield

    # Restore original logging levels
    logging.root.setLevel(original_root)
    logging.getLogger("mlflow").setLevel(original_mlflow)
    logging.getLogger("alembic").setLevel(original_alembic)


@pytest.fixture
def runner():
    """Provide a CLI runner for testing."""
    return CliRunner(catch_exceptions=False)


def test_commands_group_exists():
    assert commands.name == "traces"
    assert commands.help is not None


def test_search_command_params():
    search_cmd = next((cmd for cmd in commands.commands.values() if cmd.name == "search"), None)
    assert search_cmd is not None
    param_names = [p.name for p in search_cmd.params]
    assert "experiment_id" in param_names
    assert "filter_string" in param_names
    assert "max_results" in param_names
    assert "order_by" in param_names
    assert "page_token" in param_names
    assert "output" in param_names
    assert "extract_fields" in param_names


def test_get_command_params():
    get_cmd = next((cmd for cmd in commands.commands.values() if cmd.name == "get"), None)
    assert get_cmd is not None
    param_names = [p.name for p in get_cmd.params]
    assert "trace_id" in param_names
    assert "extract_fields" in param_names


@pytest.mark.parametrize(
    ("option", "value", "exit_code", "updated_values"),
    [
        ("--value", "Lyon", 0, ["Lyon"]),
        ("--value", "", 0, [""]),
        ("--metadata", '{"key":"value"}', 0, ["Paris"]),
        ("--rationale", "x", 2, []),
    ],
)
def test_update_assessment_on_expectation(runner, option, value, exit_code, updated_values):
    expectation = Expectation(name="answer", value="Paris")

    with (
        mock.patch(
            "mlflow.cli.traces.TracingClient.get_assessment", return_value=expectation
        ) as mock_get,
        mock.patch("mlflow.cli.traces.TracingClient.update_assessment") as mock_update,
    ):
        result = runner.invoke(
            commands,
            ["update-assessment", "--trace-id", "tr-1", "--assessment-id", "a-1", option, value],
        )

    assert result.exit_code == exit_code
    mock_get.assert_called_once_with("tr-1", "a-1")
    assert mock_update.call_count == len(updated_values)
    updated = [c.args[2] for c in mock_update.call_args_list]
    assert all(isinstance(assessment, Expectation) for assessment in updated)
    assert [assessment.value for assessment in updated] == updated_values


def test_assessment_source_type_choices():
    log_feedback_cmd = next(
        (cmd for cmd in commands.commands.values() if cmd.name == "log-feedback"), None
    )
    assert log_feedback_cmd is not None

    source_type_param = next(
        (param for param in log_feedback_cmd.params if param.name == "source_type"), None
    )
    assert source_type_param is not None
    assert AssessmentSourceType.HUMAN in source_type_param.type.choices
    assert AssessmentSourceType.LLM_JUDGE in source_type_param.type.choices
    assert AssessmentSourceType.CODE in source_type_param.type.choices


def test_search_command_with_fields(runner):
    trace_location = TraceLocation(
        type=TraceLocationType.MLFLOW_EXPERIMENT,
        mlflow_experiment=MlflowExperimentLocation(experiment_id="1"),
    )
    trace = Trace(
        info=TraceInfo(
            trace_id="tr-123",
            state=TraceState.OK,
            request_time=1700000000000,
            execution_duration=1234,
            request_preview="test request",
            response_preview="test response",
            trace_location=trace_location,
        ),
        data=TraceData(spans=[]),
    )

    mock_result = PagedList([trace], None)

    with mock.patch("mlflow.cli.traces.TracingClient") as mock_client:
        mock_client.return_value.search_traces.return_value = mock_result
        result = runner.invoke(
            commands,
            ["search", "--experiment-id", "1", "--extract-fields", "info.trace_id,info.state"],
        )

        assert result.exit_code == 0
        assert "tr-123" in result.output
        assert "OK" in result.output


def test_search_command_default_table_shows_execution_duration(runner):
    trace_location = TraceLocation(
        type=TraceLocationType.MLFLOW_EXPERIMENT,
        mlflow_experiment=MlflowExperimentLocation(experiment_id="1"),
    )
    trace = Trace(
        info=TraceInfo(
            trace_id="tr-123",
            state=TraceState.OK,
            request_time=1700000000000,
            execution_duration=1234,
            request_preview="test request",
            response_preview="test response",
            trace_location=trace_location,
        ),
        data=TraceData(spans=[]),
    )

    with mock.patch("mlflow.cli.traces.TracingClient") as mock_client:
        mock_client.return_value.search_traces.return_value = PagedList([trace], None)
        result = runner.invoke(commands, ["search", "--experiment-id", "1"])
        mock_client.return_value.search_traces.assert_called_once()

    assert result.exit_code == 0
    assert "info.execution_duration_ms" in result.output
    assert "1.2s" in result.output
    assert "N/A" not in result.output


def test_search_command_accepts_documented_multiple_fields_example(runner):
    trace_location = TraceLocation(
        type=TraceLocationType.MLFLOW_EXPERIMENT,
        mlflow_experiment=MlflowExperimentLocation(experiment_id="1"),
    )
    trace = Trace(
        info=TraceInfo(
            trace_id="tr-123",
            state=TraceState.OK,
            request_time=1700000000000,
            execution_duration=1234,
            trace_location=trace_location,
        ),
        data=TraceData(spans=[]),
    )

    with mock.patch("mlflow.cli.traces.TracingClient") as mock_client:
        mock_client.return_value.search_traces.return_value = PagedList([trace], None)
        result = runner.invoke(
            commands,
            [
                "search",
                "--experiment-id",
                "1",
                "--extract-fields",
                "info.trace_id,info.state,info.execution_duration_ms",
            ],
        )
        mock_client.return_value.search_traces.assert_called_once()

    assert result.exit_code == 0
    assert "info.trace_id,info.state,info.execution_duration_ms" in commands.help
    assert "1.2s" in result.output


def test_search_command_strips_spaces_in_order_by(runner):
    with mock.patch("mlflow.cli.traces.TracingClient") as mock_client:
        mock_client.return_value.search_traces.return_value = PagedList([], None)
        result = runner.invoke(
            commands,
            ["search", "--experiment-id", "1", "--order-by", "timestamp_ms DESC, status"],
        )

    assert result.exit_code == 0
    _, kwargs = mock_client.return_value.search_traces.call_args
    assert kwargs["order_by"] == ["timestamp_ms DESC", "status"]


def test_get_command_with_fields(runner):
    trace_location = TraceLocation(
        type=TraceLocationType.MLFLOW_EXPERIMENT,
        mlflow_experiment=MlflowExperimentLocation(experiment_id="1"),
    )
    trace = Trace(
        info=TraceInfo(
            trace_id="tr-123",
            state=TraceState.OK,
            trace_location=trace_location,
            request_time=1700000000000,
            execution_duration=1234,
        ),
        data=TraceData(spans=[]),
    )

    with mock.patch("mlflow.cli.traces.TracingClient") as mock_client:
        mock_client.return_value.get_trace.return_value = trace
        result = runner.invoke(
            commands,
            ["get", "--trace-id", "tr-123", "--extract-fields", "info.trace_id"],
        )

        assert result.exit_code == 0
        output_json = json.loads(result.output)
        assert output_json == {"info": {"trace_id": "tr-123"}}


def test_delete_command(runner):
    with mock.patch("mlflow.cli.traces.TracingClient") as mock_client:
        mock_client.return_value.delete_traces.return_value = 5
        result = runner.invoke(
            commands,
            ["delete", "--experiment-id", "1", "--trace-ids", "tr-1,tr-2,tr-3"],
        )

        assert result.exit_code == 0
        assert "Deleted 5 trace(s)" in result.output


def test_delete_command_strips_spaces_in_trace_ids(runner):
    with mock.patch("mlflow.cli.traces.TracingClient") as mock_client:
        mock_client.return_value.delete_traces.return_value = 2
        result = runner.invoke(
            commands,
            ["delete", "--experiment-id", "1", "--trace-ids", "tr-1, tr-2"],
        )

    assert result.exit_code == 0
    _, kwargs = mock_client.return_value.delete_traces.call_args
    assert kwargs["trace_ids"] == ["tr-1", "tr-2"]


def test_field_validation_error(runner):
    trace_location = TraceLocation(
        type=TraceLocationType.MLFLOW_EXPERIMENT,
        mlflow_experiment=MlflowExperimentLocation(experiment_id="1"),
    )
    trace = Trace(
        info=TraceInfo(
            trace_id="tr-123",
            trace_location=trace_location,
            request_time=1700000000000,
            execution_duration=1234,
            state=TraceState.OK,
        ),
        data=TraceData(spans=[]),
    )

    mock_result = PagedList([trace], None)

    with mock.patch("mlflow.cli.traces.TracingClient") as mock_client:
        mock_client.return_value.search_traces.return_value = mock_result
        result = runner.invoke(
            commands,
            ["search", "--experiment-id", "1", "--extract-fields", "invalid.field"],
        )

        assert result.exit_code != 0
        assert "Invalid field path" in result.output
        assert "--verbose" in result.output


def test_field_validation_error_verbose_mode(runner):
    trace_location = TraceLocation(
        type=TraceLocationType.MLFLOW_EXPERIMENT,
        mlflow_experiment=MlflowExperimentLocation(experiment_id="1"),
    )
    trace = Trace(
        info=TraceInfo(
            trace_id="tr-123",
            state=TraceState.OK,
            request_time=1700000000000,
            trace_location=trace_location,
            execution_duration=1234,
        ),
        data=TraceData(spans=[]),
    )

    mock_result = PagedList([trace], None)

    with mock.patch("mlflow.cli.traces.TracingClient") as mock_client:
        mock_client.return_value.search_traces.return_value = mock_result
        result = runner.invoke(
            commands,
            [
                "search",
                "--experiment-id",
                "1",
                "--extract-fields",
                "invalid.field",
                "--verbose",
            ],
        )

        assert result.exit_code != 0
        assert "Invalid field path" in result.output
        assert "info.trace_id" in result.output
        assert "info.state" in result.output
        assert "info.request_time" in result.output
        assert "Tip: Use --verbose" not in result.output


@pytest.fixture
def search_trace():
    return Trace(
        info=TraceInfo(
            trace_id="tr-jsonl",
            state=TraceState.OK,
            request_time=1700000000000,
            execution_duration=1234,
            trace_location=TraceLocation.from_experiment_id("1"),
        ),
        data=TraceData(spans=[]),
    )


@pytest.mark.parametrize("extract_fields", [None, "info.trace_id, info.state"])
def test_search_jsonl_all_pages(search_trace, extract_fields):
    with mock.patch("mlflow.cli.traces.TracingClient") as client:

        def search(**kwargs):
            # A page is emitted before the next request, including across an empty page.
            expected_lines = {"resume": 0, "second": 1, "third": 1}[kwargs["page_token"]]
            assert len(runner_stream.getvalue().splitlines()) == expected_lines
            return {
                "resume": PagedList([search_trace], "second"),
                "second": PagedList([], "third"),
                "third": PagedList([search_trace], None),
            }[kwargs["page_token"]]

        runner_stream = io.StringIO()
        client.return_value.search_traces.side_effect = search
        with contextlib.redirect_stdout(runner_stream):
            # Invoke the callback directly to observe writes between requests.
            commands.commands["search"].callback(
                experiment_id="1",
                output="jsonl",
                all_pages=True,
                max_results=2,
                page_token="resume",
                filter_string="status = 'OK'",
                order_by="timestamp_ms DESC, status",
                run_id="run-1",
                model_id="model-1",
                include_spans=False,
                extract_fields=extract_fields,
            )
        records = [json.loads(line) for line in runner_stream.getvalue().splitlines()]
        expected = (
            {"info": {"trace_id": "tr-jsonl", "state": "OK"}}
            if extract_fields
            else search_trace.to_dict()
        )
        assert records == [expected, expected]
        for call, token in zip(
            client.return_value.search_traces.call_args_list,
            ["resume", "second", "third"],
            strict=True,
        ):
            assert call.kwargs == {
                "locations": ["1"],
                "filter_string": "status = 'OK'",
                "max_results": 2,
                "order_by": ["timestamp_ms DESC", "status"],
                "page_token": token,
                "run_id": "run-1",
                "include_spans": False,
                "model_id": "model-1",
            }


@pytest.mark.parametrize("token", ["next", b"next"])
@pytest.mark.parametrize("extra_args", [[], ["--extract-fields", "info.trace_id"]])
def test_search_json_next_page_token(runner, search_trace, token, extra_args):
    with mock.patch("mlflow.cli.traces.TracingClient") as client:
        client.return_value.search_traces.return_value = PagedList([search_trace], token)
        result = runner.invoke(
            commands, ["search", "--experiment-id", "1", "--output", "json", *extra_args]
        )
        client.return_value.search_traces.assert_called_once()

    assert result.exit_code == 0
    assert json.loads(result.output)["next_page_token"] == "next"


@pytest.mark.parametrize("token", ["next", b"next"])
def test_search_table_next_page_token(runner, search_trace, token):
    with mock.patch("mlflow.cli.traces.TracingClient") as client:
        client.return_value.search_traces.return_value = PagedList([search_trace], token)
        result = runner.invoke(commands, ["search", "--experiment-id", "1"])
        client.return_value.search_traces.assert_called_once()

    assert result.exit_code == 0
    assert result.output.endswith("\nNext page token: next\n")


@pytest.mark.parametrize("token", ["next", b"next"])
def test_search_jsonl_single_page(runner, search_trace, token):
    with mock.patch("mlflow.cli.traces.TracingClient") as client:
        client.return_value.search_traces.return_value = PagedList([search_trace], token)
        result = runner.invoke(commands, ["search", "--experiment-id", "1", "--output", "jsonl"])
    assert result.exit_code == 0
    assert json.loads(result.stdout) == search_trace.to_dict()
    assert result.stderr == "Next page token: next\n"
    client.return_value.search_traces.assert_called_once()
    with mock.patch("mlflow.cli.traces.TracingClient") as client:
        client.return_value.search_traces.return_value = PagedList([], None)
        next_token = result.stderr.removeprefix("Next page token: ").strip()
        result = runner.invoke(
            commands,
            ["search", "--experiment-id", "1", "--output", "jsonl", "--page-token", next_token],
        )
    assert result.exit_code == 0
    assert client.return_value.search_traces.call_args.kwargs["page_token"] == "next"


@pytest.mark.parametrize("output", ["table", "json"])
def test_search_all_pages_requires_jsonl(runner, output):
    with mock.patch("mlflow.cli.traces.TracingClient") as client:
        result = runner.invoke(
            commands,
            [
                "search",
                "--experiment-id",
                "1",
                "--output",
                output,
                "--all-pages",
            ],
        )
    assert result.exit_code == 2
    assert "--all-pages requires --output jsonl" in result.stderr
    client.assert_not_called()


@pytest.mark.parametrize("empty_first_page", [False, True])
@pytest.mark.parametrize(
    "extract_fields", ["invalid.field", "info.trace_i*", "info.tags.`*`", "info.tags.a*b"]
)
def test_search_jsonl_validates_fields(runner, search_trace, empty_first_page, extract_fields):
    with mock.patch("mlflow.cli.traces.TracingClient") as client:
        client.return_value.search_traces.side_effect = (
            [PagedList([], "next")] if empty_first_page else []
        ) + [PagedList([search_trace], None)]
        result = runner.invoke(
            commands,
            [
                "search",
                "--experiment-id",
                "1",
                "--output",
                "jsonl",
                "--all-pages",
                "--extract-fields",
                extract_fields,
            ],
        )
    assert result.exit_code == 2
    assert result.stdout == "{}\n"
    assert "Invalid field path" in result.stderr


def test_search_jsonl_empty(runner):
    with mock.patch("mlflow.cli.traces.TracingClient") as client:
        client.return_value.search_traces.return_value = PagedList([], None)
        result = runner.invoke(
            commands,
            [
                "search",
                "--experiment-id",
                "1",
                "--output",
                "jsonl",
                "--all-pages",
            ],
        )
    assert result.exit_code == 0
    assert result.output == ""


@pytest.mark.parametrize("max_results", ["0", "-1"])
def test_search_all_pages_requires_positive_page_size(runner, max_results):
    with mock.patch("mlflow.cli.traces.TracingClient") as client:
        result = runner.invoke(
            commands,
            [
                "search",
                "--experiment-id",
                "1",
                "--output",
                "jsonl",
                "--all-pages",
                "--max-results",
                max_results,
                "--page-token",
                "resume",
            ],
        )
    assert result.exit_code == 2
    assert "--max-results must be positive" in result.stderr
    client.assert_not_called()


@pytest.mark.parametrize("separate_pages", [False, True])
@pytest.mark.parametrize("empty_first_page", [False, True])
@pytest.mark.parametrize("tag_name", ["special", "*", "a*b"])
def test_search_jsonl_optional_fields(
    runner, search_trace, separate_pages, empty_first_page, tag_name
):
    missing = copy.deepcopy(search_trace)
    missing.info.tags.clear()
    present = copy.deepcopy(missing)
    present.info.tags[tag_name] = "value"
    traces = [missing, present]
    pages = (
        [PagedList([traces[0]], "next"), PagedList([traces[1]], None)]
        if separate_pages
        else [PagedList(traces, None)]
    )
    if empty_first_page:
        pages.insert(0, PagedList([], "first"))
    with mock.patch("mlflow.cli.traces.TracingClient") as client:
        client.return_value.search_traces.side_effect = pages
        result = runner.invoke(
            commands,
            [
                "search",
                "--experiment-id",
                "1",
                "--output",
                "jsonl",
                "--all-pages",
                "--extract-fields",
                f"info.tags.`{tag_name}`",
            ],
        )
    assert result.exit_code == 0, result.output
    assert [json.loads(line) for line in result.stdout.splitlines()] == [
        {},
        {"info": {"tags": {tag_name: "value"}}},
    ]


@pytest.mark.parametrize("extract_fields", ["info.tags.*", "data.spans.*.name"])
def test_search_jsonl_allows_unmatched_wildcards(runner, search_trace, extract_fields):
    search_trace.info.tags.clear()
    with mock.patch("mlflow.cli.traces.TracingClient") as client:
        client.return_value.search_traces.return_value = PagedList([search_trace], None)
        result = runner.invoke(
            commands,
            [
                "search",
                "--experiment-id",
                "1",
                "--output",
                "jsonl",
                "--extract-fields",
                extract_fields,
            ],
        )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {}
