import contextlib
import copy
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock
from unittest.mock import patch

import pytest

import mlflow
from mlflow.entities import Metric, Param, RunTag
from mlflow.environment_variables import MLFLOW_ARTIFACT_LOCATION_MAX_LENGTH
from mlflow.exceptions import MlflowException
from mlflow.gateway.config import Provider
from mlflow.gateway.provider_registry import provider_registry
from mlflow.genai.judges.adapters.gateway_adapter import GatewayAdapter
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE, ErrorCode
from mlflow.utils.os import is_windows
from mlflow.utils.validation import (
    GATEWAY_DESTINATION_KEYS,
    GATEWAY_REGION_KEYS,
    MAX_TAG_VAL_LENGTH,
    _find_destination_keys,
    _is_numeric,
    _parse_trace_archival_duration_config,
    _validate_alias_name,
    _validate_alias_name_reserved,
    _validate_batch_log_data,
    _validate_batch_log_limits,
    _validate_db_type_string,
    _validate_experiment_artifact_location,
    _validate_experiment_artifact_location_length,
    _validate_experiment_name,
    _validate_file_store_key,
    _validate_gateway_api_base,
    _validate_gateway_secret_auth_config,
    _validate_gateway_secret_value,
    _validate_icon_url,
    _validate_judge_inference_params,
    _validate_list_param,
    _validate_metric_name,
    _validate_model_name,
    _validate_model_renaming,
    _validate_param_name,
    _validate_prompt_optimizer_config,
    _validate_public_https_url,
    _validate_response_schemas,
    _validate_run_id,
    _validate_scorer_destination_options,
    _validate_tag_name,
    _validate_text_field,
    _validate_third_party_scorer_data,
    _validate_trace_archival_location_outside_artifacts_destination,
    _validate_trace_archival_repository_support,
    _validate_webhook_url,
    path_not_unique,
    validate_delete_traces_parameters,
)

from tests.helper_functions import service_account_key


@pytest.mark.parametrize(
    "parameters",
    [
        {"trace_ids": ["tr-123"]},
        {"max_timestamp_millis": 0},
        {"max_timestamp_millis": 100, "max_traces": 1},
        {"max_timestamp_millis": 100, "trace_ids": []},
    ],
)
def test_validate_delete_traces_parameters(parameters):
    assert validate_delete_traces_parameters(**parameters) is None


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({}, "Either `max_timestamp_millis` or `trace_ids` must be specified"),
        ({"trace_ids": []}, "Either `max_timestamp_millis` or `trace_ids` must be specified"),
        (
            {"max_timestamp_millis": 100, "trace_ids": ["tr-123"]},
            "Only one of `max_timestamp_millis` and `trace_ids` can be specified",
        ),
        (
            {"trace_ids": ["tr-123"], "max_traces": 1},
            "`max_traces` can't be specified if `trace_ids` is specified",
        ),
        (
            {"max_timestamp_millis": 100, "max_traces": 0},
            "`max_traces` must be a positive integer, received 0",
        ),
        (
            {"max_timestamp_millis": 100, "max_traces": -1},
            "`max_traces` must be a positive integer, received -1",
        ),
    ],
)
def test_validate_delete_traces_parameters_rejects_invalid_criteria(parameters, message):
    with pytest.raises(MlflowException, match=message) as error:
        validate_delete_traces_parameters(**parameters)
    assert error.value.error_code == "INVALID_PARAMETER_VALUE"


GOOD_METRIC_OR_PARAM_NAMES = [
    "a",
    "Ab-5_",
    "a/b/c",
    "a.b.c",
    ".a",
    "..foo",
    "b.",
    "a..a/._./o_O/.e.",
    "a b/c d",
]
BAD_METRIC_OR_PARAM_NAMES = [
    "",
    ".",
    "/",
    "..",
    "//",
    "a//b",
    "a/./b",
    "/a",
    "a/",
    "\\",
    "./",
    "/./",
    "\n",
    "foo\n",
    "\n\n",
]

GOOD_ALIAS_NAMES = [
    "a",
    "Ab-5_",
    "test-alias",
    "1a2b5cDeFgH",
    "a" * 255,
    "lates",  # spellchecker: disable-line
    "v123_temp",
    "123",
    "123v",
    "temp_V123",
]

BAD_ALIAS_NAMES = [
    "",
    ".",
    "/",
    "..",
    "//",
    "a b",
    "a/./b",
    "/a",
    "a/",
    ":",
    "\\",
    "./",
    "/./",
    "a" * 256,
    None,
    "$dgs",
    "\n",
    "foo\n",
]


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("a", False),
        ("a/b/c", False),
        ("a.b/c", False),
        (".a", False),
        ("..foo", False),
        ("..foo/bar", False),
        ("...", False),
        # Not unique paths
        ("./a", True),
        ("a/b/../c", True),
        (".", True),
        ("..", True),
        ("../a/b", True),
        ("/a/b/c", True),
    ],
)
def test_path_not_unique(path, expected):
    assert path_not_unique(path) is expected


def test_parse_trace_archival_duration_config_archive_now():
    assert (
        _parse_trace_archival_duration_config(
            '{"older_than": " 7d "}',
            duration_key="older_than",
            allow_missing_duration=True,
        )
        == "7d"
    )


def test_parse_trace_archival_duration_config_experiment_retention():
    assert (
        _parse_trace_archival_duration_config(
            '{"type": "duration", "value": "12h"}',
            duration_key="value",
            expected_type="duration",
        )
        == "12h"
    )


def test_parse_trace_archival_duration_config_rejects_non_object():
    with pytest.raises(MlflowException, match="JSON object"):
        _parse_trace_archival_duration_config('["1d"]', duration_key="value")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, True),
        (0.0, True),
        # Non-numeric cases
        (True, False),
        (False, False),
        ("0", False),
        (None, False),
    ],
)
def test_is_numeric(value, expected):
    assert _is_numeric(value) is expected


@pytest.mark.parametrize("metric_name", GOOD_METRIC_OR_PARAM_NAMES)
def test_validate_metric_name_good(metric_name):
    _validate_metric_name(metric_name)


def _bad_parameter_pattern(name):
    # Messages use json.dumps(value); escape for pytest match regex.
    return f"Invalid value {re.escape(json.dumps(name))} for parameter"


@pytest.mark.parametrize("metric_name", BAD_METRIC_OR_PARAM_NAMES)
def test_validate_metric_name_bad(metric_name):
    with pytest.raises(
        MlflowException,
        match=_bad_parameter_pattern(metric_name),
    ) as e:
        _validate_metric_name(metric_name)
    assert e.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize("param_name", GOOD_METRIC_OR_PARAM_NAMES)
def test_validate_param_name_good(param_name):
    _validate_param_name(param_name)


@pytest.mark.parametrize("param_name", BAD_METRIC_OR_PARAM_NAMES)
def test_validate_param_name_bad(param_name):
    with pytest.raises(MlflowException, match=_bad_parameter_pattern(param_name)) as e:
        _validate_param_name(param_name)
    assert e.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize("name", ["foo/.. ", ". ", "x. ", "x.", "a /b", "a./b", "a/.../b"])
def test_validate_file_store_key_rejects_trailing_space_or_period_on_windows(
    name: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("mlflow.utils.validation.is_windows", lambda: True)
    with pytest.raises(MlflowException, match="ending in a space or period") as e:
        _validate_file_store_key(name)
    assert e.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize("name", ["a", "a/b/c", "a.b.c", ".a", "a b/c d", "a..a/._/o_O"])
def test_validate_file_store_key_accepts_names_on_windows(
    name: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("mlflow.utils.validation.is_windows", lambda: True)
    _validate_file_store_key(name)


@pytest.mark.parametrize("name", ["foo/.. ", "x. ", "b.", "a..a/._./o_O/.e."])
def test_validate_file_store_key_accepts_names_off_windows(
    name: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("mlflow.utils.validation.is_windows", lambda: False)
    _validate_file_store_key(name)


@pytest.mark.skipif(not is_windows(), reason="Windows do not support colon in params and metrics")
@pytest.mark.parametrize(
    "param_name",
    [
        ":",
        "aa:bb:cc",
    ],
)
def test_validate_colon_name_bad_windows(param_name):
    with pytest.raises(MlflowException, match=_bad_parameter_pattern(param_name)) as e:
        _validate_param_name(param_name)
    assert e.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize("tag_name", GOOD_METRIC_OR_PARAM_NAMES)
def test_validate_tag_name_good(tag_name):
    _validate_tag_name(tag_name)


@pytest.mark.parametrize("tag_name", BAD_METRIC_OR_PARAM_NAMES)
def test_validate_tag_name_bad(tag_name):
    with pytest.raises(MlflowException, match=_bad_parameter_pattern(tag_name)) as e:
        _validate_tag_name(tag_name)
    assert e.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize(
    "name",
    [
        "\n",
        "foo\n",
        "\n\n",
        "a\n",
    ],
)
@pytest.mark.parametrize(
    "validator",
    [_validate_param_name, _validate_metric_name, _validate_tag_name],
    ids=["param", "metric", "tag"],
)
def test_validate_name_rejects_trailing_newline(validator, name):
    with pytest.raises(MlflowException, match=r"Invalid value") as e:
        validator(name)
    assert e.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize("alias_name", GOOD_ALIAS_NAMES)
def test_validate_alias_name_good(alias_name):
    _validate_alias_name(alias_name)


@pytest.mark.parametrize("alias_name", BAD_ALIAS_NAMES)
def test_validate_alias_name_bad(alias_name):
    with pytest.raises(MlflowException, match="alias name") as e:
        _validate_alias_name(alias_name)
    assert e.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize("alias_name", ["latest", "LATEST", "Latest", "v123", "V1"])
def test_validate_alias_name_reserved(alias_name):
    with pytest.raises(MlflowException, match="reserved") as e:
        _validate_alias_name_reserved(alias_name)
    assert e.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize(
    "run_id",
    [
        "a" * 32,
        "f0" * 16,
        "abcdef0123456789" * 2,
        "a" * 33,
        "a" * 31,
        "a" * 256,
        "A" * 32,
        "g" * 32,
        "a_" * 32,
        "abcdefghijklmnopqrstuvqxyz",
    ],
)
def test_validate_run_id_good(run_id):
    _validate_run_id(run_id)


@pytest.mark.parametrize("run_id", ["a/bc" * 8, "", "a" * 400, "*" * 5, "abc\n", "a" * 10 + "\n"])
def test_validate_run_id_bad(run_id):
    with pytest.raises(MlflowException, match=_bad_parameter_pattern(run_id)) as e:
        _validate_run_id(run_id)
    assert e.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


def test_validate_batch_log_limits():
    too_many_metrics = [Metric(f"metric-key-{i}", 1, 0, i * 2) for i in range(1001)]
    too_many_params = [Param(f"param-key-{i}", "b") for i in range(101)]
    too_many_tags = [RunTag(f"tag-key-{i}", "b") for i in range(101)]

    good_kwargs = {"metrics": [], "params": [], "tags": []}
    bad_kwargs = {
        "metrics": [too_many_metrics],
        "params": [too_many_params],
        "tags": [too_many_tags],
    }
    match = r"A batch logging request can contain at most \d+"
    for arg_name, arg_values in bad_kwargs.items():
        for arg_value in arg_values:
            final_kwargs = copy.deepcopy(good_kwargs)
            final_kwargs[arg_name] = arg_value
            with pytest.raises(MlflowException, match=match):
                _validate_batch_log_limits(**final_kwargs)
    # Test the case where there are too many entities in aggregate
    with pytest.raises(MlflowException, match=match):
        _validate_batch_log_limits(too_many_metrics[:900], too_many_params[:51], too_many_tags[:50])
    # Test that we don't reject entities within the limit
    _validate_batch_log_limits(too_many_metrics[:1000], [], [])
    _validate_batch_log_limits([], too_many_params[:100], [])
    _validate_batch_log_limits([], [], too_many_tags[:100])


def test_validate_batch_log_data(monkeypatch):
    metrics_with_bad_key = [
        Metric("good-metric-key", 1.0, 0, 0),
        Metric("super-long-bad-key" * 1000, 4.0, 0, 0),
    ]
    metrics_with_bad_val = [Metric("good-metric-key", "not-a-double-val", 0, 0)]
    metrics_with_bool_val = [Metric("good-metric-key", True, 0, 0)]
    metrics_with_bad_ts = [Metric("good-metric-key", 1.0, "not-a-timestamp", 0)]
    metrics_with_neg_ts = [Metric("good-metric-key", 1.0, -123, 0)]
    metrics_with_bad_step = [Metric("good-metric-key", 1.0, 0, "not-a-step")]
    params_with_bad_key = [
        Param("good-param-key", "hi"),
        Param("super-long-bad-key" * 1000, "but-good-val"),
    ]
    params_with_bad_val = [
        Param("good-param-key", "hi"),
        Param("another-good-key", "but-bad-val" * 1000),
    ]
    tags_with_bad_key = [
        RunTag("good-tag-key", "hi"),
        RunTag("super-long-bad-key" * 1000, "but-good-val"),
    ]
    tags_with_bad_val = [
        RunTag("good-tag-key", "hi"),
        RunTag("another-good-key", "a" * (MAX_TAG_VAL_LENGTH + 1)),
    ]
    bad_kwargs = {
        "metrics": [
            metrics_with_bad_key,
            metrics_with_bad_val,
            metrics_with_bool_val,
            metrics_with_bad_ts,
            metrics_with_neg_ts,
            metrics_with_bad_step,
        ],
        "params": [params_with_bad_key, params_with_bad_val],
        "tags": [tags_with_bad_key, tags_with_bad_val],
    }
    good_kwargs = {"metrics": [], "params": [], "tags": []}
    monkeypatch.setenv("MLFLOW_TRUNCATE_LONG_VALUES", "false")
    for arg_name, arg_values in bad_kwargs.items():
        for arg_value in arg_values:
            final_kwargs = copy.deepcopy(good_kwargs)
            final_kwargs[arg_name] = arg_value
            with pytest.raises(MlflowException, match=r".+"):
                _validate_batch_log_data(**final_kwargs)
    # Test that we don't reject entities within the limit
    _validate_batch_log_data(
        metrics=[Metric("metric-key", 1.0, 0, 0)],
        params=[Param("param-key", "param-val")],
        tags=[RunTag("tag-key", "tag-val")],
    )


@pytest.mark.parametrize("location", ["abcde", None])
def test_validate_experiment_artifact_location_good(location):
    _validate_experiment_artifact_location(location)


@pytest.mark.parametrize("location", ["runs:/blah/bleh/blergh"])
def test_validate_experiment_artifact_location_bad(location):
    with pytest.raises(MlflowException, match="Artifact location cannot be a runs:/ URI"):
        _validate_experiment_artifact_location(location)


@pytest.mark.parametrize(
    "experiment_name", ["validstring", " valid name ", b"test byte string".decode("utf-8")]
)
def test_validate_experiment_name_good(experiment_name):
    _validate_experiment_name(experiment_name)


@pytest.mark.parametrize("experiment_name", ["", " ", "\t\n", "\u2003", 12, 12.7, None, {}, []])
def test_validate_experiment_name_bad(experiment_name):
    with pytest.raises(MlflowException, match="Invalid experiment name"):
        _validate_experiment_name(experiment_name)


@pytest.mark.parametrize("db_type", ["mysql", "mssql", "postgresql", "sqlite"])
def test_validate_db_type_string_good(db_type):
    _validate_db_type_string(db_type)


@pytest.mark.parametrize("db_type", ["MySQL", "mongo", "cassandra", "sql", ""])
def test_validate_db_type_string_bad(db_type):
    with pytest.raises(MlflowException, match="Invalid database engine") as e:
        _validate_db_type_string(db_type)
    assert "Invalid database engine" in e.value.message


@pytest.mark.parametrize(
    "artifact_location",
    [
        "s3://test-bucket/",
        "file:///path/to/artifacts",
        "mlflow-artifacts:/path/to/artifacts",
        "dbfs:/databricks/mlflow-tracking/some-id",
    ],
)
def test_validate_experiment_artifact_location_length_good(artifact_location):
    _validate_experiment_artifact_location_length(artifact_location)


@pytest.mark.parametrize(
    "artifact_location",
    ["s3://test-bucket/" + "a" * 10000, "file:///path/to/" + "directory" * 1111],
    ids=["s3_long_path", "file_long_path"],
)
def test_validate_experiment_artifact_location_length_bad(artifact_location):
    with pytest.raises(MlflowException, match="Invalid artifact path length"):
        _validate_experiment_artifact_location_length(artifact_location)


def test_setting_experiment_artifact_location_env_var_works(monkeypatch):
    artifact_location = "file://aaaa"  # length 11

    # should not throw
    _validate_experiment_artifact_location_length(artifact_location)

    # reduce limit to 10
    monkeypatch.setenv(MLFLOW_ARTIFACT_LOCATION_MAX_LENGTH.name, "10")
    with pytest.raises(MlflowException, match="Invalid artifact path length"):
        _validate_experiment_artifact_location_length(artifact_location)

    # increase limit to 11
    monkeypatch.setenv(MLFLOW_ARTIFACT_LOCATION_MAX_LENGTH.name, "11")
    _validate_experiment_artifact_location_length(artifact_location)


@pytest.mark.parametrize(
    "param_value",
    [
        ["1", "2", "3"],
        [],
        [1, 2, 3],
    ],
)
def test_validate_list_param_with_valid_list(param_value):
    _validate_list_param("experiment_ids", param_value)


def test_validate_list_param_with_none_not_allowed():
    with pytest.raises(MlflowException, match="experiment_ids must be a list"):
        _validate_list_param("experiment_ids", None, allow_none=False)


def test_validate_list_param_with_none_allowed():
    _validate_list_param("experiment_ids", None, allow_none=True)


@pytest.mark.parametrize(
    ("param_name", "param_value", "expected_type"),
    [
        ("experiment_ids", 4, "int"),
        ("param_name", "value", "str"),
        ("my_param", {"key": "value"}, "dict"),
    ],
)
def test_validate_list_param_with_invalid_type(param_name, param_value, expected_type):
    with pytest.raises(
        MlflowException, match=rf"{param_name} must be a list, got {expected_type}"
    ) as exc_info:
        _validate_list_param(param_name, param_value)
    assert f"Did you mean to use {param_name}=[{param_value!r}]?" in str(exc_info.value)
    assert exc_info.value.error_code == "INVALID_PARAMETER_VALUE"


# -- _validate_webhook_url tests --


def _mock_getaddrinfo(ip_str):
    return lambda host, port, *a, **kw: [(None, None, None, None, (ip_str, 0))]


def _mock_getaddrinfo_by_host(host_to_ip: dict[str, str]):
    def _resolve(host, port, *a, **kw):
        if host not in host_to_ip:
            raise socket.gaierror("Name or service not known")
        return [(None, None, None, None, (host_to_ip[host], 0))]

    return _resolve


@pytest.mark.parametrize(
    ("url", "expected_match"),
    [
        (123, "Webhook URL must be a string"),
        ("", "Webhook URL cannot be empty"),
        ("   ", "Webhook URL cannot be empty"),
        ("ftp://example.com", "Invalid webhook URL scheme"),
        ("http://example.com", "Invalid webhook URL scheme"),
        ("https://", "must include a hostname"),
        ("https://127.0.0.1:6379\\@1.2.3.4/hook", "must not contain a backslash"),
        ("https://*.example.com/hook", "Invalid webhook URL"),
    ],
)
def test_validate_webhook_url_rejects_invalid_input(url, expected_match):
    with pytest.raises(MlflowException, match=expected_match):
        _validate_webhook_url(url)


@pytest.mark.parametrize(
    ("url", "parsed_host", "delivery_host"),
    [
        ("https://straße.example.com/hook", "straße.example.com", "xn--strae-oqa.example.com"),
        ('https://a"b.example.com/hook', 'a"b.example.com', "a%22b.example.com"),
    ],
)
def test_validate_webhook_url_resolves_host_used_for_delivery(url, parsed_host, delivery_host):
    resolve = _mock_getaddrinfo_by_host({parsed_host: "8.8.8.8", delivery_host: "10.0.0.1"})
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo", side_effect=resolve
    ) as mock_getaddrinfo:
        with pytest.raises(MlflowException, match="must not resolve to a non-public"):
            _validate_webhook_url(url)
    mock_getaddrinfo.assert_called_once_with(delivery_host, None)


def test_validate_webhook_url_reports_preparation_value_error_as_invalid_parameter():
    with patch(
        "mlflow.utils.validation.requests.PreparedRequest.prepare_url",
        side_effect=ValueError("invalid literal for int() with base 10: 'x'"),
    ) as mock_prepare_url:
        with pytest.raises(MlflowException, match="Invalid webhook URL") as e:
            _validate_webhook_url("https://example.com/hook")
    assert e.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    mock_prepare_url.assert_called_once_with("https://example.com/hook", None)


@pytest.mark.parametrize(
    ("url", "resolved_ip"),
    [
        ("https://127.0.0.1/callback", "127.0.0.1"),
        ("https://localhost/callback", "127.0.0.1"),
        ("https://internal.corp/hook", "10.0.0.1"),
        ("https://internal.corp/hook", "172.16.0.1"),
        ("https://internal.corp/hook", "192.168.1.1"),
        ("https://metadata.internal/hook", "169.254.169.254"),
        ("https://cgnat.internal/hook", "100.64.0.1"),
        ("https://ipv6-loopback.internal/hook", "::1"),
        ("https://ipv6-private.internal/hook", "fc00::1"),
        ("https://nat64-metadata.internal/hook", "64:ff9b::169.254.169.254"),
        ("https://ipv6-mapped-cgnat.internal/hook", "::ffff:100.64.0.1"),
        ("https://6to4-private.internal/hook", "2002:a9fe:a9fe::"),
    ],
)
def test_validate_webhook_url_rejects_private_ips(url, resolved_ip):
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=_mock_getaddrinfo(resolved_ip),
    ):
        with pytest.raises(MlflowException, match="must not resolve to a non-public"):
            _validate_webhook_url(url)


def test_validate_webhook_url_rejects_unresolvable_hostname():
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=socket.gaierror("Name or service not known"),
    ):
        with pytest.raises(MlflowException, match="Cannot resolve Webhook URL hostname"):
            _validate_webhook_url("https://does-not-exist.invalid/hook")


def test_validate_webhook_url_rejects_if_any_resolved_address_is_private():
    def multi_resolve(host, port, *a, **kw):
        return [
            (None, None, None, None, ("8.8.8.8", 0)),
            (None, None, None, None, ("10.0.0.1", 0)),
        ]

    with patch("mlflow.utils.validation.socket.getaddrinfo", side_effect=multi_resolve):
        with pytest.raises(MlflowException, match="must not resolve to a non-public"):
            _validate_webhook_url("https://dual-homed.example.com/hook")


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/webhook",
        "https://example.com/a\\b?x=\\y",
    ],
)
def test_validate_webhook_url_accepts_public_ip(url):
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=_mock_getaddrinfo("8.8.8.8"),
    ):
        _validate_webhook_url(url)


def test_validate_webhook_url_allow_private_ips_env_var(monkeypatch):
    monkeypatch.setenv("MLFLOW_WEBHOOK_ALLOW_PRIVATE_IPS", "true")
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=_mock_getaddrinfo("127.0.0.1"),
    ):
        _validate_webhook_url("https://localhost/callback")


@pytest.mark.parametrize(
    ("url", "expected_match"),
    [
        (123, "Icon URL must be a string"),
        ("", "Icon URL cannot be empty"),
        ("   ", "Icon URL cannot be empty"),
        ("http://example.com/icon.png", "Invalid Icon URL scheme"),
        ("data:image/png;base64,abc", "Invalid Icon URL scheme"),
        ("https://", "Icon URL must include a hostname"),
        ("https://user:pass@example.com/icon.png", "must not include embedded credentials"),
        ("https://localhost/icon.png", "must not resolve to a non-public IP address"),
        ("https://127.0.0.1/icon.png", "must not resolve to a non-public IP address"),
        ("https://[::1]/icon.png", "must not resolve to a non-public IP address"),
        ("https://192.168.1.10/icon.png", "must not resolve to a non-public IP address"),
    ],
)
def test_validate_public_https_url_rejects_invalid_input(url, expected_match):
    with pytest.raises(MlflowException, match=expected_match):
        _validate_public_https_url(url, field_name="Icon URL")


@pytest.mark.parametrize(
    ("url", "resolved_ip"),
    [
        ("https://example.com/icon.png", "8.8.8.8"),
        ("https://8.8.8.8/icon.png", "8.8.8.8"),
    ],
)
def test_validate_public_https_url_accepts_public_targets(url, resolved_ip):
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=_mock_getaddrinfo(resolved_ip),
    ):
        _validate_public_https_url(url, field_name="Icon URL")


def test_validate_public_https_url_allowed_schemes_accepts_http():
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=_mock_getaddrinfo("8.8.8.8"),
    ):
        _validate_public_https_url(
            "http://example.com/icon.png",
            field_name="Icon URL",
            allowed_schemes=("http", "https"),
        )


@pytest.mark.parametrize(
    ("url", "expected_match"),
    [
        ("https://user:pass@example.com/icon.png", "must not include embedded credentials"),
        ("https://", "Icon URL must include a hostname"),
    ],
)
def test_validate_public_https_url_allowed_schemes_keeps_basic_shape_checks(url, expected_match):
    with pytest.raises(MlflowException, match=expected_match):
        _validate_public_https_url(
            url,
            field_name="Icon URL",
            allowed_schemes=("http", "https"),
        )


@pytest.mark.parametrize(
    "url",
    [
        "https://localhost/icon.png",
        "https://127.0.0.1/icon.png",
        "https://192.168.1.10/icon.png",
    ],
)
def test_validate_public_https_url_allow_private_ips_accepts_local_targets(url):
    _validate_public_https_url(url, field_name="Icon URL", allow_private_ips=True)


def test_validate_public_https_url_rejects_unresolvable_hostname():
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=socket.gaierror("Name or service not known"),
    ):
        with pytest.raises(MlflowException, match="Cannot resolve Icon URL hostname"):
            _validate_public_https_url(
                "https://does-not-exist.invalid/icon.png", field_name="Icon URL"
            )


@pytest.mark.parametrize(
    "side_effect",
    [
        UnicodeError("encoding with 'idna' codec failed"),
        ValueError("invalid hostname"),
    ],
)
def test_validate_public_https_url_maps_resolver_errors_to_invalid_parameter(side_effect):
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=side_effect,
    ):
        with pytest.raises(MlflowException, match="Cannot resolve Icon URL hostname") as exc:
            _validate_public_https_url(
                "https://does-not-exist.invalid/icon.png", field_name="Icon URL"
            )
        assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


def test_validate_public_https_url_rejects_resolution_timeout():
    def slow_resolve(*args, **kwargs):
        time.sleep(0.1)
        return [(None, None, None, None, ("8.8.8.8", 0))]

    with (
        patch("mlflow.utils.validation._HOSTNAME_RESOLUTION_TIMEOUT_SECONDS", 0.01),
        patch("mlflow.utils.validation.socket.getaddrinfo", side_effect=slow_resolve),
    ):
        with pytest.raises(MlflowException, match="Timed out resolving Icon URL hostname"):
            _validate_public_https_url("https://example.com/icon.png", field_name="Icon URL")


def test_validate_public_https_url_rejects_when_resolution_slots_are_exhausted():
    with patch(
        "mlflow.utils.validation._HOSTNAME_RESOLUTION_SEMAPHORE.acquire",
        return_value=False,
    ):
        with pytest.raises(
            MlflowException,
            match="too many hostname resolutions are already in progress",
        ):
            _validate_public_https_url("https://example.com/icon.png", field_name="Icon URL")


def test_validate_public_https_url_rejects_if_any_resolved_address_is_private():
    def multi_resolve(host, port, *a, **kw):
        return [
            (None, None, None, None, ("8.8.8.8", 0)),
            (None, None, None, None, ("10.0.0.1", 0)),
        ]

    with patch("mlflow.utils.validation.socket.getaddrinfo", side_effect=multi_resolve):
        with pytest.raises(MlflowException, match="must not resolve to a non-public"):
            _validate_public_https_url("https://internal.corp/icon.png", field_name="Icon URL")


def test_validate_icon_url_allowlist_accepts_exact_match(monkeypatch):
    monkeypatch.setenv("MLFLOW_ICON_URL_ALLOWED_DOMAINS", "example.com")
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=_mock_getaddrinfo_by_host({"example.com": "8.8.8.8"}),
    ):
        _validate_icon_url("https://example.com/icon.png")


def test_validate_icon_url_allowlist_accepts_wildcard_match(monkeypatch):
    monkeypatch.setenv("MLFLOW_ICON_URL_ALLOWED_DOMAINS", "*.example.com")
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=_mock_getaddrinfo_by_host({"cdn.example.com": "8.8.8.8"}),
    ):
        _validate_icon_url("https://cdn.example.com/icon.png")


def test_validate_icon_url_allowlist_rejects_unlisted_host(monkeypatch):
    monkeypatch.setenv(
        "MLFLOW_ICON_URL_ALLOWED_DOMAINS",
        "assets.example.com,*.cdn.example.com",
    )
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=_mock_getaddrinfo_by_host({"evil.example.com": "8.8.8.8"}),
    ):
        with pytest.raises(MlflowException, match="not in the allowed domain list"):
            _validate_icon_url("https://evil.example.com/icon.png")


def test_validate_icon_url_allow_private_ips_accepts_localhost(monkeypatch):
    monkeypatch.setenv("MLFLOW_ICON_URL_ALLOW_PRIVATE_IPS", "true")
    _validate_icon_url("https://localhost/icon.png")


def test_validate_icon_url_allowed_schemes_accepts_public_http(monkeypatch):
    monkeypatch.setenv("MLFLOW_ICON_URL_ALLOWED_SCHEMES", "http,https")
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=_mock_getaddrinfo("8.8.8.8"),
    ):
        _validate_icon_url("http://example.com/icon.png")


def test_validate_icon_url_allow_private_ips_does_not_bypass_allowlist(monkeypatch):
    monkeypatch.setenv("MLFLOW_ICON_URL_ALLOW_PRIVATE_IPS", "true")
    monkeypatch.setenv("MLFLOW_ICON_URL_ALLOWED_DOMAINS", "assets.example.com")
    with pytest.raises(MlflowException, match="allowed domain list"):
        _validate_icon_url("https://localhost/icon.png")


def test_validate_icon_url_allow_private_ips_and_allowlist_accepts_localhost(monkeypatch):
    monkeypatch.setenv("MLFLOW_ICON_URL_ALLOW_PRIVATE_IPS", "true")
    monkeypatch.setenv("MLFLOW_ICON_URL_ALLOWED_DOMAINS", "localhost")
    _validate_icon_url("https://localhost/icon.png")


def test_validate_icon_url_allowed_schemes_keeps_basic_shape_checks(monkeypatch):
    monkeypatch.setenv("MLFLOW_ICON_URL_ALLOWED_SCHEMES", "http,https")
    with pytest.raises(MlflowException, match="must not include embedded credentials"):
        _validate_icon_url("http://user:pass@example.com/icon.png")


def test_validate_icon_url_rejects_hostname_resolving_to_private_ip():
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=_mock_getaddrinfo("10.0.0.1"),
    ):
        with pytest.raises(MlflowException, match="must not resolve to a non-public"):
            _validate_icon_url("https://internal.corp/icon.png")


@pytest.mark.parametrize("invalid_name", ["my/model", "model:v1", "name/with:both"])
def test_validate_model_name_invalid_chars(invalid_name):
    with pytest.raises(
        MlflowException,
        match="Names cannot contain '/' or ':'",
        check=lambda e: e.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE),
    ):
        _validate_model_name(invalid_name)


@pytest.mark.parametrize("invalid_name", ["my/model", "model:v1", "name/with:both"])
def test_validate_model_renaming_invalid_chars(invalid_name):
    with pytest.raises(
        MlflowException,
        match="Names cannot contain '/' or ':'",
        check=lambda e: e.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE),
    ):
        _validate_model_renaming(invalid_name)


@pytest.mark.parametrize(
    "ipv6_transition_ip",
    [
        "64:ff9b::169.254.169.254",
        "::ffff:100.64.0.1",
        "2002:a9fe:a9fe::",
    ],
)
def test_validate_public_https_url_rejects_ipv6_transition_addresses_with_private_ipv4(
    ipv6_transition_ip: str,
):
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=_mock_getaddrinfo(ipv6_transition_ip),
    ) as mock_getaddrinfo:
        with pytest.raises(MlflowException, match="must not resolve to a non-public"):
            _validate_public_https_url("https://example.com/icon.png", field_name="Icon URL")
        mock_getaddrinfo.assert_called()


@pytest.mark.parametrize(
    "public_ipv6",
    [
        "2001:4860:4860::8888",
        "::ffff:8.8.8.8",
    ],
)
def test_validate_public_https_url_accepts_public_ipv6_addresses(public_ipv6: str):
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=_mock_getaddrinfo(public_ipv6),
    ) as mock_getaddrinfo:
        _validate_public_https_url("https://example.com/icon.png", field_name="Icon URL")
        mock_getaddrinfo.assert_called()


# -- _validate_gateway_api_base / _validate_gateway_secret_auth_config tests --


@pytest.mark.parametrize(
    ("url", "expected_match"),
    [
        (123, "Gateway secret api_base must be a string"),
        ("", "Gateway secret api_base cannot be empty"),
        ("http://api.example.com/v1", "Invalid Gateway secret api_base scheme"),
        ("file:///etc/passwd", "Invalid Gateway secret api_base scheme"),
        ("gopher://example.com", "Invalid Gateway secret api_base scheme"),
        ("https://", "Gateway secret api_base must include a hostname"),
        ("https://user:pass@api.example.com/v1", "must not include embedded credentials"),
    ],
)
def test_validate_gateway_api_base_rejects_invalid_input(url, expected_match):
    with pytest.raises(MlflowException, match=expected_match) as exc:
        _validate_gateway_api_base(url)
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize(
    ("url", "resolved_ip"),
    [
        ("https://127.0.0.1/v1", "127.0.0.1"),
        ("https://localhost:11434/v1", "127.0.0.1"),
        ("https://[::1]/v1", "::1"),
        ("https://internal.corp/v1", "10.0.0.1"),
        ("https://internal.corp/v1", "192.168.1.1"),
        ("https://169.254.169.254/latest/meta-data/", "169.254.169.254"),
        ("https://metadata.internal/v1", "169.254.169.254"),
        ("https://nat64-metadata.internal/v1", "64:ff9b::169.254.169.254"),
    ],
)
def test_validate_gateway_api_base_rejects_private_ips(url, resolved_ip):
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=_mock_getaddrinfo(resolved_ip),
    ):
        with pytest.raises(MlflowException, match="must not resolve to a non-public"):
            _validate_gateway_api_base(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://2130706433/v1",
        "https://127.1/v1",
        "https://0177.0.0.1/v1",
        "https://0/v1",
        "https://127.000.000.001/v1",
    ],
)
def test_validate_gateway_api_base_rejects_noncanonical_ip_literals(url):
    # Legacy numeric spellings are parsed differently by getaddrinfo and by socket.connect
    # (0177.0.0.1 is public 177.0.0.1 to the former and octal loopback to the latter), so
    # they are refused outright rather than resolved.
    with patch("mlflow.utils.validation.socket.getaddrinfo") as mock_getaddrinfo:
        with pytest.raises(MlflowException, match="not a canonical IP address literal"):
            _validate_gateway_api_base(url)
    mock_getaddrinfo.assert_not_called()


def test_validate_gateway_api_base_accepts_public_https_target():
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=_mock_getaddrinfo("8.8.8.8"),
    ):
        _validate_gateway_api_base("https://my-resource.openai.azure.com")


def test_validate_gateway_api_base_allowed_schemes_env_var(monkeypatch):
    monkeypatch.setenv("MLFLOW_GATEWAY_API_BASE_ALLOWED_SCHEMES", "http,https")
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=_mock_getaddrinfo("8.8.8.8"),
    ):
        _validate_gateway_api_base("http://api.example.com/v1")
        # Non-HTTP schemes stay rejected even with http enabled.
        with pytest.raises(MlflowException, match="Invalid Gateway secret api_base scheme"):
            _validate_gateway_api_base("ftp://api.example.com/v1")


def test_validate_gateway_api_base_allow_private_ips_env_var(monkeypatch):
    monkeypatch.setenv("MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS", "true")
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=_mock_getaddrinfo("127.0.0.1"),
    ) as mock_getaddrinfo:
        _validate_gateway_api_base("https://localhost:11434/v1")
    mock_getaddrinfo.assert_not_called()


@pytest.mark.parametrize(
    "auth_config",
    [
        None,
        {},
        {"auth_mode": "api_key"},
        {"api_base": ""},
        {"api_base": "   "},
    ],
)
def test_validate_gateway_secret_auth_config_skips_when_api_base_unset(auth_config):
    with patch("mlflow.utils.validation.socket.getaddrinfo") as mock_getaddrinfo:
        _validate_gateway_secret_auth_config(auth_config)
    mock_getaddrinfo.assert_not_called()


def test_validate_gateway_secret_auth_config_normalizes_api_base():
    assert _validate_gateway_secret_auth_config(None) is None
    assert _validate_gateway_secret_auth_config({}) is None
    # Blank means "use the provider default", so the key is dropped rather than stored.
    assert _validate_gateway_secret_auth_config({"auth_mode": "api_key", "api_base": "   "}) == {
        "auth_mode": "api_key"
    }
    assert _validate_gateway_secret_auth_config({"api_base": ""}) == {}
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=_mock_getaddrinfo("8.8.8.8"),
    ):
        assert _validate_gateway_secret_auth_config({
            "api_base": " https://api.example.com/v1 "
        }) == {"api_base": "https://api.example.com/v1"}


@pytest.mark.parametrize("secret_value", [None, {}, {"api_key": "sk-x", "api_version": "1"}])
def test_validate_gateway_secret_value_accepts_secret_keys(secret_value):
    _validate_gateway_secret_value(secret_value)


def test_validate_gateway_secret_value_rejects_api_base():
    with pytest.raises(MlflowException, match="secret_value must not contain 'api_base'") as exc:
        _validate_gateway_secret_value({"api_key": "sk-x", "api_base": "https://169.254.169.254/"})
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize("key", sorted(GATEWAY_REGION_KEYS))
@pytest.mark.parametrize("value", ["", "us-east-1", "europe-west4", "us-isob-east-1"])
def test_validate_gateway_secret_region_keys_accept_region_names(key, value):
    assert _validate_gateway_secret_auth_config({key: value}) == {key: value}
    _validate_gateway_secret_value({key: value})


@pytest.mark.parametrize("key", sorted(GATEWAY_REGION_KEYS))
@pytest.mark.parametrize(
    "value", ["evil.example", "evil.example/#", "US-EAST-1", "us-east-1\n", 1, 0, False, [], {}]
)
def test_validate_gateway_secret_region_keys_reject_non_region_names(key, value):
    with pytest.raises(MlflowException, match=f"auth_config '{key}' must contain only") as exc:
        _validate_gateway_secret_auth_config({key: value})
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    with pytest.raises(MlflowException, match=f"secret_value '{key}' must contain only"):
        _validate_gateway_secret_value({key: value})


@pytest.mark.parametrize("value", ["", "myorg-myaccount", "MYORG_MY_ACCOUNT", "xy12345.us-east-1"])
def test_validate_gateway_secret_accepts_snowflake_account_ids(value):
    config = {"account_id": value}
    assert _validate_gateway_secret_auth_config(config) == config
    _validate_gateway_secret_value(config)


@pytest.mark.parametrize("value", ["127.0.0.1:8443/x#", "user@example.com", "xy12345\n", 1, []])
def test_validate_gateway_secret_rejects_invalid_snowflake_account_ids(value):
    with pytest.raises(MlflowException, match="auth_config 'account_id' must contain only") as exc:
        _validate_gateway_secret_auth_config({"account_id": value})
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    # The rejected value isn't echoed, since it sits next to secrets.
    with pytest.raises(
        MlflowException, match="secret_value 'account_id' must contain only .* periods$"
    ) as exc:
        _validate_gateway_secret_value({"account_id": value})
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize(
    "key",
    [
        "base_url",
        "model_list",
        "fallbacks",
        "custom_llm_provider",
        "aws_bedrock_runtime_endpoint",
        "aws_sts_endpoint",
        "sagemaker_base_url",
        "gigachat_auth_url",
        "oauth_token_url",
        "anthropic_keycloak_token_url",
        "token_exchange_endpoint",
        "url",
        "wx_credentials",
        "watsonx_credentials",
        "context_window_fallback_dict",
        # LiteLLM would use it in place of the model definition's provider and model name.
        "model",
    ],
)
def test_validate_gateway_secret_auth_config_rejects_litellm_destination_aliases(key):
    # The LiteLLM provider spreads auth_config into litellm kwargs, where these keys steer the
    # request past the api_base check.
    with pytest.raises(MlflowException, match=f"auth_config must not contain '{key}'") as exc:
        _validate_gateway_secret_auth_config({"api_key": "x", key: "http://169.254.169.254/"})
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize(
    "key",
    [
        "base_url",
        "model_list",
        "fallbacks",
        "custom_llm_provider",
        "aws_bedrock_runtime_endpoint",
        "aws_sts_endpoint",
        "sagemaker_base_url",
        "gigachat_auth_url",
        "oauth_token_url",
        "anthropic_keycloak_token_url",
        "token_exchange_endpoint",
        "url",
        "wx_credentials",
        "watsonx_credentials",
        "context_window_fallback_dict",
        # LiteLLM would use it in place of the model definition's provider and model name.
        "model",
    ],
)
def test_validate_gateway_secret_value_rejects_litellm_destination_aliases(key):
    with pytest.raises(MlflowException, match=f"secret_value must not contain '{key}'"):
        _validate_gateway_secret_value({"api_key": "x", key: "http://169.254.169.254/"})


@pytest.mark.parametrize("key", ["vertex_credentials", "vertex_ai_credentials"])
@pytest.mark.parametrize(
    "value",
    [
        "",
        service_account_key(),
        service_account_key(token_uri="https://accounts.google.com/o/oauth2/token"),
        service_account_key(token_uri="https://oauth2.mtls.googleapis.com/token"),
        service_account_key(token_uri="https://oauth2-my-endpoint.p.googleapis.com/token"),
    ],
)
def test_validate_gateway_vertex_credentials_accepts_service_account_key(key, value):
    _validate_gateway_secret_value({key: value})


@pytest.mark.parametrize("key", ["vertex_credentials", "vertex_ai_credentials"])
@pytest.mark.parametrize("value", ["", service_account_key(), "/etc/service-account.json"])
def test_validate_gateway_secret_auth_config_rejects_vertex_credentials(key, value):
    # auth_config is stored unencrypted and returned by the API.
    with pytest.raises(
        MlflowException, match=f"auth_config must not contain '{key}'.*secret_value"
    ) as exc:
        _validate_gateway_secret_auth_config({"vertex_project": "my-project", key: value})
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert "PRIVATE KEY" not in exc.value.message
    assert "/etc/" not in exc.value.message


@pytest.mark.parametrize("key", ["vertex_credentials", "vertex_ai_credentials"])
@pytest.mark.parametrize(
    "value",
    [
        service_account_key(token_uri="http://127.0.0.1:8080/token"),
        service_account_key(token_uri="http://oauth2.googleapis.com/token"),
        service_account_key(token_uri="https://oauth2.googleapis.com.evil.example/token"),
        service_account_key(token_uri="https://user@oauth2.googleapis.com/token"),
        # Google URLs other than a token endpoint can redirect to a URL of the caller's choosing.
        service_account_key(
            token_uri="https://accounts.google.com/o/oauth2/v2/auth?client_id=id"
            "&redirect_uri=https://evil.example/cb&response_type=code&prompt=none"
        ),
        service_account_key(token_uri="https://storage.googleapis.com/bucket/token"),
        service_account_key(token_uri="https://oauth2.googleapis.com/token?next=evil.example"),
        service_account_key(token_uri="https://oauth2.googleapis.com:8443/token"),
        service_account_key(token_uri="https://oauth2.googleapis.com/token\n"),
        service_account_key(token_uri=None),
        service_account_key(auth_uri="https://evil.example/auth"),
        service_account_key(client_x509_cert_url="https://169.254.169.254/"),
        service_account_key(type="external_account"),
        json.dumps(["service_account"]),
        "/etc/service-account.json",
        pytest.param("1" * 5000, id="integer-too-long"),
        pytest.param("[" * 100_000, id="too-deeply-nested"),
    ],
)
def test_validate_gateway_vertex_credentials_rejects_untrusted_document(key, value):
    with pytest.raises(MlflowException, match=f"secret_value '{key}'") as exc:
        _validate_gateway_secret_value({key: value})
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert "evil" not in exc.value.message
    assert "/etc/" not in exc.value.message


def test_validate_gateway_vertex_credentials_requires_token_uri():
    info = json.loads(service_account_key())
    del info["token_uri"]
    with pytest.raises(MlflowException, match="'token_uri' must be a Google OAuth token endpoint"):
        _validate_gateway_secret_value({"vertex_credentials": json.dumps(info)})


def test_validate_gateway_vertex_credentials_reads_file_only_with_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", raising=False)
    path = tmp_path / "key.json"
    path.write_text(service_account_key(token_uri="http://127.0.0.1:8080/token"))
    with pytest.raises(MlflowException, match="must contain the service account key JSON"):
        _validate_gateway_secret_value({"vertex_credentials": str(path)})

    monkeypatch.setenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", "true")
    with pytest.raises(MlflowException, match="'token_uri' must be a Google OAuth token endpoint"):
        _validate_gateway_secret_value({"vertex_credentials": str(path)})
    path.write_text(service_account_key())
    _validate_gateway_secret_value({"vertex_credentials": str(path)})


@pytest.mark.parametrize("kind", ["missing", "not_json"])
def test_validate_gateway_vertex_credentials_rejects_unreadable_file(kind, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", "true")
    path = tmp_path / "key.json"
    if kind == "not_json":
        path.write_text("not json")
    with pytest.raises(MlflowException, match="must be a service account key JSON or a path"):
        _validate_gateway_secret_value({"vertex_credentials": str(path)})


@pytest.mark.skipif(is_windows(), reason="FIFOs and /dev/zero are POSIX-only")
@pytest.mark.parametrize("kind", ["fifo", "device", "oversized", "directory"])
def test_validate_gateway_vertex_credentials_rejects_non_regular_or_large_files(
    kind, tmp_path, monkeypatch
):
    monkeypatch.setenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", "true")
    path = tmp_path / "key.json"
    match kind:
        case "fifo":
            os.mkfifo(path)
        case "device":
            path = Path("/dev/zero")
        case "oversized":
            path.write_text(service_account_key(padding="x" * 64 * 1024))
        case "directory":
            path.mkdir()
    with pytest.raises(MlflowException, match="must be a service account key JSON or a path"):
        _validate_gateway_secret_value({"vertex_credentials": str(path)})


def _trulens_scorer(kwargs):
    return {
        "name": "poc",
        "third_party_scorer_data": {
            "module": "mlflow.genai.scorers.trulens",
            "class": "Coherence",
            "metric_name": "Coherence",
            "model": "openai:/gpt-4o",
            "kwargs": kwargs,
        },
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"api_base": "http://169.254.169.254/", "api_key": "canary"},
        {"base_url": "http://169.254.169.254/"},
        {"custom_llm_provider": "openai"},
        # trulens' LiteLLM provider forwards `completion_kwargs` into every litellm call.
        {"completion_kwargs": {"api_base": "http://169.254.169.254/"}},
        # deepeval wrappers forward `model_kwargs` to the underlying model.
        {"threshold": 0.5, "model_kwargs": {"base_url": "http://10.0.0.1/"}},
        {"model_list": [{"litellm_params": {"api_base": "http://10.0.0.1/"}}]},
    ],
)
def test_validate_third_party_scorer_data_rejects_destination_kwargs(kwargs):
    with pytest.raises(
        MlflowException, match="third_party_scorer_data.kwargs must not contain"
    ) as exc:
        _validate_third_party_scorer_data(_trulens_scorer(kwargs))
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize(
    "serialized_scorer",
    [
        {
            "name": "ensemble",
            "ensemble_scorer_data": {
                "ensemble_fn": "majority_vote",
                "scorers": [
                    {"name": "builtin", "builtin_scorer_class": "Safety"},
                    _trulens_scorer({"api_base": "http://169.254.169.254/"}),
                ],
            },
        },
        {
            "name": "nested-ensemble",
            "ensemble_scorer_data": {
                "ensemble_fn": "majority_vote",
                "scorers": [
                    {
                        "name": "inner",
                        "ensemble_scorer_data": {
                            "ensemble_fn": "majority_vote",
                            "scorers": [_trulens_scorer({"base_url": "http://10.0.0.1/"})],
                        },
                    }
                ],
            },
        },
        {
            "name": "memalign",
            "memory_augmented_judge_data": {
                "base_judge": _trulens_scorer({"api_base": "http://169.254.169.254/"}),
                "memories": [],
            },
        },
    ],
)
def test_validate_third_party_scorer_data_rejects_wrapped_scorers(serialized_scorer):
    with pytest.raises(MlflowException, match="third_party_scorer_data.kwargs must not contain"):
        _validate_third_party_scorer_data(serialized_scorer)


def test_validate_third_party_scorer_data_rejects_non_object_kwargs():
    # `dict([["api_base", url]])` yields the same mapping as a JSON object, so the list shape
    # must not slip past the key search.
    with pytest.raises(MlflowException, match="kwargs must be a JSON object, got list") as exc:
        _validate_third_party_scorer_data(
            _trulens_scorer([["api_base", "http://169.254.169.254/"]])
        )
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ([["api_base", "http://169.254.169.254/"]], {"api_base"}),
        ([["base_url", "http://a/"], ["fallbacks", []]], {"base_url", "fallbacks"}),
        ([["api_base", {"custom_llm_provider": "x"}]], {"api_base", "custom_llm_provider"}),
        ([[1, 2], ["api_base"], ["api_base", "u", "extra"], "api_base"], set()),
    ],
)
def test_find_destination_keys_handles_pair_lists_at_root(value, expected):
    assert _find_destination_keys(value) == expected


_PROPERTIES_SCHEMA = {
    "type": "object",
    "properties": {
        "url": {"type": "string"},
        "api_key": {"type": "object"},
        "token_exchange_endpoint": {"type": "string"},
        "wx_credentials": {"type": "object"},
        "watsonx_credentials": {"type": "object"},
        "context_window_fallback_dict": {"type": "object"},
    },
}
_TOOL = {"name": "fetch", "parameters": _PROPERTIES_SCHEMA}
_SCHEMA_OPTIONS = [
    {
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "r", "schema": _PROPERTIES_SCHEMA},
        }
    },
    {"tools": [{"type": "function", "function": _TOOL}]},
    {"functions": [_TOOL]},
]


@pytest.mark.parametrize("options", _SCHEMA_OPTIONS)
def test_scorer_options_accept_option_names_as_schema_property_names(options):
    # Property names in a JSON schema are the user's data, not LiteLLM options.
    _validate_scorer_destination_options(_instructions_judge(options))
    _validate_scorer_destination_options(_trulens_scorer({"completion_kwargs": options}))
    _validate_scorer_destination_options(
        _trulens_scorer({"completion_kwargs": [[key, value] for key, value in options.items()]})
    )


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({**_SCHEMA_OPTIONS[0], "url": "http://h/"}, {"url"}),
        ({**_SCHEMA_OPTIONS[0], "extra_body": {"url": "http://h/"}}, {"url"}),
        *(
            ({**_SCHEMA_OPTIONS[0], "extra_body": {key: "http://h/"}}, {key})
            for key in (
                "token_exchange_endpoint",
                "wx_credentials",
                "watsonx_credentials",
                "context_window_fallback_dict",
            )
        ),
        (
            {**_SCHEMA_OPTIONS[0], "context_window_fallback_dict": {"m": "big"}},
            {"context_window_fallback_dict"},
        ),
        ({"response_format": {"api_base": "http://h/"}}, {"api_base"}),
        ([["tools", [{"base_url": "http://h/"}]], ["url", "http://h/"]], {"base_url", "url"}),
    ],
)
def test_find_destination_keys_still_reads_options_around_json_schemas(options, expected):
    assert _find_destination_keys(options) == expected


def test_validate_third_party_scorer_data_rejects_pair_list_in_nested_options():
    with pytest.raises(MlflowException, match="must not contain 'api_base'"):
        _validate_third_party_scorer_data(
            _trulens_scorer({"completion_kwargs": [["api_base", "http://169.254.169.254/"]]})
        )


def test_validate_third_party_scorer_data_names_every_offending_key():
    with pytest.raises(MlflowException, match="'api_base', 'base_url'"):
        _validate_third_party_scorer_data(
            _trulens_scorer({
                "api_base": "http://a/",
                "completion_kwargs": {"base_url": "http://b/"},
            })
        )


@pytest.mark.parametrize("key", sorted(GATEWAY_REGION_KEYS))
@pytest.mark.parametrize("value", ["us-east-1.example.com", "US-EAST-1", "us-east-1\n", 1])
def test_validate_third_party_scorer_data_rejects_non_region_names(key, value):
    with pytest.raises(
        MlflowException, match=f"third_party_scorer_data.kwargs '{key}' must contain only"
    ) as exc:
        _validate_third_party_scorer_data(_trulens_scorer({key: value}))
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize(
    "serialized_scorer",
    [
        _trulens_scorer({"account_id": "127.0.0.1:8443/x#"}),
        _trulens_scorer({"completion_kwargs": {"account_id": "myorg-myaccount.example.com/x#"}}),
        _trulens_scorer({"completion_kwargs": [["account_id", "xy12345.us-east-1\n"]]}),
        _trulens_scorer({"model_kwargs": {"extra": [{"account_id": 1}]}}),
    ],
)
def test_validate_third_party_scorer_data_rejects_invalid_snowflake_account_ids(serialized_scorer):
    with pytest.raises(
        MlflowException, match="'account_id' must contain only letters, digits, underscores"
    ) as exc:
        _validate_third_party_scorer_data(serialized_scorer)
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize(
    "serialized_scorer",
    [
        # trulens' LiteLLM provider forwards `completion_kwargs` into every litellm call.
        _trulens_scorer({"completion_kwargs": {"aws_region_name": "us-east-1.example.com"}}),
        _trulens_scorer({"completion_kwargs": [["aws_region_name", "us-east-1.example.com"]]}),
        _trulens_scorer({"model_kwargs": {"extra": [{"vertex_location": "us.example.com"}]}}),
        {
            "name": "ensemble",
            "ensemble_scorer_data": {
                "ensemble_fn": "majority_vote",
                "scorers": [
                    _trulens_scorer({"completion_kwargs": {"vertex_ai_location": "US"}}),
                ],
            },
        },
    ],
)
def test_validate_third_party_scorer_data_rejects_nested_non_region_names(serialized_scorer):
    with pytest.raises(MlflowException, match="must contain only lowercase letters") as exc:
        _validate_third_party_scorer_data(serialized_scorer)
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize(
    "serialized_scorer",
    [
        _trulens_scorer({}),
        _trulens_scorer(None),
        _trulens_scorer({"threshold": 0.7, "temperature": 0.0}),
        _trulens_scorer({"aws_region_name": "us-east-1"}),
        _trulens_scorer({"vertex_location": "europe-west4", "vertex_ai_location": ""}),
        _trulens_scorer({"completion_kwargs": {"aws_region_name": "us-isob-east-1"}}),
        _trulens_scorer({"oci_region": "us-ashburn-1"}),
        _trulens_scorer({"completion_kwargs": [["vertex_location", "us-central1"]]}),
        _trulens_scorer({"completion_kwargs": [[["aws_region_name"], "x"]]}),
        _trulens_scorer({"account_id": "myorg-myaccount"}),
        _trulens_scorer({"completion_kwargs": {"account_id": "xy12345.us-east-1.aws"}}),
        {"name": "builtin", "builtin_scorer_class": "Safety"},
        {"name": "not-a-dict", "third_party_scorer_data": "x"},
        {
            "name": "ensemble",
            "ensemble_scorer_data": {
                "ensemble_fn": "majority_vote",
                "scorers": [
                    {"name": "builtin", "builtin_scorer_class": "Safety"},
                    _trulens_scorer({"threshold": 0.7}),
                ],
            },
        },
        {"name": "pairs-of-numbers", "third_party_scorer_data": {"kwargs": {"x": [[1, 2]]}}},
    ],
)
def test_validate_third_party_scorer_data_accepts_benign_payloads(serialized_scorer):
    _validate_third_party_scorer_data(serialized_scorer)


def _instructions_judge(inference_params):
    return {
        "name": "judge",
        "instructions_judge_pydantic_data": {
            "instructions": "Is {{ outputs }} polite?",
            "model": "hosted_vllm:/x",
            "inference_params": inference_params,
        },
    }


def _builtin_judge(inference_params):
    return {
        "name": "correctness",
        "builtin_scorer_class": "Correctness",
        "builtin_scorer_pydantic_data": {
            "name": "correctness",
            "model": "hosted_vllm:/x",
            "inference_params": inference_params,
        },
    }


@pytest.mark.parametrize(
    ("make_scorer", "field"),
    [
        (_instructions_judge, "instructions_judge_pydantic_data"),
        (_builtin_judge, "builtin_scorer_pydantic_data"),
    ],
)
@pytest.mark.parametrize("key", sorted(GATEWAY_DESTINATION_KEYS))
def test_validate_judge_inference_params_rejects_destination_keys(make_scorer, field, key):
    # The LiteLLM judge adapter merges inference_params last, so any of these would take
    # precedence over the endpoint configured on the server.
    with pytest.raises(
        MlflowException, match=f"{field}.inference_params must not contain '{key}'"
    ) as exc:
        _validate_judge_inference_params(
            make_scorer({"temperature": 0.0, key: "http://localhost:8000/v1"})
        )
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize(
    "inference_params",
    [
        {"fallbacks": [{"model": "openai/gpt-4o", "api_base": "http://localhost:8000/v1"}]},
        {"extra_body": {"base_url": "http://localhost:8001/v1"}},
        {"extra_body": [["api_base", "http://localhost:8001/v1"]]},
    ],
)
def test_validate_judge_inference_params_rejects_nested_destination_keys(inference_params):
    with pytest.raises(MlflowException, match="inference_params must not contain"):
        _validate_judge_inference_params(_instructions_judge(inference_params))


@pytest.mark.parametrize(
    "serialized_scorer",
    [
        {
            "name": "ensemble",
            "ensemble_scorer_data": {
                "ensemble_fn": "majority_vote",
                "scorers": [
                    {"name": "builtin", "builtin_scorer_class": "Safety"},
                    _instructions_judge({"api_base": "http://localhost:8000/v1"}),
                ],
            },
        },
        {
            "name": "nested-ensemble",
            "ensemble_scorer_data": {
                "ensemble_fn": "majority_vote",
                "scorers": [
                    {
                        "name": "inner",
                        "ensemble_scorer_data": {
                            "ensemble_fn": "majority_vote",
                            "scorers": [_builtin_judge({"base_url": "http://localhost:8001/v1"})],
                        },
                    }
                ],
            },
        },
        {
            "name": "memalign",
            "memory_augmented_judge_data": {
                "base_judge": _instructions_judge({"api_base": "http://localhost:8000/v1"}),
                "semantic_memory": [],
            },
        },
    ],
)
def test_validate_judge_inference_params_rejects_wrapped_judges(serialized_scorer):
    with pytest.raises(MlflowException, match="inference_params must not contain"):
        _validate_judge_inference_params(serialized_scorer)


def test_validate_judge_inference_params_rejects_non_object_params():
    # `dict.update` also accepts a list of key/value pairs, so the shape is checked before the
    # key search.
    with pytest.raises(
        MlflowException, match="inference_params must be a JSON object, got list"
    ) as exc:
        _validate_judge_inference_params(
            _instructions_judge([["api_base", "http://localhost:8000/v1"]])
        )
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


def test_validate_judge_inference_params_names_every_offending_key():
    with pytest.raises(MlflowException, match="'api_base', 'custom_llm_provider'"):
        _validate_judge_inference_params(
            _instructions_judge({"api_base": "http://a/", "custom_llm_provider": "openai"})
        )


@pytest.mark.parametrize(
    ("make_scorer", "field"),
    [
        (_instructions_judge, "instructions_judge_pydantic_data"),
        (_builtin_judge, "builtin_scorer_pydantic_data"),
    ],
)
@pytest.mark.parametrize("key", sorted(GATEWAY_REGION_KEYS))
@pytest.mark.parametrize("value", ["us-east-1.example.com", "US-EAST-1", "us-east-1\n", 1])
def test_validate_judge_inference_params_rejects_non_region_names(make_scorer, field, key, value):
    with pytest.raises(
        MlflowException, match=f"{field}.inference_params '{key}' must contain only"
    ) as exc:
        _validate_judge_inference_params(make_scorer({key: value}))
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize(
    ("make_scorer", "field"),
    [
        (_instructions_judge, "instructions_judge_pydantic_data"),
        (_builtin_judge, "builtin_scorer_pydantic_data"),
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        "127.0.0.1:8443/x#",
        "myorg-myaccount.example.com/x",
        "myorg-myaccount?x",
        "user@example.com",
        "xy12345.us-east-1\n",
        1,
    ],
)
def test_validate_judge_inference_params_rejects_invalid_snowflake_account_ids(
    make_scorer, field, value
):
    with pytest.raises(
        MlflowException, match=f"{field}.inference_params 'account_id' must contain only"
    ) as exc:
        _validate_judge_inference_params(make_scorer({"account_id": value, "api_key": "k"}))
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


def test_validate_judge_inference_params_hides_rejected_account_id_when_asked():
    with pytest.raises(MlflowException, match="periods$"):
        _validate_judge_inference_params(
            _instructions_judge({"account_id": "127.0.0.1:8443/x#"}), show_value=False
        )


@pytest.mark.parametrize(
    "serialized_scorer",
    [
        _instructions_judge(None),
        _instructions_judge({}),
        _instructions_judge({"temperature": 0.0, "max_tokens": 256, "top_p": 0.9}),
        _builtin_judge({"temperature": 0.0}),
        _instructions_judge({"aws_region_name": "us-east-1"}),
        _builtin_judge({"vertex_location": "europe-west4", "vertex_ai_location": ""}),
        _instructions_judge({"oci_region": "us-ashburn-1"}),
        _instructions_judge({"account_id": "myorg-myaccount", "api_key": "k"}),
        _instructions_judge({"account_id": "MYORG_MY_ACCOUNT"}),
        _builtin_judge({"account_id": "xy12345.us-east-1.aws"}),
        _instructions_judge({"account_id": ""}),
        {"name": "judge", "instructions_judge_pydantic_data": {"instructions": "x", "model": "y"}},
        {"name": "builtin", "builtin_scorer_class": "Safety"},
        {"name": "not-a-dict", "instructions_judge_pydantic_data": "x"},
        _trulens_scorer({"threshold": 0.7}),
    ],
)
def test_validate_judge_inference_params_accepts_benign_payloads(serialized_scorer):
    _validate_judge_inference_params(serialized_scorer)


@pytest.mark.parametrize(
    ("make_scorer", "field"),
    [
        (
            lambda v: _trulens_scorer({"vertex_credentials": v}),
            "third_party_scorer_data.kwargs 'vertex_credentials'",
        ),
        (
            lambda v: _trulens_scorer({"completion_kwargs": {"vertex_ai_credentials": v}}),
            "third_party_scorer_data.kwargs 'vertex_ai_credentials'",
        ),
        (
            lambda v: _trulens_scorer({"completion_kwargs": [["vertex_credentials", v]]}),
            "third_party_scorer_data.kwargs 'vertex_credentials'",
        ),
        (
            lambda v: _instructions_judge({"vertex_credentials": v}),
            "instructions_judge_pydantic_data.inference_params 'vertex_credentials'",
        ),
        (
            lambda v: _builtin_judge({"vertex_ai_credentials": v}),
            "builtin_scorer_pydantic_data.inference_params 'vertex_ai_credentials'",
        ),
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        service_account_key(token_uri="http://127.0.0.1:8080/token"),
        service_account_key(type="external_account"),
        "/etc/service-account.json",
    ],
)
def test_validate_scorer_destination_options_checks_vertex_credentials(make_scorer, field, value):
    with pytest.raises(MlflowException, match=field) as exc:
        _validate_scorer_destination_options(make_scorer(value))
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert "127.0.0.1" not in exc.value.message
    assert "/etc/" not in exc.value.message
    _validate_scorer_destination_options(make_scorer(service_account_key()))
    _validate_scorer_destination_options(make_scorer(""))


@pytest.mark.parametrize(
    "make_scorer",
    [
        lambda v: _trulens_scorer({"completion_kwargs": {"vertex_credentials": v}}),
        lambda v: _instructions_judge({"vertex_credentials": v}),
        lambda v: _builtin_judge({"vertex_ai_credentials": v}),
    ],
)
def test_validate_scorer_destination_options_rejects_vertex_credentials_file_with_opt_in(
    make_scorer, tmp_path, monkeypatch
):
    # Scorer options keep the path, so the file would be read again when the scorer runs.
    monkeypatch.setenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", "true")
    path = tmp_path / "key.json"
    path.write_text(service_account_key())
    _validate_gateway_secret_value({"vertex_credentials": str(path)})
    with pytest.raises(MlflowException, match="must contain the service account key JSON"):
        _validate_scorer_destination_options(make_scorer(str(path)))


_OCI_KEY_FILE = "/made/up/oci_api_key.pem"


@pytest.mark.parametrize(
    ("validate", "source"),
    [
        (_validate_gateway_secret_auth_config, "auth_config"),
        (_validate_gateway_secret_value, "secret_value"),
    ],
)
def test_validate_gateway_secret_accepts_oci_key_file_only_with_opt_in(
    validate, source, monkeypatch
):
    monkeypatch.delenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", raising=False)
    with pytest.raises(MlflowException, match=f"{source} must not contain 'oci_key_file'") as exc:
        validate({"oci_user": "u", "oci_key_file": _OCI_KEY_FILE})
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert _OCI_KEY_FILE not in exc.value.message
    assert "as 'oci_key' in a gateway secret's secret_value" in exc.value.message
    validate({"oci_user": "u", "oci_key_file": ""})
    validate({"oci_user": "u", "oci_key": "key content"})

    monkeypatch.setenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", "true")
    validate({"oci_user": "u", "oci_key_file": _OCI_KEY_FILE})


_OCI_KEY_FILE_SCHEMA = {
    "type": "object",
    "properties": {"oci_key_file": {"type": "string"}},
    "required": ["oci_key_file"],
}
_TOOL_WITH_OCI_KEY_FILE_EXAMPLE = {
    "name": "f",
    "input_schema": _OCI_KEY_FILE_SCHEMA,
    "input_examples": [{"oci_key_file": "example.pem"}],
}
_OCI_KEY_FILE_SOURCE = {
    "judge": "instructions_judge_pydantic_data.inference_params",
    "builtin": "builtin_scorer_pydantic_data.inference_params",
    "third_party": "third_party_scorer_data.kwargs",
}


@pytest.mark.parametrize(
    ("make_scorer", "source"),
    [
        (_instructions_judge, _OCI_KEY_FILE_SOURCE["judge"]),
        (_builtin_judge, _OCI_KEY_FILE_SOURCE["builtin"]),
        (_trulens_scorer, _OCI_KEY_FILE_SOURCE["third_party"]),
        (
            lambda options: _trulens_scorer({"completion_kwargs": options}),
            _OCI_KEY_FILE_SOURCE["third_party"],
        ),
        (
            lambda options: _trulens_scorer({"completion_kwargs": {"model_kwargs": options}}),
            _OCI_KEY_FILE_SOURCE["third_party"],
        ),
        (
            lambda options: _trulens_scorer({
                "completion_kwargs": list(map(list, options.items()))
            }),
            _OCI_KEY_FILE_SOURCE["third_party"],
        ),
    ],
)
@pytest.mark.parametrize(
    "options",
    [
        {"temperature": 0.0},
        {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "r", "schema": _OCI_KEY_FILE_SCHEMA},
            }
        },
        {"response_format": {"type": "json_object", "response_schema": _OCI_KEY_FILE_SCHEMA}},
        {"tools": [{"type": "function", "function": {"parameters": _OCI_KEY_FILE_SCHEMA}}]},
        {"tools": [_TOOL_WITH_OCI_KEY_FILE_EXAMPLE]},
        {"functions": [{"name": "f", "parameters": _OCI_KEY_FILE_SCHEMA}]},
    ],
)
def test_validate_scorer_destination_options_accepts_oci_key_file_only_with_opt_in(
    make_scorer, source, options, monkeypatch
):
    monkeypatch.delenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", raising=False)
    # A schema property or example field named like the option is the user's data.
    _validate_scorer_destination_options(make_scorer(options))
    _validate_scorer_destination_options(make_scorer({**options, "oci_key_file": ""}))
    with_path = make_scorer({**options, "oci_key_file": _OCI_KEY_FILE})
    with pytest.raises(MlflowException, match=f"{source} must not contain 'oci_key_file'") as exc:
        _validate_scorer_destination_options(with_path)
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert _OCI_KEY_FILE not in exc.value.message

    monkeypatch.setenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", "true")
    _validate_scorer_destination_options(with_path)


@pytest.mark.parametrize(
    "serialized_scorer",
    [
        # Only schemas and examples inside these options are data.
        _trulens_scorer({
            "response_format": {"type": "json_object", "oci_key_file": _OCI_KEY_FILE}
        }),
        _trulens_scorer({"tools": [{"type": "function", "oci_key_file": _OCI_KEY_FILE}]}),
        {"ensemble_scorer_data": {"scorers": [_builtin_judge({"oci_key_file": _OCI_KEY_FILE})]}},
        {
            "memory_augmented_judge_data": {
                "base_judge": _instructions_judge({"oci_key_file": _OCI_KEY_FILE})
            }
        },
    ],
)
def test_validate_scorer_destination_options_rejects_oci_key_file_around_schemas_and_in_wrappers(
    serialized_scorer, monkeypatch
):
    monkeypatch.delenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", raising=False)
    with pytest.raises(MlflowException, match="must not contain 'oci_key_file'") as exc:
        _validate_scorer_destination_options({"name": "scorer", **serialized_scorer})
    assert _OCI_KEY_FILE not in exc.value.message


@pytest.mark.parametrize(
    ("serialized_scorer", "field"),
    [
        (
            _trulens_scorer({"aws_region_name": "us-east-1.example.com"}),
            "third_party_scorer_data.kwargs 'aws_region_name'",
        ),
        (
            _instructions_judge({"vertex_location": "us-east-1.example.com"}),
            "instructions_judge_pydantic_data.inference_params 'vertex_location'",
        ),
    ],
)
def test_validate_scorer_destination_options_can_leave_out_rejected_values(
    serialized_scorer, field
):
    with pytest.raises(MlflowException, match=f"{field} must contain only") as exc:
        _validate_scorer_destination_options(serialized_scorer)
    assert "us-east-1.example.com" in exc.value.message

    with pytest.raises(MlflowException, match=f"{field} must contain only") as exc:
        _validate_scorer_destination_options(serialized_scorer, show_value=False)
    assert "us-east-1.example.com" not in exc.value.message


@pytest.mark.parametrize(
    "make_scorer",
    [
        lambda v: _instructions_judge({"api_key": v}),
        lambda v: _builtin_judge({"api_key": v}),
        lambda v: _trulens_scorer({"api_key": v}),
        lambda v: _trulens_scorer({"completion_kwargs": {"api_key": v}}),
        lambda v: _trulens_scorer({"completion_kwargs": [["api_key", v]]}),
    ],
)
@pytest.mark.parametrize(
    "make_value",
    [
        lambda key: key,
        json.dumps,
        lambda key: f" \n{json.dumps(key)}\t",
        lambda key: json.dumps(json.dumps(key)),
    ],
)
def test_validate_scorer_destination_options_rejects_json_object_api_key(make_scorer, make_value):
    # LiteLLM's SAP provider reads the hosts to call from such a key.
    service_key = {"clientsecret": "canary", "serviceurls": {"AI_API_URL": "http://127.0.0.1"}}
    with pytest.raises(MlflowException, match="'api_key' must not be a JSON object") as exc:
        _validate_scorer_destination_options(make_scorer(make_value(service_key)))
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert "canary" not in exc.value.message
    assert "127.0.0.1" not in exc.value.message


@pytest.mark.parametrize("make_scorer", [_instructions_judge, _trulens_scorer])
@pytest.mark.parametrize(
    "api_key",
    [
        "sk-123",
        "",
        None,
        "123",
        '"quoted"',
        '"\\"sk-123\\""',
        "[]",
        "{not json",
        pytest.param("[" * 100_000, id="too-deeply-nested"),
    ],
)
def test_validate_scorer_destination_options_accepts_plain_api_key(make_scorer, api_key):
    _validate_scorer_destination_options(make_scorer({"api_key": api_key}))


@pytest.mark.parametrize(
    "serialized_scorer",
    [
        {"instructions_judge_pydantic_data": {"model": "oobabooga:/http://127.0.0.1/x"}},
        {"instructions_judge_pydantic_data": {"model": "huggingface:/HTTPS://127.0.0.1/x"}},
        {"builtin_scorer_pydantic_data": {"model": "oobabooga:/http://127.0.0.1/x"}},
        {"third_party_scorer_data": {"model": "oobabooga:/http://127.0.0.1/x"}},
        _instructions_judge({"model": "oobabooga/http://127.0.0.1/x"}),
        _trulens_scorer({"model": "oobabooga/http://127.0.0.1/x"}),
        {
            "memory_augmented_judge_data": {
                "base_judge": _instructions_judge(None),
                "embedding_model": "huggingface:/http://127.0.0.1/x",
            },
        },
        {
            "ensemble_scorer_data": {
                "scorers": [
                    {"builtin_scorer_pydantic_data": {"model": "oobabooga:/http://127.0.0.1/x"}}
                ]
            },
        },
    ],
)
def test_validate_scorer_destination_options_rejects_url_model(serialized_scorer):
    with pytest.raises(MlflowException, match="must be a model name, not a URL") as exc:
        _validate_scorer_destination_options({"name": "judge", **serialized_scorer})
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert "gateway:/<name>" in exc.value.message
    assert "127.0.0.1" not in exc.value.message


_SCHEMA_WITH_URL_MODEL = {
    "type": "object",
    "properties": {"model": {"type": "string"}},
    "examples": [{"model": "https://example.com/model"}],
}
_OPTIONS_WITH_URL_MODEL_IN_SCHEMA = [
    {"response_format": {"type": "json_schema", "json_schema": {"schema": _SCHEMA_WITH_URL_MODEL}}},
    {"response_format": {"type": "json_object", "response_schema": _SCHEMA_WITH_URL_MODEL}},
    {"tools": [{"type": "function", "function": {"parameters": _SCHEMA_WITH_URL_MODEL}}]},
    {"tools": [{"name": "f", "input_schema": _SCHEMA_WITH_URL_MODEL}]},
    {"tools": [{"name": "f", "input_examples": [{"model": "https://example.com/model"}]}]},
    {"functions": [{"name": "f", "parameters": _SCHEMA_WITH_URL_MODEL}]},
]


@pytest.mark.parametrize("make_scorer", [_instructions_judge, _builtin_judge, _trulens_scorer])
@pytest.mark.parametrize("options", _OPTIONS_WITH_URL_MODEL_IN_SCHEMA)
def test_validate_scorer_destination_options_accepts_url_model_in_schema(make_scorer, options):
    _validate_scorer_destination_options(make_scorer(options))
    # The same value is still refused as the model to call.
    with pytest.raises(MlflowException, match="must be a model name, not a URL"):
        _validate_scorer_destination_options(
            make_scorer({**options, "model": "https://example.com/model"})
        )


def test_validate_scorer_destination_options_accepts_url_model_in_schema_pairs():
    options = [[key, value] for key, value in _OPTIONS_WITH_URL_MODEL_IN_SCHEMA[0].items()]
    _validate_scorer_destination_options(_trulens_scorer({"completion_kwargs": options}))
    with pytest.raises(MlflowException, match="must be a model name, not a URL"):
        _validate_scorer_destination_options(
            _trulens_scorer({
                "completion_kwargs": [*options, ["model", "https://example.com/model"]]
            })
        )


@pytest.mark.parametrize("make_scorer", [_instructions_judge, _builtin_judge, _trulens_scorer])
@pytest.mark.parametrize("wrap", [dict, lambda options: {"extra_body": options}])
@pytest.mark.parametrize(
    "key", ["schema", "response_schema", "parameters", "input_schema", "input_examples"]
)
def test_validate_scorer_destination_options_rejects_url_model_outside_schema_options(
    make_scorer, wrap, key
):
    options = wrap({key: {"model": "https://example.com/model"}})
    with pytest.raises(MlflowException, match="must be a model name, not a URL"):
        _validate_scorer_destination_options(make_scorer(options))


def test_validate_scorer_destination_options_rejects_url_model_of_tool():
    options = {"tools": [{"type": "custom_tool", "model": "https://example.com/model"}]}
    with pytest.raises(MlflowException, match="must be a model name, not a URL"):
        _validate_scorer_destination_options(_instructions_judge(options))


_MODEL_NAMES = [
    None,
    "databricks",
    "openai:/gpt-4o",
    "gateway:/my-endpoint",
    "huggingface:/meta-llama/Llama-3.1-8B",
    "bedrock:/arn:aws:bedrock:us-east-1:123:inference-profile/us.model-v1:0",
]


@pytest.mark.parametrize("model", _MODEL_NAMES)
def test_model_checks_accept_plain_names(model):
    _validate_scorer_destination_options({"instructions_judge_pydantic_data": {"model": model}})
    _validate_prompt_optimizer_config({"reflection_model": model})


def test_validate_prompt_optimizer_config_rejects_url_reflection_model():
    with pytest.raises(
        MlflowException, match="'reflection_model' must be a model name, not a URL"
    ) as exc:
        _validate_prompt_optimizer_config({"reflection_model": "oobabooga:/http://127.0.0.1/x"})
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert "127.0.0.1" not in exc.value.message


def test_validate_gateway_secret_auth_config_rejects_private_api_base():
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=_mock_getaddrinfo("169.254.169.254"),
    ):
        with pytest.raises(MlflowException, match="must not resolve to a non-public"):
            _validate_gateway_secret_auth_config({
                "auth_mode": "api_key",
                "api_base": "https://169.254.169.254/latest",
            })


def test_validate_gateway_secret_auth_config_rejects_private_auth_url():
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=_mock_getaddrinfo("10.0.0.1"),
    ):
        with pytest.raises(MlflowException, match="must not resolve to a non-public"):
            _validate_gateway_secret_auth_config({
                "auth_url": "https://auth.internal/oauth/token",
            })


def test_validate_gateway_secret_auth_config_accepts_public_api_base():
    with patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        side_effect=_mock_getaddrinfo("8.8.8.8"),
    ):
        _validate_gateway_secret_auth_config({
            "auth_mode": "api_key",
            "api_base": "https://api.example.com/v1",
        })


@pytest.mark.parametrize("value", [None, "", "a" * 5])
def test_validate_text_field_accepts_values_within_limit(value):
    _validate_text_field("Field", value, 5)


@pytest.mark.parametrize(
    ("value", "match"),
    [
        ("a" * 6, "'Field' exceeds the maximum length of 5"),
        ("a\x00b", "'Field' cannot contain NUL"),
    ],
)
def test_validate_text_field_rejects_values_the_database_would_refuse(value, match):
    with pytest.raises(MlflowException, match=match) as exc:
        _validate_text_field("Field", value, 5)
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.fixture
def serve_artifacts_from(monkeypatch):
    def _set(artifacts_destination):
        monkeypatch.setenv("_MLFLOW_SERVER_SERVE_ARTIFACTS", "true")
        monkeypatch.setenv("_MLFLOW_SERVER_ARTIFACT_DESTINATION", artifacts_destination)

    return _set


@pytest.mark.parametrize(
    "archive_subpath", ["", "trace-archive", "trace-archive/", "./trace-archive", "a/../archive"]
)
def test_validate_trace_archival_repository_support_rejects_location_in_artifacts_destination(
    tmp_path, serve_artifacts_from, archive_subpath
):
    destination = tmp_path / "artifacts"
    destination.mkdir()
    serve_artifacts_from(str(destination))
    location = destination.as_uri() + "/" + archive_subpath

    with pytest.raises(MlflowException, match="overlaps the artifacts destination") as exc:
        _validate_trace_archival_repository_support(location, parameter_name="location")
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


def test_validate_trace_archival_repository_support_rejects_artifacts_destination_in_location(
    tmp_path, serve_artifacts_from
):
    serve_artifacts_from(str(tmp_path / "archive" / "workspaces"))

    with pytest.raises(MlflowException, match="overlaps the artifacts destination"):
        _validate_trace_archival_repository_support((tmp_path / "archive").as_uri())


def test_validate_trace_archival_repository_support_rejects_relative_artifacts_destination(
    tmp_path, monkeypatch, serve_artifacts_from
):
    monkeypatch.chdir(tmp_path)
    serve_artifacts_from("./mlartifacts")

    with pytest.raises(MlflowException, match="overlaps the artifacts destination"):
        _validate_trace_archival_repository_support((tmp_path / "mlartifacts" / "a").as_uri())


@pytest.mark.skipif(is_windows(), reason="Symlinks require extra privileges on Windows")
def test_validate_trace_archival_repository_support_rejects_symlink_into_artifacts_destination(
    tmp_path, serve_artifacts_from
):
    destination = tmp_path / "artifacts"
    (destination / "archive").mkdir(parents=True)
    (tmp_path / "link").symlink_to(destination / "archive")
    serve_artifacts_from(str(destination))

    with pytest.raises(MlflowException, match="overlaps the artifacts destination"):
        _validate_trace_archival_repository_support((tmp_path / "link").as_uri())


def test_validate_trace_archival_repository_support_rejects_run_and_model_uris(
    tmp_path, serve_artifacts_from
):
    destination = tmp_path / "artifacts"
    experiment_id = mlflow.create_experiment(
        "archive", artifact_location=(destination / "1").as_uri()
    )
    with mlflow.start_run(experiment_id=experiment_id) as run:
        pass
    model = mlflow.initialize_logged_model(name="model", experiment_id=experiment_id)
    locations = [f"runs:/{run.info.run_id}/archive", f"models:/{model.model_id}"]

    for location in locations:
        assert _validate_trace_archival_repository_support(location) == location

    serve_artifacts_from(str(destination))
    for location in locations:
        with pytest.raises(MlflowException, match="when the server proxies artifacts") as exc:
            _validate_trace_archival_repository_support(location)
        assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_validate_trace_archival_repository_support_rejects_http_uris(
    tmp_path, serve_artifacts_from, scheme
):
    location = f"{scheme}://localhost:5000/api/2.0/mlflow-artifacts/artifacts/archive"
    assert _validate_trace_archival_repository_support(location) == location

    serve_artifacts_from(str(tmp_path / "artifacts"))
    with pytest.raises(MlflowException, match=f"cannot use the `{scheme}:` scheme") as exc:
        _validate_trace_archival_repository_support(location)
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize("archive_name", ["archive", "artifacts-archive", "artifact"])
def test_validate_trace_archival_repository_support_accepts_location_outside_destination(
    tmp_path, serve_artifacts_from, archive_name
):
    serve_artifacts_from(str(tmp_path / "artifacts"))
    location = (tmp_path / archive_name).as_uri()

    assert _validate_trace_archival_repository_support(location) == location


def test_validate_trace_archival_repository_support_ignores_destination_when_not_serving(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("_MLFLOW_SERVER_SERVE_ARTIFACTS", raising=False)
    monkeypatch.setenv("_MLFLOW_SERVER_ARTIFACT_DESTINATION", str(tmp_path))
    location = (tmp_path / "archive").as_uri()

    assert _validate_trace_archival_repository_support(location) == location


def test_validate_trace_archival_repository_support_does_not_require_flask(tmp_path):
    # Clients that use a database tracking URI directly reach this check without the server extras.
    code = """
import sys

sys.modules["flask"] = None

from mlflow.utils.validation import _validate_trace_archival_repository_support

_validate_trace_archival_repository_support(sys.argv[1])
"""
    subprocess.check_call([sys.executable, "-c", code, (tmp_path / "archive").as_uri()])


@pytest.mark.parametrize(
    ("location", "artifacts_destination"),
    [
        ("s3://bucket/artifacts/archive", "s3://bucket/artifacts"),
        ("s3://bucket/artifacts", "s3://bucket/artifacts/"),
        ("s3://Bucket/artifacts/archive", "S3://bucket/artifacts"),
        ("s3://bucket/artifacts//./archive", "s3://bucket/artifacts"),
        ("s3://bucket//artifacts/archive", "s3://bucket//artifacts"),
        ("s3://bucket//archive", "s3://bucket/"),
        ("s3://bucket//archive", "s3://bucket//"),
        ("s3://bucket", "s3://bucket/artifacts"),
        ("gs://bucket/artifacts/archive", "gs://bucket/artifacts"),
        (
            "abfss://data@account.dfs.core.windows.net/artifacts/archive",
            "wasbs://data@account.blob.core.windows.net/artifacts",
        ),
        (
            "abfss://data@account.dfs.core.windows.net/%61rtifacts/archive",
            "abfss://data@account.dfs.core.windows.net/artifacts",
        ),
        (
            "abfss://data@account.dfs.core.windows.net/my%20artifacts/archive",
            "abfss://data@account.dfs.core.windows.net/my artifacts",
        ),
        (
            "abfss://data@account.dfs.core.windows.net:443/artifacts/archive",
            "abfss://data@account.dfs.core.windows.net/artifacts",
        ),
        (
            "abfss://data@account.privatelink.dfs.core.windows.net/artifacts/archive",
            "abfss://data@account.dfs.core.windows.net/artifacts",
        ),
        (
            "wasbs://data@account.blob.core.windows.net/x/../artifacts/archive",
            "wasbs://data@account.blob.core.windows.net/artifacts",
        ),
        (
            "abfss://data@account.dfs.core.windows.net/x/%2e%2e/artifacts/archive",
            "abfss://data@account.dfs.core.windows.net/artifacts",
        ),
        # `..` cancels the empty segment, so this is `artifacts/archive`.
        (
            "wasbs://data@account.blob.core.windows.net/artifacts//../archive",
            "wasbs://data@account.blob.core.windows.net/artifacts",
        ),
        # `..` at the root of a container leads to the account's other containers.
        (
            "wasbs://archive@account.blob.core.windows.net/../data/artifacts/archive",
            "wasbs://data@account.blob.core.windows.net/artifacts",
        ),
        ("ftp://alice:pw@host:2121/x/../art/archive", "ftp://alice:pw@host:2121/art"),
        ("ftp://bob:pw@host:2121/art/archive", "ftp://alice:pw@host:2121/art"),
        ("ftp://host:21/art/archive", "ftp://host/art"),
        ("sftp://user@host/x/../art/archive", "sftp://user@host/art"),
        ("sftp://archiver@host/art/archive", "sftp://user@host/art"),
        ("sftp://user@host:22/art/archive", "sftp://user@host/art"),
        ("sftp:///art/archive", "sftp://localhost/art"),
        ("hdfs://user@host:8020/x/../art/archive", "hdfs://host:8020/art"),
        ("hdfs://ignored@host/art/archive", "hdfs://host/art"),
        ("hdfs://host:8020/art/archive", "hdfs://host/art"),
        ("r2://bucket@host:443/art/archive", "r2://bucket@host/art"),
        ("b2://bucket@host/art/archive", "b2://bucket@host:443/art"),
        ("viewfs://host/art/archive", "hdfs://host/art"),
        ("hdfs://host/art/archive", "viewfs://host/art"),
    ],
)
def test_validate_trace_archival_location_outside_artifacts_destination_rejects_overlap(
    location, artifacts_destination
):
    with pytest.raises(MlflowException, match="overlaps the artifacts destination"):
        _validate_trace_archival_location_outside_artifacts_destination(
            location, artifacts_destination, parameter_name="location"
        )


@pytest.mark.parametrize(
    ("location", "artifacts_destination"),
    [
        ("s3://bucket/archive", "s3://bucket/artifacts"),
        ("s3://bucket/artifacts-archive", "s3://bucket/artifacts"),
        ("s3://archive/artifacts", "s3://bucket/artifacts"),
        ("s3://bucket.example.com/artifacts", "s3://bucket/artifacts"),
        ("gs://bucket/artifacts/archive", "s3://bucket/artifacts"),
        (
            "abfss://data@other.dfs.core.windows.net/artifacts/archive",
            "wasbs://data@account.blob.core.windows.net/artifacts",
        ),
        (
            "abfss://archive@account.dfs.core.windows.net/artifacts",
            "wasbs://data@account.blob.core.windows.net/artifacts",
        ),
        # Unlike `abfss`, the `wasbs` repository uses the path without decoding it.
        (
            "wasbs://data@account.blob.core.windows.net/%61rtifacts/archive",
            "wasbs://data@account.blob.core.windows.net/artifacts",
        ),
        (
            "wasbs://data@account.blob.core.windows.net/artifacts/../archive",
            "wasbs://data@account.blob.core.windows.net/artifacts",
        ),
        # S3 and GCS keep empty, `.`, and `..` segments as a literal part of the object key.
        ("s3://bucket/x/../artifacts/archive", "s3://bucket/artifacts"),
        ("s3://bucket//artifacts/archive", "s3://bucket/artifacts"),
        ("s3://bucket/./artifacts/archive", "s3://bucket/artifacts"),
        ("s3://bucket/artifacts", "s3://bucket//"),
        ("gs://bucket//artifacts/archive", "gs://bucket/artifacts"),
        ("ftp://user@host/art/../archive", "ftp://user@host/art"),
        ("ftp://user@host:2121/art/archive", "ftp://user@host/art"),
        ("sftp://user@other/art/archive", "sftp://user@host/art"),
        ("sftp://user@host/archive", "sftp://user@host/art"),
        ("viewfs://host/archive", "hdfs://host/art"),
    ],
)
def test_validate_trace_archival_location_outside_artifacts_destination_accepts_disjoint(
    location, artifacts_destination
):
    _validate_trace_archival_location_outside_artifacts_destination(
        location, artifacts_destination, parameter_name="location"
    )


@pytest.mark.parametrize(
    ("location", "overlaps"),
    [
        ("sftp://storage/art/archive", True),
        ("sftp://storage:2222/art/archive", True),
        ("sftp://storage.internal:2222/art/archive", True),
        ("sftp://storage:22/art/archive", False),
        ("sftp://storage.internal/art/archive", False),
    ],
)
def test_validate_trace_archival_location_outside_artifacts_destination_applies_ssh_config(
    tmp_path, monkeypatch, location, overlaps
):
    pytest.importorskip("paramiko")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    ssh_config = tmp_path / ".ssh" / "config"
    ssh_config.parent.mkdir()
    ssh_config.write_text("Host storage\n  HostName Storage.internal\n  Port 2222\n")

    with (
        pytest.raises(MlflowException, match="overlaps the artifacts destination")
        if overlaps
        else contextlib.nullcontext()
    ):
        _validate_trace_archival_location_outside_artifacts_destination(
            location, "sftp://storage/art", parameter_name="location"
        )


_DRAFT_4 = "http://json-schema.org/draft-04/schema"
_DRAFT_7 = "http://json-schema.org/draft-07/schema#"
_EXTERNAL_REF_SCHEMA = {
    "type": "object",
    "properties": {"name": {"$ref": "definitions.json#/$defs/Name"}},
}


_URL_ID = "https://example.com/name.json"

# Each needs a reference to be rejected.
_UNSUPPORTED_ID_SCHEMAS = [
    ({"$defs": {"Name": {"$id": _URL_ID, "type": "string"}}}, "$id"),
    ({"$id": "https://example.com/root.json", "$defs": {"Name": {"$id": "name.json"}}}, "$id"),
    ({"properties": {"schema": {"$id": _URL_ID}}}, "$id"),
    # Drafts 3 and 4 spell `$id` as `id`, and both count unless `$schema` is a known draft.
    *(
        ({"$schema": dialect, "definitions": {"Name": {"id": _URL_ID}}}, "id")
        for dialect in (
            _DRAFT_4,
            f"{_DRAFT_4}#",
            f"{_DRAFT_4}?#",
            f"{_DRAFT_4}\t",
            _DRAFT_4.replace("schema", "sche\nma"),
            "https://example.com/dialect",
        )
    ),
    ({"$defs": {"Name": {"$schema": _DRAFT_4, "id": _URL_ID}}}, "id"),
    ({"id": _URL_ID, "$defs": {"Name": {"$schema": _DRAFT_4}}}, "id"),
    # A top-level URL has to be a plain one.
    ({"$id": f"{_URL_ID}#name"}, "$id"),
    ({"$id": f"{_URL_ID}##"}, "$id"),
    ({"$schema": _DRAFT_4, "id": "https://example.com/schemas/"}, "id"),
]


def _json_schema_options(schema, **options):
    return {
        "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": schema}},
        **options,
    }


@pytest.fixture
def litellm_schema_validation(monkeypatch):
    litellm = pytest.importorskip("litellm")

    def set_enabled(enabled):
        monkeypatch.setattr(litellm, "enable_json_schema_validation", enabled)

    set_enabled(False)
    return set_enabled


@pytest.mark.parametrize(
    ("schema", "keyword"),
    [
        ({"$ref": "definitions.json"}, "$ref"),
        (_EXTERNAL_REF_SCHEMA, "$ref"),
        ({"items": {"$dynamicRef": "definitions.json#node"}}, "$dynamicRef"),
        ({"anyOf": [{"type": "null"}, {"$ref": "definitions.json"}]}, "$ref"),
        # A local reference can point at any value in the document.
        ({"$ref": "#/const", "const": {"$ref": "definitions.json"}}, "$ref"),
        # An identifier changes how a reference anywhere in the schema resolves.
        *(
            (schema | reference, keyword)
            for schema, keyword in _UNSUPPORTED_ID_SCHEMAS
            for reference in (
                {"$ref": "#"},
                {"items": {"$dynamicRef": "#node"}},
                {"anyOf": [{"$recursiveRef": "#"}]},
                {"const": {"$ref": "#"}},
                {"examples": [{"$ref": "#"}]},
            )
        ),
        ({"$defs": {"Name": {"$id": _URL_ID, "items": {"$ref": "#"}}}}, "$id"),
        # A nested draft can change which keyword identifies a schema with a custom `$schema`.
        (
            {
                "$schema": "https://example.com/dialect",
                "id": _URL_ID,
                "properties": {"name": {"$schema": f"{_DRAFT_4}#", "$ref": "#"}},
            },
            "id",
        ),
    ],
)
def test_validate_response_schemas_rejects_schemas_that_are_not_self_contained(
    schema, keyword, litellm_schema_validation
):
    options = _json_schema_options(schema, enable_json_schema_validation=True)
    with pytest.raises(MlflowException, match="Invalid JSON schema in 'schema'") as exc:
        _validate_response_schemas(options)
    assert exc.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert f"the '{keyword}' keyword" in exc.value.message
    assert "name.json" not in exc.value.message
    assert "definitions.json" not in exc.value.message

    _validate_response_schemas(_json_schema_options(schema))
    _validate_response_schemas(_json_schema_options(schema, enable_json_schema_validation=False))


@pytest.mark.parametrize(
    "schema",
    [
        {"$defs": {"Name": {"type": "string"}}, "properties": {"n": {"$ref": "#/$defs/Name"}}},
        {"$ref": "#"},
        {"$id": "root.json", "$schema": _DRAFT_7, "type": "object"},
        {"$schema": f"{_DRAFT_4}#", "id": "root.json", "type": "object"},
        # Object properties can share a keyword's name.
        {
            "$schema": _DRAFT_4,
            "properties": {
                "id": {"type": "string"},
                "$id": {"type": "string"},
                "$ref": {"type": "string"},
                "$schema": {"type": "string"},
            },
        },
        *(schema for schema, _ in _UNSUPPORTED_ID_SCHEMAS),
        {"$id": _URL_ID, "$ref": "#"},
        # With a custom `$schema`, either keyword can be the top-level identifier.
        {"$schema": "https://example.com/dialect", "$id": _URL_ID, "$ref": "#"},
        {"$schema": "https://example.com/dialect", "id": _URL_ID, "$ref": "#"},
        {"$schema": "https://example.com/dialect", "$id": _URL_ID, "id": _URL_ID, "$ref": "#"},
        {"$id": f"{_URL_ID}#", "$schema": _DRAFT_7, "$ref": "#"},
        {"$schema": f"{_DRAFT_4}#", "id": _URL_ID, "$ref": "#"},
        {"$defs": {"Name": {"$schema": _DRAFT_7}}, "$ref": "#/$defs/Name"},
        {"$id": _URL_ID, "$defs": {"Name": {"$schema": _DRAFT_7}}, "$ref": "#/$defs/Name"},
        # Relative identifiers can't form a URL on their own.
        {"$id": "root.json", "$defs": {"Name": {"$id": "name.json"}}, "$ref": "#/$defs/Name"},
        # `$id` is an ordinary value in draft 4, and `id` is after it.
        {"$schema": _DRAFT_4, "definitions": {"Name": {"$id": _URL_ID}}, "$ref": "#"},
        {"$schema": _DRAFT_7, "definitions": {"Name": {"id": _URL_ID}}, "$ref": "#"},
        {
            "$schema": _DRAFT_7,
            "id": "catalog:label",
            "definitions": {"Name": {"$id": "name.json"}},
            "$ref": "#/definitions/Name",
        },
        {
            "$schema": _DRAFT_4,
            "$id": _URL_ID,
            "definitions": {"Name": {"id": "name.json"}},
            "$ref": "#/definitions/Name",
        },
        # A property named like a reference keyword is not a reference.
        {"properties": {"$ref": {"type": "string"}, "name": {"$id": "name.json"}}},
        True,
        None,
    ],
)
def test_validate_response_schemas_accepts_self_contained_schemas(schema):
    _validate_response_schemas(_json_schema_options(schema, enable_json_schema_validation=True))


@pytest.mark.parametrize(
    ("options", "field"),
    [
        (
            {
                "response_format": {
                    "type": "json_object",
                    "response_schema": _EXTERNAL_REF_SCHEMA,
                    "enforce_validation": True,
                }
            },
            "response_schema",
        ),
        (
            {
                "enable_json_schema_validation": True,
                "extra_body": [["response_schema", _EXTERNAL_REF_SCHEMA]],
            },
            "response_schema",
        ),
        *(
            (
                {
                    "enable_json_schema_validation": True,
                    "generationConfig": {key: _EXTERNAL_REF_SCHEMA},
                },
                key,
            )
            for key in ("responseSchema", "response_json_schema", "responseJsonSchema")
        ),
    ],
)
def test_validate_response_schemas_finds_schemas_in_every_option(
    options, field, litellm_schema_validation
):
    with pytest.raises(MlflowException, match=f"Invalid JSON schema in '{field}'"):
        _validate_response_schemas(options)


@pytest.mark.parametrize("option", ["messages", "input", "contents", "tools"])
def test_validate_response_schemas_ignores_content_and_tools(option):
    _validate_response_schemas({
        "enable_json_schema_validation": True,
        option: [{"schema": _EXTERNAL_REF_SCHEMA}],
    })


def _completion_without_request_setting(model, messages, **kwargs):
    """LiteLLM's signature before 1.82.1, which ignored the request's setting."""


def _completion_with_request_setting(model, messages, enable_json_schema_validation=None, **kwargs):
    pass


@pytest.mark.parametrize("options", [{}, {"enable_json_schema_validation": False}])
def test_validate_response_schemas_follows_litellm_setting(options, litellm_schema_validation):
    options = _json_schema_options(_EXTERNAL_REF_SCHEMA, **options)
    _validate_response_schemas(options)
    litellm_schema_validation(True)
    with pytest.raises(MlflowException, match="Invalid JSON schema in 'schema'"):
        _validate_response_schemas(options)


@pytest.mark.parametrize(
    ("completion", "options", "is_checked"),
    [
        (_completion_with_request_setting, {"enable_json_schema_validation": False}, False),
        (_completion_without_request_setting, {"enable_json_schema_validation": False}, True),
        # `inspect.signature` can't read this one.
        (type, {"enable_json_schema_validation": False}, True),
        *(
            (_completion_with_request_setting, options, True)
            for options in (
                {},
                {"enable_json_schema_validation": None},
                {"enable_json_schema_validation": 0},
                {"enable_json_schema_validation": "false"},
                {"extra_body": {"enable_json_schema_validation": False}},
                # A fallback's own value replaces the request's.
                *(
                    {
                        "enable_json_schema_validation": False,
                        "fallbacks": [{"model": "m", "enable_json_schema_validation": value}],
                    }
                    for value in (None, True)
                ),
                # LiteLLM always applies this one.
                {
                    "enable_json_schema_validation": False,
                    "response_format": {
                        "type": "json_object",
                        "response_schema": _EXTERNAL_REF_SCHEMA,
                        "enforce_validation": True,
                    },
                },
            )
        ),
    ],
)
def test_validate_response_schemas_lets_a_request_disable_litellm_setting(
    completion, options, is_checked, litellm_schema_validation, monkeypatch
):
    monkeypatch.setattr("litellm.completion", completion)
    litellm_schema_validation(True)
    options = _json_schema_options(_EXTERNAL_REF_SCHEMA, **options)
    with (
        pytest.raises(MlflowException, match="Invalid JSON schema in")
        if is_checked
        else contextlib.nullcontext()
    ):
        _validate_response_schemas(options, request_can_disable=True)


def test_validate_response_schemas_ignores_properties_named_like_the_options(
    litellm_schema_validation,
):
    schema = {
        "properties": {"enforce_validation": {"type": "boolean"}},
        "$ref": "definitions.json",
    }
    _validate_response_schemas(_json_schema_options(schema))


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"stream": False},
        {"messages": [{"role": "user", "content": {"stream": False}}]},
        {"tools": None},
        {"tools": [{"type": "function", "function": {"name": "f"}}, {"name": "g"}]},
        {"tools": [{"type": "custom", "name": "f"}]},
        {"tools": [{"functionDeclarations": [{"name": "stream"}]}]},
    ],
)
def test_validate_response_schemas_skips_streaming_calls(options):
    options |= _json_schema_options(_EXTERNAL_REF_SCHEMA, enable_json_schema_validation=True)
    _validate_response_schemas(options, stream=True)
    with pytest.raises(MlflowException, match="Invalid JSON schema in 'schema'"):
        _validate_response_schemas(options)


@pytest.mark.parametrize("name", ["stream", "complete_response", "fallbacks"])
@pytest.mark.parametrize(
    "make_options",
    [
        _json_schema_options,
        lambda s: {"response_format": {"type": "json_object", "response_schema": s}},
        lambda s: {"text": {"format": {"type": "json_schema", "schema": s}}},
        lambda s: {"output_config": {"format": {"type": "json_schema", "schema": s}}},
        lambda s: {"generationConfig": {"responseSchema": s}},
        lambda s: {"generationConfig": {"responseJsonSchema": s}},
    ],
)
def test_validate_response_schemas_skips_streaming_calls_with_properties_named_like_options(
    name, make_options
):
    schema = {"type": "object", "properties": {name: _EXTERNAL_REF_SCHEMA}}
    options = make_options(schema) | {"enable_json_schema_validation": True}
    _validate_response_schemas(options, stream=True)
    with pytest.raises(MlflowException, match="Invalid JSON schema in"):
        _validate_response_schemas(options | {"extra_body": {name: None}}, stream=True)


@pytest.mark.parametrize(
    "options",
    [
        {"complete_response": True},
        {"fallbacks": ["m"]},
        {"extra_body": {"stream": False}},
        {"extra_body": [{"complete_response": True}]},
        {"tools": [{"name": "f"}, {"type": "file_search"}]},
        {"tools": [{"type": "mcp"}]},
        {"tools": [{"type": "advisor_20260301"}]},
        {"tools": [{"type": None}]},
        {"tools": ["file_search"]},
        {"tools": {"type": "file_search"}},
    ],
)
def test_validate_response_schemas_checks_streaming_calls_that_may_be_completed_first(options):
    options |= _json_schema_options(_EXTERNAL_REF_SCHEMA, enable_json_schema_validation=True)
    with pytest.raises(MlflowException, match="Invalid JSON schema in 'schema'"):
        _validate_response_schemas(options, stream=True)


@pytest.mark.parametrize("options", [None, {}, {"temperature": 0.0}])
def test_validate_response_schemas_accepts_options_without_a_schema(options):
    _validate_response_schemas(options)


@pytest.mark.parametrize(
    "make_scorer",
    [
        _instructions_judge,
        _builtin_judge,
        _trulens_scorer,
        lambda options: _trulens_scorer({"completion_kwargs": options}),
    ],
)
def test_validate_scorer_destination_options_checks_response_schemas(make_scorer):
    options = _json_schema_options(_EXTERNAL_REF_SCHEMA, enable_json_schema_validation=True)
    with pytest.raises(MlflowException, match="Invalid JSON schema in 'schema'"):
        _validate_scorer_destination_options(make_scorer(options))


@pytest.mark.parametrize(
    ("make_scorer", "is_checked"),
    [(_instructions_judge, False), (_builtin_judge, False), (_trulens_scorer, True)],
)
def test_validate_scorer_destination_options_lets_a_judge_disable_litellm_setting(
    make_scorer, is_checked, litellm_schema_validation, monkeypatch
):
    monkeypatch.setattr("litellm.completion", _completion_with_request_setting)
    litellm_schema_validation(True)
    options = _json_schema_options(_EXTERNAL_REF_SCHEMA, enable_json_schema_validation=False)
    with (
        pytest.raises(MlflowException, match="Invalid JSON schema in 'schema'")
        if is_checked
        else contextlib.nullcontext()
    ):
        _validate_scorer_destination_options(make_scorer(options))


_LITELLM_JUDGE_OPTIONS = [
    {"url": "http://127.0.0.1/x"},
    {"extra_body": {"url": "http://127.0.0.1/x"}},
    {"wx_credentials": {"url": "http://127.0.0.1/x"}},
    {"watsonx_credentials": {"url": "http://127.0.0.1/x"}},
    {"token_exchange_endpoint": "http://127.0.0.1/x"},
    {"context_window_fallback_dict": {"m": "oobabooga/http://127.0.0.1/x"}},
    {"api_key": json.dumps({"url": "http://127.0.0.1/x"})},
    _json_schema_options(_EXTERNAL_REF_SCHEMA, enable_json_schema_validation=True),
]


def _judge(model, options=None):
    data = {"instructions": "Is {{ outputs }} polite?", "inference_params": options}
    return {"name": "judge", "instructions_judge_pydantic_data": data | model}


def _ensemble(*scorers):
    return {"name": "ensemble", "ensemble_scorer_data": {"scorers": list(scorers)}}


def _knowledge_retention(model, inner):
    return {
        "name": "knowledge_retention",
        "builtin_scorer_class": "KnowledgeRetention",
        "builtin_scorer_pydantic_data": {"model": model, "last_turn_scorer": inner},
    }


def _memory_augmented_judge(base_judge, embedding_model="openai:/text-embedding-3-small"):
    return {
        "name": "memalign",
        "memory_augmented_judge_data": {
            "base_judge": base_judge,
            "embedding_model": embedding_model,
        },
    }


@pytest.mark.parametrize("provider", sorted(Provider.values() - {"litellm"}))
@pytest.mark.parametrize(
    "make_scorer",
    [
        _judge,
        lambda model, options: {
            "builtin_scorer_class": "Safety",
            "builtin_scorer_pydantic_data": {**model, "inference_params": options},
        },
        lambda model, options: _ensemble(_judge(model), _judge(model, options)),
        lambda model, options: _knowledge_retention(model["model"], _judge(model, options)),
        lambda model, options: {
            "builtin_scorer_class": "KnowledgeRetention",
            "builtin_scorer_pydantic_data": {**model, "inference_params": options},
        },
        lambda model, options: _memory_augmented_judge(_judge(model, options)),
    ],
)
def test_judges_that_mlflow_calls_itself_accept_litellm_options(provider, make_scorer):
    for options in _LITELLM_JUDGE_OPTIONS:
        _validate_scorer_destination_options(make_scorer({"model": f"{provider}:/m"}, options))
    _validate_scorer_destination_options(
        make_scorer({"model": f"{provider}:/https://example.com/m"}, None)
    )


@pytest.mark.parametrize("options", _LITELLM_JUDGE_OPTIONS)
@pytest.mark.parametrize(
    "make_scorer",
    [
        *(
            lambda options, model=model: _judge({"model": model}, options)
            for model in [
                "huggingface:/m",
                "my-plugin:/m",
                "litellm:/m",
                "gateway:/m",
                "endpoints:/m",
                "databricks",
                "OpenAI:/m",
                " openai:/m",
                "openai/m",
                "openai:/",
                "",
                None,
                ["openai:/m"],
            ]
        ),
        lambda options: _judge({}, options),
        lambda options: _ensemble(
            _judge({"model": "huggingface:/m"}), _judge({"model": "openai:/m"}, options)
        ),
        lambda options: _ensemble(
            _judge({"model": "gateway:/m"}), _judge({"model": "openai:/m"}, options)
        ),
        lambda options: _ensemble(_trulens_scorer({}), _judge({"model": "openai:/m"}, options)),
        lambda options: {
            "builtin_scorer_class": "KnowledgeRetention",
            "builtin_scorer_pydantic_data": {
                "model": "huggingface:/m",
                "inference_params": options,
            },
        },
        lambda options: _knowledge_retention(
            "huggingface:/m", _judge({"model": "openai:/m"}, options)
        ),
        lambda options: _knowledge_retention(
            "openai:/m", _judge({"model": "huggingface:/m"}, options)
        ),
        lambda options: _memory_augmented_judge(_judge({"model": "huggingface:/m"}, options)),
    ],
)
def test_judges_that_can_use_litellm_reject_litellm_options(make_scorer, options, monkeypatch):
    monkeypatch.setitem(provider_registry._providers, "my-plugin", mock.Mock())
    with pytest.raises(
        MlflowException, match="must not contain|must not be a JSON object|Invalid JSON schema"
    ):
        _validate_scorer_destination_options(make_scorer(options))


def test_scorer_validation_looks_up_the_client_for_chat_messages():
    # Judges call "endpoints:/" models with LiteLLM only if the prompt is a list of messages.
    with mock.patch.object(GatewayAdapter, "is_applicable", return_value=True) as is_applicable:
        _validate_scorer_destination_options(_judge({"model": "openai:/m"}))
    assert is_applicable.call_args_list
    assert all(isinstance(call.kwargs["prompt"], list) for call in is_applicable.call_args_list)


def test_judges_on_an_unregistered_provider_reject_litellm_options(monkeypatch):
    _validate_scorer_destination_options(_judge({"model": "openai:/m"}, {"url": "x"}))
    # Without an MLflow client for the provider, judges call it with LiteLLM.
    monkeypatch.delitem(provider_registry._providers, Provider.OPENAI)
    with pytest.raises(MlflowException, match="must not contain 'url'"):
        _validate_scorer_destination_options(_judge({"model": "openai:/m"}, {"url": "x"}))


def test_judges_check_oci_key_file_only_if_they_can_use_litellm(monkeypatch):
    monkeypatch.delenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", raising=False)
    options = {"oci_key_file": _OCI_KEY_FILE}
    # Only LiteLLM reads the option, and MLflow calls this provider itself.
    _validate_scorer_destination_options(_judge({"model": "openai:/m"}, options))
    for serialized_scorer in [
        _judge({"model": "litellm:/m"}, options),
        _ensemble(_judge({"model": "litellm:/m"}), _judge({"model": "openai:/m"}, options)),
    ]:
        with pytest.raises(MlflowException, match="must not contain 'oci_key_file'"):
            _validate_scorer_destination_options(serialized_scorer)


@pytest.mark.parametrize(
    "serialized_scorer",
    [
        *(
            _judge({"model": f"{provider}:/https://example.com/m"})
            for provider in ["huggingface", "my-plugin", "litellm", "gateway", "endpoints"]
        ),
        _ensemble(
            _judge({"model": "openai:/https://example.com/m"}), _judge({"model": "huggingface:/m"})
        ),
        _ensemble(
            _judge({"model": "openai:/m"}),
            {"third_party_scorer_data": {"model": "openai:/https://example.com/m"}},
        ),
        _memory_augmented_judge(
            _judge({"model": "openai:/m"}), embedding_model="openai:/https://example.com/m"
        ),
    ],
)
def test_scorers_that_can_use_litellm_reject_url_model(serialized_scorer, monkeypatch):
    monkeypatch.setitem(provider_registry._providers, "my-plugin", mock.Mock())
    with pytest.raises(MlflowException, match="must be a model name, not a URL"):
        _validate_scorer_destination_options(serialized_scorer)


@pytest.mark.parametrize("key", ["api_base", "base_url", "fallbacks", "aws_sts_endpoint"])
def test_judges_that_mlflow_calls_itself_reject_other_destination_keys(key):
    with pytest.raises(MlflowException, match=f"must not contain '{key}'"):
        _validate_scorer_destination_options(
            _judge({"model": "openai:/m"}, {"url": "x", key: "http://127.0.0.1/x"})
        )


@pytest.mark.parametrize(
    "options",
    [
        {"aws_region_name": "x.example.com/#"},
        {"account_id": "x.example.com/#"},
        {"vertex_credentials": "/path/to/key.json"},
    ],
)
def test_judges_that_mlflow_calls_itself_reject_invalid_provider_options(options):
    with pytest.raises(MlflowException, match="inference_params"):
        _validate_scorer_destination_options(_judge({"model": "openai:/m"}, options))
