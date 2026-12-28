import base64
import json
import re

import pytest
import sqlalchemy as sa

from mlflow.entities import (
    Dataset,
    DatasetInput,
    InputTag,
    LifecycleStage,
    LoggedModel,
    Metric,
    Param,
    Run,
    RunData,
    RunInfo,
    RunInputs,
    RunStatus,
    RunTag,
    TraceState,
    trace_location,
)
from mlflow.entities.trace_info import TraceInfo
from mlflow.exceptions import MlflowException
from mlflow.store.tracking.dbmodels.models import SqlSpan
from mlflow.utils.mlflow_tags import MLFLOW_DATASET_CONTEXT
from mlflow.utils.search_utils import (
    SearchEvaluationDatasetsUtils,
    SearchExperimentsUtils,
    SearchLoggedModelsUtils,
    SearchMCPAccessEndpointUtils,
    SearchMCPServerUtils,
    SearchMCPServerVersionUtils,
    SearchModelUtils,
    SearchModelVersionUtils,
    SearchTraceUtils,
    SearchUtils,
)


@pytest.mark.parametrize(
    ("search_utils", "search_type"),
    [
        (SearchModelUtils, "registered model"),
        (SearchModelVersionUtils, "model version"),
    ],
)
@pytest.mark.parametrize("identifier", ["tags.stage", "name"])
@pytest.mark.parametrize("comparator", ["IS NULL", "IS NOT NULL", "is null", "is not null"])
def test_model_registry_search_rejects_null_comparisons(
    search_utils, search_type, identifier, comparator
):
    with pytest.raises(
        MlflowException,
        match=f"IS NULL / IS NOT NULL is not supported for {search_type} search",
    ) as exc:
        search_utils.parse_search_filter(f"{identifier} {comparator}")
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"


@pytest.mark.parametrize(
    ("filter_string", "parsed_filter"),
    [
        (
            "metric.acc >= 0.94",
            [{"comparator": ">=", "key": "acc", "type": "metric", "value": "0.94"}],
        ),
        ("metric.acc>=100", [{"comparator": ">=", "key": "acc", "type": "metric", "value": "100"}]),
        ("params.m!='tf'", [{"comparator": "!=", "key": "m", "type": "parameter", "value": "tf"}]),
        (
            'params."m"!="tf"',
            [{"comparator": "!=", "key": "m", "type": "parameter", "value": "tf"}],
        ),
        (
            'metric."legit name" >= 0.243',
            [{"comparator": ">=", "key": "legit name", "type": "metric", "value": "0.243"}],
        ),
        ("metrics.XYZ = 3", [{"comparator": "=", "key": "XYZ", "type": "metric", "value": "3"}]),
        (
            'params."cat dog" = "pets"',
            [{"comparator": "=", "key": "cat dog", "type": "parameter", "value": "pets"}],
        ),
        (
            'metrics."X-Y-Z" = 3',
            [{"comparator": "=", "key": "X-Y-Z", "type": "metric", "value": "3"}],
        ),
        (
            'metrics."X//Y#$$@&Z" = 3',
            [{"comparator": "=", "key": "X//Y#$$@&Z", "type": "metric", "value": "3"}],
        ),
        (
            "params.model = 'LinearRegression'",
            [{"comparator": "=", "key": "model", "type": "parameter", "value": "LinearRegression"}],
        ),
        (
            "metrics.rmse < 1 and params.model_class = 'LR'",
            [
                {"comparator": "<", "key": "rmse", "type": "metric", "value": "1"},
                {"comparator": "=", "key": "model_class", "type": "parameter", "value": "LR"},
            ],
        ),
        ("", []),
        ("`metric`.a >= 0.1", [{"comparator": ">=", "key": "a", "type": "metric", "value": "0.1"}]),
        (
            "`params`.model >= 'LR'",
            [{"comparator": ">=", "key": "model", "type": "parameter", "value": "LR"}],
        ),
        (
            "tags.version = 'commit-hash'",
            [{"comparator": "=", "key": "version", "type": "tag", "value": "commit-hash"}],
        ),
        (
            "`tags`.source_name = 'a notebook'",
            [{"comparator": "=", "key": "source_name", "type": "tag", "value": "a notebook"}],
        ),
        (
            'metrics."accuracy.2.0" > 5',
            [{"comparator": ">", "key": "accuracy.2.0", "type": "metric", "value": "5"}],
        ),
        (
            "metrics.`spacey name` > 5",
            [{"comparator": ">", "key": "spacey name", "type": "metric", "value": "5"}],
        ),
        (
            'params."p.a.r.a.m" != "a"',
            [{"comparator": "!=", "key": "p.a.r.a.m", "type": "parameter", "value": "a"}],
        ),
        ('tags."t.a.g" = "a"', [{"comparator": "=", "key": "t.a.g", "type": "tag", "value": "a"}]),
        (
            "attribute.artifact_uri = '1/23/4'",
            [{"type": "attribute", "comparator": "=", "key": "artifact_uri", "value": "1/23/4"}],
        ),
        (
            "attribute.start_time >= 1234",
            [{"type": "attribute", "comparator": ">=", "key": "start_time", "value": 1234}],
        ),
        (
            "run.status = 'RUNNING'",
            [{"type": "attribute", "comparator": "=", "key": "status", "value": "RUNNING"}],
        ),
        (
            "dataset.name = 'my_dataset'",
            [{"type": "dataset", "comparator": "=", "key": "name", "value": "my_dataset"}],
        ),
        (
            "tags.version IS NULL",
            [{"comparator": "IS NULL", "key": "version", "type": "tag", "value": None}],
        ),
        (
            "tags.version IS NOT NULL",
            [{"comparator": "IS NOT NULL", "key": "version", "type": "tag", "value": None}],
        ),
        (
            "params.lr IS NULL",
            [{"comparator": "IS NULL", "key": "lr", "type": "parameter", "value": None}],
        ),
        (
            "params.lr IS NOT NULL",
            [{"comparator": "IS NOT NULL", "key": "lr", "type": "parameter", "value": None}],
        ),
        (
            "tags.a IS NULL AND params.b = 'val'",
            [
                {"comparator": "IS NULL", "key": "a", "type": "tag", "value": None},
                {"comparator": "=", "key": "b", "type": "parameter", "value": "val"},
            ],
        ),
    ],
)
def test_filter(filter_string, parsed_filter):
    assert SearchUtils.parse_search_filter(filter_string) == parsed_filter


@pytest.mark.parametrize(
    ("search_utils", "filter_string"),
    [
        (SearchUtils, "attributes.start_time > 1234"),
        (SearchExperimentsUtils, "creation_time > 1234"),
        (SearchEvaluationDatasetsUtils, "created_time > 1234"),
        (SearchLoggedModelsUtils, "creation_timestamp > 1234"),
        (SearchMCPServerUtils, "created_at > 1234"),
        (SearchMCPServerVersionUtils, "created_at > 1234"),
        (SearchMCPAccessEndpointUtils, "created_at > 1234"),
    ],
)
def test_numeric_attribute_values_are_parsed_as_integers(search_utils, filter_string):
    [condition] = search_utils.parse_search_filter(filter_string)

    assert condition["value"] == 1234
    assert isinstance(condition["value"], int)


def test_evaluation_dataset_name_in_filter():
    assert SearchEvaluationDatasetsUtils.parse_search_filter(
        "name IN ('dataset-a', 'dataset-b')"
    ) == [
        {
            "type": "attribute",
            "key": "name",
            "comparator": "IN",
            "value": ("dataset-a", "dataset-b"),
        }
    ]


@pytest.mark.parametrize(
    ("filter_string", "comparator", "value"),
    [
        ("name in ('dataset-a', 'dataset-b')", "IN", ("dataset-a", "dataset-b")),
        ("name like 'dataset-%'", "LIKE", "dataset-%"),
        ("name ilike 'DATASET-%'", "ILIKE", "DATASET-%"),
    ],
)
def test_evaluation_dataset_filter_normalizes_comparator_case(filter_string, comparator, value):
    assert SearchEvaluationDatasetsUtils.parse_search_filter(filter_string) == [
        {"type": "attribute", "key": "name", "comparator": comparator, "value": value}
    ]


@pytest.mark.parametrize(
    ("identifier", "key"),
    [
        ("tags.env", "env"),
        ("tags.`env`", "env"),
        ('tags."env"', "env"),
        ("tags.mlflow.team", "mlflow.team"),
        ("tags.`mlflow.team`", "mlflow.team"),
        ("tags.`space key`", "space key"),
        ("tags.`dash-key`", "dash-key"),
    ],
)
def test_evaluation_dataset_tag_key_quoting(identifier, key):
    assert SearchEvaluationDatasetsUtils.parse_search_filter(f"{identifier} = 'value'") == [
        {"type": "tag", "key": key, "comparator": "=", "value": "value"}
    ]


@pytest.mark.parametrize("comparator", ["=", "!=", "LIKE", "ILIKE"])
@pytest.mark.parametrize("names", ["('dataset-a')", "('dataset-a', 'dataset-b')"])
def test_evaluation_dataset_name_list_requires_in(comparator, names):
    with pytest.raises(
        MlflowException,
        match="List values for 'name' are only supported with the IN comparator",
        check=lambda e: e.error_code == "INVALID_PARAMETER_VALUE",
    ):
        SearchEvaluationDatasetsUtils.parse_search_filter(f"name {comparator} {names}")


@pytest.mark.parametrize("key", ["created_by", "last_updated_by"])
def test_evaluation_dataset_in_filter_rejects_other_string_attributes(key):
    with pytest.raises(MlflowException, match="Only .* attributes support comparison with a list"):
        SearchEvaluationDatasetsUtils.parse_search_filter(f"{key} IN ('user-a', 'user-b')")


@pytest.mark.parametrize(
    ("filter_string", "expected"),
    [
        ("server_name = 'Com.Example/MyServer'", [("server_name", "=", "Com.Example/MyServer")]),
        (
            "server_name IN ('Com.Example/MyServer', 'com.example/other')",
            [("server_name", "IN", ("Com.Example/MyServer", "com.example/other"))],
        ),
        (
            "server_name NOT IN ('Com.Example/MyServer')",
            [("server_name", "NOT IN", ("Com.Example/MyServer",))],
        ),
        (
            "transport_type = 'sse' AND server_name = 'Com.Example/MyServer'",
            [("transport_type", "=", "sse"), ("server_name", "=", "Com.Example/MyServer")],
        ),
        (
            "server_name = 'Com.Example/MyServer' AND transport_type = 'sse'",
            [("server_name", "=", "Com.Example/MyServer"), ("transport_type", "=", "sse")],
        ),
    ],
)
def test_mcp_access_endpoint_server_name_filter(filter_string, expected):
    parsed = SearchMCPAccessEndpointUtils.parse_search_filter(filter_string)
    assert [
        (condition["key"], condition["comparator"], condition["value"]) for condition in parsed
    ] == expected


def test_mcp_access_endpoint_server_name_rejects_or():
    with pytest.raises(MlflowException, match="Invalid clause"):
        SearchMCPAccessEndpointUtils.parse_search_filter(
            "server_name = 'com.example/one' OR transport_type = 'sse'"
        )


@pytest.mark.parametrize("comparator", ["=", "!=", "<", "<=", ">", ">="])
def test_mcp_server_version_filter(comparator):
    [condition] = SearchMCPServerVersionUtils.parse_search_filter(
        f"version {comparator} '1.0.0-Alpha+Build'"
    )

    assert condition == {
        "type": "attribute",
        "key": "version",
        "comparator": comparator,
        "value": "1.0.0-Alpha+Build",
    }


@pytest.mark.parametrize(
    ("filter_string", "match"),
    [
        ("version = '1.0.0' OR status = 'draft'", "Invalid clause.*'OR'"),
        ("version IN ('1.0.0', '2.0.0')", r"Only \['status'\] attributes support comparison"),
        ("select = '1.0.0'", "Invalid clause.*'select'"),
    ],
)
def test_mcp_server_version_rejects_invalid_filters(filter_string, match):
    with pytest.raises(MlflowException, match=match) as exc:
        SearchMCPServerVersionUtils.parse_search_filter(filter_string)

    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"


def test_float_numeric_attribute_value_is_parsed_as_float():
    [condition] = SearchUtils.parse_search_filter("attributes.start_time > 1234.5")

    assert condition["value"] == 1234.5
    assert isinstance(condition["value"], float)


@pytest.mark.parametrize(
    ("filter_string", "expected_model_ids"),
    [
        ("creation_timestamp = 1.5", []),
        ("creation_timestamp > 1.5", ["model-2"]),
        ("creation_timestamp >= 1.5", ["model-2"]),
    ],
)
def test_float_numeric_attribute_is_not_truncated_for_logged_models(
    filter_string, expected_model_ids
):
    models = [
        LoggedModel(
            experiment_id="0",
            model_id=f"model-{timestamp}",
            name=f"model-{timestamp}",
            artifact_location=f"file:///tmp/model-{timestamp}",
            creation_timestamp=timestamp,
            last_updated_timestamp=timestamp,
        )
        for timestamp in (1, 2)
    ]

    filtered = SearchLoggedModelsUtils.filter_logged_models(models, filter_string)

    assert [model.model_id for model in filtered] == expected_model_ids


@pytest.mark.parametrize("reverse_metrics", [False, True])
@pytest.mark.parametrize(
    ("datasets", "filter_string", "expected_names"),
    [
        (None, None, ["train_step_2", "train_only", "same_step"]),
        (None, "metrics.loss < 0.5", ["train_step_2", "train_only"]),
        ([{"dataset_name": "test"}], None, ["same_step", "train_step_2"]),
        ([{"dataset_name": "test"}], "metrics.loss < 0.5", ["same_step"]),
        (
            [{"dataset_name": "test", "dataset_digest": "digest"}],
            "metrics.loss > 0.5",
            ["train_step_2"],
        ),
        ([{"dataset_name": "train"}], "metrics.loss > 0.5", ["same_step"]),
    ],
)
def test_logged_models_filter_and_sort_use_latest_metric_across_datasets(
    datasets, filter_string, expected_names, reverse_metrics
):
    # Same rows and expectations as the SQLAlchemy store test
    # `test_search_logged_models_datasets_narrow_metric_filter_and_order_by`.
    rows = {
        "train_step_2": [("train", 0.1, 1000, 2), ("test", 0.9, 2000, 1)],
        "same_step": [("test", 0.4, 1000, 0), ("train", 0.6, 1001, 0)],
        "train_only": [("train", 0.3, 1000, 0)],
    }
    models = [
        LoggedModel(
            experiment_id="0",
            model_id=name,
            name=name,
            artifact_location=f"file:///tmp/{name}",
            creation_timestamp=0,
            last_updated_timestamp=0,
            metrics=[
                Metric(
                    "loss",
                    value,
                    timestamp,
                    step,
                    model_id=name,
                    dataset_name=dataset_name,
                    dataset_digest="digest",
                )
                for dataset_name, value, timestamp, step in (
                    reversed(metrics) if reverse_metrics else metrics
                )
            ],
        )
        for name, metrics in rows.items()
    ]

    filtered = SearchLoggedModelsUtils.filter_logged_models(models, filter_string, datasets)
    ordered = SearchLoggedModelsUtils.sort(filtered, [{"field_name": "metrics.loss"}], datasets)

    assert [model.name for model in ordered] == expected_names


@pytest.mark.parametrize("reverse_metrics", [False, True])
@pytest.mark.parametrize(
    ("value", "filter_string", "expected_match"),
    [
        (0.6, "metrics.loss > 0.5", True),
        # NaN ranks as 0, so it is the latest value here and doesn't match.
        (-0.6, "metrics.loss < 0", False),
    ],
)
def test_logged_models_filter_ranks_nan_metric_as_zero(
    value, filter_string, expected_match, reverse_metrics
):
    metrics = [
        Metric("loss", float("nan"), 1000, 0, dataset_name="train", dataset_digest="digest"),
        Metric("loss", value, 1000, 0, dataset_name="test", dataset_digest="digest"),
    ]
    model = LoggedModel(
        experiment_id="0",
        model_id="model",
        name="model",
        artifact_location="file:///tmp/model",
        creation_timestamp=0,
        last_updated_timestamp=0,
        metrics=metrics[::-1] if reverse_metrics else metrics,
    )

    filtered = SearchLoggedModelsUtils.filter_logged_models([model], filter_string)

    assert filtered == ([model] if expected_match else [])


@pytest.mark.parametrize("reverse_models", [False, True])
@pytest.mark.parametrize(
    ("ascending", "expected_names"),
    [
        (True, ["low", "high", "nan_new", "missing", "nan_old"]),
        (False, ["high", "low", "nan_new", "missing", "nan_old"]),
    ],
)
def test_logged_models_sort_places_nan_metric_last(ascending, expected_names, reverse_models):
    # NaN and missing metrics tie, so the newest model comes first among them.
    rows = [
        ("high", 0.5, 0),
        ("nan_old", float("nan"), 1),
        ("missing", None, 2),
        ("low", 0.1, 0),
        ("nan_new", float("nan"), 3),
    ]
    models = [
        LoggedModel(
            experiment_id="0",
            model_id=name,
            name=name,
            artifact_location=f"file:///tmp/{name}",
            creation_timestamp=creation_timestamp,
            last_updated_timestamp=creation_timestamp,
            metrics=[] if value is None else [Metric("loss", value, 1000, 0)],
        )
        for name, value, creation_timestamp in rows
    ]

    ordered = SearchLoggedModelsUtils.sort(
        models[::-1] if reverse_models else models,
        [{"field_name": "metrics.loss", "ascending": ascending}],
    )

    assert [model.name for model in ordered] == expected_names


@pytest.mark.parametrize(
    ("filter_string", "expected_model_ids"),
    [
        ("creation_time = 2", ["model-2"]),
        ("creation_time != 2", ["model-1", "model-3"]),
        ("creation_time > 2", ["model-3"]),
        ("creation_time >= 2", ["model-2", "model-3"]),
        ("creation_time < 2", ["model-1"]),
        ("creation_time <= 2", ["model-1", "model-2"]),
        ("attributes.creation_time > 2", ["model-3"]),
        # The alias applies only to attributes, not to params with the same name
        ("params.creation_time = '1'", ["model-1"]),
    ],
)
def test_creation_time_alias_filter_for_logged_models(filter_string, expected_model_ids):
    models = [
        LoggedModel(
            experiment_id="0",
            model_id=f"model-{timestamp}",
            name=f"model-{timestamp}",
            artifact_location=f"file:///tmp/model-{timestamp}",
            creation_timestamp=timestamp,
            last_updated_timestamp=timestamp + 10,
            params={"creation_time": str(timestamp)},
        )
        for timestamp in (1, 2, 3)
    ]

    filtered = SearchLoggedModelsUtils.filter_logged_models(models, filter_string)

    assert [model.model_id for model in filtered] == expected_model_ids


@pytest.mark.parametrize(
    ("filter_string", "expected_names"),
    [
        ("tags.team IN ('ml', 'data')", ["a", "b", "c"]),
        ("tags.team IN ('ml')", ["a", "c"]),
        ("tags.team in ('ml')", ["a", "c"]),
        ("tags.team IN ('ML')", []),
        ("tags.team NOT IN ('ml')", ["b"]),
        ("params.lr IN ('0.01', '0.1')", ["a", "b", "c"]),
        ("params.lr NOT IN ('0.1')", ["a"]),
        ("params.lr not in ('0.1')", ["a"]),
        ("tags.team IN ('ml') AND params.lr NOT IN ('0.01')", ["c"]),
    ],
)
def test_logged_models_tag_and_param_list_filters(filter_string: str, expected_names: list[str]):
    # Like the SQL store, models without the tag or param match neither `IN` nor `NOT IN`.
    models = [
        LoggedModel(
            experiment_id="0",
            model_id=f"m-{name}",
            name=name,
            artifact_location=f"file:///tmp/{name}",
            creation_timestamp=1,
            last_updated_timestamp=1,
            tags=tags,
            params=params,
        )
        for name, tags, params in [
            ("a", {"team": "ml"}, {"lr": "0.01"}),
            ("b", {"team": "data"}, {"lr": "0.1"}),
            ("c", {"team": "ml"}, {"lr": "0.1"}),
            ("untagged", {}, {}),
        ]
    ]

    filtered = SearchLoggedModelsUtils.filter_logged_models(models, filter_string)

    assert [model.name for model in filtered] == expected_names


@pytest.mark.parametrize(
    ("filter_string", "match"),
    [
        ("tags.team = ('ml')", "only supported with the IN and NOT IN comparators"),
        ("params.lr LIKE ('0.1', '0.2')", "only supported with the IN and NOT IN comparators"),
        ("tags.team IN ()", "got empty list"),
        ("tags.team IN (1)", "expected string value"),
        ("params.lr IN (foo)", "got ill-formed list"),
        ("metrics.loss IN (1)", "Invalid comparator 'IN'"),
    ],
)
def test_logged_models_rejects_invalid_list_filters(filter_string: str, match: str):
    with pytest.raises(MlflowException, match=match) as exc:
        SearchLoggedModelsUtils.parse_search_filter(filter_string)

    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"


@pytest.mark.parametrize(
    ("filter_string", "parsed_filter"),
    [
        ("params.m = 'LR'", [{"type": "parameter", "comparator": "=", "key": "m", "value": "LR"}]),
        ('params.m = "LR"', [{"type": "parameter", "comparator": "=", "key": "m", "value": "LR"}]),
        (
            'params.m = "L\'Hosp"',
            [{"type": "parameter", "comparator": "=", "key": "m", "value": "L'Hosp"}],
        ),
    ],
)
def test_correct_quote_trimming(filter_string, parsed_filter):
    assert SearchUtils.parse_search_filter(filter_string) == parsed_filter


@pytest.mark.parametrize("field", ["name", "type"])
@pytest.mark.parametrize("comparator", ["=", "!=", "LIKE", "ILIKE"])
@pytest.mark.parametrize(
    ("literal", "expected"),
    [
        ("'it''s'", "it's"),
        ("'it''''s'", "it''s"),
        (r"'100\%\\it''s'", r"100\%\\it's"),
        ("\"it''s\"", "it''s"),
        ('"path\\name"', "path\\name"),
    ],
)
def test_span_filter_quote_escaping(field, comparator, literal, expected):
    assert SearchTraceUtils.parse_search_filter(f"span.{field} {comparator} {literal}") == [
        {"type": "span", "key": field, "comparator": comparator, "value": expected}
    ]


@pytest.mark.parametrize("field", ["name", "type"])
@pytest.mark.parametrize("comparator", ["IN", "NOT IN"])
@pytest.mark.parametrize(
    ("literal", "expected"),
    [
        ("('it''s')", ("it's",)),
        ("('it''''s', 'plain')", ("it''s", "plain")),
        (r"('100%\it''s', 'a,b')", (r"100%\it's", "a,b")),
        ("(\"it''s\", 'it''s')", ("it''s", "it's")),
        (r"('path\name', 'trailing\')", (r"path\name", "trailing\\")),
    ],
)
def test_span_filter_list_quote_escaping(field, comparator, literal, expected):
    assert SearchTraceUtils.parse_search_filter(f"span.{field} {comparator} {literal}") == [
        {"type": "span", "key": field, "comparator": comparator, "value": expected}
    ]


@pytest.mark.parametrize(
    "filter_string",
    [
        "span.attributes.`gen_ai.request.model` = 'gpt-4o'",
        "span.attributes.`gen_ai.request.model` != 'gpt-4o'",
        "span.attributes.`gen_ai.request.model` IN ('gpt-4o')",
        "span.attributes.`gen_ai.request.model` NOT IN ('gpt-4o')",
    ],
)
def test_span_attribute_filter_rejects_unsupported_comparators(filter_string):
    with pytest.raises(
        MlflowException,
        match=r"comparator '(=|!=|IN|NOT IN)' is not supported\. "
        r"Supported comparators for span\.attributes\.<key>: ILIKE, LIKE, RLIKE\.",
    ) as e:
        SearchTraceUtils.parse_search_filter(filter_string)
    assert e.value.error_code == "INVALID_PARAMETER_VALUE"


@pytest.mark.parametrize("comparator", ["LIKE", "ILIKE", "RLIKE", "like", "ilike", "rlike"])
def test_span_attribute_filter_accepts_pattern_comparators(comparator):
    assert SearchTraceUtils.parse_search_filter(f"span.attributes.model {comparator} 'gpt%'") == [
        {"type": "span", "key": "attributes.model", "comparator": comparator, "value": "gpt%"}
    ]


@pytest.mark.parametrize(
    ("field", "filter_suffix", "comparator", "value"),
    [
        ("name", "= 'a'", "=", "a"),
        ("name", "in ('a', 'b')", "in", ("a", "b")),
        ("type", "like 'L%'", "like", "L%"),
        ("status", "ilike 'ok'", "ilike", "ok"),
        ("status", "rlike '^O'", "rlike", "^O"),
    ],
)
def test_span_filter_accepts_lowercase_comparators(field, filter_suffix, comparator, value):
    assert SearchTraceUtils.parse_search_filter(f"span.{field} {filter_suffix}") == [
        {"type": "span", "key": field, "comparator": comparator, "value": value}
    ]


@pytest.mark.parametrize("literal", ["()", "(1)", "('valid', 1)", "(('nested',),)"])
def test_span_filter_list_rejects_invalid_values(literal):
    with pytest.raises(MlflowException, match="While parsing a list in the query"):
        SearchTraceUtils.parse_search_filter(f"span.name IN {literal}")


@pytest.mark.parametrize(
    ("filter_string", "error_message"),
    [
        ("metric.acc >= 0.94; metrics.rmse < 1", "Search filter contained multiple expression"),
        ("m.acc >= 0.94", "Invalid entity type"),
        ("acc >= 0.94", "Invalid attribute key"),
        ("p.model >= 'LR'", "Invalid entity type"),
        ("attri.x != 1", "Invalid entity type"),
        ("a.x != 1", "Invalid entity type"),
        ("model >= 'LR'", "Invalid attribute key"),
        ("metrics.A > 0.1 OR params.B = 'LR'", "Invalid clause(s) in filter string"),
        ("metrics.A > 0.1 NAND params.B = 'LR'", "Invalid clause(s) in filter string"),
        ("metrics.A > 0.1 AND (params.B = 'LR')", "Invalid clause(s) in filter string"),
        ("`metrics.A > 0.1", "Invalid clause(s) in filter string"),
        ("param`.A > 0.1", "Invalid clause(s) in filter string"),
        ("`dummy.A > 0.1", "Invalid clause(s) in filter string"),
        ("dummy`.A > 0.1", "Invalid clause(s) in filter string"),
        ("attribute.start != 1", "Invalid attribute key"),
        ("attribute.experiment_id != 1", "Invalid attribute key"),
        ("attribute.lifecycle_stage = 'ACTIVE'", "Invalid attribute key"),
        ("attribute.name != 1", "Invalid attribute key"),
        ("attribute.time != 1", "Invalid attribute key"),
        ("attribute._status != 'RUNNING'", "Invalid attribute key"),
        ("attribute.status = true", "Invalid clause(s) in filter string"),
        ("dataset.status = 'true'", "Invalid dataset key"),
        ("dataset.profile = 'num_rows: 10'", "Invalid dataset key"),
        ("metrics.acc IS NULL", "IS NULL / IS NOT NULL is only supported for tags and params"),
        ("attribute.status IS NULL", "IS NULL / IS NOT NULL is only supported for tags and params"),
    ],
)
def test_error_filter(filter_string, error_message):
    with pytest.raises(MlflowException, match=re.escape(error_message)):
        SearchUtils.parse_search_filter(filter_string)


@pytest.mark.parametrize(
    ("filter_string", "error_message"),
    [
        ("metric.model = 'LR'", "Expected numeric value type for metric"),
        ("metric.model = '5'", "Expected numeric value type for metric"),
        ("params.acc = 5", "Expected a quoted string value for param"),
        ("tags.acc = 5", "Expected a quoted string value for tag"),
        ("metrics.acc != metrics.acc", "Expected numeric value type for metric"),
        ("1.0 > metrics.acc", "Expected 'Identifier' found"),
        ("attribute.status = 1", "Expected a quoted string value for attributes"),
    ],
)
def test_error_comparison_clauses(filter_string, error_message):
    with pytest.raises(MlflowException, match=error_message):
        SearchUtils.parse_search_filter(filter_string)


@pytest.mark.parametrize(
    ("filter_string", "error_message"),
    [
        ("params.acc = LR", "value is either not quoted or unidentified quote types"),
        ("tags.acc = LR", "value is either not quoted or unidentified quote types"),
        ("params.acc = `LR`", "value is either not quoted or unidentified quote types"),
        ("params.'acc = LR", "Invalid clause(s) in filter string"),
        ("params.acc = 'LR", "Invalid clause(s) in filter string"),
        ("params.acc = LR'", "Invalid clause(s) in filter string"),
        ("params.acc = \"LR'", "Invalid clause(s) in filter string"),
        ("tags.acc = \"LR'", "Invalid clause(s) in filter string"),
        ("tags.acc = = 'LR'", "Invalid clause(s) in filter string"),
        ("attribute.status IS 'RUNNING'", "Invalid clause(s) in filter string"),
    ],
)
def test_bad_quotes(filter_string, error_message):
    with pytest.raises(MlflowException, match=re.escape(error_message)):
        SearchUtils.parse_search_filter(filter_string)


@pytest.mark.parametrize(
    ("filter_string", "error_message"),
    [
        ("params.acc LR !=", "Invalid clause(s) in filter string"),
        ("params.acc LR", "Invalid clause(s) in filter string"),
        ("metric.acc !=", "Invalid clause(s) in filter string"),
        ("acc != 1.0", "Invalid attribute key"),
        ("foo is null", "Invalid attribute key"),
        ("1=1", "Expected 'Identifier' found"),
        ("1==2", "Expected 'Identifier' found"),
    ],
)
def test_invalid_clauses(filter_string, error_message):
    with pytest.raises(MlflowException, match=re.escape(error_message)):
        SearchUtils.parse_search_filter(filter_string)


@pytest.mark.parametrize(
    ("entity_type", "bad_comparators", "key", "entity_value"),
    [
        ("metrics", ["~", "~="], "abc", 1.0),
        ("params", [">", "<", ">=", "<=", "~"], "abc", "'my-param-value'"),
        ("tags", [">", "<", ">=", "<=", "~"], "abc", "'my-tag-value'"),
        ("attributes", [">", "<", ">=", "<=", "~"], "status", "'my-tag-value'"),
        ("attributes", ["LIKE", "ILIKE"], "start_time", 1234),
        ("datasets", [">", "<", ">=", "<=", "~"], "name", "'my-dataset-name'"),
    ],
)
def test_bad_comparators(entity_type, bad_comparators, key, entity_value):
    run = Run(
        run_info=RunInfo(
            run_id="hi",
            experiment_id=0,
            user_id="user-id",
            status=RunStatus.to_string(RunStatus.FAILED),
            start_time=0,
            end_time=1,
            lifecycle_stage=LifecycleStage.ACTIVE,
        ),
        run_data=RunData(metrics=[], params=[], tags=[]),
    )
    for bad_comparator in bad_comparators:
        bad_filter = f"{entity_type}.{key} {bad_comparator} {entity_value}"
        with pytest.raises(MlflowException, match="Invalid comparator"):
            SearchUtils.filter([run], bad_filter)


@pytest.mark.parametrize(
    ("search_utils", "filter_string"),
    [
        (SearchUtils, "params.p IN ('a', 'b')"),
        (SearchUtils, "params.p NOT IN ('a')"),
        (SearchUtils, "tags.t IN ('a', 'b')"),
        (SearchUtils, "metrics.m IN (1, 2)"),
        (SearchUtils, "params.p in ('a')"),
        (SearchExperimentsUtils, "tags.t IN ('a', 'b')"),
        (SearchModelUtils, "tags.t IN ('a', 'b')"),
        (SearchModelVersionUtils, "tags.t IN ('a', 'b')"),
    ],
)
def test_in_comparator_rejected_for_unsupported_entity_types(search_utils, filter_string):
    with pytest.raises(
        MlflowException, match=r"^Invalid comparator '(NOT )?IN' not one of '\{.*\}'$"
    ):
        search_utils.parse_search_filter(filter_string)


def test_invalid_comparator_message_lists_allowed_comparators():
    with pytest.raises(
        MlflowException,
        match=r"^Invalid comparator 'IN' not one of '\{.*\}'$",
    ) as exc:
        SearchUtils.is_numeric_attribute("attribute", "start_time", "IN")
    assert "LIKE" not in str(exc.value)

    with pytest.raises(
        MlflowException,
        match=r"^Invalid comparator '>' not one of '\{.*\}'$",
    ):
        SearchUtils.is_dataset("dataset", ">")


@pytest.mark.parametrize(
    ("filter_string", "matching_runs"),
    [
        (None, [0, 1, 2]),
        ("", [0, 1, 2]),
        ("attributes.status = 'FAILED'", [0, 2]),
        ("metrics.key1 = 123", [1]),
        ("metrics.key1 != 123", [0, 2]),
        ("metrics.key1 >= 123", [1, 2]),
        ("params.my_param = 'A'", [0, 1]),
        ("tags.tag1 = 'D'", [2]),
        ("tags.tag1 != 'D'", [1]),
        ("params.my_param = 'A' AND attributes.status = 'FAILED'", [0]),
        ("datasets.name = 'name1'", [0, 1]),
        ("datasets.name IN ('name1', 'name2')", [0, 1, 2]),
        ("datasets.digest IN ('digest1', 'digest2')", [0, 1, 2]),
        ("datasets.name = 'name1' AND datasets.digest = 'digest2'", []),
        ("datasets.context = 'train'", [0]),
        ("datasets.name = 'name1' AND datasets.context = 'train'", [0]),
    ],
)
def test_correct_filtering(filter_string, matching_runs):
    runs = [
        Run(
            run_info=RunInfo(
                run_id="hi",
                experiment_id=0,
                user_id="user-id",
                status=RunStatus.to_string(RunStatus.FAILED),
                start_time=0,
                end_time=1,
                lifecycle_stage=LifecycleStage.ACTIVE,
            ),
            run_data=RunData(
                metrics=[Metric("key1", 121, 1, 0)], params=[Param("my_param", "A")], tags=[]
            ),
            run_inputs=RunInputs(
                dataset_inputs=[
                    DatasetInput(
                        dataset=Dataset(
                            name="name1",
                            digest="digest1",
                            source_type="my_source_type",
                            source="source",
                        ),
                        tags=[InputTag(MLFLOW_DATASET_CONTEXT, "train")],
                    )
                ]
            ),
        ),
        Run(
            run_info=RunInfo(
                run_id="hi2",
                experiment_id=0,
                user_id="user-id",
                status=RunStatus.to_string(RunStatus.FINISHED),
                start_time=0,
                end_time=1,
                lifecycle_stage=LifecycleStage.ACTIVE,
            ),
            run_data=RunData(
                metrics=[Metric("key1", 123, 1, 0)],
                params=[Param("my_param", "A")],
                tags=[RunTag("tag1", "C")],
            ),
            run_inputs=RunInputs(
                dataset_inputs=[
                    DatasetInput(
                        dataset=Dataset(
                            name="name1",
                            digest="digest1",
                            source_type="my_source_type",
                            source="source",
                        ),
                        tags=[],
                    )
                ]
            ),
        ),
        Run(
            run_info=RunInfo(
                run_id="hi3",
                experiment_id=1,
                user_id="user-id",
                status=RunStatus.to_string(RunStatus.FAILED),
                start_time=0,
                end_time=1,
                lifecycle_stage=LifecycleStage.ACTIVE,
            ),
            run_data=RunData(
                metrics=[Metric("key1", 125, 1, 0)],
                params=[Param("my_param", "B")],
                tags=[RunTag("tag1", "D")],
            ),
            run_inputs=RunInputs(
                dataset_inputs=[
                    DatasetInput(
                        dataset=Dataset(
                            name="name2",
                            digest="digest2",
                            source_type="my_source_type",
                            source="source",
                        ),
                        tags=[],
                    )
                ]
            ),
        ),
    ]
    filtered_runs = SearchUtils.filter(runs, filter_string)
    assert set(filtered_runs) == {runs[i] for i in matching_runs}


@pytest.mark.parametrize(
    ("filter_string", "matching_runs"),
    [
        ("datasets.digest IN ('06409663', 'A1B2C3D4')", [0, 1]),
        ("datasets.name IN ('123', 'MyDataset')", [0, 1]),
        ("datasets.context IN ('2024', 'Train')", [0, 1]),
        ("datasets.digest IN ('06409663')", [0]),
        ("datasets.name IN ('MyDataset')", [1]),
        ("datasets.context IN ('Train')", [1]),
    ],
)
def test_dataset_in_clause_with_digits_and_uppercase(filter_string, matching_runs):
    runs = [
        Run(
            run_info=RunInfo(
                run_id="r1",
                experiment_id=0,
                user_id="user-id",
                status=RunStatus.to_string(RunStatus.FINISHED),
                start_time=0,
                end_time=1,
                lifecycle_stage=LifecycleStage.ACTIVE,
            ),
            run_data=RunData(metrics=[], params=[], tags=[]),
            run_inputs=RunInputs(
                dataset_inputs=[
                    DatasetInput(
                        dataset=Dataset(
                            name="123",
                            digest="06409663",
                            source_type="src",
                            source="s",
                        ),
                        tags=[InputTag(MLFLOW_DATASET_CONTEXT, "2024")],
                    )
                ]
            ),
        ),
        Run(
            run_info=RunInfo(
                run_id="r2",
                experiment_id=0,
                user_id="user-id",
                status=RunStatus.to_string(RunStatus.FINISHED),
                start_time=0,
                end_time=1,
                lifecycle_stage=LifecycleStage.ACTIVE,
            ),
            run_data=RunData(metrics=[], params=[], tags=[]),
            run_inputs=RunInputs(
                dataset_inputs=[
                    DatasetInput(
                        dataset=Dataset(
                            name="MyDataset",
                            digest="A1B2C3D4",
                            source_type="src",
                            source="s",
                        ),
                        tags=[InputTag(MLFLOW_DATASET_CONTEXT, "Train")],
                    )
                ]
            ),
        ),
    ]
    filtered_runs = SearchUtils.filter(runs, filter_string)
    assert set(filtered_runs) == {runs[i] for i in matching_runs}


def test_filter_runs_by_start_time():
    runs = [
        Run(
            run_info=RunInfo(
                run_id=run_id,
                experiment_id=0,
                user_id="user-id",
                status=RunStatus.to_string(RunStatus.FINISHED),
                start_time=idx,
                end_time=1,
                lifecycle_stage=LifecycleStage.ACTIVE,
            ),
            run_data=RunData(),
        )
        for idx, run_id in enumerate(["a", "b", "c"])
    ]
    assert SearchUtils.filter(runs, "attribute.start_time >= 0") == runs
    assert SearchUtils.filter(runs, "attribute.start_time > 1") == runs[2:]
    assert SearchUtils.filter(runs, "attribute.start_time = 2") == runs[2:]
    assert SearchUtils.filter(runs, "attribute.start_time = 1.5") == []


def test_filter_runs_by_user_id():
    runs = [
        Run(
            run_info=RunInfo(
                run_id="a",
                experiment_id=0,
                user_id="user-id",
                status=RunStatus.to_string(RunStatus.FINISHED),
                start_time=1,
                end_time=1,
                lifecycle_stage=LifecycleStage.ACTIVE,
            ),
            run_data=RunData(),
        ),
        Run(
            run_info=RunInfo(
                run_id="b",
                experiment_id=0,
                user_id="user-id2",
                status=RunStatus.to_string(RunStatus.FINISHED),
                start_time=1,
                end_time=1,
                lifecycle_stage=LifecycleStage.ACTIVE,
            ),
            run_data=RunData(),
        ),
    ]
    assert SearchUtils.filter(runs, "attribute.user_id = 'user-id2'")[0] == runs[1]


def test_filter_runs_by_end_time():
    runs = [
        Run(
            run_info=RunInfo(
                run_id=run_id,
                experiment_id=0,
                user_id="user-id",
                status=RunStatus.to_string(RunStatus.FINISHED),
                start_time=idx,
                end_time=idx,
                lifecycle_stage=LifecycleStage.ACTIVE,
            ),
            run_data=RunData(),
        )
        for idx, run_id in enumerate(["a", "b", "c"])
    ]
    assert SearchUtils.filter(runs, "attribute.end_time >= 0") == runs
    assert SearchUtils.filter(runs, "attribute.end_time > 1") == runs[2:]
    assert SearchUtils.filter(runs, "attribute.end_time = 2") == runs[2:]


@pytest.mark.parametrize(
    ("order_bys", "matching_runs"),
    [
        (None, [2, 1, 0]),
        ([], [2, 1, 0]),
        (["tags.noSuchTag"], [2, 1, 0]),
        (["attributes.status"], [2, 0, 1]),
        (["attributes.start_time"], [0, 2, 1]),
        (["metrics.key1 asc"], [0, 1, 2]),
        (['metrics."key1"  desc'], [2, 1, 0]),
        (["params.my_param"], [1, 0, 2]),
        (["params.my_param aSc", "attributes.status  ASC"], [0, 1, 2]),
        (["params.my_param", "attributes.status DESC"], [1, 0, 2]),
        (["params.my_param DESC", "attributes.status   DESC"], [2, 1, 0]),
        (["params.`my_param` DESC", "attributes.status DESC"], [2, 1, 0]),
        (["tags.tag1"], [1, 2, 0]),
        (["tags.tag1    DESC"], [2, 1, 0]),
    ],
)
def test_correct_sorting(order_bys, matching_runs):
    runs = [
        Run(
            run_info=RunInfo(
                run_id="9",
                experiment_id=0,
                user_id="user-id",
                status=RunStatus.to_string(RunStatus.FAILED),
                start_time=0,
                end_time=1,
                lifecycle_stage=LifecycleStage.ACTIVE,
            ),
            run_data=RunData(
                metrics=[Metric("key1", 121, 1, 0)], params=[Param("my_param", "A")], tags=[]
            ),
        ),
        Run(
            run_info=RunInfo(
                run_id="8",
                experiment_id=0,
                user_id="user-id",
                status=RunStatus.to_string(RunStatus.FINISHED),
                start_time=1,
                end_time=1,
                lifecycle_stage=LifecycleStage.ACTIVE,
            ),
            run_data=RunData(
                metrics=[Metric("key1", 123, 1, 0)],
                params=[Param("my_param", "A")],
                tags=[RunTag("tag1", "C")],
            ),
        ),
        Run(
            run_info=RunInfo(
                run_id="7",
                experiment_id=1,
                user_id="user-id",
                status=RunStatus.to_string(RunStatus.FAILED),
                start_time=1,
                end_time=1,
                lifecycle_stage=LifecycleStage.ACTIVE,
            ),
            run_data=RunData(
                metrics=[Metric("key1", 125, 1, 0)],
                params=[Param("my_param", "B")],
                tags=[RunTag("tag1", "D")],
            ),
        ),
    ]
    sorted_runs = SearchUtils.sort(runs, order_bys)
    sorted_run_indices = []
    for run in sorted_runs:
        for i, r in enumerate(runs):
            if r == run:
                sorted_run_indices.append(i)
                break
    assert sorted_run_indices == matching_runs


def test_order_by_metric_with_nans_infs_nones():
    metric_vals_str = ["nan", "inf", "-inf", "-1000", "0", "1000", "None"]
    runs = [
        Run(
            run_info=RunInfo(
                run_id=x,
                experiment_id=0,
                user_id="user",
                status=RunStatus.to_string(RunStatus.FINISHED),
                start_time=0,
                end_time=1,
                lifecycle_stage=LifecycleStage.ACTIVE,
            ),
            run_data=RunData(metrics=[Metric("x", None if x == "None" else float(x), 1, 0)]),
        )
        for x in metric_vals_str
    ]
    sorted_runs_asc = [x.info.run_id for x in SearchUtils.sort(runs, ["metrics.x asc"])]
    sorted_runs_desc = [x.info.run_id for x in SearchUtils.sort(runs, ["metrics.x desc"])]
    # asc
    assert sorted_runs_asc == ["-inf", "-1000", "0", "1000", "inf", "nan", "None"]
    # desc
    assert sorted_runs_desc == ["inf", "1000", "0", "-1000", "-inf", "nan", "None"]


@pytest.mark.parametrize(
    ("order_by", "error_message"),
    [
        ("m.acc", "Invalid entity type"),
        ("acc", "Invalid attribute key"),
        ("attri.x", "Invalid entity type"),
        ("`metrics.A", "Invalid order_by clause"),
        ("`metrics.A`", "Invalid entity type"),
        ("attribute.start", "Invalid attribute key"),
        ("attribute.experiment_id", "Invalid attribute key"),
        ("metrics.A != 1", "Invalid order_by clause"),
        ("params.my_param ", "Invalid order_by clause"),
        ("attribute.run_id ACS", "Invalid ordering key"),
        ("attribute.run_id decs", "Invalid ordering key"),
    ],
)
def test_invalid_order_by_search_runs(order_by, error_message):
    with pytest.raises(MlflowException, match=error_message):
        SearchUtils.parse_order_by_for_search_runs(order_by)


@pytest.mark.parametrize(
    ("order_by", "ascending_expected"),
    [
        ("metrics.`Mean Square Error`", True),
        ("metrics.`Mean Square Error` ASC", True),
        ("metrics.`Mean Square Error` DESC", False),
    ],
)
def test_space_order_by_search_runs(order_by, ascending_expected):
    identifier_type, identifier_name, ascending = SearchUtils.parse_order_by_for_search_runs(
        order_by
    )
    assert identifier_type == "metric"
    assert identifier_name == "Mean Square Error"
    assert ascending == ascending_expected


@pytest.mark.parametrize(
    ("order_by", "error_message"),
    [
        ("creation_timestamp DESC", "Invalid order by key"),
        ("last_updated_timestamp DESC blah", "Invalid order_by clause"),
        ("", "Invalid order_by clause"),
        ("timestamp somerandomstuff ASC", "Invalid order_by clause"),
        ("timestamp somerandomstuff", "Invalid order_by clause"),
        ("timestamp decs", "Invalid order_by clause"),
        ("timestamp ACS", "Invalid order_by clause"),
        ("name aCs", "Invalid ordering key"),
    ],
)
def test_invalid_order_by_search_registered_models(order_by, error_message):
    with pytest.raises(MlflowException, match=re.escape(error_message)):
        SearchUtils.parse_order_by_for_search_registered_models(order_by)


@pytest.mark.parametrize(
    ("page_token", "max_results", "matching_runs", "expected_next_page_token"),
    [
        (None, 1, [0], {"offset": 1}),
        (None, 2, [0, 1], {"offset": 2}),
        (None, 3, [0, 1, 2], None),
        (None, 5, [0, 1, 2], None),
        (None, 0, [], {"offset": 0}),
        ({"offset": 0}, 1, [0], {"offset": 1}),
        ({"offset": 0}, 3, [0, 1, 2], None),
        ({"offset": 0}, 0, [], {"offset": 0}),
        ({"offset": 1}, 1, [1], {"offset": 2}),
        ({"offset": 1}, 2, [1, 2], None),
        ({"offset": 1}, 3, [1, 2], None),
        ({"offset": 2}, 1, [2], None),
        ({"offset": 2}, 2, [2], None),
        ({"offset": 2}, 0, [], {"offset": 2}),
        ({"offset": 3}, 1, [], None),
    ],
)
def test_pagination(page_token, max_results, matching_runs, expected_next_page_token):
    runs = [
        Run(
            run_info=RunInfo(
                run_id="0",
                experiment_id=0,
                user_id="user-id",
                status=RunStatus.to_string(RunStatus.FAILED),
                start_time=0,
                end_time=1,
                lifecycle_stage=LifecycleStage.ACTIVE,
            ),
            run_data=RunData([], [], []),
        ),
        Run(
            run_info=RunInfo(
                run_id="1",
                experiment_id=0,
                user_id="user-id",
                status=RunStatus.to_string(RunStatus.FAILED),
                start_time=0,
                end_time=1,
                lifecycle_stage=LifecycleStage.ACTIVE,
            ),
            run_data=RunData([], [], []),
        ),
        Run(
            run_info=RunInfo(
                run_id="2",
                experiment_id=0,
                user_id="user-id",
                status=RunStatus.to_string(RunStatus.FAILED),
                start_time=0,
                end_time=1,
                lifecycle_stage=LifecycleStage.ACTIVE,
            ),
            run_data=RunData([], [], []),
        ),
    ]
    encoded_page_token = None
    if page_token:
        encoded_page_token = base64.b64encode(json.dumps(page_token).encode("utf-8"))
    paginated_runs, next_page_token = SearchUtils.paginate(runs, encoded_page_token, max_results)

    paginated_run_indices = []
    for run in paginated_runs:
        for i, r in enumerate(runs):
            if r == run:
                paginated_run_indices.append(i)
                break
    assert paginated_run_indices == matching_runs

    decoded_next_page_token = None
    if next_page_token:
        decoded_next_page_token = json.loads(base64.b64decode(next_page_token))
    assert decoded_next_page_token == expected_next_page_token


@pytest.mark.parametrize(
    ("page_token", "error_message"),
    [
        (base64.b64encode(json.dumps({}).encode("utf-8")), "Invalid page token"),
        (base64.b64encode(json.dumps({"offset": "a"}).encode("utf-8")), "Invalid page token"),
        (base64.b64encode(json.dumps({"offsoot": 7}).encode("utf-8")), "Invalid page token"),
        (base64.b64encode(json.dumps({"offset": None}).encode("utf-8")), "Invalid page token"),
        (base64.b64encode(json.dumps({"offset": ""}).encode("utf-8")), "Invalid page token"),
        (base64.b64encode(json.dumps({"offset": []}).encode("utf-8")), "Invalid page token"),
        (base64.b64encode(b'{"offset": 1e999}'), "Invalid page token"),
        (base64.b64encode(b'{"offset": Infinity}'), "Invalid page token"),
        (base64.b64encode(b"not json"), "Invalid page token"),
        ("not base64", "Invalid page token"),
    ],
)
def test_invalid_page_tokens(page_token, error_message):
    with pytest.raises(MlflowException, match=error_message):
        SearchUtils.paginate([], page_token, 1)


def test_like_pattern_with_plus_character():
    import mlflow

    name = "jamie-foo C+W bar"
    mlflow.create_experiment(name)

    exps = mlflow.search_experiments(filter_string=f'name LIKE "{name}"')
    assert len(exps) == 1

    exps = mlflow.search_experiments(filter_string='name LIKE "jamie-foo C+%"')
    assert len(exps) == 1


@pytest.mark.parametrize(
    ("filter_string", "expected_run_ids"),
    [
        ("tags.k LIKE 'a%b'", ["newline-inside"]),
        ("tags.k LIKE 'a_b'", ["newline-inside"]),
        ("tags.k LIKE 'abc'", ["plain"]),
        ("tags.k LIKE 'abc%'", ["trailing", "plain"]),
        ("tags.k LIKE '%c'", ["plain"]),
        ("tags.k ILIKE 'A_B'", ["newline-inside"]),
        ("tags.k ILIKE 'ABC'", ["plain"]),
    ],
)
def test_filter_runs_like_matches_newlines(filter_string, expected_run_ids):
    runs = [
        Run(
            run_info=RunInfo(
                run_id=run_id,
                experiment_id=0,
                user_id="user",
                status=RunStatus.to_string(RunStatus.FINISHED),
                start_time=1,
                end_time=1,
                lifecycle_stage=LifecycleStage.ACTIVE,
            ),
            run_data=RunData(tags=[RunTag("k", value)]),
        )
        for run_id, value in [("newline-inside", "a\nb"), ("trailing", "abc\n"), ("plain", "abc")]
    ]
    filtered = SearchUtils.filter(runs, filter_string)
    assert [run.info.run_id for run in filtered] == expected_run_ids


def test_filter_runs_by_tag_and_param_is_null():
    run_with_tag = Run(
        run_info=RunInfo(
            run_id="run1",
            experiment_id=0,
            user_id="user",
            status=RunStatus.to_string(RunStatus.FINISHED),
            start_time=0,
            end_time=1,
            lifecycle_stage=LifecycleStage.ACTIVE,
        ),
        run_data=RunData(tags=[RunTag("env", "prod")], params=[], metrics=[]),
    )
    run_with_param = Run(
        run_info=RunInfo(
            run_id="run2",
            experiment_id=0,
            user_id="user",
            status=RunStatus.to_string(RunStatus.FINISHED),
            start_time=0,
            end_time=1,
            lifecycle_stage=LifecycleStage.ACTIVE,
        ),
        run_data=RunData(tags=[], params=[Param("lr", "0.01")], metrics=[]),
    )
    runs = [run_with_tag, run_with_param]

    assert [r.info.run_id for r in SearchUtils.filter(runs, "tags.env IS NOT NULL")] == ["run1"]
    assert [r.info.run_id for r in SearchUtils.filter(runs, "tags.env IS NULL")] == ["run2"]
    assert [r.info.run_id for r in SearchUtils.filter(runs, "params.lr IS NOT NULL")] == ["run2"]
    assert [r.info.run_id for r in SearchUtils.filter(runs, "params.lr IS NULL")] == ["run1"]


def test_search_trace_utils_filter_tag_is_null():
    loc = trace_location.TraceLocation.from_experiment_id("0")
    trace1 = TraceInfo(
        trace_id="t1",
        trace_location=loc,
        request_time=0,
        state=TraceState.OK,
        tags={"env": "prod", "region": "us"},
    )
    trace2 = TraceInfo(
        trace_id="t2",
        trace_location=loc,
        request_time=0,
        state=TraceState.OK,
        tags={"env": "staging"},
    )
    trace3 = TraceInfo(
        trace_id="t3",
        trace_location=loc,
        request_time=0,
        state=TraceState.OK,
        tags={},
    )
    traces = [trace1, trace2, trace3]

    result = SearchTraceUtils.filter(traces, "tag.region IS NULL")
    assert {t.trace_id for t in result} == {"t2", "t3"}

    result = SearchTraceUtils.filter(traces, "tag.region IS NOT NULL")
    assert {t.trace_id for t in result} == {"t1"}

    result = SearchTraceUtils.filter(traces, "tag.env IS NULL")
    assert {t.trace_id for t in result} == {"t3"}

    result = SearchTraceUtils.filter(traces, "tag.env IS NOT NULL")
    assert {t.trace_id for t in result} == {"t1", "t2"}

    result = SearchTraceUtils.filter(traces, 'tag.region IS NULL AND tag.env = "staging"')
    assert {t.trace_id for t in result} == {"t2"}


@pytest.mark.parametrize(
    ("filter_string", "expected_trace_ids"),
    [
        ("attributes.name IN ('chat', 'plan')", {"t0", "t1"}),
        ("trace.name NOT IN ('chat')", {"t1", "t2", "t3"}),
        (r"attributes.name IN ('O''Reilly\new')", {"t3"}),
        (r"attributes.name = 'O''Reilly\new'", {"t3"}),
        (r"tag.`mlflow.traceName` IN ('O''Reilly\new')", {"t3"}),
        (r"tag.`mlflow.traceName` = 'O''Reilly\new'", {"t3"}),
    ],
)
def test_search_trace_utils_filter_trace_name(filter_string, expected_trace_ids):
    loc = trace_location.TraceLocation.from_experiment_id("0")
    traces = [
        TraceInfo(
            trace_id=f"t{i}",
            trace_location=loc,
            request_time=0,
            state=TraceState.OK,
            tags={"mlflow.traceName": name},
        )
        for i, name in enumerate(["chat", "plan", "summarize", r"O'Reilly\new"])
    ]

    result = SearchTraceUtils.filter(traces, filter_string)
    assert {t.trace_id for t in result} == expected_trace_ids


@pytest.mark.parametrize("operator", ["IN", "in", "NOT IN"])
def test_search_trace_utils_rejects_other_tag_lists(operator):
    with pytest.raises(MlflowException, match=r"Invalid comparator .* for tag 'env'"):
        SearchTraceUtils.parse_search_filter_for_search_traces(f"tag.env {operator} ('prod')")


def test_search_trace_utils_filter_metadata_is_null():
    loc = trace_location.TraceLocation.from_experiment_id("0")
    trace1 = TraceInfo(
        trace_id="t1",
        trace_location=loc,
        request_time=0,
        state=TraceState.OK,
        trace_metadata={"user": "alice", "session": "s1"},
    )
    trace2 = TraceInfo(
        trace_id="t2",
        trace_location=loc,
        request_time=0,
        state=TraceState.OK,
        trace_metadata={"user": "bob"},
    )
    trace3 = TraceInfo(
        trace_id="t3",
        trace_location=loc,
        request_time=0,
        state=TraceState.OK,
        trace_metadata={},
    )
    traces = [trace1, trace2, trace3]

    result = SearchTraceUtils.filter(traces, "metadata.session IS NULL")
    assert {t.trace_id for t in result} == {"t2", "t3"}

    result = SearchTraceUtils.filter(traces, "metadata.session IS NOT NULL")
    assert {t.trace_id for t in result} == {"t1"}


@pytest.mark.parametrize("dialect", ["sqlite", "postgresql", "mysql", "mssql"])
def test_sql_comparison_explicit_escape(dialect):
    engine_dialect = sa.dialects.registry.load(dialect)()
    regular = SearchUtils.get_sql_comparison_func("ILIKE", dialect)(SqlSpan.name, r"a\_%")
    escaped = SearchUtils.get_sql_comparison_func("ILIKE", dialect, ilike_escape="\\")(
        SqlSpan.name, r"a\_%"
    )
    assert "ESCAPE" not in str(regular.compile(dialect=engine_dialect))
    assert "ESCAPE" in str(escaped.compile(dialect=engine_dialect))
    if dialect == "mssql":
        assert "COLLATE" in str(escaped.compile(dialect=engine_dialect))


def _mysql_sql(comparator, expression, value):
    from sqlalchemy.dialects import mysql

    func = SearchUtils.get_sql_expression_comparison_func(comparator, "mysql")
    return str(func(expression, value).compile(dialect=mysql.dialect()))


def _collated_column():
    from mlflow.store.tracking.dbmodels.models import SqlSkillVersion

    # A collated column is an expression rather than a mapped column, so it has
    # no .class_ for the raw BINARY SQL that get_sql_comparison_func builds.
    return SqlSkillVersion.status.__clause_element__().collate("utf8mb4_bin")


@pytest.mark.parametrize("comparator", ["=", "!=", "LIKE"])
def test_sql_expression_comparison_func_is_case_sensitive_on_mysql(comparator):
    assert "binary(" in _mysql_sql(comparator, _collated_column(), "Act%")


def test_sql_expression_comparison_func_keeps_ilike_case_insensitive_on_mysql():
    from sqlalchemy.dialects import mysql

    column = _collated_column()
    expected = str(column.ilike("ACT%").compile(dialect=mysql.dialect()))
    assert _mysql_sql("ILIKE", column, "ACT%") == expected
    assert "lower(" in expected


@pytest.mark.parametrize("comparator", ["IN", "NOT IN"])
def test_sql_expression_comparison_func_binds_lists_on_mysql(comparator):
    assert "binary(" in _mysql_sql(comparator, _collated_column(), ["active", "draft"])


def test_sql_expression_comparison_func_supports_rlike_on_mysql():
    sql = _mysql_sql("RLIKE", _collated_column(), "^Act")
    assert "AS BINARY) REGEXP binary(" in sql


@pytest.mark.parametrize("dialect", ["sqlite", "postgresql", "mssql"])
@pytest.mark.parametrize("comparator", ["=", "LIKE", "ILIKE"])
def test_sql_expression_comparison_func_delegates_on_other_dialects(dialect, comparator):
    column = _collated_column()
    expression_func = SearchUtils.get_sql_expression_comparison_func(comparator, dialect)
    column_func = SearchUtils.get_sql_comparison_func(comparator, dialect)
    assert expression_func(column, "act%").compare(column_func(column, "act%"))


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("4", 4.0),
        ("4.0", 4.0),
        ("-0.5", -0.5),
        ("1e3", 1000.0),
        ("9007199254740991", 9007199254740991.0),
        # Not the JSON spelling of a number
        ("", None),
        ("good", None),
        ("true", None),
        (" 4", None),
        ("+4", None),
        ("4.", None),
        (".5", None),
        ("1_000", None),
        ("NaN", None),
        ("Infinity", None),
        # Too large to be told apart from its neighbors as a double
        ("9007199254740992", None),
        ("-9007199254740993", None),
        ("1e999", None),
    ],
)
def test_parse_assessment_number(value: str, expected: float | None):
    assert SearchTraceUtils._parse_assessment_number(value) == expected


@pytest.mark.parametrize("comparator", ["LIKE", "ILIKE"])
def test_json_pattern_comparison_decodes_strings_with_openjson_on_mssql(comparator):
    from sqlalchemy.dialects import mssql

    from mlflow.store.tracking.dbmodels.models import SqlAssessments

    func = SearchTraceUtils._get_sql_json_comparison_func(comparator, "mssql")
    query = sa.select(SqlAssessments.trace_id).where(func(SqlAssessments.value, "go%"))
    sql = str(query.compile(dialect=mssql.dialect()))
    # JSON_VALUE truncates to 4000 characters (NULL in lax mode), OPENJSON doesn't
    assert "json_value" not in sql.lower()
    assert "openjson" in sql.lower()
    assert "COLLATE" in sql
    # The OPENJSON subquery is correlated with the outer assessments table
    assert sql.count("FROM assessments") == 1


def test_trace_preview_alias_does_not_replace_tag_or_metadata_keys():
    parsed = SearchTraceUtils.parse_search_filter_for_search_traces(
        "request RLIKE 'input' AND tag.request = 'tag' AND metadata.response = 'metadata'"
    )
    assert [clause["key"] for clause in parsed] == ["request_preview", "request", "response"]


@pytest.mark.parametrize("field", ["request", "response"])
def test_trace_preview_regex_requires_sql_store(field):
    with pytest.raises(MlflowException, match="require a SQL-backed tracking store"):
        SearchTraceUtils.filter([], f"{field} RLIKE 'pattern'")
