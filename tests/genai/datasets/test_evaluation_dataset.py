import json
import math
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from mlflow.data.dataset_source_registry import get_dataset_source_from_json
from mlflow.data.spark_dataset_source import SparkDatasetSource
from mlflow.entities.evaluation_dataset import DatasetGranularity
from mlflow.entities.evaluation_dataset import EvaluationDataset as MLflowEvaluationDataset
from mlflow.genai.datasets.databricks_evaluation_dataset_source import (
    DatabricksEvaluationDatasetSource,
    DatabricksUCTableDatasetSource,
)
from mlflow.genai.datasets.entities import EvaluationDatasetVersion
from mlflow.genai.datasets.evaluation_dataset import (
    EvaluationDataset,
    compute_records_sha256,
)
from mlflow.utils.mlflow_tags import MLFLOW_GENAI_EVALUATE_DATASET_IDENTITY


def create_test_source_json(table_name: str = "main.default.testtable") -> str:
    """Create a JSON string source value consistent with Databricks managed evaluation datasets.

    This format matches the behavior of Databricks managed evaluation datasets as of July 2025.
    """
    return json.dumps({"table_name": table_name})


def create_mock_managed_dataset(source_value: Any) -> Mock:
    """Create a mock Databricks Agent Evaluation ManagedDataset for testing"""
    mock_dataset = Mock()
    mock_dataset.dataset_id = getattr(source_value, "dataset_id", "test-dataset-id")
    mock_dataset.name = getattr(source_value, "_table_name", "catalog.schema.table")
    mock_dataset.digest = "test-digest"
    mock_dataset.schema = "test-schema"
    mock_dataset.profile = "test-profile"
    mock_dataset.source = source_value
    mock_dataset.source_type = "databricks-uc-table"
    mock_dataset.create_time = "2024-01-01T00:00:00"
    mock_dataset.created_by = "test-user"
    mock_dataset.last_update_time = "2024-01-02T00:00:00"
    mock_dataset.last_updated_by = "test-user-2"
    mock_dataset.version = None

    # Mock methods
    mock_dataset.to_df.return_value = pd.DataFrame({"col1": [1, 2, 3], "col2": ["a", "b", "c"]})
    mock_dataset.set_profile.return_value = mock_dataset
    mock_dataset.merge_records.return_value = mock_dataset

    return mock_dataset


@pytest.fixture
def mock_managed_dataset() -> Mock:
    """Create a mock Databricks Agent Evaluation ManagedDataset for testing."""
    return create_mock_managed_dataset(create_test_source_json())


def create_dataset_with_source(source_value: Any) -> EvaluationDataset:
    """Factory function to create EvaluationDataset with specific source value."""
    mock_dataset = create_mock_managed_dataset(source_value)
    return EvaluationDataset(mock_dataset)


def test_evaluation_dataset_properties(mock_managed_dataset):
    dataset = EvaluationDataset(mock_managed_dataset)

    assert dataset.dataset_id == "test-dataset-id"
    assert dataset.name == "catalog.schema.table"
    assert dataset.digest == "test-digest"
    assert dataset.schema == "test-schema"
    assert dataset.profile == "test-profile"
    assert dataset.source_type == "databricks-uc-table"
    assert dataset.create_time == "2024-01-01T00:00:00"
    assert dataset.created_by == "test-user"
    assert dataset.last_update_time == "2024-01-02T00:00:00"
    assert dataset.last_updated_by == "test-user-2"
    assert isinstance(dataset.source, DatabricksEvaluationDatasetSource)
    assert dataset.source.table_name == "catalog.schema.table"
    assert dataset.source.dataset_id == "test-dataset-id"


def test_evaluation_dataset_source_with_string_source():
    dataset = create_dataset_with_source("string-value")

    assert isinstance(dataset.source, DatabricksEvaluationDatasetSource)
    assert dataset.source.table_name == "catalog.schema.table"
    assert dataset.source.dataset_id == "test-dataset-id"


def test_evaluation_dataset_source_with_none():
    dataset = create_dataset_with_source(None)

    assert isinstance(dataset.source, DatabricksEvaluationDatasetSource)
    assert dataset.source.table_name == "catalog.schema.table"
    assert dataset.source.dataset_id == "test-dataset-id"


def test_evaluation_dataset_source_always_returns_databricks_evaluation_dataset_source():
    existing_source = DatabricksEvaluationDatasetSource(
        table_name="existing.table", dataset_id="existing-id"
    )
    dataset = create_dataset_with_source(existing_source)

    assert isinstance(dataset.source, DatabricksEvaluationDatasetSource)
    assert dataset.source.table_name == "existing.table"
    assert dataset.source.dataset_id == "existing-id"

    spark_source = SparkDatasetSource(table_name="spark.table")
    dataset = create_dataset_with_source(spark_source)

    assert isinstance(dataset.source, DatabricksEvaluationDatasetSource)
    assert dataset.source.table_name == "spark.table"
    assert dataset.source.dataset_id == "test-dataset-id"


def test_evaluation_dataset_to_df(mock_managed_dataset):
    dataset = EvaluationDataset(mock_managed_dataset)

    df = dataset.to_df()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3
    mock_managed_dataset.to_df.assert_called_once()


def test_evaluation_dataset_to_mlflow_entity(mock_managed_dataset):
    dataset = EvaluationDataset(mock_managed_dataset)

    entity = dataset._to_mlflow_entity()
    assert entity.name == "catalog.schema.table"
    assert entity.digest == "test-digest"
    assert entity.source_type == "databricks-uc-table"

    source_dict = json.loads(entity.source)
    assert source_dict["table_name"] == "catalog.schema.table"
    assert source_dict["dataset_id"] == "test-dataset-id"
    assert entity.schema == "test-schema"
    assert entity.profile == "test-profile"


def test_evaluation_dataset_to_mlflow_entity_with_existing_source():
    existing_source = DatabricksEvaluationDatasetSource(
        table_name="existing.table", dataset_id="existing-id"
    )
    dataset = create_dataset_with_source(existing_source)

    entity = dataset._to_mlflow_entity()
    assert entity.name == "existing.table"
    assert entity.digest == "test-digest"
    assert entity.source_type == "databricks-uc-table"

    source_dict = json.loads(entity.source)
    assert source_dict["table_name"] == "existing.table"
    assert source_dict["dataset_id"] == "existing-id"
    assert entity.schema == "test-schema"
    assert entity.profile == "test-profile"


def test_evaluation_dataset_to_mlflow_entity_preserves_version():
    source = DatabricksEvaluationDatasetSource(
        table_name="catalog.schema.table",
        dataset_id="test-dataset-id",
        version=7,
    )
    dataset = create_dataset_with_source(source)
    dataset._databricks_dataset.version = {"version": 7}

    assert dataset.version == 7

    entity = dataset._to_mlflow_entity()
    assert json.loads(entity.source)["version"] == 7


def test_evaluation_dataset_set_profile(mock_managed_dataset):
    dataset = EvaluationDataset(mock_managed_dataset)

    new_dataset = dataset.set_profile("new-profile")
    assert isinstance(new_dataset, EvaluationDataset)
    mock_managed_dataset.set_profile.assert_called_once_with("new-profile")


def test_evaluation_dataset_merge_records(mock_managed_dataset):
    dataset = EvaluationDataset(mock_managed_dataset)

    new_records = [{"col1": 4, "col2": "d"}]
    new_dataset = dataset.merge_records(new_records)
    assert isinstance(new_dataset, EvaluationDataset)
    mock_managed_dataset.merge_records.assert_called_once_with(new_records)


def test_evaluation_dataset_delete_records(mock_managed_dataset):
    dataset = EvaluationDataset(mock_managed_dataset)

    record_ids = ["record-1", "record-2"]
    dataset.delete_records(record_ids)
    mock_managed_dataset.delete_records.assert_called_once_with(record_ids)


def test_evaluation_dataset_list_versions(mock_managed_dataset):
    mock_managed_dataset.list_versions.return_value = [
        SimpleNamespace(version=1),
        SimpleNamespace(
            version=2,
            create_time="2026-07-08T22:37:21Z",
            created_by="user@example.com",
            operation="WRITE",
        ),
    ]

    dataset = EvaluationDataset(mock_managed_dataset)
    versions = dataset.list_versions()

    assert versions == [
        EvaluationDatasetVersion(version=1),
        EvaluationDatasetVersion(
            version=2,
            created_at=datetime(2026, 7, 8, 22, 37, 21, tzinfo=timezone.utc),
            created_by="user@example.com",
            operation="WRITE",
        ),
    ]
    mock_managed_dataset.list_versions.assert_called_once_with()


def test_evaluation_dataset_version_repr_formats_created_at():
    version = EvaluationDatasetVersion(
        version=4,
        created_at=datetime(2026, 7, 8, 22, 37, 21, tzinfo=timezone.utc),
        created_by="user@example.com",
        operation="OPTIMIZE",
    )

    assert repr(version) == (
        "EvaluationDatasetVersion(version=4, created_at='2026-07-08 22:37:21 UTC', "
        "created_by='user@example.com', operation='OPTIMIZE')"
    )


def test_evaluation_dataset_digest_computation(mock_managed_dataset):
    # Test when managed dataset has no digest
    mock_managed_dataset.digest = None

    dataset = EvaluationDataset(mock_managed_dataset)
    digest = dataset.digest

    assert digest is not None


def test_evaluation_dataset_to_evaluation_dataset(mock_managed_dataset):
    dataset = EvaluationDataset(mock_managed_dataset)

    legacy_dataset = dataset.to_evaluation_dataset(
        path="/path/to/data", feature_names=["col1", "col2"]
    )

    assert legacy_dataset._features_data.equals(dataset.to_df())
    assert legacy_dataset._path == "/path/to/data"
    assert legacy_dataset._feature_names == ["col1", "col2"]
    assert legacy_dataset.name == "catalog.schema.table"
    assert legacy_dataset.digest == "test-digest"


def test_databricks_uc_table_dataset_source():
    source_json = json.dumps({"table_name": "catalog.schema.table", "dataset_id": "test-id"})

    source = get_dataset_source_from_json(source_json, "databricks-uc-table")
    assert isinstance(source, DatabricksUCTableDatasetSource)
    assert source._get_source_type() == "databricks-uc-table"
    assert source.table_name == "catalog.schema.table"
    assert source.dataset_id == "test-id"


def _create_mlflow_evaluation_dataset() -> MLflowEvaluationDataset:
    return MLflowEvaluationDataset(
        dataset_id="test-id",
        name="test-dataset",
        digest="test-digest",
        created_time=0,
        last_update_time=0,
    )


@pytest.mark.parametrize(
    ("input_keys", "expected_granularity"),
    [
        # empty keys -> UNKNOWN
        (set(), DatasetGranularity.UNKNOWN),
        # no 'goal' field -> TRACE
        ({"request"}, DatasetGranularity.TRACE),
        ({"messages"}, DatasetGranularity.TRACE),
        ({"query", "context"}, DatasetGranularity.TRACE),
        # 'goal' and only session fields -> SESSION
        ({"goal"}, DatasetGranularity.SESSION),
        ({"goal", "persona"}, DatasetGranularity.SESSION),
        ({"goal", "context"}, DatasetGranularity.SESSION),
        ({"goal", "persona", "context"}, DatasetGranularity.SESSION),
        # 'goal' mixed with non-session fields -> UNKNOWN
        ({"goal", "request"}, DatasetGranularity.UNKNOWN),
        ({"goal", "messages"}, DatasetGranularity.UNKNOWN),
        ({"goal", "persona", "extra_field"}, DatasetGranularity.UNKNOWN),
    ],
)
def test_classify_input_fields(
    input_keys,
    expected_granularity,
):
    dataset = _create_mlflow_evaluation_dataset()
    result = dataset._classify_input_fields(input_keys)
    assert result == expected_granularity


def test_evaluation_dataset_pinned_version_is_kept(mock_managed_dataset):
    mock_managed_dataset.version = 2
    dataset = EvaluationDataset(mock_managed_dataset)

    assert json.loads(dataset._to_mlflow_entity().source)["version"] == 2
    mock_managed_dataset.list_versions.assert_not_called()


def test_evaluation_dataset_latest_handle_resolves_newest_version(mock_managed_dataset):
    mock_managed_dataset.list_versions.return_value = [
        SimpleNamespace(version=1),
        SimpleNamespace(version=3),
        SimpleNamespace(version=2),
    ]
    dataset = EvaluationDataset(mock_managed_dataset)

    assert dataset.version is None
    assert dataset.source.version == 3
    assert json.loads(dataset._to_mlflow_entity().source)["version"] == 3
    mock_managed_dataset.list_versions.assert_called_once_with()


def test_evaluation_dataset_latest_version_lookup_failure_omits_version(mock_managed_dataset):
    mock_managed_dataset.list_versions.side_effect = Exception("boom")
    dataset = EvaluationDataset(mock_managed_dataset)

    assert "version" not in json.loads(dataset._to_mlflow_entity().source)


def test_evaluation_dataset_oss_store_source_is_unchanged():
    mlflow_dataset = _create_mlflow_evaluation_dataset()
    dataset = EvaluationDataset(mlflow_dataset)

    assert dataset.source is mlflow_dataset.source


def test_evaluation_dataset_to_df_records_identity(mock_managed_dataset):
    mock_managed_dataset.list_versions.return_value = [SimpleNamespace(version=5)]
    dataset = EvaluationDataset(mock_managed_dataset)

    df = dataset.to_df()

    identity = df.attrs[MLFLOW_GENAI_EVALUATE_DATASET_IDENTITY]
    assert identity == {
        "name": "catalog.schema.table",
        "digest": "test-digest",
        "source_type": "databricks-uc-table",
        "source": dataset.source.to_json(),
        "schema": "test-schema",
        "profile": "test-profile",
        "records_sha256": compute_records_sha256(df),
    }
    assert json.loads(identity["source"]) == {
        "table_name": "catalog.schema.table",
        "dataset_id": "test-dataset-id",
        "version": 5,
    }
    json.dumps(identity)


def test_evaluation_dataset_to_df_identity_with_computed_digest(mock_managed_dataset):
    mock_managed_dataset.digest = None
    dataset = EvaluationDataset(mock_managed_dataset)

    df = dataset.to_df()

    assert df.attrs[MLFLOW_GENAI_EVALUATE_DATASET_IDENTITY]["digest"] == dataset.digest
    mock_managed_dataset.to_df.assert_called_once()


def test_evaluation_dataset_oss_store_to_df_records_identity():
    mlflow_dataset = _create_mlflow_evaluation_dataset()
    records = pd.DataFrame({"inputs": [{"q": "a"}], "expectations": [{"e": 1}]})
    dataset = EvaluationDataset(mlflow_dataset)

    with patch.object(MLflowEvaluationDataset, "to_df", return_value=records):
        df = dataset.to_df()

    identity = df.attrs[MLFLOW_GENAI_EVALUATE_DATASET_IDENTITY]
    assert identity["name"] == "test-dataset"
    assert identity["digest"] == "test-digest"
    assert identity["source"] == mlflow_dataset.source.to_json()
    assert identity["records_sha256"] == compute_records_sha256(df)


def test_compute_records_sha256_hashes_dict_columns():
    df = pd.DataFrame({"inputs": [{"q": "a"}]})
    edited = pd.DataFrame({"inputs": [{"q": "b"}]})

    assert compute_records_sha256(df) != compute_records_sha256(edited)


@pytest.mark.parametrize(
    ("original", "edited"),
    [
        ([0.12345678901], [0.12345678902]),
        ([None], [math.nan]),
        ([{"when": datetime(2026, 1, 1)}], [{"when": "2026-01-01 00:00:00"}]),
    ],
    ids=["close_floats", "none_and_nan", "datetime_and_string"],
)
def test_compute_records_sha256_detects_small_edits(original, edited):
    df = pd.DataFrame({"inputs": [{"q": "a"}], "value": original})
    edited_df = pd.DataFrame({"inputs": [{"q": "a"}], "value": edited})

    assert compute_records_sha256(df) != compute_records_sha256(edited_df)


def test_compute_records_sha256_ignores_column_order():
    df = pd.DataFrame({"inputs": [{"q": "a"}], "outputs": ["x"]})

    assert compute_records_sha256(df) == compute_records_sha256(df[["outputs", "inputs"]])


def test_evaluation_dataset_latest_version_is_resolved_after_the_records_are_read(
    mock_managed_dataset,
):
    mock_managed_dataset.list_versions.return_value = [SimpleNamespace(version=5)]
    dataset = EvaluationDataset(mock_managed_dataset)
    assert dataset.source.version == 5

    mock_managed_dataset.list_versions.return_value = [
        SimpleNamespace(version=5),
        SimpleNamespace(version=6),
    ]
    df = dataset.to_df()

    assert dataset.source.version == 6
    assert json.loads(df.attrs[MLFLOW_GENAI_EVALUATE_DATASET_IDENTITY]["source"])["version"] == 6


def test_evaluation_dataset_failed_version_lookup_after_reading_records_omits_version(
    mock_managed_dataset,
):
    mock_managed_dataset.list_versions.return_value = [SimpleNamespace(version=5)]
    dataset = EvaluationDataset(mock_managed_dataset)
    assert dataset.source.version == 5

    mock_managed_dataset.list_versions.side_effect = Exception("boom")
    df = dataset.to_df()

    assert dataset.source.version is None
    assert "version" not in json.loads(df.attrs[MLFLOW_GENAI_EVALUATE_DATASET_IDENTITY]["source"])


@pytest.mark.parametrize("record_ids", [["r1"], ["r1", "r2"], []])
@pytest.mark.parametrize("version_available", [False, True])
def test_managed_delete_records_refreshes_cached_records_and_version(
    mock_managed_dataset, record_ids, version_available
):
    # The managed backend is external; keep its records and versions stateful locally.
    records = [{"record_id": "r1", "inputs": {"q": "a"}}, {"record_id": "r2", "inputs": {"q": "b"}}]
    version = [1]
    mock_managed_dataset.to_df.side_effect = lambda: pd.DataFrame(
        records, columns=["record_id", "inputs"]
    )
    mock_managed_dataset.list_versions.side_effect = lambda: (
        [SimpleNamespace(version=version[0])] if version_available or version[0] > 1 else []
    )

    def delete(ids):
        records[:] = [record for record in records if record["record_id"] not in ids]
        version[0] += 1

    mock_managed_dataset.delete_records.side_effect = delete
    dataset = EvaluationDataset(mock_managed_dataset)
    before = dataset.to_df()
    assert before["record_id"].tolist() == ["r1", "r2"]
    assert dataset.source.version == (1 if version_available else None)

    assert dataset.delete_records(record_ids) is None

    assert not dataset.has_records()
    assert dataset.source.version == 2
    after = dataset.to_df()
    assert after["record_id"].tolist() == [rid for rid in ["r1", "r2"] if rid not in record_ids]
    identity = after.attrs[MLFLOW_GENAI_EVALUATE_DATASET_IDENTITY]
    assert json.loads(identity["source"])["version"] == 2
    assert identity["records_sha256"] == compute_records_sha256(after)
    assert dataset.to_df() is after
    assert mock_managed_dataset.to_df.call_count == 2
    assert before["record_id"].tolist() == ["r1", "r2"]


def test_managed_delete_failure_preserves_cached_records_and_version(mock_managed_dataset):
    mock_managed_dataset.list_versions.return_value = [SimpleNamespace(version=1)]
    dataset = EvaluationDataset(mock_managed_dataset)
    before = dataset.to_df()
    mock_managed_dataset.delete_records.side_effect = RuntimeError("Deletion failed")
    mock_managed_dataset.list_versions.return_value = [SimpleNamespace(version=2)]

    with pytest.raises(RuntimeError, match="Deletion failed"):
        dataset.delete_records(["r1"])

    assert dataset.has_records()
    assert dataset.to_df() is before
    assert dataset.source.version == 1
    mock_managed_dataset.to_df.assert_called_once()
    mock_managed_dataset.list_versions.assert_called_once()


def test_managed_delete_before_reading_does_not_load_records(mock_managed_dataset):
    dataset = EvaluationDataset(mock_managed_dataset)

    assert dataset.delete_records(["r1"]) is None

    assert not dataset.has_records()
    mock_managed_dataset.to_df.assert_not_called()
    mock_managed_dataset.list_versions.assert_not_called()
