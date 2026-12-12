import hashlib
import json
import logging
from datetime import datetime
from typing import TYPE_CHECKING, Any

from mlflow.data import Dataset
from mlflow.data.pyfunc_dataset_mixin import PyFuncConvertibleDatasetMixin
from mlflow.entities.evaluation_dataset import (
    EvaluationDataset as _EntityEvaluationDataset,
)
from mlflow.genai.datasets.databricks_evaluation_dataset_source import (
    DatabricksEvaluationDatasetSource,
)
from mlflow.genai.datasets.entities import EvaluationDatasetVersion
from mlflow.utils.mlflow_tags import MLFLOW_GENAI_EVALUATE_DATASET_IDENTITY

if TYPE_CHECKING:
    import pandas as pd
    import pyspark.sql

_logger = logging.getLogger(__name__)


def compute_records_sha256(df: "pd.DataFrame") -> str:
    # `compute_pandas_digest` skips dict columns such as `inputs`, so hash every record instead.
    # `json.dumps` keeps full float precision and tells None from NaN, unlike `DataFrame.to_json`,
    # and `sort_keys` makes the hash independent of the column order. `repr` keeps the type of a
    # non-JSON value, so a datetime doesn't hash the same as its string form.
    records = json.dumps(df.to_dict(orient="records"), sort_keys=True, default=repr)
    return hashlib.sha256(records.encode("utf-8")).hexdigest()


def _parse_datetime(value: Any) -> datetime | None:
    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _to_evaluation_dataset_version(value: Any) -> EvaluationDatasetVersion | None:
    if value in (None, ""):
        return None
    if isinstance(value, EvaluationDatasetVersion):
        return value

    if isinstance(value, dict):
        raw_version = value.get("version")
        created_at = value.get("created_at") or value.get("create_time")
        created_by = value.get("created_by")
        operation = value.get("operation")
    else:
        raw_version = getattr(value, "version", value)
        created_at = getattr(value, "created_at", None) or getattr(value, "create_time", None)
        created_by = getattr(value, "created_by", None)
        operation = getattr(value, "operation", None)
    if raw_version in (None, ""):
        return None

    return EvaluationDatasetVersion(
        version=int(raw_version),
        created_at=_parse_datetime(created_at),
        created_by=created_by,
        operation=operation,
    )


class EvaluationDataset(Dataset, PyFuncConvertibleDatasetMixin):
    """
    The public API for evaluation datasets in MLflow's GenAI module.

    This class provides a unified interface for evaluation datasets, supporting both:

    - Standard MLflow evaluation datasets (backed by MLflow's tracking store)
    - Databricks managed datasets (backed by Unity Catalog tables) through the
      databricks-agents library
    """

    def __init__(self, dataset):
        """
        Initialize the wrapper with either a managed dataset or an MLflow dataset.

        Args:
            dataset: Either a Databricks managed dataset (databricks.agents.datasets.Dataset)
                or an MLflow EvaluationDataset entity
                (mlflow.entities.evaluation_dataset.EvaluationDataset).
                The type is determined at runtime.
        """
        if isinstance(dataset, _EntityEvaluationDataset):
            self._databricks_dataset = None
            self._mlflow_dataset = dataset
        else:
            self._databricks_dataset = dataset
            self._mlflow_dataset = None
        self._df = None
        self._latest_version = None
        self._latest_version_resolved = False

    def __eq__(self, other):
        """Check equality with another dataset."""
        if isinstance(other, _EntityEvaluationDataset) and self._mlflow_dataset:
            return self._mlflow_dataset == other
        if isinstance(other, EvaluationDataset):
            if self._mlflow_dataset and other._mlflow_dataset:
                return self._mlflow_dataset == other._mlflow_dataset
            if self._databricks_dataset and other._databricks_dataset:
                return self._databricks_dataset == other._databricks_dataset
        return False

    def __setattr__(self, name, value):
        """Allow setting internal attributes on the wrapped dataset."""
        object.__setattr__(self, name, value)

    def __getattr__(self, name):
        """
        Dynamic attribute delegation for simple pass-through properties.

        This handles attributes that don't require special logic and can be
        directly delegated to the underlying dataset implementation.
        """
        if name.startswith("_") or name == "records":
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

        if self._mlflow_dataset and hasattr(self._mlflow_dataset, name):
            return getattr(self._mlflow_dataset, name)
        elif self._databricks_dataset and hasattr(self._databricks_dataset, name):
            return getattr(self._databricks_dataset, name)

        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    @property
    def digest(self) -> str | None:
        """String digest (hash) of the dataset provided by the caller that uniquely identifies"""
        if self._mlflow_dataset:
            return self._mlflow_dataset.digest
        if self._databricks_dataset.digest is None:
            from mlflow.data.digest_utils import compute_pandas_digest

            return compute_pandas_digest(self.to_df())
        return self._databricks_dataset.digest

    @property
    def name(self) -> str:
        """The name of the dataset."""
        if self._mlflow_dataset:
            return self._mlflow_dataset.name
        return self._databricks_dataset.name if self._databricks_dataset else None

    @property
    def dataset_id(self) -> str:
        """The unique identifier of the dataset."""
        if self._mlflow_dataset:
            return self._mlflow_dataset.dataset_id
        return self._databricks_dataset.dataset_id if self._databricks_dataset else None

    @property
    def version(self) -> int | None:
        """The resolved dataset version number.

        Returns the version number only. Use :meth:`list_versions` to retrieve full
        version metadata (``created_at``, ``created_by``, ``operation``).
        """
        dataset = (
            self._mlflow_dataset if self._mlflow_dataset is not None else self._databricks_dataset
        )
        resolved = _to_evaluation_dataset_version(getattr(dataset, "version", None))
        return resolved.version if resolved else None

    @property
    def source(self):
        """Source information for the dataset."""
        if self._mlflow_dataset:
            return self._mlflow_dataset.source
        return DatabricksEvaluationDatasetSource(
            table_name=self.name,
            dataset_id=self.dataset_id,
            version=self._resolve_version(),
        )

    def _resolve_version(self) -> int | None:
        """Return the pinned version, or the newest version for a latest Databricks handle."""
        if self.version is not None or self._mlflow_dataset is not None:
            return self.version
        if not self._latest_version_resolved:
            self._latest_version_resolved = True
            # The newest version is looked up after the records are read, so a write in between
            # can label this handle with a newer version than the records it read. This is
            # accepted to avoid a backend change.
            try:
                self._latest_version = max((v.version for v in self.list_versions()), default=None)
            except Exception:
                _logger.debug("Failed to resolve the latest dataset version", exc_info=True)
        return self._latest_version

    @property
    def source_type(self) -> str | None:
        """The type of the dataset source."""
        if self._mlflow_dataset:
            return self._mlflow_dataset.source._get_source_type()
        return self._databricks_dataset.source_type

    @property
    def created_time(self) -> int | str | None:
        """The time the dataset was created."""
        if self._mlflow_dataset:
            return self._mlflow_dataset.created_time
        return self._databricks_dataset.create_time

    @property
    def create_time(self) -> int | str | None:
        """Alias for created_time (for backward compatibility with managed datasets)."""
        return self.created_time

    @property
    def tags(self) -> dict[str, Any] | None:
        """The tags for the dataset (MLflow only)."""
        if self._mlflow_dataset:
            return self._mlflow_dataset.tags
        raise NotImplementedError(
            "Tags are not available for Databricks managed datasets. "
            "Tags are managed through Unity Catalog. Use Unity Catalog APIs to manage dataset tags."
        )

    @property
    def experiment_ids(self) -> list[str]:
        """The experiment IDs associated with the dataset (MLflow only)."""
        if self._mlflow_dataset:
            return self._mlflow_dataset.experiment_ids
        return self._databricks_dataset.experiment_ids

    @property
    def schema(self) -> str | None:
        """The schema of the dataset."""
        if self._mlflow_dataset:
            return self._mlflow_dataset.schema
        return self._databricks_dataset.schema if self._databricks_dataset else None

    @property
    def profile(self) -> str | None:
        """The profile of the dataset."""
        if self._mlflow_dataset:
            return self._mlflow_dataset.profile
        return self._databricks_dataset.profile if self._databricks_dataset else None

    def set_profile(self, profile: str) -> "EvaluationDataset":
        """Set the profile of the dataset."""
        if self._mlflow_dataset:
            self._mlflow_dataset._profile = profile
            return self
        dataset = self._databricks_dataset.set_profile(profile)
        return EvaluationDataset(dataset)

    def merge_records(
        self,
        records: "list[dict[str, Any]] | pd.DataFrame | pyspark.sql.DataFrame",
    ) -> "EvaluationDataset":
        """
        Merge records into the dataset.

        .. note::
            When the tracking backend is a remote server, large merges are sent in batches of
            up to 1,000 records, and each batch is committed independently. If a batch fails,
            records from earlier batches remain in the dataset. Retrying the merge is safe
            because records are deduplicated by their inputs.
        """
        if self._mlflow_dataset:
            self._mlflow_dataset.merge_records(records)
            return self

        from mlflow.genai.datasets import _databricks_profile_env

        with _databricks_profile_env():
            dataset = self._databricks_dataset.merge_records(records)
        self._clear_cached_records()
        return EvaluationDataset(dataset)

    def delete_records(self, record_ids: list[str]) -> int:
        """Delete specific records from the dataset."""
        if self._mlflow_dataset:
            return self._mlflow_dataset.delete_records(record_ids)

        from mlflow.genai.datasets import _databricks_profile_env

        with _databricks_profile_env():
            self._databricks_dataset.delete_records(record_ids)
        self._clear_cached_records()

    def _clear_cached_records(self) -> None:
        # A write changes the records and the latest version, so the next `to_df()` must reload.
        self._df = None
        self._latest_version = None
        self._latest_version_resolved = False

    def list_versions(self) -> list[EvaluationDatasetVersion]:
        """List immutable versions for this dataset."""
        if self._mlflow_dataset:
            raise NotImplementedError(
                "Dataset versions are only supported for Databricks datasets."
            )

        from mlflow.genai.datasets import _databricks_profile_env

        with _databricks_profile_env():
            versions = self._databricks_dataset.list_versions()
        return [
            version
            for version in (_to_evaluation_dataset_version(version) for version in versions)
            if version is not None
        ]

    def to_df(self) -> "pd.DataFrame":
        """Convert the dataset to a pandas DataFrame."""
        if self._mlflow_dataset:
            return self._attach_identity(self._mlflow_dataset.to_df())

        if self._df is None:
            from mlflow.genai.datasets import _databricks_profile_env

            with _databricks_profile_env():
                self._df = self._databricks_dataset.to_df()
            # Resolve the latest version again now that the records are read.
            self._latest_version = None
            self._latest_version_resolved = False
            # Attach after `self._df` is set: the digest fallback calls `to_df()`.
            self._attach_identity(self._df)
        return self._df

    def _attach_identity(self, df: "pd.DataFrame") -> "pd.DataFrame":
        try:
            entity = self._to_mlflow_entity()
            df.attrs[MLFLOW_GENAI_EVALUATE_DATASET_IDENTITY] = {
                "name": entity.name,
                "digest": entity.digest,
                "source_type": entity.source_type,
                "source": entity.source,
                "schema": entity.schema,
                "profile": entity.profile,
                "records_sha256": compute_records_sha256(df),
            }
        except Exception:
            _logger.debug("Failed to attach the dataset identity to the DataFrame", exc_info=True)
        return df

    def has_records(self) -> bool:
        """Check if dataset records are loaded without triggering a load."""
        if self._mlflow_dataset:
            return self._mlflow_dataset.has_records()
        return self._df is not None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation."""
        if self._mlflow_dataset:
            return self._mlflow_dataset.to_dict()
        raise NotImplementedError(
            "Serialization to dict is not supported for Databricks managed datasets. "
            "Databricks datasets are persisted in Unity Catalog tables and don't "
            "require serialization."
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvaluationDataset":
        """
        Create instance from dictionary representation.

        Note: This creates an MLflow dataset from serialized data.
        Databricks managed datasets are loaded directly from Unity Catalog, not from dict.
        """
        mlflow_dataset = _EntityEvaluationDataset.from_dict(data)
        return cls(mlflow_dataset)

    def to_proto(self):
        """Convert to protobuf representation."""
        if self._mlflow_dataset:
            return self._mlflow_dataset.to_proto()
        raise NotImplementedError(
            "Protobuf serialization is not supported for Databricks managed datasets. "
            "Databricks datasets are persisted in Unity Catalog tables and don't "
            "require serialization."
        )

    @classmethod
    def from_proto(cls, proto):
        """
        Create instance from protobuf representation.

        Note: This creates an MLflow dataset from serialized protobuf data.
        Databricks managed datasets are loaded directly from Unity Catalog, not from protobuf.
        """
        mlflow_dataset = _EntityEvaluationDataset.from_proto(proto)
        return cls(mlflow_dataset)

    def _to_pyfunc_dataset(self):
        """Support for PyFuncConvertibleDatasetMixin."""
        return self.to_evaluation_dataset()

    def to_evaluation_dataset(self, path=None, feature_names=None):
        """
        Converts the dataset to the legacy EvaluationDataset for model evaluation.
        Required for use with mlflow.evaluate().
        """
        from mlflow.data.evaluation_dataset import (
            EvaluationDataset as LegacyEvaluationDataset,
        )

        return LegacyEvaluationDataset(
            data=self.to_df(),
            path=path,
            feature_names=feature_names,
            name=self.name,
            digest=self.digest,
        )

    def _to_mlflow_entity(self):
        """Convert to MLflow Dataset entity for logging."""
        from mlflow.entities import Dataset as DatasetEntity

        return DatasetEntity(
            name=self.name,
            digest=self.digest,
            source_type=self.source_type,
            source=self.source.to_json(),
            schema=self.schema,
            profile=self.profile,
        )
