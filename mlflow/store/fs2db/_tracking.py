"""
Migrate tracking store entities from FileStore to DB.

FileStore layout:

    <mlruns>/
    ├── <experiment_id>/
    │   ├── meta.yaml                    -> experiments
    │   ├── tags/<key>                   -> experiment_tags
    │   ├── <run_uuid>/
    │   │   ├── meta.yaml                -> runs
    │   │   ├── params/<key>             -> params
    │   │   ├── tags/<key>               -> tags
    │   │   ├── metrics/<key>            -> metrics, latest_metrics
    │   │   └── inputs/<id>/meta.yaml    -> inputs, input_tags
    │   ├── datasets/<id>/meta.yaml      -> datasets
    │   ├── traces/<trace_id>/
    │   │   ├── trace_info.yaml          -> trace_info
    │   │   ├── tags/<key>               -> trace_tags
    │   │   ├── request_metadata/<key>   -> trace_request_metadata
    │   │   └── assessments/<id>.yaml    -> assessments
    │   └── models/<model_id>/
    │       ├── meta.yaml                -> logged_models
    │       ├── params/<key>             -> logged_model_params
    │       ├── tags/<key>               -> logged_model_tags
    │       └── metrics/<key>            -> logged_model_metrics
    └── .trash/
        └── <experiment_id>/...          (same structure, deleted experiments)
"""

import json
import logging
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from mlflow.entities import Metric, RunStatus
from mlflow.entities.assessment import ExpectationValue, FeedbackValue, IssueReferenceValue
from mlflow.entities.logged_model_status import LoggedModelStatus
from mlflow.exceptions import MlflowException
from mlflow.store.fs2db._utils import (
    MigrationStats,
    for_each_experiment,
    list_files,
    list_subdirs,
    read_metric_lines,
    read_tag_files,
    safe_read_yaml,
)
from mlflow.store.tracking.dbmodels.models import (
    SqlAssessments,
    SqlDataset,
    SqlExperiment,
    SqlExperimentTag,
    SqlInput,
    SqlInputTag,
    SqlLatestMetric,
    SqlLoggedModel,
    SqlLoggedModelMetric,
    SqlLoggedModelParam,
    SqlLoggedModelTag,
    SqlMetric,
    SqlParam,
    SqlRun,
    SqlTag,
    SqlTraceInfo,
    SqlTraceMetadata,
    SqlTraceTag,
)
from mlflow.store.tracking.file_store import FileStore
from mlflow.store.tracking.utils.trace_analytics import (
    PROMOTED_TRACE_METADATA_KEYS,
    analytics_columns_from_metadata,
    assessment_aggregate,
)
from mlflow.tracing.constant import (
    MAX_CHARS_IN_TRACE_INFO_METADATA,
    MAX_CHARS_IN_TRACE_INFO_TAGS_VALUE,
    AssessmentMetadataKey,
    TraceMetadataKey,
    TraceTagKey,
)
from mlflow.utils.proto_json_utils import proto_timestamp_to_milliseconds

_logger = logging.getLogger(__name__)


def migrate_experiments(session: Session, mlruns: Path, stats: MigrationStats) -> None:
    for exp_dir, exp_id in for_each_experiment(mlruns):
        _migrate_one_experiment(session, exp_dir, exp_id, stats)


def _migrate_one_experiment(
    session: Session, exp_dir: Path, exp_id: str, stats: MigrationStats
) -> None:
    meta = safe_read_yaml(exp_dir, FileStore.META_DATA_FILE_NAME)
    if meta is None:
        return

    db_exp_id = int(exp_id)

    session.add(
        SqlExperiment(
            experiment_id=db_exp_id,
            name=meta.get("name", f"experiment_{exp_id}"),
            artifact_location=meta.get("artifact_location"),
            lifecycle_stage=meta.get("lifecycle_stage", "active"),
            creation_time=meta.get("creation_time"),
            last_update_time=meta.get("last_update_time"),
        )
    )
    stats.experiments += 1

    for key, value in read_tag_files(exp_dir / FileStore.TAGS_FOLDER_NAME).items():
        session.add(
            SqlExperimentTag(
                key=key,
                value=value,
                experiment_id=db_exp_id,
            )
        )
        stats.experiment_tags += 1


RESERVED_FOLDERS = {
    FileStore.TAGS_FOLDER_NAME,
    FileStore.DATASETS_FOLDER_NAME,
    FileStore.TRACES_FOLDER_NAME,
    FileStore.MODELS_FOLDER_NAME,
    FileStore.TRASH_FOLDER_NAME,
}


def migrate_runs(session: Session, mlruns: Path, stats: MigrationStats) -> None:
    for exp_dir, exp_id in for_each_experiment(mlruns):
        _migrate_runs_in_dir(session, exp_dir, int(exp_id), stats)


def _migrate_runs_in_dir(
    session: Session,
    exp_dir: Path,
    exp_id: int,
    stats: MigrationStats,
    *,
    batch_size: int = 1000,
) -> None:
    count = 0
    for name in list_subdirs(exp_dir):
        if name in RESERVED_FOLDERS:
            continue
        run_dir = exp_dir / name
        if not (run_dir / FileStore.META_DATA_FILE_NAME).is_file():
            continue
        _migrate_one_run(session, run_dir, exp_id, stats)
        count += 1
        if count % batch_size == 0:
            session.flush()
            session.expunge_all()


def _migrate_one_run(session: Session, run_dir: Path, exp_id: int, stats: MigrationStats) -> None:
    meta = safe_read_yaml(run_dir, FileStore.META_DATA_FILE_NAME)
    if meta is None:
        return

    run_uuid = meta.get("run_uuid") or meta.get("run_id")
    if not run_uuid:
        _logger.warning("Skipping run in %s: missing run_uuid/run_id", run_dir)
        return

    status_raw = meta.get("status", RunStatus.RUNNING)
    status = RunStatus.to_string(status_raw) if isinstance(status_raw, int) else str(status_raw)

    session.add(
        SqlRun(
            run_uuid=run_uuid,
            name=meta.get("run_name") or meta.get("name"),
            source_type=(
                meta.get("source_type", "LOCAL")
                if isinstance(meta.get("source_type"), str)
                else "LOCAL"
            ),
            source_name=meta.get("source_name", ""),
            entry_point_name=meta.get("entry_point_name", ""),
            user_id=meta.get("user_id"),
            status=status,
            start_time=meta.get("start_time"),
            end_time=meta.get("end_time"),
            deleted_time=meta.get("deleted_time"),
            source_version=meta.get("source_version", ""),
            lifecycle_stage=meta.get("lifecycle_stage", "active"),
            artifact_uri=meta.get("artifact_uri"),
            experiment_id=exp_id,
        )
    )
    stats.runs += 1

    # Params
    for key, value in read_tag_files(run_dir / FileStore.PARAMS_FOLDER_NAME).items():
        session.add(
            SqlParam(
                key=key,
                value=value,
                run_uuid=run_uuid,
            )
        )
        stats.params += 1

    # Tags
    for key, value in read_tag_files(run_dir / FileStore.TAGS_FOLDER_NAME).items():
        session.add(
            SqlTag(
                key=key,
                value=value,
                run_uuid=run_uuid,
            )
        )
        stats.tags += 1

    # Metrics + LatestMetrics
    _migrate_run_metrics(session, run_dir / FileStore.METRICS_FOLDER_NAME, run_uuid, stats)


def _sanitize_metric_value(val: float) -> tuple[bool, float]:
    is_nan = math.isnan(val)
    if is_nan:
        return True, 0.0
    if math.isinf(val):
        return False, 1.7976931348623157e308 if val > 0 else -1.7976931348623157e308
    return False, val


def _parse_metric_line(metric_line: str) -> tuple[int, float, int]:
    match metric_line.strip().split(" "):
        case [ts, val]:
            return int(ts), float(val), 0
        case [ts, val, step, *_]:
            return int(ts), float(val), int(step)
        case _:
            raise ValueError(f"Malformed metric line: {metric_line!r}")


def _migrate_run_metrics(
    session: Session,
    metrics_dir: Path,
    run_uuid: str,
    stats: MigrationStats,
    *,
    batch_size: int = 5000,
) -> None:
    all_metrics = read_metric_lines(metrics_dir)
    count = 0

    for key, lines in all_metrics.items():
        # Track the "latest" metric for this key: max by (step, timestamp, value)
        latest: tuple[int, int, float] | None = None  # (step, timestamp, value)
        latest_is_nan = False
        # FileStore appends a duplicate line when `log_model` re-logs the run's metrics
        seen: set[tuple[int, int, bool, float]] = set()

        for line in lines:
            ts, raw_val, step = _parse_metric_line(line)
            is_nan, db_val = _sanitize_metric_value(raw_val)
            metric_id = (ts, step, is_nan, db_val)
            if metric_id in seen:
                continue
            seen.add(metric_id)

            session.add(
                SqlMetric(
                    key=key,
                    value=db_val,
                    timestamp=ts,
                    step=step,
                    is_nan=is_nan,
                    run_uuid=run_uuid,
                )
            )
            stats.metrics += 1
            count += 1
            if count % batch_size == 0:
                session.flush()
                session.expunge_all()

            # For latest_metrics: NaN comparison uses 0 as proxy value
            cmp_val = 0.0 if is_nan else db_val
            cmp_tuple = (step, ts, cmp_val)
            if latest is None or cmp_tuple > latest:
                latest = cmp_tuple
                latest_is_nan = is_nan

        if latest is not None:
            l_step, l_ts, l_val = latest
            session.add(
                SqlLatestMetric(
                    key=key,
                    value=0.0 if latest_is_nan else l_val,
                    timestamp=l_ts,
                    step=l_step,
                    is_nan=latest_is_nan,
                    run_uuid=run_uuid,
                )
            )
            stats.latest_metrics += 1


def migrate_datasets(session: Session, mlruns: Path, stats: MigrationStats) -> None:
    for exp_dir, exp_id in for_each_experiment(mlruns):
        _migrate_datasets_for_experiment(session, exp_dir, int(exp_id), stats)


def _migrate_datasets_for_experiment(
    session: Session, exp_dir: Path, exp_id: int, stats: MigrationStats
) -> None:
    # This directory exists only if a dataset input was logged. Don't return early when it's
    # missing, since runs can still have model inputs.
    datasets_dir = exp_dir / FileStore.DATASETS_FOLDER_NAME
    dataset_uuid_map: dict[str, str] = {}  # dataset_dir_name -> dataset_uuid

    for ds_dir_name in list_subdirs(datasets_dir):
        meta = safe_read_yaml(datasets_dir / ds_dir_name, FileStore.META_DATA_FILE_NAME)
        if meta is None:
            continue

        ds_uuid = meta.get("dataset_uuid") or str(uuid.uuid4())
        dataset_uuid_map[ds_dir_name] = ds_uuid

        session.add(
            SqlDataset(
                dataset_uuid=ds_uuid,
                experiment_id=exp_id,
                name=meta.get("name", ""),
                digest=meta.get("digest", ""),
                dataset_source_type=meta.get("source_type", ""),
                dataset_source=meta.get("source", ""),
                dataset_schema=meta.get("schema"),
                dataset_profile=meta.get("profile"),
            )
        )
        stats.datasets += 1

    # Scan runs in this experiment for inputs (run dirs are named by run UUID)
    for run_uuid in list_subdirs(exp_dir):
        if run_uuid in RESERVED_FOLDERS:
            continue
        inputs_dir = exp_dir / run_uuid / FileStore.INPUTS_FOLDER_NAME
        if not inputs_dir.is_dir():
            continue

        for input_dir_name in list_subdirs(inputs_dir):
            input_meta = safe_read_yaml(inputs_dir / input_dir_name, FileStore.META_DATA_FILE_NAME)
            if input_meta is None:
                continue

            source_type = input_meta.get("source_type", "DATASET")
            source_id = input_meta.get("source_id", "")

            if source_type == "DATASET":
                ds_uuid = dataset_uuid_map.get(source_id)
                if ds_uuid is None:
                    continue
                # FileStore doesn't persist input UUIDs; generate for the DB
                input_uuid = str(uuid.uuid4())
                session.add(
                    SqlInput(
                        input_uuid=input_uuid,
                        source_type="DATASET",
                        source_id=ds_uuid,
                        destination_type="RUN",
                        destination_id=run_uuid,
                    )
                )
            elif source_type == "MODEL":
                # FileStore: source_type=MODEL, source_id=model_id, destination_type=RUN
                # DB store:  source_type=RUN_INPUT, source_id=run_id, destination_type=MODEL_INPUT
                input_uuid = str(uuid.uuid4())
                session.add(
                    SqlInput(
                        input_uuid=input_uuid,
                        source_type="RUN_INPUT",
                        source_id=run_uuid,
                        destination_type="MODEL_INPUT",
                        destination_id=source_id,
                    )
                )
            else:
                continue
            stats.inputs += 1

            input_tags = input_meta.get("tags", {})
            for tag_name, tag_value in input_tags.items():
                session.add(
                    SqlInputTag(
                        input_uuid=input_uuid,
                        name=tag_name,
                        value=str(tag_value),
                    )
                )
                stats.input_tags += 1


def _migrate_outputs_for_experiment(session: Session, exp_dir: Path, stats: MigrationStats) -> None:
    for run_uuid in list_subdirs(exp_dir):
        if run_uuid in RESERVED_FOLDERS:
            continue
        outputs_dir = exp_dir / run_uuid / FileStore.OUTPUTS_FOLDER_NAME
        if not outputs_dir.is_dir():
            continue

        for model_id in list_subdirs(outputs_dir):
            meta = safe_read_yaml(outputs_dir / model_id, FileStore.META_DATA_FILE_NAME)
            if meta is None:
                continue

            # FileStore doesn't persist input UUIDs; generate for the DB
            session.add(
                SqlInput(
                    input_uuid=str(uuid.uuid4()),
                    source_type="RUN_OUTPUT",
                    source_id=run_uuid,
                    destination_type="MODEL_OUTPUT",
                    destination_id=model_id,
                    step=meta.get("step", 0),
                )
            )
            stats.outputs += 1


def migrate_traces(session: Session, mlruns: Path, stats: MigrationStats) -> None:
    for exp_dir, exp_id in for_each_experiment(mlruns):
        _migrate_traces_for_experiment(session, exp_dir, int(exp_id), stats)


def _parse_timestamp_ms(request_time: str) -> int:
    try:
        dt = datetime.fromisoformat(request_time.replace("Z", "+00:00"))
        return int(dt.replace(tzinfo=dt.tzinfo or timezone.utc).timestamp() * 1000)
    except Exception:
        return 0


def _get_trace_timestamp_ms(meta: dict[str, Any]) -> int:
    if (timestamp_ms := meta.get("timestamp_ms")) is not None:
        return timestamp_ms
    request_time = meta.get("request_time")
    if isinstance(request_time, int):
        return request_time
    return _parse_timestamp_ms(request_time) if isinstance(request_time, str) else 0


def _migrate_traces_for_experiment(
    session: Session,
    exp_dir: Path,
    exp_id: int,
    stats: MigrationStats,
    *,
    batch_size: int = 1000,
) -> None:
    traces_dir = exp_dir / FileStore.TRACES_FOLDER_NAME
    if not traces_dir.is_dir():
        return

    count = 0
    for trace_dir_name in list_subdirs(traces_dir):
        trace_dir = traces_dir / trace_dir_name
        if not (trace_dir / FileStore.TRACE_INFO_FILE_NAME).is_file():
            continue

        meta = safe_read_yaml(trace_dir, FileStore.TRACE_INFO_FILE_NAME)
        if meta is None:
            continue

        # V2 uses request_id, V3 uses trace_id
        trace_id = meta.get("trace_id") or meta.get("request_id") or trace_dir_name

        # V2 uses timestamp_ms, V3 uses request_time (proto timestamp string)
        timestamp_ms = _get_trace_timestamp_ms(meta)

        # V2 uses execution_time_ms, V3 uses execution_duration_ms
        execution_time_ms = meta.get("execution_time_ms") or meta.get("execution_duration_ms")

        # Status: V2 has status as string like "OK", V3 has state
        status = meta.get("status") or meta.get("state", "OK")

        tags = read_tag_files(trace_dir / FileStore.TRACE_TAGS_FOLDER_NAME)
        trace_name = tags.pop(TraceTagKey.TRACE_NAME, None)
        if trace_name is not None:
            trace_name = trace_name[:MAX_CHARS_IN_TRACE_INFO_TAGS_VALUE]
        request_metadata = read_tag_files(trace_dir / FileStore.TRACE_TRACE_METADATA_FOLDER_NAME)
        if TraceMetadataKey.TRACE_SESSION in request_metadata:
            request_metadata[TraceMetadataKey.TRACE_SESSION] = request_metadata[
                TraceMetadataKey.TRACE_SESSION
            ][:MAX_CHARS_IN_TRACE_INFO_METADATA]
        analytics_columns = analytics_columns_from_metadata(request_metadata)
        for key in PROMOTED_TRACE_METADATA_KEYS:
            request_metadata.pop(key, None)

        session.add(
            SqlTraceInfo(
                request_id=trace_id,
                experiment_id=exp_id,
                timestamp_ms=timestamp_ms,
                execution_time_ms=execution_time_ms,
                status=status,
                client_request_id=meta.get("client_request_id"),
                request_preview=meta.get("request_preview"),
                response_preview=meta.get("response_preview"),
                trace_name=trace_name,
                **analytics_columns,
            )
        )
        stats.traces += 1

        # Trace tags
        for key, value in tags.items():
            session.add(
                SqlTraceTag(
                    key=key,
                    value=value,
                    request_id=trace_id,
                )
            )
            stats.trace_tags += 1

        # Trace request metadata
        for key, value in request_metadata.items():
            session.add(
                SqlTraceMetadata(
                    key=key,
                    value=value,
                    request_id=trace_id,
                )
            )
            stats.trace_metadata += 1

        count += 1
        if count % batch_size == 0:
            session.flush()
            session.expunge_all()


def migrate_assessments(session: Session, mlruns: Path, stats: MigrationStats) -> None:
    for exp_dir, exp_id in for_each_experiment(mlruns):
        _migrate_assessments_for_experiment(session, exp_dir, int(exp_id), stats)


def _migrate_assessments_for_experiment(
    session: Session, exp_dir: Path, exp_id: int, stats: MigrationStats
) -> None:
    traces_dir = exp_dir / FileStore.TRACES_FOLDER_NAME
    if not traces_dir.is_dir():
        return

    for trace_dir_name in list_subdirs(traces_dir):
        trace_dir = traces_dir / trace_dir_name
        assessments_dir = trace_dir / FileStore.ASSESSMENTS_FOLDER_NAME
        if not assessments_dir.is_dir():
            continue

        trace_meta = safe_read_yaml(trace_dir, FileStore.TRACE_INFO_FILE_NAME)
        if trace_meta is None:
            continue
        trace_id = trace_meta.get("trace_id") or trace_meta.get("request_id") or trace_dir_name
        trace_timestamp_ms = _get_trace_timestamp_ms(trace_meta)

        for filename in list_files(assessments_dir):
            if not filename.endswith(".yaml"):
                continue
            assessment_id = filename[:-5]  # strip .yaml
            meta = safe_read_yaml(assessments_dir, filename)
            if meta is None:
                continue

            _migrate_one_assessment(
                session,
                meta,
                trace_id,
                assessment_id,
                exp_id,
                trace_timestamp_ms,
                stats,
            )


def _parse_assessment_timestamp_ms(
    meta: dict[str, Any], key: str, assessment_id: str, default: int
) -> int:
    if not meta.get(key):
        return default
    try:
        return proto_timestamp_to_milliseconds(meta[key])
    except ValueError as e:
        _logger.warning(
            "Invalid %s %r for assessment %s, using %d: %s",
            key,
            meta[key],
            assessment_id,
            default,
            e,
        )
        return default


def _migrate_one_assessment(
    session: Session,
    meta: dict[str, Any],
    trace_id: str,
    assessment_id: str,
    experiment_id: int,
    trace_timestamp_ms: int,
    stats: MigrationStats,
) -> None:
    feedback_data = meta.get("feedback")
    expectation_data = meta.get("expectation")
    issue_data = meta.get("issue")

    if feedback_data is not None:
        assessment_type = "feedback"
        # `serialized_value` holds an int that `value` holds as a float
        value = FeedbackValue.from_dictionary({
            "value": feedback_data.get("value"),
            "serialized_value": feedback_data.get("serialized_value"),
        }).value
        value_json = json.dumps(value)
        error_data = feedback_data.get("error")
        error_json = json.dumps(error_data) if error_data else None
    elif expectation_data is not None:
        assessment_type = "expectation"
        try:
            value = ExpectationValue.from_dictionary(expectation_data).value
        except (MlflowException, KeyError, TypeError, ValueError) as e:
            _logger.warning("Skipping malformed expectation %s: %s", assessment_id, e)
            return
        value_json = json.dumps(value)
        error_json = None
    elif issue_data is not None:
        assessment_type = "issue"
        try:
            value = IssueReferenceValue.from_dictionary(issue_data).to_dictionary()
        except (KeyError, TypeError) as e:
            _logger.warning("Skipping malformed issue reference %s: %s", assessment_id, e)
            return
        value_json = json.dumps(value)
        error_json = None
    else:
        return

    source = meta.get("source", {})
    source_type = source.get("source_type", "CODE")
    source_id = source.get("source_id")

    create_time = _parse_assessment_timestamp_ms(meta, "create_time", assessment_id, 0)
    last_update_time = _parse_assessment_timestamp_ms(
        meta, "last_update_time", assessment_id, create_time
    )

    assessment_metadata = meta.get("metadata")
    metadata_json = json.dumps(assessment_metadata) if assessment_metadata else None
    # `Assessment` derives `run_id` from the metadata and never serializes it as a top-level field
    run_id = meta.get("run_id") or (assessment_metadata or {}).get(
        AssessmentMetadataKey.SOURCE_RUN_ID
    )
    aggregate_value, is_numeric_value = assessment_aggregate(value)

    session.add(
        SqlAssessments(
            assessment_id=meta.get("assessment_id") or assessment_id,
            trace_id=trace_id,
            experiment_id=experiment_id,
            trace_timestamp_ms=trace_timestamp_ms,
            name=meta.get("assessment_name", meta.get("name", "")),
            assessment_type=assessment_type,
            value=value_json,
            error=error_json,
            created_timestamp=create_time,
            last_updated_timestamp=last_update_time,
            source_type=source_type,
            source_id=source_id,
            run_id=run_id,
            span_id=meta.get("span_id"),
            rationale=meta.get("rationale"),
            overrides=meta.get("overrides"),
            valid=meta.get("valid", True),
            assessment_metadata=metadata_json,
            aggregate_value=aggregate_value,
            is_numeric_value=is_numeric_value,
        )
    )
    stats.assessments += 1


def migrate_logged_models(session: Session, mlruns: Path, stats: MigrationStats) -> None:
    for exp_dir, exp_id in for_each_experiment(mlruns):
        _migrate_logged_models_for_experiment(session, exp_dir, int(exp_id), stats)


def _migrate_logged_models_for_experiment(
    session: Session, exp_dir: Path, exp_id: int, stats: MigrationStats
) -> None:
    models_dir = exp_dir / FileStore.MODELS_FOLDER_NAME
    if not models_dir.is_dir():
        return

    for model_dir_name in list_subdirs(models_dir):
        model_dir = models_dir / model_dir_name
        meta = safe_read_yaml(model_dir, FileStore.META_DATA_FILE_NAME)
        if meta is None:
            continue

        model_id = meta.get("model_id", model_dir_name)

        # Status may be stored as an integer enum or string
        status_raw = meta.get("status", 1)  # 1 = PENDING typically
        if isinstance(status_raw, str):
            try:
                status_raw = LoggedModelStatus[status_raw].value
            except (KeyError, AttributeError):
                status_raw = 1
        status = int(status_raw)

        session.add(
            SqlLoggedModel(
                model_id=model_id,
                experiment_id=exp_id,
                name=meta.get("name", ""),
                artifact_location=meta.get("artifact_location", ""),
                creation_timestamp_ms=meta.get("creation_timestamp", 0),
                last_updated_timestamp_ms=meta.get("last_updated_timestamp", 0),
                status=status,
                lifecycle_stage=meta.get("lifecycle_stage", "active"),
                model_type=meta.get("model_type"),
                source_run_id=meta.get("source_run_id"),
                status_message=meta.get("status_message"),
            )
        )
        stats.logged_models += 1

        # Logged model params
        for key, value in read_tag_files(model_dir / FileStore.PARAMS_FOLDER_NAME).items():
            session.add(
                SqlLoggedModelParam(
                    model_id=model_id,
                    experiment_id=exp_id,
                    param_key=key,
                    param_value=value,
                )
            )
            stats.logged_model_params += 1

        # Logged model tags
        for key, value in read_tag_files(model_dir / FileStore.TAGS_FOLDER_NAME).items():
            session.add(
                SqlLoggedModelTag(
                    model_id=model_id,
                    experiment_id=exp_id,
                    tag_key=key,
                    tag_value=value,
                )
            )
            stats.logged_model_tags += 1

        # Logged model metrics
        _migrate_logged_model_metrics(
            session, model_dir / FileStore.METRICS_FOLDER_NAME, model_id, exp_id, stats
        )


def _migrate_logged_model_metrics(
    session: Session, metrics_dir: Path, model_id: str, exp_id: int, stats: MigrationStats
) -> None:
    all_metrics = read_metric_lines(metrics_dir)
    run_exp_ids: dict[str, int] = {}

    for key, lines in all_metrics.items():
        # The primary key excludes the value and dataset, so FileStore can have several records for
        # one row. Keep the largest value, which is what FileStore returns on read.
        metrics: dict[tuple[int, int, str], Metric] = {}
        has_dataset_conflict = False
        for line in lines:
            # Format: timestamp value step run_id [dataset_name dataset_digest]
            match line.strip().split(" "):
                case [ts, val, step, run_id]:
                    dataset_name = None
                    dataset_digest = None
                case [ts, val, step, run_id, dataset_name, dataset_digest]:
                    pass
                case _:
                    _logger.warning(
                        "Skipping malformed logged model metric line in %s: %s", key, line
                    )
                    continue

            metric = Metric(
                key=key,
                value=float(val),
                timestamp=int(ts),
                step=int(step),
                dataset_name=dataset_name,
                dataset_digest=dataset_digest,
                run_id=run_id,
            )
            row_key = (metric.timestamp, metric.step, metric.run_id)
            existing = metrics.setdefault(row_key, metric)
            if (metric.dataset_name, metric.dataset_digest) != (
                existing.dataset_name,
                existing.dataset_digest,
            ):
                has_dataset_conflict = True
            if metric.value > existing.value:
                metrics[row_key] = metric

        if has_dataset_conflict:
            _logger.warning(
                "Metric '%s' of logged model '%s' has records for different datasets with the "
                "same run, timestamp, and step. The database can store only one of them, so only "
                "the record with the largest value was migrated.",
                key,
                model_id,
            )

        for metric in metrics.values():
            # Like `SqlAlchemyStore`, store the experiment of the run that logged the metric, which
            # can differ from the model's. Fall back to the model's if the run wasn't migrated.
            if metric.run_id not in run_exp_ids:
                run_exp_id = (
                    session.query(SqlRun.experiment_id).filter_by(run_uuid=metric.run_id).scalar()
                )
                run_exp_ids[metric.run_id] = exp_id if run_exp_id is None else run_exp_id

            session.add(
                SqlLoggedModelMetric(
                    model_id=model_id,
                    metric_name=key,
                    metric_timestamp_ms=metric.timestamp,
                    metric_step=metric.step,
                    metric_value=None if math.isnan(metric.value) else metric.value,
                    experiment_id=run_exp_ids[metric.run_id],
                    run_id=metric.run_id,
                    dataset_uuid=None,
                    dataset_name=metric.dataset_name,
                    dataset_digest=metric.dataset_digest,
                )
            )
            stats.logged_model_metrics += 1
