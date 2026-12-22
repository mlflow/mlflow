"""
File containing all of the run tags in the mlflow. namespace.

See the System Tags section in the MLflow Tracking documentation for information on the
meaning of these tags.
"""

from enum import StrEnum

MLFLOW_EXPERIMENT_SOURCE_ID = "mlflow.experiment.sourceId"
MLFLOW_EXPERIMENT_SOURCE_TYPE = "mlflow.experiment.sourceType"
MLFLOW_EXPERIMENT_IS_GATEWAY = "mlflow.experiment.isGateway"
MLFLOW_EXPERIMENT_KIND = "mlflow.experimentKind"


# Values of the `MLFLOW_EXPERIMENT_KIND` tag. Mirrors `ExperimentKind` in
# mlflow/server/js/src/experiment-tracking/constants.ts.
class ExperimentKind(StrEnum):
    GENAI_DEVELOPMENT = "genai_development"
    CUSTOM_MODEL_DEVELOPMENT = "custom_model_development"
    GENAI_DEVELOPMENT_INFERRED = "genai_development_inferred"
    CUSTOM_MODEL_DEVELOPMENT_INFERRED = "custom_model_development_inferred"
    NO_INFERRED_TYPE = "no_inferred_type"
    FINETUNING = "finetuning"
    FORECASTING = "forecasting"
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    AUTOML = "automl"
    EMPTY = ""


MLFLOW_RUN_NAME = "mlflow.runName"
MLFLOW_RUN_NOTE = "mlflow.note.content"
MLFLOW_PARENT_RUN_ID = "mlflow.parentRunId"
MLFLOW_ARTIFACT_LOCATION = "mlflow.artifactLocation"
MLFLOW_USER = "mlflow.user"
MLFLOW_SOURCE_TYPE = "mlflow.source.type"
MLFLOW_SOURCE_NAME = "mlflow.source.name"
MLFLOW_GIT_COMMIT = "mlflow.source.git.commit"
MLFLOW_GIT_BRANCH = "mlflow.source.git.branch"
MLFLOW_GIT_DIRTY = "mlflow.source.git.dirty"
MLFLOW_GIT_REPO_URL = "mlflow.source.git.repoURL"
MLFLOW_GIT_DIFF = "mlflow.source.git.diff"
MLFLOW_LOGGED_MODELS = "mlflow.log-model.history"
MLFLOW_MODEL_IS_EXTERNAL = "mlflow.model.isExternal"
MLFLOW_MODEL_VERSIONS = "mlflow.modelVersions"
MLFLOW_PROJECT_ENV = "mlflow.project.env"
MLFLOW_PROJECT_ENTRY_POINT = "mlflow.project.entryPoint"
MLFLOW_DOCKER_IMAGE_URI = "mlflow.docker.image.uri"
MLFLOW_DOCKER_IMAGE_ID = "mlflow.docker.image.id"
# Indicates that an MLflow run was created by an autologging integration
MLFLOW_AUTOLOGGING = "mlflow.autologging"
# Indicates the artifacts type and path that are logged
MLFLOW_LOGGED_ARTIFACTS = "mlflow.loggedArtifacts"
MLFLOW_LOGGED_IMAGES = "mlflow.loggedImages"
MLFLOW_RUN_SOURCE_TYPE = "mlflow.runSourceType"

# Enum tag for classifying run types (e.g. "genai_evaluate", "issue_detection")
MLFLOW_RUN_TYPE = "mlflow.runType"
MLFLOW_RUN_TYPE_GENAI_EVALUATE = "genai_evaluate"
MLFLOW_RUN_TYPE_ISSUE_DETECTION = "issue_detection"
MLFLOW_RUN_TYPE_TEST = "test"

# The ID of the job that is running issue detection
MLFLOW_ISSUE_DETECTION_JOB_ID = "mlflow.issueDetection.jobId"

# A hash of the caller and the idempotency token a DetectIssues request started the run with, so a
# retry with the same token finds the run without the server storing the token
MLFLOW_ISSUE_DETECTION_IDEMPOTENCY_KEY = "mlflow.issueDetection.idempotencyKey"

# An experiment's recurring issue-detection schedule: its cadence, timezone and paused flag
MLFLOW_ISSUE_DETECTION_SCHEDULE = "mlflow.issueDetection.schedule"

# The equality clauses narrowing which traces a scheduled issue-detection run analyzes
MLFLOW_ISSUE_DETECTION_SCHEDULE_TRACE_FILTER = "mlflow.issueDetection.scheduleTraceFilter"

# What the server has dispatched for a schedule so far. Written only by the server, so an owner
# editing the schedule and the server stamping an occurrence never overwrite each other. A server
# with authentication refuses it from a client, since it decides when the next run fires.
MLFLOW_ISSUE_DETECTION_SCHEDULE_STATE = "mlflow.issueDetection.scheduleState"

# The user a schedule's runs call its AI Gateway endpoint as. Written only by an auth-enabled
# server, when the schedule is saved, and refused when a client tries to write it.
MLFLOW_ISSUE_DETECTION_SCHEDULE_OWNER = "mlflow.issueDetection.scheduleOwner"

# Watermark of the traces scheduled issue detection has covered. Manual runs never touch it.
MLFLOW_ISSUE_DETECTION_CHECKPOINT = "mlflow.issueDetection.checkpoint"

# The experiment's saved detection priorities: free-text instructions and category selection
MLFLOW_ISSUE_DETECTION_PRIORITIES = "mlflow.issueDetection.priorities"

# How a detection run was started: "schedule" for a scheduled run, absent for a manual one
MLFLOW_ISSUE_DETECTION_TRIGGER = "mlflow.issueDetection.trigger"
MLFLOW_ISSUE_DETECTION_TRIGGER_SCHEDULE = "schedule"

# The trace window a scheduled occurrence covered, as epoch-ms bounds. Recorded on the run because
# the checkpoint tag keeps only the latest watermark, so a past occurrence's window cannot be
# derived from it afterwards. Absent on a manual run, which analyzes a chosen set of traces rather
# than a window.
MLFLOW_ISSUE_DETECTION_WINDOW_START = "mlflow.issueDetection.windowStart"
MLFLOW_ISSUE_DETECTION_WINDOW_END = "mlflow.issueDetection.windowEnd"

# Why a detection run failed, as "<ExceptionType>: <message>". The exception itself reaches only
# the server log, which an experiment's owner has no way to read, so a failed occurrence would
# otherwise say nothing about what went wrong.
MLFLOW_ISSUE_DETECTION_ERROR = "mlflow.issueDetection.error"

# The ID of the job that is running the UI-triggered mlflow.genai.evaluate flow
MLFLOW_GENAI_EVALUATE_JOB_ID = "mlflow.genaiEvaluate.jobId"

# JSON-encoded quality criteria passed to mlflow.genai.evaluate
MLFLOW_GENAI_EVALUATE_QUALITY_CRITERIA = "mlflow.genaiEvaluate.qualityCriteria"
# Lineage of a mlflow.genai.evaluate run. These tag formats are experimental and may change.
# A different digest means the definition changed, but the same digest doesn't guarantee the same
# behavior: the code and state that a definition calls aren't hashed.
# JSON object {"digest": "sha256:<hex>", "hashed": <int>, "total": <int>} over the scorer
# definitions. The digest is omitted when no scorer definition can be hashed.
MLFLOW_GENAI_EVALUATE_SCORERS_DIGEST = "mlflow.genaiEvaluate.scorersDigest"
# "<module>.<qualname>" of the evaluated predict function.
MLFLOW_GENAI_EVALUATE_AGENT_FUNCTION = "mlflow.genaiEvaluate.agent.function"
# The URI given to `mlflow.genai.to_predict_fn`, e.g. "endpoints:/my-agent".
MLFLOW_GENAI_EVALUATE_AGENT_URI = "mlflow.genaiEvaluate.agent.uri"
# "sha256:<hex>" of the source code of the evaluated predict function itself.
MLFLOW_GENAI_EVALUATE_AGENT_DIGEST = "mlflow.genaiEvaluate.agent.digest"
# `DataFrame.attrs` key (not a run tag) under which `EvaluationDataset.to_df()` records the dataset
# identity, so that `mlflow.genai.evaluate(data=dataset.to_df())` can log the dataset.
MLFLOW_GENAI_EVALUATE_DATASET_IDENTITY = "mlflow.genaiEvaluate.datasetIdentity"

MLFLOW_DATABRICKS_NOTEBOOK_ID = "mlflow.databricks.notebookID"
MLFLOW_DATABRICKS_NOTEBOOK_PATH = "mlflow.databricks.notebookPath"
MLFLOW_DATABRICKS_WEBAPP_URL = "mlflow.databricks.webappURL"
MLFLOW_DATABRICKS_RUN_URL = "mlflow.databricks.runURL"
MLFLOW_DATABRICKS_CLUSTER_ID = "mlflow.databricks.cluster.id"
MLFLOW_DATABRICKS_WORKSPACE_URL = "mlflow.databricks.workspaceURL"
MLFLOW_DATABRICKS_WORKSPACE_ID = "mlflow.databricks.workspaceID"
# The unique ID of a command execution in a Databricks notebook
MLFLOW_DATABRICKS_NOTEBOOK_COMMAND_ID = "mlflow.databricks.notebook.commandID"
# The SHELL_JOB_ID and SHELL_JOB_RUN_ID tags are used for tracking the
# Databricks Job ID and Databricks Job Run ID associated with an MLflow Project run
MLFLOW_DATABRICKS_SHELL_JOB_ID = "mlflow.databricks.shellJobID"
MLFLOW_DATABRICKS_SHELL_JOB_RUN_ID = "mlflow.databricks.shellJobRunID"
# The JOB_ID, JOB_RUN_ID, and JOB_TYPE tags are used for automatically recording Job information
# when MLflow Tracking APIs are used within a Databricks Job
MLFLOW_DATABRICKS_JOB_ID = "mlflow.databricks.jobID"
MLFLOW_DATABRICKS_JOB_RUN_ID = "mlflow.databricks.jobRunID"
# Here MLFLOW_DATABRICKS_JOB_TYPE means the job task type and MLFLOW_DATABRICKS_JOB_TYPE_INFO
# implies the job type which could be normal, ephemeral, etc.
MLFLOW_DATABRICKS_JOB_TYPE = "mlflow.databricks.jobType"
MLFLOW_DATABRICKS_JOB_TYPE_INFO = "mlflow.databricks.jobTypeInfo"
# For MLflow Repo Lineage tracking
MLFLOW_DATABRICKS_GIT_REPO_URL = "mlflow.databricks.gitRepoUrl"
MLFLOW_DATABRICKS_GIT_REPO_COMMIT = "mlflow.databricks.gitRepoCommit"
MLFLOW_DATABRICKS_GIT_REPO_PROVIDER = "mlflow.databricks.gitRepoProvider"
MLFLOW_DATABRICKS_GIT_REPO_RELATIVE_PATH = "mlflow.databricks.gitRepoRelativePath"
MLFLOW_DATABRICKS_GIT_REPO_REFERENCE = "mlflow.databricks.gitRepoReference"
MLFLOW_DATABRICKS_GIT_REPO_REFERENCE_TYPE = "mlflow.databricks.gitRepoReferenceType"
MLFLOW_DATABRICKS_GIT_REPO_STATUS = "mlflow.databricks.gitRepoStatus"

# Databricks model serving endpoint information
MLFLOW_DATABRICKS_MODEL_SERVING_ENDPOINT_NAME = "mlflow.databricks.modelServingEndpointName"

# For Serverless GPU Compute (SGC) run resumption
# Experiment tag prefix that maps SGC job run IDs to MLflow run IDs for automatic resumption
# Format: mlflow.databricks.sgc.resumeRun.jobRunId.{job_run_id} -> {mlflow_run_id}
MLFLOW_DATABRICKS_SGC_RESUME_RUN_JOB_RUN_ID_PREFIX = "mlflow.databricks.sgc.resumeRun.jobRunId"

# For MLflow Dataset tracking
MLFLOW_DATASET_CONTEXT = "mlflow.data.context"

MLFLOW_PROJECT_BACKEND = "mlflow.project.backend"

MLFLOW_EXPERIMENT_PRIMARY_METRIC_NAME = "mlflow.experiment.primaryMetric.name"
MLFLOW_EXPERIMENT_PRIMARY_METRIC_GREATER_IS_BETTER = (
    "mlflow.experiment.primaryMetric.greaterIsBetter"
)
MLFLOW_EXPERIMENT_DATABRICKS_TELEMETRY_DESTINATION_ID = (
    "mlflow.experiment.databricksTelemetryDestinationId"
)
MLFLOW_EXPERIMENT_DATABRICKS_TRACE_DESTINATION_PATH = (
    "mlflow.experiment.databricksTraceDestinationPath"
)
MLFLOW_EXPERIMENT_DATABRICKS_TRACE_SPAN_STORAGE_TABLE = (
    "mlflow.experiment.databricksTraceSpanStorageTable"
)
MLFLOW_EXPERIMENT_DATABRICKS_TRACE_LOG_STORAGE_TABLE = (
    "mlflow.experiment.databricksTraceLogStorageTable"
)
MLFLOW_EXPERIMENT_DATABRICKS_TRACE_ANNOTATIONS_TABLE = (
    "mlflow.experiment.databricksTraceAnnotationStorageTable"
)
# The Unity Catalog volume (`<catalog>.<schema>.<volume>`) where media from the experiment's
# traces is stored, set by Databricks when it sets up the volume for the experiment.
MLFLOW_EXPERIMENT_DATABRICKS_TRACE_ATTACHMENT_VOLUME = (
    "mlflow.experiment.databricksTraceAttachmentVolume"
)
# Prefix for experiment tags that store saved custom trace views. The versioned UI key is
# `mlflow.customView.view.v1.<id>`; keeping the backend prefix version-agnostic ensures future
# persisted formats share the same per-experiment limit.
MLFLOW_CUSTOM_VIEW_TAG_PREFIX = "mlflow.customView.view"
MLFLOW_TRACE_SPANS_LOCATION = "mlflow.trace.spansLocation"
MLFLOW_TRACE_ARCHIVE_LOCATION = "mlflow.trace.archiveLocation"
MLFLOW_TRACE_ARCHIVAL_FAILURE = "mlflow.trace.archivalFailure"
# Declares the session hierarchy levels of an experiment as JSON
# {"version": 1, "levels": [{"name": ...}, ...]}, enabling scorers to group traces
# by a hierarchy level of a hierarchical session ID.
MLFLOW_EXPERIMENT_SESSION_HIERARCHY = "mlflow.experiment.sessionHierarchy"

# For automatic model checkpointing
LATEST_CHECKPOINT_ARTIFACT_TAG_KEY = "mlflow.latest_checkpoint_artifact"

# For online scoring checkpoint tracking
MLFLOW_LATEST_ONLINE_SCORING_TRACE_CHECKPOINT = "mlflow.latestOnlineScoring.trace.checkpoint"

# For online scoring session checkpoint tracking
MLFLOW_LATEST_ONLINE_SCORING_SESSION_CHECKPOINT = "mlflow.latestOnlineScoring.session.checkpoint"

# A set of tags that cannot be updated by the user
IMMUTABLE_TAGS = {
    MLFLOW_USER,
    MLFLOW_ARTIFACT_LOCATION,
    MLFLOW_TRACE_SPANS_LOCATION,
    MLFLOW_TRACE_ARCHIVE_LOCATION,
    MLFLOW_TRACE_ARCHIVAL_FAILURE,
}

# The list of tags generated from resolve_tags() that are required for tracing UI
TRACE_RESOLVE_TAGS_ALLOWLIST = (
    MLFLOW_DATABRICKS_NOTEBOOK_COMMAND_ID,
    MLFLOW_DATABRICKS_NOTEBOOK_ID,
    MLFLOW_DATABRICKS_NOTEBOOK_PATH,
    MLFLOW_DATABRICKS_WEBAPP_URL,
    MLFLOW_DATABRICKS_WORKSPACE_ID,
    MLFLOW_DATABRICKS_WORKSPACE_URL,
    MLFLOW_SOURCE_NAME,
    MLFLOW_SOURCE_TYPE,
    MLFLOW_USER,
    MLFLOW_GIT_COMMIT,
    MLFLOW_GIT_BRANCH,
    MLFLOW_GIT_REPO_URL,
    MLFLOW_GIT_DIRTY,
)


def _get_run_name_from_tags(tags):
    for tag in tags:
        if tag.key == MLFLOW_RUN_NAME:
            return tag.value
