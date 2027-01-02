export const ACTIVE_HIGHLIGHT_COLOR = 'yellow500';
export const INACTIVE_HIGHLIGHT_COLOR = 'yellow200';

// Trace tag keys
export const MLFLOW_TRACE_SOURCE_SCORER_NAME_TAG = 'mlflow.trace.sourceScorer';
// Assessment metadata keys
export const MLFLOW_ASSESSMENT_SOURCE_RUN_ID = 'mlflow.assessment.sourceRunId';
export const MLFLOW_ASSESSMENT_SCORER_TRACE_ID = 'mlflow.assessment.scorerTraceId';
export const MLFLOW_ASSESSMENT_JUDGE_COST = 'mlflow.assessment.judgeCost';
// Set on feedback that an eval run left out of its metrics because it's named after another scorer.
export const MLFLOW_ASSESSMENT_EXCLUDED_FROM_METRICS = 'mlflow.assessment.excludedFromMetrics';

// Various metadata keys used in traces
export const SESSION_ID_METADATA_KEY = 'mlflow.trace.session';
export const SOURCE_NAME_METADATA_KEY = 'mlflow.source.name';
export const SOURCE_TYPE_METADATA_KEY = 'mlflow.source.type';
export const TOKEN_USAGE_METADATA_KEY = 'mlflow.trace.tokenUsage';
export const COST_METADATA_KEY = 'mlflow.trace.cost';
export const MLFLOW_TRACE_USER_KEY = 'mlflow.trace.user';
export const MLFLOW_GIT_BRANCH_KEY = 'mlflow.source.git.branch';
export const MLFLOW_GIT_COMMIT_KEY = 'mlflow.source.git.commit';

// Logged by the gateway on the root span when streaming responses begin
export const SPAN_ATTRIBUTE_TIME_TO_FIRST_TOKEN_MS_KEY = 'databricks.time_to_first_byte_ms';

// Span attribute keys for model and cost info
export const SPAN_ATTRIBUTE_MODEL_KEY = 'mlflow.llm.model';
export const SPAN_ATTRIBUTE_COST_KEY = 'mlflow.llm.cost';

// Query parameter for selected trace ID in session pages
export const SELECTED_TRACE_ID_QUERY_PARAM = 'selectedTraceId';
// One-shot intent consumed by the trace drawer after entering custom-view authoring.
export const CREATE_CUSTOM_VIEW_QUERY_PARAM = 'createCustomView';
export const ASSESSMENT_SESSION_METADATA_KEY = 'mlflow.trace.session';

// Span attribute key for linked gateway trace
export const SPAN_ATTRIBUTE_LINKED_GATEWAY_TRACE_ID_KEY = 'mlflow.gateway.linkedTraceId';

// Internal assessment names that should be hidden from the UI
export const INTERNAL_ASSESSMENT_ISSUE_DISCOVERY_JUDGE = '_issue_discovery_judge';
export const INTERNAL_ASSESSMENT_TRACE_ANALYSIS = 'mlflow.trace_analysis';

export const isInternalAssessmentName = (name: string | undefined): boolean =>
  name === INTERNAL_ASSESSMENT_ISSUE_DISCOVERY_JUDGE || name === INTERNAL_ASSESSMENT_TRACE_ANALYSIS;

// Key used in assessment metadata to indicate which document (by index) the assessment references
export const MLFLOW_SPAN_OUTPUT_KEY = 'span_output_key';
export const CHUNK_INDEX_KEY = 'chunk_index';

// Threshold (in characters) above which markdown rendering is skipped to prevent
// browser freezes from extremely large strings (e.g., un-extracted base64 data).
export const MARKDOWN_RENDER_SIZE_LIMIT = 1_000_000;

export const NOTES_ASSESSMENT_NAME = 'mlflow.notes';
