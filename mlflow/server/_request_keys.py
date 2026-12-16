"""
Shared constants for request-state keys written by auth middleware and read by route handlers.

These form a contract across files; centralising them here prevents mismatches.
"""

# Flask g key: copy of the authorized experiment_ids scope for response enforcement.
SCOPED_EXPERIMENT_IDS = "mlflow_scoped_experiment_ids"
# Flask g key: effective filter retained for scoped-query error reporting.
SCOPED_EXPERIMENT_FILTER = "mlflow_scoped_experiment_filter"
# Flask g key: effective registered model filter retained for scoped-query error reporting.
SCOPED_REGISTERED_MODEL_FILTER = "mlflow_scoped_registered_model_filter"
# Flask g key: effective trace filter retained for scoped-query error reporting.
SCOPED_TRACE_FILTER = "mlflow_scoped_trace_filter"

# Starlette request.state keys (FastAPI request scope)
SCOPED_MCP_SERVER_FILTER = "mlflow_scoped_mcp_server_filter"
SCOPED_MCP_ACCESS_ENDPOINT_FILTER = "mlflow_scoped_mcp_access_endpoint_filter"
MCP_SERVER_ALLOWED_ACTIONS = "mcp_server_allowed_actions"
# Written by MCP server handlers for the auth response filters: server name -> where the
# response `description` came from ("server", "version" or None).
MCP_SERVER_DESCRIPTION_SOURCES = "mcp_server_description_sources"

# Actual Flask request attribute, NOT g: ScorerListScope | None. Missing is not None.
SCOPED_SCORER_LIST = "mlflow_scoped_scorer_list"
# App-level opt-in: every successful ListScorers dispatch must receive a decision.
SCORER_LIST_SCOPE_REQUIRED = "MLFLOW_INTERNAL_SCORER_LIST_SCOPE_REQUIRED"
