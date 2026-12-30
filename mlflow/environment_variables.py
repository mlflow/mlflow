"""
This module defines environment variables used in MLflow.
MLflow's environment variables adhere to the following naming conventions:
- Public variables: environment variable names begin with `MLFLOW_`
- Internal-use variables: For variables used only internally, names start with `_MLFLOW_`
"""

import os
import warnings
from pathlib import Path


class _EnvironmentVariable:
    """
    Represents an environment variable.
    """

    def __init__(self, name, type_, default):
        if type_ == bool and not isinstance(self, _BooleanEnvironmentVariable):
            raise ValueError("Use _BooleanEnvironmentVariable instead for boolean variables")
        self.name = name
        self.type = type_
        self.default = default

    @property
    def defined(self):
        return self.name in os.environ

    def get_raw(self):
        return os.environ.get(self.name)

    def set(self, value):
        os.environ[self.name] = str(value)

    def unset(self):
        os.environ.pop(self.name, None)

    def is_set(self):
        return self.name in os.environ

    def get(self):
        """
        Reads the value of the environment variable if it exists and converts it to the desired
        type. Otherwise, returns the default value.
        """
        if (val := self.get_raw()) is not None:
            try:
                return self.type(val)
            except Exception as e:
                raise ValueError(f"Failed to convert {val!r} for {self.name}: {e}")
        return self.default

    def __str__(self):
        return f"{self.name} (default: {self.default})"

    def __repr__(self):
        return repr(self.name)

    def __format__(self, format_spec: str) -> str:
        return self.name.__format__(format_spec)


class _BooleanEnvironmentVariable(_EnvironmentVariable):
    """
    Represents a boolean environment variable.
    """

    def __init__(self, name, default):
        # `default not in [True, False, None]` doesn't work because `1 in [True]`
        # (or `0 in [False]`) returns True.
        if not (default is True or default is False or default is None):
            raise ValueError(f"{name} default value must be one of [True, False, None]")
        super().__init__(name, bool, default)

    def get(self):
        # TODO: Remove this block in MLflow 3.2.0
        if self.name == MLFLOW_CONFIGURE_LOGGING.name and (
            val := os.environ.get("MLFLOW_LOGGING_CONFIGURE_LOGGING")
        ):
            warnings.warn(
                "Environment variable MLFLOW_LOGGING_CONFIGURE_LOGGING is deprecated and will be "
                f"removed in a future release. Please use {MLFLOW_CONFIGURE_LOGGING.name} instead.",
                FutureWarning,
                stacklevel=2,
            )
            return val.lower() in ["true", "1"]

        if (val := os.environ.get(self.name)) is None:
            return self.default

        return self.parse(val)

    def parse(self, val: str) -> bool:
        lowercased = val.lower()
        if lowercased not in ["true", "false", "1", "0"]:
            raise ValueError(
                f"{self.name} value must be one of ['true', 'false', '1', '0'] (case-insensitive), "
                f"but got {val}"
            )
        return lowercased in ["true", "1"]


#: Specifies the tracking URI.
#: (default: ``None``)
MLFLOW_TRACKING_URI = _EnvironmentVariable("MLFLOW_TRACKING_URI", str, None)

#: Specifies the registry URI.
#: (default: ``None``)
MLFLOW_REGISTRY_URI = _EnvironmentVariable("MLFLOW_REGISTRY_URI", str, None)

#: Specifies the workspace provider backend URI.
#: Defaults to the tracking URI when unset.
MLFLOW_WORKSPACE_STORE_URI = _EnvironmentVariable("MLFLOW_WORKSPACE_STORE_URI", str, None)

#: Enables workspace-aware behavior for MLflow servers and clients.
#: When set, requests can include a workspace. Some workspace providers support default workspaces.
#: (default: ``False``)
MLFLOW_ENABLE_WORKSPACES = _BooleanEnvironmentVariable("MLFLOW_ENABLE_WORKSPACES", False)

#: Enables AI Gateway endpoints and UI.
#: (default: ``True``)
MLFLOW_ENABLE_AI_GATEWAY = _BooleanEnvironmentVariable("MLFLOW_ENABLE_AI_GATEWAY", True)

#: **Experimental** — subject to change or removal in a future release.
#: Controls whether the MLflow Assistant API is reachable from non-localhost clients. When true,
#: the server runs the work the assistant would otherwise run on the host — the ``Bash`` tool and
#: the coding-agent CLI providers — inside a hardened Docker container instead (automatically,
#: when a ``docker`` executable is available), so those providers can serve remote clients without
#: executing on the host. When false (the default) the assistant is localhost-only and runs that
#: work in a host subprocess, exactly as before.
#: (default: ``False``)
MLFLOW_ENABLE_REMOTE_ASSISTANT = _BooleanEnvironmentVariable(
    "MLFLOW_ENABLE_REMOTE_ASSISTANT", False
)

#: **Experimental** — subject to change or removal in a future release.
#: Override for whether the assistant runs its work (the ``Bash`` tool and the coding-agent CLI
#: providers) inside a Docker sandbox. Tri-state:
#:
#: - unset (the default): derive it from the deployment — sandbox when the assistant is in remote
#:   mode (``MLFLOW_ENABLE_REMOTE_ASSISTANT``) and a ``docker`` executable is available.
#: - ``true``: force the sandbox on (a turn fails at container start if Docker is unavailable).
#: - ``false``: force it off — run that work in a host subprocess even in remote mode, letting an
#:   operator opt out of sandboxing.
#:
#: (default: unset)
MLFLOW_ENABLE_ASSISTANT_SANDBOX = _BooleanEnvironmentVariable(
    "MLFLOW_ENABLE_ASSISTANT_SANDBOX", None
)

#: **Experimental** — subject to change or removal in a future release.
#: Enables the tracking server's ``/mcp`` endpoint (``mlflow server --enable-mcp``).
#: (default: ``False``)
MLFLOW_SERVER_ENABLE_MCP = _BooleanEnvironmentVariable("MLFLOW_SERVER_ENABLE_MCP", False)

#: Register only read-only tools on the tracking server's HTTP MCP endpoint (default: ``False``).
MLFLOW_SERVER_MCP_READ_ONLY = _BooleanEnvironmentVariable("MLFLOW_SERVER_MCP_READ_ONLY", False)

#: Additional request header names to forward from HTTP MCP calls to the tracking API,
#: separated by commas. Authorization and X-MLFLOW-WORKSPACE are forwarded by default.
MLFLOW_SERVER_MCP_EXTRA_FORWARDED_HEADERS = _EnvironmentVariable(
    "MLFLOW_SERVER_MCP_EXTRA_FORWARDED_HEADERS", str, ""
)

#: **Experimental** — subject to change or removal in a future release.
#: Docker image used for server-side sandboxed execution (e.g. the assistant ``Bash`` sandbox).
#: The image must have Python and MLflow installed. If the image is not present locally, a
#: minimal one is built on first use, with the server's Python version and MLflow version. MLflow
#: is installed from ``MLFLOW_HOME`` if set, and a development build otherwise installs from the
#: source checkout the server runs from. It is not rebuilt when MLflow changes; delete the image to
#: rebuild it.
#: (default: ``mlflow-sandbox:latest``)
MLFLOW_SANDBOX_DOCKER_IMAGE = _EnvironmentVariable(
    "MLFLOW_SANDBOX_DOCKER_IMAGE", str, "mlflow-sandbox:latest"
)

#: **Experimental** — subject to change or removal in a future release.
#: Docker image used to run the MLflow Assistant's CLI providers (e.g. Claude Code) in a
#: sandbox. Unlike ``MLFLOW_SANDBOX_DOCKER_IMAGE``, this image must additionally contain the
#: provider CLI and its language runtime. Operators are expected to build/provide this image;
#: there is no minimal auto-built fallback for it.
#: (default: ``mlflow-assistant-sandbox:latest``)
MLFLOW_ASSISTANT_SANDBOX_CLI_IMAGE = _EnvironmentVariable(
    "MLFLOW_ASSISTANT_SANDBOX_CLI_IMAGE", str, "mlflow-assistant-sandbox:latest"
)

#: Internal. A per-server-boot identifier set by the server on startup and inherited by all of
#: its worker processes. Sandbox containers are labeled with it so startup cleanup can remove
#: only containers left by a *previous* server generation, never one a sibling worker in the
#: current generation just launched. Not intended to be set by users.
_MLFLOW_SERVER_BOOT_ID = _EnvironmentVariable("_MLFLOW_SERVER_BOOT_ID", str, None)

_MLFLOW_SERVER_FILE_STORE = _EnvironmentVariable("_MLFLOW_SERVER_FILE_STORE", str, None)

#: Internal. Set by ``mlflow server --app-name basic-auth`` for its worker processes once the
#: admin user has been bootstrapped in the CLI process, so each worker skips the redundant
#: bootstrap and legacy-password checks (each one a PBKDF2 hash comparison against the primary
#: database). Not intended to be set by users.
_MLFLOW_AUTH_ADMIN_BOOTSTRAPPED = _BooleanEnvironmentVariable(
    "_MLFLOW_AUTH_ADMIN_BOOTSTRAPPED", False
)

#: **Experimental** — subject to change or removal in a future release.
#: URL of an outbound proxy for sandbox container egress (e.g. ``http://proxy.internal:3128``).
#: When set, it is injected as ``HTTP_PROXY``/``HTTPS_PROXY`` into every sandbox container, with
#: only the fixed self-host bypass list (``host.docker.internal`` + loopback) excluded via
#: ``NO_PROXY`` so a co-located tracking server stays reachable. A remote tracking host is NOT
#: auto-exempted — it must be allowlisted in the proxy itself. Point this at a proxy that
#: allowlists only the destinations the sandbox needs (e.g. the model provider API) to steer
#: egress through an operator-controlled chokepoint. Note this only shapes egress
#: from *cooperative* HTTP clients that honor the proxy env; it is not a hard boundary, since the
#: container still has network access and code that ignores the proxy env or opens raw sockets
#: can reach other hosts. Pair it with host-level firewalling for a true egress boundary. When
#: unset, sandbox containers have unrestricted egress.
#: (default: ``None``)
MLFLOW_SANDBOX_EGRESS_PROXY = _EnvironmentVariable("MLFLOW_SANDBOX_EGRESS_PROXY", str, None)

#: When true, newly created workspaces are seeded with two default RBAC roles
#: (``admin``, ``user``) that super-admins can assign to other
#: users. ``CreateWorkspace`` is gated to super-admins, whose ``is_admin`` flag already
#: bypasses RBAC, so the creator is not assigned to any role. Set to ``False`` to skip
#: seeding entirely — no roles are created and no grants are issued.
#: (default: ``True``)
MLFLOW_RBAC_SEED_DEFAULT_ROLES = _BooleanEnvironmentVariable("MLFLOW_RBAC_SEED_DEFAULT_ROLES", True)

#: Specifies the active workspace for client operations.
#: (default: ``None``)
MLFLOW_WORKSPACE = _EnvironmentVariable("MLFLOW_WORKSPACE", str, None)

#: Specifies the maximum number of entries in the workspace artifact root resolution cache.
#: Increase this value if the server manages many workspaces.
#: (default: ``128``)
MLFLOW_WORKSPACE_ARTIFACT_ROOT_CACHE_CAPACITY = _EnvironmentVariable(
    "MLFLOW_WORKSPACE_ARTIFACT_ROOT_CACHE_CAPACITY", int, 128
)

#: Specifies the time-to-live in seconds for entries in the workspace artifact root resolution
#: cache. Lower values improve consistency when running multiple server replicas; higher values
#: reduce database load.
#: (default: ``60``)
MLFLOW_WORKSPACE_ARTIFACT_ROOT_CACHE_TTL_SECONDS = _EnvironmentVariable(
    "MLFLOW_WORKSPACE_ARTIFACT_ROOT_CACHE_TTL_SECONDS", int, 60
)

#: Specifies the ``dfs_tmpdir`` parameter to use for ``mlflow.spark.save_model``,
#: ``mlflow.spark.log_model`` and ``mlflow.spark.load_model``. See
#: https://www.mlflow.org/docs/latest/python_api/mlflow.spark.html#mlflow.spark.save_model
#: for more information.
#: (default: ``/tmp/mlflow``)
MLFLOW_DFS_TMP = _EnvironmentVariable("MLFLOW_DFS_TMP", str, "/tmp/mlflow")

#: Specifies the maximum number of retries with exponential backoff for MLflow HTTP requests.
#: ``POST`` requests to an MLflow tracking server that aren't safe to send twice, such as creating
#: a run or a model version, are retried only when the request wasn't processed, for example on a
#: connection error or a 408 or 429 response.
#: (default: ``7``)
MLFLOW_HTTP_REQUEST_MAX_RETRIES = _EnvironmentVariable(
    "MLFLOW_HTTP_REQUEST_MAX_RETRIES",
    int,
    # Important: It's common for MLflow backends to rate limit requests for more than 1 minute.
    # To remain resilient to rate limiting, the MLflow client needs to retry for more than 1
    # minute. Assuming 2 seconds per retry, 7 retries with backoff will take ~ 4 minutes,
    # which is appropriate for most rate limiting scenarios
    7,
)

#: Specifies the backoff increase factor between MLflow HTTP request failures
#: (default: ``2``)
MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR = _EnvironmentVariable(
    "MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR", int, 2
)

#: Specifies the backoff jitter between MLflow HTTP request failures
#: (default: ``1.0``)
MLFLOW_HTTP_REQUEST_BACKOFF_JITTER = _EnvironmentVariable(
    "MLFLOW_HTTP_REQUEST_BACKOFF_JITTER", float, 1.0
)

#: Specifies the timeout in seconds for MLflow HTTP requests
#: (default: ``120``)
MLFLOW_HTTP_REQUEST_TIMEOUT = _EnvironmentVariable("MLFLOW_HTTP_REQUEST_TIMEOUT", int, 120)

#: Specifies the timeout in seconds for MLflow deployment client HTTP requests
#: (non-predict operations). This is separate from MLFLOW_HTTP_REQUEST_TIMEOUT to allow
#: longer timeouts for LLM calls (default: ``300``)
MLFLOW_DEPLOYMENT_CLIENT_HTTP_REQUEST_TIMEOUT = _EnvironmentVariable(
    "MLFLOW_DEPLOYMENT_CLIENT_HTTP_REQUEST_TIMEOUT", int, 300
)

#: Specifies whether to respect Retry-After header on status codes defined as
#: Retry.RETRY_AFTER_STATUS_CODES or not for MLflow HTTP request. For ``POST`` requests to an MLflow
#: tracking server that aren't safe to send twice, the header only sets how long to wait before
#: retrying a 408 or 429 response; it doesn't make a 413 or 503 response retried.
#: (default: ``True``)
MLFLOW_HTTP_RESPECT_RETRY_AFTER_HEADER = _BooleanEnvironmentVariable(
    "MLFLOW_HTTP_RESPECT_RETRY_AFTER_HEADER", True
)

#: Internal-only configuration that sets an upper bound to the allowable maximum
#: retries for HTTP requests
#: (default: ``10``)
_MLFLOW_HTTP_REQUEST_MAX_RETRIES_LIMIT = _EnvironmentVariable(
    "_MLFLOW_HTTP_REQUEST_MAX_RETRIES_LIMIT", int, 10
)

#: Internal-only configuration that sets the upper bound for an HTTP backoff_factor
#: (default: ``120``)
_MLFLOW_HTTP_REQUEST_MAX_BACKOFF_FACTOR_LIMIT = _EnvironmentVariable(
    "_MLFLOW_HTTP_REQUEST_MAX_BACKOFF_FACTOR_LIMIT", int, 120
)

#: Specifies whether MLflow HTTP requests should be signed using AWS signature V4. It will overwrite
#: (default: ``False``). When set, it will overwrite the "Authorization" HTTP header.
#: See https://docs.aws.amazon.com/general/latest/gr/signature-version-4.html for more information.
MLFLOW_TRACKING_AWS_SIGV4 = _BooleanEnvironmentVariable("MLFLOW_TRACKING_AWS_SIGV4", False)

#: Specifies the auth provider to sign the MLflow HTTP request
#: (default: ``None``). When set, it will overwrite the "Authorization" HTTP header.
MLFLOW_TRACKING_AUTH = _EnvironmentVariable("MLFLOW_TRACKING_AUTH", str, None)

#: Auth provider name to advertise in server-info for client snippets.
#: This does not affect the server's own tracking requests. (default: ``None``)
MLFLOW_SERVER_INFO_TRACKING_AUTH = _EnvironmentVariable(
    "MLFLOW_SERVER_INFO_TRACKING_AUTH", str, None
)

#: Specifies the chunk size to use when downloading a file from GCS
#: (default: ``None``). If None, the chunk size is automatically determined by the
#: ``google-cloud-storage`` package.
MLFLOW_GCS_DOWNLOAD_CHUNK_SIZE = _EnvironmentVariable("MLFLOW_GCS_DOWNLOAD_CHUNK_SIZE", int, None)

#: Specifies the chunk size to use when uploading a file to GCS.
#: (default: ``None``). If None, the chunk size is automatically determined by the
#: ``google-cloud-storage`` package.
MLFLOW_GCS_UPLOAD_CHUNK_SIZE = _EnvironmentVariable("MLFLOW_GCS_UPLOAD_CHUNK_SIZE", int, None)

#: Specifies whether to disable model logging and loading via mlflowdbfs.
#: (default: ``None``)
_DISABLE_MLFLOWDBFS = _EnvironmentVariable("DISABLE_MLFLOWDBFS", str, None)

#: Specifies the S3 endpoint URL to use for S3 artifact operations.
#: (default: ``None``)
MLFLOW_S3_ENDPOINT_URL = _EnvironmentVariable("MLFLOW_S3_ENDPOINT_URL", str, None)

#: Specifies whether or not to skip TLS certificate verification for S3 artifact operations.
#: (default: ``False``)
MLFLOW_S3_IGNORE_TLS = _BooleanEnvironmentVariable("MLFLOW_S3_IGNORE_TLS", False)

#: Specifies extra arguments for S3 artifact uploads.
#: (default: ``None``)
MLFLOW_S3_UPLOAD_EXTRA_ARGS = _EnvironmentVariable("MLFLOW_S3_UPLOAD_EXTRA_ARGS", str, None)

#: Specifies the expected AWS account ID that owns the S3 bucket for bucket ownership verification.
#: When set, all S3 API calls will include the ExpectedBucketOwner parameter to prevent
#: bucket takeover attacks. This helps protect against scenarios where a bucket is deleted
#: and recreated by a different AWS account with the same name.
#: (default: ``None``)
MLFLOW_S3_EXPECTED_BUCKET_OWNER = _EnvironmentVariable("MLFLOW_S3_EXPECTED_BUCKET_OWNER", str, None)

#: Specifies the location of a Kerberos ticket cache to use for HDFS artifact operations.
#: (default: ``None``)
MLFLOW_KERBEROS_TICKET_CACHE = _EnvironmentVariable("MLFLOW_KERBEROS_TICKET_CACHE", str, None)

#: Specifies a Kerberos user for HDFS artifact operations.
#: (default: ``None``)
MLFLOW_KERBEROS_USER = _EnvironmentVariable("MLFLOW_KERBEROS_USER", str, None)

#: Specifies extra pyarrow configurations for HDFS artifact operations.
#: (default: ``None``)
MLFLOW_PYARROW_EXTRA_CONF = _EnvironmentVariable("MLFLOW_PYARROW_EXTRA_CONF", str, None)

#: Specifies the ``pool_size`` parameter to use for ``sqlalchemy.create_engine`` in the SQLAlchemy
#: tracking store. See https://docs.sqlalchemy.org/en/14/core/engines.html#sqlalchemy.create_engine.params.pool_size
#: for more information.
#: (default: ``None``)
MLFLOW_SQLALCHEMYSTORE_POOL_SIZE = _EnvironmentVariable(
    "MLFLOW_SQLALCHEMYSTORE_POOL_SIZE", int, None
)

#: Specifies the ``pool_recycle`` parameter to use for ``sqlalchemy.create_engine`` in the
#: SQLAlchemy tracking store. See https://docs.sqlalchemy.org/en/14/core/engines.html#sqlalchemy.create_engine.params.pool_recycle
#: for more information.
#: (default: ``None``)
MLFLOW_SQLALCHEMYSTORE_POOL_RECYCLE = _EnvironmentVariable(
    "MLFLOW_SQLALCHEMYSTORE_POOL_RECYCLE", int, None
)

#: Specifies the ``max_overflow`` parameter to use for ``sqlalchemy.create_engine`` in the
#: SQLAlchemy tracking store. See https://docs.sqlalchemy.org/en/14/core/engines.html#sqlalchemy.create_engine.params.max_overflow
#: for more information.
#: (default: ``None``)
MLFLOW_SQLALCHEMYSTORE_MAX_OVERFLOW = _EnvironmentVariable(
    "MLFLOW_SQLALCHEMYSTORE_MAX_OVERFLOW", int, None
)

#: Specifies the ``echo`` parameter to use for ``sqlalchemy.create_engine`` in the
#: SQLAlchemy tracking store. See https://docs.sqlalchemy.org/en/14/core/engines.html#sqlalchemy.create_engine.params.echo
#: for more information.
#: (default: ``False``)
MLFLOW_SQLALCHEMYSTORE_ECHO = _BooleanEnvironmentVariable("MLFLOW_SQLALCHEMYSTORE_ECHO", False)

#: Specifies whether or not to print a warning when `--env-manager=conda` is specified.
#: (default: ``False``)
MLFLOW_DISABLE_ENV_MANAGER_CONDA_WARNING = _BooleanEnvironmentVariable(
    "MLFLOW_DISABLE_ENV_MANAGER_CONDA_WARNING", False
)
#: Specifies the ``poolclass`` parameter to use for ``sqlalchemy.create_engine`` in the
#: SQLAlchemy tracking store. See https://docs.sqlalchemy.org/en/14/core/engines.html#sqlalchemy.create_engine.params.poolclass
#: for more information.
#: (default: ``None``)
MLFLOW_SQLALCHEMYSTORE_POOLCLASS = _EnvironmentVariable(
    "MLFLOW_SQLALCHEMYSTORE_POOLCLASS", str, None
)

#: Specifies the maximum time, in seconds, that a trace search in the SQLAlchemy tracking store
#: may spend in the database before it is cancelled and fails. On PostgreSQL, the limit is applied
#: to the search transaction with ``SET LOCAL statement_timeout``, so each statement the search
#: runs is bounded. On MySQL, it is applied to the search query with the ``MAX_EXECUTION_TIME``
#: optimizer hint. Other databases (SQLite, MSSQL, and MariaDB, which does not support that hint)
#: ignore it, and their searches stay unbounded. Zero, negative, and non-finite values mean no
#: limit.
#: (default: ``None``, no limit)
MLFLOW_SQLALCHEMYSTORE_SEARCH_TRACES_TIMEOUT_SECONDS = _EnvironmentVariable(
    "MLFLOW_SQLALCHEMYSTORE_SEARCH_TRACES_TIMEOUT_SECONDS", float, None
)

#: Specifies the ``timeout_seconds`` for MLflow Model dependency inference operations.
#: (default: ``120``)
MLFLOW_REQUIREMENTS_INFERENCE_TIMEOUT = _EnvironmentVariable(
    "MLFLOW_REQUIREMENTS_INFERENCE_TIMEOUT", int, 120
)

#: Specifies the MLflow Model Scoring server request timeout in seconds
#: (default: ``60``)
MLFLOW_SCORING_SERVER_REQUEST_TIMEOUT = _EnvironmentVariable(
    "MLFLOW_SCORING_SERVER_REQUEST_TIMEOUT", int, 60
)

#: (Experimental, may be changed or removed)
#: Specifies the timeout to use when uploading or downloading a file
#: (default: ``None``). If None, individual artifact stores will choose defaults.
MLFLOW_ARTIFACT_UPLOAD_DOWNLOAD_TIMEOUT = _EnvironmentVariable(
    "MLFLOW_ARTIFACT_UPLOAD_DOWNLOAD_TIMEOUT", int, None
)

#: Specifies the timeout for model inference with input example(s) when logging/saving a model.
#: MLflow runs a few inference requests against the model to infer model signature and pip
#: requirements. Sometimes the prediction hangs for a long time, especially for a large model.
#: This timeout limits the allowable time for performing a prediction for signature inference
#: and will abort the prediction, falling back to the default signature and pip requirements.
MLFLOW_INPUT_EXAMPLE_INFERENCE_TIMEOUT = _EnvironmentVariable(
    "MLFLOW_INPUT_EXAMPLE_INFERENCE_TIMEOUT", int, 180
)


#: Specifies the device intended for use in the predict function - can be used
#: to override behavior where the GPU is used by default when available by
#: setting this environment variable to be ``cpu``. Currently, this
#: variable is only supported for the MLflow PyTorch and HuggingFace flavors.
#: For the HuggingFace flavor, note that device must be parseable as an integer.
MLFLOW_DEFAULT_PREDICTION_DEVICE = _EnvironmentVariable(
    "MLFLOW_DEFAULT_PREDICTION_DEVICE", str, None
)

#: Specifies to Huggingface whether to use the automatic device placement logic of
# HuggingFace accelerate. If it's set to false, the low_cpu_mem_usage flag will not be
# set to True and device_map will not be set to "auto".
MLFLOW_HUGGINGFACE_DISABLE_ACCELERATE_FEATURES = _BooleanEnvironmentVariable(
    "MLFLOW_DISABLE_HUGGINGFACE_ACCELERATE_FEATURES", False
)

#: Specifies to Huggingface whether to use the automatic device placement logic of
# HuggingFace accelerate. If it's set to false, the low_cpu_mem_usage flag will not be
# set to True and device_map will not be set to "auto". Default to False.
MLFLOW_HUGGINGFACE_USE_DEVICE_MAP = _BooleanEnvironmentVariable(
    "MLFLOW_HUGGINGFACE_USE_DEVICE_MAP", False
)

#: Specifies to Huggingface to use the automatic device placement logic of HuggingFace accelerate.
#: This can be set to values supported by the version of HuggingFace Accelerate being installed.
MLFLOW_HUGGINGFACE_DEVICE_MAP_STRATEGY = _EnvironmentVariable(
    "MLFLOW_HUGGINGFACE_DEVICE_MAP_STRATEGY", str, "auto"
)

#: Specifies to Huggingface to use the low_cpu_mem_usage flag powered by HuggingFace accelerate.
#: If it's set to false, the low_cpu_mem_usage flag will be set to False.
MLFLOW_HUGGINGFACE_USE_LOW_CPU_MEM_USAGE = _BooleanEnvironmentVariable(
    "MLFLOW_HUGGINGFACE_USE_LOW_CPU_MEM_USAGE", True
)

#: Specifies the max_shard_size to use when mlflow transformers flavor saves the model checkpoint.
#: This can be set to override the 500MB default.
MLFLOW_HUGGINGFACE_MODEL_MAX_SHARD_SIZE = _EnvironmentVariable(
    "MLFLOW_HUGGINGFACE_MODEL_MAX_SHARD_SIZE", str, "500MB"
)

#: Specifies the name of the Databricks secret scope to use for storing OpenAI API keys.
MLFLOW_OPENAI_SECRET_SCOPE = _EnvironmentVariable("MLFLOW_OPENAI_SECRET_SCOPE", str, None)

#: (Experimental, may be changed or removed)
#: Specifies the download options to be used by pip wheel when `add_libraries_to_model` is used to
#: create and log model dependencies as model artifacts. The default behavior only uses dependency
#: binaries and no source packages.
#: (default: ``--only-binary=:all:``).
MLFLOW_WHEELED_MODEL_PIP_DOWNLOAD_OPTIONS = _EnvironmentVariable(
    "MLFLOW_WHEELED_MODEL_PIP_DOWNLOAD_OPTIONS", str, "--only-binary=:all:"
)

# Specifies whether or not to use multipart download when downloading a large file on Databricks.
MLFLOW_ENABLE_MULTIPART_DOWNLOAD = _BooleanEnvironmentVariable(
    "MLFLOW_ENABLE_MULTIPART_DOWNLOAD", True
)

# Specifies whether or not to use multipart upload when uploading large artifacts.
MLFLOW_ENABLE_MULTIPART_UPLOAD = _BooleanEnvironmentVariable("MLFLOW_ENABLE_MULTIPART_UPLOAD", True)

#: Specifies whether or not to use multipart upload for proxied artifact access.
#: When set on the tracking server, the server advertises multipart upload support to clients
#: if its artifact destination supports it. Clients then upload large files directly to cloud
#: storage using presigned URLs. When set on a client, it overrides the server's advertisement.
#: (default: ``False``)
MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD = _BooleanEnvironmentVariable(
    "MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD", False
)

#: Specifies whether or not to use multipart download for proxied artifact access.
#: When enabled, large files (>= MLFLOW_MULTIPART_DOWNLOAD_MINIMUM_FILE_SIZE) are downloaded
#: in parallel chunks directly from cloud storage using presigned URLs, bypassing the tracking
#: server. This reduces load on the tracking server for large artifact downloads.
#: When set on the tracking server, the server advertises multipart download support to clients,
#: including the UI, if its artifact destination supports it. When set on a client, it overrides
#: the server's advertisement.
#: (default: ``False``)
MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD = _BooleanEnvironmentVariable(
    "MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", False
)

#: Server-side: When enabled, reject proxied artifact upload and download requests and
#: require clients to transfer artifact bytes directly through presigned URLs.
#: (default: ``False``)
MLFLOW_ARTIFACTS_PRESIGNED_ONLY = _BooleanEnvironmentVariable(
    "MLFLOW_ARTIFACTS_PRESIGNED_ONLY", False
)

#: Server-side: Time-to-live in seconds for presigned download URLs generated by the
#: MLflow tracking server. (default: ``300``)
MLFLOW_PRESIGNED_DOWNLOAD_URL_TTL_SECONDS = _EnvironmentVariable(
    "MLFLOW_PRESIGNED_DOWNLOAD_URL_TTL_SECONDS", int, 300
)

#: Private environment variable that's set to ``True`` while running tests.
_MLFLOW_TESTING = _BooleanEnvironmentVariable("MLFLOW_TESTING", False)

#: Specifies the username used to authenticate with a tracking server.
#: (default: ``None``)
MLFLOW_TRACKING_USERNAME = _EnvironmentVariable("MLFLOW_TRACKING_USERNAME", str, None)

#: Specifies the password used to authenticate with a tracking server.
#: (default: ``None``)
MLFLOW_TRACKING_PASSWORD = _EnvironmentVariable("MLFLOW_TRACKING_PASSWORD", str, None)

#: Specifies and takes precedence for setting the basic/bearer auth on http requests.
#: (default: ``None``)
MLFLOW_TRACKING_TOKEN = _EnvironmentVariable("MLFLOW_TRACKING_TOKEN", str, None)

#: Specifies whether to verify TLS connection in ``requests.request`` function,
#: see https://requests.readthedocs.io/en/master/api/
#: (default: ``False``).
MLFLOW_TRACKING_INSECURE_TLS = _BooleanEnvironmentVariable("MLFLOW_TRACKING_INSECURE_TLS", False)

#: Sets the ``verify`` param in ``requests.request`` function,
#: see https://requests.readthedocs.io/en/master/api/
#: (default: ``None``)
MLFLOW_TRACKING_SERVER_CERT_PATH = _EnvironmentVariable(
    "MLFLOW_TRACKING_SERVER_CERT_PATH", str, None
)

#: Sets the ``cert`` param in ``requests.request`` function,
#: see https://requests.readthedocs.io/en/master/api/
#: (default: ``None``)
MLFLOW_TRACKING_CLIENT_CERT_PATH = _EnvironmentVariable(
    "MLFLOW_TRACKING_CLIENT_CERT_PATH", str, None
)

#: Specified the ID of the run to log data to.
#: (default: ``None``)
MLFLOW_RUN_ID = _EnvironmentVariable("MLFLOW_RUN_ID", str, None)

#: Specifies the default root directory for tracking `FileStore`.
#: (default: ``None``)
MLFLOW_TRACKING_DIR = _EnvironmentVariable("MLFLOW_TRACKING_DIR", str, None)

#: Specifies the default root directory for registry `FileStore`.
#: (default: ``None``)
MLFLOW_REGISTRY_DIR = _EnvironmentVariable("MLFLOW_REGISTRY_DIR", str, None)

#: Specifies the default experiment ID to create run to.
#: (default: ``None``)
MLFLOW_EXPERIMENT_ID = _EnvironmentVariable("MLFLOW_EXPERIMENT_ID", str, None)

#: Specifies the default experiment name to create run to.
#: (default: ``None``)
MLFLOW_EXPERIMENT_NAME = _EnvironmentVariable("MLFLOW_EXPERIMENT_NAME", str, None)

#: Specified the path to the configuration file for MLflow Authentication.
#: (default: ``None``)
MLFLOW_AUTH_CONFIG_PATH = _EnvironmentVariable("MLFLOW_AUTH_CONFIG_PATH", str, None)

#: Specifies the username of the admin user that MLflow Authentication creates the first time
#: it starts against an empty user store. Takes precedence over ``admin_username`` in the
#: authentication configuration file.
#: (default: ``None``)
MLFLOW_AUTH_ADMIN_USERNAME = _EnvironmentVariable("MLFLOW_AUTH_ADMIN_USERNAME", str, None)

#: Specifies the password of the admin user that MLflow Authentication creates the first time
#: it starts against an empty user store. Takes precedence over ``admin_password`` in the
#: authentication configuration file. MLflow ships no default admin password, so this variable
#: (or ``admin_password`` in the configuration file) must be set before the admin user exists.
#: On upgraded deployments whose admin user still has the legacy default password
#: ``password1234`` (https://github.com/advisories/GHSA-gq3w-7jj3-x7gr), which the server no
#: longer accepts, it is also used once at startup to replace that password.
#: (default: ``None``)
MLFLOW_AUTH_ADMIN_PASSWORD = _EnvironmentVariable("MLFLOW_AUTH_ADMIN_PASSWORD", str, None)

#: Specifies the key that MLflow Authentication encrypts page tokens with when a registered model
#: or model version search can match rows the caller may not read. It must be 32 random bytes,
#: base64-encoded (for example, the output of ``openssl rand -base64 32``), and the same on every
#: server and worker. Without it those searches return the same pages, but every request reads
#: the listing again from its start.
#: (default: ``None``)
MLFLOW_AUTH_PAGE_TOKEN_ENCRYPTION_KEY = _EnvironmentVariable(
    "MLFLOW_AUTH_PAGE_TOKEN_ENCRYPTION_KEY", str, None
)

#: Specifies and takes precedence for setting the UC OSS basic/bearer auth on http requests.
#: (default: ``None``)
MLFLOW_UC_OSS_TOKEN = _EnvironmentVariable("MLFLOW_UC_OSS_TOKEN", str, None)

#: Specifies the root directory to create Python virtual environments in.
#: (default: ``~/.mlflow/envs``)
MLFLOW_ENV_ROOT = _EnvironmentVariable(
    "MLFLOW_ENV_ROOT", str, str(Path.home().joinpath(".mlflow", "envs"))
)

#: Specifies whether or not to use DBFS FUSE mount to store artifacts on Databricks
#: (default: ``False``)
MLFLOW_ENABLE_DBFS_FUSE_ARTIFACT_REPO = _BooleanEnvironmentVariable(
    "MLFLOW_ENABLE_DBFS_FUSE_ARTIFACT_REPO", True
)

#: Specifies whether or not to use UC Volume FUSE mount to store artifacts on Databricks
#: (default: ``True``)
MLFLOW_ENABLE_UC_VOLUME_FUSE_ARTIFACT_REPO = _BooleanEnvironmentVariable(
    "MLFLOW_ENABLE_UC_VOLUME_FUSE_ARTIFACT_REPO", True
)

#: Specifies whether to route Unity Catalog model-registry calls to the native
#: ``/api/2.1/unity-catalog/*`` endpoints. When ``True``, the ``databricks-uc`` scheme instantiates
#: the native store that issues requests against the native surface; when ``False`` (default), the
#: legacy store using the ``/api/2.0/mlflow/unity-catalog/*`` endpoints is used. This is a static
#: per-process choice read when the store is constructed, not an adaptive runtime fallback.
#: (default: ``False``)
MLFLOW_ENABLE_UC_NATIVE_MODEL_REGISTRY = _BooleanEnvironmentVariable(
    "MLFLOW_ENABLE_UC_NATIVE_MODEL_REGISTRY", False
)

#: Private environment variable that should be set to ``True`` when running autologging tests.
#: (default: ``False``)
_MLFLOW_AUTOLOGGING_TESTING = _BooleanEnvironmentVariable("MLFLOW_AUTOLOGGING_TESTING", False)

#: (Experimental, may be changed or removed)
#: Specifies the uri of a MLflow Gateway Server instance to be used with the Gateway Client APIs
#: (default: ``None``)
MLFLOW_GATEWAY_URI = _EnvironmentVariable("MLFLOW_GATEWAY_URI", str, None)

#: (Experimental, may be changed or removed)
#: Specifies the uri of an MLflow AI Gateway instance to be used with the Deployments
#: Client APIs
#: (default: ``None``)
MLFLOW_DEPLOYMENTS_TARGET = _EnvironmentVariable("MLFLOW_DEPLOYMENTS_TARGET", str, None)

#: Specifies the path of the config file for MLflow AI Gateway.
#: (default: ``None``)
MLFLOW_GATEWAY_CONFIG = _EnvironmentVariable("MLFLOW_GATEWAY_CONFIG", str, None)

#: Specifies the path of the config file for MLflow AI Gateway.
#: (default: ``None``)
MLFLOW_DEPLOYMENTS_CONFIG = _EnvironmentVariable("MLFLOW_DEPLOYMENTS_CONFIG", str, None)

#: Specifies whether to display the progress bar when uploading/downloading artifacts.
#: (default: ``True``)
MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR = _BooleanEnvironmentVariable(
    "MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", True
)

#: Specifies the conda home directory to use.
#: (default: ``conda``)
MLFLOW_CONDA_HOME = _EnvironmentVariable("MLFLOW_CONDA_HOME", str, None)

#: Specifies the name of the command to use when creating the environments.
#: For example, let's say we want to use mamba (https://github.com/mamba-org/mamba)
#: instead of conda to create environments.
#: Then: > conda install mamba -n base -c conda-forge
#: If not set, use the same as conda_path
#: (default: ``conda``)
MLFLOW_CONDA_CREATE_ENV_CMD = _EnvironmentVariable("MLFLOW_CONDA_CREATE_ENV_CMD", str, "conda")

#: Specifies the flavor to serve in the scoring server.
#: (default ``None``)
MLFLOW_DEPLOYMENT_FLAVOR_NAME = _EnvironmentVariable("MLFLOW_DEPLOYMENT_FLAVOR_NAME", str, None)

#: Specifies the MLflow Run context
#: (default: ``None``)
MLFLOW_RUN_CONTEXT = _EnvironmentVariable("MLFLOW_RUN_CONTEXT", str, None)

#: Specifies the URL of the ECR-hosted Docker image a model is deployed into for SageMaker.
# (default: ``None``)
MLFLOW_SAGEMAKER_DEPLOY_IMG_URL = _EnvironmentVariable("MLFLOW_SAGEMAKER_DEPLOY_IMG_URL", str, None)

#: Specifies whether to disable creating a new conda environment for `mlflow models build-docker`.
#: (default: ``False``)
MLFLOW_DISABLE_ENV_CREATION = _BooleanEnvironmentVariable("MLFLOW_DISABLE_ENV_CREATION", False)

#: Specifies the timeout value for downloading chunks of mlflow artifacts.
#: (default: ``300``)
MLFLOW_DOWNLOAD_CHUNK_TIMEOUT = _EnvironmentVariable("MLFLOW_DOWNLOAD_CHUNK_TIMEOUT", int, 300)

#: Specifies if system metrics logging should be enabled.
MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING = _BooleanEnvironmentVariable(
    "MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING", False
)

#: Specifies the sampling interval for system metrics logging.
MLFLOW_SYSTEM_METRICS_SAMPLING_INTERVAL = _EnvironmentVariable(
    "MLFLOW_SYSTEM_METRICS_SAMPLING_INTERVAL", float, None
)

#: Specifies the number of samples before logging system metrics.
MLFLOW_SYSTEM_METRICS_SAMPLES_BEFORE_LOGGING = _EnvironmentVariable(
    "MLFLOW_SYSTEM_METRICS_SAMPLES_BEFORE_LOGGING", int, None
)

#: Specifies the node id of system metrics logging. This is useful in multi-node (distributed
#: training) setup.
MLFLOW_SYSTEM_METRICS_NODE_ID = _EnvironmentVariable("MLFLOW_SYSTEM_METRICS_NODE_ID", str, None)


# Private environment variable to specify the number of chunk download retries for multipart
# download.
_MLFLOW_MPD_NUM_RETRIES = _EnvironmentVariable("_MLFLOW_MPD_NUM_RETRIES", int, 3)

# Private environment variable to specify the interval between chunk download retries for multipart
# download.
_MLFLOW_MPD_RETRY_INTERVAL_SECONDS = _EnvironmentVariable(
    "_MLFLOW_MPD_RETRY_INTERVAL_SECONDS", int, 1
)

#: Specifies the minimum file size in bytes to use multipart upload when logging artifacts
#: (default: ``524_288_000`` (500 MB))
MLFLOW_MULTIPART_UPLOAD_MINIMUM_FILE_SIZE = _EnvironmentVariable(
    "MLFLOW_MULTIPART_UPLOAD_MINIMUM_FILE_SIZE", int, 500 * 1024**2
)

#: Specifies the minimum file size in bytes to use multipart download when downloading artifacts
#: (default: ``524_288_000`` (500 MB))
MLFLOW_MULTIPART_DOWNLOAD_MINIMUM_FILE_SIZE = _EnvironmentVariable(
    "MLFLOW_MULTIPART_DOWNLOAD_MINIMUM_FILE_SIZE", int, 500 * 1024**2
)

#: Specifies the chunk size in bytes to use when performing multipart upload
#: (default: ``104_857_60`` (10 MB))
MLFLOW_MULTIPART_UPLOAD_CHUNK_SIZE = _EnvironmentVariable(
    "MLFLOW_MULTIPART_UPLOAD_CHUNK_SIZE", int, 10 * 1024**2
)

#: Specifies the chunk size in bytes to use when performing multipart download
#: (default: ``104_857_600`` (100 MB))
MLFLOW_MULTIPART_DOWNLOAD_CHUNK_SIZE = _EnvironmentVariable(
    "MLFLOW_MULTIPART_DOWNLOAD_CHUNK_SIZE", int, 100 * 1024**2
)

#: Specifies whether or not to allow the MLflow server to follow redirects when
#: making HTTP requests. If set to False, the server will throw an exception if it
#: encounters a redirect response.
#: (default: ``True``)
MLFLOW_ALLOW_HTTP_REDIRECTS = _BooleanEnvironmentVariable("MLFLOW_ALLOW_HTTP_REDIRECTS", True)

#: Specifies whether client-side MCP tool auto-discovery is enabled.
#: When ``True`` (default), omitting ``tools`` on MCP server version create
#: allows Python client helpers to best-effort scrape the first usable
#: ``server_json.remotes[]`` URL via ``mlflow[mcp]`` before sending the create
#: request. When ``False``, omitted ``tools`` are sent/stored as null unless
#: the caller provides an explicit tools value.
#: (default: ``True``)
MLFLOW_ENABLE_MCP_TOOL_DISCOVERY = _BooleanEnvironmentVariable(
    "MLFLOW_ENABLE_MCP_TOOL_DISCOVERY", True
)

#: Timeout for a SINGLE HTTP request to a deployment endpoint (in seconds).
#: This controls how long ONE individual predict/predict_stream request can take before timing out.
#: If your model inference takes longer than this (e.g., long-running agent queries that take
#: several minutes), you MUST increase this value to allow the single request to complete.
#: For example, if your longest query takes 5 minutes, set this to at least 300 seconds.
#: Used within the `predict` and `predict_stream` APIs.
#: (default: ``120``)
MLFLOW_DEPLOYMENT_PREDICT_TIMEOUT = _EnvironmentVariable(
    "MLFLOW_DEPLOYMENT_PREDICT_TIMEOUT", int, 120
)

#: TOTAL time limit for ALL retry attempts combined (in seconds).
#: This controls how long the client will keep retrying failed requests across ALL attempts
#: before giving up entirely. This is SEPARATE from MLFLOW_DEPLOYMENT_PREDICT_TIMEOUT, which
#: controls how long a SINGLE request can run, while this variable controls the TOTAL time
#: for ALL retries. For long-running operations that may also experience transient failures,
#: ensure BOTH timeouts are set appropriately. This value should be greater than or equal to
#: MLFLOW_DEPLOYMENT_PREDICT_TIMEOUT.
#: (default: ``600``)
MLFLOW_DEPLOYMENT_PREDICT_TOTAL_TIMEOUT = _EnvironmentVariable(
    "MLFLOW_DEPLOYMENT_PREDICT_TOTAL_TIMEOUT", int, 600
)

MLFLOW_GATEWAY_RATE_LIMITS_STORAGE_URI = _EnvironmentVariable(
    "MLFLOW_GATEWAY_RATE_LIMITS_STORAGE_URI", str, None
)

#: Timeout in seconds for Gateway provider requests before they are treated as timed out.
#: This applies to both gateway provider proxy calls and GenAI judge requests routed through
#: gateway-compatible providers.
#: (default: ``300``)
MLFLOW_GATEWAY_ROUTE_TIMEOUT_SECONDS = _EnvironmentVariable(
    "MLFLOW_GATEWAY_ROUTE_TIMEOUT_SECONDS", int, 300
)

#: If True, the gateway will attempt to resolve API keys from environment variables
#: (``$``-prefixed values). This is only enabled for the legacy YAML-config gateway
#: (``mlflow gateway start``).
#: (default: ``False``)
MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_ENV = _BooleanEnvironmentVariable(
    "MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_ENV", False
)

#: If True, the gateway will attempt to resolve API keys from local file paths.
#: This is only enabled for the legacy YAML-config gateway (``mlflow gateway start``).
#: (default: ``False``)
MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE = _BooleanEnvironmentVariable(
    "MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", False
)

#: How often (in seconds) the gateway budget tracker re-fetches policies from the database.
#: (default: ``600``)
MLFLOW_GATEWAY_BUDGET_REFRESH_INTERVAL = _EnvironmentVariable(
    "MLFLOW_GATEWAY_BUDGET_REFRESH_INTERVAL", int, 600
)

#: Redis URL for the gateway budget tracker. When set, budget tracking uses Redis
#: instead of in-memory storage, enabling shared state across multiple gateway instances.
#: Example: ``redis://localhost:6379/0``
#: (default: ``None`` — uses in-memory tracker)
MLFLOW_GATEWAY_BUDGET_REDIS_URL = _EnvironmentVariable("MLFLOW_GATEWAY_BUDGET_REDIS_URL", str, None)

#: Comma-separated list of provider names that are allowed in the AI Gateway.
#: When set, only these providers will be available for endpoint creation and discovery.
#: All other providers are rejected.
#: Example: ``openai,anthropic,gemini``
#: (default: ``None`` — all providers are allowed)
MLFLOW_GATEWAY_ALLOWED_PROVIDERS = _EnvironmentVariable(
    "MLFLOW_GATEWAY_ALLOWED_PROVIDERS", str, None
)

#: Maximum size in bytes of an AI Gateway request body after decompression.
#: Requests whose decompressed body exceeds this limit are rejected with HTTP 413.
#: This bounds the memory a compressed request can consume, since a small compressed
#: body can expand by several orders of magnitude.
#: (default: ``104857600`` — 100 MB)
MLFLOW_GATEWAY_MAX_DECOMPRESSED_REQUEST_SIZE = _EnvironmentVariable(
    "MLFLOW_GATEWAY_MAX_DECOMPRESSED_REQUEST_SIZE", int, 100 * 1024 * 1024
)

#: Maximum size in bytes of an OTLP trace-ingest request body (``POST /v1/traces``) after
#: decompression. Requests whose decompressed body exceeds this limit are rejected with
#: HTTP 413. This bounds the memory a compressed request can consume, since a small
#: compressed body can expand by several orders of magnitude.
#: (default: ``104857600`` — 100 MB)
MLFLOW_OTLP_MAX_DECOMPRESSED_TRACE_SIZE = _EnvironmentVariable(
    "MLFLOW_OTLP_MAX_DECOMPRESSED_TRACE_SIZE", int, 100 * 1024 * 1024
)

#: Maximum number of spans accepted in a single OTLP trace-ingest request (``POST /v1/traces``).
#: Requests with more spans are rejected with HTTP 413 before any span is converted or stored.
#: (default: ``10000``)
MLFLOW_OTLP_MAX_SPANS_PER_REQUEST = _EnvironmentVariable(
    "MLFLOW_OTLP_MAX_SPANS_PER_REQUEST", int, 10000
)

#: If True, MLflow fluent logging APIs, e.g., `mlflow.log_metric` will log asynchronously.
MLFLOW_ENABLE_ASYNC_LOGGING = _BooleanEnvironmentVariable("MLFLOW_ENABLE_ASYNC_LOGGING", False)

#: Number of workers in the thread pool used for asynchronous logging, defaults to 10.
MLFLOW_ASYNC_LOGGING_THREADPOOL_SIZE = _EnvironmentVariable(
    "MLFLOW_ASYNC_LOGGING_THREADPOOL_SIZE", int, 10
)

#: Specifies whether or not to have mlflow configure logging on import.
#: If set to True, mlflow will configure ``mlflow.<module_name>`` loggers with
#: logging handlers and formatters.
#: (default: ``True``)
MLFLOW_CONFIGURE_LOGGING = _BooleanEnvironmentVariable("MLFLOW_CONFIGURE_LOGGING", True)

#: If set to True, the following entities will be truncated to their maximum length:
#: - Param value
#: - Tag value
#: If set to False, an exception will be raised if the length of the entity exceeds the maximum
#: length.
#: (default: ``True``)
MLFLOW_TRUNCATE_LONG_VALUES = _BooleanEnvironmentVariable("MLFLOW_TRUNCATE_LONG_VALUES", True)

# Whether to run slow tests with pytest. Default to False in normal runs,
# but set to True in the weekly slow test jobs.
_MLFLOW_RUN_SLOW_TESTS = _BooleanEnvironmentVariable("MLFLOW_RUN_SLOW_TESTS", False)

#: The OpenJDK version to install in the Docker image used for MLflow models.
#: (default: ``11``)
MLFLOW_DOCKER_OPENJDK_VERSION = _EnvironmentVariable("MLFLOW_DOCKER_OPENJDK_VERSION", str, "11")


#: How long a trace can be "in-progress". When this is set to a positive value and a trace is
#: not completed within this time, it will be automatically halted and exported to the specified
#: backend destination with status "ERROR".
MLFLOW_TRACE_TIMEOUT_SECONDS = _EnvironmentVariable("MLFLOW_TRACE_TIMEOUT_SECONDS", int, None)

#: How frequently to check for timed-out traces. For example, if this is set to 10, MLflow will
#: check for timed-out traces every 10 seconds (in a background worker) and halt any traces that
#: have exceeded the timeout. This is only effective if MLFLOW_TRACE_TIMEOUT_SECONDS is set to a
#: positive value.
MLFLOW_TRACE_TIMEOUT_CHECK_INTERVAL_SECONDS = _EnvironmentVariable(
    "MLFLOW_TRACE_TIMEOUT_CHECK_INTERVAL_SECONDS", int, 1
)

# How long a trace can be buffered in-memory at client side before being abandoned.
MLFLOW_TRACE_BUFFER_TTL_SECONDS = _EnvironmentVariable("MLFLOW_TRACE_BUFFER_TTL_SECONDS", int, 3600)

# How many traces to be buffered in-memory at client side before being abandoned.
MLFLOW_TRACE_BUFFER_MAX_SIZE = _EnvironmentVariable("MLFLOW_TRACE_BUFFER_MAX_SIZE", int, 1000)

#: When enabled, automatically extracts base64-encoded multimodal content (images, audio) from
#: span inputs/outputs and stores them as separate trace attachments. This keeps trace JSON
#: lightweight while preserving the binary content as downloadable artifacts.
#: (default: ``True``)
MLFLOW_TRACE_EXTRACT_ATTACHMENTS = _BooleanEnvironmentVariable(
    "MLFLOW_TRACE_EXTRACT_ATTACHMENTS", True
)

#: Maximum size in bytes for a single trace attachment. When set, attachments
#: exceeding this limit are discarded and replaced with an error message.
#: Only applies to trace attachments, not artifact uploads.
#: (default: unset — no limit)
MLFLOW_TRACE_MAX_ATTACHMENT_SIZE = _EnvironmentVariable(
    "MLFLOW_TRACE_MAX_ATTACHMENT_SIZE", int, None
)

#: Maximum number of prompt versions to cache in the LRU cache for _load_prompt_version_cached.
#: This cache improves performance by avoiding repeated network calls for the same prompt version.
#: (default: ``128``)
MLFLOW_PROMPT_CACHE_MAX_SIZE = _EnvironmentVariable("MLFLOW_PROMPT_CACHE_MAX_SIZE", int, 128)

#: Time-to-live in seconds for cached Alias-based prompts, e.g., "prompts:/name@latest", in the
#: prompt cache. After this time, cached prompts will be considered stale and refreshed on next
#: access. Set to 0 to disable caching entirely. (default: ``60``)
MLFLOW_ALIAS_PROMPT_CACHE_TTL_SECONDS = _EnvironmentVariable(
    "MLFLOW_ALIAS_PROMPT_CACHE_TTL_SECONDS", float, 60
)

#: Time-to-live in seconds for cached version-based prompts, e.g., "prompts:/name/version", in the
#: prompt cache. After this time, cached prompts will be considered stale and refreshed on next
#: access. Set to 0 to disable caching entirely. (default: ``float("inf")``, infinite TTL)
MLFLOW_VERSION_PROMPT_CACHE_TTL_SECONDS = _EnvironmentVariable(
    "MLFLOW_VERSION_PROMPT_CACHE_TTL_SECONDS", float, float("inf")
)


#: Private configuration option.
#: Enables the ability to catch exceptions within MLflow evaluate for classification models
#: where a class imbalance due to a missing target class would raise an error in the
#: underlying metrology modules (scikit-learn). If set to True, specific exceptions will be
#: caught, alerted via the warnings module, and evaluation will resume.
#: (default: ``False``)
_MLFLOW_EVALUATE_SUPPRESS_CLASSIFICATION_ERRORS = _BooleanEnvironmentVariable(
    "_MLFLOW_EVALUATE_SUPPRESS_CLASSIFICATION_ERRORS", False
)

#: Maximum number of workers to use for running model prediction and scoring
#: for each row in the dataset passed to the `mlflow.genai.evaluate` function.
#: (default: ``10``)
MLFLOW_GENAI_EVAL_MAX_WORKERS = _EnvironmentVariable("MLFLOW_GENAI_EVAL_MAX_WORKERS", int, 10)

#: Maximum number of concurrent scorer workers to use when running multiple scorers
#: in parallel for each evaluation item. This helps prevent rate limiting errors when
#: using external LLM APIs as judges. The actual number of workers will not exceed
#: the number of scorers being used. When combined with MLFLOW_GENAI_EVAL_MAX_WORKERS,
#: the total concurrent scorer invocations is bounded by the product of both values.
#: Set to 1 to run scorers sequentially. (default: ``10``)
MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS = _EnvironmentVariable(
    "MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS", int, 10
)

#: Maximum predict_fn calls per second during mlflow.genai.evaluate. A token-bucket
#: rate limiter throttles predict_fn invocations across all worker threads.
#: Accepted values: ``auto`` (adaptive rate starting at 10 rps), a positive number
#: (fixed rate), or ``0`` to disable rate limiting. (default: ``auto``)
MLFLOW_GENAI_EVAL_PREDICT_RATE_LIMIT = _EnvironmentVariable(
    "MLFLOW_GENAI_EVAL_PREDICT_RATE_LIMIT", str, "auto"
)

#: Shared scorer budget per second during mlflow.genai.evaluate. A token-bucket
#: rate limiter throttles scorer invocations across all worker threads.
#: Accepted values: ``auto`` (adaptive rate starting at 10 rps), a positive number
#: (fixed rate), or ``0`` to disable. The token bucket allows a one-second burst.
#: When unset, the scorer rate is auto-derived as predict_rate x num_scorers.
#:
#: [Databricks users only] With databricks-agents SDK installed, RetrievalRelevance
#: consumes this budget per judge HTTP attempt including chunk retries, instead of
#: once per scorer invocation. Set
#: ``ENABLE_RETRIEVAL_JUDGE_PER_REQUEST_RATE_LIMITING=false`` to disable per-request limiting.
#: Older SDKs retain per-scorer invocation limits.
#: Other scorers always rate limit by per-scorer invocation.
MLFLOW_GENAI_EVAL_SCORER_RATE_LIMIT = _EnvironmentVariable(
    "MLFLOW_GENAI_EVAL_SCORER_RATE_LIMIT", str, None
)

#: Maximum number of retries for rate-limit (429) errors during evaluate.
#: Applies to both predict_fn and scorer calls. Set to 0 to disable retries.
#: (default: ``3``)
MLFLOW_GENAI_EVAL_MAX_RETRIES = _EnvironmentVariable("MLFLOW_GENAI_EVAL_MAX_RETRIES", int, 3)

#: Maximum number of workers to use for running conversation simulations in parallel.
#: Controls concurrency when simulating multiple test cases and fetching traces.
#: (default: ``10``)
MLFLOW_GENAI_SIMULATOR_MAX_WORKERS = _EnvironmentVariable(
    "MLFLOW_GENAI_SIMULATOR_MAX_WORKERS", int, 10
)

#: Maximum number of worker threads to use for online scoring (both trace-level
#: and session-level scoring). This controls the parallelism when processing multiple traces
#: or sessions concurrently during background online scoring jobs. (default: ``10``)
MLFLOW_ONLINE_SCORING_MAX_WORKER_THREADS = _EnvironmentVariable(
    "MLFLOW_ONLINE_SCORING_MAX_WORKER_THREADS", int, 10
)

#: Maximum number of parallel threads to use for LLM calls during optimization (e.g., MemAlign).
#: Increasing this value can speed up alignment when processing
#: many feedback examples, but may increase API rate limit errors. (default: ``8``)
MLFLOW_GENAI_OPTIMIZE_MAX_WORKERS = _EnvironmentVariable(
    "MLFLOW_GENAI_OPTIMIZE_MAX_WORKERS", int, 8
)

#: Default LLM judge model URI used by built-in judges and scorers (e.g.
#: ``Guidelines``, ``Safety``) when no ``model`` is passed explicitly. When unset,
#: MLflow falls back to the Databricks managed judge on Databricks tracking URIs
#: and ``openai:/gpt-6-luna`` otherwise. Set this to point every default judge
#: at a single model URI, e.g. ``openai:/gpt-5-mini``. (default: unset)
MLFLOW_GENAI_JUDGE_DEFAULT_MODEL = _EnvironmentVariable(
    "MLFLOW_GENAI_JUDGE_DEFAULT_MODEL", str, None
)

#: Base URL for the judge model endpoint used by the ``sap-ai-core:/`` provider.
#: Supports both ``http://`` (for egress-gateway routing) and ``https://``.
#: Aligns with the ``base_url`` parameter on ``mlflow.genai.make_judge``.
#: Example: ``http://egress-gw.cluster.local/v2/inference/deployments/<id>/chat/completions``
#: Required when using ``sap-ai-core:/<model>`` as the judge model URI. (default: unset)
MLFLOW_GENAI_JUDGE_BASE_URL = _EnvironmentVariable("MLFLOW_GENAI_JUDGE_BASE_URL", str, None)


#: Skip trace validation during GenAI evaluation. By default (False), MLflow will validate if
#: the given predict function generates a valid trace, and otherwise wraps it with @mlflow.trace
#: decorator to make sure a trace is generated. This validation requires running a single
#: prediction. When you are sure that the predict function generates a trace, set this to True
#: to skip the validation and save the time of running a single prediction.
MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION = _BooleanEnvironmentVariable(
    "MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION", False
)

#: Enable tracing for evaluation scorers. By default (False), MLflow will not trace the scorer
#: function calls. To trace the scorer functions for debugging purpose, set this to True.
MLFLOW_GENAI_EVAL_ENABLE_SCORER_TRACING = _BooleanEnvironmentVariable(
    "MLFLOW_GENAI_EVAL_ENABLE_SCORER_TRACING", False
)

#: Timeout in seconds for async predict functions in mlflow.genai.evaluate. When an async
#: function is passed as predict_fn, it will be wrapped with asyncio.run() with this timeout.
#: (default: ``300``)
MLFLOW_GENAI_EVAL_ASYNC_TIMEOUT = _EnvironmentVariable("MLFLOW_GENAI_EVAL_ASYNC_TIMEOUT", int, 300)

#: Timeout in seconds for LLM calls during mlflow.genai.evaluate. When an LLM is used as a scorer.
#: This controls how long to wait for an LLM response before timing out.
#: (default: ``60``)
MLFLOW_GENAI_EVAL_LLM_TIMEOUT = _EnvironmentVariable("MLFLOW_GENAI_EVAL_LLM_TIMEOUT", int, 60)

#: Number of sessions (or individual traces when no session metadata exists) to sample
#: for the triage phase of ``mlflow.genai.discover_issues()``. (default: ``100``)
MLFLOW_GENAI_DISCOVERY_TRIAGE_SAMPLE_SIZE = _EnvironmentVariable(
    "MLFLOW_GENAI_DISCOVERY_TRIAGE_SAMPLE_SIZE", int, 100
)

#: Whether to warn (default) or raise (opt-in) for unresolvable requirements inference for
#: a model's dependency inference. If set to True, an exception will be raised if requirements
#: inference or the process of capturing imported modules encounters any errors.
MLFLOW_REQUIREMENTS_INFERENCE_RAISE_ERRORS = _BooleanEnvironmentVariable(
    "MLFLOW_REQUIREMENTS_INFERENCE_RAISE_ERRORS", False
)

# How many traces to display in Databricks Notebooks
MLFLOW_MAX_TRACES_TO_DISPLAY_IN_NOTEBOOK = _EnvironmentVariable(
    "MLFLOW_MAX_TRACES_TO_DISPLAY_IN_NOTEBOOK", int, 10
)

#: Override the base URL used for the notebook trace iframe renderer.
#: This is useful when the tracking URI is only reachable inside a container
#: network (e.g. http://mlflow:5000) but the browser must load assets from a
#: host-reachable URL (e.g. http://localhost:5000).
#: (default: ``None``)
MLFLOW_NOTEBOOK_TRACE_RENDERER_BASE_URL = _EnvironmentVariable(
    "MLFLOW_NOTEBOOK_TRACE_RENDERER_BASE_URL", str, None
)

#: Specifies the sampling ratio for traces. Value should be between 0.0 and 1.0.
#: A value of 1.0 means all traces are sampled (default behavior).
#: A value of 0.5 means 50% of traces are sampled.
#: A value of 0.0 means no traces are sampled.
#: (default: ``1.0``)
MLFLOW_TRACE_SAMPLING_RATIO = _EnvironmentVariable("MLFLOW_TRACE_SAMPLING_RATIO", float, 1.0)

#: When OTel export is configured and this is set to true, MLflow will write spans to BOTH
#: MLflow Tracking Server and OpenTelemetry Collector. When false (default), OTel export
#: replaces MLflow export.
#: (default: ``False``)
MLFLOW_TRACE_ENABLE_OTLP_DUAL_EXPORT = _BooleanEnvironmentVariable(
    "MLFLOW_TRACE_ENABLE_OTLP_DUAL_EXPORT", False
)

#: Controls whether MLflow should export traces to OTLP endpoint when
#: OTEL_EXPORTER_OTLP_TRACES_ENDPOINT is set. This allows users to disable MLflow's OTLP
#: export even when the OTEL endpoint is configured for other telemetry clients.
#: (default: ``True``)
MLFLOW_ENABLE_OTLP_EXPORTER = _BooleanEnvironmentVariable("MLFLOW_ENABLE_OTLP_EXPORTER", True)

#: By default, MLflow uses an isolated TracerProvider instance to generate traces, instead of the
#: OpenTelemetry's singleton TracerProvider. Set this to False to let MLflow share the same OTel
# TracerProvider and allow mixing MLflow SDK and Otel SDK to generate a single trace.
#: (default: ``True``)
MLFLOW_USE_DEFAULT_TRACER_PROVIDER = _BooleanEnvironmentVariable(
    "MLFLOW_USE_DEFAULT_TRACER_PROVIDER", True
)

#: When ``True`` (and MLflow is in isolated tracer provider mode, i.e.
#: ``MLFLOW_USE_DEFAULT_TRACER_PROVIDER=True``), MLflow also propagates its active span into the
#: process-global OpenTelemetry context. This lets pure-OpenTelemetry libraries (e.g.
#: strands-agents, LangChain, LlamaIndex) that read the global OTel context via
#: ``opentelemetry.trace.get_current_span()`` nest their spans under an MLflow span created with
#: ``@mlflow.trace`` or ``mlflow.start_span()``.
#:
#: .. warning::
#:     Enabling this makes MLflow's active span visible to *all* OpenTelemetry instrumentation
#:     in the process (e.g. FastAPI, ``requests``), which reduces the isolation that isolated
#:     tracer provider mode normally provides. Leave this disabled unless you need pure-OTel
#:     libraries to nest under MLflow spans. It has no effect in unified mode
#:     (``MLFLOW_USE_DEFAULT_TRACER_PROVIDER=False``), where the global context is used already.
#:
#: (default: ``False``)
MLFLOW_TRACE_PROPAGATE_TO_OTEL_CONTEXT = _BooleanEnvironmentVariable(
    "MLFLOW_TRACE_PROPAGATE_TO_OTEL_CONTEXT", False
)

#: When set to ``True``, MLflow uses a private ``random.Random`` instance for trace/span ID
#: generation, making it immune to ``random.seed()`` calls in user code.  Enable this when
#: ``random.seed()`` causes duplicate trace/span ID errors.
#:
#: .. note::
#:     In global-provider mode (``MLFLOW_USE_DEFAULT_TRACER_PROVIDER=false``), if an existing
#:     ``TracerProvider`` is detected, setting ``MLFLOW_TRACE_USE_ISOLATED_RANDOM_ID_GENERATOR``
#:     does not take effect.
#:
#: (default: ``False``)
MLFLOW_TRACE_USE_ISOLATED_RANDOM_ID_GENERATOR = _BooleanEnvironmentVariable(
    "MLFLOW_TRACE_USE_ISOLATED_RANDOM_ID_GENERATOR", False
)

#: When set to "true", MLflow translates span attributes from mlflow.* format
#: to OpenTelemetry GenAI Semantic Convention format before OTLP export.
#: (default: ``False``)
MLFLOW_ENABLE_OTEL_GENAI_SEMCONV = _BooleanEnvironmentVariable(
    "MLFLOW_ENABLE_OTEL_GENAI_SEMCONV", False
)

# Default addressing style to use for boto client
MLFLOW_BOTO_CLIENT_ADDRESSING_STYLE = _EnvironmentVariable(
    "MLFLOW_BOTO_CLIENT_ADDRESSING_STYLE", str, "auto"
)

#: Specify the timeout in seconds for Databricks endpoint HTTP request retries.
MLFLOW_DATABRICKS_ENDPOINT_HTTP_RETRY_TIMEOUT = _EnvironmentVariable(
    "MLFLOW_DATABRICKS_ENDPOINT_HTTP_RETRY_TIMEOUT", int, 500
)

#: Specifies how long, in seconds, registering a model whose weights are in a Unity Catalog volume
#: (``volume_artifacts_path`` in its metadata) waits for Databricks Model Serving staging to copy
#: the weights into the model version before it gives up.
#: (default: ``7200``)
MLFLOW_DATABRICKS_VOLUME_WEIGHTS_STAGING_TIMEOUT = _EnvironmentVariable(
    "MLFLOW_DATABRICKS_VOLUME_WEIGHTS_STAGING_TIMEOUT", int, 7200
)

#: Specifies the number of connection pools to cache in urllib3. This environment variable sets the
#: `pool_connections` parameter in the `requests.adapters.HTTPAdapter` constructor. By adjusting
#: this variable, users can enhance the concurrency of HTTP requests made by MLflow.
MLFLOW_HTTP_POOL_CONNECTIONS = _EnvironmentVariable("MLFLOW_HTTP_POOL_CONNECTIONS", int, 10)

#: Specifies the maximum number of connections to keep in the HTTP connection pool. This environment
#: variable sets the `pool_maxsize` parameter in the `requests.adapters.HTTPAdapter` constructor.
#: By adjusting this variable, users can enhance the concurrency of HTTP requests made by MLflow.
MLFLOW_HTTP_POOL_MAXSIZE = _EnvironmentVariable("MLFLOW_HTTP_POOL_MAXSIZE", int, 10)

#: Whether to enable TCP keepalive on HTTP connections. When enabled, keepalive probes detect
#: stale/dead connections faster than waiting for the default TCP timeout (e.g., 120 seconds).
#: (default: ``True``)
MLFLOW_HTTP_TCP_KEEPALIVE = _BooleanEnvironmentVariable("MLFLOW_HTTP_TCP_KEEPALIVE", True)

#: Time in seconds a connection must be idle before TCP keepalive probes are sent.
#: Only effective when ``MLFLOW_HTTP_TCP_KEEPALIVE`` is enabled.
#: (default: ``30``)
MLFLOW_HTTP_TCP_KEEPALIVE_IDLE = _EnvironmentVariable("MLFLOW_HTTP_TCP_KEEPALIVE_IDLE", int, 30)

#: Interval in seconds between TCP keepalive probes.
#: Only effective when ``MLFLOW_HTTP_TCP_KEEPALIVE`` is enabled.
#: (default: ``10``)
MLFLOW_HTTP_TCP_KEEPALIVE_INTERVAL = _EnvironmentVariable(
    "MLFLOW_HTTP_TCP_KEEPALIVE_INTERVAL", int, 10
)

#: Number of failed TCP keepalive probes before the connection is considered dead.
#: Only effective when ``MLFLOW_HTTP_TCP_KEEPALIVE`` is enabled.
#: (default: ``3``)
MLFLOW_HTTP_TCP_KEEPALIVE_COUNT = _EnvironmentVariable("MLFLOW_HTTP_TCP_KEEPALIVE_COUNT", int, 3)

#: (Deprecated) Enable Unity Catalog integration for MLflow AI Gateway.
#: This feature is deprecated and will be removed in a future release.
#: (default: ``False``)
MLFLOW_ENABLE_UC_FUNCTIONS = _BooleanEnvironmentVariable("MLFLOW_ENABLE_UC_FUNCTIONS", False)

#: Specifies the length of time in seconds for the asynchronous logging thread to wait before
#: logging a batch.
MLFLOW_ASYNC_LOGGING_BUFFERING_SECONDS = _EnvironmentVariable(
    "MLFLOW_ASYNC_LOGGING_BUFFERING_SECONDS", int, None
)

#: Whether to enable Databricks SDK. If true, MLflow uses databricks-sdk to send HTTP requests
#: to Databricks endpoint, otherwise MLflow uses ``requests`` library to send HTTP requests
#: to Databricks endpoint. Note that if you want to use OAuth authentication, you have to
#: set this environment variable to true.
#: (default: ``True``)
MLFLOW_ENABLE_DB_SDK = _BooleanEnvironmentVariable("MLFLOW_ENABLE_DB_SDK", True)

#: A flag that's set to 'true' in the child process for capturing modules.
_MLFLOW_IN_CAPTURE_MODULE_PROCESS = _BooleanEnvironmentVariable(
    "MLFLOW_IN_CAPTURE_MODULE_PROCESS", False
)

#: Use DatabricksSDKModelsArtifactRepository when registering and loading models to and from
#: Databricks UC. This is required for SEG(Secure Egress Gateway) enabled workspaces and helps
#: eliminate models exfiltration risk associated with temporary scoped token generation used in
#: existing model artifact repo classes.
MLFLOW_USE_DATABRICKS_SDK_MODEL_ARTIFACTS_REPO_FOR_UC = _BooleanEnvironmentVariable(
    "MLFLOW_USE_DATABRICKS_SDK_MODEL_ARTIFACTS_REPO_FOR_UC", False
)

#: Disable Databricks SDK for run artifacts. We enable this by default since we want to
#: use Databricks SDK for run artifacts in most cases, but this gives us a way to disable
#: it for certain cases if needed.
MLFLOW_DISABLE_DATABRICKS_SDK_FOR_RUN_ARTIFACTS = _BooleanEnvironmentVariable(
    "MLFLOW_DISABLE_DATABRICKS_SDK_FOR_RUN_ARTIFACTS", False
)

#: Skip signature validation check when migrating model versions from Databricks Workspace
#: Model Registry to Databricks Unity Catalog Model Registry.
#: (default: ``False``)
MLFLOW_SKIP_SIGNATURE_CHECK_FOR_UC_REGISTRY_MIGRATION = _BooleanEnvironmentVariable(
    "MLFLOW_SKIP_SIGNATURE_CHECK_FOR_UC_REGISTRY_MIGRATION", False
)

# Specifies the model environment archive file downloading path when using
# ``mlflow.pyfunc.spark_udf``. (default: ``None``)
MLFLOW_MODEL_ENV_DOWNLOADING_TEMP_DIR = _EnvironmentVariable(
    "MLFLOW_MODEL_ENV_DOWNLOADING_TEMP_DIR", str, None
)

# Temporary workaround: on Databricks Serverless, artifacts uploaded via spark.addArtifact
# may not be visible inside the UDF executor sandbox. Set to True to skip the addArtifact
# path and let each executor fetch the model directly from the artifact store instead.
# Once the Serverless platform fixes the sandbox visibility issue, this flag can be removed.
# (default: ``False``)
_MLFLOW_SPARK_UDF_SERVERLESS_SKIP_DBCONNECT_ARTIFACT = _BooleanEnvironmentVariable(
    "_MLFLOW_SPARK_UDF_SERVERLESS_SKIP_DBCONNECT_ARTIFACT", False
)

# Specifies whether to log environment variable names used during model logging.
MLFLOW_RECORD_ENV_VARS_IN_MODEL_LOGGING = _BooleanEnvironmentVariable(
    "MLFLOW_RECORD_ENV_VARS_IN_MODEL_LOGGING", True
)

#: Specifies the artifact compression method used when logging a model
#: allowed values are "lzma", "bzip2" and "gzip"
#: (default: ``None``, indicating no compression)
MLFLOW_LOG_MODEL_COMPRESSION = _EnvironmentVariable("MLFLOW_LOG_MODEL_COMPRESSION", str, None)


# Specifies whether to convert a {"messages": [{"role": "...", "content": "..."}]} input
# to a List[BaseMessage] object when invoking a PyFunc model saved with langchain flavor.
# This takes precedence over the default behavior of trying such conversion if the model
# is not an AgentExecutor and the input schema doesn't contain a 'messages' field.
MLFLOW_CONVERT_MESSAGES_DICT_FOR_LANGCHAIN = _BooleanEnvironmentVariable(
    "MLFLOW_CONVERT_MESSAGES_DICT_FOR_LANGCHAIN", None
)

#: A boolean flag which enables additional functionality in Python tests for GO backend.
_MLFLOW_GO_STORE_TESTING = _BooleanEnvironmentVariable("MLFLOW_GO_STORE_TESTING", False)

# Specifies whether the current environment is a serving environment.
# This should only be used internally by MLflow to add some additional logic when running in a
# serving environment.
_MLFLOW_IS_IN_SERVING_ENVIRONMENT = _BooleanEnvironmentVariable(
    "_MLFLOW_IS_IN_SERVING_ENVIRONMENT", None
)

#: Secret key for the Flask app. This is necessary for enabling CSRF protection
#: in the UI signup page when running the app with basic authentication enabled
MLFLOW_FLASK_SERVER_SECRET_KEY = _EnvironmentVariable("MLFLOW_FLASK_SERVER_SECRET_KEY", str, None)

#: (MLflow 3.5.0+) Comma-separated list of allowed CORS origins for the MLflow server.
#: Example: "http://localhost:3000,https://app.example.com"
#: Use "*" to allow ALL origins (DANGEROUS - only use for development!).
#: (default: ``None`` - localhost origins only)
MLFLOW_SERVER_CORS_ALLOWED_ORIGINS = _EnvironmentVariable(
    "MLFLOW_SERVER_CORS_ALLOWED_ORIGINS", str, None
)

#: (MLflow 3.5.0+) Comma-separated list of allowed Host headers for the MLflow server.
#: Example: "mlflow.company.com,mlflow.internal:5000"
#: Use "*" to allow ALL hosts (not recommended for production).
#: If not set, defaults to localhost variants and private IP ranges.
#: (default: ``None`` - localhost and private IP ranges)
MLFLOW_SERVER_ALLOWED_HOSTS = _EnvironmentVariable("MLFLOW_SERVER_ALLOWED_HOSTS", str, None)

#: (MLflow 3.5.0+) Disable all security middleware (DANGEROUS - only use for testing!).
#: Set to "true" to disable security headers, CORS protection, and host validation.
#: (default: ``"false"``)
MLFLOW_SERVER_DISABLE_SECURITY_MIDDLEWARE = _EnvironmentVariable(
    "MLFLOW_SERVER_DISABLE_SECURITY_MIDDLEWARE", str, "false"
)

#: (MLflow 3.5.0+) X-Frame-Options header value for clickjacking protection.
#: Options: "SAMEORIGIN" (default), "DENY", or "NONE" (disable).
#: Set to "NONE" to allow embedding MLflow UI in iframes from different origins.
#: (default: ``"SAMEORIGIN"``)
MLFLOW_SERVER_X_FRAME_OPTIONS = _EnvironmentVariable(
    "MLFLOW_SERVER_X_FRAME_OPTIONS", str, "SAMEORIGIN"
)

#: Deny (403) authenticated requests to routes with no authorization decision in the
#: built-in basic-auth app (fail-closed). On by default; set to ``False`` to restore the
#: previous fail-open behavior. (default: ``True``)
MLFLOW_BASIC_AUTH_FAIL_CLOSED = _BooleanEnvironmentVariable("MLFLOW_BASIC_AUTH_FAIL_CLOSED", True)

#: Specifies the max length (in chars) of an experiment's artifact location.
#: The default is 2048.
MLFLOW_ARTIFACT_LOCATION_MAX_LENGTH = _EnvironmentVariable(
    "MLFLOW_ARTIFACT_LOCATION_MAX_LENGTH", int, 2048
)

#: Path to SSL CA certificate file for MySQL connections
#: Used when creating a SQLAlchemy engine for MySQL
#: (default: ``None``)
MLFLOW_MYSQL_SSL_CA = _EnvironmentVariable("MLFLOW_MYSQL_SSL_CA", str, None)

#: Path to SSL certificate file for MySQL connections
#: Used when creating a SQLAlchemy engine for MySQL
#: (default: ``None``)
MLFLOW_MYSQL_SSL_CERT = _EnvironmentVariable("MLFLOW_MYSQL_SSL_CERT", str, None)

#: Path to SSL key file for MySQL connections
#: Used when creating a SQLAlchemy engine for MySQL
#: (default: ``None``)
MLFLOW_MYSQL_SSL_KEY = _EnvironmentVariable("MLFLOW_MYSQL_SSL_KEY", str, None)

#: Specifies the Databricks traffic ID to inject as x-databricks-traffic-id header
#: in HTTP requests to Databricks endpoints
#: (default: ``None``)
_MLFLOW_DATABRICKS_TRAFFIC_ID = _EnvironmentVariable("MLFLOW_DATABRICKS_TRAFFIC_ID", str, None)

#######################################################################################
# Tracing
#######################################################################################

#: Specifies whether to enable async trace logging to Databricks Tracing Server.
#: Default: ``True``.
MLFLOW_ENABLE_ASYNC_TRACE_LOGGING = _BooleanEnvironmentVariable(
    "MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", True
)

#: Maximum number of worker threads to use for async trace logging.
#: (default: ``10``)
MLFLOW_ASYNC_TRACE_LOGGING_MAX_WORKERS = _EnvironmentVariable(
    "MLFLOW_ASYNC_TRACE_LOGGING_MAX_WORKERS", int, 10
)

#: Maximum number of worker threads for deleting archived trace payloads. Must be positive.
#: (default: ``8``)
MLFLOW_TRACE_DELETE_MAX_WORKERS = _EnvironmentVariable("MLFLOW_TRACE_DELETE_MAX_WORKERS", int, 8)

#: Maximum number of export tasks to queue for async trace logging.
#: When the queue is full, new export tasks will be dropped.
#: (default: ``1000``)
MLFLOW_ASYNC_TRACE_LOGGING_MAX_QUEUE_SIZE = _EnvironmentVariable(
    "MLFLOW_ASYNC_TRACE_LOGGING_MAX_QUEUE_SIZE", int, 1000
)

#: Maximum number of spans to export in a single batch. When set to larger than 1, MLflow will
#: export spans in batches. This must be used together with `MLFLOW_ENABLE_ASYNC_TRACE_LOGGING`
#: set to true (default).
#: Note: This setting applies when the trace destination is an MLflow experiment and
#: ``MLFLOW_USE_BATCH_SPAN_PROCESSOR`` is enabled (default), and when it is a Unity Catalog
#: location.
#: (default: ``5`` - based on internal benchmarking results)
MLFLOW_ASYNC_TRACE_LOGGING_MAX_SPAN_BATCH_SIZE = _EnvironmentVariable(
    "MLFLOW_ASYNC_TRACE_LOGGING_MAX_SPAN_BATCH_SIZE", int, 5
)

#: Maximum interval in milliseconds between two batches. When the interval is reached,
#: MLflow will export the spans in the current batch regardless of the batch size.
#: This interval only applies when the max batch size is set to larger than 1.
#: Note: This setting applies when the trace destination is an MLflow experiment and
#: ``MLFLOW_USE_BATCH_SPAN_PROCESSOR`` is enabled (default), and when it is a Unity Catalog
#: location.
#: (default: ``5000`` = 5 seconds)
MLFLOW_ASYNC_TRACE_LOGGING_MAX_INTERVAL_MILLIS = _EnvironmentVariable(
    "MLFLOW_ASYNC_TRACE_LOGGING_MAX_INTERVAL_MILLIS", int, 5000
)

#: Timeout seconds for retrying trace logging.
#: (default: ``500``)
MLFLOW_ASYNC_TRACE_LOGGING_RETRY_TIMEOUT = _EnvironmentVariable(
    "MLFLOW_ASYNC_TRACE_LOGGING_RETRY_TIMEOUT", int, 500
)

#: Maximum number of seconds ``mlflow.get_trace`` will retry an OTel trace lookup while the trace
#: has not yet propagated to the backend. The retry loop honors this as a hard deadline.
#: (default: ``15``)
MLFLOW_GET_TRACE_OTEL_RETRY_TIMEOUT_SECONDS = _EnvironmentVariable(
    "MLFLOW_GET_TRACE_OTEL_RETRY_TIMEOUT_SECONDS", int, 15
)

#: Initial sleep, in seconds, before the first OTel trace lookup retry. Subsequent intervals
#: double until capped by ``MLFLOW_GET_TRACE_OTEL_MAX_RETRY_INTERVAL_SECONDS``.
#: (default: ``2.0``)
MLFLOW_GET_TRACE_OTEL_INITIAL_RETRY_INTERVAL_SECONDS = _EnvironmentVariable(
    "MLFLOW_GET_TRACE_OTEL_INITIAL_RETRY_INTERVAL_SECONDS", float, 2.0
)

#: Maximum sleep, in seconds, between two consecutive OTel trace lookup retries. The interval
#: grows exponentially from ``MLFLOW_GET_TRACE_OTEL_INITIAL_RETRY_INTERVAL_SECONDS`` and is capped
#: to this value.
#: (default: ``8.0``)
MLFLOW_GET_TRACE_OTEL_MAX_RETRY_INTERVAL_SECONDS = _EnvironmentVariable(
    "MLFLOW_GET_TRACE_OTEL_MAX_RETRY_INTERVAL_SECONDS", float, 8.0
)

#: Specifies the SQL warehouse ID to use for tracing with Databricks backend.
#: (default: ``None``)
MLFLOW_TRACING_SQL_WAREHOUSE_ID = _EnvironmentVariable("MLFLOW_TRACING_SQL_WAREHOUSE_ID", str, None)

#: When ``True``, MLflow verifies that the SQL warehouse referenced by
#: ``MLFLOW_TRACING_SQL_WAREHOUSE_ID`` is running before making V4/V5 MLflow tracing API calls that
#: require it, and starts it and waits for it to reach the ``RUNNING`` state if not.
#: (default: ``True``)
MLFLOW_SQL_WAREHOUSE_AUTO_START = _BooleanEnvironmentVariable(
    "MLFLOW_SQL_WAREHOUSE_AUTO_START", True
)

#: Maximum number of seconds MLflow waits for the SQL warehouse to reach the ``RUNNING`` state
#: when auto-starting it. Applies only when ``MLFLOW_SQL_WAREHOUSE_AUTO_START`` is enabled.
#: (default: ``1200``)
MLFLOW_SQL_WAREHOUSE_AUTO_START_TIMEOUT_SECONDS = _EnvironmentVariable(
    "MLFLOW_SQL_WAREHOUSE_AUTO_START_TIMEOUT_SECONDS", int, 1200
)

#: Specifies the location to send traces to. This can be either an MLflow experiment ID or a
#: Databricks Unity Catalog (UC) schema (format: `<catalog_name>.<schema_name>`).
#: (default: ``None`` (an active MLflow experiment will be used))
MLFLOW_TRACING_DESTINATION = _EnvironmentVariable("MLFLOW_TRACING_DESTINATION", str, None)

#: When set to ``True``, use OTel BatchSpanProcessor to export spans in a background thread
#: instead of inline during on_end. This decouples trace export from request handling under
#: concurrent load. Takes effect when the trace destination is an MLflow experiment and async
#: trace logging is active (i.e. when ``MLFLOW_ENABLE_ASYNC_TRACE_LOGGING`` is ``True``, which is
#: the default for OSS MLflow and Databricks non-notebook workloads).
#: (default: ``True``)
MLFLOW_USE_BATCH_SPAN_PROCESSOR = _BooleanEnvironmentVariable(
    "MLFLOW_USE_BATCH_SPAN_PROCESSOR", True
)


#######################################################################################
# Model Logging
#######################################################################################

#: The default active LoggedModel ID. Traces created while this variable is set (unless overridden,
#: e.g., by the `set_active_model()` API) will be associated with this LoggedModel ID.
#: (default: ``None``)
MLFLOW_ACTIVE_MODEL_ID = _EnvironmentVariable("MLFLOW_ACTIVE_MODEL_ID", str, None)

#: Legacy environment variable for setting the default active LoggedModel ID.
#: This should only by used by MLflow internally. Users should use the
#: public `MLFLOW_ACTIVE_MODEL_ID` environment variable or the `set_active_model`
#: API to set the active LoggedModel, and should not set this environment variable directly.
#: (default: ``None``)
_MLFLOW_ACTIVE_MODEL_ID = _EnvironmentVariable("_MLFLOW_ACTIVE_MODEL_ID", str, None)

#: Maximum number of parameters to include in the initial CreateLoggedModel request.
#: Additional parameters will be logged in separate requests.
#: (default: ``100``)
_MLFLOW_CREATE_LOGGED_MODEL_PARAMS_BATCH_SIZE = _EnvironmentVariable(
    "_MLFLOW_CREATE_LOGGED_MODEL_PARAMS_BATCH_SIZE", int, 100
)


#: Maximum number of parameters to include in each batch when logging parameters
#: for a logged model.
#: (default: ``100``)
_MLFLOW_LOG_LOGGED_MODEL_PARAMS_BATCH_SIZE = _EnvironmentVariable(
    "_MLFLOW_LOG_LOGGED_MODEL_PARAMS_BATCH_SIZE", int, 100
)

#: A boolean flag that enables printing URLs for logged and registered models when
#: they are created.
#: (default: ``True``)
MLFLOW_PRINT_MODEL_URLS_ON_CREATION = _BooleanEnvironmentVariable(
    "MLFLOW_PRINT_MODEL_URLS_ON_CREATION", True
)

#: Maximum number of threads to use when downloading traces during search operations.
#: (default: ``max(32, (# of system CPUs * 4)``)
MLFLOW_SEARCH_TRACES_MAX_THREADS = _EnvironmentVariable(
    # Threads used to download traces during search are network IO-bound (waiting for downloads)
    # rather than CPU-bound, so we want more threads than CPU cores
    "MLFLOW_SEARCH_TRACES_MAX_THREADS",
    int,
    max(32, (os.cpu_count() or 1) * 4),
)

#: Maximum number of traces to fetch in a single BatchGetTraces request during search operations.
#: (default: ``10``)
_MLFLOW_SEARCH_TRACES_MAX_BATCH_SIZE = _EnvironmentVariable(
    "MLFLOW_SEARCH_TRACES_MAX_BATCH_SIZE", int, 10
)

_MLFLOW_DELETE_TRACES_MAX_BATCH_SIZE = _EnvironmentVariable(
    "MLFLOW_DELETE_TRACES_MAX_BATCH_SIZE", int, 100
)

#: Specifies the logging level for MLflow. This can be set to any valid logging level
#: (e.g., "DEBUG", "INFO"). This environment must be set before importing mlflow to take
#: effect. To modify the logging level after importing mlflow, use `importlib.reload(mlflow)`.
#: (default: ``None``).
MLFLOW_LOGGING_LEVEL = _EnvironmentVariable("MLFLOW_LOGGING_LEVEL", str, None)

#: Avoid printing experiment and run url to stdout at run termination
#: (default: ``False``)
MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT = _BooleanEnvironmentVariable(
    "MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", False
)

#: If True, MLflow locks both direct and transitive model dependencies when logging a model.
#: (default: ``False``).
MLFLOW_LOCK_MODEL_DEPENDENCIES = _BooleanEnvironmentVariable(
    "MLFLOW_LOCK_MODEL_DEPENDENCIES", False
)

#: If specified, tracking server rejects model `/mlflow/model-versions/create` requests with
#: a source that does not match the specified regular expression.
#: (default: ``None``).
MLFLOW_CREATE_MODEL_VERSION_SOURCE_VALIDATION_REGEX = _EnvironmentVariable(
    "MLFLOW_CREATE_MODEL_VERSION_SOURCE_VALIDATION_REGEX", str, None
)

#: Maximum number of root fields to include in the MLflow server GraphQL request.
#: (default: ``10``)
MLFLOW_SERVER_GRAPHQL_MAX_ROOT_FIELDS = _EnvironmentVariable(
    "MLFLOW_SERVER_GRAPHQL_MAX_ROOT_FIELDS", int, 10
)

#: Maximum number of aliases to include in the MLflow server GraphQL request.
#: (default: ``10``)
MLFLOW_SERVER_GRAPHQL_MAX_ALIASES = _EnvironmentVariable(
    "MLFLOW_SERVER_GRAPHQL_MAX_ALIASES", int, 10
)


#: Whether to disable schema details in error messages for MLflow schema enforcement.
#: (default: ``False``)
MLFLOW_DISABLE_SCHEMA_DETAILS = _BooleanEnvironmentVariable("MLFLOW_DISABLE_SCHEMA_DETAILS", False)

#: Disable the hint that points a coding agent at the MLflow tracing skill on
#: ``import mlflow``. The hint is only ever emitted when a coding agent is detected.
#: (default: ``False``)
MLFLOW_DISABLE_AGENT_HINT = _BooleanEnvironmentVariable("MLFLOW_DISABLE_AGENT_HINT", False)


def _split_strip(s: str) -> list[str]:
    return [s.strip() for s in s.split(",")]


# Specifies the allowed schemes for MLflow webhook URLs.
# This environment variable is not intended for production use.
_MLFLOW_WEBHOOK_ALLOWED_SCHEMES = _EnvironmentVariable(
    "MLFLOW_WEBHOOK_ALLOWED_SCHEMES", _split_strip, ["https"]
)


#: Allowed schemes for icon URLs.
#: Defaults to ``https``. Set to ``http,https`` for local development.
MLFLOW_ICON_URL_ALLOWED_SCHEMES = _EnvironmentVariable(
    "MLFLOW_ICON_URL_ALLOWED_SCHEMES", _split_strip, ["https"]
)

#: Whether to allow icon URLs that target private or loopback hosts.
#: Intended for local development and testing only.
MLFLOW_ICON_URL_ALLOW_PRIVATE_IPS = _BooleanEnvironmentVariable(
    "MLFLOW_ICON_URL_ALLOW_PRIVATE_IPS", False
)

#: Optional allowlist of domains that icon URLs may target.
#: Supports exact hosts and wildcard patterns like ``*.example.com``.
#: When unset, icon URLs may use any public host allowed by the scheme/private-IP
#: policy.
MLFLOW_ICON_URL_ALLOWED_DOMAINS = _EnvironmentVariable(
    "MLFLOW_ICON_URL_ALLOWED_DOMAINS", _split_strip, None
)

#: Allowed URL schemes for an AI Gateway secret's ``api_base``. Set to ``http,https`` to
#: allow plaintext upstreams. (default: ``https``)
MLFLOW_GATEWAY_API_BASE_ALLOWED_SCHEMES = _EnvironmentVariable(
    "MLFLOW_GATEWAY_API_BASE_ALLOWED_SCHEMES", _split_strip, ["https"]
)

#: Host-addressed artifact URI schemes (``ftp``, ``sftp``, ``hdfs``, ``viewfs``, ``http``,
#: ``https``, ``mlflow-artifacts``, ``r2``, ``b2``, ``abfss``) that the tracking server connects
#: to even when the URI points at a host other than the server's ``--default-artifact-root`` or
#: ``--artifacts-destination``. The artifact repositories for these schemes connect to the host
#: named in the URI, so inside a server process (and its job subprocesses) locations on other
#: hosts are rejected, both when a client submits them and when a stored location is used.
#: Locations on the server's own storage hosts are always accepted. Set to e.g. ``hdfs`` or
#: ``http,https`` when clients legitimately store artifacts on another host. (default: none)
MLFLOW_ALLOWED_HOST_ADDRESSED_ARTIFACT_SCHEMES = _EnvironmentVariable(
    "MLFLOW_ALLOWED_HOST_ADDRESSED_ARTIFACT_SCHEMES", _split_strip, []
)

#: Object-store artifact locations (``s3``, ``gs``, ``wasbs``, ``abfss``, ``r2``, ``b2``) outside
#: the server's ``--default-artifact-root``, ``--artifacts-destination`` and workspace artifact
#: roots that the tracking server accepts for experiments and writes to with its own credentials,
#: as a comma-separated list. Each entry is either a location prefix such as
#: ``s3://team-bucket`` or ``s3://shared-bucket/mlflow``, or a bare scheme such as ``s3`` that
#: allows every location of that scheme. ``abfss``, ``r2`` and ``b2`` locations must also pass
#: the host policy: a location on a host other than the server's configured artifact storage
#: also requires its scheme in ``MLFLOW_ALLOWED_HOST_ADDRESSED_ARTIFACT_SCHEMES``, and allowing a
#: scheme there does not exempt its locations from this policy. The policy also applies to
#: uploads for runs and logged models already stored at a location outside these roots, for
#: example experiments created before upgrading, before ``--default-artifact-root`` was changed,
#: or moved by ``mlflow db move-resources`` from a workspace with a different artifact root. List
#: those locations here to keep uploading to them. Listing and downloading existing artifacts is
#: not restricted. (default: none)
MLFLOW_ALLOWED_ARTIFACT_LOCATIONS = _EnvironmentVariable(
    "MLFLOW_ALLOWED_ARTIFACT_LOCATIONS", _split_strip, []
)

#: Whether an AI Gateway secret's ``api_base`` may target private, loopback or link-local
#: addresses (e.g. cloud metadata at ``169.254.169.254``). When false, such values are
#: rejected on write and again at connect time, on the raw proxy route as well. Set to true
#: for private upstreams such as in-cluster vLLM or Private Link endpoints.
#: (default: ``False``)
MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS = _BooleanEnvironmentVariable(
    "MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS", False
)

#: Specifies the secret key used to encrypt webhook secrets in MLflow.
MLFLOW_WEBHOOK_SECRET_ENCRYPTION_KEY = _EnvironmentVariable(
    "MLFLOW_WEBHOOK_SECRET_ENCRYPTION_KEY", str, None
)

#: Specifies the timeout in seconds for webhook HTTP requests
#: (default: ``30``)
MLFLOW_WEBHOOK_REQUEST_TIMEOUT = _EnvironmentVariable("MLFLOW_WEBHOOK_REQUEST_TIMEOUT", int, 30)

#: Specifies the maximum number of threads for webhook delivery thread pool
#: (default: ``10``)
MLFLOW_WEBHOOK_DELIVERY_MAX_WORKERS = _EnvironmentVariable(
    "MLFLOW_WEBHOOK_DELIVERY_MAX_WORKERS", int, 10
)

#: Specifies the maximum number of retries for webhook HTTP requests
#: (default: ``3``)
MLFLOW_WEBHOOK_REQUEST_MAX_RETRIES = _EnvironmentVariable(
    "MLFLOW_WEBHOOK_REQUEST_MAX_RETRIES", int, 3
)

#: Specifies the TTL in seconds for webhook list cache
#: (default: ``60``)
MLFLOW_WEBHOOK_CACHE_TTL = _EnvironmentVariable("MLFLOW_WEBHOOK_CACHE_TTL", int, 60)

#: Whether to include the authenticated request username as a top-level ``user``
#: field in webhook delivery payloads.
#: (default: ``False``)
MLFLOW_WEBHOOK_INCLUDE_USER = _BooleanEnvironmentVariable("MLFLOW_WEBHOOK_INCLUDE_USER", False)

#: Whether to allow webhook URLs that resolve to private/internal IP addresses.
#: When set to ``true``, SSRF protection is disabled and webhooks can target
#: localhost, private IPs, and cloud metadata endpoints.
#: This should only be enabled for local development. (default: ``false``)
_MLFLOW_WEBHOOK_ALLOW_PRIVATE_IPS = _BooleanEnvironmentVariable(
    "MLFLOW_WEBHOOK_ALLOW_PRIVATE_IPS", False
)

#: Deployment-provided secret that authenticates inbound issue merge webhooks.
MLFLOW_ISSUE_MERGE_WEBHOOK_SECRET = _EnvironmentVariable(
    "MLFLOW_ISSUE_MERGE_WEBHOOK_SECRET", str, None
)

#: HTTPS repository whose merge events can resolve linked issues on this server.
MLFLOW_ISSUE_MERGE_WEBHOOK_REPOSITORY = _EnvironmentVariable(
    "MLFLOW_ISSUE_MERGE_WEBHOOK_REPOSITORY", str, None
)

#: Experiment where the issue merge webhook can resolve linked issues.
MLFLOW_ISSUE_MERGE_WEBHOOK_EXPERIMENT_ID = _EnvironmentVariable(
    "MLFLOW_ISSUE_MERGE_WEBHOOK_EXPERIMENT_ID", int, None
)

#: Workspace for the issue merge webhook on servers with workspaces enabled.
MLFLOW_ISSUE_MERGE_WEBHOOK_WORKSPACE = _EnvironmentVariable(
    "MLFLOW_ISSUE_MERGE_WEBHOOK_WORKSPACE", str, None
)


#: Whether to disable telemetry collection in MLflow. If set to True, no telemetry
#: data will be collected. (default: ``False``)
MLFLOW_DISABLE_TELEMETRY = _BooleanEnvironmentVariable("MLFLOW_DISABLE_TELEMETRY", False)


#: Internal flag to enable telemetry in mlflow tests.
#: (default: ``False``)
_MLFLOW_TESTING_TELEMETRY = _BooleanEnvironmentVariable("_MLFLOW_TESTING_TELEMETRY", False)


#: Internal environment variable to set the telemetry session id when TelemetryClient is initialized
#: This should never be set by users or explicitly.
#: (default: ``None``)
_MLFLOW_TELEMETRY_SESSION_ID = _EnvironmentVariable("_MLFLOW_TELEMETRY_SESSION_ID", str, None)


#: Internal flag to enable telemetry logging
#: (default: ``False``)
_MLFLOW_TELEMETRY_LOGGING = _BooleanEnvironmentVariable("_MLFLOW_TELEMETRY_LOGGING", False)


#: Internal flag to import the Databricks SDK at ``import mlflow`` time inside Databricks, so
#: the telemetry consumer thread never performs a first-time import of it. Set to ``false`` to
#: opt out. Must be set before ``import mlflow`` to take effect.
#: (default: ``True``)
_MLFLOW_TELEMETRY_PRE_WARM_DATABRICKS_SDK = _BooleanEnvironmentVariable(
    "_MLFLOW_TELEMETRY_PRE_WARM_DATABRICKS_SDK", True
)

#: Internal environment variable to indicate which SGI is being used,
#: e.g. "uvicorn" or "gunicorn".
#: This should never be set by users or explicitly.
#: (default: ``None``)
_MLFLOW_SGI_NAME = _EnvironmentVariable("_MLFLOW_SGI_NAME", str, None)

#: Specifies whether to enforce using stdin scoring server in Spark udf.
#: (default: ``True``)
MLFLOW_ENFORCE_STDIN_SCORING_SERVER_FOR_SPARK_UDF = _BooleanEnvironmentVariable(
    "MLFLOW_ENFORCE_STDIN_SCORING_SERVER_FOR_SPARK_UDF", True
)

#: Specifies whether to enable job execution feature for MLflow server.
#: This feature requires "huey" package dependency, and requires MLflow server to configure
#: --backend-store-uri to database URI. If enabled but requirements are not met, the server
#: will start without job execution support and errors will be surfaced at job invocation time.
#: (default: ``True``)
MLFLOW_SERVER_ENABLE_JOB_EXECUTION = _BooleanEnvironmentVariable(
    "MLFLOW_SERVER_ENABLE_JOB_EXECUTION", True
)

#: Specifies whether to run periodic MLflow server jobs from this instance.
#: In a multi-replica deployment, enable this on only one instance to avoid duplicate scheduling.
#: (default: ``True``)
MLFLOW_SERVER_JOB_ENABLE_PERIODIC_TASKS = _BooleanEnvironmentVariable(
    "MLFLOW_SERVER_JOB_ENABLE_PERIODIC_TASKS", True
)

#: Specifies an optional Redis URL for MLflow server job execution.
#: When set, MLflow uses Redis-backed Huey storage instead of local SQLite files.
#: (default: ``None``)
MLFLOW_SERVER_JOB_HUEY_REDIS_URL = _EnvironmentVariable(
    "MLFLOW_SERVER_JOB_HUEY_REDIS_URL", str, None
)

#: Specifies whether to flush stale periodic-task locks when the consumer starts.
#: If unset, this defaults to ``True`` for SQLite and ``False`` for Redis.
#: (default: ``None``)
MLFLOW_SERVER_JOB_FLUSH_PERIODIC_LOCKS_ON_STARTUP = _BooleanEnvironmentVariable(
    "MLFLOW_SERVER_JOB_FLUSH_PERIODIC_LOCKS_ON_STARTUP", None
)

#: Specifies MLflow server job maximum allowed retries for transient errors.
#: (default: ``3``)
MLFLOW_SERVER_JOB_TRANSIENT_ERROR_MAX_RETRIES = _EnvironmentVariable(
    "MLFLOW_SERVER_JOB_TRANSIENT_ERROR_MAX_RETRIES", int, 3
)

#: Specifies MLflow server job retry base delay in seconds for transient errors.
#: The retry uses exponential backoff strategy, retry delay is computed by
#: `delay = min(base_delay * (2 ** (retry_count - 1)), max_delay)`
#: (default: ``15``)
MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_BASE_DELAY = _EnvironmentVariable(
    "MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_BASE_DELAY", int, 15
)

#: Specifies MLflow server job retry maximum delay in seconds for transient errors.
#: The retry uses exponential backoff strategy, retry delay is computed by
#: `delay = min(base_delay * (2 ** (retry_count - 1)), max_delay)`
#: (default: ``60``)
MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_MAX_DELAY = _EnvironmentVariable(
    "MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_MAX_DELAY", int, 60
)

#: Specifies the path to the YAML config file for MLflow server-owned trace archival.
#: (default: ``None``)
MLFLOW_TRACE_ARCHIVAL_CONFIG = _EnvironmentVariable("MLFLOW_TRACE_ARCHIVAL_CONFIG", str, None)

#: Selects a server-side trace store by URI scheme through ``mlflow.trace_stores``.
#: The implementation receives the full URI. When unset, defaults to the resolved tracking URI.
MLFLOW_TRACE_STORE_URI = _EnvironmentVariable("MLFLOW_TRACE_STORE_URI", str, None)

#: Enables opt-in SQL daily rollups for trace analytics. When ``true``, the query planner serves
#: eligible daily aggregate requests from precomputed rollup tables, falling back to the raw path
#: for any day that is not covered. When ``false`` (the default), all trace analytics queries use
#: the raw path. Before disabling an active deployment, remove existing derived rows with
#: ``mlflow db delete-trace-rollups``.
#: (default: ``False``)
MLFLOW_SQL_TRACE_ROLLUPS_ENABLED = _BooleanEnvironmentVariable(
    "MLFLOW_SQL_TRACE_ROLLUPS_ENABLED", False
)

#: Five-field UTC cron expression for the server-owned SQL trace rollup scheduler.
#: (default: ``"0 2 * * *"``)
MLFLOW_TRACE_ROLLUPS_SCHEDULE = _EnvironmentVariable(
    "MLFLOW_TRACE_ROLLUPS_SCHEDULE", str, "0 2 * * *"
)

#: Caps the number of ``(experiment_id, rollup_day, family)`` partitions successfully built or
#: emptied in one maintenance pass. Deferred partitions (for example, partitions with active traces
#: that are not yet eligible) do not consume this publication budget.
#: (default: ``1000``)
MLFLOW_TRACE_ROLLUPS_MAX_PARTITIONS_PER_RUN = _EnvironmentVariable(
    "MLFLOW_TRACE_ROLLUPS_MAX_PARTITIONS_PER_RUN", int, 1000
)

#: Maximum number of distinct SQL trace rollup partitions maintained concurrently in a single
#: maintenance pass. SQLite always uses one worker because it permits only one concurrent writer.
#: (default: ``4``)
MLFLOW_TRACE_ROLLUPS_MAX_WORKERS = _EnvironmentVariable("MLFLOW_TRACE_ROLLUPS_MAX_WORKERS", int, 4)

#: Specifies the maximum number of workers for async judge invocation jobs.
#: (default: ``10``)
MLFLOW_SERVER_JUDGE_INVOKE_MAX_WORKERS = _EnvironmentVariable(
    "MLFLOW_SERVER_JUDGE_INVOKE_MAX_WORKERS", int, 10
)

#: Specifies the maximum number of scheduled issue-detection occurrences that run concurrently.
#: One occurrence per experiment at a time, so this bounds how many experiments are analyzed at
#: once. Separate from judge invocation, and lower by default, for the same reason online scoring
#: is separate from it: this work is unattended and recurring, so it should not claim as much of
#: the server as something a user is waiting on.
#: (default: ``5``)
MLFLOW_SERVER_SCHEDULED_ISSUE_DETECTION_MAX_WORKERS = _EnvironmentVariable(
    "MLFLOW_SERVER_SCHEDULED_ISSUE_DETECTION_MAX_WORKERS", int, 5
)

#: Number of traces to batch into a single scorer invocation job.
MLFLOW_SERVER_SCORER_INVOKE_BATCH_SIZE = _EnvironmentVariable(
    "MLFLOW_SERVER_SCORER_INVOKE_BATCH_SIZE", int, 100
)

#: Specifies the maximum number of workers for online scoring jobs.
#: (default: ``5``)
MLFLOW_SERVER_ONLINE_SCORING_MAX_WORKERS = _EnvironmentVariable(
    "MLFLOW_SERVER_ONLINE_SCORING_MAX_WORKERS", int, 5
)

#: Default buffer time in seconds to wait before considering a session complete for online scoring.
#: Sessions with no new traces for this duration are considered complete and ready for scoring.
#: (default: ``300`` (5 minutes))
MLFLOW_ONLINE_SCORING_DEFAULT_SESSION_COMPLETION_BUFFER_SECONDS = _EnvironmentVariable(
    "MLFLOW_ONLINE_SCORING_DEFAULT_SESSION_COMPLETION_BUFFER_SECONDS", int, 5 * 60
)

#: Default buffer time in seconds applied to the trace scoring window's upper bound.
#: Traces that started within this buffer period before the current time are excluded from
#: the scoring window, giving them time to finish before being evaluated. The buffer should
#: exceed the expected trace duration; traces that remain IN_PROGRESS longer can still be skipped.
#: (default: ``300`` (5 minutes))
MLFLOW_ONLINE_SCORING_DEFAULT_TRACE_COMPLETION_BUFFER_SECONDS = _EnvironmentVariable(
    "MLFLOW_ONLINE_SCORING_DEFAULT_TRACE_COMPLETION_BUFFER_SECONDS", int, 5 * 60
)


#: Specifies the maximum number of completion iterations allowed when invoking
#: judge models. This prevents infinite loops in case of complex traces or
#: issues with the judge's reasoning.
#: (default: ``30``)
MLFLOW_JUDGE_MAX_ITERATIONS = _EnvironmentVariable("MLFLOW_JUDGE_MAX_ITERATIONS", int, 30)

#: Specifies the default job executor backend name.
#: (default: ``"local"``)
MLFLOW_JOB_DEFAULT_EXECUTOR_BACKEND = _EnvironmentVariable(
    "MLFLOW_JOB_DEFAULT_EXECUTOR_BACKEND", str, "local"
)

#: Executor backend used for custom scorer jobs, such as ``docker`` (experimental) to run them in a
#: container without network access. Requires the executor job-execution engine
#: (``MLFLOW_SERVER_JOB_EXECUTION_ENGINE=executor``). A custom scorer job the backend does not
#: support is refused, so custom scorer code never runs on the default backend; the ``docker``
#: backend runs only on-demand scorer runs made only of custom ``@scorer`` scorers. With the
#: ``docker`` backend, online scoring jobs also run custom ``@scorer`` scorers in job containers,
#: one batch at a time, and automatic evaluation accepts custom scorers (but not ensembles that
#: include them). The online jobs themselves stay on the default backend. Validated at startup.
#: Note this
#: only selects *where* a custom scorer runs -- running one at all still requires
#: ``MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS`` to be enabled (it is off by default), otherwise custom
#: scorer jobs are rejected regardless of this backend.
#: (default: unset, i.e. the default backend)
MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND = _EnvironmentVariable(
    "MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND", str, None
)

#: Docker image for job containers run by the ``docker`` job executor backend. The image must
#: already contain MLflow (the same version as the server) and any packages the scorer imports,
#: because job containers have no network access. A configured image that is not present locally
#: is pulled when the job runner starts. When unset, a minimal image matching the server's Python
#: and MLflow versions is built when the job runner starts. Resource limits per job type can be
#: set with ``MLFLOW_JOB_RESOURCE_LIMITS_<job_name>``, a JSON object such as
#: ``{"cpu": "500m", "memory": "1Gi"}``, which overrides limits the job type declares (default: 1
#: CPU and 1 GiB of memory). Each file a job writes is capped at 64 MiB and its result at 8 MiB,
#: but the job's output directory on the host has no total size limit, so a malicious scorer can
#: fill the host disk until the job times out. Stopping the MLflow server does not stop running job
#: containers; they are removed when the job runner next starts.
#: **Experimental**: subject to change or removal in a future release.
#: (default: unset)
MLFLOW_JOB_IMAGE = _EnvironmentVariable("MLFLOW_JOB_IMAGE", str, None)

#: Docker daemon URL for the ``docker`` job executor backend (for example
#: ``unix:///var/run/docker.sock`` or a Podman socket). The daemon must run on the same host as the
#: MLflow server, because job inputs and results are exchanged through bind-mounted files.
#: **Experimental**: subject to change or removal in a future release.
#: (default: unset, i.e. the Docker client's default from the environment)
MLFLOW_JOBS_DOCKER_HOST = _EnvironmentVariable("MLFLOW_JOBS_DOCKER_HOST", str, None)

#: Extra labels for job containers run by the ``docker`` job executor backend, as a JSON object of
#: string keys and values (for example ``{"team": "ml-platform"}``). The ``mlflow.job_id`` and
#: ``mlflow.job_name`` labels are always applied and cannot be overridden.
#: **Experimental**: subject to change or removal in a future release.
#: (default: unset)
MLFLOW_JOB_EXTRA_LABELS = _EnvironmentVariable("MLFLOW_JOB_EXTRA_LABELS", str, None)

#: Whether the server may run custom scorers defined with the ``@scorer`` decorator. A custom
#: scorer carries its function source in its serialized form, and that source is executed (via
#: ``exec()``) when the scorer runs, so it is arbitrary user-provided code. The server's web and
#: scheduler processes never run it: only job processes do, on the server host, unless
#: ``MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND`` (for example ``docker``) runs it in a job
#: container. This is off by default, so custom scorer jobs are rejected unless an operator who
#: trusts everyone who can register scorers on the server sets this to ``True``.
#: (default: ``False``)
MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS = _BooleanEnvironmentVariable(
    "MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", False
)

#: Internal marker set only inside a job-executor subprocess while it deserializes a scorer, so
#: that reconstructing a custom ``@scorer`` (which executes its stored source via ``exec()``) is
#: confined to the executor. The tracking server process never sets it, so the server deserializes
#: custom scorers as non-executing metadata only and never runs their code. Not intended to be set
#: by users. (default: ``False``)
_MLFLOW_IN_JOB_EXECUTOR = _BooleanEnvironmentVariable("_MLFLOW_IN_JOB_EXECUTOR", False)

#: Internal job identity set by the server in worker subprocesses.
_MLFLOW_SERVER_JOB_NAME = _EnvironmentVariable("_MLFLOW_SERVER_JOB_NAME", str, None)
_MLFLOW_SERVER_JOB_ID = _EnvironmentVariable("_MLFLOW_SERVER_JOB_ID", str, None)

#: Opt-in switch for the executor job-execution engine. Leave unset to use the default engine
#: (currently the built-in Huey consumers); set to ``"executor"`` to route job execution through
#: the ``AbstractJobExecutor`` framework (``LocalJobExecutor`` by default). It is intentionally
#: not settable to ``"huey"`` — unset it to use the default. Periodic tasks always run on Huey
#: regardless of this setting. The executor engine currently supports only single-replica MLflow
#: deployments; overlapping rolling restarts are also unsupported. Multi-replica coordination will
#: be supported after scheduler leadership and stale-lease recovery are implemented.
#: (default: unset, i.e. the default engine)
MLFLOW_SERVER_JOB_EXECUTION_ENGINE = _EnvironmentVariable(
    "MLFLOW_SERVER_JOB_EXECUTION_ENGINE", str, None
)

#: Default timeout in seconds applied by the executor framework when a job
#: submission does not specify one explicitly.
#: (default: ``3600.0``)
MLFLOW_SERVER_JOB_DEFAULT_TIMEOUT = _EnvironmentVariable(
    "MLFLOW_SERVER_JOB_DEFAULT_TIMEOUT", float, 3600.0
)

#: Time-to-live in seconds for the short-lived RUNNING job lease used by
#: recovery logic.
#: (default: ``60.0``)
MLFLOW_SERVER_JOB_LEASE_TTL = _EnvironmentVariable("MLFLOW_SERVER_JOB_LEASE_TTL", float, 60.0)


#: Enable automatic run resumption for Serverless GPU Compute (SGC) jobs on Databricks.
#: When enabled, MLflow will check for the SERVERLESS_GPU_COMPUTE_ASSOCIATED_JOB_RUN_ID job
#: parameter and automatically resume MLflow runs associated with that Databricks job run ID.
#: (default: ``True``)
_MLFLOW_ENABLE_SGC_RUN_RESUMPTION_FOR_DATABRICKS_JOBS = _BooleanEnvironmentVariable(
    "MLFLOW_ENABLE_SGC_RUN_RESUMPTION_FOR_DATABRICKS_JOBS", True
)

#: Serverless GPU Compute (SGC) job run ID for automatic run resumption on Databricks.
#: This is used as a fallback when the dbutils widget parameter is not available.
#: (default: ``None``)
_SERVERLESS_GPU_COMPUTE_ASSOCIATED_JOB_RUN_ID = _EnvironmentVariable(
    "SERVERLESS_GPU_COMPUTE_ASSOCIATED_JOB_RUN_ID", str, None
)


#: Whether to enable authorization for graphQL routes in MLflow server.
#: (default: ``True``)
MLFLOW_SERVER_ENABLE_GRAPHQL_AUTH = _BooleanEnvironmentVariable(
    "MLFLOW_SERVER_ENABLE_GRAPHQL_AUTH", True
)

#: Whether to show the Unity Catalog trace upsell message when calling set_experiment
#: on a Databricks-backed experiment without a UC trace destination.
#: (default: ``True``)
_MLFLOW_ENABLE_UC_TRACE_UPSELL = _BooleanEnvironmentVariable("_MLFLOW_ENABLE_UC_TRACE_UPSELL", True)


#: (Deprecated, use ``MLFLOW_ALLOW_MODEL_CODE_EXECUTION``) Specifies whether to allow unsafe
#: pickle deserialization for loading model. Setting it to ``false`` refuses only pickle and
#: cloudpickle models.
MLFLOW_ALLOW_PICKLE_DESERIALIZATION = _BooleanEnvironmentVariable(
    "MLFLOW_ALLOW_PICKLE_DESERIALIZATION", True
)

#: Specifies whether to allow loading models that run code supplied by the model: pickle or
#: cloudpickle artifacts, code directories logged with ``code_paths``, models from code, models
#: on the Python path, Transformers custom code, LlamaIndex settings that name classes to
#: construct, John Snow Labs models that start a Spark session with their own JARs and license,
#: Keras models loaded with ``mlflow.tensorflow.load_model`` or ``load_checkpoint`` (Keras 2
#: models saved in the H5 or SavedModel format, H5 models loaded with Keras earlier than 3.11.3,
#: and models loaded with Keras 3 earlier than 3.11.0, which can contain ``Lambda`` layer
#: bytecode; ``mlflow.keras.load_model`` with Keras 3 is not checked), PyTorch Lightning
#: checkpoints loaded with ``mlflow.pytorch.load_checkpoint`` that need pickle or name an
#: ``_instantiator`` function, as checkpoints saved through ``LightningCLI`` can (every checkpoint
#: is refused with Lightning earlier than 2.6.6 or torch earlier than 2.10), H2O binary models,
#: which H2O reads with Java deserialization, and all PyFunc models,
#: because a PyFunc model names the Python module that loads it. Set it to ``false`` to refuse
#: such models. Only set it to ``true`` for models you trust.
#: (default: ``True``)
MLFLOW_ALLOW_MODEL_CODE_EXECUTION = _BooleanEnvironmentVariable(
    "MLFLOW_ALLOW_MODEL_CODE_EXECUTION", True
)


#: Internal env var for the shared gateway auth token. The server generates a random
#: token at startup and sets it in the environment so all uvicorn workers and job
#: subprocesses can use it to authenticate internal gateway requests. Subprocesses that the
#: MLflow Assistant starts (CLI providers and tool commands) do not inherit it, though only the
#: Assistant sandbox isolates it from code running as the server's user on the host.
#: (default: ``None``)
_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN = _EnvironmentVariable(
    "_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN", str, None
)

#: Internal env var set by ``mlflow server`` for its worker processes when uvicorn terminates TLS
#: itself (``--uvicorn-opts`` with ``--ssl-keyfile``/``--ssl-certfile``), so that server
#: self-calls (see ``mlflow.server.asgi_utils.get_server_self_url``) use HTTPS. Not set behind a
#: TLS-terminating proxy, where the listener itself speaks plain HTTP.
#: (default: ``False``)
_MLFLOW_SERVER_TLS_LISTENER = _BooleanEnvironmentVariable("_MLFLOW_SERVER_TLS_LISTENER", False)

# Short-lived, user-scoped credential the MLflow Assistant injects into a tool subprocess so the
# tool's MLflow API calls authenticate as the session owner. It is an HMAC-signed value (see
# mlflow.server.assistant.delegation), not a raw secret, so a leaked value only impersonates that
# one user and only until it expires. Set by the server on the subprocess; never set by users.
_MLFLOW_ASSISTANT_DELEGATION_TOKEN = _EnvironmentVariable(
    "_MLFLOW_ASSISTANT_DELEGATION_TOKEN", str, None
)

# The key the server uses to sign and verify Assistant delegation credentials (see
# mlflow.server.assistant.delegation). The server generates it at startup and shares it only among
# its own worker processes: unlike the internal gateway token it is deliberately withheld from job
# runner subprocesses and from tool subprocesses, so a credential can only be minted by the server,
# never forged by code running in one of those subprocesses. (default: ``None``)
_MLFLOW_ASSISTANT_DELEGATION_SIGNING_KEY = _EnvironmentVariable(
    "_MLFLOW_ASSISTANT_DELEGATION_SIGNING_KEY", str, None
)


#: Base URI to fetch the latest model catalog from. Each provider file is fetched
#: as ``{uri}/{provider}.json``. Supports http(s):// and file:// schemes.
#: Set to an empty string to disable remote fetch. When set to a non-default URI, prices that
#: catalog lists take precedence over litellm's for trace cost and gateway budgets.
#: (default: ``https://github.com/mlflow/mlflow/releases/download/model-catalog%2Flatest``)
MLFLOW_MODEL_CATALOG_URI = _EnvironmentVariable(
    "MLFLOW_MODEL_CATALOG_URI",
    str,
    "https://github.com/mlflow/mlflow/releases/download/model-catalog%2Flatest",
)


#: TTL in seconds for the local model catalog cache. Set to 0 to disable caching.
#: (default: ``86400`` — 24 hours)
MLFLOW_MODEL_CATALOG_CACHE_TTL = _EnvironmentVariable("MLFLOW_MODEL_CATALOG_CACHE_TTL", int, 86400)


#: Specifies whether to enable automatic UV project detection during model logging.
#: When enabled, MLflow will look for uv.lock and pyproject.toml in the current working
#: directory and use ``uv export`` for dependency inference instead of capturing imported packages.
#: (default: ``True``)
MLFLOW_UV_AUTO_DETECT = _BooleanEnvironmentVariable("MLFLOW_UV_AUTO_DETECT", True)


#: Specifies whether to log uv project files (uv.lock, pyproject.toml, .python-version)
#: as model artifacts. Set to ``False`` to disable for large projects where uv.lock
#: file size is a concern.
#: (default: ``True``)
MLFLOW_LOG_UV_FILES = _BooleanEnvironmentVariable("MLFLOW_LOG_UV_FILES", True)


#: Specifies whether to allow using the filesystem backend for tracking and model
#: registry, which is in maintenance mode (no further updates).
#: Set to ``True`` to opt out of the error raised when instantiating the file-based
#: stores and continue using the filesystem backend.
#: (default: ``False``)
MLFLOW_ALLOW_FILE_STORE = _BooleanEnvironmentVariable("MLFLOW_ALLOW_FILE_STORE", False)


#: Specifies whether to skip the pip requirements compatibility check when saving or logging
#: a model. When set to ``True``, MLflow will not run ``pip install --dry-run`` to validate
#: that the provided pip requirements are mutually compatible. This is useful in air-gapped
#: environments where pip cannot reach external package indexes.
#: (default: ``False``)
MLFLOW_SKIP_PIP_REQUIREMENTS_CHECK = _BooleanEnvironmentVariable(
    "MLFLOW_SKIP_PIP_REQUIREMENTS_CHECK", False
)

#: Specifies a read-only backend store URI for reader/writer instance routing.
#: When set, the MLflow tracking server will route read operations (e.g. search_runs,
#: get_experiment) to this URI and write operations to the primary ``--backend-store-uri``.
#: This enables horizontal scaling via database read replicas.
#: If not set, all operations use the primary backend store URI.
#: (default: ``None``)
MLFLOW_READ_REPLICA_BACKEND_STORE_URI = _EnvironmentVariable(
    "MLFLOW_READ_REPLICA_BACKEND_STORE_URI", str, None
)

#: Specifies the maximum decompressed size in bytes of skill content handled by the skill
#: registry client and server: uploaded skill archives, fetched ZIP and OCI sources, and
#: cloned or downloaded skill trees. Content larger than this limit is rejected.
#: (default: ``26214400``, 25 MiB)
MLFLOW_SKILL_CONTENT_MAX_DECOMPRESSED_SIZE = _EnvironmentVariable(
    "MLFLOW_SKILL_CONTENT_MAX_DECOMPRESSED_SIZE", int, 25 * 1024**2
)
