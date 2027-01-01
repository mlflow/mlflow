# Threat model

## What this project does and where untrusted input enters

MLflow is a Python platform for the ML and GenAI lifecycle. The parts that face untrusted input are the
ones `mlflow server` exposes over HTTP (FastAPI on uvicorn by default, see `mlflow/server/`):

- **Tracking server REST and GraphQL API** (`mlflow/server/handlers.py`, `fastapi_app.py`, `graphql/`):
  experiments, runs, metrics, traces, logged models, prompts, scorers, webhooks, jobs, workspaces.
  Every request body, path, query string and header is untrusted.
- **Artifact proxy** (`--serve-artifacts`, `--artifacts-only`; `mlflow/server/artifact_router.py`,
  `mlflow/store/artifact/`): uploads, downloads and listings under the server's artifact root, and
  client-supplied artifact locations and model-version sources (`mlflow/store/artifact/host_policy.py`).
- **Model registry** (`mlflow/store/model_registry/`): model versions, sources, aliases and tags.
- **AI Gateway** (`mlflow/gateway/`, `mlflow/server/gateway_api.py`): provider secrets, endpoint configs,
  guardrails and budgets, and the upstream calls it makes for callers (`mlflow/gateway/ssrf.py`).
- **Basic-auth app** (`mlflow server --app-name basic-auth`; `mlflow/server/auth/`): users, permissions,
  and the per-resource authorization checks on every API route.
- **Security middleware** (`mlflow/server/security.py`, `fastapi_security.py`): Host-header allowlist,
  CORS, X-Frame-Options and other headers.
- **Web UI** (`mlflow/server/js/`, served from `mlflow/server/js/build`): renders stored names, tags,
  params, trace payloads, artifacts and markdown that other users wrote.
- **Model serving** (`mlflow models serve`; `mlflow/pyfunc/scoring_server/`): the `/invocations` endpoint
  parses untrusted request payloads.
- **Model loading** (`mlflow.<flavor>.load_model`, `mlflow.pyfunc.load_model`): reads artifacts that may
  come from another user of a shared server. See `MLFLOW_ALLOW_MODEL_CODE_EXECUTION` below.
- **MLflow Assistant and its sandbox** (`mlflow/server/assistant/`, `mlflow/server/sandbox/`): on by
  default for localhost callers only, running its tools on the server host. Remote access
  (`MLFLOW_ENABLE_REMOTE_ASSISTANT`, experimental) and the Docker sandbox are off by default.

## Components that matter most / least

- Most: authorization in `mlflow/server/auth/` (a basic-auth user reaching another user's experiments,
  runs, models, artifacts or gateway secrets), SSRF from the tracking server, artifact proxy, webhooks and
  gateway, path traversal in the artifact proxy, code execution on the server, and stored XSS in the UI.
- Less: the client-side SDK and the autologging integrations under `mlflow/<flavor>/`. Still in scope
  when they leak secrets (for example, API keys recorded into traces) or run code from data.
- Out of scope: `docs/`, `examples/`, `tests/`, `dev/`, and the `mlflow/R/` and `mlflow/java/` clients.

## How to exercise it

- `mlflow server --backend-store-uri sqlite:////tmp/mlflow.db --serve-artifacts` starts the tracking server
  and its UI. For authentication, add `--app-name basic-auth` and set `MLFLOW_FLASK_SERVER_SECRET_KEY` and
  `MLFLOW_AUTH_ADMIN_PASSWORD` (see `docs/docs/self-hosting/security/basic-http-auth.mdx`).
- `mlflow models serve -m <model-uri> --env-manager local` starts a scoring server.
- Tests: `pytest tests/server`, `pytest tests/server/auth`, `pytest tests/gateway`, `pytest tests/store`.
- Creating a webhook resolves its hostname, which fails without a network. Before testing webhooks or running
  `tests/store`, run `echo "93.184.216.34 example.com" >> /etc/hosts` as root. Add it at run time, because
  Docker replaces `/etc/hosts` when a container starts.

## How you rate severity

We score reports with CVSS 3.1. As a guide:

- Critical: remote code execution on an unauthenticated server.
- High: full-read SSRF, and a bypass of a setting that exists to block a dangerous behaviour.
- Medium: authorization gaps that let a signed-in user read or change another user's resources, and
  secrets stored where other users can read them.

An unauthenticated server is a supported deployment. A flaw that lets an anonymous network caller escape
the MLflow API on one (run code, read or write files outside the configured storage, obtain server
credentials, or reach blocked destinations) is in scope. Reading, changing or deleting MLflow data
through its API is not, because authentication is off. The "Threat Model" and "Unsupported Components"
sections of `SECURITY.md` decide what is in scope, including for denial of service and `FileStore`.

## Anything to leave alone

- Loading a model runs code that the model supplies (pickle and cloudpickle, `code_paths`, models from
  code, and the other cases listed for `MLFLOW_ALLOW_MODEL_CODE_EXECUTION` in
  `mlflow/environment_variables.py`) while that variable is `true`, its default. That behavior is
  intended. A way to run such code while it is `false` is in scope. The deprecated
  `MLFLOW_ALLOW_PICKLE_DESERIALIZATION=false` refuses only pickle and cloudpickle, so other
  model-supplied code running under it is intended.
- Findings that only occur after the operator turns off a protection: `MLFLOW_SERVER_DISABLE_SECURITY_MIDDLEWARE=true`,
  `--allowed-hosts "*"`, `MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS=true`, or a scheme added to
  `MLFLOW_ALLOWED_HOST_ADDRESSED_ARTIFACT_SCHEMES`.
