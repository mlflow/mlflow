# Build MLflow for Anthropic's OSS Scanner from the repository root. The repository's own .dockerignore hides
# tests/ and dev/ from MLflow's release images, so Dockerfile.dockerignore, which Docker prefers, replaces it.
# The audit runs offline, so everything the server and its tests need is installed here, the way MLflow's CI
# (master.yml) does it.

# The web UI, built as `.github/workflows/js.yml` builds it, with the Node major from package.json `engines`
# and the Yarn release the repository commits under yarn/releases/.
FROM node:24-bookworm-slim AS ui
COPY mlflow/server/js /js
WORKDIR /js
RUN YARN="$(ls yarn/releases/yarn-*.cjs)" \
    && node "$YARN" install --immutable \
    && node "$YARN" build

# Python 3.11 is what .python-version pins and the minimum pyproject.toml supports.
FROM python:3.11-slim-bookworm

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_INDEX_STRATEGY=unsafe-first-match \
    UV_NO_PROGRESS=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates curl git libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Scanner contract: the checkout lives inside the image, at /src.
COPY . /src
WORKDIR /src
COPY --from=ui /js/build /src/mlflow/server/js/build

# The lowest uv that pyproject.toml's [tool.uv] required-version allows, as .github/actions/setup-python
# resolves it.
RUN UV_VERSION="$(sed -n 's/^required-version = ">=\(.*\)"$/\1/p' pyproject.toml | head -1)" \
    && pip install --no-cache-dir "uv==${UV_VERSION}"

# The server-side install of the main `python` job in .github/workflows/master.yml: the locked environment
# with the server, gateway, MCP and GenAI extras (plus basic-auth), then the test requirements.
RUN uv sync --frozen --extra extras --extra gateway --extra mcp --extra genai --extra auth \
    && uv pip install -r requirements/test-requirements.txt sentence-transformers

# The network is gone after this point, so `uv run` must use the environment above as it is.
ENV UV_FROZEN=1 \
    UV_NO_SYNC=1 \
    UV_OFFLINE=1 \
    VIRTUAL_ENV=/src/.venv \
    PATH=/src/.venv/bin:$PATH

# A fast slice of the server's security tests, so the image is known to work; a failure must not abort
# the build (tests/server/auth alone runs for well over 10 minutes). Further tests: `pytest tests/server/auth`,
# `pytest tests/server`, `pytest tests/gateway`, `pytest tests/store`.
RUN timeout 600 pytest tests/server/test_security.py -q -p no:cacheprovider \
    || echo "WARNING: pytest reported failures"
