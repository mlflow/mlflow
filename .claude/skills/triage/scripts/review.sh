#!/usr/bin/env bash
set -euo pipefail

# Keep Codex state inside the sandbox and use the gateway proxy's placeholder bearer.
CODEX_HOME=$(mktemp -d /tmp/triage-codex.XXXXXXXX)
export CODEX_HOME
trap 'rm -rf "$CODEX_HOME"' EXIT
cat > "$CODEX_HOME/config.toml" <<'EOF'
model = "system.ai.gpt-6-3-astra"
model_reasoning_effort = "medium"
model_provider = "databricks"
web_search = "disabled"
features.plugins = false

[model_providers.databricks]
name = "Databricks"
base_url = "http://localhost:8080/codex/v1"
env_key = "ANTHROPIC_AUTH_TOKEN"
wire_api = "responses"
supports_websockets = false
stream_max_retries = 0
EOF

unset GH_TOKEN
# Stream short progress updates without sending command output back to Claude.
timeout --kill-after=10s 5m codex exec --sandbox read-only review --uncommitted \
  --ephemeral --json -o "$CODEX_HOME/review.md" 2>/dev/null |
  jq --unbuffered -r '
    if .type == "turn.started" then "Codex review started"
    elif .type == "item.started" and .item.type == "command_execution" then
      "Running: \(.item.command[:160] | @json)"
    elif .type == "item.completed" and .item.type == "command_execution" then
      "Command \(.item.status) (exit \(.item.exit_code))"
    else empty end
  ' || {
  echo "Codex review unavailable (exit $?). Continue without review."
  exit 0
}
echo "Codex review complete"
cat "$CODEX_HOME/review.md"
