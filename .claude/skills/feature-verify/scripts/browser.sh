#!/usr/bin/env bash
# The map's recipes call agent-browser through this one wrapper, so a CLI change is a one-file
# fix, not a map rewrite.
set -euo pipefail
exec agent-browser --session verify --input-mode human \
  --init-script "$(git rev-parse --show-toplevel)/.claude/scripts/browser-init.js" "$@"
