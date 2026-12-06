#!/usr/bin/env bash
# The map's recipes call agent-browser through this one wrapper, so a CLI change is a one-file
# fix, not a map rewrite.
set -euo pipefail
# Resolved from this script's own location: it lives in the trusted checkout, so the init
# script comes from there whatever the caller's working directory is.
init="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/scripts/browser-init.js"
if [ ! -f "$init" ]; then
  echo "browser.sh: missing $init" >&2
  exit 1
fi
exec agent-browser --session verify --input-mode human --init-script "$init" "$@"
