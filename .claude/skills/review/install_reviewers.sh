#!/usr/bin/env bash
set -euo pipefail

reviewer_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
npm install --prefix "$reviewer_root" --package-lock=false --min-release-age=7

if [[ -n ${GITHUB_PATH:-} ]]; then
  echo "$reviewer_root/node_modules/.bin" >> "$GITHUB_PATH"
fi
echo "Reviewer binaries installed under $reviewer_root/node_modules/.bin"
