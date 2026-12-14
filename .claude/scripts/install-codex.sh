#!/usr/bin/env bash
set -euo pipefail

if [ "${CI:-}" != "true" ]; then
  echo "Error: This script is intended for CI only." >&2
  exit 1
fi

# Pin the SHA-256 digests of the Linux archives from the GitHub release.
VERSION="0.174.0"
case "$(uname -m)" in
  x86_64)
    ARCH="x86_64"
    CHECKSUM="f724403204e9c42ce4d4f7d4a3de15b1d7aadb267cd0dd86e1f8d6e6da54aca1"
    ;;
  aarch64 | arm64)
    ARCH="aarch64"
    CHECKSUM="0e9d1672dababe7ff0acdb78126d44faefaba7481805e7f1adad6f96e371275f"
    ;;
  *)
    echo "Error: unsupported architecture $(uname -m)" >&2
    exit 1
    ;;
esac

BINARY="codex-$ARCH-unknown-linux-musl"
URL="https://github.com/openai/codex/releases/download/rust-v$VERSION/$BINARY.tar.gz"

tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT
curl -fsSL --connect-timeout 10 --max-time 300 --retry 3 --retry-delay 2 --retry-max-time 300 \
  "$URL" -o "$tmp_dir/codex.tar.gz"
echo "$CHECKSUM  $tmp_dir/codex.tar.gz" | sha256sum -c -
tar -xzf "$tmp_dir/codex.tar.gz" -C "$tmp_dir" "$BINARY"
mkdir -p ~/.local/bin
install -m 755 "$tmp_dir/$BINARY" ~/.local/bin/codex
echo "Installed Codex $VERSION"
