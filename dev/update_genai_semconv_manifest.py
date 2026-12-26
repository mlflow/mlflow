"""
Regenerate the OpenTelemetry GenAI semantic-convention manifest used by the conformance suite in
tests/tracing/otel/genai_semconv_conformance/.

The manifest lists every attribute, event and `gen_ai.operation.name` value in a released spec
version, plus the items that exist only on the spec's development branch (marked unreleased).

Usage:
    uv run python dev/update_genai_semconv_manifest.py --release v0.1.0 --dev-ref main
    uv run --only-group lint pre-commit run --files \
        tests/tracing/otel/genai_semconv_conformance/spec_manifest.json
"""

import argparse
import json
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

import yaml

SPEC_REPO = "open-telemetry/semantic-conventions-genai"
MANIFEST_PATH = Path("tests/tracing/otel/genai_semconv_conformance/spec_manifest.json")


def _fetch_yaml(ref: str, path: str) -> dict[str, Any]:
    url = f"https://raw.githubusercontent.com/{SPEC_REPO}/{ref}/{path}"
    with urllib.request.urlopen(url, timeout=30) as resp:
        spec: dict[str, Any] = yaml.safe_load(resp.read())
    return spec


def _resolve_commit(ref: str) -> str:
    out = subprocess.check_output(
        ["git", "ls-remote", f"https://github.com/{SPEC_REPO}.git", ref, f"{ref}^{{}}"], text=True
    )
    if not out:
        # `ls-remote` only matches ref names, so a commit SHA resolves to itself.
        return ref
    # Annotated tags list the tag object first and the peeled commit (`^{}`) last.
    return out.split()[-2]


def _load_spec(ref: str) -> dict[str, dict[str, Any]]:
    registry = _fetch_yaml(ref, "model/gen-ai/registry.yaml")
    events = _fetch_yaml(ref, "model/gen-ai/events.yaml")
    attributes: dict[str, dict[str, Any]] = {}
    operation_names: dict[str, dict[str, Any]] = {}
    for attr in registry["attributes"]:
        match attr["type"]:
            case {"members": members}:
                entry = {"type": "enum", "values": [m["value"] for m in members]}
                if attr["key"] == "gen_ai.operation.name":
                    operation_names = {m["value"]: {} for m in members}
            case str() as type_name:
                entry = {"type": type_name}
        attributes[attr["key"]] = entry
    return {
        "attributes": attributes,
        "events": {event["name"]: {} for event in events["events"]},
        "operation_names": operation_names,
    }


def _merge(released: dict[str, Any], dev: dict[str, Any]) -> dict[str, Any]:
    merged = {}
    for section, items in released.items():
        merged_items = dict(items)
        for name, entry in dev[section].items():
            if name not in merged_items:
                merged_items[name] = {**entry, "unreleased": True}
        merged[section] = dict(sorted(merged_items.items()))
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, help="Released spec tag, e.g. v0.1.0")
    parser.add_argument("--dev-ref", default="main", help="Development ref for unreleased items")
    args = parser.parse_args()

    released = _load_spec(args.release)
    dev = _load_spec(args.dev_ref)
    manifest = {
        "spec_repo": SPEC_REPO,
        "spec_version": args.release.removeprefix("v"),
        "release_commit": _resolve_commit(args.release),
        "dev_commit": _resolve_commit(args.dev_ref),
        **_merge(released, dev),
    }
    MANIFEST_PATH.write_text(_dump(manifest))
    print(f"Wrote {MANIFEST_PATH}")


def _dump(manifest: dict[str, Any]) -> str:
    # One line per spec item keeps spec-version bumps readable as line diffs.
    lines = ["{"]
    for i, (key, value) in enumerate(manifest.items()):
        comma = "," if i < len(manifest) - 1 else ""
        if not isinstance(value, dict):
            lines.append(f"  {json.dumps(key)}: {json.dumps(value)}{comma}")
            continue
        lines.append(f"  {json.dumps(key)}: {{")
        items = [f"    {json.dumps(name)}: {json.dumps(entry)}" for name, entry in value.items()]
        lines.append(",\n".join(items))
        lines.append(f"  }}{comma}")
    lines.append("}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
