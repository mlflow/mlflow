"""
Regenerate the OpenTelemetry GenAI semantic-convention manifest used by the conformance suite in
tests/tracing/otel/genai_semconv_conformance/.

The manifest lists every attribute, event and `gen_ai.operation.name` value in a released spec
version, plus the items that exist only on the spec's development branch (marked unreleased).
It also vendors the released spec's valid JSON-schema test cases (structured attribute payloads)
into spec_payloads.json.

Usage:
    uv run python dev/update_genai_semconv_manifest.py --release v0.1.0 --dev-ref main
    uv run --only-group lint pre-commit run --files \
        tests/tracing/otel/genai_semconv_conformance/spec_manifest.json \
        tests/tracing/otel/genai_semconv_conformance/spec_payloads.json
"""

import argparse
import base64
import json
import re
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import yaml

SPEC_REPO = "open-telemetry/semantic-conventions-genai"
SUITE_DIR = Path(__file__).resolve().parents[1] / "tests/tracing/otel/genai_semconv_conformance"
MANIFEST_PATH = SUITE_DIR / "spec_manifest.json"
PAYLOADS_PATH = SUITE_DIR / "spec_payloads.json"
CASES_DIR = "docs/gen-ai/non-normative/tests/cases"
# The structured attribute each spec JSON schema describes.
SCHEMA_ATTRIBUTES = {
    "gen-ai-input-messages.json": "gen_ai.input.messages",
    "gen-ai-output-messages.json": "gen_ai.output.messages",
    "gen-ai-system-instructions.json": "gen_ai.system_instructions",
    "gen-ai-tool-definitions.json": "gen_ai.tool.definitions",
    "gen-ai-tool-call-arguments.json": "gen_ai.tool.call.arguments",
    "gen-ai-tool-call-result.json": "gen_ai.tool.call.result",
    "gen-ai-retrieval-documents.json": "gen_ai.retrieval.documents",
    "gen-ai-memory-records.json": "gen_ai.memory.records",
    "gen-ai-prompt-variables.json": "gen_ai.prompt.variables",
}


def _fetch_yaml(ref: str, path: str) -> dict[str, Any]:
    url = f"https://raw.githubusercontent.com/{SPEC_REPO}/{ref}/{path}"
    with urllib.request.urlopen(url, timeout=30) as resp:
        spec: dict[str, Any] = yaml.safe_load(resp.read())
    return spec


def _resolve_commit(ref: str) -> str:
    if re.fullmatch(r"[0-9a-f]{40}", ref):
        return ref
    out = subprocess.check_output(
        ["git", "ls-remote", f"https://github.com/{SPEC_REPO}.git", ref, f"{ref}^{{}}"], text=True
    )
    # Annotated tags list the tag object and the peeled commit (`^{}`); prefer the commit.
    refs: dict[str, str] = {}
    for line in out.splitlines():
        sha, name = line.split("\t")
        refs[name] = sha
    return refs.get(f"refs/tags/{ref}^{{}}") or next(iter(refs.values()))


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
            case other:
                raise ValueError(f"Unexpected type for {attr['key']}: {other!r}")
        attributes[attr["key"]] = entry
    return {
        "attributes": attributes,
        "events": {event["name"]: {} for event in events["events"]},
        "operation_names": operation_names,
    }


def _to_json(value: Any) -> Any:
    # Mirrors the spec's test runner, which validates the document's JSON form.
    match value:
        case bytes():
            return base64.b64encode(value).decode("ascii")
        case dict():
            return {k: _to_json(v) for k, v in value.items()}
        case list():
            return [_to_json(v) for v in value]
        case _:
            return value


def _load_valid_cases(ref: str) -> dict[str, dict[str, Any]]:
    cases = {}
    with tempfile.TemporaryDirectory() as tmp:
        # A shallow clone lists the case files without the rate-limited GitHub REST API.
        clone = ["git", "clone", "-q", "--depth", "1", "--branch", ref]
        subprocess.check_call([*clone, f"https://github.com/{SPEC_REPO}.git", tmp])
        paths = sorted(Path(tmp, CASES_DIR).glob("*.yaml"))
        loaded = [(path.stem, yaml.safe_load(path.read_text())) for path in paths]
    for name, case in loaded:
        # Cases with schema errors document invalid payloads, which emitters must not send.
        if case["errors"]:
            continue
        cases[name] = {
            "attribute": SCHEMA_ATTRIBUTES[case["schema"]],
            "document": _to_json(case["document"]),
        }
    return cases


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
    payloads = {
        "license": f"Apache-2.0; test cases copied from {SPEC_REPO} ({CASES_DIR})",
        "spec_version": manifest["spec_version"],
        "release_commit": manifest["release_commit"],
        "cases": _load_valid_cases(args.release),
    }
    PAYLOADS_PATH.write_text(_dump(payloads))
    print(f"Wrote {MANIFEST_PATH} and {PAYLOADS_PATH}")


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
