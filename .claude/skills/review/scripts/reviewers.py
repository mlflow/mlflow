# /// script
# requires-python = ">=3.12"
# dependencies = ["mlflow-tracing>=3.18", "opentelemetry-sdk<1.43", "opentelemetry-api<1.43"]
# ///
"""Run independent Claude Code and Codex reviews with frozen repository memory."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import logging
import os
import shutil
import signal
import subprocess
import tarfile
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import mlflow
from policy import in_diff, read_hunks
from telemetry import (
    UsageTotals,
    claude_usage,
    codex_usage_and_trace,
    combine_usage,
    trace_claude,
)

SONNET = "databricks-claude-sonnet-5-5"


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    body: str
    severity: Literal["nit", "ask", "firm", "block"]
    source: str


@dataclass(frozen=True)
class GatewayConfig:
    auth_token: str = field(repr=False)
    base_url: str

    @classmethod
    def from_env(cls) -> GatewayConfig:
        token = os.environ.get("ANTHROPIC_AUTH_TOKEN")
        base_url = os.environ.get("ANTHROPIC_BASE_URL")
        if not token or not base_url:
            missing = " and ".join(
                name
                for name, value in (
                    ("ANTHROPIC_AUTH_TOKEN", token),
                    ("ANTHROPIC_BASE_URL", base_url),
                )
                if not value
            )
            raise RuntimeError(
                f"{missing} not set. Point ANTHROPIC_BASE_URL at the Databricks AI "
                "Gateway, e.g. https://<workspace>/ai-gateway/anthropic, and set "
                "ANTHROPIC_AUTH_TOKEN to a Databricks token for it."
            )
        return cls(auth_token=token, base_url=base_url)


REVIEW_PROMPT = (
    "Review this PR. Its diff is in `.review/pr.diff`; its title and description "
    "are in `.review/pr_context.json`."
)
CODEX_MODEL = "system.ai.gpt-6-2-sol"
MEMORY_DIRECTORY: Path
CONTEXT: dict[str, Any]
OUTPUT_DIRECTORY: Path

REVIEW_TIMEOUT_SECONDS = 10 * 60
_logger = logging.getLogger(__name__)

FINDINGS_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["findings"],
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["path", "line", "body", "severity"],
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Repository-relative path, or empty for a PR-level concern.",
                    },
                    "line": {
                        "type": "integer",
                        "description": "Post-change line number, or zero for a PR-level concern.",
                    },
                    "body": {
                        "type": "string",
                        "description": (
                            "The complete review finding, preserving its explanation and consequence."
                        ),
                    },
                    "severity": {
                        "type": "string",
                        "enum": ["nit", "ask", "firm", "block"],
                    },
                },
            },
        },
    },
}


@dataclass(frozen=True)
class ReviewResult:
    reviewer: str
    model: str
    findings: tuple[Finding, ...]
    usage: UsageTotals
    cost_complete: bool = True


def union_findings(reviews: list[ReviewResult]) -> list[Finding]:
    findings: dict[tuple[str, int, str], Finding] = {}
    rank = {"nit": 0, "ask": 1, "firm": 2, "block": 3}
    for review in reviews:
        for finding in review.findings:
            key = (finding.path, finding.line, finding.body)
            previous = findings.get(key)
            if previous is None or rank[finding.severity] > rank[previous.severity]:
                findings[key] = finding
    return list(findings.values())


def parse_findings(payload: object, reviewer: str, tree: Path) -> tuple[Finding, ...]:
    if not isinstance(payload, dict) or not isinstance(payload.get("findings"), list):
        raise ValueError(f"{reviewer} did not return a completed findings object")
    findings = []
    for item in payload["findings"]:
        if not isinstance(item, dict):
            raise ValueError(f"{reviewer} returned an invalid finding")
        path, line, body, severity = (item.get(k) for k in ("path", "line", "body", "severity"))
        if (
            not isinstance(path, str)
            or type(line) is not int
            or line < 0
            or not isinstance(body, str)
            or not body.strip()
            or severity not in {"nit", "ask", "firm", "block"}
        ):
            raise ValueError(f"{reviewer} returned an invalid finding")
        if path and (
            Path(path).is_absolute() or not (tree / path).resolve().is_relative_to(tree.resolve())
        ):
            raise ValueError(f"{reviewer} returned a path outside the reviewed checkout")
        if bool(path) != bool(line):
            raise ValueError(f"{reviewer} returned an incomplete inline anchor")
        findings.append(Finding(path, line, body, severity, reviewer))
    return tuple(findings)


def _prepare_tree(checkout: Path, head_sha: str, diff: str, destination: Path) -> None:
    destination.mkdir()
    with tempfile.TemporaryFile() as archive:
        subprocess.run(
            ["git", "-C", str(checkout), "archive", head_sha],
            stdout=archive,
            check=True,
        )
        archive.seek(0)
        with tarfile.open(fileobj=archive) as contents:
            contents.extractall(destination, filter="data")
    # Match the blinded benchmark's instruction isolation, including nested rules.
    customizations = [
        p
        for p in destination.rglob("*")
        if p.name
        in {
            ".claude",
            "AGENTS.md",
            "AGENTS.override.md",
            "CLAUDE.md",
            "CLAUDE.local.md",
        }
    ]
    for path in sorted(customizations, key=lambda p: len(p.parts), reverse=True):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    review = destination / ".review"
    review.mkdir(exist_ok=True)
    (review / "pr.diff").write_text(diff)
    (review / "pr_context.json").write_text(
        json.dumps({"title": CONTEXT["title"], "body": CONTEXT["body"]}, indent=2)
    )


def _environment(home: Path, gateway: GatewayConfig) -> dict[str, str]:
    # GitHub/App and tracing credentials belong to the parent orchestrator only.
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        in {
            "PATH",
            "HOME",
            "TMPDIR",
            "LANG",
            "USER",
            "LOGNAME",
            "SSL_CERT_FILE",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "NO_PROXY",
        }
    }
    env.update(
        CLAUDE_CONFIG_DIR=str(home),
        CODEX_HOME=str(home),
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
        DISABLE_AUTOUPDATER="1",
        CLAUDE_CODE_DISABLE_AUTO_MEMORY="0",
        ANTHROPIC_AUTH_TOKEN=gateway.auth_token,
        ANTHROPIC_BASE_URL=gateway.base_url,
        REVIEW_MODEL_TOKEN=gateway.auth_token,
    )
    if headers := os.environ.get("ANTHROPIC_CUSTOM_HEADERS"):
        env["ANTHROPIC_CUSTOM_HEADERS"] = headers
    return env


async def _execute(
    command: list[str], tree: Path, env: dict[str, str], name: str
) -> list[dict[str, Any]]:
    process = await asyncio.create_subprocess_exec(
        *command,
        cwd=tree,
        env=env,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
        limit=16 * 1024 * 1024,
    )
    events: list[dict[str, Any]] = []
    assert process.stdin is not None
    stdout_pipe, stderr_pipe = process.stdout, process.stderr
    assert stdout_pipe is not None
    assert stderr_pipe is not None

    async def read_stdout() -> None:
        while line := await stdout_pipe.readline():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            events.append(event)

    async def read_stderr() -> str:
        tail = b""
        while chunk := await stderr_pipe.read(65536):
            tail = (tail + chunk)[-65536:]
        return tail.decode(errors="replace")

    stdout = asyncio.create_task(read_stdout())
    stderr = asyncio.create_task(read_stderr())
    try:
        process.stdin.write(REVIEW_PROMPT.encode())
        await process.stdin.drain()
        process.stdin.close()
        await asyncio.wait_for(process.wait(), REVIEW_TIMEOUT_SECONDS)
        await stdout
        errors = await stderr
        if process.returncode:
            token = env.get("REVIEW_MODEL_TOKEN", "")
            if token:
                errors = errors.replace(token, "[redacted]")
            raise RuntimeError(f"Reviewer exited {process.returncode}: {errors[-4000:]}")
        return events
    finally:
        if process.returncode is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await process.wait()
        for reader in (stdout, stderr):
            if not reader.done():
                reader.cancel()
        await asyncio.gather(stdout, stderr, return_exceptions=True)
        (OUTPUT_DIRECTORY / f"{name}-stream.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in events)
        )


async def _claude(
    checkout: Path, head_sha: str, diff: str, gateway: GatewayConfig, model: str, tracing: bool
) -> ReviewResult:
    with tempfile.TemporaryDirectory(prefix="review-claude-") as temporary:
        root = Path(temporary)
        tree, home = root / "src", root / "home"
        home.mkdir(mode=0o700)
        await asyncio.to_thread(_prepare_tree, checkout, head_sha, diff, tree)
        memory = tree / ".review/.auto-memory"
        shutil.copytree(MEMORY_DIRECTORY, memory)
        (memory / "frozen-memory.json").unlink()
        settings = {
            "autoMemoryEnabled": True,
            "autoMemoryDirectory": str(memory),
            "env": {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "0"},
            "permissions": {"blockReadsOutsideWorkingDirectories": True},
            "claudeMdExcludes": [
                "**/CLAUDE.md",
                "**/CLAUDE.local.md",
                "**/AGENTS.md",
                "**/.claude/rules/**",
            ],
        }
        persistence_flags = [] if tracing else ["--no-session-persistence"]
        command = [
            os.environ.get("REVIEW_CLAUDE_BIN", "claude"),
            *persistence_flags,
            "--print",
            "--verbose",
            "--output-format",
            "stream-json",
            "--model",
            model,
            "--effort",
            "high",
            "--max-budget-usd",
            "10",
            "--tools",
            "Read,Grep,Glob",
            "--allowedTools",
            "Read,Grep,Glob",
            "--permission-mode",
            "dontAsk",
            "--permission-prompts",
            "none",
            "--setting-sources",
            "",
            "--settings",
            json.dumps(settings),
            "--strict-mcp-config",
            "--mcp-config",
            '{"mcpServers":{}}',
            "--disable-slash-commands",
            "--no-chrome",
            "--json-schema",
            json.dumps(FINDINGS_SCHEMA),
        ]
        with mlflow.start_span(name="claude_code_review", span_type="AGENT") as span:
            span.set_inputs({"model": model, "prompt": REVIEW_PROMPT, "head_sha": head_sha})
            events = await _execute(command, tree, _environment(home, gateway), "claude-code")
            results = [e for e in events if e.get("type") == "result"]
            if (
                len(results) != 1
                or results[0].get("is_error")
                or results[0].get("subtype") != "success"
            ):
                raise RuntimeError("Claude Code did not complete its review")
            result = results[0]
            findings = parse_findings(result.get("structured_output"), "claude_code", tree)
            messages = {
                event["message"]["id"]: event["message"]["model"]
                for event in events
                if event.get("type") == "assistant"
                and event.get("message", {}).get("id")
                and event["message"].get("model")
            }
            usage, cost_complete = claude_usage(
                result,
                len(messages) or result.get("num_turns", 0),
                dict(Counter(messages.values())),
            )
            span.set_outputs(result["structured_output"])
            if cost_complete:
                span.set_attribute("review.estimated_cost_usd", usage.estimated_cost_usd)
            if tracing:
                try:
                    await asyncio.to_thread(trace_claude, home, result["session_id"], span)
                except Exception as error:
                    span.set_attribute("review.telemetry_error", str(error))
                    _logger.exception(
                        "Could not export the MLflow Claude trace; retaining the review"
                    )
            if tracing:
                transcripts = list((home / "projects").glob(f"*/{result['session_id']}.jsonl"))
                if len(transcripts) == 1:
                    shutil.copyfile(transcripts[0], OUTPUT_DIRECTORY / "claude-transcript.jsonl")
            return ReviewResult("claude_code", model, findings, usage, cost_complete)


def _codex_configuration(tree: Path, home: Path, gateway: GatewayConfig) -> None:
    memory = tree / ".codex-memory"
    shutil.copytree(MEMORY_DIRECTORY, memory)
    (memory / "frozen-memory.json").unlink()
    index = (memory / "MEMORY.md").read_text()
    for path in memory.glob("*.md"):
        index = index.replace(f"]({path.name})", f"]({path})")
    (home / "AGENTS.md").write_text(index)
    catalog = MEMORY_DIRECTORY.parent / "codex-sol-model.json"
    base = gateway.base_url.rstrip("/").removesuffix("/anthropic") + "/codex/v1"
    headers = {}
    for line in os.environ.get("ANTHROPIC_CUSTOM_HEADERS", "").splitlines():
        name, separator, value = line.partition(":")
        if separator:
            headers[name.strip()] = value.strip()
    header_table = (
        "{ " + ", ".join(json.dumps(k) + " = " + json.dumps(v) for k, v in headers.items()) + " }"
    )
    instructions = (
        "Use static code inspection only. Do not execute repository code, "
        "construct exploit payloads, or reproduce vulnerabilities."
    )
    (home / "config.toml").write_text(f'''
developer_instructions = {json.dumps(instructions)}
model = "{CODEX_MODEL}"
model_reasoning_effort = "high"
model_provider = "review_gateway"
model_catalog_json = {json.dumps(str(catalog))}
service_tier = "default"
web_search = "disabled"
approval_policy = "never"
default_permissions = "review"
project_doc_fallback_filenames = []
[permissions.review.filesystem]
":minimal" = "read"
":workspace_roots" = "read"
[permissions.review.network]
enabled = false
[shell_environment_policy]
inherit = "none"
[shell_environment_policy.set]
PATH = "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"
[features]
memories = false
apps = false
plugins = false
[model_providers.review_gateway]
name = "Databricks AI Gateway"
base_url = {json.dumps(base)}
wire_api = "responses"
env_key = "REVIEW_MODEL_TOKEN"
http_headers = {header_table}
request_max_retries = 1
stream_max_retries = 1
''')


async def _codex(
    checkout: Path, head_sha: str, diff: str, gateway: GatewayConfig, tracing: bool
) -> ReviewResult:
    with tempfile.TemporaryDirectory(prefix="review-codex-") as temporary:
        root = Path(temporary)
        tree, home = root / "src", root / "home"
        home.mkdir(mode=0o700)
        await asyncio.to_thread(_prepare_tree, checkout, head_sha, diff, tree)
        _codex_configuration(tree, home, gateway)
        schema, output = root / "schema.json", root / "review.json"
        schema.write_text(json.dumps(FINDINGS_SCHEMA))
        command = [
            os.environ.get("REVIEW_CODEX_BIN", "codex"),
            "--no-daemon",
            "exec",
            "--skip-git-repo-check",
            "--json",
            "--output-schema",
            str(schema),
            "-o",
            str(output),
            "-",
        ]
        with mlflow.start_span(name="codex_review", span_type="AGENT") as span:
            span.set_inputs({"model": CODEX_MODEL, "prompt": REVIEW_PROMPT, "head_sha": head_sha})
            events = await _execute(command, tree, _environment(home, gateway), "codex")
            if (
                any(e.get("type") in {"turn.failed", "error"} for e in events)
                or not output.exists()
            ):
                raise RuntimeError("Codex did not complete its review")
            payload = json.loads(output.read_text())
            findings = parse_findings(payload, "codex", tree)
            span.set_outputs(payload)
            usage, cost_complete = combine_usage(), False
            try:
                usage = codex_usage_and_trace(home, events, span if tracing else None)
                cost_complete = True
            except Exception as error:
                span.set_attribute("review.telemetry_error", str(error))
                _logger.exception("Could not capture Codex usage/spans; retaining the review")
            for transcript in (home / "sessions").rglob("*.jsonl"):
                shutil.copyfile(transcript, OUTPUT_DIRECTORY / "codex-rollout.jsonl")
            return ReviewResult("codex", CODEX_MODEL, findings, usage, cost_complete)


async def review(
    checkout: Path,
    head_sha: str,
    diff: str,
    gateway: GatewayConfig,
    claude_model: str,
    *,
    tracing: bool,
) -> list[ReviewResult]:
    tasks = [
        asyncio.create_task(_claude(checkout, head_sha, diff, gateway, claude_model, tracing)),
        asyncio.create_task(_codex(checkout, head_sha, diff, gateway, tracing)),
    ]
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def make_payload(findings: list[Finding], diff: str) -> dict[str, Any]:
    hunks = read_hunks(diff)
    comments = [
        {"path": f.path, "line": f.line, "side": "RIGHT", "body": f.body}
        for f in findings
        if in_diff(f.path, f.line, hunks)
    ]
    return {
        "event": "COMMENT",
        "body": (
            f"Claude Code and Codex proposed {len(findings)} finding(s). "
            "Posting and approval depend on the current PR feedback and approval rules."
        ),
        "comments": comments,
    }


async def run(args: argparse.Namespace) -> None:
    global MEMORY_DIRECTORY, CONTEXT, OUTPUT_DIRECTORY

    task = asyncio.current_task()
    assert task is not None
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    MEMORY_DIRECTORY = args.memory.resolve()
    for resource in (
        MEMORY_DIRECTORY / "MEMORY.md",
        MEMORY_DIRECTORY.parent / "codex-sol-model.json",
    ):
        if not resource.is_file():
            raise ValueError(f"A pinned review resource is missing: {resource.name}")
    CONTEXT = json.loads(args.context.read_text())
    OUTPUT_DIRECTORY = args.out_dir.resolve()
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    gateway = GatewayConfig.from_env()
    diff = args.diff.read_text()
    tracing = bool(
        os.environ.get("MLFLOW_ENABLE_TRACING") == "true"
        and os.environ.get("MLFLOW_TRACKING_URI")
        and os.environ.get("MLFLOW_EXPERIMENT_ID")
    )
    if tracing:
        mlflow.set_experiment(experiment_id=os.environ["MLFLOW_EXPERIMENT_ID"])
    repo = os.environ.get("GH_REPO", "mlflow/mlflow")
    number = CONTEXT["number"]
    with mlflow.tracing.context(
        enabled=tracing,
        session_id=f"{repo.replace('/', '-')}-{number}",
        user=os.environ.get("GITHUB_TRIGGERING_ACTOR"),
        tags={"repo": repo, "pr": str(number)},
    ):
        with mlflow.start_span(name="review", span_type="AGENT") as parent:
            parent.set_inputs({"repo": repo, "pr": number, "head_sha": CONTEXT["head"]["sha"]})
            reviews = await review(
                args.checkout,
                CONTEXT["head"]["sha"],
                diff,
                gateway,
                args.model,
                tracing=tracing,
            )
            findings = union_findings(reviews)
            usage = combine_usage(*(result.usage for result in reviews))
            parent.set_attribute("review.estimated_cost_usd", usage.estimated_cost_usd)
            record = {
                "head_sha": CONTEXT["head"]["sha"],
                "trace_id": parent.trace_id if tracing else None,
                "reviewers": [dataclasses.asdict(result) for result in reviews],
                "findings": [dataclasses.asdict(finding) for finding in findings],
                "usage": dataclasses.asdict(usage),
                "cost_complete": all(result.cost_complete for result in reviews),
            }
            (OUTPUT_DIRECTORY / "review.json").write_text(json.dumps(record, indent=2) + "\n")
            (OUTPUT_DIRECTORY / "payload.json").write_text(
                json.dumps(make_payload(findings, diff), indent=2) + "\n"
            )
            parent.set_outputs(record)
            _logger.info(
                "Review completed: %s",
                json.dumps({
                    "findings": len(findings),
                    "estimated_cost_usd": usage.estimated_cost_usd,
                    "cost_complete": record["cost_complete"],
                    "trace_id": record["trace_id"],
                })
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--diff", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--model", default=SONNET)
    parser.add_argument("--effort", choices=["high"], default="high")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
