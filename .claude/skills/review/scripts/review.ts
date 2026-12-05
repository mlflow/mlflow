import { spawn, type ChildProcess } from "node:child_process";
import { once } from "node:events";
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { processNotify } from "@mlflow/codex";
import {
  flushTraces,
  init,
  SpanStatusCode,
  SpanType,
  updateCurrentTrace,
  withSpan,
} from "@mlflow/core";
import { context, propagation } from "@opentelemetry/api";

const [trusted, checkout, tmpDir] = process.argv.slice(2);
if (!trusted || !checkout || !tmpDir) {
  throw new Error("Usage: review.ts <trusted> <checkout> <tmp-dir>");
}
const out = join(tmpDir, "out");
mkdirSync(join(out, "media"), { recursive: true });
mkdirSync(join(tmpDir, "work"), { recursive: true });
const readJson = (path: string) => JSON.parse(readFileSync(path, "utf8"));
const writeJson = (path: string, value: unknown) =>
  writeFileSync(path, JSON.stringify(value, null, 2) + "\n");
let child: ChildProcess | undefined;

function stop() {
  if (!child?.pid) return;
  try {
    process.kill(-child.pid, "SIGKILL");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ESRCH") throw error;
  }
}
process.once("SIGINT", stop);
process.once("SIGTERM", stop);

async function review(env: NodeJS.ProcessEnv) {
  const agentEnv = Object.fromEntries(
    Object.entries(env).filter(
      ([key]) => !key.startsWith("DATABRICKS_") && !key.startsWith("MLFLOW_")
    )
  );
  const claudeEnv = { ...agentEnv };
  Object.assign(claudeEnv, {
    CLAUDE_CONFIG_DIR: join(tmpDir, "claude-home"),
    CLAUDE_CODE_DISABLE_AUTO_MEMORY: "1",
    CODEX_HOME: env.CODEX_HOME ?? join(out, "codex-session"),
    CODEX_NOTIFY_FILE: join(out, "codex-notify.json"),
    REVIEW_STREAM_SCRIPT: join(trusted, ".claude/scripts/stream.sh"),
    REVIEW_STREAM_FILE: join(out, "claude-code-stream.jsonl"),
  });
  const inputs = [trusted, checkout, tmpDir].map((path) => JSON.stringify(path)).join(" ");
  const command = [
    "bash",
    "-o",
    "pipefail",
    "-c",
    '"$@" | "$REVIEW_STREAM_SCRIPT" "$REVIEW_STREAM_FILE"',
    "review",
    "claude",
    "--model",
    env.MODEL ?? "databricks-claude-sonnet-5-5",
    "--effort",
    env.EFFORT ?? "high",
    "--session-id",
    env.SESSION_ID!,
    "--max-budget-usd",
    "5",
    "--permission-mode",
    "auto",
    "--disallowed-tools",
    "WebSearch,WebFetch",
    "--print",
    "--verbose",
    "--output-format",
    "stream-json",
    `/review ${inputs}`,
  ];
  try {
    child = spawn(command[0], command.slice(1), {
      cwd: trusted,
      env: claudeEnv,
      stdio: "inherit",
      detached: true,
    });
    if (child.pid) appendFileSync(join(tmpDir, "reviewer.pgids"), `${child.pid}\n`);
    const [status] = await once(child, "close");
    if (status !== 0) throw new Error(`Claude exited with status ${status}`);
  } finally {
    stop();
    child = undefined;
  }
  let claudeCost = null;
  for (const line of readFileSync(join(out, "claude-code-stream.jsonl"), "utf8").split("\n")) {
    if (!line.trim()) continue;
    const event = JSON.parse(line);
    if (event.type === "result") {
      if (event.is_error) throw new Error("Claude did not finish its review");
      claudeCost = event.total_cost_usd;
    }
  }
  let usage;
  try {
    const events = readFileSync(join(out, "codex-stream.jsonl"), "utf8")
      .split("\n")
      .filter((line) => line.trim())
      .map((line) => JSON.parse(line));
    const tokens = events.findLast((event) => event.type === "turn.completed")?.usage;
    const cached = tokens?.cached_input_tokens ?? 0;
    const writes = tokens?.cache_write_input_tokens ?? 0;
    const cost = tokens
      ? ((tokens.input_tokens - cached - writes) * 2 +
          cached * 0.1 +
          writes * 2.5 +
          tokens.output_tokens * 10) /
        1e6
      : null;
    usage = { ...tokens, estimated_cost_usd: cost, cost_complete: cost !== null };
  } catch {
    usage = { cost_complete: false };
  }
  usage.codex_cost_usd = usage.estimated_cost_usd;
  usage.claude_cost_usd = claudeCost;
  usage.cost_complete =
    usage.cost_complete &&
    typeof claudeCost === "number" &&
    typeof usage.codex_cost_usd === "number";
  if (usage.cost_complete) {
    usage.estimated_cost_usd = usage.claude_cost_usd + usage.codex_cost_usd;
  }
  writeJson(join(out, "usage.json"), usage);
  return readJson(join(out, "payload.json"));
}

if (process.env.MLFLOW_ENABLE_TRACING !== "true") {
  await review(process.env);
} else {
  init({
    trackingUri: "databricks",
    host: "http://localhost:8081",
    databricksToken: process.env.MLFLOW_TRACKING_TOKEN,
  });
  try {
    await withSpan(
      async (root) => {
        const pr = readJson(join(tmpDir, "in/pr_context.json"));
        root.setInputs({ pr_url: pr.url, head_sha: pr.head.sha });
        const carrier: Record<string, string> = {};
        propagation.inject(context.active(), carrier);
        if (!carrier.traceparent) throw new Error("MLflow did not create a parent context");
        try {
          return await review({
            ...process.env,
            TRACEPARENT: carrier.traceparent,
            CLAUDE_CODE_PROPAGATE_TRACEPARENT: "1",
          });
        } finally {
          if (existsSync(join(out, "codex-notify.json"))) {
            process.env.CODEX_HOME ??= join(out, "codex-session");
            try {
              await processNotify(readJson(join(out, "codex-notify.json")));
            } catch (error) {
              root.setAttribute("review.codex_trace_error", String(error));
              root.setStatus(SpanStatusCode.ERROR, String(error));
            }
          }
          updateCurrentTrace({ sessionId: process.env.SESSION_ID });
          const usagePath = join(out, "usage.json");
          const usage = existsSync(usagePath) ? readJson(usagePath) : {};
          writeJson(usagePath, { ...usage, trace_id: root.traceId });
          root.setAttribute("review.estimated_cost_usd", usage.estimated_cost_usd ?? null);
        }
      },
      { name: "pr_review", spanType: SpanType.AGENT }
    );
  } finally {
    await flushTraces();
  }
}
