import { spawn, type ChildProcess } from "node:child_process";
import { once } from "node:events";
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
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
const children = new Set<ChildProcess>();

function killGroup(pid: number | undefined) {
  if (!pid) return;
  try {
    process.kill(-pid, "SIGKILL");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ESRCH") throw error;
  }
}
function stop() {
  for (const child of children) killGroup(child.pid);
}
process.once("SIGINT", stop);
process.once("SIGTERM", stop);

async function execute(command: string[], env: NodeJS.ProcessEnv) {
  const child = spawn(command[0], command.slice(1), {
    cwd: trusted,
    env,
    stdio: "inherit",
    detached: true,
  });
  children.add(child);
  if (child.pid) appendFileSync(join(tmpDir, "reviewer.pgids"), `${child.pid}\n`);
  try {
    const [status] = await once(child, "close");
    if (status !== 0) throw new Error(`${command[0]} exited with status ${status}`);
  } finally {
    killGroup(child.pid);
    children.delete(child);
  }
}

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
    REVIEW_STREAM_SCRIPT: join(trusted, ".claude/scripts/stream.sh"),
    REVIEW_STREAM_FILE: join(out, "claude-code-stream.jsonl"),
  });
  const inputs = [trusted, checkout, tmpDir].map((path) => JSON.stringify(path)).join(" ");
  const tasks = [
    execute(
      [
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
      ],
      claudeEnv
    ),
    execute(
      [
        "uv",
        "run",
        "--no-project",
        "--exclude-newer",
        "P7D",
        "--python",
        "3.11",
        "--script",
        fileURLToPath(new URL("codex.py", import.meta.url)),
        "--checkout",
        checkout,
        "--context",
        join(tmpDir, "in/pr_context.json"),
        "--diff",
        join(tmpDir, "in/pr.diff"),
        "--out-dir",
        out,
      ],
      agentEnv
    ),
  ];
  try {
    await Promise.all(tasks);
  } finally {
    stop();
    await Promise.allSettled(tasks);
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
  const claude = readJson(join(out, "payload.json"));
  writeJson(join(out, "claude.json"), claude);
  const codex = readJson(join(out, "codex.json"));
  const comments = new Map<string, unknown>();
  for (const payload of [claude, codex]) {
    for (const comment of payload.comments) {
      const key = JSON.stringify([comment.path, comment.line, comment.side, comment.body]);
      if (!comments.has(key)) comments.set(key, comment);
    }
  }
  const payload = {
    event: [claude, codex].every((p) => p.event === "APPROVE") ? "APPROVE" : "COMMENT",
    body: `**Claude Code**\n\n${claude.body}\n\n**Codex**\n\n${codex.body}`,
    comments: [...comments.values()],
    body_concerns: [claude, codex].flatMap((p) =>
      p.event === "COMMENT" && p.comments.length === 0 ? [p.body] : p.body_concerns ?? []
    ),
  };
  const usage = readJson(join(out, "codex-usage.json"));
  usage.codex_cost_usd = usage.estimated_cost_usd;
  usage.claude_cost_usd = claudeCost;
  usage.cost_complete =
    usage.cost_complete &&
    typeof claudeCost === "number" &&
    typeof usage.codex_cost_usd === "number";
  if (usage.cost_complete) {
    usage.estimated_cost_usd = usage.claude_cost_usd + usage.codex_cost_usd;
    payload.body += `\n\nEstimated reviewer cost: $${usage.estimated_cost_usd.toFixed(
      4
    )} (list-price estimate).`;
  } else {
    payload.body += "\n\nReviewer cost is incomplete; see the saved usage artifact.";
  }
  writeJson(join(out, "usage.json"), usage);
  writeJson(join(out, "payload.json"), payload);
  return payload;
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
            process.env.CODEX_HOME = join(out, "codex-session");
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
