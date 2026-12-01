import { spawn } from "node:child_process";
import { once } from "node:events";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { ensureInitialized, processNotify } from "@mlflow/codex";
import { flushTraces, SpanStatusCode, SpanType, updateCurrentTrace, withSpan } from "@mlflow/core";
import { context, propagation } from "@opentelemetry/api";

const args = process.argv.slice(2);
const tmpDir = args[args.indexOf("--tmp-dir") + 1];
if (!args.includes("--tmp-dir") || !tmpDir) {
  throw new Error("--tmp-dir is required");
}
const out = join(tmpDir, "out");
mkdirSync(out, { recursive: true });
const readJson = (path: string) => JSON.parse(readFileSync(path, "utf8"));

async function review(env: NodeJS.ProcessEnv) {
  const child = spawn(
    "uv",
    [
      "run",
      "--no-project",
      "--exclude-newer",
      "P7D",
      "--python",
      "3.12",
      "--script",
      fileURLToPath(new URL("run_review.py", import.meta.url)),
      ...args,
    ],
    { stdio: "inherit", env },
  );
  const terminate = () => child.kill("SIGTERM");
  process.once("SIGTERM", terminate);
  try {
    const [status] = await once(child, "exit");
    if (status !== 0) throw new Error(`Reviewers exited with status ${status}`);
    return readJson(join(out, "payload.json"));
  } finally {
    process.removeListener("SIGTERM", terminate);
  }
}

if (process.env.MLFLOW_ENABLE_TRACING !== "true") {
  await review(process.env);
} else {
  if (!ensureInitialized()) throw new Error("Review tracing is not configured");
  try {
    await withSpan(
      async (root) => {
        const pr = readJson(join(tmpDir, "in/pr_context.json"));
        root.setInputs({ pr_url: pr.url, head_sha: pr.head.sha });
        const carrier: Record<string, string> = {};
        propagation.inject(context.active(), carrier);
        if (!carrier.traceparent) throw new Error("MLflow did not create a parent context");
        try {
          const payload = await review({
            ...process.env,
            TRACEPARENT: carrier.traceparent,
            CLAUDE_CODE_PROPAGATE_TRACEPARENT: "1",
          });
          process.env.CODEX_HOME = join(out, "codex-session");
          try {
            await processNotify(readJson(join(out, "codex-notify.json")));
          } catch (error) {
            root.setAttribute("review.codex_trace_error", String(error));
            root.setStatus(SpanStatusCode.ERROR, String(error));
          }
          return payload;
        } finally {
          updateCurrentTrace({ sessionId: process.env.SESSION_ID });
          const usagePath = join(out, "usage.json");
          const usage = existsSync(usagePath) ? readJson(usagePath) : {};
          writeFileSync(usagePath, JSON.stringify({ ...usage, trace_id: root.traceId }) + "\n");
          root.setAttribute("review.estimated_cost_usd", usage.estimated_cost_usd ?? null);
        }
      },
      { name: "pr_review", spanType: SpanType.AGENT },
    );
  } finally {
    await flushTraces();
  }
}
