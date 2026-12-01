import { readFileSync } from "node:fs";
import { ensureInitialized, processNotify } from "@mlflow/codex";
import { getLastActiveTraceId } from "@mlflow/core";

if (!ensureInitialized()) {
  throw new Error("Codex tracing is not configured");
}
await processNotify(JSON.parse(readFileSync(0, "utf8")));
const traceId = getLastActiveTraceId();
if (!traceId) {
  throw new Error("MLflow did not create a Codex trace");
}
process.stdout.write(JSON.stringify({ trace_id: traceId }) + "\n");
