import { getLastActiveTraceId, registerOnSpanStartHook, tracingContext } from "@mlflow/core";
import { ensureInitialized, processTranscript } from "@mlflow/claude-code";

const [transcriptPath, parentTraceId] = process.argv.slice(2);
if (!transcriptPath || !parentTraceId) {
  throw new Error("Usage: trace_claude_review.ts <transcript> <PR trace ID>");
}
if (!(await ensureInitialized())) {
  throw new Error("MLflow Claude tracing is not configured");
}
let rootSpanId: string | undefined;
registerOnSpanStartHook((span) => {
  if (span.parentId == null) rootSpanId = span.spanId;
});
await tracingContext(
  {
    tags: {
      "review.pr_trace_id": parentTraceId,
      "review.cost_basis": "Claude Code standard list estimate; not Databricks billed USD",
    },
  },
  () => processTranscript(transcriptPath),
);
const traceId = getLastActiveTraceId();
if (!traceId || !rootSpanId) throw new Error("MLflow did not produce a Claude trace");
process.stdout.write(JSON.stringify({ trace_id: traceId, span_id: rootSpanId }));
