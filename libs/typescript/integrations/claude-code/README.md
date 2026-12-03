# MLflow Typescript SDK - Claude Code

Trace [Claude Code](https://docs.claude.com/en/docs/claude-code/overview) sessions and [Claude Agent SDK](https://docs.claude.com/en/api/agent-sdk/typescript) runs with [MLflow Tracing](https://github.com/mlflow/mlflow/tree/master/libs/typescript).

| Package                   | NPM                                                                                                                                         | Description                                                              |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| [@mlflow/claude-code](./) | [![npm package](https://img.shields.io/npm/v/%40mlflow%2Fclaude-code?style=flat-square)](https://www.npmjs.com/package/@mlflow/claude-code) | Trace Claude Code CLI sessions (Stop-hook) and Claude Agent SDK queries. |

## Installation

```bash
npm install @mlflow/claude-code
```

For Claude Agent SDK tracing, also install the SDK:

```bash
npm install @anthropic-ai/claude-agent-sdk
```

## Quickstart

Start an MLflow Tracking Server if you don't have one already, then point your environment at it:

```bash
export MLFLOW_TRACKING_URI=http://localhost:5000
export MLFLOW_EXPERIMENT_ID=<experiment-id>
```

### Tracing the Claude Code CLI

Install the bundled Stop-hook plugin once; it will trace every CLI session automatically. See the [docs](https://mlflow.org/docs/latest/genai/tracing/integrations/claude-code) for plugin setup.

The plugin also registers a `SubagentStop` hook for sub-agents started with `run_in_background: true`. The Stop hook only sees such an agent's launch, so it marks the `Agent` tool span with `background: true` and the agent's `agent_id` instead of nesting the agent's spans. The agent's work is recorded by `SubagentStop` as separate traces (root span `subagent_<agent_type>`, the same session, tags `mlflow.claude_code.agent_id`, `mlflow.claude_code.agent_type` and `mlflow.claude_code.parent_tool_use_id`). Each stop of a background agent yields one trace covering the work since the agent's latest prompt or wake-up; a resumed agent therefore yields several traces, all tagged with the same `agent_id`. Sync sub-agents stay nested in the parent's trace, and for sync or internal agents the `SubagentStop` hook makes no request to the tracking server. Classification follows the `Agent` call that launched the agent: a sync agent that is later resumed in the background, or vice versa, keeps its launch classification.

### Tracing the Claude Agent SDK

Wrap the SDK's `query` function with `createTracedQuery`:

```typescript
import { query } from '@anthropic-ai/claude-agent-sdk';
import { createTracedQuery } from '@mlflow/claude-code';
import * as mlflow from '@mlflow/core';

mlflow.init({
  trackingUri: 'http://localhost:5000',
  experimentId: '<experiment-id>',
});

const tracedQuery = createTracedQuery(query);

const result = tracedQuery({
  prompt: 'List the files in this directory',
  options: {
    permissionMode: 'bypassPermissions',
  },
});

for await (const message of result) {
  if (message.type === 'result') {
    console.log('Result:', message.result);
  }
}
```

The wrapper produces the same span tree as the Claude Code CLI integration: an `AGENT` root span with `LLM` and `TOOL` children, plus nested `AGENT` spans for sub-agents invoked via the Task tool. Token usage (including `cache_read_input_tokens` and `cache_creation_input_tokens`) is recorded on every LLM span and aggregated on the root.

## Documentation

Official documentation for the MLflow TypeScript SDK is at https://mlflow.org/docs/latest/genai/tracing/quickstart.
