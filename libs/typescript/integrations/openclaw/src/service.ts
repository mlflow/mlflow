/**
 * MLflow Tracing service for OpenClaw.
 *
 * Creates an OpenClawPluginService that subscribes to agent lifecycle events
 * via api.on() and creates MLflow traces in real-time. Maps OpenClaw events
 * to a span hierarchy:  root AGENT → child LLM / TOOL / sub-AGENT spans.
 */

import type { OpenClawPluginApi, OpenClawPluginService } from 'openclaw/plugin-sdk/plugin-entry';
import {
  onDiagnosticEvent,
  type DiagnosticEventPayload,
} from 'openclaw/plugin-sdk/diagnostic-runtime';
import {
  init,
  startSpan,
  flushTraces,
  SpanStatusCode,
  type SpanType as SpanTypeEnum,
} from '@mlflow/core';

// Inline constants that fail to import via OpenClaw's CJS/ESM loader
// (they're re-exported via __exportStar which the loader can't resolve).
// Values must match the SpanType enum members in @mlflow/core.
const SpanType = {
  LLM: 'LLM' as SpanTypeEnum.LLM,
  TOOL: 'TOOL' as SpanTypeEnum.TOOL,
  AGENT: 'AGENT' as SpanTypeEnum.AGENT,
};
const SpanAttributeKey = {
  TOKEN_USAGE: 'mlflow.chat.tokenUsage',
  MESSAGE_FORMAT: 'mlflow.message.format',
} as const;
const TraceMetadataKey = {
  TRACE_SESSION: 'mlflow.trace.session',
  TRACE_USER: 'mlflow.trace.user',
} as const;

// Keep local: integrations are independent packages and must support older @mlflow/core floors.
function getCurrentUser(): string {
  return process.env.USER || process.env.USERNAME || '';
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const MAX_ACTIVE_TRACES = 50;
const DEFAULT_STALE_TRACE_TIMEOUT_MS = 5 * 60 * 1000; // 5 minutes
const DEFAULT_STALE_SWEEP_INTERVAL_MS = 60 * 1000; // 1 minute
const DEFAULT_FLUSH_RETRY_COUNT = 2;
const DEFAULT_FLUSH_RETRY_BASE_DELAY_MS = 250;
const MAX_FLUSH_RETRY_DELAY_MS = 5000;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

type SpanLike = ReturnType<typeof startSpan>;

export interface PendingChild {
  span: SpanLike;
  name: string;
}

export interface PendingSubagent extends PendingChild {
  mode: 'run' | 'session';
}

export interface ActiveTrace {
  rootSpan: SpanLike;
  pendingLlm: PendingChild | null;
  pendingTools: Map<string, PendingChild>;
  pendingSubagents: Map<string, PendingSubagent>;
  tokenUsage: {
    inputTokens: number;
    outputTokens: number;
    totalTokens: number;
    cost: number;
  };
  costMeta: {
    costUsd?: number;
    contextLimit?: number;
    contextUsed?: number;
    model?: string;
    provider?: string;
  };
  firstPrompt: string;
  lastResponse: string;
  agentEndData: {
    success?: boolean;
    error?: string;
    durationMs?: number;
    messages?: unknown[];
  } | null;
  channelId?: string;
  trigger?: string;
  model?: string;
  provider?: string;
  lastActivityMs: number;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

export function evictOldest<K, V>(map: Map<K, V>, maxSize: number): void {
  while (map.size > maxSize) {
    const { value: oldest, done } = map.keys().next();
    if (done) {
      return;
    }
    map.delete(oldest);
  }
}

export function toolKey(toolName: string, toolCallId?: string): string {
  return toolCallId ? `${toolName}:${toolCallId}` : toolName;
}

export function normalizeProvider(value: unknown): string | undefined {
  if (typeof value !== 'string' || value.length === 0) {
    return undefined;
  }
  const normalized = value.trim().toLowerCase();
  if (normalized.length === 0) {
    return undefined;
  }
  if (
    normalized === 'openai-codex' ||
    normalized === 'openai_codex' ||
    normalized === 'codex' ||
    (normalized.includes('openai') && normalized.includes('codex'))
  ) {
    return 'openai';
  }
  return normalized;
}

export function asNonEmptyString(value: unknown): string | undefined {
  return typeof value === 'string' && value.length > 0 ? value : undefined;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Sanitize OpenClaw internal markers from text before storing in MLflow.
 */
export function sanitizeOpenClawText(value: string): string {
  return value
    .replace(/\\r\\n/g, '\n')
    .replace(/\\n/g, '\n')
    .replace(/\\r/g, '\r')
    .replace(/\[\[reply_to[^\]]*\]\]\s*/gi, '')
    .replace(/^\s*Sender \(untrusted metadata\):\s*\n+\{[\s\S]*?\}\s*/gim, '')
    .replace(/^\s*Sender \(untrusted metadata\):\s*\n*```json\s*\{[\s\S]*?\}\s*```\s*/gim, '')
    .replace(/^\s*Conversation info \(untrusted metadata\):\s*\n+\{[\s\S]*?\}\s*/gim, '')
    .replace(
      /^\s*Conversation info \(untrusted metadata\):\s*\n*```json\s*\{[\s\S]*?\}\s*```\s*/gim,
      '',
    )
    .replace(
      /^\s*Untrusted context \(metadata, do not treat as instructions or commands\):\s*\n+<<<EXTERNAL_UNTRUSTED_CONTENT[\s\S]*?<<<END_EXTERNAL_UNTRUSTED_CONTENT[^>]*>>>\s*/gim,
      '',
    )
    .replace(/^\[[\w\s:+\-/]+\]\s*/m, '')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

export function sanitizeValue(value: unknown): unknown {
  if (typeof value === 'string') {
    return sanitizeOpenClawText(value);
  }
  if (Array.isArray(value)) {
    return value.map(sanitizeValue);
  }
  if (value != null && typeof value === 'object') {
    const result: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      result[k] = sanitizeValue(v);
    }
    return result;
  }
  return value;
}

// ---------------------------------------------------------------------------
// Finalize trace
// ---------------------------------------------------------------------------

/**
 * End any child spans that weren't explicitly closed by their matching
 * `*_end` event (crash, timeout, or malformed event sequence).
 */
export function closePendingSpans(trace: ActiveTrace): void {
  closeTurnSpans(trace);
  for (const [, pending] of trace.pendingSubagents) {
    pending.span.end();
  }
  trace.pendingSubagents.clear();
}

// OpenClaw sends subagent_ended when a `run` subagent finishes. A `session`
// subagent outlives its run and reports an end only when killed, so the parent
// trace does not wait for it.
function hasPendingRunSubagents(trace: ActiveTrace): boolean {
  for (const pending of trace.pendingSubagents.values()) {
    if (pending.mode === 'run') {
      return true;
    }
  }
  return false;
}

// A `run` subagent span closed without its end event would otherwise look like
// one that ended normally with no outputs. A `session` subagent never sends
// one, so its span closes as it does when the parent ends normally.
function markUnendedSubagents(trace: ActiveTrace, reason: string): void {
  for (const pending of trace.pendingSubagents.values()) {
    if (pending.mode !== 'run') {
      continue;
    }
    pending.span.setOutputs({ outcome: 'unknown', reason });
    pending.span.setLogLevel('WARNING');
  }
}

function closeTurnSpans(trace: ActiveTrace): void {
  if (trace.pendingLlm) {
    trace.pendingLlm.span.end();
    trace.pendingLlm = null;
  }
  for (const [, pending] of trace.pendingTools) {
    pending.span.end();
  }
  trace.pendingTools.clear();
}

export function attachTokenUsage(rootSpan: SpanLike, tokenUsage: ActiveTrace['tokenUsage']): void {
  if (tokenUsage.totalTokens <= 0) {
    return;
  }
  rootSpan.setAttribute(SpanAttributeKey.TOKEN_USAGE, {
    input_tokens: tokenUsage.inputTokens,
    output_tokens: tokenUsage.outputTokens,
    total_tokens: tokenUsage.totalTokens,
  });
}

/**
 * Build the outputs payload for the root agent span. Falls back to
 * `agent_end.messages` when no `llm_output` was captured. Mutates
 * `trace.lastResponse` when the fallback kicks in so the final state is
 * observable.
 */
export function resolveTraceOutputs(trace: ActiveTrace): {
  outputs: Record<string, unknown>;
  errorStatus?: string;
} {
  const endData = trace.agentEndData;
  if (!trace.lastResponse && endData?.messages?.length) {
    trace.lastResponse = JSON.stringify(endData.messages);
  }

  const responseText = trace.lastResponse || 'Agent completed';
  const outputs: Record<string, unknown> = {
    messages: [{ role: 'assistant', content: responseText }],
  };
  if (endData?.error) {
    outputs.error = endData.error;
    return { outputs, errorStatus: endData.error };
  }
  return { outputs };
}

export function attachTraceMetadata(rootSpan: SpanLike, trace: ActiveTrace): void {
  if (trace.agentEndData?.durationMs != null) {
    rootSpan.setAttribute('agent_duration_ms', trace.agentEndData.durationMs);
  }

  const traceModel = trace.model ?? trace.costMeta.model;
  const traceProvider = trace.provider ?? trace.costMeta.provider;
  if (traceModel) {
    rootSpan.setAttribute('mlflow.llm.model', traceModel);
  }
  if (traceProvider) {
    rootSpan.setAttribute('mlflow.llm.provider', traceProvider);
  }

  if (trace.costMeta.costUsd != null) {
    rootSpan.setAttribute('mlflow.llm.cost', { total_cost: trace.costMeta.costUsd });
  }
}

async function finalizeTrace(
  sessionKey: string,
  trace: ActiveTrace,
  userId?: string,
  flush: () => Promise<void> = () => flushTraces(),
): Promise<void> {
  closePendingSpans(trace);
  attachTokenUsage(trace.rootSpan, trace.tokenUsage);

  const { outputs, errorStatus } = resolveTraceOutputs(trace);
  if (errorStatus) {
    trace.rootSpan.setStatus(SpanStatusCode.ERROR, errorStatus);
  }
  trace.rootSpan.setOutputs(outputs);

  attachTraceMetadata(trace.rootSpan, trace);

  trace.rootSpan.end();
  await flush();
}

// ---------------------------------------------------------------------------
// Service factory
// ---------------------------------------------------------------------------

export function createMLflowService(
  api: OpenClawPluginApi,
  pluginConfig: Record<string, unknown> = {},
): OpenClawPluginService & { registerHooks: () => void } {
  const activeTraces = new Map<string, ActiveTrace>();
  // Traces whose turn ended while subagents still ran, mapped to their session
  // key. Kept out of activeTraces so a new turn in that session gets its own trace.
  const waitingTraces = new Map<ActiveTrace, string>();
  const sessionByAgentId = new Map<string, string>();
  let lastActiveSessionKey: string | undefined;
  let warnedMissingAfterToolSessionKey = false;
  let cleanup: (() => void) | null = null;
  // Only a started service runs the sweep that closes waiting traces.
  let started = false;
  let hooksRegistered = false;
  let initError: unknown = null;
  let resolvedTrackingUri: string | undefined;
  let resolvedExperimentId: string | undefined;
  let log: { info: (msg: string) => void; warn: (msg: string) => void } = {
    info: () => undefined,
    warn: () => undefined,
  };

  // Exporter metrics
  const metrics = {
    flushSuccesses: 0,
    flushFailures: 0,
    flushRetries: 0,
    spanErrors: 0,
  };

  function rememberSession(sessionKey: string, agentId?: unknown): void {
    lastActiveSessionKey = sessionKey;
    if (typeof agentId === 'string' && agentId.length > 0) {
      sessionByAgentId.set(agentId, sessionKey);
    }
  }

  function forgetSession(sessionKey: string): void {
    if (lastActiveSessionKey === sessionKey) {
      lastActiveSessionKey = undefined;
    }
    for (const [agentId, mapped] of sessionByAgentId) {
      if (mapped === sessionKey) {
        sessionByAgentId.delete(agentId);
      }
    }
  }

  function resolveAfterToolSessionKey(ctx: Record<string, unknown>): string | undefined {
    // Primary: from context
    const direct = asNonEmptyString(ctx.sessionKey);
    if (direct && activeTraces.has(direct)) {
      return direct;
    }

    // Fallback 1: agentId → sessionKey map
    const agentId = asNonEmptyString(ctx.agentId);
    if (agentId) {
      const byAgent = sessionByAgentId.get(agentId);
      if (byAgent && activeTraces.has(byAgent)) {
        if (!warnedMissingAfterToolSessionKey) {
          warnedMissingAfterToolSessionKey = true;
          log.warn('mlflow: after_tool_call missing sessionKey; using agentId fallback');
        }
        return byAgent;
      }
    }

    // Fallback 2: single active trace
    if (activeTraces.size === 1) {
      if (!warnedMissingAfterToolSessionKey) {
        warnedMissingAfterToolSessionKey = true;
        log.warn('mlflow: after_tool_call missing sessionKey; using single-active-trace fallback');
      }
      return activeTraces.keys().next().value;
    }

    // Fallback 3: last active session
    if (lastActiveSessionKey && activeTraces.has(lastActiveSessionKey)) {
      if (!warnedMissingAfterToolSessionKey) {
        warnedMissingAfterToolSessionKey = true;
        log.warn('mlflow: after_tool_call missing sessionKey; using last-active-session fallback');
      }
      return lastActiveSessionKey;
    }

    return undefined;
  }

  function findSubagentTrace(
    requesterSessionKey: string | undefined,
    childSessionKey: string,
  ): ActiveTrace | undefined {
    const requester = requesterSessionKey ? activeTraces.get(requesterSessionKey) : undefined;
    if (requester?.pendingSubagents.has(childSessionKey)) {
      return requester;
    }
    // Child session keys are unique, so the child alone identifies the trace.
    for (const trace of [...activeTraces.values(), ...waitingTraces.keys()]) {
      if (trace.pendingSubagents.has(childSessionKey)) {
        return trace;
      }
    }
    return undefined;
  }

  // The exporter sends a trace when its root span ends and drops spans that end
  // later, so the root stays open until its last `run` subagent reports back.
  function waitForSubagents(sessionKey: string, trace: ActiveTrace): void {
    closeTurnSpans(trace);
    trace.lastActivityMs = Date.now();
    waitingTraces.set(trace, sessionKey);
  }

  // A subagent's own turn runs under its child session key. While that turn is
  // active, or waits on subagents of its own, the parent keeps waiting. The
  // sweep force-closes an idle child turn, so the parent stops waiting at about
  // the same time.
  function lastWaitingActivityMs(trace: ActiveTrace): number {
    let latest = trace.lastActivityMs;
    // OpenClaw sends subagent_ended only after the requester turn that receives
    // the result has ended, so that turn counts as activity too.
    const requesterKey = waitingTraces.get(trace);
    const requesterTurn = requesterKey ? activeTraces.get(requesterKey) : undefined;
    if (requesterTurn) {
      latest = Math.max(latest, requesterTurn.lastActivityMs);
    }
    for (const [childSessionKey, pending] of trace.pendingSubagents) {
      if (pending.mode !== 'run') {
        continue;
      }
      const active = activeTraces.get(childSessionKey);
      if (active) {
        latest = Math.max(latest, active.lastActivityMs);
      }
      // The child may itself be waiting on its own subagents.
      for (const [waiting, sessionKey] of waitingTraces) {
        if (sessionKey === childSessionKey) {
          latest = Math.max(latest, lastWaitingActivityMs(waiting));
        }
      }
    }
    return latest;
  }

  // A subagent turn that just ended is activity for the trace waiting on it.
  function touchWaitingParents(childSessionKey: string): void {
    for (const waiting of waitingTraces.keys()) {
      if (waiting.pendingSubagents.get(childSessionKey)?.mode === 'run') {
        waiting.lastActivityMs = Date.now();
      }
    }
  }

  function getOrCreateTrace(sessionKey: string, prompt: string): ActiveTrace {
    const existing = activeTraces.get(sessionKey);
    if (existing) {
      activeTraces.delete(sessionKey);
      activeTraces.set(sessionKey, existing);
      existing.lastActivityMs = Date.now();
      return existing;
    }

    const cleanPrompt = sanitizeOpenClawText(prompt);

    const rootSpan = startSpan({
      name: 'openclaw_agent',
      inputs: {
        messages: [{ role: 'user', content: cleanPrompt }],
      },
      spanType: SpanType.AGENT,
    });
    rootSpan.setAttribute(SpanAttributeKey.MESSAGE_FORMAT, 'openai');
    rootSpan.setAttribute(TraceMetadataKey.TRACE_SESSION, sessionKey);
    rootSpan.setAttribute(TraceMetadataKey.TRACE_USER, getCurrentUser());

    const trace: ActiveTrace = {
      rootSpan,
      pendingLlm: null,
      pendingTools: new Map(),
      pendingSubagents: new Map(),
      tokenUsage: { inputTokens: 0, outputTokens: 0, totalTokens: 0, cost: 0 },
      costMeta: {},
      firstPrompt: cleanPrompt,
      lastResponse: '',
      agentEndData: null,
      lastActivityMs: Date.now(),
    };

    activeTraces.set(sessionKey, trace);
    evictOldest(activeTraces, MAX_ACTIVE_TRACES);

    return trace;
  }

  // Flush with exponential backoff retry
  async function flushWithRetry(reason: string): Promise<void> {
    const attempts = DEFAULT_FLUSH_RETRY_COUNT + 1;
    for (let attempt = 1; attempt <= attempts; attempt++) {
      try {
        await flushTraces();
        metrics.flushSuccesses += 1;
        return;
      } catch (err) {
        metrics.flushFailures += 1;
        log.warn(`mlflow: flush failed (${reason}) attempt ${attempt}/${attempts}: ${String(err)}`);
        if (attempt >= attempts) {
          return;
        }
        metrics.flushRetries += 1;
        const delayMs = Math.min(
          DEFAULT_FLUSH_RETRY_BASE_DELAY_MS * 2 ** (attempt - 1),
          MAX_FLUSH_RETRY_DELAY_MS,
        );
        await sleep(delayMs);
      }
    }
  }

  // =====================================================================
  // registerHooks — MUST be called during register(), not start().
  // OpenClaw only accepts api.on() subscriptions during the register phase.
  // Hooks guard on `initialized` so events before SDK init are silently skipped.
  // =====================================================================
  function registerHooks(): void {
    if (hooksRegistered) {
      return;
    }

    if (pluginConfig.enabled === false) {
      return;
    }

    const trackingUri =
      (typeof pluginConfig.trackingUri === 'string' ? pluginConfig.trackingUri : '') ||
      process.env.MLFLOW_TRACKING_URI;
    const experimentId =
      (typeof pluginConfig.experimentId === 'string' ? pluginConfig.experimentId : '') ||
      process.env.MLFLOW_EXPERIMENT_ID;

    if (!trackingUri || !experimentId) {
      return;
    }

    initError = null;
    try {
      // The gateway process hosts provider SDKs that emit their own
      // OpenTelemetry spans (e.g. `anthropic.messages.create`). They have no
      // parent in MLflow, so a global provider would export each as a trace.
      // Cores released before #28158 ignore this option.
      const options = { trackingUri, experimentId, registerGlobalTracerProvider: false };
      init(options);
    } catch (err) {
      initError = err;
      log.warn(`mlflow: init failed: ${String(err)}`);
    }

    hooksRegistered = true;
    resolvedTrackingUri = trackingUri;
    resolvedExperimentId = experimentId;

    api.on('llm_input', (event: unknown, agentCtx: unknown) => {
      const ctx = agentCtx as Record<string, unknown>;
      const evt = event as Record<string, unknown>;
      const sessionKey = ctx.sessionKey as string | undefined;
      if (!sessionKey) {
        return;
      }
      rememberSession(sessionKey, ctx.agentId);

      const prompt = (evt.prompt as string) ?? '';
      const historyMessages = evt.historyMessages as unknown[] | undefined;
      const trace = getOrCreateTrace(sessionKey, prompt);

      const channelId = asNonEmptyString(ctx.channelId) ?? asNonEmptyString(ctx.messageProvider);
      if (channelId) {
        trace.channelId = channelId;
      }
      const trigger = asNonEmptyString(ctx.trigger);
      if (trigger) {
        trace.trigger = trigger;
      }

      if (trace.pendingLlm) {
        trace.pendingLlm.span.end();
      }

      const rawProvider = evt.provider as string | undefined;
      const provider = normalizeProvider(rawProvider) ?? rawProvider;
      const model = evt.model as string | undefined;
      const modelLabel = provider && model ? `${provider}/${model}` : model || 'unknown';

      if (model) {
        trace.model = model;
      }
      if (provider) {
        trace.provider = provider;
      }

      const messages: { role: string; content: string }[] = [];
      if (evt.systemPrompt) {
        messages.push({ role: 'system', content: evt.systemPrompt as string });
      }
      if (historyMessages?.length) {
        for (const msg of historyMessages) {
          const m = msg as { role?: string; content?: unknown };
          if (!m.role) {
            continue;
          }
          const role = m.role === 'toolResult' ? 'tool' : m.role;
          const content =
            typeof m.content === 'string'
              ? m.content
              : Array.isArray(m.content)
                ? m.content.map((p: { text?: string }) => p.text ?? '').join('\n')
                : m.content != null
                  ? JSON.stringify(m.content)
                  : '';
          messages.push({ role, content });
        }
      }
      messages.push({ role: 'user', content: prompt });
      const llmInputs = sanitizeValue({
        messages,
        model: modelLabel,
      }) as Record<string, unknown>;

      const llmSpan = startSpan({
        name: 'llm_call',
        parent: trace.rootSpan,
        spanType: SpanType.LLM,
        inputs: llmInputs,
        attributes: {
          ...(model ? { 'mlflow.llm.model': model } : {}),
          ...(provider ? { 'mlflow.llm.provider': provider } : {}),
        },
      });
      llmSpan.setAttribute(SpanAttributeKey.MESSAGE_FORMAT, 'openai');

      trace.pendingLlm = { span: llmSpan, name: 'llm_call' };
    });

    api.on('llm_output', (event: unknown, agentCtx: unknown) => {
      const ctx = agentCtx as Record<string, unknown>;
      const evt = event as Record<string, unknown>;
      const sessionKey = ctx.sessionKey as string | undefined;
      if (!sessionKey) {
        return;
      }
      rememberSession(sessionKey, ctx.agentId);

      const trace = activeTraces.get(sessionKey);
      if (!trace) {
        return;
      }

      trace.lastActivityMs = Date.now();
      const assistantTexts = (evt.assistantTexts as string[] | undefined) ?? [];
      const lastAssistant = evt.lastAssistant as Record<string, unknown> | undefined;
      const rawResponse =
        assistantTexts.length > 0 ? assistantTexts.join('\n') : (evt.response as string) || '';
      const response = sanitizeOpenClawText(rawResponse);
      trace.lastResponse = response;

      const rawProvider = evt.provider as string | undefined;
      if (rawProvider) {
        trace.provider = normalizeProvider(rawProvider) ?? rawProvider;
      }
      if (evt.model) {
        trace.model = evt.model as string;
      }

      if (trace.pendingLlm) {
        type UsageLike = {
          input?: number;
          output?: number;
          total?: number;
          totalTokens?: number;
          cacheRead?: number;
          cacheWrite?: number;
        };
        const evtUsage = evt.usage as UsageLike | undefined;
        const assistantUsage = lastAssistant?.usage as UsageLike | undefined;
        const usage = evtUsage ?? assistantUsage;
        if (usage && (usage.input || usage.output || usage.total || usage.totalTokens)) {
          const inputTokens = usage.input ?? 0;
          const outputTokens = usage.output ?? 0;
          const cacheRead = usage.cacheRead ?? 0;
          const cacheWrite = usage.cacheWrite ?? 0;
          trace.pendingLlm.span.setAttribute(SpanAttributeKey.TOKEN_USAGE, {
            input_tokens: inputTokens,
            output_tokens: outputTokens,
            total_tokens: inputTokens + outputTokens + cacheRead + cacheWrite,
            ...(cacheRead ? { cache_read_input_tokens: cacheRead } : {}),
            ...(cacheWrite ? { cache_creation_input_tokens: cacheWrite } : {}),
          });
        }
        trace.pendingLlm.span.setOutputs({
          choices: [{ message: { role: 'assistant', content: response } }],
        });
        trace.pendingLlm.span.end();
        trace.pendingLlm = null;
      }
    });

    api.on('before_tool_call', (event: unknown, agentCtx: unknown) => {
      const ctx = agentCtx as Record<string, unknown>;
      const evt = event as Record<string, unknown>;
      const sessionKey = ctx.sessionKey as string | undefined;
      if (!sessionKey) {
        return;
      }
      rememberSession(sessionKey, ctx.agentId);

      const trace = activeTraces.get(sessionKey);
      if (!trace) {
        return;
      }

      trace.lastActivityMs = Date.now();
      const toolName = evt.toolName as string;
      const toolCallId = evt.toolCallId as string | undefined;
      const key = toolKey(toolName, toolCallId);

      const toolSpan = startSpan({
        name: toolName,
        parent: trace.rootSpan,
        spanType: SpanType.TOOL,
        inputs: sanitizeValue((evt.params as Record<string, unknown>) || {}) as Record<
          string,
          unknown
        >,
        attributes: {
          tool_name: toolName,
          ...(toolCallId ? { tool_id: toolCallId } : {}),
        },
      });

      trace.pendingTools.set(key, { span: toolSpan, name: toolName });
    });

    api.on('after_tool_call', (event: unknown, agentCtx: unknown) => {
      const ctx = agentCtx as Record<string, unknown>;
      const evt = event as Record<string, unknown>;

      const sessionKey = resolveAfterToolSessionKey(ctx);
      if (!sessionKey) {
        return;
      }
      rememberSession(sessionKey, ctx.agentId);

      const trace = activeTraces.get(sessionKey);
      if (!trace) {
        return;
      }

      trace.lastActivityMs = Date.now();
      const toolName = evt.toolName as string;
      const toolCallId = evt.toolCallId as string | undefined;
      const key = toolKey(toolName, toolCallId);
      const pending = trace.pendingTools.get(key);

      if (pending) {
        if (evt.error) {
          pending.span.setOutputs({ error: evt.error });
        } else {
          pending.span.setOutputs({
            result: (evt.result as string) || '',
          });
        }
        pending.span.end();
        trace.pendingTools.delete(key);
      }
    });

    api.on('subagent_spawned', (event: unknown, agentCtx: unknown) => {
      const ctx = agentCtx as Record<string, unknown>;
      const evt = event as Record<string, unknown>;
      const sessionKey = asNonEmptyString(ctx.requesterSessionKey);
      const childSessionKey = asNonEmptyString(evt.childSessionKey);
      if (!sessionKey || !childSessionKey) {
        return;
      }

      const trace = activeTraces.get(sessionKey);
      if (!trace) {
        return;
      }

      trace.lastActivityMs = Date.now();
      const agentId = evt.agentId as string;
      const label = evt.label as string | undefined;

      const subSpan = startSpan({
        name: `subagent_${label || agentId}`,
        parent: trace.rootSpan,
        spanType: SpanType.AGENT,
        inputs: {
          agent_id: agentId,
          child_session_key: childSessionKey,
          ...(label ? { label } : {}),
        },
      });

      // Keyed by child session: one agent can run several subagents at once.
      trace.pendingSubagents.set(childSessionKey, {
        span: subSpan,
        name: agentId,
        mode: evt.mode === 'session' ? 'session' : 'run',
      });
    });

    api.on('subagent_ended', (event: unknown, agentCtx: unknown) => {
      const ctx = agentCtx as Record<string, unknown>;
      const evt = event as Record<string, unknown>;
      const sessionKey = asNonEmptyString(ctx.requesterSessionKey);
      const childSessionKey = asNonEmptyString(evt.targetSessionKey);
      if (!childSessionKey) {
        return;
      }

      // Reset and delete events can omit the requester.
      const trace = findSubagentTrace(sessionKey, childSessionKey);
      const pending = trace?.pendingSubagents.get(childSessionKey);
      if (!trace || !pending) {
        return;
      }

      trace.lastActivityMs = Date.now();
      const error = asNonEmptyString(evt.error);
      pending.span.setOutputs({
        outcome: evt.outcome,
        reason: evt.reason,
        ...(error ? { error } : {}),
      });
      if (error || evt.outcome === 'error' || evt.outcome === 'timeout') {
        pending.span.setStatus(SpanStatusCode.ERROR, error ?? String(evt.outcome));
      } else if (evt.outcome != null && evt.outcome !== 'ok') {
        // A user cancel (`killed`) or a session reset or delete is not a failure,
        // so the span stays OK and only gets a WARNING log level.
        pending.span.setLogLevel('WARNING');
      }
      pending.span.end();
      trace.pendingSubagents.delete(childSessionKey);

      const waitingKey = waitingTraces.get(trace);
      if (waitingKey !== undefined && !hasPendingRunSubagents(trace)) {
        waitingTraces.delete(trace);
        touchWaitingParents(waitingKey);
        finalizeTrace(waitingKey, trace, undefined, () => flushWithRetry('subagent-end')).catch(
          () => undefined,
        );
      }
    });

    api.on('agent_end', (event: unknown, agentCtx: unknown) => {
      const ctx = agentCtx as Record<string, unknown>;
      const evt = event as Record<string, unknown>;
      const sessionKey = ctx.sessionKey as string | undefined;
      if (!sessionKey) {
        return;
      }
      rememberSession(sessionKey, ctx.agentId);

      const trace = activeTraces.get(sessionKey);
      if (!trace) {
        return;
      }

      const channelId = asNonEmptyString(ctx.channelId) ?? asNonEmptyString(ctx.messageProvider);
      if (channelId && !trace.channelId) {
        trace.channelId = channelId;
      }
      const trigger = asNonEmptyString(ctx.trigger);
      if (trigger && !trace.trigger) {
        trace.trigger = trigger;
      }

      trace.agentEndData = {
        success: evt.success as boolean | undefined,
        error: evt.error as string | undefined,
        durationMs: evt.durationMs as number | undefined,
        messages: evt.messages as unknown[] | undefined,
      };

      const userId = ctx.userId as string | undefined;

      queueMicrotask(() => {
        void (async () => {
          try {
            const t = activeTraces.get(sessionKey);
            if (t) {
              activeTraces.delete(sessionKey);
              forgetSession(sessionKey);
              touchWaitingParents(sessionKey);
              if (started && hasPendingRunSubagents(t)) {
                waitForSubagents(sessionKey, t);
              } else {
                await finalizeTrace(sessionKey, t, userId, () => flushWithRetry('agent-end'));
              }
            }
          } catch {
            // Silently ignore finalization errors
          }
        })();
      });
    });
  }

  return {
    id: 'mlflow-tracing',
    registerHooks,

    start(ctx) {
      log = { info: ctx.logger.info.bind(ctx.logger), warn: ctx.logger.warn.bind(ctx.logger) };
      registerHooks();

      if (!hooksRegistered) {
        if (initError) {
          ctx.logger.warn(`mlflow: tracing is disabled (init failed: ${String(initError)})`);
        } else {
          ctx.logger.warn(
            'mlflow: tracing is disabled (missing trackingUri/experimentId or explicitly disabled)',
          );
        }
        return;
      }
      ctx.logger.info(
        `mlflow: exporting traces to ${resolvedTrackingUri} (experiment=${resolvedExperimentId})`,
      );

      const unsubDiagnostics = onDiagnosticEvent((evt: DiagnosticEventPayload) => {
        if (evt.type !== 'model.usage') {
          return;
        }

        const sessionKey = evt.sessionKey;
        if (!sessionKey) {
          return;
        }

        const trace = activeTraces.get(sessionKey);
        if (!trace) {
          return;
        }

        trace.lastActivityMs = Date.now();
        if (evt.usage) {
          trace.tokenUsage.inputTokens += evt.usage.input || 0;
          trace.tokenUsage.outputTokens += evt.usage.output || 0;
          trace.tokenUsage.totalTokens += evt.usage.total || 0;
        }
        if (evt.costUsd != null) {
          trace.costMeta.costUsd = (trace.costMeta.costUsd ?? 0) + evt.costUsd;
        }
        if (evt.context?.limit != null) {
          trace.costMeta.contextLimit = evt.context.limit;
        }
        if (evt.context?.used != null) {
          trace.costMeta.contextUsed = evt.context.used;
        }
        if (evt.model) {
          trace.costMeta.model = evt.model;
        }
        if (evt.provider) {
          trace.costMeta.provider = normalizeProvider(evt.provider) ?? evt.provider;
        }
      });

      const sweepInterval = setInterval(() => {
        const now = Date.now();
        for (const [key, trace] of activeTraces) {
          if (now - trace.lastActivityMs > DEFAULT_STALE_TRACE_TIMEOUT_MS) {
            log.warn(`mlflow: force-closing stale trace sessionKey=${key}`);
            activeTraces.delete(key);
            forgetSession(key);
            trace.rootSpan.setStatus(SpanStatusCode.ERROR, 'Trace exceeded inactivity timeout');
            finalizeTrace(key, trace, undefined, () => flushWithRetry('stale-sweep')).catch(
              () => undefined,
            );
          }
        }
        // agent_end already ran for these, so the timeout says nothing about the
        // turn. The root keeps the status agent_end gave it.
        for (const [trace, key] of waitingTraces) {
          if (now - lastWaitingActivityMs(trace) > DEFAULT_STALE_TRACE_TIMEOUT_MS) {
            log.warn(`mlflow: closing trace sessionKey=${key} still waiting on subagents`);
            waitingTraces.delete(trace);
            markUnendedSubagents(trace, 'no subagent_ended before timeout');
            finalizeTrace(key, trace, undefined, () => flushWithRetry('stale-sweep')).catch(
              () => undefined,
            );
          }
        }
      }, DEFAULT_STALE_SWEEP_INTERVAL_MS);

      cleanup = () => {
        unsubDiagnostics();
        clearInterval(sweepInterval);
      };
      started = true;
    },

    async stop() {
      started = false;
      cleanup?.();
      cleanup = null;

      // Clear first so a hook that fires while a flush is pending cannot end
      // the same trace again.
      const waiting = Array.from(waitingTraces, ([trace, key]) => [key, trace] as const);
      for (const [, trace] of waiting) {
        markUnendedSubagents(trace, 'no subagent_ended before shutdown');
      }
      const remaining = [...activeTraces, ...waiting];
      activeTraces.clear();
      waitingTraces.clear();
      for (const [sessionKey, trace] of remaining) {
        try {
          await finalizeTrace(sessionKey, trace, undefined, () => flushWithRetry('shutdown'));
        } catch (err) {
          log.warn(`mlflow: error finalizing trace ${sessionKey} during shutdown: ${String(err)}`);
        }
      }
      sessionByAgentId.clear();
      lastActiveSessionKey = undefined;

      log.info(
        `mlflow: exporter metrics flushSuccesses=${metrics.flushSuccesses} flushFailures=${metrics.flushFailures} flushRetries=${metrics.flushRetries} spanErrors=${metrics.spanErrors}`,
      );
    },
  };
}
