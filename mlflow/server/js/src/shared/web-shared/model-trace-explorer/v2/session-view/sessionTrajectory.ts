import { ModelSpanType, type ModelTrace, type ModelTraceSpanNode } from '../ModelTrace.types';
import {
  getModelTraceId,
  isV3ModelTraceInfo,
  normalizeConversation,
  parseModelTraceToTree,
} from '../ModelTraceExplorer.utils';
import { getSpanExceptionCount } from '../../spanExceptionEvents';
import { extractSimpleChatMessages } from './SingleChatTurnMessages';

export interface SessionToolCallItem {
  id: string;
  name: string;
  argsJson: string;
  outputText: string;
  rawInputs: unknown;
  rawOutputs: unknown;
  startUs?: number;
  endUs?: number;
  durationUs?: number;
  failed: boolean;
}

export interface SessionToolCallGroup {
  key: string;
  items: SessionToolCallItem[];
  failedCount: number;
  isParallel: boolean;
}

export interface SessionThoughtStep {
  kind: 'thought';
  key: string;
  text: string;
  durationUs?: number;
}

export interface SessionToolGroupStep {
  kind: 'tool_group';
  key: string;
  group: SessionToolCallGroup;
}

export type SessionTrajectoryStep = SessionThoughtStep | SessionToolGroupStep;

export interface ExtractedSessionTurn {
  requestText: string;
  responseText: string;
  requestPreview: string;
  responsePreview: string;
  steps: SessionTrajectoryStep[];
}

const PREFERRED_INPUT_KEYS = ['messages', 'query', 'prompt', 'input', 'inputs'];
const PREFERRED_OUTPUT_KEYS = ['answer', 'response', 'output', 'outputs', 'result', 'decision'];

function serializeValue(value: unknown): string {
  if (value === null || value === undefined) return '';
  if (typeof value === 'string') return value;
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function tryParseStructuredValue(value: unknown): unknown {
  if (typeof value !== 'string') return value;
  const trimmed = value.trim();
  const looksStructured =
    (trimmed.startsWith('{') && trimmed.endsWith('}')) || (trimmed.startsWith('[') && trimmed.endsWith(']'));
  if (!looksStructured) return value;
  try {
    return JSON.parse(trimmed);
  } catch {
    return value;
  }
}

function getSpanDurationUs(node: ModelTraceSpanNode): number | undefined {
  return node.end >= node.start ? node.end - node.start : undefined;
}

function hasParallelOverlap(items: SessionToolCallItem[]): boolean {
  const timed = items
    .filter(
      (item): item is SessionToolCallItem & { startUs: number; endUs: number } =>
        typeof item.startUs === 'number' && typeof item.endUs === 'number' && item.endUs > item.startUs,
    )
    .sort((a, b) => a.startUs - b.startUs);
  let maxEnd = -Infinity;
  return timed.some((item) => {
    if (item.startUs < maxEnd) return true;
    maxEnd = Math.max(maxEnd, item.endUs);
    return false;
  });
}

function toolGroupStep(key: string, items: SessionToolCallItem[]): SessionToolGroupStep {
  const group: SessionToolCallGroup = {
    key,
    items,
    failedCount: items.filter((item) => item.failed).length,
    isParallel: hasParallelOverlap(items),
  };
  return { kind: 'tool_group', key, group };
}

function isLlmSpan(node: ModelTraceSpanNode): boolean {
  return node.type === ModelSpanType.LLM || node.type === ModelSpanType.CHAT_MODEL;
}

function extractSpanReasoning(node: ModelTraceSpanNode): string | undefined {
  const lastAssistant = [...(node.chatMessages ?? [])].reverse().find((m) => m.role === 'assistant');
  const outputs = tryParseStructuredValue(node.outputs);
  const fromOutputs = isRecord(outputs) ? ['reasoning', 'thinking', 'thought', 'thoughts'].map((k) => outputs[k]) : [];
  const text = [lastAssistant?.reasoning, ...fromOutputs].find(
    (value): value is string => typeof value === 'string' && value.trim() !== '',
  );
  return text?.trim();
}

function extractTrajectoryStepsFromTree(rootSpan: ModelTraceSpanNode, traceId: string): SessionTrajectoryStep[] {
  const relevantSpans: ModelTraceSpanNode[] = [];
  const walk = (node: ModelTraceSpanNode) => {
    if (node !== rootSpan && (node.type === ModelSpanType.TOOL || isLlmSpan(node))) {
      relevantSpans.push(node);
      // A tool is a leaf of the trajectory; its own child spans stay in the span tree.
      if (node.type === ModelSpanType.TOOL) return;
    }
    node.children?.forEach(walk);
  };
  walk(rootSpan);
  relevantSpans.sort((a, b) => a.start - b.start);

  const steps: SessionTrajectoryStep[] = [];
  let toolGroupCount = 0;
  let pendingTools: SessionToolCallItem[] = [];

  const flushTools = () => {
    if (pendingTools.length === 0) return;
    steps.push(toolGroupStep(`${traceId}-tg-${toolGroupCount}`, pendingTools));
    toolGroupCount += 1;
    pendingTools = [];
  };

  for (const node of relevantSpans) {
    const durationUs = getSpanDurationUs(node);

    if (node.type === ModelSpanType.TOOL) {
      pendingTools.push({
        id: String(node.key),
        name: typeof node.title === 'string' && node.title ? node.title : 'tool',
        argsJson: serializeValue(node.inputs),
        outputText: serializeValue(node.outputs),
        rawInputs: tryParseStructuredValue(node.inputs),
        rawOutputs: tryParseStructuredValue(node.outputs),
        startUs: node.start,
        endUs: node.end,
        durationUs,
        // OSS span nodes carry no status; the explorer's error icon also uses exception events.
        failed: getSpanExceptionCount(node) > 0,
      });
      continue;
    }

    // LLM spans only surface explicit reasoning, so they don't add a row between tool calls.
    const reasoning = extractSpanReasoning(node);
    const lastStep = steps[steps.length - 1];
    // Nested LLM spans (e.g. a traced wrapper around an autologged client call) repeat the same reasoning.
    const repeatsLastThought = pendingTools.length === 0 && lastStep?.kind === 'thought' && lastStep.text === reasoning;
    if (reasoning && !repeatsLastThought) {
      flushTools();
      steps.push({ kind: 'thought', key: `${traceId}-thought-${node.key}`, text: reasoning, durationUs });
    }
  }
  flushTools();
  if (steps.length > 0) return steps;

  // Fallback when there are no child spans: read reasoning and tool calls from the root's chat messages.
  // Only use the current turn; earlier turns may be included as conversation history.
  const allChatMessages = rootSpan.chatMessages ?? [];
  const chatMessages = allChatMessages.slice(allChatMessages.findLastIndex((m) => m.role === 'user') + 1);
  const toolOutputByCallId = new Map<string, string>();
  chatMessages.forEach((msg) => {
    if (msg.role === 'tool' && msg.tool_call_id) toolOutputByCallId.set(msg.tool_call_id, serializeValue(msg.content));
  });
  chatMessages.forEach((msg, mIdx) => {
    if (msg.role !== 'assistant') return;
    if (msg.reasoning?.trim()) {
      flushTools();
      steps.push({ kind: 'thought', key: `${traceId}-chat-thought-${mIdx}`, text: msg.reasoning.trim() });
    }
    msg.tool_calls?.forEach((call, idx) => {
      const argsJson = call.function.arguments ?? '';
      const outputText = call.id ? (toolOutputByCallId.get(call.id) ?? '') : '';
      pendingTools.push({
        id: call.id || `${traceId}-tc-${mIdx}-${idx}`,
        name: call.function.name || 'tool',
        argsJson,
        outputText,
        rawInputs: argsJson ? tryParseStructuredValue(argsJson) : undefined,
        rawOutputs: outputText ? tryParseStructuredValue(outputText) : undefined,
        failed: false,
      });
    });
  });
  flushTools();

  return steps;
}

function tryParseKvEntries(text: string, preferredKeys: string[]): [string, unknown][] | null {
  const trimmed = text.trim();
  if (!trimmed.startsWith('{') || !trimmed.endsWith('}')) return null;
  try {
    const parsed: unknown = JSON.parse(trimmed);
    if (!isRecord(parsed)) return null;
    const entries = Object.entries(parsed).filter(([, v]) => v !== null && v !== undefined);
    const rank = (key: string) => {
      const index = preferredKeys.indexOf(key.toLowerCase());
      return index === -1 ? Infinity : index;
    };
    return entries.length > 0 ? entries.sort(([a], [b]) => rank(a) - rank(b)) : null;
  } catch {
    return null;
  }
}

function extractChatMessageText(kv: [string, unknown][], role: 'input' | 'output'): string | undefined {
  const wantedRole = role === 'input' ? 'user' : 'assistant';
  for (const [, value] of kv) {
    if (!Array.isArray(value)) continue;
    const message = normalizeConversation(value)?.findLast((m) => m.role === wantedRole && m.content);
    if (message) return serializeValue(message.content);
  }
  return undefined;
}

function extractBubblePreview(text: string, role: 'input' | 'output'): string {
  const kv = tryParseKvEntries(text, role === 'input' ? PREFERRED_INPUT_KEYS : PREFERRED_OUTPUT_KEYS);
  if (!kv) return text;
  const chatText = extractChatMessageText(kv, role);
  if (chatText) return chatText;
  const [key, value] = kv[0];
  if (typeof value === 'object') return `${key}: ${serializeValue(value)}`;
  return String(value);
}

export function extractSessionTurnTrajectory(trace: ModelTrace): ExtractedSessionTurn {
  const traceId = getModelTraceId(trace);
  const info = isV3ModelTraceInfo(trace.info) ? trace.info : undefined;
  const rootSpan = trace.data?.spans?.length ? parseModelTraceToTree(trace) : null;

  let requestText = '';
  let responseText = '';

  if (rootSpan) {
    const chatMessages = rootSpan.chatMessages;
    const lastUserIdx = chatMessages?.findLastIndex((m) => m.role === 'user') ?? -1;
    if (lastUserIdx >= 0 && chatMessages) {
      const lastAssistants = chatMessages
        .slice(lastUserIdx + 1)
        .filter((m) => m.role === 'assistant' && m.content && !m.tool_calls?.length);
      requestText = serializeValue(chatMessages[lastUserIdx].content);
      responseText = serializeValue(lastAssistants[lastAssistants.length - 1]?.content);
    } else {
      const simple = extractSimpleChatMessages(rootSpan.inputs, rootSpan.outputs) ?? [];
      requestText = serializeValue(simple.find((m) => m.role === 'user')?.content);
      responseText = serializeValue([...simple].reverse().find((m) => m.role === 'assistant')?.content);
    }

    if (!requestText && rootSpan.inputs !== undefined) requestText = serializeValue(rootSpan.inputs);
    if (!responseText && rootSpan.outputs !== undefined) responseText = serializeValue(rootSpan.outputs);
  }

  if (!requestText) requestText = info?.request_preview ?? info?.request ?? '';
  if (!responseText) responseText = info?.response_preview ?? info?.response ?? '';

  const steps = rootSpan ? extractTrajectoryStepsFromTree(rootSpan, traceId) : [];

  return {
    requestText,
    responseText,
    requestPreview: extractBubblePreview(requestText, 'input'),
    responsePreview: extractBubblePreview(responseText, 'output'),
    steps,
  };
}
