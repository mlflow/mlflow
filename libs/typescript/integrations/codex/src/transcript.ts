/**
 * Transcript parsing utilities for Codex CLI rollout JSONL files.
 *
 * Codex CLI transcripts use a RolloutLine format defined in
 * codex-rs/protocol/src/protocol.rs. Each line is:
 *   {"timestamp": "...", "type": "<variant>", "payload": {...}}
 *
 * Turns are delimited by event_msg task_started / task_complete pairs.
 *
 * References:
 * - Protocol types: github.com/openai/codex codex-rs/protocol/src/protocol.rs
 * - Rollout recorder: github.com/openai/codex codex-rs/rollout/src/recorder.rs
 */

import { readFileSync, readdirSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import type {
  RolloutLine,
  ResponseItemPayload,
  EventMsgPayload,
  SessionMetaPayload,
  TokenUsage,
  ContentBlock,
} from './types.js';

export const NANOSECONDS_PER_MS = 1e6;

/**
 * Read and parse a Codex JSONL transcript file.
 */
export function readTranscript(path: string): RolloutLine[] {
  const content = readFileSync(path, 'utf-8');
  return content
    .split('\n')
    .filter((line) => line.trim())
    .map((line) => JSON.parse(line) as RolloutLine);
}

/**
 * Parse an ISO timestamp string to nanoseconds since Unix epoch.
 */
export function parseTimestampToNs(timestamp: string | undefined | null): number | null {
  if (!timestamp) {
    return null;
  }
  try {
    const ms = new Date(timestamp).getTime();
    if (isNaN(ms)) {
      return null;
    }
    return ms * NANOSECONDS_PER_MS;
  } catch {
    return null;
  }
}

/**
 * Extract text from a response_item content field.
 * Content is an array of ContentBlock objects with type "input_text" or "output_text".
 */
export function extractTextFromContent(content: ContentBlock[] | string | undefined): string {
  if (!content) {
    return '';
  }
  if (typeof content === 'string') {
    return content;
  }
  if (!Array.isArray(content)) {
    return '';
  }
  return content
    .filter((block) => block.type === 'input_text' || block.type === 'output_text')
    .map((block) => block.text)
    .join('\n');
}

/**
 * Find the last user prompt in the transcript.
 * User prompts are response_item records with payload.type=message and payload.role=user
 * whose content has input_text blocks that aren't system/developer injections.
 */
export function findLastUserPrompt(records: RolloutLine[]): { text: string; index: number } | null {
  for (let i = records.length - 1; i >= 0; i--) {
    const record = records[i];
    if (record.type !== 'response_item') {
      continue;
    }
    const payload = record.payload as ResponseItemPayload;
    if (payload.type !== 'message' || payload.role !== 'user') {
      continue;
    }

    const text = extractTextFromContent(payload.content);
    // Skip system/developer context injections (start with XML-like tags)
    if (text && !text.startsWith('<')) {
      return { text, index: i };
    }
  }
  return null;
}

/**
 * Extract records belonging to the last turn.
 * Turns are delimited by event_msg records with type=task_started / task_complete.
 */
export function getLastTurnRecords(records: RolloutLine[]): RolloutLine[] {
  let lastStart: number | null = null;
  let lastEnd: number | null = null;

  for (let i = 0; i < records.length; i++) {
    if (records[i].type !== 'event_msg') {
      continue;
    }
    const payload = records[i].payload as EventMsgPayload;
    if (payload.type === 'task_started') {
      lastStart = i;
    } else if (payload.type === 'task_complete') {
      lastEnd = i;
    }
  }

  if (lastStart != null) {
    // If lastEnd is before lastStart (or missing), the turn is in-progress — slice to end of file
    const end = lastEnd != null && lastEnd >= lastStart ? lastEnd + 1 : records.length;
    return records.slice(lastStart, end);
  }
  return records;
}

export interface RequestUsage {
  record: RolloutLine;
  usage: TokenUsage;
  model: string;
}

/** Prefer request IDs; legacy cumulative counters distinguish new requests from repeated events. */
export function getRequestUsage(records: RolloutLine[]): RequestUsage[] {
  const turn = getLastTurnRecords(records);
  const modern = turn.some((record) => record.type === 'token_usage_record');
  const requests = new Map<string, RequestUsage>();
  const legacy = turn.filter(
    (record) =>
      record.type === 'event_msg' && (record.payload as EventMsgPayload).type === 'token_count',
  );
  let model = getModel(records.slice(0, records.indexOf(turn[0])));
  for (const record of turn) {
    const payload = record.payload as Record<string, unknown>;
    if (
      (record.type === 'turn_context' || record.type === 'session_meta') &&
      typeof payload.model === 'string'
    ) {
      model = payload.model;
    }
    let key: string | undefined;
    let usage: TokenUsage | undefined;
    if (modern && record.type === 'token_usage_record') {
      key = payload.response_id as string | undefined;
      usage = payload.usage as TokenUsage | undefined;
    } else if (!modern && record.type === 'event_msg' && payload.type === 'token_count') {
      const info = (record.payload as EventMsgPayload).info;
      usage = info?.last_token_usage;
      const cumulative = info?.total_token_usage?.total_tokens;
      if (cumulative != null) {
        key = String(cumulative);
      } else if (legacy.length === 1) {
        key = 'single';
      }
    }
    if (key && usage && !requests.has(key)) {
      requests.set(key, { record, usage, model });
    }
  }
  return [...requests.values()];
}

/** Aggregate this turn's requests once, excluding the legacy mirror of modern usage records. */
export function getTokenUsage(records: RolloutLine[]): TokenUsage | null {
  const requests = getRequestUsage(records);
  if (!requests.length) {
    for (const record of [...getLastTurnRecords(records)].reverse()) {
      if (record.type === 'event_msg') {
        const payload = record.payload as EventMsgPayload;
        if (payload.type === 'token_count' && payload.info?.last_token_usage) {
          return payload.info.last_token_usage;
        }
      }
    }
    return null;
  }
  const total: TokenUsage = { input_tokens: 0, output_tokens: 0, total_tokens: 0 };
  for (const { usage } of requests) {
    for (const key of [
      'input_tokens',
      'output_tokens',
      'total_tokens',
      'cached_input_tokens',
      'cache_write_input_tokens',
      'reasoning_output_tokens',
    ] as const) {
      if (usage[key] != null) {
        total[key] = (total[key] ?? 0) + usage[key];
      }
    }
  }
  return total;
}

/**
 * Extract model name from session_meta or turn_context records.
 */
export function getModel(records: RolloutLine[]): string {
  for (const record of [...records].reverse()) {
    if (record.type === 'session_meta' || record.type === 'turn_context') {
      const model = (record.payload as Record<string, unknown>).model;
      if (typeof model === 'string') {
        return model;
      }
    }
  }
  return 'unknown';
}

/**
 * Extract session ID from the session_meta record.
 */
export function getSessionId(records: RolloutLine[]): string | null {
  for (const record of records) {
    if (record.type === 'session_meta') {
      return (record.payload as SessionMetaPayload).id ?? null;
    }
  }
  return null;
}

/**
 * Build a map from function_call call_id to function_call_output output.
 */
export function buildToolResultMap(records: RolloutLine[]): Record<string, string> {
  const results: Record<string, string> = {};
  for (const record of records) {
    if (record.type !== 'response_item') {
      continue;
    }
    const payload = record.payload as ResponseItemPayload;
    if (payload.type === 'function_call_output' && payload.call_id) {
      results[payload.call_id] = payload.output ?? '';
    }
  }
  return results;
}

/**
 * Find the transcript rollout file for a given thread ID.
 *
 * Codex stores transcripts at:
 *   $CODEX_HOME/sessions/YYYY/MM/DD/rollout-<timestamp>-<thread-id>.jsonl
 * or, when CODEX_HOME is unset or empty:
 *   ~/.codex/sessions/YYYY/MM/DD/rollout-<timestamp>-<thread-id>.jsonl
 *
 * This is optional enrichment — if not found, tracing still works
 * from the notify payload alone.
 */
export function findTranscriptForThread(threadId: string): string | null {
  try {
    const codexHome = process.env.CODEX_HOME || join(homedir(), '.codex');
    const sessionsDir = join(codexHome, 'sessions');
    if (!existsSync(sessionsDir)) {
      return null;
    }

    // Fast path: check today's directory first since the hook fires
    // right after a turn completes — the transcript is almost always
    // from the current date.
    const now = new Date();
    const year = String(now.getFullYear());
    const month = String(now.getMonth() + 1).padStart(2, '0');
    const day = String(now.getDate()).padStart(2, '0');
    const todayDir = join(sessionsDir, year, month, day);

    if (existsSync(todayDir)) {
      const files = readdirSync(todayDir).filter(
        (f) => f.endsWith('.jsonl') && f.includes(threadId),
      );
      if (files.length > 0) {
        return join(todayDir, files[0]);
      }
    }

    // Slow path: walk year/month/day directories in reverse order.
    // Only needed if the session started before midnight and the hook
    // fires after, or the clock is off.
    const years = readdirSync(sessionsDir).sort().reverse();
    for (const y of years) {
      const yearDir = join(sessionsDir, y);
      const months = readdirSync(yearDir).sort().reverse();
      for (const m of months) {
        const monthDir = join(yearDir, m);
        const days = readdirSync(monthDir).sort().reverse();
        for (const d of days) {
          // Skip today's dir — already checked above
          if (y === year && m === month && d === day) {
            continue;
          }
          const dayDir = join(monthDir, d);
          const files = readdirSync(dayDir).filter(
            (f) => f.endsWith('.jsonl') && f.includes(threadId),
          );
          if (files.length > 0) {
            return join(dayDir, files[0]);
          }
        }
      }
    }
  } catch {
    // Transcript lookup is best-effort
  }
  return null;
}
