import { get, has, isArray, isNil, isObject, isString } from 'lodash';

import type { ModelTraceChatMessage, ModelTraceContentParts, ModelTraceToolCall } from '../ModelTrace.types';
import { prettyPrintChatMessage } from '../ModelTraceExplorer.utils';
import { getAudioFormat } from './gemini';

// This file normalizes OpenTelemetry GenAI semantic convention input messages
// Schema reference: https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-input-messages.json
// Supported parts: TextPart, ToolCallRequestPart, ToolCallResponsePart, BlobPart, UriPart, FilePart,
// TranscriptionPart
// Not supported (rejected): ReasoningPart, GenericPart

type OtelBasePart = { type: string } & Record<string, unknown>;

type OtelTextPart = OtelBasePart & { type: 'text'; content: string };

type OtelToolCallRequestPart = OtelBasePart & {
  type: 'tool_call';
  id?: string | null;
  name: string;
  arguments?: unknown;
};

type OtelToolCallResponsePart = OtelBasePart & {
  type: 'tool_call_response';
  id?: string | null;
  response: unknown;
};

// BlobPart carries base64 `content`, UriPart a `uri` and FilePart a provider `file_id`.
type OtelMediaPart = OtelBasePart & {
  type: 'blob' | 'uri' | 'file';
  modality: string;
  mime_type?: string | null;
  content?: string;
  uri?: string;
  file_id?: string;
};

type OtelTranscriptionPart = OtelBasePart & { type: 'transcription'; content: string };

type OTelGenAIPart =
  | OtelTextPart
  | OtelToolCallRequestPart
  | OtelToolCallResponsePart
  | OtelMediaPart
  | OtelTranscriptionPart;

type OtelGenAIMessage = {
  role: string;
  name?: string;
  parts: OTelGenAIPart[];
};

const isOtelTextPart = (obj: unknown): obj is OtelTextPart => {
  return isObject(obj) && get(obj, 'type') === 'text' && isString(get(obj, 'content'));
};

const isOtelToolCallRequestPart = (obj: unknown): obj is OtelToolCallRequestPart => {
  if (!isObject(obj) || get(obj, 'type') !== 'tool_call') return false;
  if (!isString(get(obj, 'name'))) return false;
  const id = get(obj, 'id');
  return isNil(id) || isString(id);
};

const isOtelToolCallResponsePart = (obj: unknown): obj is OtelToolCallResponsePart => {
  if (!isObject(obj) || get(obj, 'type') !== 'tool_call_response') return false;
  const id = get(obj, 'id');
  if (!(isNil(id) || isString(id))) return false;
  return has(obj, 'response');
};

const MEDIA_PART_PAYLOAD_KEYS = { blob: 'content', uri: 'uri', file: 'file_id' } as const;

const isOtelMediaPart = (obj: unknown): obj is OtelMediaPart => {
  const type = get(obj, 'type');
  if (!isObject(obj) || !isString(type) || !has(MEDIA_PART_PAYLOAD_KEYS, type)) return false;
  if (!isString(get(obj, 'modality'))) return false;
  const mimeType = get(obj, 'mime_type');
  if (!(isNil(mimeType) || isString(mimeType))) return false;
  // A blob may omit its content (e.g. when the instrumentation doesn't record media).
  const payload = get(obj, MEDIA_PART_PAYLOAD_KEYS[type as OtelMediaPart['type']]);
  return type === 'blob' ? isNil(payload) || isString(payload) : isString(payload);
};

const isOtelTranscriptionPart = (obj: unknown): obj is OtelTranscriptionPart => {
  return isObject(obj) && get(obj, 'type') === 'transcription' && isString(get(obj, 'content'));
};

const isSupportedOtelPart = (obj: unknown): obj is OTelGenAIPart => {
  return (
    isOtelTextPart(obj) ||
    isOtelToolCallRequestPart(obj) ||
    isOtelToolCallResponsePart(obj) ||
    isOtelMediaPart(obj) ||
    isOtelTranscriptionPart(obj)
  );
};

export const isOtelGenAIChatMessage = (obj: unknown): obj is OtelGenAIMessage => {
  if (!isObject(obj)) return false;
  const role = get(obj, 'role');
  if (!isString(role)) return false;
  if (!has(obj, 'parts') || !isArray((obj as any).parts) || (obj as any).parts.length === 0) return false;
  return (obj as any).parts.every(isSupportedOtelPart);
};

const normalizeToolCallRequestPart = (part: OtelToolCallRequestPart): ModelTraceToolCall => {
  const args = get(part, 'arguments') as unknown;
  let argumentsStr = '';
  try {
    argumentsStr = JSON.stringify(args ?? {});
  } catch {
    argumentsStr = String(args);
  }
  return {
    id: String(get(part, 'id') ?? get(part, 'name') ?? ''),
    function: {
      name: String(get(part, 'name')),
      arguments: argumentsStr,
    },
  };
};
const normalizeToolCallResponsePart = (part: OtelToolCallResponsePart): ModelTraceChatMessage => {
  const callId = String(get(part, 'id') ?? '');
  const response = get(part, 'response');
  const content = isString(response)
    ? response
    : (() => {
        try {
          return JSON.stringify(response);
        } catch {
          return String(response);
        }
      })();
  return {
    role: 'tool',
    tool_call_id: callId,
    content,
  };
};

const describeMediaPart = (part: OtelMediaPart, detail?: string): string => {
  const kind = part.mime_type ? `${part.modality}, ${part.mime_type}` : part.modality;
  return detail ? `[${kind}: ${detail}]` : `[${kind}]`;
};

// Images and wav/mp3 audio reuse the chat view's image and audio players; other media shows as a label.
const normalizeMediaPart = (part: OtelMediaPart): ModelTraceContentParts => {
  const mimeType = part.mime_type ?? '';
  const isImage = part.modality === 'image' || mimeType.startsWith('image/');
  if (part.type === 'blob' && part.content) {
    const isAttachment = part.content.startsWith('mlflow-attachment://');
    if (isImage && (isAttachment || mimeType)) {
      return {
        type: 'image_url',
        image_url: { url: isAttachment ? part.content : `data:${mimeType};base64,${part.content}` },
      };
    }
    const audioFormat = getAudioFormat(mimeType);
    if (audioFormat) {
      return { type: 'input_audio', input_audio: { data: part.content, format: audioFormat } };
    }
    return { type: 'text', text: describeMediaPart(part) };
  }
  if (part.type === 'uri' && part.uri) {
    if (isImage) {
      return { type: 'image_url', image_url: { url: part.uri } };
    }
    return { type: 'text', text: describeMediaPart(part, part.uri) };
  }
  if (part.type === 'file' && part.file_id) {
    return { type: 'text', text: describeMediaPart(part, `file ${part.file_id}`) };
  }
  return { type: 'text', text: describeMediaPart(part, 'content not recorded') };
};

// Convert a single OTEL GenAI message into a single UI message.
export const normalizeOtelGenAIChatMessage = (obj: OtelGenAIMessage): ModelTraceChatMessage | null => {
  if (!isOtelGenAIChatMessage(obj)) return null;
  const role: ModelTraceChatMessage['role'] = obj.role.toLowerCase() as any;

  const contentParts: ModelTraceContentParts[] = [];
  const toolCalls: ModelTraceToolCall[] = [];
  let toolResultMessage: ModelTraceChatMessage | null = null;

  for (const part of obj.parts) {
    if (isOtelTextPart(part) || isOtelTranscriptionPart(part)) {
      contentParts.push({ type: 'text', text: part.content });
      continue;
    }
    if (isOtelMediaPart(part)) {
      contentParts.push(normalizeMediaPart(part));
      continue;
    }
    if (isOtelToolCallRequestPart(part)) {
      toolCalls.push(normalizeToolCallRequestPart(part));
      continue;
    }
    if (isOtelToolCallResponsePart(part)) {
      toolResultMessage = normalizeToolCallResponsePart(part);
      continue;
    }
  }

  if (toolResultMessage && contentParts.length === 0 && toolCalls.length === 0) {
    return toolResultMessage;
  }

  return prettyPrintChatMessage({
    type: 'message',
    role,
    ...(obj.name && { name: obj.name }),
    ...(contentParts.length > 0 && { content: contentParts }),
    ...(toolCalls.length > 0 && { tool_calls: toolCalls }),
  });
};
