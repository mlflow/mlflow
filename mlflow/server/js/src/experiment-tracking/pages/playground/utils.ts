import { uniq } from 'lodash';
import type {
  ChatMessage,
  ConversationMessage,
  PlaygroundTool,
  ResponseFormat,
  ResponseFormatType,
  ResponseSchemaOptions,
} from './types';

// Mirrors the canonical `PROMPT_TEMPLATE_VARIABLE_PATTERN` in
// `mlflow/prompt/constants.py`. The flag is `g` so we can `matchAll` across an
// entire message body and `replaceAll`-style across substitution sites.
const TEMPLATE_VARIABLE_PATTERN = /\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*)\s*\}\}/g;

// Template variables are a feature of the *authored* prompt template — the turns the
// user writes. Model-generated assistant turns and tool results are replayed verbatim: their
// content may legitimately contain `{{ ... }}` tokens (code, docs, config fragments) that must
// never be extracted as variables or rewritten by substitution.
const isAuthoredMessage = (message: ConversationMessage): boolean => message.role !== 'tool' && !message.isModelReply;

/**
 * Returns the unique `{{ var }}` placeholders that appear in the authored
 * messages, in order of first appearance. Model-generated and
 * tool-result turns are ignored.
 */
export const extractTemplateVariables = (messages: ConversationMessage[]): string[] => {
  const names: string[] = [];
  for (const message of messages) {
    if (!isAuthoredMessage(message)) {
      continue;
    }
    const matches = (message.content ?? '').matchAll(TEMPLATE_VARIABLE_PATTERN);
    for (const match of matches) {
      names.push(match[1]);
    }
  }
  return uniq(names);
};

/**
 * Returns a new messages array where each `{{ var }}` in the authored
 * messages is replaced with `values[var]` (empty string if
 * missing). Model-generated and tool-result turns are passed through verbatim.
 * Roles, order, and any placeholders the strict regex does not match (e.g.
 * malformed `{{ }}`) are preserved literally.
 */
export const substituteVariables = (messages: ConversationMessage[], values: Record<string, string>): ChatMessage[] => {
  return messages.map((message) =>
    isAuthoredMessage(message)
      ? {
          ...message,
          content: (message.content ?? '').replace(TEMPLATE_VARIABLE_PATTERN, (_, name: string) => values[name] ?? ''),
        }
      : message,
  );
};

/**
 * The messages sent to the gateway for a run: variables resolved, each turn reduced to
 * `{ role, content }` plus any `tool_calls` / `tool_call_id`, so a tool exchange is forwarded
 * intact and display-only fields (usage, toolName, contentIsJson) never reach the wire.
 */
export const buildRequestMessages = (messages: ConversationMessage[], values: Record<string, string>): ChatMessage[] =>
  substituteVariables(messages, values).map(({ role, content, tool_calls, tool_call_id }) => ({
    role,
    content,
    ...(tool_calls?.length ? { tool_calls } : {}),
    ...(tool_call_id ? { tool_call_id } : {}),
  }));

/**
 * Returns the unique declared variable names whose corresponding value is
 * missing or trims to an empty string. Used to surface a pre-submit warning
 * when placeholders would silently substitute as `''`.
 */
export const getEmptyVariables = (messages: ConversationMessage[], values: Record<string, string>): string[] => {
  return extractTemplateVariables(messages).filter((name) => !(values[name] ?? '').trim());
};

/**
 * Pretty-prints a JSON string with 2-space indentation. Falls back to the
 * original string when it is not valid JSON (e.g. a partial or malformed
 * tool-call argument), so the displayed text stays verbatim rather than being
 * dropped. Used by `JsonCodeBlock` to render assistant tool-call arguments and
 * JSON-format responses.
 */
export const prettyPrintJson = (raw: string): string => {
  try {
    return JSON.stringify(JSON.parse(raw), null, 2);
  } catch {
    return raw;
  }
};

/**
 * Bare-minimum JSON Schema used to pre-populate a freshly added tool's
 * parameters editor and the response-format schema editor, mirroring the
 * "blank" template in the design spec.
 */
export const BLANK_JSON_SCHEMA = `{
  "type": "object",
  "properties": {},
  "required": []
}`;

/**
 * Pretty-prints JSON text with 2-space indentation. Returns `null` when the text
 * is not valid JSON so callers can leave the input untouched (and keep showing the
 * parse error). Used by the editor's Format action.
 */
export const formatJson = (text: string): string | null => {
  try {
    return JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    return null;
  }
};

/**
 * Structured validation result for a tool's parameters JSON Schema. Returning a
 * code (rather than a display string) keeps `getToolParametersError` framework- and
 * locale-agnostic; the UI maps each code to a localized message via `react-intl`.
 * `parseError` carries the raw (non-localizable) JSON parser message as `detail`.
 */
export type ToolParametersError =
  | { code: 'empty' }
  | { code: 'parseError'; detail: string }
  | { code: 'notObject' }
  | { code: 'missingProperties' };

/**
 * Validates a tool's parameters JSON Schema text. Returns `null` when it parses to
 * a JSON object containing a `properties` map (what the gateway requires), or a
 * structured {@link ToolParametersError} otherwise. Used to flag the parameters
 * editor and gate submission; the caller localizes the returned code.
 */
export const getToolParametersError = (text: string): ToolParametersError | null => {
  if (!text.trim()) {
    return { code: 'empty' };
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch (e) {
    return { code: 'parseError', detail: e instanceof Error ? e.message : 'Invalid JSON' };
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    return { code: 'notObject' };
  }
  // The gateway requires the function parameters to be a JSON Schema object with a
  // `properties` map; flag a missing/invalid one here instead of surfacing a 400.
  const properties = (parsed as Record<string, unknown>)['properties'];
  if (typeof properties !== 'object' || properties === null || Array.isArray(properties)) {
    return { code: 'missingProperties' };
  }
  return null;
};

/**
 * Maps a playground tool into the OpenAI-style `{type:'function', function:{...}}` wire shape sent
 * to the gateway and recorded on a saved trace. Assumes `tool.params` is valid JSON Schema text
 * (callers gate on {@link getToolParametersError}), so the parse is safe.
 */
export const toWireTool = (tool: PlaygroundTool) => ({
  type: 'function' as const,
  function: {
    name: tool.name.trim(),
    ...(tool.description.trim() ? { description: tool.description.trim() } : {}),
    parameters: JSON.parse(tool.params),
    ...(tool.strict !== undefined ? { strict: tool.strict } : {}),
  },
});

/**
 * Builds the OpenAI `response_format` envelope from the playground's response-format controls, or
 * `undefined` for plain text. Assumes the schema text is valid JSON for `json_schema` (callers gate
 * on the schema validation), so the parse is safe.
 */
export const buildResponseFormat = (
  type: ResponseFormatType,
  schemaText: string,
  options: ResponseSchemaOptions = { name: 'response_schema', strict: true },
): ResponseFormat | undefined => {
  if (type === 'json_object') {
    return { type: 'json_object' };
  }
  if (type === 'json_schema') {
    return {
      type: 'json_schema',
      json_schema: { ...options, schema: JSON.parse(schemaText) },
    };
  }
  return undefined;
};
