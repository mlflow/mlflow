import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { FAILSAFE_SCHEMA, safeLoad, Schema, Type } from 'js-yaml';

// js-yaml 3's JSON_SCHEMA still resolves YAML 1.1 numbers such as 10:30.
const recordYamlSchemaDefinition = {
  include: [FAILSAFE_SCHEMA],
  implicit: [
    new Type('tag:yaml.org,2002:null', {
      kind: 'scalar',
      resolve: (value: string | null) => value === null || value === 'null',
      construct: () => null,
    }),
    new Type('tag:yaml.org,2002:bool', {
      kind: 'scalar',
      resolve: (value: string | null) => value === 'true' || value === 'false',
      construct: (value: string) => value === 'true',
    }),
    new Type('tag:yaml.org,2002:float', {
      kind: 'scalar',
      // js-yaml 3 emits small numbers as 1.e-7.
      resolve: (value: string | null) => value !== null && /^-?(0|[1-9]\d*)(\.\d*)?([eE][+-]?\d+)?$/.test(value),
      construct: Number,
    }),
  ],
};
const recordYamlSchema = new Schema(recordYamlSchemaDefinition);

interface UseDatasetRecordEditorStateParams {
  /**
   * Stable identifier for the source record. Editor state resets when this changes.
   * Pass `undefined` for "new record" flows — the editor then sticks to its initial value
   * for the lifetime of the mount.
   */
  recordId?: string;
  /** Source-of-truth dictionary. Read once per `recordId` change, ignored on refetch. */
  initialValue: Record<string, unknown> | undefined;
}

interface UseDatasetRecordEditorStateResult {
  /** JSON string the editor displays (and mutates via onChange). */
  text: string;
  setText: (next: string) => void;
  yamlDraft: string | undefined;
  setYamlText: (next: string) => void;
  /** Parsed record when the draft is valid. Empty text parses to `{}`. */
  parsed: Record<string, unknown> | undefined;
  isDirty: boolean;
  isValid: boolean;
  /**
   * Raw parse error message (e.g. `"Unexpected token } in JSON at position 47"`) when the
   * text is invalid, otherwise `undefined`. Surfaced for diagnostics — UI surfaces typically
   * show a localized "Invalid JSON" string driven by `!isValid` instead.
   */
  parseError: string | undefined;
  /**
   * Reset both `text` and the dirty `baseline`. Pass `nextBaseline` to advance to an explicit
   * post-save value rather than re-reading `latestInitialTextRef` — needed for save-success
   * paths so the new baseline matches the text the user just submitted, independent of when
   * the upstream re-render flushes.
   */
  reset: (nextBaseline?: string) => void;
}

interface RecordDraft {
  text: string;
  yamlDraft?: string;
  yamlError?: string;
}

interface ParseResult {
  value: Record<string, unknown> | undefined;
  error: string | undefined;
}

const stringifyOrEmpty = (value: Record<string, unknown> | undefined): string =>
  value === undefined ? '' : JSON.stringify(value, null, 2);

const parseRecordObject = (text: string): ParseResult => {
  if (text.trim() === '') return { value: {}, error: undefined };
  try {
    const value = JSON.parse(text);
    if (value && typeof value === 'object' && !Array.isArray(value)) {
      return { value: value as Record<string, unknown>, error: undefined };
    }
    return { value: undefined, error: 'JSON must be an object (not an array or primitive)' };
  } catch (e) {
    return { value: undefined, error: e instanceof Error ? e.message : 'Invalid JSON' };
  }
};

/**
 * Tracks an inputs or expectations draft and its canonical JSON representation. Both editors
 * share the same save, discard, and dirty-state handling.
 *
 * The dirty comparison uses a `baseline` snapshot that only advances on `recordId` change or
 * explicit `reset()` — never on server-side refetch. That way a concurrent edit landing in the
 * cache cannot silently arm the Save button against an untouched draft and overwrite the new
 * server state on the next click.
 *
 * Empty text is treated as the empty object `{}` so emptying the editor commits an explicit
 * write rather than silently dropping the field.
 */
export const useDatasetRecordEditorState = ({
  recordId,
  initialValue,
}: UseDatasetRecordEditorStateParams): UseDatasetRecordEditorStateResult => {
  const initialTextForCurrentRecord = useMemo(() => stringifyOrEmpty(initialValue), [initialValue]);

  // Track the freshest initialValue without making it a reset/dirty trigger.
  const latestInitialTextRef = useRef(initialTextForCurrentRecord);
  useEffect(() => {
    latestInitialTextRef.current = initialTextForCurrentRecord;
  }, [initialTextForCurrentRecord]);

  const [draft, setDraft] = useState<RecordDraft>({ text: initialTextForCurrentRecord });
  const [baseline, setBaseline] = useState(initialTextForCurrentRecord);

  // Reset only when the underlying record changes — not on every refetch.
  useEffect(() => {
    setDraft({ text: latestInitialTextRef.current });
    setBaseline(latestInitialTextRef.current);
  }, [recordId]);

  const setText = useCallback((text: string) => setDraft({ text }), []);
  const setYamlText = useCallback((yamlDraft: string) => {
    try {
      if (!yamlDraft.trim()) {
        setDraft({ text: '', yamlDraft });
        return;
      }
      const value: unknown = safeLoad(yamlDraft, { schema: recordYamlSchema });
      if (!value || typeof value !== 'object' || Array.isArray(value)) {
        throw new Error('YAML must be an object');
      }
      // JSON serialization rejects cycles from YAML aliases. Reject non-finite values
      // explicitly so they cannot be silently converted to null.
      const text = JSON.stringify(
        value,
        (_key, item) => {
          if (typeof item === 'number' && !Number.isFinite(item)) {
            throw new Error('YAML numbers must be finite');
          }
          return item;
        },
        2,
      );
      setDraft({ text, yamlDraft });
    } catch (error) {
      const yamlError = error instanceof Error ? error.message : 'Invalid YAML';
      setDraft((previous) => ({ ...previous, yamlDraft, yamlError }));
    }
  }, []);

  const { text, yamlDraft, yamlError } = draft;
  const { value: parsedJson, error: jsonError } = useMemo(() => parseRecordObject(text), [text]);
  const parsed = yamlError === undefined ? parsedJson : undefined;
  const parseError = yamlError ?? jsonError;
  const isValid = parsed !== undefined;
  const isDirty = text !== baseline || yamlError !== undefined;

  const reset = useCallback((nextBaseline?: string) => {
    const next = nextBaseline ?? latestInitialTextRef.current;
    setDraft({ text: next });
    setBaseline(next);
  }, []);

  return { text, setText, yamlDraft, setYamlText, parsed, isDirty, isValid, parseError, reset };
};
