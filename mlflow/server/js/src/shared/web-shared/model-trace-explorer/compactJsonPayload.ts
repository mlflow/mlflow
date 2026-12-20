const JSON_PAYLOAD_KEYS = new Set([
  'mlflow.spanInputs',
  'mlflow.spanOutputs',
  'mlflow.chat.messages',
  'mlflow.chat.tools',
]);

// Escapes change JSON spelling, never its parsed value or numeric lexemes.
export const compactJsonPayload = (text: string): string => {
  const firstWideUnit = text.search(/[\u0100-\uffff]/);
  if (firstWideUnit < 0) return text;
  const maxWideUnits = Math.floor(text.length / 10);
  let wideUnits = 0;
  // Each escaped code unit adds five characters, so reject excess growth before allocating.
  for (let index = firstWideUnit; index < text.length; index++) {
    if (text.charCodeAt(index) > 0xff && ++wideUnits > maxWideUnits) return text;
  }
  try {
    JSON.parse(text);
  } catch {
    return text;
  }
  const encoder = new TextEncoder();
  const decoder = new TextDecoder();
  const escaped = text.replace(/[\u0100-\uffff]/g, (unit) => '\\u' + unit.charCodeAt(0).toString(16).padStart(4, '0'));
  // Flatten Latin-1-compatible text without retaining the original two-byte representation.
  return decoder.decode(encoder.encode(escaped));
};

export const compactTraceSpanPayloads = (span: unknown): unknown => {
  if (span === null || typeof span !== 'object' || !('attributes' in span)) return span;
  const { attributes } = span;
  if (!attributes || typeof attributes !== 'object') return span;
  if (Array.isArray(attributes)) {
    let result: unknown[] | undefined;
    for (let index = 0; index < attributes.length; index++) {
      const attribute = attributes[index];
      const value: unknown = attribute?.value?.string_value;
      if (typeof value !== 'string' || !JSON_PAYLOAD_KEYS.has(attribute.key)) continue;
      const compacted = compactJsonPayload(value);
      if (compacted === value) continue;
      result ??= attributes.slice();
      result[index] = { ...attribute, value: { ...attribute.value, string_value: compacted } };
    }
    return result ? { ...span, attributes: result } : span;
  }
  let result: Record<string, unknown> | undefined;
  for (const key of JSON_PAYLOAD_KEYS) {
    const value = (attributes as Record<string, unknown>)[key];
    if (typeof value !== 'string') continue;
    const compacted = compactJsonPayload(value);
    if (compacted === value) continue;
    result ??= { ...attributes };
    result[key] = compacted;
  }
  return result ? { ...span, attributes: result } : span;
};
