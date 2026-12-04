import { TRACE_ID_PREFIX } from '../constants';
import type { SerializedSpan } from '../entities/span';
import type { SerializedSpanLink } from '../entities/span_link';
import { SpanStatusCode } from '../entities/span_status';
import { decodeIdFromBase64 } from './index';

/**
 * The tracking server returns spans as OpenTelemetry `Span` protos in protobuf JSON form:
 * snake_case field names, base64 IDs, attributes as `AnyValue` key-value lists, and default
 * values omitted. The server writes 64-bit integers as JSON numbers; standard protobuf JSON
 * writes them as strings, so both are accepted.
 */
type OtelProtoJsonInt64 = number | bigint | string;

export interface OtelProtoJsonAnyValue {
  string_value?: string;
  bool_value?: boolean;
  int_value?: OtelProtoJsonInt64;
  double_value?: number | string;
  array_value?: { values?: OtelProtoJsonAnyValue[] };
  kvlist_value?: { values?: OtelProtoJsonKeyValue[] };
  bytes_value?: string;
}

export interface OtelProtoJsonKeyValue {
  key: string;
  value?: OtelProtoJsonAnyValue;
}

export interface OtelProtoJsonSpan {
  trace_id: string;
  span_id: string;
  parent_span_id?: string;
  name?: string;
  kind?: string;
  start_time_unix_nano?: OtelProtoJsonInt64;
  end_time_unix_nano?: OtelProtoJsonInt64;
  attributes?: OtelProtoJsonKeyValue[];
  events?: {
    name?: string;
    time_unix_nano?: OtelProtoJsonInt64;
    attributes?: OtelProtoJsonKeyValue[];
  }[];
  links?: {
    trace_id: string;
    span_id: string;
    attributes?: OtelProtoJsonKeyValue[];
  }[];
  status?: { code?: string; message?: string };
}

/**
 * Convert a span returned by the tracking server into the `traces.json` span format, so that
 * it can be loaded with `Span.fromJson`. Corresponds to Python's `Span.from_otel_proto`.
 */
export function otelProtoJsonToSerializedSpan(span: OtelProtoJsonSpan): SerializedSpan {
  return {
    trace_id: span.trace_id,
    span_id: span.span_id,
    parent_span_id: span.parent_span_id ?? '',
    name: span.name ?? '',
    start_time_unix_nano: BigInt(span.start_time_unix_nano ?? 0),
    end_time_unix_nano: span.end_time_unix_nano ? BigInt(span.end_time_unix_nano) : null,
    status: {
      code: span.status?.code ?? SpanStatusCode.UNSET,
      message: span.status?.message ?? '',
    },
    attributes: Object.fromEntries(
      (span.attributes ?? []).map(({ key, value }) => [
        key,
        encodeAttributeValue(decodeAnyValue(value)),
      ]),
    ),
    events: (span.events ?? []).map((event) => ({
      name: event.name ?? '',
      time_unix_nano: BigInt(event.time_unix_nano ?? 0),
      attributes: decodeKeyValues(event.attributes),
    })),
    links: (span.links ?? []).map(
      (link): SerializedSpanLink => ({
        trace_id: TRACE_ID_PREFIX + decodeIdFromBase64(link.trace_id),
        span_id: decodeIdFromBase64(link.span_id),
        attributes: link.attributes?.length ? decodeKeyValues(link.attributes) : null,
      }),
    ),
  };
}

/**
 * The server returns decoded attribute values, and a span reads a string attribute by parsing
 * it as JSON. A string is therefore JSON-encoded, otherwise "123" would be read back as a
 * number. Other values are kept as they are: encoding them would make the span parse them
 * again, which rounds integers beyond the safe range.
 */
function encodeAttributeValue(value: unknown): unknown {
  return typeof value === 'string' ? JSON.stringify(value) : value;
}

function decodeKeyValues(keyValues: OtelProtoJsonKeyValue[] = []): Record<string, unknown> {
  return Object.fromEntries(keyValues.map(({ key, value }) => [key, decodeAnyValue(value)]));
}

function decodeAnyValue(value: OtelProtoJsonAnyValue | undefined): unknown {
  if (value?.string_value !== undefined) {
    return value.string_value;
  }
  if (value?.bool_value !== undefined) {
    return value.bool_value;
  }
  if (value?.int_value !== undefined) {
    return decodeInt64(value.int_value);
  }
  if (value?.double_value !== undefined) {
    return value.double_value;
  }
  if (value?.array_value !== undefined) {
    return (value.array_value.values ?? []).map(decodeAnyValue);
  }
  if (value?.kvlist_value !== undefined) {
    return decodeKeyValues(value.kvlist_value.values);
  }
  if (value?.bytes_value !== undefined) {
    return value.bytes_value;
  }
  // An AnyValue with no field set is how a null value is encoded.
  return null;
}

function decodeInt64(value: OtelProtoJsonInt64): number | bigint {
  if (typeof value !== 'string') {
    return value;
  }
  const parsed = BigInt(value);
  return parsed >= Number.MIN_SAFE_INTEGER && parsed <= Number.MAX_SAFE_INTEGER
    ? Number(parsed)
    : parsed;
}
