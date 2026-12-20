import { Span } from '../../../src/core/entities/span';
import { SpanStatusCode } from '../../../src/core/entities/span_status';
import { JSONBig } from '../../../src/core/utils/json';
import {
  otelProtoJsonToSerializedSpan,
  type OtelProtoJsonSpan,
} from '../../../src/core/utils/otel_proto_json';

const TRACE_ID_HEX = '18f5ab45c3a5ca46d2c0fbd0864638f0';
const TRACE_ID_BASE64 = 'GPWrRcOlykbSwPvQhkY48A==';
const ROOT_SPAN_ID_HEX = '3407eaf4302bba85';
const ROOT_SPAN_ID_BASE64 = 'NAfq9DAruoU=';
const CHILD_SPAN_ID_HEX = 'c05c7fe25cd825a6';
const CHILD_SPAN_ID_BASE64 = 'wFx/4lzYJaY=';

function fromServer(span: OtelProtoJsonSpan) {
  return Span.fromJson(otelProtoJsonToSerializedSpan(span));
}

describe('otelProtoJsonToSerializedSpan', () => {
  it('converts a span returned by the tracking server', () => {
    // Parsed the way the client parses a response, so the nanosecond timestamps are bigints.
    const serverSpan = JSONBig.parse(`{
      "trace_id": "${TRACE_ID_BASE64}",
      "span_id": "${CHILD_SPAN_ID_BASE64}",
      "parent_span_id": "${ROOT_SPAN_ID_BASE64}",
      "name": "child-span",
      "kind": "SPAN_KIND_INTERNAL",
      "start_time_unix_nano": 1796369107522000000,
      "end_time_unix_nano": 1796369107522280833,
      "attributes": [
        {"key": "mlflow.traceRequestId", "value": {"string_value": "tr-${TRACE_ID_HEX}"}},
        {"key": "mlflow.spanType", "value": {"string_value": "LLM"}},
        {"key": "mlflow.spanInputs", "value": {"kvlist_value": {"values": [
          {"key": "question", "value": {"string_value": "What is MLflow?"}},
          {"key": "nested", "value": {"kvlist_value": {"values": [
            {"key": "list", "value": {"array_value": {"values": [
              {"int_value": 1}, {"string_value": "two"}, {}, {"double_value": 3.5}
            ]}}}
          ]}}}
        ]}}},
        {"key": "mlflow.spanOutputs", "value": {"string_value": "An ML platform"}}
      ],
      "events": [{
        "time_unix_nano": 1796369107522100000,
        "name": "custom-event",
        "attributes": [
          {"key": "event.key", "value": {"string_value": "event-value"}},
          {"key": "event.count", "value": {"int_value": 3}}
        ]
      }],
      "status": {"code": "STATUS_CODE_ERROR", "message": "boom"}
    }`) as OtelProtoJsonSpan;

    const span = fromServer(serverSpan);

    expect(span.traceId).toBe(`tr-${TRACE_ID_HEX}`);
    expect(span.spanId).toBe(CHILD_SPAN_ID_HEX);
    expect(span.parentId).toBe(ROOT_SPAN_ID_HEX);
    expect(span.name).toBe('child-span');
    expect(span.spanType).toBe('LLM');
    expect(span.startTime).toEqual([1796369107, 522000000]);
    expect(span.endTime).toEqual([1796369107, 522280833]);
    expect(span.status.statusCode).toBe(SpanStatusCode.ERROR);
    expect(span.status.description).toBe('boom');
    expect(span.inputs).toEqual({
      question: 'What is MLflow?',
      nested: { list: [1, 'two', null, 3.5] },
    });
    expect(span.outputs).toBe('An ML platform');
    expect(span.events).toHaveLength(1);
    expect(span.events[0].name).toBe('custom-event');
    expect(span.events[0].timestamp).toBe(1796369107522100000n);
    expect(span.events[0].attributes).toEqual({ 'event.key': 'event-value', 'event.count': 3 });
  });

  it('keeps the type of every attribute value', () => {
    const span = fromServer({
      trace_id: TRACE_ID_BASE64,
      span_id: ROOT_SPAN_ID_BASE64,
      attributes: [
        { key: 'string', value: { string_value: 'plain string' } },
        { key: 'json_looking_string', value: { string_value: '{"a": 1}' } },
        { key: 'numeric_string', value: { string_value: '123' } },
        { key: 'empty_string', value: { string_value: '' } },
        { key: 'int', value: { int_value: 42 } },
        { key: 'zero', value: { int_value: 0 } },
        { key: 'double', value: { double_value: 1.5 } },
        { key: 'true', value: { bool_value: true } },
        { key: 'false', value: { bool_value: false } },
        { key: 'null' },
        { key: 'empty_object', value: { kvlist_value: {} } },
        { key: 'empty_array', value: { array_value: {} } },
        { key: 'bytes', value: { bytes_value: 'aGVsbG8=' } },
      ],
    });

    expect(span.attributes).toEqual({
      string: 'plain string',
      json_looking_string: '{"a": 1}',
      numeric_string: '123',
      empty_string: '',
      int: 42,
      zero: 0,
      double: 1.5,
      true: true,
      false: false,
      null: null,
      empty_object: {},
      empty_array: [],
      bytes: 'aGVsbG8=',
    });
  });

  it('fills in the fields that protobuf JSON omits', () => {
    const serialized = otelProtoJsonToSerializedSpan({
      trace_id: TRACE_ID_BASE64,
      span_id: ROOT_SPAN_ID_BASE64,
      status: {},
    });

    expect(serialized).toEqual({
      trace_id: TRACE_ID_BASE64,
      span_id: ROOT_SPAN_ID_BASE64,
      parent_span_id: '',
      name: '',
      start_time_unix_nano: 0n,
      end_time_unix_nano: null,
      status: { code: SpanStatusCode.UNSET, message: '' },
      attributes: {},
      events: [],
      links: [],
    });
    const span = Span.fromJson(serialized);
    expect(span.parentId).toBeNull();
    expect(span.endTime).toBeNull();
    expect(span.status.statusCode).toBe(SpanStatusCode.UNSET);
  });

  it('accepts 64-bit integers written as strings', () => {
    const span = fromServer({
      trace_id: TRACE_ID_BASE64,
      span_id: ROOT_SPAN_ID_BASE64,
      start_time_unix_nano: '1796369107447000000',
      end_time_unix_nano: '1796369107523678625',
      attributes: [
        { key: 'count', value: { int_value: '42' } },
        { key: 'negative', value: { int_value: '-7' } },
      ],
      events: [{ name: 'event', time_unix_nano: '1796369107500000000' }],
    });

    expect(span.startTime).toEqual([1796369107, 447000000]);
    expect(span.endTime).toEqual([1796369107, 523678625]);
    expect(span.attributes).toEqual({ count: 42, negative: -7 });
    expect(span.events[0].timestamp).toBe(1796369107500000000n);
  });

  it('does not round integers beyond the safe range', () => {
    // Parsed the way the client parses a response, so the large integers are bigints.
    const serverSpan = JSONBig.parse(`{
      "trace_id": "${TRACE_ID_BASE64}",
      "span_id": "${ROOT_SPAN_ID_BASE64}",
      "attributes": [
        {"key": "from_number", "value": {"int_value": 9007199254740993}},
        {"key": "from_string", "value": {"int_value": "9007199254740993"}},
        {"key": "mlflow.spanInputs", "value": {"kvlist_value": {"values": [
          {"key": "id", "value": {"int_value": 9007199254740993}},
          {"key": "ids", "value": {"array_value": {"values": [
            {"int_value": "-9007199254740993"}, {"int_value": 7}
          ]}}}
        ]}}}
      ]
    }`) as OtelProtoJsonSpan;

    const span = fromServer(serverSpan);

    expect(span.getAttribute('from_number')).toBe(9007199254740993n);
    expect(span.getAttribute('from_string')).toBe(9007199254740993n);
    expect(span.inputs).toEqual({ id: 9007199254740993n, ids: [-9007199254740993n, 7] });
  });

  it('converts span links', () => {
    const span = fromServer({
      trace_id: TRACE_ID_BASE64,
      span_id: ROOT_SPAN_ID_BASE64,
      links: [
        {
          trace_id: TRACE_ID_BASE64,
          span_id: CHILD_SPAN_ID_BASE64,
          attributes: [{ key: 'link.type', value: { string_value: 'follows_from' } }],
        },
        { trace_id: TRACE_ID_BASE64, span_id: CHILD_SPAN_ID_BASE64 },
      ],
    });

    expect(span.links).toEqual([
      expect.objectContaining({
        traceId: `tr-${TRACE_ID_HEX}`,
        spanId: CHILD_SPAN_ID_HEX,
        attributes: { 'link.type': 'follows_from' },
      }),
      expect.objectContaining({
        traceId: `tr-${TRACE_ID_HEX}`,
        spanId: CHILD_SPAN_ID_HEX,
        attributes: {},
      }),
    ]);
  });
});
