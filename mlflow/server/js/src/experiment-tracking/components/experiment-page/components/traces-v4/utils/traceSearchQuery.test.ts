import { compileFilterModel } from './filterModel';
import type { ExpectationAssessment } from '@databricks/web-shared/model-trace-explorer';
import { describe, expect, test } from '@jest/globals';
import { FilterOp, type FilterFieldDef } from '@databricks/web-shared/traces-table';
import { makeFeedbackAssessment, makeTrace } from '../test-utils/mockTraces';
import { buildTraceSearchFields } from './traceSearchSuggestions';
import { getTraceSearchQuerySuggestions, parseTraceSearchQuery } from './traceSearchQuery';

const makeExpectation = (name: string, value: string | number | boolean): ExpectationAssessment => ({
  assessment_id: `expectation-${name}-${value}`,
  assessment_name: name,
  trace_id: 'trace-1',
  source: { source_type: 'HUMAN', source_id: 'test-user' },
  create_time: '2025-01-01T00:00:00Z',
  last_update_time: '2025-01-01T00:00:00Z',
  expectation: { value },
});

const fields: FilterFieldDef[] = [
  {
    id: 'duration',
    label: 'Duration',
    operators: [
      FilterOp.EQUALS,
      FilterOp.NOT_EQUALS,
      FilterOp.GREATER_THAN,
      FilterOp.LESS_THAN,
      FilterOp.GREATER_THAN_OR_EQUALS,
      FilterOp.LESS_THAN_OR_EQUALS,
    ],
    valueInput: 'number',
  },
  {
    id: 'state',
    label: 'State',
    operators: [FilterOp.EQUALS, FilterOp.IN],
    valueInput: 'select',
    options: [
      { value: 'OK', label: 'OK' },
      { value: 'ERROR', label: 'Error' },
    ],
  },
  {
    id: 'assessment',
    label: 'Feedback',
    operators: [FilterOp.EQUALS],
    valueInput: 'text',
    requiresKey: true,
  },
  {
    id: 'expectation',
    label: 'Expectation',
    operators: [FilterOp.EQUALS],
    valueInput: 'text',
    requiresKey: true,
  },
  {
    id: 'rationale',
    label: 'Scorer rationale',
    operators: [FilterOp.CONTAINS],
    valueInput: 'text',
    requiresKey: true,
  },
  {
    id: 'tag',
    label: 'Tag',
    operators: [FilterOp.EQUALS, FilterOp.NOT_EQUALS],
    valueInput: 'text',
    requiresKey: true,
  },
];

const spanAttributeField: FilterFieldDef = {
  id: 'span_attribute',
  label: 'Span attribute',
  operators: [FilterOp.EQUALS, FilterOp.CONTAINS, FilterOp.RLIKE],
  valueInput: 'text',
  requiresKey: true,
};

const traces = [
  makeTrace('trace-1', {
    execution_duration: '2s',
    assessments: [
      makeFeedbackAssessment('groundedness score', 'very good', { rationale: 'The answer is supported' }),
      makeFeedbackAssessment('yes-key', 'yes'),
    ],
    tags: { env: 'prod', 'owner name': 'alice' },
  }),
];

const searchFields = buildTraceSearchFields(fields, traces);
const fieldsWithSpanAttributes = [...fields, spanAttributeField];
const searchFieldsWithSpanAttributes = buildTraceSearchFields(fieldsWithSpanAttributes, traces);

describe('parseTraceSearchQuery', () => {
  test('parses scorer rationale text as a structured filter', () => {
    const parsed = parseTraceSearchQuery('rationale."groundedness score" contains "supported"', fields, searchFields);
    expect(parsed).toMatchObject({
      status: 'complete',
      clause: {
        field: 'rationale',
        key: 'groundedness score',
        operator: FilterOp.CONTAINS,
        value: 'supported',
      },
    });
  });

  test('suggests and parses the attributes namespace without observed span keys', () => {
    expect(
      getTraceSearchQuerySuggestions('attributes', fieldsWithSpanAttributes, searchFieldsWithSpanAttributes),
    ).toEqual([
      {
        id: 'query-key:span_attribute:namespace',
        kind: 'key',
        label: 'attributes.',
        query: 'attributes.',
      },
    ]);

    const parsed = parseTraceSearchQuery(
      "attributes.sidekick.skills.name CONTAINS 'search'",
      fieldsWithSpanAttributes,
      searchFieldsWithSpanAttributes,
    );
    expect(parsed.clause).toEqual({
      field: 'span_attribute',
      key: 'sidekick.skills.name',
      operator: FilterOp.CONTAINS,
      value: 'search',
    });
  });

  test('parses quoted dotted keys and values into the existing filter clause shape', () => {
    expect(parseTraceSearchQuery('feedback."groundedness score" = "very good"', fields, searchFields)).toMatchObject({
      status: 'complete',
      clause: {
        field: 'assessment',
        key: 'groundedness score',
        operator: FilterOp.EQUALS,
        value: 'very good',
      },
    });
  });

  test.each([
    ['metadata."my key" = "chosen"', 'my key'],
    ["metadata.'my key' = 'chosen'", 'my key'],
    ["metadata.my-key = 'chosen'", 'my-key'],
    ["metadata.v1.0 = 'chosen'", 'v1.0'],
  ])('parses metadata filter %s', (query, key) => {
    const metadataField: FilterFieldDef = {
      id: 'metadata',
      label: 'Metadata',
      operators: [FilterOp.EQUALS],
      valueInput: 'text',
      requiresKey: true,
    };

    expect(parseTraceSearchQuery(query, [metadataField], [])).toMatchObject({
      status: 'complete',
      clause: { field: 'metadata', key, operator: FilterOp.EQUALS, value: 'chosen' },
    });
  });

  test('rejects a quoted span attribute key containing a backslash', () => {
    expect(
      parseTraceSearchQuery(
        String.raw`attributes."bad\key" = 'value'`,
        fieldsWithSpanAttributes,
        searchFieldsWithSpanAttributes,
      ),
    ).toMatchObject({
      status: 'invalid',
      stage: 'key',
      key: String.raw`bad\key`,
    });
  });

  test('narrows an unfinished quoted value using observed values', () => {
    const suggestions = getTraceSearchQuerySuggestions('feedback.yes-key = "y', fields, searchFields);

    expect(suggestions.some((suggestion) => suggestion.label.endsWith("= 'yes'"))).toBe(true);
    expect(suggestions.every((suggestion) => suggestion.kind === 'value' || suggestion.kind === 'apply')).toBe(true);
  });

  test('rejects duration equality operators using the narrowed search field definition', () => {
    expect(parseTraceSearchQuery('latency = 100', fields, searchFields)).toMatchObject({
      status: 'invalid',
      structured: true,
    });
    expect(parseTraceSearchQuery('latency != 100', fields, searchFields)).toMatchObject({
      status: 'invalid',
      structured: true,
    });
  });

  test('normalizes a supported latency range with a seconds unit', () => {
    expect(parseTraceSearchQuery('latency >= 2 s', fields, searchFields).clause).toEqual({
      field: 'duration',
      operator: FilterOp.GREATER_THAN_OR_EQUALS,
      value: '2000',
    });
  });

  test('recognizes an unknown operator without treating it as text search', () => {
    const parsed = parseTraceSearchQuery('feedback.groundedness ~= yes', fields, searchFields);
    expect(parsed).toMatchObject({
      status: 'invalid',
      recognized: true,
      structured: true,
    });

    const suggestions = getTraceSearchQuerySuggestions('feedback.groundedness ~= yes', fields, searchFields);
    expect(suggestions.some((suggestion) => suggestion.label === 'feedback.groundedness =')).toBe(true);
    expect(suggestions.some((suggestion) => suggestion.label.includes('~='))).toBe(false);
  });

  test('uses canonical syntax in keyed and value suggestions', () => {
    const suggestions = getTraceSearchQuerySuggestions('tag.', fields, searchFields);
    expect(suggestions[0]).toMatchObject({
      label: 'tag.env',
      query: 'tag.env',
    });

    const valueSuggestions = getTraceSearchQuerySuggestions('tag.env =', fields, searchFields);
    expect(valueSuggestions.some((suggestion) => suggestion.label === "tag.env = 'prod'")).toBe(true);
    expect(valueSuggestions.some((suggestion) => suggestion.query === "tag.env = 'prod'")).toBe(true);
  });

  test('caps keyed completions at five choices', () => {
    const manyKeys = Array.from({ length: 7 }, (_, index) => makeFeedbackAssessment(`key-${index}`, 'value'));
    const manySearchFields = buildTraceSearchFields(fields, [makeTrace('many-keys', { assessments: manyKeys })]);

    expect(getTraceSearchQuerySuggestions('feedback.', fields, manySearchFields)).toHaveLength(5);
  });

  test('does not expose cost as a query-language field', () => {
    expect(
      getTraceSearchQuerySuggestions('cost', [...fields, { ...fields[0], id: 'cost', label: 'Cost' }], searchFields),
    ).toEqual([]);
  });
});

describe('feedback and expectation query namespaces', () => {
  const sharedFields = buildTraceSearchFields(fields, [
    makeTrace('shared', {
      assessments: [makeFeedbackAssessment('quality', 'pass'), makeExpectation('quality', 'gold')],
    }),
  ]);

  test.each([
    ['feedback', 'assessment', 'pass', 'gold'],
    ['expectation', 'expectation', 'gold', 'pass'],
  ])('keeps %s values and compiled clauses separate', (namespace, field, value, otherValue) => {
    const suggestions = getTraceSearchQuerySuggestions(`${namespace}.quality =`, fields, sharedFields);
    expect(suggestions.map((suggestion) => suggestion.clause?.value)).toEqual([value]);
    expect(suggestions.some((suggestion) => suggestion.label.includes(otherValue))).toBe(false);
    const parsed = parseTraceSearchQuery(`${namespace}.quality = '${value}'`, fields, sharedFields);
    expect(parsed.clause).toEqual({
      field,
      key: 'quality',
      operator: FilterOp.EQUALS,
      value,
    });
    expect(compileFilterModel([parsed.clause!])).toEqual([`${namespace}.\`quality\` = '${value}'`]);
    expect(suggestions[0].clause).toEqual(parsed.clause);
  });

  test.each(['feedback', 'expectation'])('parses quoted and unobserved %s keys without rows', (namespace) => {
    const parsed = parseTraceSearchQuery(`${namespace}."judge.score name" = "very good"`, fields, []);
    expect(parsed.status).toBe('complete');
    expect(compileFilterModel([parsed.clause!])).toEqual([`${namespace}.\`judge.score name\` = 'very good'`]);
  });

  test('rejects the internal assessment ID as public syntax', () => {
    expect(parseTraceSearchQuery('assessment.quality = pass', fields, sharedFields)).toMatchObject({
      status: 'invalid',
      structured: true,
    });
    expect(getTraceSearchQuerySuggestions('assessment.', fields, sharedFields)).toEqual([]);
  });

  test.each(['feedback.', 'feedback.quality', 'feedback.quality =', 'expectation.', 'expectation.quality ='])(
    'never displays assessment suggestions for %s',
    (query) => {
      const suggestions = getTraceSearchQuerySuggestions(query, fields, sharedFields);
      expect(suggestions.length).toBeGreaterThan(0);
      expect(suggestions.every(({ label, query: completion }) => !/assessment/i.test(label + completion))).toBe(true);
    },
  );
});

describe('text-only progressive completions', () => {
  test.each(['latency', 'latency '])('offers operators immediately for %s', (query) => {
    expect(
      getTraceSearchQuerySuggestions(query, fields, searchFields).map(({ query: completion }) => completion),
    ).toEqual(['latency > ', 'latency < ', 'latency >= ', 'latency <= ']);
    expect(parseTraceSearchQuery(query, fields, searchFields)).toMatchObject({
      status: 'partial',
      structured: true,
      bareField: true,
    });
  });

  test.each(['state', 'feedback', 'tag'])('marks exact field alias %s as literal-search eligible', (query) => {
    expect(parseTraceSearchQuery(query, fields, searchFields)).toMatchObject({
      status: 'partial',
      structured: true,
      bareField: true,
    });
  });

  test.each(['latency >', 'latency >= 2 s', 'feedback.', 'feedback.quality', 'state ='])(
    'does not mark structured syntax %s as a bare field',
    (query) => {
      expect(parseTraceSearchQuery(query, fields, searchFields).bareField).toBeFalsy();
    },
  );

  test('offers observed keys immediately for a complete namespace', () => {
    expect(getTraceSearchQuerySuggestions('feedback', fields, searchFields).map(({ query }) => query)).toEqual([
      "feedback.'groundedness score'",
      'feedback.yes-key',
    ]);
  });

  test.each(['feedback', 'expectation'])('completes a partial inequality operator for %s', (namespace) => {
    const enabledFields = fields.map((field) =>
      field.requiresKey ? { ...field, operators: [FilterOp.EQUALS, FilterOp.NOT_EQUALS] } : field,
    );
    const enabledSearchFields = buildTraceSearchFields(enabledFields, traces);
    expect(
      getTraceSearchQuerySuggestions(`${namespace}.score !`, enabledFields, enabledSearchFields).map(
        ({ query }) => query,
      ),
    ).toEqual([`${namespace}.score != `]);
    expect(parseTraceSearchQuery(`${namespace}.score IS NULL`, enabledFields, enabledSearchFields)).toMatchObject({
      status: 'invalid',
      stage: 'operator',
    });
    const parsed = parseTraceSearchQuery(`${namespace}.score != 'pass'`, enabledFields, enabledSearchFields);
    expect(compileFilterModel([parsed.clause!])).toEqual([`${namespace}.\`score\` != 'pass'`]);
  });

  describe('numeric range queries for feedback and expectation', () => {
    const rangeOperators = [
      FilterOp.EQUALS,
      FilterOp.NOT_EQUALS,
      FilterOp.GREATER_THAN,
      FilterOp.LESS_THAN,
      FilterOp.GREATER_THAN_OR_EQUALS,
      FilterOp.LESS_THAN_OR_EQUALS,
    ];
    const rangeFields: FilterFieldDef[] = fields.map((field) =>
      field.id === 'assessment' || field.id === 'expectation'
        ? {
            ...field,
            operators: rangeOperators,
            getValueOptions: (_key: string, operator?: FilterOp) =>
              operator &&
              (operator === FilterOp.GREATER_THAN ||
                operator === FilterOp.LESS_THAN ||
                operator === FilterOp.GREATER_THAN_OR_EQUALS ||
                operator === FilterOp.LESS_THAN_OR_EQUALS)
                ? [{ value: '0.5', label: '0.5' }]
                : [
                    { value: '0.5', label: '0.5' },
                    { value: 'yes', label: 'yes' },
                  ],
          }
        : field,
    );
    const rangeSearchFields = buildTraceSearchFields(rangeFields, traces);

    test.each([
      [
        'feedback.conciseness < 0.4',
        'assessment',
        'conciseness',
        FilterOp.LESS_THAN,
        '0.4',
        'feedback.`conciseness` < 0.4',
      ],
      [
        'feedback.conciseness >= 0.75',
        'assessment',
        'conciseness',
        FilterOp.GREATER_THAN_OR_EQUALS,
        '0.75',
        'feedback.`conciseness` >= 0.75',
      ],
      ['expectation.target > 1', 'expectation', 'target', FilterOp.GREATER_THAN, '1', 'expectation.`target` > 1'],
      [
        'expectation.target <= -2.5',
        'expectation',
        'target',
        FilterOp.LESS_THAN_OR_EQUALS,
        '-2.5',
        'expectation.`target` <= -2.5',
      ],
    ])('parses %s into a filter clause and compiles unquoted', (query, field, key, operator, value, compiled) => {
      const parsed = parseTraceSearchQuery(query, rangeFields, rangeSearchFields);
      expect(parsed).toMatchObject({
        status: 'complete',
        stage: 'complete',
        clause: { field, key, operator, value },
      });
      expect(compileFilterModel([parsed.clause!])).toEqual([compiled]);
    });

    test.each([
      'feedback.conciseness < abc',
      'feedback.conciseness > +1',
      'expectation.target <= Infinity',
      'expectation.target >= 1e309',
    ])('rejects invalid numeric range query %s and offers no apply suggestion', (query) => {
      expect(parseTraceSearchQuery(query, rangeFields, rangeSearchFields)).toMatchObject({
        status: 'invalid',
        stage: 'value',
        structured: true,
      });
      const suggestions = getTraceSearchQuerySuggestions(query, rangeFields, rangeSearchFields);
      expect(suggestions.some((suggestion) => suggestion.kind === 'apply')).toBe(false);
    });

    test('formats range values unquoted, keeps equality values quoted, and filters categorical options', () => {
      const rangeSuggestions = getTraceSearchQuerySuggestions(
        'feedback.conciseness < 0.4',
        rangeFields,
        rangeSearchFields,
      );
      expect(rangeSuggestions[0]).toMatchObject({
        kind: 'apply',
        label: 'feedback.conciseness < 0.4',
      });

      const equalitySuggestions = getTraceSearchQuerySuggestions(
        'feedback.conciseness = 0.4',
        rangeFields,
        rangeSearchFields,
      );
      expect(equalitySuggestions[0]).toMatchObject({
        kind: 'apply',
        label: "feedback.conciseness = '0.4'",
      });

      const rangeValueSuggestions = getTraceSearchQuerySuggestions(
        'feedback.yes-key < ',
        rangeFields,
        rangeSearchFields,
      );
      expect(rangeValueSuggestions.map((suggestion) => suggestion.label)).toEqual(['feedback.yes-key < 0.5']);
      expect(rangeValueSuggestions.map((suggestion) => suggestion.query)).toEqual(['feedback.yes-key < 0.5']);

      expect(
        getTraceSearchQuerySuggestions('feedback.conciseness ', rangeFields, rangeSearchFields)
          .filter((suggestion) => suggestion.kind === 'operator')
          .map((suggestion) => suggestion.query),
      ).toEqual([
        'feedback.conciseness = ',
        'feedback.conciseness != ',
        'feedback.conciseness > ',
        'feedback.conciseness < ',
        'feedback.conciseness >= ',
      ]);

      expect(
        getTraceSearchQuerySuggestions('feedback.conciseness ', rangeFields, rangeSearchFields, 6)
          .filter((suggestion) => suggestion.kind === 'operator')
          .map((suggestion) => suggestion.query),
      ).toEqual([
        'feedback.conciseness = ',
        'feedback.conciseness != ',
        'feedback.conciseness > ',
        'feedback.conciseness < ',
        'feedback.conciseness >= ',
        'feedback.conciseness <= ',
      ]);

      const prefixedKeySearchFields = buildTraceSearchFields(rangeFields, [
        makeTrace('trace-quality', { assessments: [makeFeedbackAssessment('quality_score', 0.5)] }),
      ]);
      expect(
        getTraceSearchQuerySuggestions('feedback.quality ', rangeFields, prefixedKeySearchFields).map(
          (suggestion) => suggestion.query,
        ),
      ).toEqual([
        'feedback.quality_score',
        'feedback.quality = ',
        'feedback.quality != ',
        'feedback.quality > ',
        'feedback.quality < ',
      ]);

      const spacedKeySearchFields = buildTraceSearchFields(rangeFields, [
        makeTrace('trace-answer', {
          assessments: [makeFeedbackAssessment('answer quality', 0.5), makeFeedbackAssessment('answer relevance', 0.8)],
        }),
      ]);
      expect(
        getTraceSearchQuerySuggestions('feedback.answer ', rangeFields, spacedKeySearchFields).map(
          (suggestion) => suggestion.query,
        ),
      ).toEqual([
        "feedback.'answer quality'",
        "feedback.'answer relevance'",
        'feedback.answer = ',
        'feedback.answer != ',
        'feedback.answer > ',
      ]);

      expect(
        getTraceSearchQuerySuggestions('feedback.conciseness <', rangeFields, rangeSearchFields)
          .filter((suggestion) => suggestion.kind === 'operator')
          .map((suggestion) => suggestion.query),
      ).toEqual(['feedback.conciseness < ', 'feedback.conciseness <= ']);

      expect(
        getTraceSearchQuerySuggestions('feedback.conciseness >', rangeFields, rangeSearchFields)
          .filter((suggestion) => suggestion.kind === 'operator')
          .map((suggestion) => suggestion.query),
      ).toEqual(['feedback.conciseness > ', 'feedback.conciseness >= ']);
    });
  });
});

describe('IN list typeahead', () => {
  test('parses compact lists and normalizes fixed options', () => {
    expect(parseTraceSearchQuery('STATE in(ok, "ERROR")', fields, searchFields).clause).toEqual({
      field: 'state',
      key: undefined,
      operator: FilterOp.IN,
      value: '',
      values: ['OK', 'ERROR'],
    });
  });

  test('preserves punctuation, apostrophes, and backslashes in quoted values', () => {
    const inFields: FilterFieldDef[] = [
      { id: 'trace_name', label: 'Trace name', operators: [FilterOp.IN], valueInput: 'text' },
    ];
    expect(
      parseTraceSearchQuery(String.raw`Trace name in('O''Reilly, Inc. (main)', 'a\\b')`, inFields, []).clause?.values,
    ).toEqual(["O'Reilly, Inc. (main)", String.raw`a\b`]);
  });

  test.each([
    'state IN ()',
    'state IN (OK,)',
    'state IN (OK ERROR)',
    'state IN (OK) extra',
    'state IN (unknown)',
    'state IN ("OK"x)',
    'feedback.score IN (a)',
  ])('rejects unsupported or malformed lists: %s', (input) => {
    expect(parseTraceSearchQuery(input, fields, searchFields).status).toBe('invalid');
  });

  test('keeps plain text containing IN available for full text search', () => {
    expect(parseTraceSearchQuery('lost in thought', fields, searchFields).structured).toBe(false);
  });

  test('closes the list when the selected suggestion matches the current item', () => {
    const [option] = getTraceSearchQuerySuggestions("state IN ('OK', 'error'", fields, searchFields);
    expect(option.query).toBe("state IN ('OK', 'ERROR')");
    expect(parseTraceSearchQuery(option.query, fields, searchFields).clause?.values).toEqual(['OK', 'ERROR']);
  });

  test('offers the matching unused candidate and keeps the list editable', () => {
    expect(getTraceSearchQuerySuggestions('state I', fields, searchFields)).toEqual([
      expect.objectContaining({ kind: 'operator', query: 'state IN (' }),
    ]);
    const [option] = getTraceSearchQuerySuggestions("state IN ('OK', 'er", fields, searchFields);
    expect(option).toMatchObject({
      kind: 'value',
      query: "state IN ('OK', 'ERROR'",
      label: "state IN ('OK', 'ERROR')",
    });
    expect(parseTraceSearchQuery(option.query, fields, searchFields).status).toBe('partial');
    expect(getTraceSearchQuerySuggestions(option.label, fields, searchFields)).toEqual([
      expect.objectContaining({
        kind: 'apply',
        label: option.label,
        clause: expect.objectContaining({ values: ['OK', 'ERROR'] }),
      }),
    ]);
  });
});
