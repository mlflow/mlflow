import { describe, expect, jest, test } from '@jest/globals';
import { FilterOp, type FilterClause } from '@databricks/web-shared/traces-table';
import { renderHook } from '@testing-library/react';
import { createIntl, IntlProvider } from '@databricks/i18n';
import {
  compileFilterModel,
  compileTagFilters,
  isSupportedFilterClause,
  useMlflowTraceFilterFields,
  validateMetadataFilters,
} from './filterModel';

// These tests cover the filter fields with the new eval runs UI off; filterModel.newEvalRunsUi.test.tsx covers it on.
jest.mock('@mlflow/mlflow/src/common/utils/FeatureUtils', () => ({
  ...jest.requireActual<typeof import('@mlflow/mlflow/src/common/utils/FeatureUtils')>(
    '@mlflow/mlflow/src/common/utils/FeatureUtils',
  ),
  shouldEnableNewEvalRunsUi: jest.fn(() => false),
}));

test.each([
  ['input', 'request'],
  ['output', 'response'],
])('offers and compiles preview filters for %s', (field, previewField) => {
  const { result, rerender } = renderHook(
    ({ supported }) => useMlflowTraceFilterFields(undefined, undefined, { previewRegexSupported: supported }),
    {
      initialProps: { supported: false },
      wrapper: ({ children }) => <IntlProvider locale="en">{children}</IntlProvider>,
    },
  );
  expect(result.current.find(({ id }) => id === field)?.operators).toEqual([FilterOp.CONTAINS, FilterOp.EQUALS]);
  rerender({ supported: true });
  expect(result.current.find(({ id }) => id === field)?.operators).toEqual([
    FilterOp.CONTAINS,
    FilterOp.RLIKE,
    FilterOp.EQUALS,
  ]);
  expect(compileFilterModel([{ field, operator: FilterOp.RLIKE, value: "^O'Reilly[0-9]+$" }])).toEqual([
    `${previewField} RLIKE '^O''Reilly[0-9]+$'`,
  ]);
  expect(compileFilterModel([{ field, operator: FilterOp.EQUALS, value: 'Order 42' }])).toEqual([
    `${previewField} = 'Order 42'`,
  ]);
});

describe('compileFilterModel', () => {
  test('the empty model compiles to no clauses', () => {
    expect(compileFilterModel([])).toEqual([]);
  });

  test('an incomplete clause (empty value) drops from compilation', () => {
    expect(compileFilterModel([{ field: 'state', operator: FilterOp.EQUALS, value: '' }])).toEqual([]);
  });

  test.each([FilterOp.EQUALS, FilterOp.NOT_EQUALS])('defaults source %s to an exact comparison', (operator) => {
    expect(compileFilterModel([{ field: 'source', operator, value: 'app.py' }])).toEqual([
      `request_metadata."mlflow.source.name" ${operator} 'app.py'`,
    ]);
  });

  describe('per-field clause compilation (matches createMlflowSearchFilter)', () => {
    test.each<{ name: string; clause: FilterClause; expected: string }>([
      {
        name: 'state → status equality',
        clause: { field: 'state', operator: FilterOp.EQUALS, value: 'ERROR' },
        expected: "attributes.status = 'ERROR'",
      },
      {
        name: 'duration → numeric execution_time_ms with the chosen operator',
        clause: { field: 'duration', operator: FilterOp.GREATER_THAN, value: '1000' },
        expected: 'attributes.execution_time_ms > 1000',
      },
      {
        name: 'trace name equals → attributes.name equality',
        clause: { field: 'trace_name', operator: FilterOp.EQUALS, value: 'chat' },
        expected: "attributes.name = 'chat'",
      },
      {
        name: 'trace name contains → attributes.name ILIKE substring (backend has no CONTAINS token)',
        clause: { field: 'trace_name', operator: FilterOp.CONTAINS, value: 'chat' },
        expected: "attributes.name ILIKE '%chat%'",
      },
      {
        name: 'user → quoted request_metadata user',
        clause: { field: 'user', operator: FilterOp.EQUALS, value: 'alice' },
        expected: `request_metadata."mlflow.trace.user" = 'alice'`,
      },
      {
        name: 'session equality → dotted session metadata',
        clause: { field: 'session', operator: FilterOp.EQUALS, value: 'sess-1' },
        expected: "request_metadata.mlflow.trace.session = 'sess-1'",
      },
      {
        name: 'session contains → ILIKE on session metadata',
        clause: { field: 'session', operator: FilterOp.CONTAINS, value: 'sess' },
        expected: "request_metadata.mlflow.trace.session ILIKE '%sess%'",
      },
      {
        name: 'run name → run_id equality',
        clause: { field: 'run_name', operator: FilterOp.EQUALS, value: 'run-9' },
        expected: "attributes.run_id = 'run-9'",
      },
      {
        name: 'source equals → full name or its last path segment (what the Source column shows)',
        clause: { field: 'source', operator: FilterOp.EQUALS, value: 'app.py' },
        expected: `request_metadata."mlflow.source.name" RLIKE '(^|/)app\\.py$'`,
      },
      {
        name: 'source equals → regex and SQL-escaped displayed name',
        clause: { field: 'source', operator: FilterOp.EQUALS, value: "O'Reilly.app" },
        expected: `request_metadata."mlflow.source.name" RLIKE '(^|/)O''Reilly\\.app$'`,
      },
      {
        name: 'source not-equals → excludes the full name and the last path segment',
        clause: { field: 'source', operator: FilterOp.NOT_EQUALS, value: 'my_app.py' },
        expected: `request_metadata."mlflow.source.name" RLIKE '^(?!(?:.*/)?my_app\\.py$).*'`,
      },
      {
        name: 'source equals a path → exact full-name match',
        clause: { field: 'source', operator: FilterOp.EQUALS, value: '/Users/me/app.py' },
        expected: `request_metadata."mlflow.source.name" = '/Users/me/app.py'`,
      },
      {
        name: 'source not-equals a path → exact full-name exclusion',
        clause: { field: 'source', operator: FilterOp.NOT_EQUALS, value: '/Users/me/app.py' },
        expected: `request_metadata."mlflow.source.name" != '/Users/me/app.py'`,
      },
      {
        name: 'source contains → ILIKE substring (backend has no CONTAINS token)',
        clause: { field: 'source', operator: FilterOp.CONTAINS, value: 'app' },
        expected: `request_metadata."mlflow.source.name" ILIKE '%app%'`,
      },
      {
        name: 'input → span.content ILIKE substring',
        clause: { field: 'input', operator: FilterOp.CONTAINS, value: 'hello' },
        expected: "span.content ILIKE '%hello%'",
      },
      {
        name: 'output → span.content ILIKE substring',
        clause: { field: 'output', operator: FilterOp.CONTAINS, value: 'world' },
        expected: "span.content ILIKE '%world%'",
      },
      {
        name: 'span name equals → span.name ILIKE exact (case-insensitive, no CONTAINS token)',
        clause: { field: 'span_name', operator: FilterOp.EQUALS, value: 'my_span' },
        expected: "span.name ILIKE 'my\\_span'",
      },
      {
        name: 'span name contains → span.name ILIKE substring',
        clause: { field: 'span_name', operator: FilterOp.CONTAINS, value: 'span' },
        expected: "span.name ILIKE '%span%'",
      },
      {
        name: 'span name not-equals → span.name !=',
        clause: { field: 'span_name', operator: FilterOp.NOT_EQUALS, value: 'excluded' },
        expected: "span.name != 'excluded'",
      },
      {
        name: 'span type equals → span.type ILIKE exact',
        clause: { field: 'span_type', operator: FilterOp.EQUALS, value: 'LLM' },
        expected: "span.type ILIKE 'LLM'",
      },
      {
        name: 'span type contains → span.type ILIKE substring',
        clause: { field: 'span_type', operator: FilterOp.CONTAINS, value: 'chain' },
        expected: "span.type ILIKE '%chain%'",
      },
      {
        name: 'span status → span.status equality (exact match)',
        clause: { field: 'span_status', operator: FilterOp.EQUALS, value: 'ERROR' },
        expected: "span.status = 'ERROR'",
      },
      {
        name: 'span status not-equals → span.status !=',
        clause: { field: 'span_status', operator: FilterOp.NOT_EQUALS, value: 'OK' },
        expected: "span.status != 'OK'",
      },
    ])('$name', ({ clause, expected }) => {
      expect(compileFilterModel([clause], undefined, true)).toEqual([expected]);
    });
  });

  test('multiple complete clauses compile in order (buildFilter ANDs them)', () => {
    const model: FilterClause[] = [
      { field: 'state', operator: FilterOp.EQUALS, value: 'OK' },
      { field: 'duration', operator: FilterOp.LESS_THAN_OR_EQUALS, value: '500' },
    ];
    expect(compileFilterModel(model)).toEqual(["attributes.status = 'OK'", 'attributes.execution_time_ms <= 500']);
  });

  describe('arbitrary tag / metadata key clauses (read clause.key)', () => {
    test.each(['my key', 'my-key', '1key', 'v1.0', 'model.2b', 'in', 'from', 'case', '日本語'])(
      'quotes the metadata key %j',
      (key) => {
        expect(compileFilterModel([{ field: 'metadata', operator: FilterOp.CONTAINS, value: 'v', key }])).toEqual([
          `request_metadata.\`${key}\` ILIKE '%v%'`,
        ]);
      },
    );

    test.each(['my`key', 'my"key', 'my;key', 'my\\key', 'notes--v2', 'my/*key', 'my*/key', 'my\nkey'])(
      'rejects an unsupported metadata key %j before applying the draft',
      (key) => {
        const model = [{ field: 'metadata', operator: FilterOp.EQUALS, value: 'v', key }];
        expect(validateMetadataFilters(model, createIntl({ locale: 'en' }))).toContain('Metadata keys cannot');
        expect(compileFilterModel(model)).toEqual([]);
      },
    );

    test('quotes dotted metadata keys without changing valid values', () => {
      const model = [
        { field: 'metadata', operator: FilterOp.EQUALS, value: "O'Reilly", key: 'my key' },
        { field: 'metadata', operator: FilterOp.EQUALS, value: 'prod', key: 'custom.key' },
      ];
      expect(validateMetadataFilters(model, createIntl({ locale: 'en' }))).toBeUndefined();
      expect(compileFilterModel(model)).toEqual([
        "request_metadata.`my key` = 'O''Reilly'",
        "request_metadata.`custom.key` = 'prod'",
      ]);
    });

    test('a tag clause compiles to a tags.<key> clause with the chosen operator', () => {
      expect(compileFilterModel([{ field: 'tag', operator: FilterOp.EQUALS, value: 'prod', key: 'env' }])).toEqual([
        "tags.env = 'prod'",
      ]);
    });

    test('a tag key with a dot or a space is backtick-escaped', () => {
      expect(compileFilterModel([{ field: 'tag', operator: FilterOp.NOT_EQUALS, value: 'v', key: 'my.tag' }])).toEqual([
        "tags.`my.tag` != 'v'",
      ]);
    });

    test('a metadata clause compiles to a request_metadata.<key> clause', () => {
      expect(
        compileFilterModel([{ field: 'metadata', operator: FilterOp.EQUALS, value: 'v1', key: 'custom.key' }]),
      ).toEqual(["request_metadata.`custom.key` = 'v1'"]);
    });

    test('a metadata CONTAINS clause compiles to ILIKE (backend has no CONTAINS token)', () => {
      expect(
        compileFilterModel([{ field: 'metadata', operator: FilterOp.CONTAINS, value: 'abc', key: 'custom.key' }]),
      ).toEqual(["request_metadata.`custom.key` ILIKE '%abc%'"]);
    });

    test('a tag clause with a blank key is dropped (incomplete)', () => {
      expect(compileFilterModel([{ field: 'tag', operator: FilterOp.EQUALS, value: 'prod', key: '' }])).toEqual([]);
    });
  });

  describe('assessment clauses (single field, key = assessment name, feedback.`<name>` with backtick-escaping)', () => {
    test('compiles an assessment equality clause via the clause key', () => {
      expect(
        compileFilterModel([{ field: 'assessment', operator: FilterOp.EQUALS, value: 'yes', key: 'relevance' }]),
      ).toEqual(["feedback.`relevance` = 'yes'"]);
    });

    test('compiles an assessment not-equals clause via the clause key', () => {
      expect(
        compileFilterModel([{ field: 'assessment', operator: FilterOp.NOT_EQUALS, value: 'bad', key: 'safety' }]),
      ).toEqual(["feedback.`safety` != 'bad'"]);
    });

    test('backtick-escapes assessment names with dots or spaces', () => {
      expect(
        compileFilterModel([{ field: 'assessment', operator: FilterOp.EQUALS, value: '5', key: 'my.judge score' }]),
      ).toEqual(["feedback.`my.judge score` = '5'"]);
    });

    test('an assessment clause with a blank key is dropped (incomplete)', () => {
      expect(compileFilterModel([{ field: 'assessment', operator: FilterOp.EQUALS, value: 'yes', key: '' }])).toEqual(
        [],
      );
    });

    test.each([
      [FilterOp.GREATER_THAN, '0.4', 'feedback.`conciseness` > 0.4'],
      [FilterOp.LESS_THAN, '0.4', 'feedback.`conciseness` < 0.4'],
      [FilterOp.GREATER_THAN_OR_EQUALS, '1', 'feedback.`conciseness` >= 1'],
      [FilterOp.LESS_THAN_OR_EQUALS, '-2.5', 'feedback.`conciseness` <= -2.5'],
    ])('compiles an assessment %s clause as an unquoted number', (operator, value, expected) => {
      expect(compileFilterModel([{ field: 'assessment', operator, value, key: 'conciseness' }])).toEqual([expected]);
    });

    test('backtick-escapes dotted assessment names for numeric range operators', () => {
      expect(
        compileFilterModel([
          { field: 'assessment', operator: FilterOp.GREATER_THAN_OR_EQUALS, value: '0.8', key: 'my.judge score' },
        ]),
      ).toEqual(['feedback.`my.judge score` >= 0.8']);
    });

    test('drops invalid assessment range clauses while keeping valid siblings', () => {
      expect(
        compileFilterModel([
          { field: 'state', operator: FilterOp.EQUALS, value: 'OK' },
          { field: 'assessment', operator: FilterOp.LESS_THAN, value: 'abc', key: 'conciseness' },
          { field: 'assessment', operator: FilterOp.GREATER_THAN, value: '0.5', key: 'conciseness' },
        ]),
      ).toEqual(["attributes.status = 'OK'", 'feedback.`conciseness` > 0.5']);
    });
  });

  describe('expectation clauses (single field, key = expectation name, expectation.`<name>` with backtick-escaping)', () => {
    test('compiles an expectation equality clause via the clause key', () => {
      expect(
        compileFilterModel([{ field: 'expectation', operator: FilterOp.EQUALS, value: 'yes', key: 'relevance' }]),
      ).toEqual(["expectation.`relevance` = 'yes'"]);
    });

    test('compiles an expectation not-equals clause via the clause key', () => {
      expect(
        compileFilterModel([{ field: 'expectation', operator: FilterOp.NOT_EQUALS, value: 'bad', key: 'safety' }]),
      ).toEqual(["expectation.`safety` != 'bad'"]);
    });

    test('backtick-escapes expectation names with dots or spaces', () => {
      expect(
        compileFilterModel([{ field: 'expectation', operator: FilterOp.EQUALS, value: '5', key: 'my.expected score' }]),
      ).toEqual(["expectation.`my.expected score` = '5'"]);
    });

    test('an expectation clause with a blank key is dropped (incomplete)', () => {
      expect(compileFilterModel([{ field: 'expectation', operator: FilterOp.EQUALS, value: 'yes', key: '' }])).toEqual(
        [],
      );
    });

    test.each([
      [FilterOp.GREATER_THAN, '2', 'expectation.`target` > 2'],
      [FilterOp.LESS_THAN, '2.5', 'expectation.`target` < 2.5'],
      [FilterOp.GREATER_THAN_OR_EQUALS, '0', 'expectation.`target` >= 0'],
      [FilterOp.LESS_THAN_OR_EQUALS, '10', 'expectation.`target` <= 10'],
    ])('compiles an expectation %s clause as an unquoted number', (operator, value, expected) => {
      expect(compileFilterModel([{ field: 'expectation', operator, value, key: 'target' }])).toEqual([expected]);
    });

    test('backtick-escapes dotted expectation names for numeric range operators', () => {
      expect(
        compileFilterModel([
          { field: 'expectation', operator: FilterOp.LESS_THAN_OR_EQUALS, value: '3.5', key: 'my.expected score' },
        ]),
      ).toEqual(['expectation.`my.expected score` <= 3.5']);
    });

    test('drops invalid expectation range clauses while keeping valid siblings', () => {
      expect(
        compileFilterModel([
          { field: 'expectation', operator: FilterOp.GREATER_THAN, value: 'not-a-number', key: 'target' },
          { field: 'expectation', operator: FilterOp.LESS_THAN_OR_EQUALS, value: '2.5', key: 'target' },
        ]),
      ).toEqual(['expectation.`target` <= 2.5']);
    });
  });
});

describe.each(['span_name', 'span_type'])('%s literal values', (field) => {
  test.each([
    ['%', '\\%'],
    ['_', '\\_'],
    ['[abc]', '\\[abc]'],
    ['path\\name', 'path\\\\name'],
    ["it's_100%", "it''s\\_100\\%"],
  ])('escapes %s for equals and contains, retaining literal not-equals', (value, escaped) => {
    const ref = field === 'span_name' ? 'span.name' : 'span.type';
    expect(compileFilterModel([{ field, operator: FilterOp.EQUALS, value }])).toEqual([`${ref} ILIKE '${escaped}'`]);
    expect(compileFilterModel([{ field, operator: FilterOp.CONTAINS, value }])).toEqual([
      `${ref} ILIKE '%${escaped}%'`,
    ]);
    expect(compileFilterModel([{ field, operator: FilterOp.NOT_EQUALS, value }])).toEqual([
      `${ref} != '${value.replace(/'/g, "''")}'`,
    ]);
  });
});

describe('compileTagFilters', () => {
  test('compiles a simple tag key to a bare tags.<key> equality clause', () => {
    expect(compileTagFilters([{ key: 'env', value: 'prod' }])).toEqual(["tags.env = 'prod'"]);
  });

  test('backticks a key containing a dot or a space', () => {
    expect(compileTagFilters([{ key: 'my.tag', value: 'v' }])).toEqual(["tags.`my.tag` = 'v'"]);
    expect(compileTagFilters([{ key: 'has space', value: 'v' }])).toEqual(["tags.`has space` = 'v'"]);
  });

  test('compiles multiple tag filters in order', () => {
    expect(
      compileTagFilters([
        { key: 'env', value: 'prod' },
        { key: 'team', value: 'ml' },
      ]),
    ).toEqual(["tags.env = 'prod'", "tags.team = 'ml'"]);
  });

  test('an empty list compiles to no clauses', () => {
    expect(compileTagFilters([])).toEqual([]);
  });

  test('escapes single quotes in tag values so the literal stays well-formed', () => {
    expect(compileTagFilters([{ key: 'author', value: "O'Reilly" }])).toEqual(["tags.author = 'O''Reilly'"]);
  });
});

describe('single-quote escaping in compiled clauses', () => {
  test.each<{ name: string; clause: FilterClause; expected: string }>([
    {
      name: 'equality value',
      clause: { field: 'state', operator: FilterOp.EQUALS, value: "O'Reilly" },
      expected: "attributes.status = 'O''Reilly'",
    },
    {
      name: 'contains → ILIKE value',
      clause: { field: 'source', operator: FilterOp.CONTAINS, value: "O'Reilly" },
      expected: "request_metadata.\"mlflow.source.name\" ILIKE '%O''Reilly%'",
    },
    {
      name: 'span text exact-match value',
      clause: { field: 'span_name', operator: FilterOp.EQUALS, value: "O'Reilly" },
      expected: "span.name ILIKE 'O''Reilly'",
    },
    {
      name: 'arbitrary tag value',
      clause: { field: 'tag', operator: FilterOp.EQUALS, key: 'author', value: "O'Reilly" },
      expected: "tags.author = 'O''Reilly'",
    },
  ])('escapes the value for $name', ({ clause, expected }) => {
    expect(compileFilterModel([clause])).toEqual([expected]);
  });
});

describe('IN operator with the new evaluation runs UI off', () => {
  test('is neither offered nor compiled', () => {
    const { result } = renderHook(() => useMlflowTraceFilterFields(), {
      wrapper: ({ children }) => <IntlProvider locale="en">{children}</IntlProvider>,
    });
    expect(result.current.some((field) => field.operators.includes(FilterOp.IN))).toBe(false);
    expect(compileFilterModel([{ field: 'state', operator: FilterOp.IN, value: '', values: ['OK'] }])).toEqual([]);
  });
});
