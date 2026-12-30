import { beforeEach, describe, expect, jest, test } from '@jest/globals';
import { renderHook } from '@testing-library/react';
import { IntlProvider } from 'react-intl';
import { FilterOp, type FilterClause } from '@databricks/web-shared/traces-table';
import { shouldEnableNewEvalRunsUi } from '@mlflow/mlflow/src/common/utils/FeatureUtils';
import { makeFeedbackAssessment, makeTrace } from '../test-utils/mockTraces';
import { compileFilterModel, isSupportedFilterClause, useMlflowTraceFilterFields } from './filterModel';
import { assessmentValueKindKey } from './assessmentColumns';

jest.mock('@mlflow/mlflow/src/common/utils/FeatureUtils', () => ({
  ...jest.requireActual<typeof import('@mlflow/mlflow/src/common/utils/FeatureUtils')>(
    '@mlflow/mlflow/src/common/utils/FeatureUtils',
  ),
  shouldEnableNewEvalRunsUi: jest.fn(() => true),
}));

const NUMERIC_KEYS: ReadonlySet<string> = new Set([
  assessmentValueKindKey('feedback', 'relevance'),
  assessmentValueKindKey('feedback', 'score'),
  assessmentValueKindKey('feedback', 'delta'),
  assessmentValueKindKey('expectation', 'expected_score'),
]);

const wrapper = ({ children }: { children: React.ReactNode }) => <IntlProvider locale="en">{children}</IntlProvider>;

const TRACES = [
  makeTrace('t1', {
    tags: { 'mlflow.traceName': 'chat', env: 'prod' },
    trace_metadata: { 'mlflow.trace.session': 'session-1', 'mlflow.sourceRun': 'run-1', owner: 'alice' },
    assessments: [makeFeedbackAssessment('relevance', 4), makeFeedbackAssessment('correctness', 'yes')],
  }),
  makeTrace('t2', {
    tags: { 'mlflow.traceName': 'agent', env: 'staging' },
    trace_metadata: { 'mlflow.trace.session': 'session-2' },
    assessments: [makeFeedbackAssessment('relevance', 2.5)],
  }),
];

describe('filters with the new evaluation runs UI', () => {
  beforeEach(() => {
    jest.mocked(shouldEnableNewEvalRunsUi).mockReturnValue(true);
  });

  describe('compileFilterModel', () => {
    test.each<{ name: string; clause: FilterClause; expected: string }>([
      {
        name: 'state != uses the chosen operator',
        clause: { field: 'state', operator: FilterOp.NOT_EQUALS, value: 'OK' },
        expected: "attributes.status != 'OK'",
      },
      {
        name: 'user !=',
        clause: { field: 'user', operator: FilterOp.NOT_EQUALS, value: 'alice' },
        expected: `request_metadata."mlflow.trace.user" != 'alice'`,
      },
      {
        name: 'session !=',
        clause: { field: 'session', operator: FilterOp.NOT_EQUALS, value: 's-1' },
        expected: "request_metadata.mlflow.trace.session != 's-1'",
      },
      {
        name: 'session contains',
        clause: { field: 'session', operator: FilterOp.CONTAINS, value: 's-1' },
        expected: "request_metadata.mlflow.trace.session ILIKE '%s-1%'",
      },
      {
        name: 'numeric feedback = compares as a number',
        clause: { field: 'assessment', key: 'relevance', operator: FilterOp.EQUALS, value: '4' },
        expected: 'feedback.`relevance` >= 4 AND feedback.`relevance` <= 4',
      },
      {
        name: 'numeric feedback = with a decimal spelling',
        clause: { field: 'assessment', key: 'relevance', operator: FilterOp.EQUALS, value: '4.0' },
        expected: 'feedback.`relevance` >= 4 AND feedback.`relevance` <= 4',
      },
      {
        name: 'whole-number feedback != excludes both spellings',
        clause: { field: 'assessment', key: 'relevance', operator: FilterOp.NOT_EQUALS, value: '4' },
        expected: "feedback.`relevance` != '4' AND feedback.`relevance` != '4.0'",
      },
      {
        name: 'fractional feedback !=',
        clause: { field: 'assessment', key: 'score', operator: FilterOp.NOT_EQUALS, value: '0.75' },
        expected: "feedback.`score` != '0.75'",
      },
      {
        name: 'negative numeric feedback =',
        clause: { field: 'assessment', key: 'delta', operator: FilterOp.EQUALS, value: '-1' },
        expected: 'feedback.`delta` >= -1 AND feedback.`delta` <= -1',
      },
      {
        name: 'non-numeric feedback stays a quoted comparison',
        clause: { field: 'assessment', key: 'correctness', operator: FilterOp.EQUALS, value: "it's yes" },
        expected: "feedback.`correctness` = 'it''s yes'",
      },
      {
        name: 'numeric expectation = compares as a number',
        clause: { field: 'expectation', key: 'expected_score', operator: FilterOp.EQUALS, value: '3' },
        expected: 'expectation.`expected_score` >= 3 AND expectation.`expected_score` <= 3',
      },
    ])('$name', ({ clause, expected }) => {
      expect(compileFilterModel([clause], NUMERIC_KEYS)).toEqual([expected]);
    });

    test('a numeric-looking value on a text assessment keeps the literal comparison', () => {
      expect(
        compileFilterModel(
          [
            { field: 'assessment', key: 'rating', operator: FilterOp.EQUALS, value: '5' },
            { field: 'assessment', key: 'rating', operator: FilterOp.NOT_EQUALS, value: '5' },
          ],
          NUMERIC_KEYS,
        ),
      ).toEqual(["feedback.`rating` = '5'", "feedback.`rating` != '5'"]);
    });

    test('an assessment of unknown type keeps the literal comparison', () => {
      expect(
        compileFilterModel([
          { field: 'assessment', key: 'relevance', operator: FilterOp.EQUALS, value: '4' },
          { field: 'expectation', key: 'expected_score', operator: FilterOp.EQUALS, value: '3' },
        ]),
      ).toEqual(["feedback.`relevance` = '4'", "expectation.`expected_score` = '3'"]);
    });

    test('feedback and expectations with the same name are typed separately', () => {
      expect(
        compileFilterModel(
          [{ field: 'expectation', key: 'relevance', operator: FilterOp.EQUALS, value: '4' }],
          new Set([assessmentValueKindKey('feedback', 'relevance')]),
        ),
      ).toEqual(["expectation.`relevance` = '4'"]);
    });

    test.each([
      [' 0.30 ', '0.3'],
      ['-0', '0'],
      ['.5', '0.5'],
      ['1.', '1'],
      ['1e-7', '1e-7'],
      ['1e+21', '1e21'],
      ['100000000000000000000', '1e20'],
    ])('normalizes range literal %s to %s even for unknown assessment keys', (raw, expectedLiteral) => {
      expect(
        compileFilterModel([
          { field: 'assessment', key: 'unknown_metric', operator: FilterOp.GREATER_THAN, value: raw },
          { field: 'expectation', key: 'unknown_target', operator: FilterOp.LESS_THAN_OR_EQUALS, value: raw },
        ]),
      ).toEqual([
        `feedback.\`unknown_metric\` > ${expectedLiteral}`,
        `expectation.\`unknown_target\` <= ${expectedLiteral}`,
      ]);
    });

    test.each(['+1', 'Infinity', '1e309', 'abc', '0x10'])(
      'drops invalid numeric range operand %s on feedback and expectation',
      (invalidValue) => {
        expect(
          compileFilterModel(
            [
              { field: 'assessment', key: 'relevance', operator: FilterOp.GREATER_THAN, value: invalidValue },
              { field: 'expectation', key: 'expected_score', operator: FilterOp.LESS_THAN, value: invalidValue },
            ],
            NUMERIC_KEYS,
          ),
        ).toEqual([]);
      },
    );
  });

  describe('useMlflowTraceFilterFields', () => {
    test('offers != for state, user and session and all six comparison operators for assessments', () => {
      const { result } = renderHook(() => useMlflowTraceFilterFields(), { wrapper });
      const operatorsOf = (id: string) => result.current.find((field) => field.id === id)?.operators;
      const expectedAssessmentOperators = [
        FilterOp.EQUALS,
        FilterOp.NOT_EQUALS,
        FilterOp.GREATER_THAN,
        FilterOp.LESS_THAN,
        FilterOp.GREATER_THAN_OR_EQUALS,
        FilterOp.LESS_THAN_OR_EQUALS,
      ];
      expect(operatorsOf('state')).toEqual([FilterOp.EQUALS, FilterOp.NOT_EQUALS, FilterOp.IN]);
      expect(operatorsOf('user')).toEqual([FilterOp.EQUALS, FilterOp.NOT_EQUALS]);
      expect(operatorsOf('session')).toEqual([FilterOp.EQUALS, FilterOp.NOT_EQUALS, FilterOp.CONTAINS]);
      expect(operatorsOf('assessment')).toEqual(expectedAssessmentOperators);
      expect(operatorsOf('expectation')).toEqual(expectedAssessmentOperators);
    });

    test('suggests values from the loaded rows', () => {
      const { result } = renderHook(() => useMlflowTraceFilterFields(['relevance'], TRACES), { wrapper });
      const field = (id: string) => result.current.find((candidate) => candidate.id === id);

      expect(field('trace_name')).toMatchObject({
        valueInput: 'combobox',
        options: [
          { value: 'agent', label: 'agent' },
          { value: 'chat', label: 'chat' },
        ],
      });
      expect(field('session')?.options?.map(({ value }) => value)).toEqual(['session-1', 'session-2']);
      expect(field('run_name')).toMatchObject({
        valueInput: 'combobox',
        options: [{ value: 'run-1', label: 'run-1' }],
        valuePlaceholder: 'Select or type a run ID',
      });
      expect(field('tag')?.keyInput).toBe('combobox');
      expect(field('tag')?.keyOptions?.map(({ value }) => value)).toEqual(['env', 'mlflow.traceName']);
      expect(
        field('tag')
          ?.getValueOptions?.('env')
          .map(({ value }) => value),
      ).toEqual(['prod', 'staging']);
      expect(field('metadata')?.getValueOptions?.('owner')).toEqual([{ value: 'alice', label: 'alice' }]);
      expect(field('assessment')?.keyOptions?.map(({ value }) => value)).toEqual(['correctness', 'relevance']);
      expect(
        field('assessment')
          ?.getValueOptions?.('relevance')
          .map(({ value }) => value),
      ).toEqual(['2.5', '4']);
    });

    test('keeps value comboboxes without suggestions when no rows are given', () => {
      const { result } = renderHook(() => useMlflowTraceFilterFields(['relevance']), { wrapper });
      const session = result.current.find((field) => field.id === 'session');
      expect(session).toMatchObject({ valueInput: 'combobox', options: [] });
      expect(result.current.find((field) => field.id === 'assessment')?.getValueOptions?.('relevance')).toEqual([]);
    });

    test('filters non-numeric value suggestions when an assessment uses a range operator', () => {
      const mixedTraces = [
        makeTrace('m1', { assessments: [makeFeedbackAssessment('mixed', 4)] }),
        makeTrace('m2', { assessments: [makeFeedbackAssessment('mixed', 'n/a')] }),
        makeTrace('m3', { assessments: [makeFeedbackAssessment('mixed', 0.5)] }),
      ];
      const { result } = renderHook(() => useMlflowTraceFilterFields(['mixed'], mixedTraces), { wrapper });
      const assessment = result.current.find((candidate) => candidate.id === 'assessment');
      expect(assessment?.getValueOptions?.('mixed', FilterOp.EQUALS).map(({ value }) => value)).toEqual([
        '0.5',
        '4',
        'n/a',
      ]);
      expect(assessment?.getValueOptions?.('mixed', FilterOp.GREATER_THAN).map(({ value }) => value)).toEqual([
        '0.5',
        '4',
      ]);
      expect(assessment?.getValueOptions?.('mixed', FilterOp.LESS_THAN_OR_EQUALS).map(({ value }) => value)).toEqual([
        '0.5',
        '4',
      ]);
    });

    test('accepts saved != clauses for state and validates numeric assessment range clauses', () => {
      const { result } = renderHook(() => useMlflowTraceFilterFields(), { wrapper });
      expect(
        isSupportedFilterClause(result.current, { field: 'state', operator: FilterOp.NOT_EQUALS, value: 'OK' }),
      ).toBe(true);
      expect(
        isSupportedFilterClause(result.current, {
          field: 'assessment',
          key: 'score',
          operator: FilterOp.GREATER_THAN_OR_EQUALS,
          value: '0.5',
        }),
      ).toBe(true);
      expect(
        isSupportedFilterClause(result.current, {
          field: 'expectation',
          key: 'target',
          operator: FilterOp.LESS_THAN,
          value: '10',
        }),
      ).toBe(true);
      expect(
        isSupportedFilterClause(result.current, {
          field: 'assessment',
          key: 'score',
          operator: FilterOp.GREATER_THAN,
          value: 'abc',
        }),
      ).toBe(false);
      expect(
        isSupportedFilterClause(result.current, {
          field: 'expectation',
          key: 'target',
          operator: FilterOp.LESS_THAN_OR_EQUALS,
          value: '+1',
        }),
      ).toBe(false);
      expect(
        isSupportedFilterClause(result.current, {
          field: 'assessment',
          key: 'score',
          operator: FilterOp.GREATER_THAN,
          value: null as unknown as string,
        }),
      ).toBe(false);
      expect(
        isSupportedFilterClause(result.current, {
          field: 'assessment',
          key: 'score',
          operator: FilterOp.LESS_THAN,
          value: 0.5 as unknown as string,
        }),
      ).toBe(false);
    });
  });
});

describe('filters with the new evaluation runs UI off', () => {
  beforeEach(() => {
    jest.mocked(shouldEnableNewEvalRunsUi).mockReturnValue(false);
  });

  test('compile as before', () => {
    expect(
      compileFilterModel(
        [
          { field: 'state', operator: FilterOp.EQUALS, value: 'ERROR' },
          { field: 'session', operator: FilterOp.EQUALS, value: 's-1' },
          { field: 'assessment', key: 'relevance', operator: FilterOp.EQUALS, value: '4' },
          { field: 'expectation', key: 'expected_score', operator: FilterOp.NOT_EQUALS, value: '3' },
        ],
        NUMERIC_KEYS,
      ),
    ).toEqual([
      "attributes.status = 'ERROR'",
      "request_metadata.mlflow.trace.session = 's-1'",
      "feedback.`relevance` = '4'",
      "expectation.`expected_score` != '3'",
    ]);
  });

  test('fields keep plain inputs and ignore the loaded rows', () => {
    const names = ['relevance'];
    const { result, rerender } = renderHook(({ traces }) => useMlflowTraceFilterFields(names, traces), {
      wrapper,
      initialProps: { traces: TRACES },
    });
    const first = result.current;
    for (const field of first) {
      expect(field.valueInput).not.toBe('combobox');
      expect(field.getValueOptions).toBeUndefined();
    }
    expect(first.find((field) => field.id === 'state')?.operators).toEqual([FilterOp.EQUALS]);
    expect(first.find((field) => field.id === 'tag')?.keyInput).toBeUndefined();

    rerender({ traces: [...TRACES] });
    expect(result.current).toBe(first);
  });

  test('saved views with the new operators are still dropped', () => {
    const { result } = renderHook(() => useMlflowTraceFilterFields(), { wrapper });
    expect(
      isSupportedFilterClause(result.current, { field: 'state', operator: FilterOp.NOT_EQUALS, value: 'OK' }),
    ).toBe(false);
  });
});

describe('IN operator', () => {
  beforeEach(() => {
    jest.mocked(shouldEnableNewEvalRunsUi).mockReturnValue(true);
  });

  test.each([
    ['state', 'attributes.status'],
    ['trace_name', 'attributes.name'],
    ['span_name', 'span.name'],
    ['span_type', 'span.type'],
    ['span_status', 'span.status'],
  ])('%s compiles to an exact-match IN list', (field, column) => {
    expect(compileFilterModel([{ field, operator: FilterOp.IN, value: '', values: ['a', "it's"] }])).toEqual([
      `${column} IN ('a', 'it''s')`,
    ]);
  });

  test('an empty list or a field without IN support compiles to nothing', () => {
    expect(compileFilterModel([{ field: 'state', operator: FilterOp.IN, value: '', values: [] }])).toEqual([]);
    expect(compileFilterModel([{ field: 'input', operator: FilterOp.IN, value: '', values: ['a'] }])).toEqual([]);
  });

  test('is offered only on fields whose search column accepts IN', () => {
    const { result } = renderHook(() => useMlflowTraceFilterFields(), { wrapper });
    const inFields = result.current.filter((field) => field.operators.includes(FilterOp.IN)).map((field) => field.id);
    expect(inFields).toEqual(['state', 'trace_name', 'span_name', 'span_type', 'span_status']);
    expect(
      isSupportedFilterClause(result.current, { field: 'state', operator: FilterOp.IN, value: '', values: ['OK'] }),
    ).toBe(true);
    expect(isSupportedFilterClause(result.current, { field: 'state', operator: FilterOp.IN, value: 'OK' })).toBe(false);
    expect(
      isSupportedFilterClause(result.current, { field: 'input', operator: FilterOp.IN, value: '', values: ['a'] }),
    ).toBe(false);
  });
});
