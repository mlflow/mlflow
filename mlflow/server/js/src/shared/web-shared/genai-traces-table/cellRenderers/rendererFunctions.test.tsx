import { expect, jest, test } from '@jest/globals';
import { screen } from '@testing-library/react';

import { useDesignSystemTheme } from '@databricks/design-system';
import { useIntl } from '@databricks/i18n';

import { traceInfoCellRenderer } from './rendererFunctions';
import { SessionHeaderCell } from './SessionHeaderCellRenderers';
import { COST_COLUMN_ID } from '../hooks/useTableColumns';
import { TracesTableColumnType, type EvalTraceComparisonEntry } from '../types';
import { convertTraceInfoV3ToRunEvalEntry } from '../utils/TraceUtils';
import { makeTrace } from '../../traces-table/test-utils/mockTraces';
import { renderWithProviders } from '../../traces-table/test-utils/renderWithProviders';

const ComparisonCostCell = ({ entry }: { entry: EvalTraceComparisonEntry }) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  return traceInfoCellRenderer(true, COST_COLUMN_ID, entry, jest.fn(), intl, theme);
};

test('renders recorded cost, zero, and missing cost in comparison rows', async () => {
  const currentRunValue = convertTraceInfoV3ToRunEvalEntry(makeTrace('current'));
  const zeroCost = convertTraceInfoV3ToRunEvalEntry(
    makeTrace('zero', { trace_metadata: { 'mlflow.trace.cost': JSON.stringify({ total_cost: 0 }) } }),
  );
  const missingCost = convertTraceInfoV3ToRunEvalEntry(makeTrace('missing', { trace_metadata: {} }));

  await renderWithProviders(
    <>
      <ComparisonCostCell entry={{ currentRunValue, otherRunValue: zeroCost }} />
      <ComparisonCostCell entry={{ otherRunValue: missingCost }} />
    </>,
  );

  expect(screen.getByText(/\$0\.003$/)).toBeVisible();
  expect(screen.getByText(/\$0\.00$/)).toBeVisible();
  expect(screen.getByText('-')).toBeVisible();
  expect(screen.getByText('null')).toBeVisible();
});

test('sums recorded session costs independently in grouped comparisons', async () => {
  await renderWithProviders(
    <SessionHeaderCell
      column={{ id: COST_COLUMN_ID, label: 'Cost', type: TracesTableColumnType.TRACE_INFO }}
      sessionId="session"
      traces={[makeTrace('turn-1'), makeTrace('turn-2'), makeTrace('missing', { trace_metadata: {} })]}
      otherTraces={[makeTrace('other')]}
      isComparing
    />,
  );

  expect(screen.getByText('$0.006')).toBeVisible();
  expect(screen.getByText('$0.003')).toBeVisible();
});
