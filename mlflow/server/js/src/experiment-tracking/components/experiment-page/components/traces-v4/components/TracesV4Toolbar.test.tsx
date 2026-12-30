import { describe, expect, jest, test } from '@jest/globals';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { DesignSystemProvider } from '@databricks/design-system';
import { FilterOp, type TraceFilterModel } from '@databricks/web-shared/traces-table';
import { IntlProvider } from 'react-intl';
import { useTracesV4ToolbarSlots, type TracesV4ToolbarParams } from './TracesV4Toolbar';

jest.mock('./TracesV4DateSelector', () => ({
  TracesV4DateSelector: () => null,
  TracesV4RefreshButton: () => null,
}));

jest.mock('./TracesV4ActionsButton', () => ({
  TracesV4ActionsButton: () => null,
}));

jest.mock('./TracesV4DisplayButton', () => ({
  TracesV4DisplayButton: () => null,
}));

const ToolbarFilterHarness = ({
  filterModel,
  onFilterChange,
}: {
  filterModel: TraceFilterModel;
  onFilterChange: (next: TraceFilterModel) => void;
}) => {
  const slots = useTracesV4ToolbarSlots({
    filterModel,
    onFilterChange,
    onClearFilters: jest.fn(),
    activeFilterCount: filterModel.length,
    visibleColumns: [],
    onToggleColumn: jest.fn(),
    onResetColumns: jest.fn(),
    assessmentColumns: {
      candidateNames: ['quality'],
      columnDefs: [],
      visibilityByName: {},
      visibleIds: [],
      selectorOptions: [],
      toggle: jest.fn(),
      setVisibility: jest.fn(),
      setAllVisible: jest.fn(),
      reset: jest.fn(),
    },
    sort: 'start_time',
    dir: 'desc',
    onSort: jest.fn(),
    density: 'standard',
    onDensityChange: jest.fn(),
    selectionCount: 0,
    onBulkDelete: jest.fn(),
    isRefreshing: false,
    experimentId: 'exp-1',
    isGroupedBySession: false,
    onToggleSessionGrouping: jest.fn(),
    actions: {} as TracesV4ToolbarParams['actions'],
    selectedTraceInfos: [],
    columnOrder: [],
    onReorderColumn: jest.fn(),
  });
  return <>{slots.rightControls}</>;
};

describe('useTracesV4ToolbarSlots numeric assessment validation', () => {
  test('blocks applying a non-numeric feedback range filter and preserves the applied filter', async () => {
    const user = userEvent.setup();
    const onFilterChange = jest.fn();
    render(
      <IntlProvider locale="en">
        <DesignSystemProvider>
          <ToolbarFilterHarness
            filterModel={[{ field: 'assessment', key: 'quality', operator: FilterOp.EQUALS, value: 'good' }]}
            onFilterChange={onFilterChange}
          />
        </DesignSystemProvider>
      </IntlProvider>,
    );

    await user.click(screen.getByRole('button', { name: /Filters/ }));
    await user.click(await screen.findByRole('combobox', { name: 'Filter operator' }));
    await user.click(await screen.findByRole('option', { name: '>' }));
    await user.click(screen.getByRole('button', { name: 'Apply filters' }));

    expect(await screen.findByText('Enter a valid number for numeric comparison operators.')).toBeInTheDocument();
    expect(onFilterChange).not.toHaveBeenCalled();

    await user.click(screen.getByRole('combobox', { name: 'Filter value' }));
    await user.click(screen.getByRole('searchbox'));
    await user.paste('0.8');
    await user.click(await screen.findByRole('option', { name: 'Use "0.8"' }));
    await user.click(screen.getByRole('button', { name: 'Apply filters' }));

    await waitFor(() =>
      expect(onFilterChange).toHaveBeenCalledWith([
        { field: 'assessment', key: 'quality', operator: FilterOp.GREATER_THAN, value: '0.8' },
      ]),
    );
  });
});
