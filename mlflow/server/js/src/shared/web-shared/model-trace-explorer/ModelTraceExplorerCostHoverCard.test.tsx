import { afterEach, describe, it, expect, jest } from '@jest/globals';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';

import { ModelTraceExplorerCostHoverCard, isTraceCostType, type TraceCost } from './ModelTraceExplorerCostHoverCard';

import { shouldEnableNewEvalRunsUi } from '@mlflow/mlflow/src/common/utils/FeatureUtils';

// The tests below cover the plain cost format; the new eval runs UI's estimated format has its own test.
jest.mock('@mlflow/mlflow/src/common/utils/FeatureUtils', () => ({
  ...jest.requireActual<typeof import('@mlflow/mlflow/src/common/utils/FeatureUtils')>(
    '@mlflow/mlflow/src/common/utils/FeatureUtils',
  ),
  shouldEnableNewEvalRunsUi: jest.fn(() => false),
}));

afterEach(() => {
  jest.mocked(shouldEnableNewEvalRunsUi).mockReturnValue(false);
});

const Wrapper = ({ children }: { children: React.ReactNode }) => (
  <IntlProvider locale="en">
    <DesignSystemProvider>{children}</DesignSystemProvider>
  </IntlProvider>
);

describe('isTraceCostType', () => {
  it('should return true for valid TraceCost objects', () => {
    const validCost: TraceCost = {
      input_cost: 0.001,
      output_cost: 0.002,
      total_cost: 0.003,
    };
    expect(isTraceCostType(validCost)).toBe(true);
  });

  it('should return true for TraceCost with zero values', () => {
    const zeroCost = {
      input_cost: 0,
      output_cost: 0,
      total_cost: 0,
    };
    expect(isTraceCostType(zeroCost)).toBe(true);
  });

  it('should return false for undefined', () => {
    expect(isTraceCostType(undefined)).toBe(false);
  });

  it('should return false for null', () => {
    expect(isTraceCostType(null)).toBe(false);
  });

  it('should return false for empty object', () => {
    expect(isTraceCostType({})).toBe(false);
  });

  it('should return true for a total-only cost', () => {
    expect(isTraceCostType({ total_cost: 0.003 })).toBe(true);
  });

  it('should return false for a non-numeric total_cost', () => {
    expect(isTraceCostType({ input_cost: 0.001, output_cost: 0.002, total_cost: '0.003' })).toBe(false);
  });

  it('should return false for object missing total_cost', () => {
    expect(isTraceCostType({ input_cost: 0.001, output_cost: 0.002 })).toBe(false);
  });

  it('should return false for non-object values', () => {
    expect(isTraceCostType('string')).toBe(false);
    expect(isTraceCostType(123)).toBe(false);
    expect(isTraceCostType([])).toBe(false);
  });
});

describe('ModelTraceExplorerCostHoverCard', () => {
  it('marks the cost as estimated with the new eval runs UI', () => {
    jest.mocked(shouldEnableNewEvalRunsUi).mockReturnValue(true);
    render(<ModelTraceExplorerCostHoverCard cost={{ input_cost: 0.001, output_cost: 0.002, total_cost: 0.003 }} />, {
      wrapper: Wrapper,
    });

    expect(screen.getByText('≈$0.003')).toBeInTheDocument();
    expect(screen.getByLabelText('Estimated cost: $0.003')).toBeInTheDocument();
  });

  it('renders cost label and total cost', () => {
    const cost: TraceCost = {
      input_cost: 0.001,
      output_cost: 0.002,
      total_cost: 0.003,
    };
    render(<ModelTraceExplorerCostHoverCard cost={cost} />, { wrapper: Wrapper });

    expect(screen.getByText('Cost')).toBeInTheDocument();
    expect(screen.getByText('$0.003')).toBeInTheDocument();
  });

  it('renders formatted cost with appropriate precision', () => {
    const cost: TraceCost = {
      input_cost: 0.000022,
      output_cost: 0.000028,
      total_cost: 0.00005,
    };
    render(<ModelTraceExplorerCostHoverCard cost={cost} />, { wrapper: Wrapper });

    expect(screen.getByText('$0.00005')).toBeInTheDocument();
  });

  it('shows cost breakdown on hover', async () => {
    const cost: TraceCost = {
      input_cost: 0.001234,
      output_cost: 0.002345,
      total_cost: 0.003579,
    };
    render(<ModelTraceExplorerCostHoverCard cost={cost} />, { wrapper: Wrapper });

    // Hover over the cost tag to trigger the hover card
    const costTrigger = screen.getByText('$0.003579');
    await userEvent.hover(costTrigger);

    // Check that the breakdown is shown
    expect(await screen.findByText('Cost breakdown')).toBeInTheDocument();
    expect(screen.getByText('Input cost')).toBeInTheDocument();
    expect(screen.getByText('Output cost')).toBeInTheDocument();
    expect(screen.getByText('Total')).toBeInTheDocument();
    expect(screen.getByText('$0.001234')).toBeInTheDocument();
    expect(screen.getByText('$0.002345')).toBeInTheDocument();
  });

  it('shows only the total in the breakdown for a total-only cost', async () => {
    render(<ModelTraceExplorerCostHoverCard cost={{ total_cost: 0.0042 }} />, { wrapper: Wrapper });

    await userEvent.hover(screen.getByText('$0.0042'));

    expect(await screen.findByText('Cost breakdown')).toBeInTheDocument();
    expect(screen.getByText('Total')).toBeInTheDocument();
    expect(screen.queryByText('Input cost')).not.toBeInTheDocument();
    expect(screen.queryByText('Output cost')).not.toBeInTheDocument();
  });

  it('handles zero costs correctly', async () => {
    const cost: TraceCost = {
      input_cost: 0,
      output_cost: 0,
      total_cost: 0,
    };
    render(<ModelTraceExplorerCostHoverCard cost={cost} />, { wrapper: Wrapper });

    expect(screen.getByText('$0.00')).toBeInTheDocument();

    // Hover to see breakdown
    const costTrigger = screen.getByText('$0.00');
    await userEvent.hover(costTrigger);

    expect(await screen.findByText('Cost breakdown')).toBeInTheDocument();
  });

  it('handles large costs correctly', () => {
    const cost: TraceCost = {
      input_cost: 1.5,
      output_cost: 2.5,
      total_cost: 4.0,
    };
    render(<ModelTraceExplorerCostHoverCard cost={cost} />, { wrapper: Wrapper });

    expect(screen.getByText('$4.00')).toBeInTheDocument();
  });
});
