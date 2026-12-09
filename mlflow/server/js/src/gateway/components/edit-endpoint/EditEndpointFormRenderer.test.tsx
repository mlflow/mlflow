import React from 'react';
import { describe, expect, jest, test } from '@jest/globals';
import { useForm } from 'react-hook-form';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, useLocation } from '../../../common/utils/RoutingUtils';
import { renderWithDesignSystem, screen } from '../../../common/utils/TestUtils.react18';
import { setActiveWorkspace } from '../../../workspaces/utils/WorkspaceUtils';
import { EditEndpointFormRenderer } from './EditEndpointFormRenderer';
import type { EditEndpointFormData } from '../../hooks/useEditEndpointForm';
import type { Endpoint } from '../../types';
import type { UsageTrackingMode } from '../../utils/gatewayUtils';

jest.mock('./TrafficSplitConfigurator', () => ({ TrafficSplitConfigurator: () => null }));
jest.mock('./FallbackModelsConfigurator', () => ({ FallbackModelsConfigurator: () => null }));
jest.mock('./StarterCodeCard', () => ({ StarterCodeCard: () => null }));
jest.mock('./EditableEndpointName', () => ({ EditableEndpointName: () => null }));
jest.mock('./GatewayUsageSection', () => ({ GatewayUsageSection: () => null }));
jest.mock('../guardrails/GuardrailsTabContent', () => ({ GuardrailsTabContent: () => null }));
jest.mock('../../../common/components/long-form/LongFormSummary', () => ({
  LongFormSummary: ({ children }: any) => children,
}));
jest.mock('../../../experiment-tracking/components/experiment-page/components/traces-v3/TracesV3Logs', () => ({
  TracesV3Logs: () => null,
}));
jest.mock('../../../experiment-tracking/hooks/useMonitoringConfig', () => ({
  MonitoringConfigProvider: ({ children }: any) => children,
}));
jest.mock('../../../experiment-tracking/hooks/useMonitoringFilters', () => ({
  useMonitoringFiltersTimeRange: () => ({ key: 'LAST_1_HOUR' }),
}));
jest.mock('../../../experiment-tracking/components/experiment-page/components/traces-v3/TracesV3DateSelector', () => ({
  TracesV3DateSelector: () => null,
}));

const endpoint: Endpoint = {
  endpoint_id: 'ep-1',
  name: 'test-endpoint',
  created_at: 1735689600000,
  last_updated_at: 1735689600000,
  model_mappings: [],
};

const TestHarness = ({
  experimentId,
  initialEntry,
  trafficSplitModels = [],
  fallbackModels = [],
  hasChanges = false,
  tracingMode = 'off',
  tracingModeErrorMessage = null,
  onTracingModeUpdate = jest.fn(async () => {}),
}: {
  experimentId: string;
  initialEntry: string;
  trafficSplitModels?: EditEndpointFormData['trafficSplitModels'];
  fallbackModels?: EditEndpointFormData['fallbackModels'];
  hasChanges?: boolean;
  tracingMode?: UsageTrackingMode;
  tracingModeErrorMessage?: string | null;
  onTracingModeUpdate?: (mode: UsageTrackingMode) => Promise<void>;
}) => {
  const form = useForm<EditEndpointFormData>({
    defaultValues: {
      name: endpoint.name,
      trafficSplitModels,
      fallbackModels,
      experimentId,
    },
  });

  return (
    <MemoryRouter initialEntries={[initialEntry]}>
      <CurrentLocation />
      <EditEndpointFormRenderer
        form={form}
        isLoadingEndpoint={false}
        isSubmitting={false}
        loadError={null}
        mutationError={null}
        errorMessage={null}
        endpoint={endpoint}
        existingEndpoints={[endpoint]}
        isFormComplete
        hasChanges={hasChanges}
        onSubmit={jest.fn(async () => {})}
        onCancel={jest.fn()}
        onNameUpdate={jest.fn(async () => {})}
        tracingMode={tracingMode}
        tracingModeErrorMessage={tracingModeErrorMessage}
        onTracingModeUpdate={onTracingModeUpdate}
      />
    </MemoryRouter>
  );
};

const CurrentLocation = () => {
  const location = useLocation();
  return <div data-testid="current-location">{`${location.pathname}${location.search}`}</div>;
};

describe('EditEndpointFormRenderer', () => {
  test('prevents saving a TypeSafe endpoint with a chat model fallback', () => {
    const model = {
      modelDefinitionName: 'jev',
      provider: 'typesafe',
      modelName: 'jev-latest',
      secretMode: 'existing' as const,
      existingSecretId: 'secret-1',
      newSecret: { name: '', authMode: '', secretFields: {}, configFields: {} },
    };
    renderWithDesignSystem(
      <TestHarness
        experimentId=""
        initialEntry="/?tab=overview"
        trafficSplitModels={[{ ...model, weight: 100 }]}
        fallbackModels={[{ ...model, provider: 'openai', modelName: 'gpt-4o', fallbackOrder: 1 }]}
        hasChanges
      />,
    );

    expect(
      screen.getByText('TypeSafe endpoints require all primary and fallback models to use TypeSafe.'),
    ).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Save changes' })).toBeDisabled();
  });

  test('disables Guardrails tab when experiment id is missing', () => {
    renderWithDesignSystem(<TestHarness experimentId="" initialEntry="/?tab=overview" />);
    expect(screen.getByRole('tab', { name: 'Guardrails' })).toBeDisabled();
  });

  test('sidebar shows the given tracing mode and reports a newly selected one', async () => {
    const onTracingModeUpdate = jest.fn(async (_mode: UsageTrackingMode) => {});
    renderWithDesignSystem(
      <TestHarness
        experimentId="1"
        initialEntry="/?tab=overview"
        tracingMode="metadata_only"
        onTracingModeUpdate={onTracingModeUpdate}
      />,
    );

    const select = screen.getByRole('combobox', { name: /Usage tracking/ });
    expect(select).toHaveTextContent('Redact message content');

    await userEvent.click(select);
    await userEvent.click(await screen.findByRole('option', { name: 'Full' }));
    expect(onTracingModeUpdate).toHaveBeenCalledWith('full');
  });

  test('sidebar shows a failed tracing mode change next to the control', () => {
    renderWithDesignSystem(
      <TestHarness experimentId="1" initialEntry="/?tab=overview" tracingModeErrorMessage="Update failed" />,
    );
    expect(screen.getByText('Update failed')).toBeInTheDocument();
  });

  test('keeps Guardrails tab enabled when requested directly in URL', () => {
    renderWithDesignSystem(<TestHarness experimentId="" initialEntry="/?tab=guardrails" />);
    expect(screen.getByRole('tab', { name: 'Guardrails' })).not.toBeDisabled();
  });

  test('Try in Playground opens the experiment playground with the endpoint preselected', async () => {
    renderWithDesignSystem(<TestHarness experimentId="exp-1" initialEntry="/?tab=overview" />);
    expect(screen.queryByRole('link', { name: 'Try in Playground' })).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: 'Try in Playground' }));

    expect(screen.getByTestId('current-location')).toHaveTextContent(
      '/experiments/exp-1/playground?endpoint=test-endpoint',
    );
  });

  test('Try in Playground keeps the active workspace', async () => {
    setActiveWorkspace('team-a');
    try {
      renderWithDesignSystem(<TestHarness experimentId="exp-1" initialEntry="/?tab=overview" />);

      await userEvent.click(screen.getByRole('button', { name: 'Try in Playground' }));

      const [pathname, search] = (screen.getByTestId('current-location').textContent ?? '').split('?');
      expect(pathname).toBe('/experiments/exp-1/playground');
      const params = new URLSearchParams(search);
      expect(params.get('endpoint')).toBe('test-endpoint');
      expect(params.get('workspace')).toBe('team-a');
    } finally {
      setActiveWorkspace(null);
    }
  });

  test('disables Try in Playground when the endpoint has no experiment', async () => {
    renderWithDesignSystem(<TestHarness experimentId="" initialEntry="/?tab=overview" />);
    const button = screen.getByRole('button', { name: 'Try in Playground' });
    expect(button).toBeDisabled();

    await userEvent.click(button);

    expect(screen.getByTestId('current-location')).toHaveTextContent('/?tab=overview');
  });
});
