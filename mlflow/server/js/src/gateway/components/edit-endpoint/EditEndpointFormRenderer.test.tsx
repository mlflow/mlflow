import React from 'react';
import { describe, expect, jest, test } from '@jest/globals';
import { useForm } from 'react-hook-form';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, useLocation } from '../../../common/utils/RoutingUtils';
import { renderWithDesignSystem, screen } from '../../../common/utils/TestUtils.react18';
import { setActiveWorkspace } from '../../../workspaces/utils/WorkspaceUtils';
import type { TracesTableColumn } from '@databricks/web-shared/genai-traces-table';
import { EditEndpointFormRenderer } from './EditEndpointFormRenderer';
import { StarterCodeCard } from './StarterCodeCard';
import type { EditEndpointFormData } from '../../hooks/useEditEndpointForm';
import type { Endpoint } from '../../types';

jest.mock('./TrafficSplitConfigurator', () => ({ TrafficSplitConfigurator: () => null }));
jest.mock('./FallbackModelsConfigurator', () => ({ FallbackModelsConfigurator: () => null }));
jest.mock('./StarterCodeCard', () => ({ StarterCodeCard: jest.fn(() => null) }));
jest.mock('./EditableEndpointName', () => ({ EditableEndpointName: () => null }));
jest.mock('./GatewayUsageSection', () => ({ GatewayUsageSection: () => null }));
jest.mock('../guardrails/GuardrailsTabContent', () => ({ GuardrailsTabContent: () => null }));
jest.mock('../../../common/components/long-form/LongFormSummary', () => ({
  LongFormSummary: ({ children }: any) => children,
}));
jest.mock('../../../experiment-tracking/components/experiment-page/components/traces-v3/TracesV3Logs', () => ({
  TracesV3Logs: ({ defaultColumns }: { defaultColumns: TracesTableColumn[] }) => (
    <table>
      <thead>
        <tr>
          {defaultColumns.map(({ id, label }) => (
            <th key={id}>{label}</th>
          ))}
        </tr>
      </thead>
    </table>
  ),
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
  isSubmitting = false,
  endpointOverride = endpoint,
}: {
  experimentId: string;
  initialEntry: string;
  trafficSplitModels?: EditEndpointFormData['trafficSplitModels'];
  fallbackModels?: EditEndpointFormData['fallbackModels'];
  hasChanges?: boolean;
  isSubmitting?: boolean;
  endpointOverride?: Endpoint;
}) => {
  const form = useForm<EditEndpointFormData>({
    defaultValues: {
      name: endpoint.name,
      trafficSplitModels,
      fallbackModels,
      usageTracking: Boolean(experimentId),
      experimentId,
    },
  });

  return (
    <MemoryRouter initialEntries={[initialEntry]}>
      <CurrentLocation />
      <EditEndpointFormRenderer
        form={form}
        isLoadingEndpoint={false}
        isSubmitting={isSubmitting}
        loadError={null}
        mutationError={null}
        errorMessage={null}
        endpoint={endpointOverride}
        existingEndpoints={[endpointOverride]}
        isFormComplete
        hasChanges={hasChanges}
        onSubmit={jest.fn(async () => {})}
        onCancel={jest.fn()}
        onNameUpdate={jest.fn(async () => {})}
        onUsageTrackingUpdate={jest.fn(async () => {})}
      />
    </MemoryRouter>
  );
};

const CurrentLocation = () => {
  const location = useLocation();
  return <div data-testid="current-location">{`${location.pathname}${location.search}`}</div>;
};

describe('EditEndpointFormRenderer', () => {
  test('disables Cancel while a save is pending', () => {
    renderWithDesignSystem(
      <TestHarness experimentId="1" initialEntry="/gateway/endpoints/ep-1" hasChanges isSubmitting />,
    );
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeDisabled();
  });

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
        trafficSplitModels={[{ ...model, clientId: 'primary-model', weight: 100 }]}
        fallbackModels={[{ ...model, provider: 'openai', modelName: 'gpt-4o', fallbackOrder: 1 }]}
        hasChanges
      />,
    );

    expect(
      screen.getByText('TypeSafe endpoints require all primary and fallback models to use TypeSafe.'),
    ).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Save changes' })).toBeDisabled();
  });

  test('prevents saving a Gemini Decision endpoint with a chat model fallback', () => {
    const model = {
      modelDefinitionName: 'decider',
      provider: 'vertex_ai',
      modelName: 'gemini-decision-2',
      secretMode: 'existing' as const,
      existingSecretId: 'secret-1',
      newSecret: { name: '', authMode: '', secretFields: {}, configFields: {} },
    };
    renderWithDesignSystem(
      <TestHarness
        experimentId=""
        initialEntry="/?tab=overview"
        trafficSplitModels={[{ ...model, clientId: 'primary-model', weight: 100 }]}
        fallbackModels={[{ ...model, provider: 'gemini', modelName: 'gemini-2.5-flash', fallbackOrder: 1 }]}
        hasChanges
      />,
    );

    expect(
      screen.getByText(
        'Gemini Decision endpoints can only use Gemini Decision models. Remove the other primary and fallback models, or add them to a separate endpoint.',
      ),
    ).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Save changes' })).toBeDisabled();
  });

  test('opens the Traces tab from an existing chart deep link', () => {
    const url = '/gateway/endpoints/ep-1?tab=traces&startTimeLabel=CUSTOM&filter=state::EQUALS::OK';
    renderWithDesignSystem(<TestHarness experimentId="1" initialEntry={url} />);

    expect(screen.getByRole('tab', { name: 'Traces', selected: true })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Open full trace viewer' })).toHaveAttribute(
      'href',
      '/experiments/1/traces',
    );
    expect(screen.getByTestId('current-location')).toHaveTextContent(url);
  });

  test('passes the seven gateway defaults to the shared traces table in display order', () => {
    renderWithDesignSystem(<TestHarness experimentId="1" initialEntry="/?tab=traces" />);
    expect(screen.getAllByRole('columnheader').map((header) => header.textContent)).toEqual([
      'Time',
      'Trace ID',
      'Span ID',
      'Service',
      'State',
      'Principal',
      'Execution time',
    ]);
  });

  test('disables Guardrails tab when experiment id is missing', () => {
    renderWithDesignSystem(<TestHarness experimentId="" initialEntry="/?tab=overview" />);
    expect(screen.getByRole('tab', { name: 'Guardrails' })).toBeDisabled();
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

  test.each([
    ['gemini-decision-2', true],
    ['gemini-2.5-flash', false],
  ])('sets decision starter code and Playground visibility for Vertex AI model %s', (modelName, geminiDecisions) => {
    jest.mocked(StarterCodeCard).mockClear();
    const vertexEndpoint: Endpoint = {
      ...endpoint,
      model_mappings: [
        {
          mapping_id: 'mapping-1',
          endpoint_id: endpoint.endpoint_id,
          model_definition_id: 'model-1',
          weight: 1,
          created_at: 0,
          model_definition: {
            model_definition_id: 'model-1',
            name: 'vertex-model',
            secret_id: 'secret-1',
            secret_name: 'vertex-secret',
            provider: 'vertex_ai',
            model_name: modelName,
            created_at: 0,
            last_updated_at: 0,
            endpoint_count: 1,
          },
        },
      ],
    };
    renderWithDesignSystem(
      <TestHarness experimentId="exp-1" initialEntry="/?tab=overview" endpointOverride={vertexEndpoint} />,
    );

    if (geminiDecisions) {
      expect(screen.queryByRole('button', { name: 'Try in Playground' })).not.toBeInTheDocument();
    } else {
      expect(screen.getByRole('button', { name: 'Try in Playground' })).toBeEnabled();
    }
    expect(jest.mocked(StarterCodeCard).mock.calls[0]?.[0]).toEqual(
      expect.objectContaining({ endpointName: endpoint.name, provider: 'vertex_ai', geminiDecisions }),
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
