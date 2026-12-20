import { jest, describe, beforeEach, afterEach, it, expect } from '@jest/globals';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { IntlProvider } from '@databricks/i18n';
import { FormProvider, useForm } from 'react-hook-form';
import { QueryClient, QueryClientProvider } from '@databricks/web-shared/query-client';
import { DesignSystemProvider } from '@databricks/design-system';
import { useFeatureEnabled } from '../../hooks/useServerInfo';
import ScorerFormRenderer from './ScorerFormRenderer';
import { copyToClipboard } from '../../../common/utils/copyToClipboard';
import { setActiveWorkspace } from '../../../workspaces/utils/WorkspaceUtils';
import type { ScorerFormData } from './utils/scorerTransformUtils';
import { SCORER_FORM_MODE, ScorerEvaluationScope } from './constants';
import { LLM_TEMPLATE } from './types';

jest.mock('../../../common/utils/copyToClipboard', () => ({
  copyToClipboard: jest.fn<typeof copyToClipboard>().mockResolvedValue(true),
}));

// Mock the feature flag
jest.mock('../../../common/utils/FeatureUtils', () => ({
  isRunningScorersEnabled: () => true,
  isEvaluatingSessionsInScorersEnabled: () => true,
  isScorerModelSelectionEnabled: () => true,
  isScorerOutputTypeSelectorEnabled: () => false,
}));

jest.mock('../../hooks/useServerInfo', () => ({
  ...jest.requireActual<typeof import('../../hooks/useServerInfo')>('../../hooks/useServerInfo'),
  useFeatureEnabled: jest.fn(),
}));

// Mock the endpoint selector to avoid API calls (forbidden in unit tests)
jest.mock('../../components/EndpointSelector', () => ({
  EndpointSelector: () => <div data-testid="endpoint-selector" />,
}));

// Mock useExperimentIds used by ModelSectionRenderer for cache invalidation
jest.mock('../../components/experiment-page/hooks/useExperimentIds', () => ({
  useExperimentIds: () => ['exp-123'],
}));

// Mock to avoid transitive @databricks/web-shared/comlink resolution failure via SelectTracesModal
jest.mock('./SampleScorerOutputPanelContainer', () => ({
  __esModule: true,
  default: ({
    selectedItemIds,
    isSessionLevelScorer,
  }: {
    selectedItemIds: string[];
    isSessionLevelScorer: boolean;
  }) => (
    <div data-testid="sample-scorer-output-panel">
      {selectedItemIds.length > 0
        ? `${selectedItemIds.length} session selected`
        : isSessionLevelScorer
          ? 'Select sessions'
          : 'Select traces'}
    </div>
  ),
}));

const queryClient = new QueryClient({
  defaultOptions: {
    queries: { retry: false },
  },
});

interface TestWrapperProps {
  defaultValues?: Partial<ScorerFormData>;
  initialSelectedItemIds?: string[];
}

function TestWrapper({ defaultValues, initialSelectedItemIds }: TestWrapperProps) {
  const form = useForm<ScorerFormData>({
    defaultValues: {
      name: 'Test Scorer',
      instructions: 'Test instructions',
      llmTemplate: 'Custom',
      sampleRate: 100,
      scorerType: 'llm',
      model: 'gateway:/some-model',
      evaluationScope: ScorerEvaluationScope.TRACES,
      ...defaultValues,
    },
  });

  return (
    <QueryClientProvider client={queryClient}>
      <DesignSystemProvider>
        <IntlProvider locale="en">
          <FormProvider {...form}>
            <ScorerFormRenderer
              mode={SCORER_FORM_MODE.CREATE}
              handleSubmit={form.handleSubmit}
              onFormSubmit={jest.fn()}
              control={form.control}
              setValue={form.setValue}
              getValues={form.getValues}
              scorerType={defaultValues?.scorerType ?? 'llm'}
              mutation={{ isLoading: false, error: null }}
              componentError={null}
              handleCancel={jest.fn()}
              isSubmitDisabled={false}
              experimentId="exp-123"
              initialSelectedItemIds={initialSelectedItemIds}
            />
          </FormProvider>
        </IntlProvider>
      </DesignSystemProvider>
    </QueryClientProvider>
  );
}

describe('ScorerFormRenderer', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jest.mocked(useFeatureEnabled).mockReturnValue(true);
  });

  afterEach(() => {
    setActiveWorkspace(null);
    queryClient.removeQueries({ queryKey: ['serverInfo'] });
  });

  it('copies a complete custom judge example with the current tracking connection and experiment', async () => {
    setActiveWorkspace('team-a');
    queryClient.setQueryData(['serverInfo'], { tracking_auth: 'kubernetes' });
    render(<TestWrapper defaultValues={{ scorerType: 'custom-code' }} />);

    expect(screen.getByText('MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS=true')).toBeVisible();
    await userEvent.click(screen.getByRole('button', { name: 'Copy full example' }));
    expect(copyToClipboard).toHaveBeenCalledWith(expect.stringContaining('import os'));
    expect(copyToClipboard).toHaveBeenCalledWith(
      expect.stringContaining(
        `os.environ["MLFLOW_TRACKING_AUTH"] = "kubernetes"\nmlflow.set_tracking_uri("${window.location.origin}")\nmlflow.set_workspace("team-a")\nmlflow.set_experiment(experiment_id="exp-123")`,
      ),
    );
    expect(copyToClipboard).toHaveBeenCalledWith(expect.stringContaining('@scorer'));
    expect(copyToClipboard).toHaveBeenCalledWith(expect.stringContaining('mlflow.genai.evaluate('));
    expect(copyToClipboard).toHaveBeenCalledWith(expect.stringContaining('my_custom_judge.register()'));
  });

  describe('Preset Modal Behavior', () => {
    it('should preset scope to SESSIONS when initialScope is SESSIONS', () => {
      render(<TestWrapper defaultValues={{ evaluationScope: ScorerEvaluationScope.SESSIONS }} />);

      const sessionsRadio = screen.getByRole('radio', { name: /sessions/i });
      expect(sessionsRadio).toBeChecked();
    });

    it('should preset selectedItemIds when initialSelectedItemIds is provided', () => {
      render(
        <TestWrapper
          defaultValues={{ evaluationScope: ScorerEvaluationScope.SESSIONS }}
          initialSelectedItemIds={['session-123']}
        />,
      );

      // Button should show "1 session selected" instead of "Select sessions"
      expect(screen.getByText('1 session selected')).toBeInTheDocument();
    });

    it('clears the picked template and its instructions when the scope changes', async () => {
      const user = userEvent.setup();
      render(
        <TestWrapper
          defaultValues={{
            evaluationScope: ScorerEvaluationScope.SESSIONS,
            name: '',
            llmTemplate: LLM_TEMPLATE.KNOWLEDGE_RETENTION,
            instructions: 'Evaluate {{ conversation }}.',
            isInstructionsJudge: true,
          }}
        />,
      );

      await user.click(screen.getByRole('radio', { name: /traces/i }));
      await user.click(screen.getByRole('button', { name: /evaluation criteria/i }));

      expect(screen.getByRole('combobox', { name: 'LLM judge' })).toHaveTextContent('Custom judge');
      expect(screen.getByRole('textbox', { name: 'Instructions' })).toHaveValue('');
    });

    it('should clear selectedItemIds when user changes scope', async () => {
      const user = userEvent.setup();

      render(
        <TestWrapper
          defaultValues={{ evaluationScope: ScorerEvaluationScope.SESSIONS }}
          initialSelectedItemIds={['session-123']}
        />,
      );

      // Initially shows "1 session selected"
      expect(screen.getByText('1 session selected')).toBeInTheDocument();

      // Click on Traces radio to change scope
      const tracesRadio = screen.getByRole('radio', { name: /traces/i });
      await user.click(tracesRadio);

      // After scope change, selected items should be cleared, showing "Select traces"
      expect(screen.getByText('Select traces')).toBeInTheDocument();
    });
  });

  it('keeps a saved Gateway model visible and offers direct entry when AI Gateway is disabled', async () => {
    jest.mocked(useFeatureEnabled).mockReturnValue(false);
    const user = userEvent.setup();
    render(<TestWrapper defaultValues={{ model: 'gateway:/quality-check.v1' }} />);

    await user.click(screen.getByRole('button', { name: /Evaluation criteria/i }));
    expect(screen.getByText('gateway:/quality-check.v1')).toBeInTheDocument();
    expect(screen.getByText('AI Gateway is disabled on this server.')).toBeInTheDocument();
    expect(screen.queryByTestId('endpoint-selector')).not.toBeInTheDocument();

    await user.click(screen.getByText('enter a model identifier'));
    expect(screen.getByRole('textbox', { name: /^Model\b/i })).toBeEnabled();
    expect(screen.queryByText(/Use an endpoint instead/i)).not.toBeInTheDocument();
  });

  describe('Evaluation criteria model placement', () => {
    it('shows model selection inside evaluation criteria instead of general', async () => {
      const user = userEvent.setup();
      render(<TestWrapper />);

      expect(screen.getByRole('button', { name: /General/i })).toHaveAttribute('aria-expanded', 'true');
      expect(screen.queryByRole('button', { name: /^Model$/i })).not.toBeInTheDocument();

      await user.click(screen.getByRole('button', { name: /Evaluation criteria/i }));

      expect(screen.getByText('Model')).toBeInTheDocument();
      expect(screen.getByTestId('endpoint-selector')).toBeInTheDocument();
    });
  });
});
