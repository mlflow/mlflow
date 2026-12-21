import { describe, jest, beforeEach, test, expect } from '@jest/globals';
import userEvent from '@testing-library/user-event';
import { fireEvent } from '@testing-library/react';
import { renderWithDesignSystem, screen } from '../../../common/utils/TestUtils.react18';
import { GuardrailDetailModal } from './GuardrailDetailModal';
import { GatewayApi } from '../../api';
import { useEndpointsQuery } from '../../hooks/useEndpointsQuery';
import { EndpointSelector } from '../../../experiment-tracking/components/EndpointSelector';

jest.mock('../../api', () => ({
  GatewayApi: {
    createGuardrail: jest.fn(),
    addGuardrailToEndpoint: jest.fn(),
    removeGuardrailFromEndpoint: jest.fn(),
  },
}));
jest.mock('../../hooks/useEndpointsQuery');
jest.mock('@mlflow/mlflow/src/common/utils/reactQueryHooks', () => ({
  useQueryClient: () => ({ invalidateQueries: jest.fn() }),
}));
jest.mock('../../../experiment-tracking/components/EndpointSelector', () => ({
  EndpointSelector: jest.fn(() => null),
}));

const mockRegisterScorer = jest.fn<any>();
jest.mock('../../../experiment-tracking/pages/experiment-scorers/api', () => ({
  registerScorer: (...args: any[]) => mockRegisterScorer(...args),
}));

describe('GuardrailDetailModal', () => {
  const mockConfig = {
    endpoint_id: 'e-123',
    guardrail_id: 'gr-abc',
    execution_order: 1,
    created_at: 1700000000000,
    guardrail: {
      guardrail_id: 'gr-abc',
      name: 'Safety',
      stage: 'BEFORE' as const,
      action: 'VALIDATION' as const,
      created_at: 1700000000000,
      last_updated_at: 1700000000000,
      scorer: { scorer_id: 'sc-123', scorer_version: 2 },
    },
  };

  const defaultProps = {
    open: true,
    onClose: jest.fn(),
    onDelete: jest.fn(),
    onSuccess: jest.fn(),
    endpointId: 'e-123',
    guardrailConfig: mockConfig,
  };

  beforeEach(() => {
    jest.clearAllMocks();
    jest.mocked(useEndpointsQuery).mockReturnValue({ data: [] } as any);
    jest.mocked(EndpointSelector).mockImplementation(() => null);
  });

  test('renders guardrail title and version', () => {
    renderWithDesignSystem(<GuardrailDetailModal {...defaultProps} />);

    expect(screen.getByText('Guardrail: Safety')).toBeInTheDocument();
    expect(screen.getByText('v2')).toBeInTheDocument();
  });

  test('renders stage and action selects', () => {
    renderWithDesignSystem(<GuardrailDetailModal {...defaultProps} />);

    // Stage and action are custom div selectors, not <select> elements
    expect(screen.getByText('Pre-LLM Guardrails')).toBeInTheDocument();
    expect(screen.getByText('Post-LLM Guardrails')).toBeInTheDocument();
    expect(screen.getByText('Block')).toBeInTheDocument();
    expect(screen.getByText('Sanitize')).toBeInTheDocument();
  });

  test('Save button is disabled when there are no changes', () => {
    renderWithDesignSystem(<GuardrailDetailModal {...defaultProps} />);

    const saveButton = screen.getByRole('button', { name: /Save/ });
    expect(saveButton).toBeDisabled();
  });

  test('Save button enables after editing the prompt with valid instructions', async () => {
    renderWithDesignSystem(<GuardrailDetailModal {...defaultProps} />);

    // Use fireEvent.change to set value with template variables (userEvent.type treats { as special)
    const textarea = screen.getByRole('textbox');
    fireEvent.change(textarea, { target: { value: 'Is {{ inputs }} safe?' } });

    expect(screen.getByRole('button', { name: /Save/ })).not.toBeDisabled();
  });

  test.each(['same endpoints', 'unrelated endpoint added'])(
    'preserves unsaved edits when the endpoint query refreshes: %s',
    async (refresh) => {
      const endpoints = [
        { endpoint_id: 'synthetic-judge-id', name: 'synthetic-judge' },
        { endpoint_id: 'synthetic-replacement-id', name: 'synthetic-replacement' },
      ];
      jest.mocked(useEndpointsQuery).mockReturnValue({ data: endpoints } as any);
      jest.mocked(EndpointSelector).mockImplementation(({ currentEndpointName, onEndpointSelect }) => (
        <select
          aria-label="Guardrail model"
          value={currentEndpointName}
          onChange={(event) => onEndpointSelect(event.target.value)}
        >
          {endpoints.map((endpoint) => (
            <option key={endpoint.endpoint_id} value={endpoint.name}>
              {endpoint.name}
            </option>
          ))}
        </select>
      ));
      const config = {
        ...mockConfig,
        guardrail: {
          ...mockConfig.guardrail,
          scorer: {
            ...mockConfig.guardrail.scorer,
            serialized_scorer: JSON.stringify({
              instructions_judge_pydantic_data: {
                instructions: 'Review {{ inputs }} using synthetic policy.',
                model: 'gateway:/synthetic-judge',
              },
            }),
          },
        },
      };
      const { rerender } = renderWithDesignSystem(<GuardrailDetailModal {...defaultProps} guardrailConfig={config} />);
      expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled();

      await userEvent.click(screen.getByRole('option', { name: 'Post-LLM Guardrails' }));
      await userEvent.click(screen.getByRole('option', { name: /Sanitize/ }));
      const editedPrompt = 'Review {{ outputs }} using synthetic replacement policy.';
      fireEvent.change(screen.getByRole('textbox'), { target: { value: editedPrompt } });
      fireEvent.change(screen.getByRole('combobox', { name: 'Guardrail model' }), {
        target: { value: 'synthetic-replacement' },
      });
      expect(screen.getByRole('button', { name: 'Save' })).toBeEnabled();
      rerender(<GuardrailDetailModal {...defaultProps} guardrailConfig={config} />);
      expect(screen.getByRole('textbox')).toHaveValue(editedPrompt);

      jest.mocked(useEndpointsQuery).mockReturnValue({
        data:
          refresh === 'same endpoints'
            ? [...endpoints]
            : [...endpoints, { endpoint_id: 'synthetic-other-id', name: 'synthetic-other' }],
      } as any);
      rerender(<GuardrailDetailModal {...defaultProps} guardrailConfig={config} />);

      expect(screen.getByRole('textbox')).toHaveValue(editedPrompt);
      expect(screen.getByRole('option', { name: 'Post-LLM Guardrails' })).toHaveAttribute('aria-selected', 'true');
      expect(screen.getByRole('option', { name: /Sanitize/ })).toHaveAttribute('aria-selected', 'true');
      expect(screen.getByRole('combobox', { name: 'Guardrail model' })).toHaveValue('synthetic-replacement');
      expect(screen.getByRole('button', { name: 'Save' })).toBeEnabled();

      mockRegisterScorer.mockResolvedValue({ scorer_id: 'synthetic-new-scorer', version: 3 });
      jest.mocked(GatewayApi.createGuardrail).mockResolvedValue({
        guardrail: { guardrail_id: 'synthetic-new-guardrail' } as any,
      });
      jest.mocked(GatewayApi.addGuardrailToEndpoint).mockResolvedValue({ config: {} as any });
      jest.mocked(GatewayApi.removeGuardrailFromEndpoint).mockResolvedValue({} as any);
      await userEvent.click(screen.getByRole('button', { name: 'Save' }));

      expect(JSON.parse(mockRegisterScorer.mock.calls[0][1].serialized_scorer)).toEqual(
        expect.objectContaining({
          instructions_judge_pydantic_data: expect.objectContaining({
            instructions: editedPrompt,
            model: 'gateway:/synthetic-replacement',
          }),
        }),
      );
      expect(GatewayApi.createGuardrail).toHaveBeenCalledWith(
        expect.objectContaining({
          stage: 'AFTER',
          action: 'SANITIZATION',
          action_endpoint_id: 'synthetic-replacement-id',
          scorer_id: 'synthetic-new-scorer',
          scorer_version: 3,
        }),
      );
      expect(defaultProps.onSuccess).toHaveBeenCalled();
    },
  );

  test('resolves the initial model when endpoint data arrives', () => {
    const config = {
      ...mockConfig,
      guardrail: {
        ...mockConfig.guardrail,
        scorer: {
          ...mockConfig.guardrail.scorer,
          serialized_scorer: JSON.stringify({
            instructions_judge_pydantic_data: {
              instructions: 'Review {{ inputs }} using synthetic policy.',
              model: 'gateway:/synthetic-judge-id',
            },
          }),
        },
      },
    };
    const { rerender } = renderWithDesignSystem(<GuardrailDetailModal {...defaultProps} guardrailConfig={config} />);
    expect(jest.mocked(EndpointSelector).mock.lastCall?.[0].currentEndpointName).toBe('synthetic-judge-id');

    jest.mocked(useEndpointsQuery).mockReturnValue({
      data: [{ endpoint_id: 'synthetic-judge-id', name: 'synthetic-judge' }],
    } as any);
    rerender(<GuardrailDetailModal {...defaultProps} guardrailConfig={config} />);

    expect(jest.mocked(EndpointSelector).mock.lastCall?.[0].currentEndpointName).toBe('synthetic-judge');
    expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled();
  });

  test.each(['reopening the modal', 'changing the guardrail'])('resets unsaved edits after %s', (change) => {
    const { rerender } = renderWithDesignSystem(<GuardrailDetailModal {...defaultProps} />);
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Review {{ inputs }} using synthetic policy.' } });
    expect(screen.getByRole('button', { name: 'Save' })).toBeEnabled();

    if (change === 'reopening the modal') {
      rerender(<GuardrailDetailModal {...defaultProps} open={false} />);
      rerender(<GuardrailDetailModal {...defaultProps} />);
    } else {
      rerender(
        <GuardrailDetailModal
          {...defaultProps}
          guardrailConfig={{
            ...mockConfig,
            guardrail: { ...mockConfig.guardrail, guardrail_id: 'synthetic-other-guardrail' },
          }}
        />,
      );
    }

    expect(screen.getByRole('textbox')).toHaveValue('');
    expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled();
  });

  test('Remove button calls onDelete and onClose', async () => {
    renderWithDesignSystem(<GuardrailDetailModal {...defaultProps} />);

    await userEvent.click(screen.getByRole('button', { name: /Delete/ }));

    expect(defaultProps.onDelete).toHaveBeenCalledWith('gr-abc');
    expect(defaultProps.onClose).toHaveBeenCalled();
  });

  test('does not render when guardrailConfig is null', () => {
    renderWithDesignSystem(<GuardrailDetailModal {...defaultProps} guardrailConfig={null} />);
    expect(screen.queryByText(/Guardrail:/)).not.toBeInTheDocument();
  });

  test('does not render when not open', () => {
    renderWithDesignSystem(<GuardrailDetailModal {...defaultProps} open={false} />);
    expect(screen.queryByText('Guardrail: Safety')).not.toBeInTheDocument();
  });

  test('save flow creates new guardrail before removing old one', async () => {
    const newGuardrailId = 'gr-new';
    jest.mocked(GatewayApi.createGuardrail).mockResolvedValue({
      guardrail: { guardrail_id: newGuardrailId } as any,
    });
    jest.mocked(GatewayApi.addGuardrailToEndpoint).mockResolvedValue({ config: {} as any });
    jest.mocked(GatewayApi.removeGuardrailFromEndpoint).mockResolvedValue({} as any);

    renderWithDesignSystem(<GuardrailDetailModal {...defaultProps} />);

    // Change stage by clicking the custom div selector
    await userEvent.click(screen.getByText('Post-LLM Guardrails'));

    await userEvent.click(screen.getByRole('button', { name: /Save/ }));

    // Verify order: create → add → remove
    const createOrder = jest.mocked(GatewayApi.createGuardrail).mock.invocationCallOrder[0];
    const addOrder = jest.mocked(GatewayApi.addGuardrailToEndpoint).mock.invocationCallOrder[0];
    const removeOrder = jest.mocked(GatewayApi.removeGuardrailFromEndpoint).mock.invocationCallOrder[0];
    expect(createOrder).toBeLessThan(addOrder!);
    expect(addOrder).toBeLessThan(removeOrder!);

    expect(GatewayApi.removeGuardrailFromEndpoint).toHaveBeenCalledWith({
      endpoint_id: 'e-123',
      guardrail_id: 'gr-abc',
    });
    expect(defaultProps.onSuccess).toHaveBeenCalled();
  });

  // ─── Stage-variable validation ────────────────────────────────────────

  test('shows Pre-LLM stage hint below instructions field', () => {
    renderWithDesignSystem(<GuardrailDetailModal {...defaultProps} />);

    expect(screen.getByText(/Receives {{ inputs }}/)).toBeInTheDocument();
  });

  test('shows error when Pre-LLM stage instructions reference {{ outputs }}', async () => {
    renderWithDesignSystem(<GuardrailDetailModal {...defaultProps} />);

    const textarea = screen.getByRole('textbox');
    fireEvent.change(textarea, { target: { value: 'Is {{ outputs }} appropriate?' } });

    expect(screen.getByText(/{{ outputs }} is not available in Pre-LLM Guardrails/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Save/ })).toBeDisabled();
  });

  test('shows error when Pre-LLM stage instructions lack {{ inputs }}', async () => {
    renderWithDesignSystem(<GuardrailDetailModal {...defaultProps} />);

    const textarea = screen.getByRole('textbox');
    await userEvent.type(textarea, 'Is this safe?');

    expect(screen.getByText('Pre-LLM Guardrails instructions must reference {{ inputs }}')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Save/ })).toBeDisabled();
  });
});
