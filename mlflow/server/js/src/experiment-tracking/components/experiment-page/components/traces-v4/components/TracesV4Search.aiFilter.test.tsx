import { DesignSystemProvider } from '@databricks/design-system';
import { FilterOp, type FilterClause } from '@databricks/web-shared/traces-table';
import { describe, expect, jest, test } from '@jest/globals';
import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { IntlProvider } from 'react-intl';
import { useFeatureEnabled } from '../../../../../hooks/useServerInfo';
import { PlaygroundApi } from '../../../../../pages/playground/api';
import { TracesV4Search } from './TracesV4Search';

jest.mock('../../../../../hooks/useServerInfo', () => ({
  ...jest.requireActual<typeof import('../../../../../hooks/useServerInfo')>('../../../../../hooks/useServerInfo'),
  useFeatureEnabled: jest.fn(() => true),
}));

jest.mock('../../../../../pages/playground/api', () => ({ PlaygroundApi: { chatCompletion: jest.fn() } }));

jest.mock('../../../../EndpointSelector', () => ({
  EndpointSelector: ({ onEndpointSelect }: { onEndpointSelect: (name: string) => void }) => (
    <button onClick={() => onEndpointSelect('my-gateway-model')}>Choose test endpoint</button>
  ),
}));

const renderSearch = () => {
  const onApply = jest.fn<(filters: FilterClause[]) => void>();
  render(
    <IntlProvider locale="en">
      <DesignSystemProvider>
        <TracesV4Search
          traces={[]}
          value=""
          onChange={() => {}}
          onClear={() => {}}
          onSubmit={() => {}}
          onApplyFilter={() => {}}
          onApplyAiFilters={onApply}
        />
      </DesignSystemProvider>
    </IntlProvider>,
  );
  return onApply;
};

const generateFilter = async (content: string) => {
  jest
    .mocked(PlaygroundApi.chatCompletion)
    .mockResolvedValueOnce({ choices: [{ message: { role: 'assistant', content } }] });
  const onApply = renderSearch();
  const user = userEvent.setup();
  await user.click(screen.getByRole('button', { name: 'Filter with AI' }));
  const dialog = within(await screen.findByRole('dialog', { name: 'Filter with AI' }));
  await user.click(dialog.getByRole('button', { name: 'Choose test endpoint' }));
  await user.type(
    dialog.getByRole('textbox', { name: 'Describe your filter' }),
    'Error traces slower than five seconds',
  );
  await user.click(dialog.getByRole('button', { name: 'Generate filter' }));
  return { dialog, onApply, user };
};

describe('AI trace filtering', () => {
  test('previews a filter from the selected endpoint and applies it only after confirmation', async () => {
    const { dialog, onApply, user } = await generateFilter(`["state = 'ERROR'", "latency > 5000"]`);

    expect(
      await dialog.findByText("attributes.status = 'ERROR' AND attributes.execution_time_ms > 5000"),
    ).toBeVisible();
    expect(PlaygroundApi.chatCompletion).toHaveBeenCalledWith({
      model: 'my-gateway-model',
      messages: [
        { role: 'system', content: expect.any(String) },
        { role: 'user', content: 'Error traces slower than five seconds' },
      ],
    });
    expect(onApply).not.toHaveBeenCalled();

    await user.click(dialog.getByRole('button', { name: 'Apply filter' }));
    expect(onApply).toHaveBeenCalledWith([
      expect.objectContaining({ field: 'state', operator: FilterOp.EQUALS, value: 'ERROR' }),
      expect.objectContaining({ field: 'duration', operator: FilterOp.GREATER_THAN, value: '5000' }),
    ]);
  });

  test('rejects the whole suggestion if any predicate is unsupported', async () => {
    const { dialog, onApply } = await generateFilter(`["state = 'ERROR'", "unknown = 'value'"]`);

    expect(await dialog.findByRole('alert')).toHaveTextContent('The model did not return a supported filter');
    expect(dialog.getByRole('button', { name: 'Apply filter' })).toBeDisabled();
    expect(onApply).not.toHaveBeenCalled();
  });

  test('hides the control when Gateway is disabled', () => {
    jest.mocked(useFeatureEnabled).mockReturnValueOnce(false);
    renderSearch();
    expect(screen.queryByRole('button', { name: 'Filter with AI' })).not.toBeInTheDocument();
  });
});
