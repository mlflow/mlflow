import { describe, expect, jest, test } from '@jest/globals';
import { DesignSystemProvider } from '@databricks/design-system';
import { FilterOp, type FilterClause } from '@databricks/web-shared/traces-table';
import { fireEvent, render, screen, within } from '@testing-library/react';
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
    <button type="button" onClick={() => onEndpointSelect('my-gateway-model')}>
      Choose test endpoint
    </button>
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
  fireEvent.change(dialog.getByRole('textbox', { name: 'Describe your filter' }), {
    target: { value: 'Error traces slower than five seconds' },
  });
  const generate = dialog.getByRole('button', { name: 'Generate filter' });
  expect(generate).toBeEnabled();
  await user.click(generate);
  return { dialog, onApply, user };
};

describe('AI trace filtering', () => {
  test('previews a filter from the selected endpoint and applies it only after confirmation', async () => {
    const { dialog, onApply, user } = await generateFilter(`["state = 'ERROR'", "latency > 5000"]`);

    expect(await dialog.findByText("state = 'ERROR' AND latency > 5000 ms")).toBeVisible();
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

    expect(await dialog.findByText(/The model did not return a supported filter/)).toBeVisible();
    expect(dialog.getByRole('button', { name: 'Apply filter' })).toBeDisabled();
    expect(onApply).not.toHaveBeenCalled();
  });

  test('hides the control when Gateway is disabled', () => {
    jest.mocked(useFeatureEnabled).mockReturnValueOnce(false);
    renderSearch();
    expect(screen.queryByRole('button', { name: 'Filter with AI' })).not.toBeInTheDocument();
  });
});
