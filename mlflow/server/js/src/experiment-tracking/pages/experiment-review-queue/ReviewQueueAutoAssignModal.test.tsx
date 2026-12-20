import { expect, it, jest } from '@jest/globals';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';
import { QueryClient, QueryClientProvider } from '@databricks/web-shared/query-client';

import { fetchAPI } from '../../../common/utils/FetchUtils';
import { ReviewQueueAutoAssignModal } from './ReviewQueueAutoAssignModal';

jest.mock('../../../common/utils/FetchUtils', () => ({
  fetchAPI: jest.fn(),
  getAjaxUrl: (path: string) => path,
}));

it.each([
  { scope: 'the selected items', itemIds: ['tr-1'] },
  { scope: 'the full queue', itemIds: undefined },
])('previews $scope before applying the same assignment settings', async ({ itemIds }) => {
  const api = jest.mocked(fetchAPI).mockClear();
  api.mockResolvedValue({ items: [{ item_id: 'tr-1', assignees: ['alex'] }] });
  const onClose = jest.fn();
  render(
    <IntlProvider locale="en">
      <DesignSystemProvider>
        <QueryClientProvider client={new QueryClient()}>
          <ReviewQueueAutoAssignModal queueId="rq-1" reviewers={['alex', 'sam']} itemIds={itemIds} onClose={onClose} />
        </QueryClientProvider>
      </DesignSystemProvider>
    </IntlProvider>,
  );

  const confirm = screen.getByRole('button', { name: 'Assign items' });
  expect(confirm).toBeDisabled();
  fireEvent.click(screen.getByRole('button', { name: 'Preview assignments' }));
  expect(await screen.findByText('alex: 1 item')).toBeInTheDocument();
  expect(onClose).not.toHaveBeenCalled();
  fireEvent.click(confirm);
  await waitFor(() => expect(onClose).toHaveBeenCalledTimes(1));

  const body = {
    queue_id: 'rq-1',
    ...(itemIds === undefined ? {} : { item_ids: itemIds }),
    strategy: 'round_robin',
    assignees_per_item: 1,
    candidates: ['alex', 'sam'],
  };
  expect(api).toHaveBeenNthCalledWith(1, expect.stringContaining('/items/auto-assign'), {
    method: 'POST',
    body: { ...body, validate_only: true },
  });
  expect(api).toHaveBeenNthCalledWith(2, expect.stringContaining('/items/auto-assign'), {
    method: 'POST',
    body: { ...body, validate_only: false },
  });
});
