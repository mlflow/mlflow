import { expect, it, jest } from '@jest/globals';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';
import { QueryClient, QueryClientProvider } from '@databricks/web-shared/query-client';

import { GenericNetworkRequestError } from '@databricks/web-shared/errors';

import { fetchOrFail } from '../../../common/utils/FetchUtils';
import { ReviewQueueAutoAssignModal } from './ReviewQueueAutoAssignModal';

jest.mock('../../../common/utils/FetchUtils', () => ({
  fetchOrFail: jest.fn(),
  getAjaxUrl: (path: string) => path,
}));

it.each([
  { scope: 'the selected items', itemIds: ['tr-1'] },
  { scope: 'the full queue', itemIds: undefined },
])('previews $scope before applying the same assignment settings', async ({ itemIds }) => {
  const api = jest.mocked(fetchOrFail).mockReset();
  const items = [{ item_id: 'tr-1', assignees: ['alex'] }];
  const updated = [{ item_id: 'tr-1', assignees: ['sam'] }];
  api.mockResolvedValue({ json: async () => ({ items }) } as Response);
  if (!itemIds) {
    api.mockResolvedValueOnce({ json: async () => ({ items }) } as Response).mockRejectedValueOnce(
      new GenericNetworkRequestError({
        status: 409,
        response: { json: async () => ({ items: updated }) } as Response,
      }),
    );
  }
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
  fireEvent.click(confirm);
  if (!itemIds) {
    expect(await screen.findByText('sam: 1 item')).toBeInTheDocument();
    expect(onClose).not.toHaveBeenCalled();
    await waitFor(() => expect(confirm).toBeEnabled());
    fireEvent.click(confirm);
  }
  await waitFor(() => expect(onClose).toHaveBeenCalledTimes(1));
  if (!itemIds) expect(JSON.parse(api.mock.calls[2][1]?.body as string).expected_assignments).toEqual(updated);

  const body = {
    queue_id: 'rq-1',
    ...(itemIds === undefined ? {} : { item_ids: itemIds }),
    strategy: 'round_robin',
    assignees_per_item: 1,
    candidates: ['alex', 'sam'],
  };
  expect(JSON.parse(api.mock.calls[0][1]?.body as string)).toEqual({ ...body, validate_only: true });
  expect(JSON.parse(api.mock.calls[1][1]?.body as string)).toEqual({
    ...body,
    validate_only: false,
    expected_assignments: items,
  });
});
