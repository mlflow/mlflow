import { beforeEach, describe, expect, jest, test } from '@jest/globals';
import userEvent from '@testing-library/user-event';
import { renderWithDesignSystem, screen, waitFor } from '../../../common/utils/TestUtils.react18';
import { QueryClient, QueryClientProvider } from '../../../common/utils/reactQueryHooks';
import { MemoryRouter } from '../../../common/utils/RoutingUtils';
import { GatewayApi } from '../../api';
import type { Endpoint, EndpointBinding } from '../../types';
import { EndpointsList } from './EndpointsList';

// Keep the list and its query hooks real while controlling server responses.
jest.mock('../../api');

const endpoint: Endpoint = {
  endpoint_id: 'endpoint-1',
  name: 'Test endpoint',
  model_mappings: [],
  created_at: 0,
  last_updated_at: 0,
};

const binding: EndpointBinding = {
  endpoint_id: endpoint.endpoint_id,
  resource_type: 'scorer',
  resource_id: 'scorer-1',
  created_at: 0,
};

const renderList = () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return {
    client,
    ...renderWithDesignSystem(
      <QueryClientProvider client={client}>
        <MemoryRouter>
          <EndpointsList />
        </MemoryRouter>
      </QueryClientProvider>,
    ),
  };
};

describe('EndpointsList', () => {
  beforeEach(() => {
    jest.resetAllMocks();
    jest.mocked(GatewayApi.listEndpoints).mockResolvedValue({ endpoints: [] });
    jest.mocked(GatewayApi.listEndpointBindings).mockResolvedValue({ bindings: [] });
  });

  test('shows onboarding after a successful empty response', async () => {
    renderList();
    expect(await screen.findByText('Get started with AI Gateway')).toBeInTheDocument();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  test('shows endpoints after successful list and bindings responses', async () => {
    jest.mocked(GatewayApi.listEndpoints).mockResolvedValue({ endpoints: [endpoint] });
    renderList();
    expect(await screen.findByRole('link', { name: endpoint.name })).toBeInTheDocument();
    expect(screen.queryByText('Get started with AI Gateway')).not.toBeInTheDocument();
  });

  test('shows an endpoint error instead of onboarding and recovers on retry', async () => {
    jest.mocked(GatewayApi.listEndpoints).mockRejectedValueOnce(new Error('Server unavailable'));
    renderList();
    expect(await screen.findByRole('alert')).toHaveTextContent('Failed to load endpoints.');
    expect(screen.queryByText('Get started with AI Gateway')).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(await screen.findByText('Get started with AI Gateway')).toBeInTheDocument();
    expect(GatewayApi.listEndpoints).toHaveBeenCalledTimes(2);
    expect(GatewayApi.listEndpointBindings).toHaveBeenCalledTimes(1);
  });

  test('does not hide an endpoint error while bindings are still loading', async () => {
    jest.mocked(GatewayApi.listEndpoints).mockRejectedValue(new Error('Server unavailable'));
    jest.mocked(GatewayApi.listEndpointBindings).mockReturnValue(new Promise(() => {}));
    renderList();
    expect(await screen.findByRole('alert')).toHaveTextContent('Failed to load endpoints.');
    expect(screen.queryByText('Loading endpoints...')).not.toBeInTheDocument();
  });

  test('shows a separate usage error and retries bindings without reloading endpoints', async () => {
    jest.mocked(GatewayApi.listEndpoints).mockResolvedValue({ endpoints: [endpoint] });
    jest.mocked(GatewayApi.listEndpointBindings).mockRejectedValueOnce(new Error('Bindings unavailable'));
    renderList();
    expect(await screen.findByRole('alert')).toHaveTextContent('Failed to load endpoint usage.');
    expect(screen.queryByRole('link', { name: endpoint.name })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Delete' })).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(await screen.findByRole('link', { name: endpoint.name })).toBeInTheDocument();
    expect(GatewayApi.listEndpoints).toHaveBeenCalledTimes(1);
    expect(GatewayApi.listEndpointBindings).toHaveBeenCalledTimes(2);
  });

  test('recovers from both failures by retrying each failed query', async () => {
    jest.mocked(GatewayApi.listEndpoints).mockRejectedValueOnce(new Error('Endpoints unavailable'));
    jest.mocked(GatewayApi.listEndpointBindings).mockRejectedValueOnce(new Error('Bindings unavailable'));
    renderList();
    expect(await screen.findByRole('alert')).toHaveTextContent('Failed to load endpoints.');
    await userEvent.click(screen.getByRole('button', { name: 'Retry' }));
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('Failed to load endpoint usage.'));
    await userEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(await screen.findByText('Get started with AI Gateway')).toBeInTheDocument();
  });

  test('shows a refetch failure instead of a filtered empty state, even with cached data', async () => {
    jest.mocked(GatewayApi.listEndpoints).mockResolvedValueOnce({ endpoints: [endpoint] });
    const { client } = renderList();
    await screen.findByRole('link', { name: endpoint.name });
    await userEvent.type(screen.getByPlaceholderText('Search Endpoints'), 'missing');
    expect(await screen.findByText('No endpoints found')).toBeInTheDocument();

    jest.mocked(GatewayApi.listEndpoints).mockRejectedValue(new Error('Server unavailable'));
    await client.invalidateQueries(['gateway_endpoints']);
    expect(await screen.findByRole('alert')).toHaveTextContent('Failed to load endpoints.');
    expect(screen.queryByText('No endpoints found')).not.toBeInTheDocument();
  });

  test.each(['endpoints', 'bindings'] as const)(
    'closes an open delete dialog after a background %s failure and keeps it closed after retry',
    async (query) => {
      jest.mocked(GatewayApi.listEndpoints).mockResolvedValue({ endpoints: [endpoint] });
      jest.mocked(GatewayApi.listEndpointBindings).mockResolvedValue({
        bindings: [binding],
      });
      const { client } = renderList();
      await screen.findByRole('link', { name: endpoint.name });
      await userEvent.click(screen.getAllByRole('checkbox')[0]);
      await userEvent.click(screen.getByRole('button', { name: 'Delete (1)' }));
      expect(await screen.findByRole('dialog')).toBeInTheDocument();
      expect(screen.getByRole('alert')).toHaveTextContent('1 endpoint is currently in use.');

      if (query === 'endpoints') {
        jest.mocked(GatewayApi.listEndpoints).mockRejectedValueOnce(new Error('Server unavailable'));
      } else {
        jest.mocked(GatewayApi.listEndpointBindings).mockRejectedValueOnce(new Error('Usage unavailable'));
      }
      await client.invalidateQueries([query === 'endpoints' ? 'gateway_endpoints' : 'gateway_bindings']);
      await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
      await userEvent.click(screen.getByRole('button', { name: 'Retry' }));
      await screen.findByPlaceholderText('Search Endpoints');
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
      expect(screen.getByRole('button', { name: 'Delete' })).toBeDisabled();
      expect(screen.getAllByRole('checkbox')[0]).not.toBeChecked();
      expect(GatewayApi.deleteEndpoint).not.toHaveBeenCalled();
    },
  );

  test('does not reopen the usage drawer after a background bindings failure and retry', async () => {
    jest.mocked(GatewayApi.listEndpoints).mockResolvedValue({ endpoints: [endpoint] });
    jest.mocked(GatewayApi.listEndpointBindings).mockResolvedValue({ bindings: [binding] });
    const { client } = renderList();
    await userEvent.click(await screen.findByRole('button', { name: '1 resource' }));
    expect(await screen.findByRole('dialog')).toBeInTheDocument();

    jest.mocked(GatewayApi.listEndpointBindings).mockRejectedValueOnce(new Error('Usage unavailable'));
    await client.invalidateQueries(['gateway_bindings']);
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    await userEvent.click(screen.getByRole('button', { name: 'Retry' }));
    await screen.findByRole('button', { name: '1 resource' });
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });
});
