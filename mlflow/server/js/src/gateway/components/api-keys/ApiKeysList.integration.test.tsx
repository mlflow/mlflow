import { describe, it, expect } from '@jest/globals';
import { rest } from 'msw';
import userEvent from '@testing-library/user-event';
import { QueryClient, QueryClientProvider } from '../../../common/utils/reactQueryHooks';
import { renderWithDesignSystem, screen, waitFor, within } from '../../../common/utils/TestUtils.react18';
import { MemoryRouter } from '../../../common/utils/RoutingUtils';
import { setupServer } from '../../../common/utils/setup-msw';
import { ApiKeysList } from './ApiKeysList';

const secret = {
  secret_id: 'secret-1',
  secret_name: 'saved-provider-key',
  provider: 'openai',
  masked_values: { api_key: '****test' },
  created_at: 1700000000000,
  last_updated_at: 1700000000000,
};

const secretsListRoute = /\/ajax-api\/3\.0\/mlflow\/(?:gateway\/)?secrets\/list$/;
const secretsDeleteRoute = /\/ajax-api\/3\.0\/mlflow\/(?:gateway\/)?secrets\/delete$/;

const usageRoutes = [
  ['endpoints', 'gateway_endpoints'],
  ['model-definitions', 'gateway_model_definitions'],
  ['endpoints/bindings', 'gateway_bindings'],
] as const;

describe('API key management with unavailable usage', () => {
  const server = setupServer();

  it.each(usageRoutes.flatMap(([route]) => [501, 403, 500].map((status) => ({ route, status }))))(
    'warns and still permits explicit deletion when $route returns HTTP $status',
    async ({ route, status }) => {
      let deleted = false;
      server.use(
        rest.get(secretsListRoute, (req, res, ctx) => res(ctx.json({ secrets: deleted ? [] : [secret] }))),
        ...usageRoutes.map(([usageRoute]) =>
          rest.get(`/ajax-api/3.0/mlflow/gateway/${usageRoute}/list`, (req, res, ctx) =>
            usageRoute === route
              ? res(ctx.status(status), ctx.json({ message: 'Usage unavailable' }))
              : res(ctx.json({})),
          ),
        ),
        rest.delete(secretsDeleteRoute, async (req, res, ctx) => {
          expect(await req.json()).toEqual({ secret_id: secret.secret_id });
          deleted = true;
          return res(ctx.json({}));
        }),
      );
      const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
      renderWithDesignSystem(
        <QueryClientProvider client={queryClient}>
          <MemoryRouter>
            <ApiKeysList />
          </MemoryRouter>
        </QueryClientProvider>,
      );

      expect(await screen.findByText(secret.secret_name)).toBeInTheDocument();
      expect(screen.queryAllByText('Unknown')).toHaveLength(
        route === 'endpoints' ? 2 : route === 'endpoints/bindings' ? 1 : 0,
      );
      await userEvent.click(screen.getAllByRole('checkbox')[1]);
      await userEvent.click(screen.getByRole('button', { name: 'Delete (1)' }));
      const dialog = screen.getByRole('dialog');
      expect(within(dialog).getByText(/Usage information is unavailable/)).toBeInTheDocument();
      await userEvent.click(within(dialog).getByRole('button', { name: 'Delete' }));
      expect(await screen.findByText('No API keys created')).toBeInTheDocument();
      expect(deleted).toBe(true);
    },
  );

  it.each(['endpoints/bindings', 'model-definitions'])(
    'preserves known endpoint usage when %s fails',
    async (failedRoute) => {
      const endpoint = {
        endpoint_id: 'endpoint-1',
        name: 'linked-endpoint',
        model_mappings: [{ model_definition: { secret_id: secret.secret_id } }],
      };
      let clickedSecretId = '';
      server.use(
        rest.get(secretsListRoute, (req, res, ctx) => res(ctx.json({ secrets: [secret] }))),
        rest.get('/ajax-api/3.0/mlflow/gateway/endpoints/list', (req, res, ctx) =>
          res(ctx.json({ endpoints: [endpoint] })),
        ),
        ...['endpoints/bindings', 'model-definitions'].map((route) =>
          rest.get(`/ajax-api/3.0/mlflow/gateway/${route}/list`, (req, res, ctx) =>
            route === failedRoute
              ? res(ctx.status(route === 'endpoints/bindings' ? 403 : 500))
              : res(
                  ctx.json(
                    route === 'model-definitions'
                      ? { model_definitions: [] }
                      : { bindings: [{ endpoint_id: endpoint.endpoint_id }] },
                  ),
                ),
          ),
        ),
      );
      renderWithDesignSystem(
        <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
          <MemoryRouter>
            <ApiKeysList
              onEndpointsClick={(selectedSecret) => {
                clickedSecretId = selectedSecret.secret_id;
              }}
            />
          </MemoryRouter>
        </QueryClientProvider>,
      );

      await screen.findByText(secret.secret_name);
      await userEvent.click(screen.getByRole('button', { name: '1' }));
      expect(clickedSecretId).toBe(secret.secret_id);
      if (failedRoute === 'endpoints/bindings') {
        expect(screen.getAllByText('Unknown')).toHaveLength(1);
      } else {
        expect(screen.getByText('1 resource')).toBeInTheDocument();
        expect(screen.queryByText('Unknown')).not.toBeInTheDocument();
      }
      await userEvent.click(screen.getAllByRole('checkbox')[1]);
      await userEvent.click(screen.getByRole('button', { name: 'Delete (1)' }));
      const dialog = screen.getByRole('dialog');
      expect(within(dialog).getByText(/1 API key is currently in use by endpoints/)).toBeInTheDocument();
      expect(within(dialog).getByText(/Usage information is unavailable/)).toBeInTheDocument();
    },
  );

  it('does not show cached usage as current after a failed refresh', async () => {
    server.use(
      rest.get(secretsListRoute, (req, res, ctx) => res(ctx.json({ secrets: [secret] }))),
      ...usageRoutes.map(([route]) =>
        rest.get(`/ajax-api/3.0/mlflow/gateway/${route}/list`, (req, res, ctx) => res(ctx.status(500))),
      ),
    );
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    usageRoutes.forEach(([, queryKey]) =>
      queryClient.setQueryData(queryKey === 'gateway_endpoints' ? [queryKey, {}] : [queryKey], {}),
    );
    renderWithDesignSystem(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter>
          <ApiKeysList />
        </MemoryRouter>
      </QueryClientProvider>,
    );

    await waitFor(() => expect(screen.getAllByText('Unknown').length).toBeGreaterThan(0));
    expect(screen.getByText(secret.secret_name)).toBeInTheDocument();
  });

  it('does not describe retained endpoint data as current after its refresh fails', async () => {
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    queryClient.setQueryData(['gateway_endpoints', {}], {
      endpoints: [
        { endpoint_id: 'cached-endpoint', model_mappings: [{ model_definition: { secret_id: secret.secret_id } }] },
      ],
    });
    server.use(
      rest.get(secretsListRoute, (req, res, ctx) => res(ctx.json({ secrets: [secret] }))),
      rest.get('/ajax-api/3.0/mlflow/gateway/endpoints/list', (req, res, ctx) => res(ctx.status(500))),
      rest.get('/ajax-api/3.0/mlflow/gateway/model-definitions/list', (req, res, ctx) =>
        res(ctx.json({ model_definitions: [] })),
      ),
      rest.get('/ajax-api/3.0/mlflow/gateway/endpoints/bindings/list', (req, res, ctx) =>
        res(ctx.json({ bindings: [] })),
      ),
    );
    renderWithDesignSystem(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter>
          <ApiKeysList />
        </MemoryRouter>
      </QueryClientProvider>,
    );

    await waitFor(() => expect(screen.getAllByText('Unknown')).toHaveLength(2));
    expect(queryClient.getQueryData(['gateway_endpoints', {}])).toMatchObject({
      endpoints: [{ endpoint_id: 'cached-endpoint' }],
    });
    await userEvent.click(screen.getAllByRole('checkbox')[1]);
    await userEvent.click(screen.getByRole('button', { name: 'Delete (1)' }));
    const dialog = screen.getByRole('dialog');
    expect(within(dialog).getByText(/Usage information is unavailable/)).toBeInTheDocument();
    expect(within(dialog).queryByText(/currently in use by endpoints/)).not.toBeInTheDocument();
    expect(within(dialog).getByRole('button', { name: 'Delete' })).toBeEnabled();
  });
});
