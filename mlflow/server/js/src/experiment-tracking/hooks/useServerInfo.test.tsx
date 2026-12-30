import { describe, beforeEach, afterEach, test, expect } from '@jest/globals';
import { render, renderHook, waitFor, screen } from '@testing-library/react';
import React from 'react';
import { rest } from 'msw';
import { setupServer } from '../../common/utils/setup-msw';
import {
  useServerInfo,
  useIsFileStore,
  useTraceArchivalEnabled,
  useMultipartDownloadsEnabled,
  useArtifactServingEnabled,
  useFeatureEnabled,
  useWorkspacesEnabled,
  getFeatureEnabledSync,
  getWorkspacesEnabledSync,
  getMultipartDownloadsEnabledSync,
  getModelArtifactPresignedDownloadsSupportedSync,
  getLoggedModelArtifactReadCredentialsSupportedSync,
  resetServerInfoCache,
  SERVER_FEATURE_KEYS,
  ServerInfoProvider,
} from './useServerInfo';
import { QueryClient, QueryClientProvider, onlineManager } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { createMlflowQueryClient } from '@mlflow/mlflow/src/shared/web-shared/query-client/createMlflowQueryClient';

const wrapper = ({ children }: { children: React.ReactNode }) => (
  <QueryClientProvider client={new QueryClient()}>{children}</QueryClientProvider>
);

describe('useServerInfo', () => {
  describe('when backend returns FileStore', () => {
    setupServer(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        return res(ctx.json({ store_type: 'FileStore', workspaces_enabled: false, trace_archival_enabled: false }));
      }),
    );

    test('should return store_type as FileStore', async () => {
      const { result } = renderHook(() => useServerInfo(), { wrapper });

      await waitFor(() => {
        expect(result.current.isLoading).toBe(false);
      });

      expect(result.current.data?.store_type).toBe('FileStore');
    });
  });

  describe('when backend returns SqlAlchemyStore', () => {
    setupServer(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        return res(
          ctx.json({ store_type: 'SqlAlchemyStore', workspaces_enabled: false, trace_archival_enabled: false }),
        );
      }),
    );

    test('should return store_type as SqlAlchemyStore', async () => {
      const { result } = renderHook(() => useServerInfo(), { wrapper });

      await waitFor(() => {
        expect(result.current.isLoading).toBe(false);
      });

      expect(result.current.data?.store_type).toBe('SqlAlchemyStore');
    });
  });

  describe('when backend returns an error', () => {
    setupServer(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        return res(ctx.status(500));
      }),
    );

    test('should return default value (store_type: empty string)', async () => {
      const { result } = renderHook(() => useServerInfo(), { wrapper });

      await waitFor(() => {
        expect(result.current.isLoading).toBe(false);
      });

      expect(result.current.data?.store_type).toBe('');
    });
  });

  describe('when endpoint does not exist (404)', () => {
    setupServer(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        return res(ctx.status(404));
      }),
    );

    test('should return default value (store_type: empty string)', async () => {
      const { result } = renderHook(() => useServerInfo(), { wrapper });

      await waitFor(() => {
        expect(result.current.isLoading).toBe(false);
      });

      expect(result.current.data?.store_type).toBe('');
    });
  });
});

describe('useIsFileStore', () => {
  describe('when backend uses FileStore', () => {
    setupServer(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        return res(ctx.json({ store_type: 'FileStore', workspaces_enabled: false, trace_archival_enabled: false }));
      }),
    );

    test('should return true', async () => {
      const { result } = renderHook(() => useIsFileStore(), { wrapper });

      await waitFor(() => {
        expect(result.current).toBe(true);
      });
    });
  });

  describe('when backend uses SqlAlchemyStore', () => {
    setupServer(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        return res(
          ctx.json({ store_type: 'SqlAlchemyStore', workspaces_enabled: false, trace_archival_enabled: false }),
        );
      }),
    );

    test('should return false', async () => {
      const { result } = renderHook(() => useIsFileStore(), { wrapper });

      await waitFor(() => {
        expect(result.current).toBe(false);
      });
    });
  });
});

describe('useTraceArchivalEnabled', () => {
  describe('when backend enables trace archival', () => {
    setupServer(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        return res(ctx.json({ store_type: 'SqlStore', workspaces_enabled: false, trace_archival_enabled: true }));
      }),
    );

    test('should return true', async () => {
      const { result } = renderHook(() => useTraceArchivalEnabled(), { wrapper });

      await waitFor(() => {
        expect(result.current).toBe(true);
      });
    });
  });

  describe('when backend returns an error', () => {
    setupServer(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        return res(ctx.status(500));
      }),
    );

    test('should return false', async () => {
      const { result } = renderHook(() => useTraceArchivalEnabled(), { wrapper });

      await waitFor(() => {
        expect(result.current).toBe(false);
      });
    });
  });

  describe('when backend omits trace archival support information', () => {
    setupServer(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        return res(ctx.json({ store_type: 'SqlStore', workspaces_enabled: false }));
      }),
    );

    test('should return false for older servers', async () => {
      const { result } = renderHook(() => useTraceArchivalEnabled(), { wrapper });

      await waitFor(() => {
        expect(result.current).toBe(false);
      });
    });
  });
});

describe('useArtifactServingEnabled', () => {
  describe('when the server does not serve artifacts', () => {
    setupServer(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        return res(ctx.json({ store_type: 'SqlStore', artifact_serving_enabled: false }));
      }),
    );

    test('should return false', async () => {
      const { result } = renderHook(() => useArtifactServingEnabled(), { wrapper });
      await waitFor(() => {
        expect(result.current).toBe(false);
      });
    });
  });

  describe('when the server predates the field', () => {
    setupServer(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        return res(ctx.json({ store_type: 'SqlStore' }));
      }),
    );

    test('should return true', async () => {
      const { result } = renderHook(() => useArtifactServingEnabled(), { wrapper });
      await waitFor(() => {
        expect(result.current).toBe(true);
      });
    });
  });
});

describe('useMultipartDownloadsEnabled', () => {
  describe('when backend enables multipart downloads', () => {
    setupServer(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        return res(
          ctx.json({
            store_type: 'SqlStore',
            workspaces_enabled: false,
            trace_archival_enabled: false,
            multipart_uploads_enabled: false,
            multipart_downloads_enabled: true,
          }),
        );
      }),
    );

    test('should return true', async () => {
      const { result } = renderHook(() => useMultipartDownloadsEnabled(), { wrapper });

      await waitFor(() => {
        expect(result.current).toBe(true);
      });
    });
  });

  describe('when backend returns an error', () => {
    setupServer(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        return res(ctx.status(500));
      }),
    );

    test('should return false', async () => {
      const { result } = renderHook(() => useMultipartDownloadsEnabled(), { wrapper });

      await waitFor(() => {
        expect(result.current).toBe(false);
      });
    });
  });

  describe('when backend omits multipart download support information', () => {
    setupServer(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        return res(ctx.json({ store_type: 'SqlStore', workspaces_enabled: false, trace_archival_enabled: false }));
      }),
    );

    test('should return false for older servers', async () => {
      const { result } = renderHook(() => useMultipartDownloadsEnabled(), { wrapper });

      await waitFor(() => {
        expect(result.current).toBe(false);
      });
    });
  });
});

// Helper component to test useWorkspacesEnabled
const WorkspacesTestComponent = () => {
  const { workspacesEnabled, loading } = useWorkspacesEnabled();
  return (
    <div>
      <span data-testid="loading">{loading ? 'loading' : 'loaded'}</span>
      <span data-testid="workspaces-enabled">{workspacesEnabled ? 'true' : 'false'}</span>
    </div>
  );
};

const MultipartDownloadsTestComponent = () => {
  const multipartDownloadsEnabled = useMultipartDownloadsEnabled();
  return <span data-testid="multipart-downloads-enabled">{multipartDownloadsEnabled ? 'true' : 'false'}</span>;
};

const GatewayFeatureTestComponent = ({ defaultValue = true }: { defaultValue?: boolean }) => {
  const gatewayEnabled = useFeatureEnabled(SERVER_FEATURE_KEYS.GATEWAY, defaultValue);
  return <span data-testid="gateway-enabled">{gatewayEnabled ? 'true' : 'false'}</span>;
};

// Helper to create a fresh QueryClient for each test
const createTestQueryClient = () =>
  new QueryClient({
    defaultOptions: {
      queries: {
        retry: false,
      },
    },
  });

// Helper to render with providers
const renderWithProviders = (ui: React.ReactElement, queryClient: QueryClient) => {
  return render(
    <QueryClientProvider client={queryClient}>
      <ServerInfoProvider>{ui}</ServerInfoProvider>
    </QueryClientProvider>,
  );
};

describe('model artifact download capability discovery', () => {
  let queryClient: QueryClient;
  let capabilities: Record<string, boolean>;

  setupServer(
    rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) =>
      res(ctx.json({ store_type: 'SqlStore', ...capabilities })),
    ),
  );

  beforeEach(() => {
    queryClient = createTestQueryClient();
    capabilities = {};
  });

  afterEach(() => {
    resetServerInfoCache();
    queryClient.clear();
  });

  test.each<{ fields: Record<string, boolean>; signing: boolean; credentials: boolean }>([
    { fields: {}, signing: false, credentials: false },
    { fields: { model_artifact_presigned_downloads_supported: true }, signing: true, credentials: false },
    { fields: { logged_model_artifact_read_credentials_supported: true }, signing: false, credentials: true },
  ])('uses only the advertised model artifact APIs: $fields', async ({ fields, signing, credentials }) => {
    capabilities = fields;
    renderWithProviders(<span />, queryClient);
    await waitFor(() => {
      expect(queryClient.getQueryData<{ store_type: string }>(['serverInfo'])?.store_type).toBe('SqlStore');
    });
    expect(getModelArtifactPresignedDownloadsSupportedSync()).toBe(signing);
    expect(getLoggedModelArtifactReadCredentialsSupportedSync()).toBe(credentials);
  });
});

describe('useWorkspacesEnabled and getWorkspacesEnabledSync', () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    queryClient = createTestQueryClient();
  });

  afterEach(() => {
    resetServerInfoCache();
    queryClient.clear();
  });

  describe('when server returns workspaces enabled', () => {
    setupServer(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        return res(ctx.json({ store_type: 'SqlStore', workspaces_enabled: true, trace_archival_enabled: false }));
      }),
    );

    test('should enable workspaces', async () => {
      renderWithProviders(<WorkspacesTestComponent />, queryClient);

      await waitFor(() => {
        expect(screen.getByTestId('loading').textContent).toBe('loaded');
      });

      expect(screen.getByTestId('workspaces-enabled').textContent).toBe('true');
      expect(getWorkspacesEnabledSync()).toBe(true);
    });
  });

  describe('when server returns workspaces disabled', () => {
    setupServer(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        return res(ctx.json({ store_type: 'SqlStore', workspaces_enabled: false, trace_archival_enabled: false }));
      }),
    );

    test('should disable workspaces', async () => {
      renderWithProviders(<WorkspacesTestComponent />, queryClient);

      await waitFor(() => {
        expect(screen.getByTestId('loading').textContent).toBe('loaded');
      });

      expect(screen.getByTestId('workspaces-enabled').textContent).toBe('false');
      expect(getWorkspacesEnabledSync()).toBe(false);
    });
  });

  describe('when network error occurs', () => {
    setupServer(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res) => {
        return res.networkError('Failed to connect');
      }),
    );

    test('should disable workspaces', async () => {
      renderWithProviders(<WorkspacesTestComponent />, queryClient);

      await waitFor(() => {
        expect(screen.getByTestId('loading').textContent).toBe('loaded');
      });

      expect(screen.getByTestId('workspaces-enabled').textContent).toBe('false');
      expect(getWorkspacesEnabledSync()).toBe(false);
    });
  });

  describe('when server error occurs', () => {
    setupServer(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        return res(ctx.status(500));
      }),
    );

    test('should disable workspaces', async () => {
      renderWithProviders(<WorkspacesTestComponent />, queryClient);

      await waitFor(() => {
        expect(screen.getByTestId('loading').textContent).toBe('loaded');
      });

      expect(screen.getByTestId('workspaces-enabled').textContent).toBe('false');
      expect(getWorkspacesEnabledSync()).toBe(false);
    });
  });

  describe('when fetch has not completed', () => {
    setupServer(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        // Never resolve to simulate a pending request.
        return res(ctx.delay('infinite'));
      }),
    );

    test('getWorkspacesEnabledSync returns false before fetch completes', () => {
      // Before render, no queryClient reference is set
      expect(getWorkspacesEnabledSync()).toBe(false);

      const freshQueryClient = createTestQueryClient();
      renderWithProviders(<WorkspacesTestComponent />, freshQueryClient);

      // While still loading (fetch not complete), should return false
      expect(getWorkspacesEnabledSync()).toBe(false);
    });
  });
});

describe('getMultipartDownloadsEnabledSync', () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    queryClient = createTestQueryClient();
  });

  afterEach(() => {
    resetServerInfoCache();
    queryClient.clear();
  });

  describe('when server returns multipart downloads enabled', () => {
    setupServer(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        return res(
          ctx.json({
            store_type: 'SqlStore',
            workspaces_enabled: false,
            trace_archival_enabled: false,
            multipart_uploads_enabled: false,
            multipart_downloads_enabled: true,
          }),
        );
      }),
    );

    test('should return true from the cached server-info response', async () => {
      renderWithProviders(<MultipartDownloadsTestComponent />, queryClient);

      await waitFor(() => {
        expect(screen.getByTestId('multipart-downloads-enabled').textContent).toBe('true');
      });

      expect(getMultipartDownloadsEnabledSync()).toBe(true);
    });
  });
});

describe('useFeatureEnabled and getFeatureEnabledSync', () => {
  const server = setupServer();
  let queryClient: QueryClient;

  beforeEach(() => {
    queryClient = createTestQueryClient();
  });

  afterEach(() => {
    resetServerInfoCache();
    queryClient.clear();
  });

  test('updates React consumers and the synchronous cache when server-info loads', async () => {
    server.use(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        return res(
          ctx.json({
            store_type: 'SqlStore',
            workspaces_enabled: false,
            trace_archival_enabled: false,
            multipart_uploads_enabled: false,
            multipart_downloads_enabled: false,
            features_enabled: { gateway: false },
          }),
        );
      }),
    );

    renderWithProviders(<GatewayFeatureTestComponent />, queryClient);

    await waitFor(() => {
      expect(screen.getByTestId('gateway-enabled').textContent).toBe('false');
    });
    expect(getFeatureEnabledSync(SERVER_FEATURE_KEYS.GATEWAY)).toBe(false);
  });

  test('uses the provided default when an older server omits the feature map', async () => {
    server.use(
      rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
        return res(
          ctx.json({
            store_type: 'SqlStore',
            workspaces_enabled: false,
            trace_archival_enabled: false,
            multipart_uploads_enabled: false,
            multipart_downloads_enabled: false,
          }),
        );
      }),
    );

    renderWithProviders(<GatewayFeatureTestComponent defaultValue={false} />, queryClient);

    await waitFor(() => {
      expect(queryClient.getQueryState(['serverInfo'])?.status).toBe('success');
    });
    expect(screen.getByTestId('gateway-enabled').textContent).toBe('false');
    expect(getFeatureEnabledSync(SERVER_FEATURE_KEYS.GATEWAY, false)).toBe(false);
  });

  test.each([
    { scenario: 'reports it as on', status: 200, featuresEnabled: { review_queue_parity: true }, expected: true },
    { scenario: 'omits it', status: 200, featuresEnabled: { gateway: true }, expected: false },
    { scenario: 'fails', status: 500, featuresEnabled: { review_queue_parity: true }, expected: false },
  ])(
    'review queue parity with a false default is $expected when server-info $scenario',
    async ({ status, featuresEnabled, expected }) => {
      server.use(
        rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
          return res(
            ctx.status(status),
            ctx.json({
              store_type: 'SqlStore',
              workspaces_enabled: false,
              trace_archival_enabled: false,
              multipart_uploads_enabled: false,
              multipart_downloads_enabled: false,
              features_enabled: featuresEnabled,
            }),
          );
        }),
      );

      const { result } = renderHook(() => useFeatureEnabled(SERVER_FEATURE_KEYS.REVIEW_QUEUE_PARITY, false), {
        wrapper: ({ children }) => <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>,
      });

      await waitFor(() => {
        expect(queryClient.getQueryState(['serverInfo'])?.status).toBe('success');
      });
      expect(result.current).toBe(expected);
    },
  );
});

describe('useServerInfo when the browser reports being offline', () => {
  // Regression test: React Query's default networkMode pauses a query before its queryFn runs.
  // Because MlflowRouter gates router creation on useWorkspacesEnabled().loading, a paused
  // serverInfo query left the whole UI on a skeleton with no error and no request. These use the
  // real client from createMlflowQueryClient rather than a bare one, so they cover the wiring the
  // app actually ships. `onlineManager` is a module-level singleton, but Jest gives each test file
  // its own module registry, so this does not leak into other suites.
  setupServer(
    rest.get('/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => {
      return res(
        ctx.json({
          store_type: 'SqlStore',
          workspaces_enabled: true,
          trace_archival_enabled: false,
          multipart_uploads_enabled: false,
          multipart_downloads_enabled: false,
        }),
      );
    }),
  );

  let queryClient: QueryClient;

  const offlineWrapper = ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );

  beforeEach(() => {
    queryClient = createMlflowQueryClient();
    onlineManager.setOnline(false);
  });

  afterEach(() => {
    // setOnline(undefined) restores auto-detection but does not notify listeners; flipping to true
    // first makes the reset resume-safe for anything still subscribed.
    onlineManager.setOnline(true);
    onlineManager.setOnline(undefined);
    queryClient.clear();
  });

  test('resolves instead of pausing forever', async () => {
    const { result } = renderHook(() => useServerInfo(), { wrapper: offlineWrapper });

    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
    });

    // DEFAULT_RESPONSE.store_type is '', so this proves the request actually fired.
    expect(result.current.data?.store_type).toBe('SqlStore');
  });

  test('useWorkspacesEnabled stops loading so the router can be created', async () => {
    const { result } = renderHook(() => useWorkspacesEnabled(), { wrapper: offlineWrapper });

    await waitFor(() => {
      expect(result.current.loading).toBe(false);
    });

    expect(result.current.workspacesEnabled).toBe(true);
  });
});
