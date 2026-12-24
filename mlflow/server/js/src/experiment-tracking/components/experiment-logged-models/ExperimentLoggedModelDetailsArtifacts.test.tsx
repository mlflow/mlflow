import { afterAll, afterEach, jest, describe, beforeAll, beforeEach, test, expect } from '@jest/globals';

import { DesignSystemProvider } from '@databricks/design-system';
import userEvent from '@testing-library/user-event';
import { rest } from 'msw';
import { IntlProvider } from 'react-intl';
import { Provider } from 'react-redux';
import { applyMiddleware, combineReducers, compose, createStore } from 'redux';
import promiseMiddleware from 'redux-promise-middleware';
import thunk from 'redux-thunk';
import { setupServer } from '../../../common/utils/setup-msw';
import { render, screen, waitFor } from '../../../common/utils/TestUtils.react18';
import { apis, artifactsByRunUuid } from '../../reducers/Reducers';
import type { LoggedModelRegistrationProto } from '../../types';
import { ExperimentLoggedModelDetailsArtifacts } from './ExperimentLoggedModelDetailsArtifacts';
import { useGetRunQuery } from '../run-page/hooks/useGetRunQuery';
import { MlflowService } from '../../sdk/MlflowService';
import { setupTestRouter, testRoute, TestRouter } from '../../../common/utils/RoutingTestUtils';
import { setActiveWorkspace } from '../../../workspaces/utils/WorkspaceUtils';
import {
  getLoggedModelArtifactReadCredentialsSupportedSync,
  getWorkspacesEnabledSync,
} from '../../hooks/useServerInfo';

jest.mock('../run-page/hooks/useGetRunQuery');

jest.mock('../../hooks/useServerInfo', () => ({
  ...jest.requireActual<typeof import('../../hooks/useServerInfo')>('../../hooks/useServerInfo'),
  getLoggedModelArtifactReadCredentialsSupportedSync: jest.fn(),
  getWorkspacesEnabledSync: jest.fn(),
}));

const getWorkspacesEnabledSyncMock = jest.mocked(getWorkspacesEnabledSync);

describe('ExperimentLoggedModelDetailsArtifacts integration test', () => {
  const { history } = setupTestRouter();
  let capturedRequests: { url: string; workspaceHeader: string | null; storageHeader: string | null }[] = [];
  const server = setupServer(
    rest.get(/\/?ajax-api\/2\.0\/mlflow\/logged-models\/[^/]+\/artifacts\/directories/, (req, res, ctx) => {
      capturedRequests.push({
        url: req.url.toString(),
        workspaceHeader: req.headers.get('X-MLFLOW-WORKSPACE'),
        storageHeader: req.headers.get('x-storage-header'),
      });
      return res(
        ctx.json({
          root_uri: 'dbfs:/databricks/mlflow-tracking/123/logged_models/test-model-id/artifacts',
          files: [
            {
              path: 'conda.yaml',
              is_dir: false,
              file_size: 123,
            },
            { path: 'MLmodel', is_dir: false, file_size: 80 },
            {
              path: 'requirements.txt',
              is_dir: false,
              file_size: 234,
            },
          ],
        }),
      );
    }),
    rest.post(
      /\/?ajax-api\/2\.0\/mlflow\/logged-models\/[^/]+\/artifacts\/credentials-for-download/,
      async (req, res, ctx) => {
        capturedRequests.push({
          url: req.url.toString(),
          workspaceHeader: req.headers.get('X-MLFLOW-WORKSPACE'),
          storageHeader: req.headers.get('x-storage-header'),
        });
        const body = (await req.json()) as { paths: string[] };
        const path = body.paths[0];
        return res(
          ctx.json({
            credentials: [
              {
                credential_info: {
                  type: 'AWS_PRESIGNED_URL',
                  signed_uri: `https://storage.example/artifacts/${encodeURIComponent(path)}`,
                  path,
                  headers: [{ name: 'x-storage-header', value: 'required' }],
                },
              },
            ],
          }),
        );
      },
    ),
    rest.get(/^https:\/\/storage\.example\/artifacts\//, (req, res, ctx) => {
      capturedRequests.push({
        url: req.url.toString(),
        workspaceHeader: req.headers.get('X-MLFLOW-WORKSPACE'),
        storageHeader: req.headers.get('x-storage-header'),
      });
      const path = decodeURIComponent(req.url.pathname.split('/').pop() ?? '');
      if (path === 'MLmodel') {
        return res(ctx.text('flavors: {}\nsignature:\n  inputs: \'[{"name":"weekly_demand","type":"double"}]\'\n'));
      }
      return res(ctx.text('this is text file content of ' + path));
    }),
  );

  const renderTestComponent = (sourceRunId?: string, registrations?: LoggedModelRegistrationProto[]) => {
    const loggedModel = {
      info: {
        model_id: 'test-model-id',
        source_run_id: sourceRunId,
        registrations,
        artifact_uri: 'dbfs:/databricks/mlflow-tracking/123/logged_models/test-model-id/artifacts',
      },
    };

    const store = createStore(
      combineReducers({
        entities: combineReducers({
          artifactsByRunUuid,
          artifactRootUriByRunUuid: () => ({}),
          modelVersionsByModel: () => ({}),
        }),
        apis,
      }),
      {},
      compose(applyMiddleware(thunk, promiseMiddleware())),
    );

    const artifacts = () => <ExperimentLoggedModelDetailsArtifacts loggedModel={loggedModel} />;
    const view = render(artifacts(), {
      wrapper: ({ children }) => (
        <DesignSystemProvider>
          <IntlProvider locale="en">
            <Provider store={store}>
              <TestRouter routes={[testRoute(<>{children}</>)]} history={history} />
            </Provider>
          </IntlProvider>
        </DesignSystemProvider>
      ),
    });
    return { ...view, refresh: () => view.rerender(artifacts()) };
  };

  test('keeps the model preview while loading and opening its source run artifacts', async () => {
    const refetchRun = jest.fn<ReturnType<typeof useGetRunQuery>['refetchRun']>();
    jest.mocked(useGetRunQuery).mockReturnValue({ loading: true, refetchRun });
    const listRun = jest.spyOn(MlflowService, 'listArtifacts').mockResolvedValue({
      files: [{ path: 'training.log', is_dir: false, file_size: 20 }],
    });
    const { refresh } = renderTestComponent('source-run');

    await userEvent.click(await screen.findByText('requirements.txt'));
    expect(await screen.findByText('this is text file content of requirements.txt')).toBeVisible();

    jest.mocked(useGetRunQuery).mockReturnValue({
      data: {
        __typename: 'MlflowRunExtension',
        info: {
          __typename: 'MlflowRunInfo',
          runUuid: 'source-run',
          runName: 'Training run',
          experimentId: '1',
          artifactUri: 'mlflow-artifacts:/1/source-run/artifacts',
          status: null,
          endTime: null,
          lifecycleStage: null,
          startTime: null,
          userId: null,
        },
        data: null,
        experiment: null,
        inputs: null,
        outputs: null,
        modelVersions: null,
      },
      loading: false,
      refetchRun,
    });
    refresh();
    expect(screen.getByText('this is text file content of requirements.txt')).toBeVisible();
    expect(listRun).not.toHaveBeenCalled();

    await userEvent.click(screen.getByRole('button', { name: 'Training run' }));
    expect(await screen.findByText('training.log')).toBeVisible();
    expect(screen.getByText('this is text file content of requirements.txt')).toBeVisible();
    expect(listRun).toHaveBeenCalledWith(expect.objectContaining({ run_uuid: 'source-run' }));
  });

  beforeAll(() => {
    getWorkspacesEnabledSyncMock.mockReturnValue(true);
    jest.mocked(getLoggedModelArtifactReadCredentialsSupportedSync).mockReturnValue(true);
    setActiveWorkspace('team-a');
    process.env['MLFLOW_USE_ABSOLUTE_AJAX_URLS'] = 'true';
    server.listen();
  });

  beforeEach(() => {
    const mswFetch = global.fetch;
    jest.spyOn(global, 'fetch').mockImplementation(async (input, init) => {
      const response = await mswFetch(input, init);
      const url = input instanceof Request ? input.url : String(input);
      if (url.startsWith('https://storage.example/artifacts/')) {
        // MSW's Response polyfill has a Node stream body. Expose the browser
        // reader contract so this integration exercises the bounded text reader.
        const bytes = new TextEncoder().encode(await response.text());
        let delivered = false;
        Object.defineProperty(response, 'body', {
          value: {
            getReader: () => ({
              read: async () => {
                if (delivered) return { done: true, value: undefined };
                delivered = true;
                return { done: false, value: bytes };
              },
              cancel: async () => {},
              releaseLock: () => {},
            }),
          },
        });
      }
      return response;
    });
  });

  afterAll(() => {
    jest.restoreAllMocks();
    setActiveWorkspace(null);
    server.close();
  });

  afterEach(() => {
    jest.restoreAllMocks();
    capturedRequests = [];
    server.resetHandlers();
  });

  test('keeps registry messaging out of a registered logged model artifact preview', async () => {
    renderTestComponent(undefined, [{ name: 'Forecast', version: '1' }]);

    await userEvent.click(await screen.findByLabelText('MLmodel'));
    expect(await screen.findByText('weekly_demand')).toBeVisible();
    expect(screen.getByRole('button', { name: 'Show raw YAML' })).toBeVisible();
    expect(screen.queryByRole('link', { name: /model registry/i })).not.toBeInTheDocument();
  });

  test('should render list of artifacts and display file contents', async () => {
    const { getByText } = renderTestComponent();

    await waitFor(() => {
      expect(getByText('requirements.txt')).toBeInTheDocument();
      expect(getByText('conda.yaml')).toBeInTheDocument();
    });

    await userEvent.click(getByText('requirements.txt'));

    await waitFor(() => {
      expect(getByText('this is text file content of requirements.txt')).toBeInTheDocument();
    });

    const trackingServerRequests = capturedRequests.filter((req) => !req.url.startsWith('https://storage.example/'));
    expect(trackingServerRequests.length).toBeGreaterThan(0);
    for (const req of trackingServerRequests) {
      expect(req.workspaceHeader).toBe('team-a');
    }
    expect(
      capturedRequests.some((req) => req.url.includes('/artifacts/files') || req.url.includes('/get-artifact')),
    ).toBe(false);
    expect(capturedRequests.find((req) => req.url.startsWith('https://storage.example/'))).toEqual(
      expect.objectContaining({ workspaceHeader: null, storageHeader: 'required' }),
    );
    expect(getLoggedModelArtifactReadCredentialsSupportedSync).toHaveBeenCalled();
  });
});
