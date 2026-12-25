import { jest, describe, beforeEach, it, expect, afterEach, test } from '@jest/globals';
import { last } from 'lodash';
import { render, screen, waitFor } from '@testing-library/react';
import ArtifactPage from './ArtifactPage';
import ShowArtifactPage from './artifact-view-components/ShowArtifactPage';
import { CompareRunArtifactView } from './CompareRunArtifactView';
import { RunViewArtifactTab } from './run-page/RunViewArtifactTab';
import { QueryClient, QueryClientProvider } from '../../common/utils/reactQueryHooks';
import * as FetchUtils from '../../common/utils/FetchUtils';
import { MockedReduxStoreProvider } from '../../common/utils/TestUtils';
import { MlflowService } from '../sdk/MlflowService';
import { ArtifactNode } from '../utils/ArtifactUtils';
import { IntlProvider } from 'react-intl';
import userEvent from '@testing-library/user-event';
import { getArtifactContent, getArtifactBytesContent } from '../../common/utils/ArtifactUtils';
import { TestRouter, testRoute } from '../../common/utils/RoutingTestUtils';
import { useLocation, useNavigate } from '../../common/utils/RoutingUtils';
import { MLFLOW_LOGGED_ARTIFACTS_TAG } from '../constants';
import Utils from '../../common/utils/Utils';
import { Services } from '../../model-registry/services';
import type { ReduxState } from '../../redux-types';
import { applyMiddleware, createStore, type DeepPartial } from 'redux';
import { Provider } from 'react-redux';
import promiseMiddleware from 'redux-promise-middleware';
import { artifactsByRunUuid } from '../reducers/Reducers';
import type { KeyValueEntity } from '../../common/types';
import type { RunInfoEntity } from '../types';
// eslint-disable-next-line import/no-nodejs-modules
import { readFileSync } from 'fs';
import { ErrorWrapper } from '../../common/utils/ErrorWrapper';
import { DesignSystemProvider } from '@databricks/design-system';

// eslint-disable-next-line no-restricted-syntax -- TODO(FEINF-4392)
jest.setTimeout(30000); // Larger timeout for integration testing

jest.mock('../../common/utils/ArtifactUtils', () => ({
  ...jest.requireActual<typeof import('../../common/utils/ArtifactUtils')>('../../common/utils/ArtifactUtils'),
  getArtifactContent: jest.fn(),
  getArtifactBytesContent: jest.fn(),
}));

jest.mock('../utils/PresignedArtifactUtils', () => ({
  fetchArtifactPreferPresigned: (
    _params: unknown,
    legacyArtifactLocation: string,
    getArtifactData: (artifactLocation: string) => Promise<unknown>,
  ) => getArtifactData(legacyArtifactLocation),
}));

jest.mock('../../common/utils/FeatureUtils', () => ({
  ...jest.requireActual<typeof import('../../common/utils/FeatureUtils')>('../../common/utils/FeatureUtils'),
}));

// List of various artifacts to be downloaded and rendered
const artifactTestCases: string[] = [
  // JSON files
  'json/table_eval_data.json',
  'json/table_unnamed_columns.json',
  'json/table_eval_broken.json',

  // JSON Lines files
  'jsonl/events.jsonl',

  // GeoJSON files
  'geojson/sample.geojson',

  // CSV files
  'csv/csv_colons.csv',
  'csv/csv_commas.csv',
  'csv/csv_broken.csv',

  // Image files
  'png/sample_small.png',

  // HTML files
  'html/test_html.html',

  // PDF files
  'pdf/pdf_sample.pdf',
];

// A small stub that satisfies <RequestStateWrapper> by
// providing fake API responses that are always fulfilled
const alwaysFulfilledResponseApiStub = new Proxy(
  {},
  {
    get() {
      return { active: false };
    },
  },
);

/**
 * Local util that loads a fixture file from the artifact-fixtures directory
 */
const loadLocalArtifactFixtureFile = (fileName: string) =>
  readFileSync([__dirname, 'run-page/artifact-fixtures', fileName].join('/'));

/**
 * Mocks the artifact retrieval utils to return the provided artifact data
 */
const mockArtifactRetrieval = <T extends BlobPart>(artifactData: T) => {
  const getArtifactContentMocked = (_: string, isBinary = false) => {
    return new Promise((fetchArtifactResolve, reject) => {
      const blob = new Blob([artifactData]);
      const fileReader = new FileReader();

      fileReader.onload = (event) => {
        if (!event?.target?.result) {
          return reject();
        }
        fetchArtifactResolve(event.target.result);
      };

      if (isBinary) {
        fileReader.readAsArrayBuffer(blob);
      } else {
        fileReader.readAsText(blob);
      }
    });
  };
  jest
    .mocked(getArtifactContent)
    .mockImplementation((artifactLocation) => getArtifactContentMocked(artifactLocation) as Promise<string>);
  jest
    .mocked(getArtifactBytesContent)
    .mockImplementation((artifactLocation) => getArtifactContentMocked(artifactLocation, true) as Promise<ArrayBuffer>);
};

/**
 * Creates fake run tags. If a file is JSON, it will be tagged as a logged artifact.
 */
const createRunTagsForFile = (baseFileName: string): Record<string, KeyValueEntity> => {
  if (baseFileName.endsWith('.json')) {
    return {
      [MLFLOW_LOGGED_ARTIFACTS_TAG]: {
        key: MLFLOW_LOGGED_ARTIFACTS_TAG,
        value: `[{"path": "${baseFileName}", "type": "table"}]`,
      },
    };
  }

  return {};
};

describe('Artifact page, artifact files rendering integration test', () => {
  beforeEach(() => {
    jest.spyOn(MlflowService, 'listArtifacts').mockResolvedValue({});
    jest.spyOn(Services, 'searchRegisteredModels').mockResolvedValue({ registered_models: [] });
  });
  it.each(artifactTestCases)('renders artifact file: %s', async (fileName) => {
    const fileContents = loadLocalArtifactFixtureFile(fileName);
    const baseFilename = last(fileName.split('/')) ?? '';

    const runTags = createRunTagsForFile(baseFilename);

    mockArtifactRetrieval(fileContents);

    const testReduxStoreState: DeepPartial<ReduxState> = {
      apis: alwaysFulfilledResponseApiStub,
      entities: {
        modelVersionsByModel: {},
        artifactRootUriByRunUuid: {
          'test-run-uuid': 'dbfs:/some-path/',
        },
        artifactsByRunUuid: {
          'test-run-uuid': new ArtifactNode(true, undefined, {
            [baseFilename]: new ArtifactNode(
              false,
              {
                path: baseFilename,
                is_dir: false,
                file_size: 1000,
              },
              undefined,
            ),
          }),
        },
      },
    };

    render(<ArtifactPage runUuid="test-run-uuid" runTags={runTags} experimentId="test-experiment-id" />, {
      wrapper: ({ children }) => (
        <TestRouter
          routes={[
            testRoute(
              <DesignSystemProvider>
                <IntlProvider locale="en">
                  <MockedReduxStoreProvider state={testReduxStoreState}>{children}</MockedReduxStoreProvider>
                </IntlProvider>
              </DesignSystemProvider>,
            ),
          ]}
        />
      ),
    });

    // Wait for the artifact tree to be rendered
    await waitFor(() => {
      expect(screen.getByText(baseFilename)).toBeInTheDocument();
    });

    // Click on the artifact to open it
    await userEvent.click(screen.getByText(baseFilename));

    // Wait for the artifact to be loaded and rendered
    await waitFor(() => {
      expect(screen.getByTitle(baseFilename)).toBeInTheDocument();
      expect(screen.queryByText('Artifact loading')).not.toBeInTheDocument();
    });
  });

  it.each([
    { scenario: 'run and model trees', modelOnly: false, artifactPath: '' },
    { scenario: 'model-only run without model metadata', modelOnly: true, artifactPath: '' },
    { scenario: 'model-only run deep link', modelOnly: true, artifactPath: '/artifacts/model-notes.txt' },
  ])('browses $scenario with one preview', async ({ modelOnly, artifactPath }) => {
    const runUuid = 'test-run-uuid';
    const modelId = 'm-test';
    const findTreeNode = (name: string) =>
      screen.findByLabelText(name, { selector: '[data-testid="artifact-tree-node"]' });
    const modelResponse = {
      model: { info: { model_id: modelId, name: 'Forecast model', experiment_id: 'test-experiment-id' } },
    };
    let resolveModel = () => {};
    const fetchModel = jest.spyOn(FetchUtils, 'fetchAPI').mockImplementation(() =>
      modelOnly
        ? Promise.resolve(modelResponse)
        : new Promise((resolve) => {
            resolveModel = () => resolve(modelResponse);
          }),
    );
    const cannotLoadModel = modelOnly && !artifactPath;
    if (cannotLoadModel) fetchModel.mockRejectedValue(new Error('Model lookup failed'));
    const listModelArtifacts = jest.spyOn(MlflowService, 'listArtifactsLoggedModel').mockResolvedValue({});
    const rootWithFile = (path: string) =>
      new ArtifactNode(true, undefined, {
        [path]: new ArtifactNode(false, { path, is_dir: false, file_size: 20 }, undefined),
      });
    const state: DeepPartial<ReduxState> = {
      apis: alwaysFulfilledResponseApiStub,
      entities: {
        modelVersionsByModel: {},
        artifactRootUriByRunUuid: {},
        artifactsByRunUuid: {
          [runUuid]: modelOnly ? new ArtifactNode(true, undefined, {}) : rootWithFile('run-notes.txt'),
          [modelId]: rootWithFile('model-notes.txt'),
        },
      },
    };
    mockArtifactRetrieval('artifact content');

    const queryClient = new QueryClient({ defaultOptions: { queries: { cacheTime: 0 } } });
    const store = createStore(
      (current = state, action): DeepPartial<ReduxState> => ({
        ...current,
        entities: {
          ...current.entities,
          artifactsByRunUuid: artifactsByRunUuid(current.entities?.artifactsByRunUuid, action),
        },
      }),
      applyMiddleware(promiseMiddleware()),
    );
    render(
      <RunViewArtifactTab
        runUuid={runUuid}
        experimentId="test-experiment-id"
        runTags={{}}
        runOutputs={{
          __typename: 'MlflowRunOutputs',
          modelOutputs: [{ __typename: 'MlflowModelOutput', modelId, step: '0' }],
        }}
      />,
      {
        wrapper: ({ children }) => (
          <TestRouter
            initialEntries={[`/runs/${runUuid}${artifactPath}`]}
            routes={[
              testRoute(
                <DesignSystemProvider>
                  <IntlProvider locale="en">
                    <QueryClientProvider client={queryClient}>
                      <Provider store={store}>{children}</Provider>
                    </QueryClientProvider>
                  </IntlProvider>
                </DesignSystemProvider>,
              ),
            ]}
          />
        ),
      },
    );

    if (modelOnly) {
      const modelName = cannotLoadModel ? modelId : 'Forecast model';
      expect(await findTreeNode('model-notes.txt')).toBeVisible();
      expect(listModelArtifacts).toHaveBeenCalledWith(expect.objectContaining({ loggedModelId: modelId }));
      if (!artifactPath) await userEvent.click(await findTreeNode('model-notes.txt'));
      expect(await screen.findByTitle('model-notes.txt')).toBeVisible();

      const listRunArtifacts = jest.mocked(MlflowService.listArtifacts);
      listRunArtifacts.mockClear().mockResolvedValue({
        files: [{ path: 'first-run-file.txt', is_dir: false, file_size: 20 }],
      });
      await userEvent.click(screen.getByRole('button', { name: runUuid, expanded: false }));
      expect(await findTreeNode('first-run-file.txt')).toBeVisible();
      expect(listRunArtifacts).toHaveBeenCalledWith({ run_uuid: runUuid });
      expect(screen.getByRole('button', { name: modelName, expanded: true })).toBeVisible();
      expect(screen.getByTitle('model-notes.txt')).toBeVisible();
      return;
    }

    await userEvent.click(await findTreeNode('run-notes.txt'));
    expect(fetchModel).toHaveBeenCalledWith(expect.stringContaining(`/logged-models/${modelId}`));
    expect(await screen.findByTitle('run-notes.txt')).toBeVisible();
    expect(listModelArtifacts).not.toHaveBeenCalled();
    expect(screen.queryByRole('button', { name: 'Forecast model' })).not.toBeInTheDocument();

    resolveModel();
    await userEvent.click(await screen.findByRole('button', { name: 'Forecast model' }));
    await userEvent.click(await findTreeNode('model-notes.txt'));
    expect(await screen.findByTitle('model-notes.txt')).toBeVisible();
    expect(screen.queryByTitle('run-notes.txt')).not.toBeInTheDocument();
    expect(listModelArtifacts).toHaveBeenCalledWith(expect.objectContaining({ loggedModelId: modelId }));

    await userEvent.click(screen.getByText('run-notes.txt'));
    expect(await screen.findByTitle('run-notes.txt')).toBeVisible();
    expect(await findTreeNode('model-notes.txt')).toBeVisible();
  });

  it.each(['unknown', 'm-test'])('browses run and model artifacts with linked source %s', async (linkedSource) => {
    const runUuid = 'test-run-uuid';
    const modelId = 'm-test';
    const fetchModel = jest.spyOn(FetchUtils, 'fetchAPI').mockResolvedValue({
      model: { info: { model_id: modelId, name: 'Forecast model', experiment_id: 'test-experiment-id' } },
    });
    const listModelArtifacts = jest.spyOn(MlflowService, 'listArtifactsLoggedModel').mockClear().mockResolvedValue({});
    const linkedPath = 'reports/model notes:%#.txt';
    const reports = new ArtifactNode(false, { path: 'reports', is_dir: true }, undefined);
    reports.setChildren([{ path: linkedPath, is_dir: false, file_size: 20 }]);
    const rootWithFile = (path: string) =>
      new ArtifactNode(true, undefined, {
        [path]: new ArtifactNode(false, { path, is_dir: false, file_size: 20 }, undefined),
      });
    const state: DeepPartial<ReduxState> = {
      apis: alwaysFulfilledResponseApiStub,
      entities: {
        modelVersionsByModel: {},
        artifactRootUriByRunUuid: {},
        artifactsByRunUuid: {
          [runUuid]: rootWithFile('run-notes.txt'),
          [modelId]: new ArtifactNode(true, undefined, { reports }),
        },
      },
    };
    mockArtifactRetrieval('artifact content');

    const queryClient = new QueryClient({ defaultOptions: { queries: { cacheTime: 0 } } });
    const LocationSearch = () => {
      const { search } = useLocation();
      const navigate = useNavigate();
      return (
        <>
          <output aria-label="Current search">{search}</output>
          <button
            type="button"
            onClick={() =>
              navigate(`/artifacts?${new URLSearchParams({ selectedArtifact: `${modelId}:${linkedPath}` })}`)
            }
          >
            Open model artifact link
          </button>
        </>
      );
    };
    const initialSearch = new URLSearchParams({ workspace: 'team-a' });
    if (linkedSource) initialSearch.set('selectedArtifact', `${linkedSource}:${linkedPath}`);
    render(
      <RunViewArtifactTab
        runUuid={runUuid}
        experimentId="test-experiment-id"
        runTags={{}}
        runOutputs={{
          __typename: 'MlflowRunOutputs',
          modelOutputs: [{ __typename: 'MlflowModelOutput', modelId, step: '0' }],
        }}
      />,
      {
        wrapper: ({ children }) => (
          <TestRouter
            initialEntries={[`/artifacts?${initialSearch}`]}
            routes={[
              testRoute(
                <DesignSystemProvider>
                  <IntlProvider locale="en">
                    <QueryClientProvider client={queryClient}>
                      <MockedReduxStoreProvider state={state}>{children}</MockedReduxStoreProvider>
                    </QueryClientProvider>
                    <LocationSearch />
                  </IntlProvider>
                </DesignSystemProvider>,
              ),
            ]}
          />
        ),
      },
    );

    if (linkedSource === modelId) {
      expect(await screen.findByTitle(linkedPath)).toBeVisible();
      expect(listModelArtifacts).toHaveBeenCalledWith(
        expect.objectContaining({ loggedModelId: modelId, path: 'reports' }),
      );
    } else {
      expect(await screen.findByText('Select a file to preview')).toBeVisible();
      const modelButton = await screen.findByRole('button', { name: 'Forecast model' });
      expect(listModelArtifacts).not.toHaveBeenCalled();
      await userEvent.click(modelButton);
      await userEvent.click(await screen.findByLabelText('reports'));
      await userEvent.click(await screen.findByLabelText('model notes:%#.txt'));
      expect(await screen.findByTitle(linkedPath)).toBeVisible();
    }
    expect(fetchModel).toHaveBeenCalledWith(expect.stringContaining(`/logged-models/${modelId}`));
    expect(screen.queryByTitle('run-notes.txt')).not.toBeInTheDocument();
    expect(listModelArtifacts).toHaveBeenCalledWith(expect.objectContaining({ loggedModelId: modelId }));

    await userEvent.click(screen.getByLabelText('run-notes.txt'));
    expect(await screen.findByTitle('run-notes.txt')).toBeVisible();
    expect(screen.getByLabelText('model notes:%#.txt')).toBeVisible();
    const currentSearch = new URLSearchParams(screen.getByLabelText('Current search').textContent ?? '');
    expect(currentSearch.get('selectedArtifact')).toBe(`${runUuid}:run-notes.txt`);
    expect(currentSearch.get('workspace')).toBe('team-a');

    await userEvent.click(screen.getByRole('button', { name: 'Open model artifact link' }));
    expect(await screen.findByTitle(linkedPath)).toBeVisible();
  });

  it('renders the model signature from the legacy folder and the MLmodel file', async () => {
    const fileContents = loadLocalArtifactFixtureFile('models/MLmodel');

    const runTags = {
      [Utils.loggedModelsTag]: {
        key: Utils.loggedModelsTag,
        value: `[{"artifact_path":"logged_model","signature":{"inputs":"","outputs":"","params":null},"flavors":{"python_function":{"cloudpickle_version":"2.2.1","loader_module":"mlflow.pyfunc.model","python_model":"python_model.pkl","env":{"conda":"conda.yaml","virtualenv":"python_env.yaml"},"python_version":"3.10.12"}},"run_id":"test-run-uuid","model_uuid":"test-model-uuid","utc_time_created":"2023-01-01 10:57:14.780880"}]`,
      },
    };

    mockArtifactRetrieval(fileContents);

    const loggedModelFolder = new ArtifactNode(false, { path: 'logged_model', is_dir: true }, undefined);
    loggedModelFolder.setChildren([{ path: 'logged_model/MLmodel', is_dir: false, file_size: 1000 }]);

    const testReduxStoreState: DeepPartial<ReduxState> = {
      apis: alwaysFulfilledResponseApiStub,
      entities: {
        modelVersionsByModel: {
          Forecast: {
            1: { name: 'Forecast', version: '1', source: 'dbfs:/some-path/artifacts/logged_model', status: 'READY' },
          },
        },
        artifactRootUriByRunUuid: {
          'test-run-uuid': 'dbfs:/some-path/artifacts',
        },
        artifactsByRunUuid: {
          'test-run-uuid': new ArtifactNode(true, undefined, {
            logged_model: loggedModelFolder,
          }),
        },
      },
    };

    render(<ArtifactPage runUuid="test-run-uuid" runTags={runTags} experimentId="test-experiment-id" />, {
      wrapper: ({ children }) => (
        <TestRouter
          routes={[
            testRoute(
              <IntlProvider locale="en">
                <DesignSystemProvider>
                  <MockedReduxStoreProvider state={testReduxStoreState}>{children}</MockedReduxStoreProvider>
                </DesignSystemProvider>
              </IntlProvider>,
            ),
          ]}
        />
      ),
    });

    expect(await screen.findByText('test_model_input')).toBeVisible();
    expect(screen.getByText('test_model_output')).toBeVisible();
    expect(screen.getByRole('link', { name: 'model registry' })).toBeVisible();

    await userEvent.click(await screen.findByLabelText('MLmodel'));
    const showRawYaml = await screen.findByRole('button', { name: 'Show raw YAML' });
    expect(screen.getByText('test_model_input')).toBeVisible();
    expect(screen.getByText('test_model_output')).toBeVisible();
    expect(screen.getByText('Model schema')).toBeVisible();
    expect(screen.getByRole('link', { name: 'model registry' })).toBeVisible();
    await userEvent.click(showRawYaml);
    expect(screen.queryByText('Model schema')).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: 'Show model details' }));
    expect(screen.getByText('Model schema')).toBeVisible();
  });
  it.each(['[null]', '[{"type":"object","name":"broken"}]', '[{"type":"tensor"}]'])(
    'falls back to raw YAML for malformed signature %s',
    async (inputs) => {
      const raw = `# Original model metadata\nflavors: {}\nsignature:\n  inputs: '${inputs}'\n`;
      mockArtifactRetrieval(raw);

      render(
        <DesignSystemProvider>
          <IntlProvider locale="en">
            <ShowArtifactPage runUuid="test-run-uuid" artifactRootUri="artifacts" path="MLmodel" />
          </IntlProvider>
        </DesignSystemProvider>,
      );

      expect(await screen.findByText('# Original model metadata')).toBeVisible();
      expect(screen.queryByText('Model schema')).not.toBeInTheDocument();
    },
  );

  it('shows the nested model signature without snippets for the enclosing logged model', async () => {
    mockArtifactRetrieval(loadLocalArtifactFixtureFile('models/MLmodel'));

    render(
      <DesignSystemProvider>
        <IntlProvider locale="en">
          <ShowArtifactPage
            runUuid="test-run-uuid"
            artifactRootUri="artifacts"
            path="inner/MLmodel"
            loggedModelId="m-outer"
            isLoggedModelsMode
          />
        </IntlProvider>
      </DesignSystemProvider>,
    );

    expect(await screen.findByText('test_model_input')).toBeVisible();
    expect(screen.queryByText(/The code snippets below/)).not.toBeInTheDocument();
    expect(screen.queryByText('Validate the model before deployment')).not.toBeInTheDocument();
  });

  it('compares MLmodel signatures without an unverified registration prompt', async () => {
    jest.mocked(MlflowService.listArtifacts).mockResolvedValue({
      files: [{ path: 'MLmodel', is_dir: false, file_size: 1000 }],
    });
    mockArtifactRetrieval(loadLocalArtifactFixtureFile('models/MLmodel'));
    const runUuids = ['first-run', 'second-run'];
    const runInfos: RunInfoEntity[] = runUuids.map((runUuid) => ({
      artifactUri: `file:///tmp/${runUuid}/artifacts`,
      experimentId: 'test-experiment',
      lifecycleStage: 'active',
      runUuid,
      runName: runUuid,
      startTime: 0,
      endTime: 1,
      status: 'FINISHED',
    }));

    render(
      <DesignSystemProvider>
        <IntlProvider locale="en">
          <CompareRunArtifactView runUuids={runUuids} runInfos={runInfos} colWidth={400} />
        </IntlProvider>
      </DesignSystemProvider>,
    );

    await userEvent.click(await screen.findByLabelText('MLmodel'));
    await waitFor(() => expect(screen.getAllByText('test_model_input')).toHaveLength(2));
    expect(screen.queryByRole('link', { name: /model registry/i })).not.toBeInTheDocument();
  });
});

describe('Artifact page, artifact list request error handling', () => {
  beforeEach(() => {
    jest.spyOn(MlflowService, 'listArtifacts').mockResolvedValue({});
    jest.spyOn(console, 'error').mockImplementation(() => {});
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  // Mock failed API response as a slice of redux store which ArtifactPage uses for getting error state
  const alwaysFailingResponseApiStub = new Proxy(
    {},
    {
      get() {
        return { active: false, error: new ErrorWrapper({ message: 'User does not have permissions' }, 403) };
      },
    },
  );

  const testReduxStoreState: DeepPartial<ReduxState> = {
    apis: alwaysFailingResponseApiStub,
    entities: {
      modelVersionsByModel: {},
      artifactRootUriByRunUuid: {},
      artifactsByRunUuid: {},
    },
  };

  test('renders error message when artifact list request fails', async () => {
    render(<ArtifactPage runUuid="test-run-uuid" runTags={{}} experimentId="test-experiment-id" />, {
      wrapper: ({ children }) => (
        <TestRouter
          routes={[
            testRoute(
              <IntlProvider locale="en">
                <MockedReduxStoreProvider state={testReduxStoreState}>{children}</MockedReduxStoreProvider>
              </IntlProvider>,
            ),
          ]}
        />
      ),
    });

    await waitFor(() => {
      expect(screen.getByText('Loading artifact failed')).toBeInTheDocument();
      expect(screen.getByText('User does not have permissions')).toBeInTheDocument();
    });
  });
});
