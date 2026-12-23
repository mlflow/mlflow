import { afterEach, beforeEach, jest, test, expect } from '@jest/globals';
import userEvent from '@testing-library/user-event';
import { screen, renderWithIntl, waitFor, within } from '../../common/utils/TestUtils.react18';
import { MockedProvider } from '../../common/utils/graphQLHooks';
import { MemoryRouter } from '../../common/utils/RoutingUtils';
import { Provider } from 'react-redux';
import thunk from 'redux-thunk';
import configureStore from 'redux-mock-store';
import promiseMiddleware from 'redux-promise-middleware';
import { ExperimentListView } from './ExperimentListView';
import Fixtures from '../utils/test-utils/Fixtures';
import { DesignSystemProvider } from '@databricks/design-system';
import { useExperimentListQuery, useInvalidateExperimentList } from './experiment-page/hooks/useExperimentListQuery';
import { useUpdateExperimentTags } from './experiment-page/hooks/useUpdateExperimentTags';
import { useTagsFilter } from './experiment-page/hooks/useTagsFilter';
import { MlflowService } from '../sdk/MlflowService';
import { NOTE_CONTENT_TAG } from '../utils/NoteUtils';

jest.mock('./experiment-page/hooks/useExperimentListQuery', () => ({
  useExperimentListQuery: jest.fn(),
  useInvalidateExperimentList: jest.fn(),
}));

jest.mock('./experiment-page/hooks/useUpdateExperimentTags', () => ({
  useUpdateExperimentTags: jest.fn(),
}));

jest.mock('./experiment-page/hooks/useTagsFilter', () => ({
  useTagsFilter: jest.fn(),
}));

const invalidateExperimentList = jest.fn();

beforeEach(() => {
  jest.spyOn(MlflowService, 'getExperiment').mockResolvedValue({ experiment: Fixtures.createExperiment() });
});

afterEach(() => {
  jest.restoreAllMocks();
  invalidateExperimentList.mockClear();
});

const mountComponent = (props: { experiments: any[]; tagsFilter?: any[]; filterBySearch?: boolean }) => {
  const mockStore = configureStore([thunk, promiseMiddleware()]);

  jest.mocked(useInvalidateExperimentList).mockReturnValue(invalidateExperimentList);
  jest.mocked(useExperimentListQuery).mockImplementation((params) => ({
    data: props.filterBySearch
      ? props.experiments.filter(({ name }) => name.includes(params?.searchFilter ?? ''))
      : props.experiments.slice(25),
    error: undefined,
    isLoading: false,
    hasNextPage: false,
    hasPreviousPage: false,
    onNextPage: jest.fn(),
    onPreviousPage: jest.fn(),
    // @ts-expect-error Type 'Mock<UnknownFunction>' is not assignable to parameter
    refetch: jest.fn(),
    pageSizeSelect: {
      options: [10],
      default: 10,
      onChange: jest.fn(),
    },
    sorting: [],
    setSorting: jest.fn(),
  }));

  jest.mocked(useUpdateExperimentTags).mockReturnValue({
    isLoading: false,
    EditTagsModal: <span />,
    showEditExperimentTagsModal: jest.fn(),
  });

  jest.mocked(useTagsFilter).mockReturnValue({
    tagsFilter: props.tagsFilter ?? [],
    setTagsFilter: jest.fn(),
    isTagsFilterOpen: false,
    setIsTagsFilterOpen: jest.fn(),
  });

  return renderWithIntl(
    <DesignSystemProvider>
      <Provider
        store={mockStore({
          entities: {
            experimentsById: {},
          },
        })}
      >
        <MemoryRouter>
          <MockedProvider>
            <ExperimentListView />
          </MockedProvider>
        </MemoryRouter>
      </Provider>
    </DesignSystemProvider>,
  );
};

test('If button to create experiment is pressed then open CreateExperimentModal', async () => {
  mountComponent({ experiments: Fixtures.experiments });
  await userEvent.click(screen.getByTestId('create-experiment-table-empty-state-button'));
  expect(screen.getByText('Create Experiment')).toBeInTheDocument();
});

test('should render when experiments are empty', () => {
  mountComponent({
    experiments: [],
  });

  // Get the sidebar header as proof that the component rendered
  expect(screen.getByText('Create your first experiment')).toBeInTheDocument();
});

test('paginated list should not render everything when there are many experiments', () => {
  const keys = Array.from(Array(1000).keys()).map((k) => k.toString());
  const localExperiments = keys.map((k) => Fixtures.createExperiment({ experimentId: k, name: k }));

  mountComponent({
    experiments: localExperiments,
  });
  const selected = screen.getAllByTestId('experiment-list-item');
  expect(selected.length).toBeLessThan(keys.length);
});

test('should show "No experiments found" when tags filter is active and experiments list is empty', () => {
  mountComponent({
    experiments: [],
    tagsFilter: [{ key: 'team', operator: 'IS', value: 'ml' }],
  });

  expect(screen.getByText('No experiments found')).toBeInTheDocument();
  expect(screen.queryByText('Create your first experiment')).not.toBeInTheDocument();
});

test('Tag filter button shows active filter count when filters are applied', () => {
  mountComponent({
    experiments: [],
    tagsFilter: [
      { key: 'team', operator: 'IS', value: 'alpha' },
      { key: 'project', operator: 'IS', value: 'nlp' },
    ],
  });

  expect(screen.getByRole('button', { name: /Tag · 2/ })).toBeInTheDocument();
});

test('Tag filter button shows no count when no filters are applied', () => {
  mountComponent({
    experiments: [],
    tagsFilter: [],
  });

  const tagButton = screen.getByRole('button', { name: /^Tag$/ });
  expect(tagButton).toBeInTheDocument();
  expect(tagButton).not.toHaveTextContent('·');
});

test('Delete button is disabled when checked experiments are hidden by the search filter', async () => {
  mountComponent({
    experiments: [
      Fixtures.createExperiment({ experimentId: '1', name: 'alpha-exp' }),
      Fixtures.createExperiment({ experimentId: '2', name: 'beta-exp' }),
    ],
    filterBySearch: true,
  });

  await userEvent.type(screen.getByTestId('search-experiment-input'), 'alpha{Enter}');
  await userEvent.click(screen.getByTestId('experiment-list-item-check-box'));
  expect(screen.getByTestId('delete-experiments-button')).toBeEnabled();

  await userEvent.clear(screen.getByTestId('search-experiment-input'));
  await userEvent.type(screen.getByTestId('search-experiment-input'), 'beta{Enter}');
  expect(await screen.findByText('beta-exp')).toBeInTheDocument();
  expect(screen.queryByText('alpha-exp')).not.toBeInTheDocument();
  expect(screen.getByTestId('delete-experiments-button')).toBeDisabled();
});

test('Select all keeps keyboard focus when toggled', async () => {
  const user = userEvent.setup();
  mountComponent({
    experiments: [Fixtures.createExperiment({ experimentId: '1', name: 'Training' })],
    filterBySearch: true,
  });
  const [selectAll] = screen.getAllByRole('checkbox');

  selectAll.focus();
  await user.keyboard('[Space]');
  expect(selectAll).toHaveFocus();
  expect(selectAll).toBeChecked();
  await user.keyboard('[Space]');
  expect(selectAll).toHaveFocus();
  expect(selectAll).not.toBeChecked();
});

test('renames the selected row and keeps the dialog open if the server rejects the name', async () => {
  const user = userEvent.setup();
  const updateExperiment = jest
    .spyOn(MlflowService, 'updateExperiment')
    .mockRejectedValueOnce(new Error('This name is already taken'))
    .mockResolvedValue({});
  mountComponent({
    experiments: [
      { ...Fixtures.createExperiment({ experimentId: '1', name: 'Training' }), allowedActions: ['RENAME'] },
    ],
    filterBySearch: true,
  });

  await user.click(screen.getByRole('button', { name: 'Actions for Training' }));
  expect(screen.queryByRole('menuitem', { name: 'Delete' })).not.toBeInTheDocument();
  await user.click(await screen.findByRole('menuitem', { name: 'Rename' }));
  const dialog = within(await screen.findByRole('dialog', { name: 'Rename experiment' }));
  const input = dialog.getByRole('textbox', { name: 'Experiment name' });
  await waitFor(() => expect(input).toHaveFocus());
  await user.clear(input);
  expect(dialog.getByRole('button', { name: 'Save' })).toBeDisabled();
  await user.type(input, 'Renamed Training');
  await user.click(dialog.getByRole('button', { name: 'Save' }));

  expect(await dialog.findByText('This name is already taken')).toBeInTheDocument();
  expect(invalidateExperimentList).not.toHaveBeenCalled();
  expect(MlflowService.getExperiment).not.toHaveBeenCalled();

  await user.click(dialog.getByRole('button', { name: 'Save' }));
  await waitFor(() => expect(invalidateExperimentList).toHaveBeenCalledTimes(1));
  expect(MlflowService.getExperiment).toHaveBeenCalledWith({ experiment_id: '1' });
  expect(updateExperiment).toHaveBeenLastCalledWith({ experiment_id: '1', new_name: 'Renamed Training' });
});

test('edits the row description and invalidates the experiment list', async () => {
  const user = userEvent.setup();
  const setExperimentTag = jest.spyOn(MlflowService, 'setExperimentTag').mockResolvedValue({});
  mountComponent({
    experiments: [
      { ...Fixtures.createExperiment({ experimentId: '1', name: 'Training' }), allowedActions: ['MODIFIY_PERMISSION'] },
    ],
    filterBySearch: true,
  });

  const trigger = screen.getByRole('button', { name: 'Actions for Training' });
  await user.click(trigger);
  await user.click(await screen.findByRole('menuitem', { name: 'Edit description' }));
  const dialog = within(await screen.findByRole('dialog', { name: 'Edit description' }));
  await waitFor(() => expect(dialog.getByRole('textbox', { name: 'Description' })).toHaveFocus());
  await user.keyboard('Training results');
  await user.click(dialog.getByRole('button', { name: 'Save' }));
  await waitFor(() => expect(invalidateExperimentList).toHaveBeenCalledTimes(1));
  await waitFor(() => expect(trigger).toHaveFocus());
  expect(MlflowService.getExperiment).toHaveBeenCalledWith({ experiment_id: '1' });
  expect(setExperimentTag).toHaveBeenCalledWith({
    experiment_id: '1',
    key: NOTE_CONTENT_TAG,
    value: 'Training results',
  });
});

test('returns focus to the row after canceling the delete confirmation', async () => {
  const user = userEvent.setup();
  mountComponent({
    experiments: [
      { ...Fixtures.createExperiment({ experimentId: '1', name: 'Training' }), allowedActions: ['DELETE'] },
    ],
    filterBySearch: true,
  });

  const trigger = screen.getByRole('button', { name: 'Actions for Training' });
  await user.click(trigger);
  await user.click(await screen.findByRole('menuitem', { name: 'Delete' }));
  const dialog = within(await screen.findByRole('dialog', { name: 'Delete Experiment "Training"' }));
  await user.click(dialog.getByRole('button', { name: 'Close' }));
  expect(trigger).toHaveFocus();
});
