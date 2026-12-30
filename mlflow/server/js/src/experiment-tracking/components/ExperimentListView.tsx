import React, { useCallback, useState } from 'react';
import { Interpolation, Theme } from '@emotion/react';
import { useDispatch } from 'react-redux';
import { useApolloClient } from '../../common/utils/graphQLHooks';
import type { ThunkDispatch } from '../../redux-types';
import { getExperimentApi } from '../actions';
import {
  BeakerIcon,
  Button,
  TableFilterLayout,
  TableFilterInput,
  Spacer,
  Header,
  Alert,
  useDesignSystemTheme,
  Popover,
  FilterIcon,
  ChevronDownIcon,
} from '@databricks/design-system';
import 'react-virtualized/styles.css';
import Routes from '../routes';
import { CreateExperimentModal } from './modals/CreateExperimentModal';
import { useExperimentListQuery, useInvalidateExperimentList } from './experiment-page/hooks/useExperimentListQuery';
import type { RowSelectionState } from '@tanstack/react-table';
import { FormattedMessage, useIntl } from 'react-intl';
import { ScrollablePageWrapper } from '../../common/components/ScrollablePageWrapper';
import { ExperimentListTable } from './ExperimentListTable';
import { ExperimentListEditDialog, ExperimentListRowActions } from './ExperimentListRowActions';
import type { ExperimentRowAction } from './ExperimentListRowActions';
import type { ExperimentEntity } from '../types';
import { DeleteExperimentModal } from './modals/DeleteExperimentModal';
import { useNavigate } from '../../common/utils/RoutingUtils';
import { BulkDeleteExperimentModal } from './modals/BulkDeleteExperimentModal';
import { ErrorWrapper } from '../../common/utils/ErrorWrapper';
import { useUpdateExperimentTags } from './experiment-page/hooks/useUpdateExperimentTags';
import { useSearchFilter } from './experiment-page/hooks/useSearchFilter';
import { TagFilter, useTagsFilter } from './experiment-page/hooks/useTagsFilter';
import { ExperimentListViewTagsFilter } from './experiment-page/components/ExperimentListViewTagsFilter';
import { shouldEnableWorkspaces } from '../../common/utils/FeatureUtils';
import { extractWorkspaceFromSearchParams } from '../../workspaces/utils/WorkspaceUtils';
import { useSearchParams } from '../../common/utils/RoutingUtils';

export const ExperimentListView = () => {
  const [searchParams] = useSearchParams();
  const workspacesEnabled = shouldEnableWorkspaces();
  const workspaceFromUrl = extractWorkspaceFromSearchParams(searchParams);

  const [searchFilter, setSearchFilter] = useSearchFilter();
  const { tagsFilter, setTagsFilter, isTagsFilterOpen, setIsTagsFilterOpen } = useTagsFilter();

  const {
    data: experiments,
    isLoading,
    error,
    hasNextPage,
    hasPreviousPage,
    onNextPage,
    onPreviousPage,
    pageSizeSelect,
    sorting,
    setSorting,
  } = useExperimentListQuery({ searchFilter, tagsFilter });
  const invalidateExperimentList = useInvalidateExperimentList();
  const dispatch = useDispatch<ThunkDispatch>();
  const apolloClient = useApolloClient();

  const { EditTagsModal, showEditExperimentTagsModal } = useUpdateExperimentTags({
    onSuccess: invalidateExperimentList,
  });

  const [rowSelection, setRowSelection] = useState<RowSelectionState>({});
  const [rowAction, setRowAction] = useState<{
    experiment: ExperimentEntity;
    action: ExperimentRowAction;
    trigger: HTMLButtonElement | null;
  }>();
  const [searchInput, setSearchInput] = useState('');
  const [showCreateExperimentModal, setShowCreateExperimentModal] = useState(false);
  const [showBulkDeleteExperimentModal, setShowBulkDeleteExperimentModal] = useState(false);

  const renderActions = useCallback(
    (experiment: ExperimentEntity) => (
      <ExperimentListRowActions
        experiment={experiment}
        onAction={(action, trigger) => setRowAction({ experiment, action, trigger })}
      />
    ),
    [],
  );

  const closeRowAction = () => {
    rowAction?.trigger?.focus();
    setRowAction(undefined);
  };

  const handleSearchInputChange: React.ChangeEventHandler<HTMLInputElement> = (event) => {
    setSearchInput(event.target.value);
  };

  const handleSearchSubmit = () => {
    setSearchFilter(searchInput);
  };

  const handleSearchClear = () => {
    setSearchFilter('');
  };

  const handleCreateExperiment = () => {
    setShowCreateExperimentModal(true);
  };

  const handleCloseCreateExperimentModal = () => {
    setShowCreateExperimentModal(false);
  };

  const { theme } = useDesignSystemTheme();
  const navigate = useNavigate();
  const intl = useIntl();

  const checkedKeys = Object.entries(rowSelection)
    .filter(([_, value]) => value)
    .map(([key, _]) => key);
  // Row selection survives search and pagination, so only checked experiments in the current list can be deleted
  const checkedExperiments = (experiments ?? []).filter(({ experimentId }) => checkedKeys.includes(experimentId));

  const isEmptyState = !isLoading && !error && !experiments?.length && !searchFilter && !tagsFilter.length;
  // creation is disabled if workspaces are enabled and a workspace is not selected
  const showCreationButtons = !isEmptyState && (!workspacesEnabled || workspaceFromUrl !== null);

  const pushExperimentRoute = () => {
    const route = Routes.getCompareExperimentsPageRoute(checkedKeys);
    navigate(route);
  };

  return (
    <ScrollablePageWrapper css={{ overflow: 'hidden', display: 'flex', flexDirection: 'column' }}>
      <Spacer shrinks={false} />
      <Header
        title={
          <span css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.sm }}>
            <span
              css={{
                display: 'flex',
                borderRadius: theme.borders.borderRadiusSm,
                backgroundColor: theme.colors.backgroundSecondary,
                padding: theme.spacing.sm,
              }}
            >
              <BeakerIcon />
            </span>
            <FormattedMessage defaultMessage="Experiments" description="Header title for the experiments page" />
          </span>
        }
        buttons={
          showCreationButtons ? (
            <>
              <Button
                componentId="mlflow.experiment_list_view.new_experiment_button"
                type="primary"
                onClick={handleCreateExperiment}
                data-testid="create-experiment-button"
              >
                <FormattedMessage
                  defaultMessage="Create"
                  description="Label for the create experiment action on the experiments list page"
                />
              </Button>
              <Button
                componentId="mlflow.experiment_list_view.compare_experiments_button"
                onClick={pushExperimentRoute}
                data-testid="compare-experiment-button"
                disabled={checkedKeys.length < 2}
              >
                <FormattedMessage
                  defaultMessage="Compare"
                  description="Label for the compare experiments action on the experiments list page"
                />
              </Button>
              <Button
                componentId="mlflow.experiment_list_view.bulk_delete_button"
                onClick={() => setShowBulkDeleteExperimentModal(true)}
                data-testid="delete-experiments-button"
                disabled={checkedExperiments.length < 1}
                danger
              >
                <FormattedMessage
                  defaultMessage="Delete"
                  description="Label for the delete experiments action on the experiments list page"
                />
              </Button>
            </>
          ) : undefined
        }
      />
      <Spacer shrinks={false} />
      {error && (
        <Alert
          css={{ marginBlockEnd: theme.spacing.sm }}
          type="error"
          message={
            error instanceof ErrorWrapper
              ? error.getMessageField()
              : error.message || (
                  <FormattedMessage
                    defaultMessage="A network error occurred."
                    description="Error message for generic network error"
                  />
                )
          }
          componentId="mlflow.experiment_list_view.error"
          closable={false}
        />
      )}
      <div css={{ flex: 1, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
        <TableFilterLayout>
          <TableFilterInput
            data-testid="search-experiment-input"
            placeholder={intl.formatMessage({
              defaultMessage: 'Search experiments',
              description: 'Placeholder text inside experiments search bar',
            })}
            componentId="mlflow.experiment_list_view.search"
            defaultValue={searchFilter}
            onChange={handleSearchInputChange}
            onSubmit={handleSearchSubmit}
            onClear={handleSearchClear}
            showSearchButton
          />
          <Popover.Root
            componentId="mlflow.experiment_list_view.tag_filter"
            open={isTagsFilterOpen}
            onOpenChange={setIsTagsFilterOpen}
          >
            <Popover.Trigger asChild>
              <Button
                componentId="mlflow.experiment_list_view.tag_filter.trigger"
                endIcon={<ChevronDownIcon />}
                type={tagsFilter.length > 0 ? 'primary' : undefined}
              >
                <FormattedMessage
                  defaultMessage="Tag{count, plural, =0 {} other { · #}}"
                  description="Button to open the tags filter popover in the experiments page. Shows an interpunct (·) followed by the count of active tag filters when any are applied."
                  values={{ count: tagsFilter.length }}
                />
              </Button>
            </Popover.Trigger>
            <Popover.Content>
              <ExperimentListViewTagsFilter tagsFilter={tagsFilter} setTagsFilter={setTagsFilter} />
            </Popover.Content>
          </Popover.Root>
        </TableFilterLayout>
        <ExperimentListTable
          experiments={experiments}
          isLoading={isLoading}
          isFiltered={Boolean(searchFilter) || tagsFilter.length > 0}
          rowSelection={rowSelection}
          setRowSelection={setRowSelection}
          cursorPaginationProps={{
            hasNextPage,
            hasPreviousPage,
            onNextPage,
            onPreviousPage,
            pageSizeSelect,
          }}
          sortingProps={{ sorting, setSorting }}
          onEditTags={showEditExperimentTagsModal}
          onCreateExperiment={handleCreateExperiment}
          renderActions={renderActions}
        />
      </div>
      <CreateExperimentModal
        isOpen={showCreateExperimentModal}
        onClose={handleCloseCreateExperimentModal}
        onExperimentCreated={invalidateExperimentList}
      />
      <BulkDeleteExperimentModal
        experiments={checkedExperiments}
        isOpen={showBulkDeleteExperimentModal}
        onClose={() => setShowBulkDeleteExperimentModal(false)}
        onExperimentsDeleted={() => {
          invalidateExperimentList();
          setRowSelection({});
        }}
      />
      {rowAction?.action === 'delete' ? (
        <DeleteExperimentModal
          experimentId={rowAction.experiment.experimentId}
          experimentName={rowAction.experiment.name}
          isOpen
          onClose={closeRowAction}
          onExperimentDeleted={() => {
            setRowSelection((selection) => {
              const updatedSelection = { ...selection };
              delete updatedSelection[rowAction.experiment.experimentId];
              return updatedSelection;
            });
            invalidateExperimentList();
          }}
        />
      ) : (
        rowAction && (
          <ExperimentListEditDialog
            experiment={rowAction.experiment}
            action={rowAction.action}
            onClose={closeRowAction}
            onSaved={async () => {
              const { experimentId } = rowAction.experiment;
              apolloClient.cache.evict({
                id: 'ROOT_QUERY',
                fieldName: 'mlflowGetExperiment',
                args: { input: { experimentId } },
              });
              await dispatch(getExperimentApi(experimentId)).catch(() => undefined);
              invalidateExperimentList();
            }}
          />
        )
      )}
      {EditTagsModal}
    </ScrollablePageWrapper>
  );
};

export default ExperimentListView;
