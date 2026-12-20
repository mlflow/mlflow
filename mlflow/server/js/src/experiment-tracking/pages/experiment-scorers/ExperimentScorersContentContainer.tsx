import React, { useEffect, useState } from 'react';
import {
  Alert,
  ParagraphSkeleton,
  PlusIcon,
  CodeIcon,
  Spacer,
  SplitButton,
  DropdownMenu,
  Checkbox,
  Input,
  LegacySelect,
  SearchIcon,
  Typography,
} from '@databricks/design-system';
import { FormattedMessage, useIntl } from '@databricks/i18n';
import ScorerCardContainer from './ScorerCardContainer';
import ScorerModalRenderer from './ScorerModalRenderer';
import ScorerEmptyStateRenderer from './ScorerEmptyStateRenderer';
import { getBulkScorers, ScorerBulkActions, type ScorerBulkAction } from './ScorerBulkActions';
import { deleteScheduledScorers, updateOnlineScoringConfig } from './api';
import { useGetScheduledScorers } from './hooks/useGetScheduledScorers';
import { useSelectedScorer } from './hooks/useSelectedScorer';
import { LinkedScorerVersion } from './LinkedScorerVersion';
import { SCORER_FORM_MODE } from './constants';
import { matchesScorerFilters, scorerTagOptions } from './utils/scorerFilters';
import type { ScorerFormData } from './utils/scorerTransformUtils';
import {
  AggregationType,
  AssessmentDimensionKey,
  AssessmentFilterKey,
  AssessmentMetricKey,
  AssessmentTypeValue,
  createAssessmentFilter,
  MetricViewType,
} from '@databricks/web-shared/model-trace-explorer';
import { useTraceMetricsQuery } from '../experiment-overview/hooks/useTraceMetricsQuery';

const DAY_MS = 24 * 60 * 60 * 1000;
const MAX_ASSESSMENT_NAMES = 1000;

interface ExperimentScorersContentContainerProps {
  experimentId: string;
}

const ExperimentScorersContentContainer: React.FC<ExperimentScorersContentContainerProps> = ({ experimentId }) => {
  const intl = useIntl();
  const [isModalVisible, setIsModalVisible] = useState(false);
  const [nameFilter, setNameFilter] = useState('');
  const [tagFilter, setTagFilter] = useState<string[]>([]);
  const [initialScorerType, setInitialScorerType] = useState<ScorerFormData['scorerType']>('llm');
  const [selectedNames, setSelectedNames] = useState<string[]>([]);
  const [failedNames, setFailedNames] = useState<string[]>([]);
  const [isBulkPending, setIsBulkPending] = useState(false);
  const scheduledScorersResult = useGetScheduledScorers(experimentId);
  const selection = useSelectedScorer();
  const scorers = scheduledScorersResult.data?.scheduledScorers || [];
  const [endTimeMs] = useState(() => Date.now());
  const feedbackMetrics = useTraceMetricsQuery({
    experimentIds: [experimentId],
    viewType: MetricViewType.ASSESSMENTS,
    metricName: AssessmentMetricKey.ASSESSMENT_COUNT,
    aggregations: [{ aggregation_type: AggregationType.COUNT }],
    dimensions: [AssessmentDimensionKey.ASSESSMENT_NAME],
    filters: [createAssessmentFilter(AssessmentFilterKey.TYPE, AssessmentTypeValue.FEEDBACK)],
    startTimeMs: endTimeMs - DAY_MS,
    endTimeMs,
    enabled: Boolean(experimentId) && scorers.length > 0,
  });
  const points = (feedbackMetrics.isSuccess ? feedbackMetrics.data?.data_points : undefined) ?? [];
  const feedbackCounts = new Map(
    points.map(({ dimensions, values }) => [
      dimensions[AssessmentDimensionKey.ASSESSMENT_NAME],
      values[AggregationType.COUNT],
    ]),
  );
  // shortcut: if the results reach the server limit, an absent name has an unknown count.
  const countsComplete =
    feedbackMetrics.isSuccess && !feedbackMetrics.data?.next_page_token && points.length < MAX_ASSESSMENT_NAMES;
  const selectedScorer = scorers.find((scorer) => scorer.name === selection?.name);
  const linkedVersion =
    selection?.version !== undefined && selectedScorer?.version !== selection.version ? (
      <LinkedScorerVersion experimentId={experimentId} name={selection.name} version={selection.version} />
    ) : null;
  const isLoading = scheduledScorersResult.isLoading;
  const isError = scheduledScorersResult.isError;
  const error = scheduledScorersResult.error;
  const visibleScorers = scorers.filter((scorer) => matchesScorerFilters(scorer, nameFilter, tagFilter));
  const selectedScorers = visibleScorers.filter((scorer) => selectedNames.includes(scorer.name));

  useEffect(() => {
    const availableScorers = scheduledScorersResult.data?.scheduledScorers;
    if (availableScorers) {
      setSelectedNames((names) => {
        const availableNames = new Set(availableScorers.map(({ name }) => name));
        const remaining = names.filter((name) => availableNames.has(name));
        return remaining.length === names.length ? names : remaining;
      });
    }
  }, [scheduledScorersResult.data]);

  const changeSelection = (names: string[]) => {
    setSelectedNames(names);
    setFailedNames([]);
  };

  const runBulkAction = async (action: ScorerBulkAction) => {
    setIsBulkPending(true);
    setFailedNames([]);
    try {
      let targets = getBulkScorers(selectedScorers, action);
      if (action !== 'delete') {
        const latest = await scheduledScorersResult.refetch();
        if (latest.isError || !latest.data || latest.data.onlineConfigsUnavailable) {
          setFailedNames(targets.map(({ name }) => name));
          return;
        }
        const names = new Set(targets.map(({ name }) => name));
        targets = getBulkScorers(
          latest.data.scheduledScorers.filter(({ name }) => names.has(name)),
          action,
        );
      }
      const results = await Promise.allSettled(
        targets.map((scorer) =>
          action === 'delete'
            ? deleteScheduledScorers(experimentId, [scorer.name])
            : updateOnlineScoringConfig(experimentId, scorer.name, action === 'start' ? 1 : 0, scorer.filterString),
        ),
      );
      const succeeded = new Set(
        targets.filter((_, index) => results[index].status === 'fulfilled').map(({ name }) => name),
      );
      setFailedNames(targets.filter((_, index) => results[index].status === 'rejected').map(({ name }) => name));
      setSelectedNames((names) => names.filter((name) => !succeeded.has(name)));
      await scheduledScorersResult.refetch();
    } finally {
      setIsBulkPending(false);
    }
  };

  const handleNewLLMScorerClick = () => {
    setInitialScorerType('llm');
    setIsModalVisible(true);
  };

  const handleNewCustomCodeScorerClick = () => {
    setInitialScorerType('custom-code');
    setIsModalVisible(true);
  };

  // If no scorers exist and we're not currently showing the modal, show empty state
  const shouldShowEmptyState = scorers.length === 0 && !isModalVisible && !isLoading;

  const closeModal = () => {
    setIsModalVisible(false);
  };

  // Handle error state - throw error to be caught by PanelBoundary
  if (isError && error) {
    throw error;
  }

  // Handle loading state
  if (isLoading) {
    return (
      <div
        css={{
          display: 'flex',
          flexDirection: 'column',
          width: '100%',
          gap: 'var(--db-space-2)',
          padding: 'var(--db-space-6)',
        }}
      >
        {[...Array(3).keys()].map((i) => (
          <ParagraphSkeleton
            label={intl.formatMessage({
              defaultMessage: 'Loading judges...',
              description: 'Loading message while fetching experiment judges',
            })}
            key={i}
            seed={`scorer-${i}`}
          />
        ))}
      </div>
    );
  }

  // A link can name a judge registered in another experiment, which this page doesn't list.
  const selectedScorerNotFoundAlert =
    selection && !linkedVersion && !selectedScorer ? (
      <Alert
        componentId="mlflow.experiment-scorers.selected-scorer-not-found"
        type="info"
        closable={false}
        css={{ marginBottom: 'var(--db-space-2)' }}
        message={
          <FormattedMessage
            defaultMessage="The judge “{name}” isn't registered in this experiment."
            description="Shown on the judges page when a link names a judge that this experiment doesn't have"
            values={{ name: selection.name }}
          />
        }
      />
    ) : null;

  // Show empty state when there are no scorers
  if (shouldShowEmptyState) {
    return linkedVersion || selectedScorerNotFoundAlert ? (
      <div css={{ display: 'flex', flexDirection: 'column', height: '100%', padding: 'var(--db-space-2)' }}>
        {linkedVersion ?? selectedScorerNotFoundAlert}
        <ScorerEmptyStateRenderer
          onAddLLMScorerClick={handleNewLLMScorerClick}
          onAddCustomCodeScorerClick={handleNewCustomCodeScorerClick}
        />
      </div>
    ) : (
      <ScorerEmptyStateRenderer
        onAddLLMScorerClick={handleNewLLMScorerClick}
        onAddCustomCodeScorerClick={handleNewCustomCodeScorerClick}
      />
    );
  }

  const tagOptions = [
    ...new Map(scorers.flatMap(({ tags }) => scorerTagOptions(tags)).map((option) => [option.value, option])).values(),
  ].sort((a, b) => a.label.localeCompare(b.label));
  const searchLabel = intl.formatMessage({
    defaultMessage: 'Search by judge name',
    description: 'Accessible label and placeholder for the judge name filter',
  });
  const tagsLabel = intl.formatMessage({
    defaultMessage: 'Filter by tags',
    description: 'Accessible label and placeholder for the judge tag filter',
  });

  return (
    <div
      css={{
        display: 'flex',
        flexDirection: 'column',
        height: '100%',
        overflow: 'auto',
      }}
    >
      {/* Header with New judge split button */}
      <div
        css={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: 'var(--db-space-2)',
          padding: 'var(--db-space-2)',
        }}
      >
        {scorers.length > 0 && (
          <div css={{ display: 'flex', flexWrap: 'wrap', gap: 'var(--db-space-2)' }}>
            <Input
              componentId="mlflow.experiment-scorers.name-filter"
              prefix={<SearchIcon />}
              aria-label={searchLabel}
              placeholder={searchLabel}
              value={nameFilter}
              onChange={(event) => setNameFilter(event.target.value)}
            />
            {(tagOptions.length > 0 || tagFilter.length > 0) && (
              <LegacySelect<string[]>
                mode="multiple"
                allowClear
                aria-label={tagsLabel}
                placeholder={tagsLabel}
                value={tagFilter}
                onChange={setTagFilter}
                css={{ minWidth: 190, maxWidth: 480 }}
                dangerouslySetAntdProps={{ showSearch: true }}
                optionFilterProp="label"
                options={tagOptions}
              />
            )}
          </div>
        )}
        {visibleScorers.length > 0 && (
          <ScorerBulkActions
            allSelected={selectedScorers.length === visibleScorers.length}
            selected={selectedScorers}
            onSelectAll={(checked) => changeSelection(checked ? visibleScorers.map(({ name }) => name) : [])}
            isPending={isBulkPending}
            monitoringUnavailable={scheduledScorersResult.data?.onlineConfigsUnavailable}
            onAction={runBulkAction}
          />
        )}
        <SplitButton
          css={{ marginLeft: 'auto' }}
          type="primary"
          icon={<PlusIcon />}
          componentId="mlflow.experiment-scorers.new-scorer-button"
          onClick={handleNewLLMScorerClick}
          menu={
            <DropdownMenu.Content>
              <DropdownMenu.Item
                componentId="mlflow.experiment-scorers.new-custom-code-scorer-menu-item"
                onClick={handleNewCustomCodeScorerClick}
                css={{ display: 'flex', alignItems: 'center', gap: 'var(--db-space-1)' }}
              >
                <CodeIcon />
                <FormattedMessage
                  defaultMessage="Custom code judge"
                  description="Menu item text to create a new custom code judge"
                />
              </DropdownMenu.Item>
            </DropdownMenu.Content>
          }
        >
          <FormattedMessage defaultMessage="New LLM judge" description="Button text to create a new LLM judge" />
        </SplitButton>
      </div>
      <Spacer size="sm" />
      {linkedVersion ?? selectedScorerNotFoundAlert}
      {failedNames.length > 0 && (
        <Alert
          componentId="mlflow.experiment-scorers.bulk.action-error"
          type="error"
          closable={false}
          message={
            <FormattedMessage
              defaultMessage="Could not update these judges: {names}."
              description="Error showing which judges failed in a bulk operation"
              values={{ names: failedNames.join(', ') }}
            />
          }
        />
      )}
      {/* Content area */}
      <div
        css={{
          display: 'flex',
          flexDirection: 'column',
        }}
      >
        <div
          css={{
            display: 'flex',
            flexDirection: 'column',
            gap: 'var(--db-space-2)',
            width: '100%',
          }}
        >
          {visibleScorers.length === 0 && scorers.length > 0 && (
            <Typography.Text color="secondary" css={{ padding: 'var(--db-space-2)' }}>
              <FormattedMessage
                defaultMessage="No judges match your filters."
                description="Shown when the judge search and tag filters match no judges"
              />
            </Typography.Text>
          )}
          {visibleScorers.map((scorer) => (
            <div key={scorer.name} css={{ display: 'flex', alignItems: 'flex-start', gap: 'var(--db-space-2)' }}>
              <div css={{ paddingTop: 'var(--db-space-4)', paddingLeft: 'var(--db-space-2)' }}>
                <Checkbox
                  componentId="mlflow.experiment-scorers.bulk.select-judge"
                  aria-label={intl.formatMessage(
                    {
                      defaultMessage: 'Select judge {name}',
                      description: 'Checkbox to select a judge for bulk actions',
                    },
                    { name: scorer.name },
                  )}
                  isChecked={selectedNames.includes(scorer.name)}
                  isDisabled={isBulkPending}
                  onChange={(checked) =>
                    changeSelection(
                      checked ? [...selectedNames, scorer.name] : selectedNames.filter((name) => name !== scorer.name),
                    )
                  }
                />
              </div>
              <div css={{ flex: 1, minWidth: 0 }}>
                <ScorerCardContainer
                  scorer={scorer}
                  feedbackCount={feedbackCounts.get(scorer.name) ?? (countsComplete ? 0 : undefined)}
                  experimentId={experimentId}
                  {...(!linkedVersion && scorer === selectedScorer ? { initiallyExpanded: true } : {})}
                />
              </div>
            </div>
          ))}
        </div>
      </div>
      {/* New Scorer Modal */}
      <ScorerModalRenderer
        visible={isModalVisible}
        onClose={closeModal}
        experimentId={experimentId}
        mode={SCORER_FORM_MODE.CREATE}
        initialScorerType={initialScorerType}
      />
    </div>
  );
};

export default ExperimentScorersContentContainer;
