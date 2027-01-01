import React, { useState, useCallback, useEffect, useMemo } from 'react';
import { FormProvider, useForm } from 'react-hook-form';
import { uniqueId } from 'lodash';
import { SimpleSelect, SimpleSelectOption, Tag, Typography } from '@databricks/design-system';
import { FormattedMessage, useIntl } from '@databricks/i18n';
import { useQuery, useQueryClient } from '@databricks/web-shared/query-client';
import type { ScheduledScorer } from './types';
import { useDeleteScheduledScorerMutation } from './hooks/useDeleteScheduledScorer';
import { invalidateScheduledScorersCache } from './hooks/scheduledScorersCacheUtils';
import { listRegisteredScorerVersions, updateScorerTags } from './api';
import { convertMLflowScorerToConfig, transformScorerConfig } from './utils/scorerTransformUtils';
import { syncFormWithScorer, getFormValuesFromScorer } from './scorerCardUtils';
import type { LLMScorerFormData } from './LLMScorerFormRenderer';
import type { CustomCodeScorerFormData } from './CustomCodeScorerFormRenderer';
import { DeleteScorerModalRenderer } from './DeleteScorerModalRenderer';
import ScorerCardRenderer from './ScorerCardRenderer';
import ScorerModalRenderer from './ScorerModalRenderer';
import { SCORER_FORM_MODE } from './constants';
import { useRegisterAssistantContext } from '@mlflow/mlflow/src/assistant';

interface ScorerCardContainerProps {
  scorer: ScheduledScorer;
  feedbackCount?: number;
  experimentId: string;
  /** Open the card on first render, for a link that points at this scorer. */
  initiallyExpanded?: boolean;
  readOnly?: boolean;
}

const ScorerCardContainer: React.FC<ScorerCardContainerProps> = ({
  scorer,
  feedbackCount,
  experimentId,
  initiallyExpanded = false,
  readOnly = false,
}) => {
  const [isExpanded, setIsExpanded] = useState(initiallyExpanded);
  const [activeModal, setActiveModal] = useState<'delete' | 'edit' | null>(null);
  const [selectedVersion, setSelectedVersion] = useState<number>();
  const [versionSelectId] = useState(() => uniqueId('judge-version-'));
  const intl = useIntl();
  const currentVersion = scorer.version;
  const { data: versions, isError: historyUnavailable } = useQuery({
    queryKey: ['mlflow', 'registered-scorer', experimentId, scorer.name, 'versions', currentVersion],
    queryFn: () => listRegisteredScorerVersions(experimentId, scorer.name),
    enabled: !readOnly && isExpanded && currentVersion !== undefined,
    retry: false,
  });
  const historicalVersions = useMemo(
    () =>
      currentVersion === undefined
        ? []
        : (versions?.scorers ?? [])
            .filter(({ scorer_version }) => scorer_version < currentVersion)
            .sort((a, b) => b.scorer_version - a.scorer_version),
    [currentVersion, versions],
  );
  const historicalVersion = historicalVersions.find(({ scorer_version }) => scorer_version === selectedVersion);
  const displayedScorer = useMemo(
    () => (historicalVersion ? transformScorerConfig(convertMLflowScorerToConfig(historicalVersion)) : scorer),
    [historicalVersion, scorer],
  );

  // Register scorer context when card is expanded
  useRegisterAssistantContext('selectedScorerName', isExpanded ? scorer.name : undefined);

  // Hook for deleting scorer
  const deleteScorerMutation = useDeleteScheduledScorerMutation();
  const queryClient = useQueryClient();

  // React Hook Form for display mode
  const form = useForm<LLMScorerFormData | CustomCodeScorerFormData>({
    defaultValues: getFormValuesFromScorer(displayedScorer),
  });

  const { control, reset, setValue, getValues } = form;

  // Sync form state with scorer prop changes
  useEffect(() => {
    syncFormWithScorer(displayedScorer, reset);
  }, [displayedScorer, reset]);

  const handleCardClick = useCallback(() => {
    setIsExpanded((expanded) => !expanded);
    setSelectedVersion(undefined);
  }, []);

  const handleExpandToggle = useCallback(
    (e: React.MouseEvent) => {
      e.stopPropagation();
      handleCardClick();
    },
    [handleCardClick],
  );

  const handleEditClick = useCallback((e: React.MouseEvent) => {
    e.stopPropagation();
    setActiveModal('edit');
  }, []);

  const handleCloseEditModal = useCallback(() => {
    setActiveModal(null);
  }, []);

  const handleDeleteClick = useCallback(() => {
    setActiveModal('delete');
  }, []);

  const handleDeleteConfirm = useCallback(() => {
    deleteScorerMutation.mutate(
      {
        experimentId,
        scorerNames: [scorer.name],
      },
      {
        onSuccess: () => {
          setActiveModal(null);
        },
      },
    );
  }, [deleteScorerMutation, experimentId, scorer.name]);

  const handleDeleteCancel = useCallback(() => {
    setActiveModal(null);
    deleteScorerMutation.reset();
  }, [deleteScorerMutation]);

  return (
    <FormProvider {...form}>
      <ScorerCardRenderer
        scorer={displayedScorer}
        feedbackCount={historicalVersion ? undefined : feedbackCount}
        versionControl={
          !readOnly && isExpanded && currentVersion !== undefined && historicalVersions.length > 0 ? (
            <div
              css={{ display: 'flex', alignItems: 'center', gap: 'var(--db-space-2)' }}
              onClick={(event) => event.stopPropagation()}
            >
              <SimpleSelect
                id={versionSelectId}
                componentId="mlflow.experiment-scorers.version-history"
                aria-label={intl.formatMessage({
                  defaultMessage: 'Judge version',
                  description: 'Accessible name for the judge version selector',
                })}
                value={String(displayedScorer.version)}
                onChange={({ target }) => {
                  const version = Number(target.value);
                  setSelectedVersion(version === currentVersion ? undefined : version);
                }}
              >
                <SimpleSelectOption value={String(currentVersion)}>
                  <FormattedMessage
                    defaultMessage="Version {version} (current)"
                    description="Current version option in the judge version selector"
                    values={{ version: currentVersion }}
                  />
                </SimpleSelectOption>
                {historicalVersions.map(({ scorer_version }) => (
                  <SimpleSelectOption key={scorer_version} value={String(scorer_version)}>
                    <FormattedMessage
                      defaultMessage="Version {version}"
                      description="Version display for judge"
                      values={{ version: scorer_version }}
                    />
                  </SimpleSelectOption>
                ))}
              </SimpleSelect>
              {historicalVersion && (
                <Tag componentId="mlflow.experiment-scorers.read-only-version">
                  <FormattedMessage defaultMessage="Read-only" description="Label for an older judge version" />
                </Tag>
              )}
            </div>
          ) : undefined
        }
        versionError={
          !readOnly && isExpanded && historyUnavailable ? (
            <div role="status">
              <Typography.Hint>
                <FormattedMessage
                  defaultMessage="Couldn't load version history."
                  description="Shown when the judge version list could not be loaded"
                />
              </Typography.Hint>
            </div>
          ) : undefined
        }
        isExpanded={isExpanded}
        onCardClick={handleCardClick}
        onExpandToggle={handleExpandToggle}
        onEditClick={handleEditClick}
        onDeleteClick={handleDeleteClick}
        readOnly={readOnly || Boolean(historicalVersion)}
        onUpdateTags={async (tags, deleteKeys) => {
          await updateScorerTags(experimentId, scorer.name, tags, deleteKeys);
          await Promise.all([
            invalidateScheduledScorersCache(queryClient, experimentId),
            queryClient.invalidateQueries(['mlflow', 'registered-scorer', experimentId, scorer.name]),
          ]);
        }}
        control={control}
        setValue={setValue}
        getValues={getValues}
      />
      <ScorerModalRenderer
        visible={activeModal === 'edit'}
        onClose={handleCloseEditModal}
        experimentId={experimentId}
        mode={SCORER_FORM_MODE.EDIT}
        existingScorer={scorer}
      />
      <DeleteScorerModalRenderer
        isOpen={activeModal === 'delete'}
        onClose={handleDeleteCancel}
        onConfirm={handleDeleteConfirm}
        scorer={scorer}
        isLoading={deleteScorerMutation.isLoading}
        error={deleteScorerMutation.error}
      />
    </FormProvider>
  );
};

export default ScorerCardContainer;
