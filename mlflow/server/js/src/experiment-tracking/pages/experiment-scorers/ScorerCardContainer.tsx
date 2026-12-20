import React, { useState, useCallback, useEffect } from 'react';
import { FormProvider, useForm } from 'react-hook-form';
import { useQueryClient } from '@databricks/web-shared/query-client';
import type { ScheduledScorer } from './types';
import { useDeleteScheduledScorerMutation } from './hooks/useDeleteScheduledScorer';
import { invalidateScheduledScorersCache } from './hooks/scheduledScorersCacheUtils';
import { updateScorerTags } from './api';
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

  // Register scorer context when card is expanded
  useRegisterAssistantContext('selectedScorerName', isExpanded ? scorer.name : undefined);

  // Hook for deleting scorer
  const deleteScorerMutation = useDeleteScheduledScorerMutation();
  const queryClient = useQueryClient();

  // React Hook Form for display mode
  const form = useForm<LLMScorerFormData | CustomCodeScorerFormData>({
    defaultValues: getFormValuesFromScorer(scorer),
  });

  const { control, reset, setValue, getValues } = form;

  // Sync form state with scorer prop changes
  useEffect(() => {
    syncFormWithScorer(scorer, reset);
  }, [scorer, reset]);

  const handleCardClick = useCallback(() => {
    setIsExpanded(!isExpanded);
  }, [isExpanded]);

  const handleExpandToggle = useCallback(
    (e: React.MouseEvent) => {
      e.stopPropagation();
      setIsExpanded(!isExpanded);
    },
    [isExpanded],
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
        scorer={scorer}
        feedbackCount={feedbackCount}
        isExpanded={isExpanded}
        onCardClick={handleCardClick}
        onExpandToggle={handleExpandToggle}
        onEditClick={handleEditClick}
        onDeleteClick={handleDeleteClick}
        readOnly={readOnly}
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
