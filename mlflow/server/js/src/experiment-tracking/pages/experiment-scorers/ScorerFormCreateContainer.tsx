import React, { useState } from 'react';
import { FormProvider, useForm, useWatch } from 'react-hook-form';
import { isRunningScorersEnabled } from '../../../common/utils/FeatureUtils';
import { useCreateScheduledScorerMutation } from './hooks/useCreateScheduledScorer';
import { convertFormDataToScheduledScorer, type ScorerFormData } from './utils/scorerTransformUtils';
import ScorerFormRenderer from './ScorerFormRenderer';
import { SCORER_FORM_MODE, ScorerEvaluationScope } from './constants';
import { EDITABLE_TEMPLATES, TEMPLATE_INSTRUCTIONS_MAP } from './prompts';
import { LLM_TEMPLATE } from './types';

interface ScorerFormCreateContainerProps {
  experimentId: string;
  onClose: () => void;
  onCreated?: (scorerName: string) => void;
  cancelLabel?: React.ReactNode;
  initialScorerType?: ScorerFormData['scorerType'];
  initialScope?: ScorerEvaluationScope;
  initialTemplate?: string;
  initialItemId?: string;
}

const ScorerFormCreateContainer: React.FC<ScorerFormCreateContainerProps> = ({
  experimentId,
  onClose,
  onCreated,
  cancelLabel,
  initialScorerType = 'llm',
  initialScope,
  initialTemplate = LLM_TEMPLATE.CUSTOM,
  initialItemId,
}) => {
  // Local error state for synchronous errors
  const [componentError, setComponentError] = useState<string | null>(null);

  // Check if running scorers feature is enabled
  const isRunningScorersFeatureEnabled = isRunningScorersEnabled();

  // Hook for creating scorer
  const createScorerMutation = useCreateScheduledScorerMutation();

  const form = useForm<ScorerFormData>({
    mode: 'onChange', // Enable real-time validation
    defaultValues: {
      scorerType: initialScorerType,
      name: '',
      sampleRate: 100,
      filterString: '',
      llmTemplate: initialTemplate,
      instructions: TEMPLATE_INSTRUCTIONS_MAP[initialTemplate],
      model: '',
      disableMonitoring: false,
      isInstructionsJudge: EDITABLE_TEMPLATES.has(initialTemplate),
      // Default to Boolean rather than letting the backend fall back to `str`: a bool verdict
      // runs on both chat and TypeSafe/Jev (System One) models, whereas `str` only works on
      // chat models. Users can still switch to Categorical or another output type.
      outputTypeKind: 'bool',
      evaluationScope: initialScope ?? ScorerEvaluationScope.TRACES,
    },
  });

  const {
    handleSubmit,
    control,
    reset,
    setValue,
    getValues,
    formState: { isValid },
  } = form;

  // Watch the scorer type from form data
  const scorerType = useWatch({ control, name: 'scorerType' });

  const onFormSubmit = (data: ScorerFormData) => {
    try {
      setComponentError(null);

      // Convert form data to ScheduledScorer - this could throw synchronously
      const scheduledScorer = convertFormDataToScheduledScorer(data, undefined);

      // Create new scorer
      createScorerMutation.mutate(
        {
          experimentId,
          scheduledScorer,
        },
        {
          onSuccess: () => {
            setComponentError(null);
            onCreated?.(scheduledScorer.name);
            onClose();
            reset();
          },
          onError: () => {
            // Keep form open when there's an error so user can see error message and retry
          },
        },
      );
    } catch (error: any) {
      setComponentError(error?.message || error?.displayMessage || 'Failed to create scorer');
    }
  };

  const handleCancel = () => {
    onClose();
    reset();
    setComponentError(null); // Clear local error state
    createScorerMutation.reset(); // Clear mutation error state
  };

  const isSubmitDisabled = createScorerMutation.isLoading || scorerType === 'custom-code' || !isValid;

  return (
    <div
      css={{
        ...(isRunningScorersFeatureEnabled ? { height: '100%' } : { maxHeight: '70vh' }),
        display: 'flex',
        flexDirection: 'column',
      }}
    >
      <FormProvider {...form}>
        <ScorerFormRenderer
          mode={SCORER_FORM_MODE.CREATE}
          handleSubmit={handleSubmit}
          onFormSubmit={onFormSubmit}
          control={control}
          setValue={setValue}
          getValues={getValues}
          scorerType={scorerType}
          mutation={createScorerMutation}
          componentError={componentError}
          handleCancel={handleCancel}
          cancelLabel={cancelLabel}
          isSubmitDisabled={isSubmitDisabled}
          experimentId={experimentId}
          initialSelectedItemIds={initialItemId ? [initialItemId] : undefined}
        />
      </FormProvider>
    </div>
  );
};

export default ScorerFormCreateContainer;
