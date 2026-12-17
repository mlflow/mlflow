import React, { useState, useMemo, useCallback, useEffect } from 'react';
import { useSqlWarehouseContextSafe } from '../experiment-page-tabs/SqlWarehouseContext';
import { createTraceLocationForExperiment } from '@databricks/web-shared/genai-traces-table';
import type { Control } from 'react-hook-form';
import { useWatch, useFormState } from 'react-hook-form';
import { FormattedMessage, useIntl } from '@databricks/i18n';
import { type ScorerFormData } from './utils/scorerTransformUtils';
import { useEvaluateTraces } from './useEvaluateTraces';
import SampleScorerOutputPanelRenderer from './SampleScorerOutputPanelRenderer';
import { convertEvaluationResultToAssessment } from './llmScorerUtils';
import { extractTemplateVariables } from '../../utils/evaluationUtils';
import { ASSESSMENT_NAME_TEMPLATE_MAPPING, MAX_DRY_RUN_TRACE_COUNT, ScorerEvaluationScope } from './constants';
import { ScorerPreviewRunModeSelector, type ScorerPreviewRunMode } from './ScorerPreviewRunModeSelector';

import { LLM_TEMPLATE, isGuidelinesTemplate } from './types';
import { coerceToEnum } from '../../../shared/web-shared/utils';
import { useGetSerializedScorerFromForm } from './useGetSerializedScorerFromForm';
import type { JudgeEvaluationResult } from './useEvaluateTraces.common';
import {
  isEvaluatingSessionsInScorersEnabled,
  isRunningAgenticJudgesEnabled,
  isRunningAllScorerTemplatesEnabled,
  isScorerModelSelectionEnabled,
  shouldSupportRunningDatabricksProviderJudgesFromUI,
} from '../../../common/utils/FeatureUtils';
import { getModelProvider, ModelProvider } from '../../../gateway/utils/gatewayUtils';

interface SampleScorerOutputPanelContainerProps {
  control: Control<ScorerFormData>;
  experimentId: string;
  onScorerFinished?: () => void;
  isSessionLevelScorer?: boolean;
  selectedItemIds: string[];
  onSelectedItemIdsChange: (itemIds: string[]) => void;
  // The saved scorer being edited, which a dry run runs. Unset while creating a scorer.
  savedScorer?: { name: string; version?: number };
  // Whether the form has edits that aren't saved, which a dry run wouldn't test
  hasUnsavedChanges?: boolean;
}

const SampleScorerOutputPanelContainer: React.FC<SampleScorerOutputPanelContainerProps> = ({
  control,
  experimentId,
  onScorerFinished,
  isSessionLevelScorer,
  selectedItemIds,
  onSelectedItemIdsChange,
  savedScorer,
  hasUnsavedChanges,
}) => {
  const intl = useIntl();
  const {
    warehouseId: selectedWarehouseId,
    setWarehouseId: setSelectedWarehouseId,
    traceSearchLocations = [createTraceLocationForExperiment(experimentId)],
    hasV4Location,
  } = useSqlWarehouseContextSafe() ?? {};
  const showWarehouseSelector = hasV4Location;
  const judgeInstructions = useWatch({ control, name: 'instructions' });
  const scorerName = useWatch({ control, name: 'name' });
  const llmTemplate = useWatch({ control, name: 'llmTemplate' });
  const guidelines = useWatch({ control, name: 'guidelines' });
  const modelValue = useWatch({ control, name: 'model' });
  const { errors } = useFormState({ control });
  const isInstructionsJudge = useWatch({ control, name: 'isInstructionsJudge' });
  const evaluationScopeFormValue = useWatch({ control, name: 'evaluationScope' });
  const evaluationScope = coerceToEnum(ScorerEvaluationScope, evaluationScopeFormValue, ScorerEvaluationScope.TRACES);
  const scorerType = useWatch({ control, name: 'scorerType' });
  // Custom code scorers have no quick test here, so they can only be dry run.
  const isCustomCode = scorerType === 'custom-code';
  const [runMode, setRunMode] = useState<ScorerPreviewRunMode>('quick');

  const getSerializedScorerFromForm = useGetSerializedScorerFromForm();

  const [evaluateTraces, { latestEvaluation: data, isLoading, error, reset }] = useEvaluateTraces({
    onScorerFinished,
  });

  // Carousel state for navigating through traces
  const [currentTraceIndex, setCurrentTraceIndex] = useState(0);

  // Reset results when switching modes or templates
  useEffect(() => {
    reset();
    setCurrentTraceIndex(0);
  }, [llmTemplate, reset]);

  const dryRunUnavailableReason = useMemo(() => {
    if (savedScorer?.version === undefined) {
      return intl.formatMessage({
        defaultMessage: 'Save the scorer first. A dry run runs the saved version.',
        description: 'Why a scorer that is not saved yet cannot be dry run',
      });
    }
    if (isSessionLevelScorer) {
      return intl.formatMessage({
        defaultMessage: "Dry runs don't support session-level scorers yet",
        description: 'Why a session-level scorer cannot be dry run',
      });
    }
    return undefined;
  }, [savedScorer, isSessionLevelScorer, intl]);
  const isDryRun = !dryRunUnavailableReason && (isCustomCode || runMode === 'dryRun');

  const handleRunModeChange = useCallback(
    (mode: ScorerPreviewRunMode) => {
      setRunMode(mode);
      reset();
      setCurrentTraceIndex(0);
    },
    [reset],
  );

  // Handle the "Run scorer" button click
  const handleRunScorer = useCallback(async () => {
    if (isDryRun && savedScorer?.version !== undefined) {
      setCurrentTraceIndex(0);
      try {
        await evaluateTraces({
          itemIds: selectedItemIds,
          locations: traceSearchLocations,
          judgeInstructions: '',
          experimentId,
          // The server runs the stored scorer, so the form's edits aren't sent.
          serializedScorer: JSON.stringify({ name: savedScorer.name }),
          evaluationScope,
          dryRunScorer: { name: savedScorer.name, version: savedScorer.version },
        });
      } catch (error) {
        // Error is already handled by the hook's error state
      }
      return;
    }
    // Validate inputs based on mode
    if (isInstructionsJudge ? !judgeInstructions : !llmTemplate) {
      return;
    }

    const serializedScorer = getSerializedScorerFromForm();

    // Reset to first trace when running scorer
    setCurrentTraceIndex(0);

    try {
      // Prepare evaluation parameters based on mode
      const evaluationParams = isInstructionsJudge
        ? {
            itemIds: selectedItemIds,
            locations: traceSearchLocations,
            judgeInstructions: judgeInstructions || '',
            experimentId,
            serializedScorer,
            evaluationScope,
          }
        : {
            itemIds: selectedItemIds,
            locations: traceSearchLocations,
            requestedAssessments: [
              {
                assessment_name:
                  ASSESSMENT_NAME_TEMPLATE_MAPPING[llmTemplate as keyof typeof ASSESSMENT_NAME_TEMPLATE_MAPPING],
              },
            ],
            experimentId,
            guidelines: guidelines ? [guidelines] : undefined,
            serializedScorer,
            evaluationScope,
          };

      await evaluateTraces(evaluationParams);
    } catch (error) {
      // Error is already handled by the hook's error state
    }
    // prettier-ignore
  }, [
    isDryRun,
    savedScorer,
    isInstructionsJudge,
    judgeInstructions,
    llmTemplate,
    guidelines,
    selectedItemIds,
    evaluationScope,
    evaluateTraces,
    experimentId,
    getSerializedScorerFromForm,
    traceSearchLocations,
  ]);

  // Navigation handlers
  const handlePrevious = () => {
    setCurrentTraceIndex((prev) => Math.max(0, prev - 1));
  };

  const handleNext = () => {
    if (data) {
      setCurrentTraceIndex((prev) => Math.min(data.length - 1, prev + 1));
    }
  };

  // Get current evaluation result from data
  const currentEvalResult = data?.[currentTraceIndex];

  // Convert judge evaluation result to assessments for display
  const assessments = useMemo(() => {
    if (!currentEvalResult || (!llmTemplate && !isCustomCode)) {
      return undefined;
    }

    const baseName = scorerName || llmTemplate;

    // Custom judges or built-in judges with no results: single assessment
    if (isInstructionsJudge || currentEvalResult.results.length === 0) {
      const assessment = convertEvaluationResultToAssessment(currentEvalResult, baseName);
      return [assessment];
    }

    // Built-in judges with results: map over each result
    return currentEvalResult.results.map((result, index) => {
      return convertEvaluationResultToAssessment(
        {
          ...currentEvalResult,
          results: [result],
        } as JudgeEvaluationResult,
        baseName,
        index,
      );
    });
  }, [currentEvalResult, isInstructionsJudge, isCustomCode, llmTemplate, scorerName]);

  // Check if instructions contain {{trace}} variable (only supported when agentic judges are enabled)
  const isTraceVariableBlocked = useMemo(() => {
    if (isRunningAgenticJudgesEnabled()) return false;
    if (!isInstructionsJudge || !judgeInstructions) return false;
    const templateVariables = extractTemplateVariables(judgeInstructions);
    return templateVariables.includes('trace');
  }, [isInstructionsJudge, judgeInstructions]);

  // Check if the selected template is unsupported for running on sample traces.
  // Only applies when not all templates are supported (DB). Templates must either
  // be an instructions judge or have a chat-assessments mapping.
  const isUnsupportedTemplate = useMemo(() => {
    if (isRunningAllScorerTemplatesEnabled()) return false;
    if (isInstructionsJudge) return false;
    return !ASSESSMENT_NAME_TEMPLATE_MAPPING[llmTemplate as keyof typeof ASSESSMENT_NAME_TEMPLATE_MAPPING];
  }, [isInstructionsJudge, llmTemplate]);

  // Determine if run scorer button should be disabled
  const hasInstructionsError = Boolean((errors as any).instructions?.message);
  const isRetrievalRelevance = llmTemplate === LLM_TEMPLATE.RETRIEVAL_RELEVANCE;
  const hasEmptyGuidelines = isGuidelinesTemplate(llmTemplate) && (!guidelines || !guidelines.trim());

  // Determine tooltip message based on why the button is disabled
  const runScorerDisabledReason = useMemo(() => {
    if (isCustomCode && dryRunUnavailableReason) {
      return dryRunUnavailableReason;
    }
    if (isDryRun) {
      if (hasUnsavedChanges) {
        return intl.formatMessage({
          defaultMessage: 'Save your changes first. A dry run runs the saved version.',
          description: 'Tooltip on the run button when a scorer has unsaved changes and so cannot be dry run',
        });
      }
      if (selectedItemIds.length > MAX_DRY_RUN_TRACE_COUNT) {
        return intl.formatMessage(
          {
            defaultMessage: 'A dry run runs on at most {max} traces. Choose {max} or fewer.',
            description: 'Tooltip on the run button when more traces are chosen than a dry run scores',
          },
          { max: MAX_DRY_RUN_TRACE_COUNT },
        );
      }
      if (selectedItemIds.length === 0) {
        return intl.formatMessage({
          defaultMessage: 'Please select traces to run the judge',
          description: 'Tooltip message when no traces are selected',
        });
      }
      return undefined;
    }

    // Highest precedence: template/scope not supported at all
    if (isUnsupportedTemplate) {
      return intl.formatMessage({
        defaultMessage: 'This judge template is not yet supported for sample judge output',
        description: 'Tooltip message when selected template is not supported for running on sample traces',
      });
    }

    if (!isEvaluatingSessionsInScorersEnabled() && isSessionLevelScorer) {
      return intl.formatMessage({
        defaultMessage: 'Running session level scorers is not yet supported',
        description: 'Tooltip message when scorer is session-level',
      });
    }

    // Model checks
    if (isScorerModelSelectionEnabled() && !modelValue) {
      return intl.formatMessage({
        defaultMessage: 'Please select a model to run the judge',
        description: 'Tooltip message when model is not selected',
      });
    }

    const modelProvider = getModelProvider(modelValue);
    const supportsDatabricks = shouldSupportRunningDatabricksProviderJudgesFromUI();
    const isUnsupportedModel =
      modelProvider === ModelProvider.OTHER || (modelProvider === ModelProvider.DATABRICKS && !supportsDatabricks);

    if (isUnsupportedModel) {
      const supportedProvider = supportsDatabricks ? 'databricks' : 'gateway';
      return intl.formatMessage(
        {
          defaultMessage:
            'Running the judge from the UI is only supported with {supportedProvider} endpoints, but the current model uses the {currentProvider} provider',
          description:
            'Tooltip message when model provider is not supported. supportedProvider is the required provider type, currentProvider is what the model currently uses.',
        },
        {
          supportedProvider,
          currentProvider: modelProvider,
        },
      );
    }

    // Judge-specific validation
    if (isInstructionsJudge) {
      // Custom judge mode
      if (!judgeInstructions) {
        return intl.formatMessage({
          defaultMessage: 'Please enter instructions to run the judge',
          description: 'Tooltip message when instructions are missing',
        });
      }
      if (hasInstructionsError) {
        return intl.formatMessage({
          defaultMessage: 'Please fix the validation errors in the instructions',
          description: 'Tooltip message when instructions have validation errors',
        });
      }
      if (isTraceVariableBlocked) {
        return intl.formatMessage({
          defaultMessage: 'The trace variable is not supported when running the judge on a sample of traces',
          description: 'Tooltip message when instructions contain trace variable',
        });
      }
    } else {
      // Built-in judge mode
      if (hasEmptyGuidelines) {
        return intl.formatMessage({
          defaultMessage: 'Guidelines should not be empty',
          description: 'Tooltip message when guidelines are empty',
        });
      }
      if (isRetrievalRelevance) {
        return intl.formatMessage({
          defaultMessage: 'Retrieval Relevance is not yet supported for sample judge output',
          description: 'Tooltip message when retrieval relevance template is selected',
        });
      }
    }

    if (selectedItemIds.length === 0) {
      return evaluationScope === ScorerEvaluationScope.TRACES
        ? intl.formatMessage({
            defaultMessage: 'Please select traces to run the judge',
            description: 'Tooltip message when no traces are selected',
          })
        : intl.formatMessage({
            defaultMessage: 'Please select sessions to run the judge',
            description: 'Tooltip message when no sessions are selected',
          });
    }
    return undefined;
  }, [
    isCustomCode,
    dryRunUnavailableReason,
    isDryRun,
    hasUnsavedChanges,
    isSessionLevelScorer,
    modelValue,
    isInstructionsJudge,
    judgeInstructions,
    hasInstructionsError,
    isTraceVariableBlocked,
    isRetrievalRelevance,
    isUnsupportedTemplate,
    hasEmptyGuidelines,
    selectedItemIds,
    evaluationScope,
    intl,
  ]);

  const isRunScorerDisabled = Boolean(runScorerDisabledReason);
  const unsavedChangesWarning =
    isDryRun && hasUnsavedChanges
      ? intl.formatMessage({
          defaultMessage: 'Edits to your scorer are detected. Make sure to save before running this test.',
          description: 'Warning in the scorer preview that a dry run runs the saved version, not unsaved edits',
        })
      : undefined;

  return (
    <SampleScorerOutputPanelRenderer
      isLoading={isLoading}
      isRunScorerDisabled={isRunScorerDisabled}
      runScorerDisabledTooltip={runScorerDisabledReason}
      error={error}
      currentEvalResultIndex={currentTraceIndex}
      currentEvalResult={currentEvalResult}
      assessments={assessments}
      handleRunScorer={handleRunScorer}
      // Called with no arguments: the button passes its click event, which `reset` would take as the key
      // of one evaluation to cancel, and find none.
      handleCancel={() => reset()}
      handlePrevious={handlePrevious}
      handleNext={handleNext}
      totalTraces={data?.length ?? 0}
      selectedItemIds={selectedItemIds}
      onSelectedItemIdsChange={onSelectedItemIdsChange}
      runModeSelector={
        <ScorerPreviewRunModeSelector
          mode={isDryRun ? 'dryRun' : 'quick'}
          onChange={handleRunModeChange}
          disabled={isLoading}
          isDryRunOnly={isCustomCode}
          dryRunUnavailableReason={dryRunUnavailableReason}
          warning={unsavedChangesWarning}
        />
      }
      loadingNote={
        isDryRun && (
          <FormattedMessage
            defaultMessage="This may take a few minutes before results populate here."
            description="Shown while a scorer dry run runs, which takes longer than a quick test"
          />
        )
      }
    />
  );
};

export default SampleScorerOutputPanelContainer;
