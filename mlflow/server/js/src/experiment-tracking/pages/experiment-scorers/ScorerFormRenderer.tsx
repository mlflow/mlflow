import React, { useState, useRef, useCallback } from 'react';
import {
  type UseFormHandleSubmit,
  type Control,
  type UseFormSetValue,
  type UseFormGetValues,
  useWatch,
  useFormContext,
} from 'react-hook-form';
import { useDesignSystemTheme, Button, Alert } from '@databricks/design-system';
import { FormattedMessage } from '@databricks/i18n';
import { isRunningScorersEnabled } from '../../../common/utils/FeatureUtils';
import {
  ModelTraceExplorerResizablePane,
  type ModelTraceExplorerResizablePaneRef,
} from '@databricks/web-shared/model-trace-explorer';
import LLMScorerFormRenderer, { type LLMScorerFormData } from './LLMScorerFormRenderer';
import CustomCodeScorerFormRenderer, { type CustomCodeScorerFormData } from './CustomCodeScorerFormRenderer';
import SampleScorerOutputPanelContainer from './SampleScorerOutputPanelContainer';
import type { ScorerFormData } from './utils/scorerTransformUtils';
import { formatJudgeModelError } from './utils/judgeModelErrors';
import { SCORER_FORM_MODE, ScorerEvaluationScope, type ScorerFormMode } from './constants';

interface ScorerFormRendererProps {
  mode: ScorerFormMode;
  handleSubmit: UseFormHandleSubmit<ScorerFormData>;
  onFormSubmit: (data: ScorerFormData) => void;
  control: Control<ScorerFormData>;
  setValue: UseFormSetValue<ScorerFormData>;
  getValues: UseFormGetValues<ScorerFormData>;
  scorerType: ScorerFormData['scorerType'];
  mutation: {
    isLoading: boolean;
    error: any;
  };
  componentError: string | null;
  handleCancel: () => void;
  isSubmitDisabled: boolean;
  experimentId: string;
  initialSelectedItemIds?: string[];
  // See SampleScorerOutputPanelContainer
  savedScorer?: { name: string; version?: number };
  hasUnsavedChanges?: boolean;
}

// Extracted form content component
interface ScorerFormContentProps {
  mode: ScorerFormMode;
  control: Control<ScorerFormData>;
  setValue: UseFormSetValue<ScorerFormData>;
  getValues: UseFormGetValues<ScorerFormData>;
  scorerType: ScorerFormData['scorerType'];
  onScopeChange?: () => void;
}

const ScorerFormContent: React.FC<ScorerFormContentProps> = ({
  mode,
  control,
  setValue,
  getValues,
  scorerType,
  onScopeChange,
}) => {
  return (
    <>
      {/* Conditional Form Content */}
      {scorerType === 'llm' ? (
        <LLMScorerFormRenderer
          mode={mode}
          control={control as Control<LLMScorerFormData>}
          setValue={setValue as UseFormSetValue<LLMScorerFormData>}
          getValues={getValues as UseFormGetValues<LLMScorerFormData>}
          onScopeChange={onScopeChange}
        />
      ) : (
        <CustomCodeScorerFormRenderer mode={mode} control={control as Control<CustomCodeScorerFormData>} />
      )}
    </>
  );
};

const ScorerFormRenderer: React.FC<ScorerFormRendererProps> = ({
  mode,
  handleSubmit,
  onFormSubmit,
  control,
  setValue,
  getValues,
  scorerType,
  mutation,
  componentError,
  handleCancel,
  isSubmitDisabled,
  experimentId,
  initialSelectedItemIds,
  savedScorer,
  hasUnsavedChanges,
}) => {
  const { theme } = useDesignSystemTheme();
  const [leftPaneWidth, setLeftPaneWidth] = useState(800);
  const resizablePaneRef = useRef<ModelTraceExplorerResizablePaneRef>(null);
  const isRunningScorersFeatureEnabled = isRunningScorersEnabled();
  const evaluationScope = useWatch({ control, name: 'evaluationScope' });
  const isSessionLevelScorer = evaluationScope === ScorerEvaluationScope.SESSIONS;
  const { resetField } = useFormContext<ScorerFormData>();

  const [selectedItemIds, setSelectedItemIds] = useState<string[]>(initialSelectedItemIds ?? []);

  const handleScopeChange = useCallback(() => {
    setSelectedItemIds([]);
    resetField('instructions');
    resetField('llmTemplate');
  }, [resetField]);

  // Callback to adjust panel ratio after scorer runs
  const handleScorerFinished = useCallback(() => {
    // Update to 34% left / 66% right split
    const containerWidth = resizablePaneRef.current?.getContainerWidth();
    if (containerWidth) {
      const newLeftWidth = containerWidth * 0.34;
      setLeftPaneWidth(newLeftWidth);
      resizablePaneRef.current?.updateRatio(newLeftWidth);
    }
  }, []);

  return (
    <form
      onSubmit={handleSubmit(onFormSubmit)}
      css={{
        display: 'flex',
        flexDirection: 'column',
        height: '100%',
        overflow: 'hidden',
      }}
    >
      {isRunningScorersFeatureEnabled &&
      (scorerType === 'llm' || (scorerType === 'custom-code' && mode === SCORER_FORM_MODE.EDIT)) ? (
        // Two-column resizable layout with sample scorer output panel (LLM scorers, and saved custom code scorers,
        // which can be dry run)
        <div css={{ flex: 1, display: 'flex', minHeight: 0, overflow: 'hidden' }}>
          <ModelTraceExplorerResizablePane
            ref={resizablePaneRef}
            initialRatio={0.55}
            paneWidth={leftPaneWidth}
            setPaneWidth={setLeftPaneWidth}
            leftMinWidth={200}
            rightMinWidth={200}
            leftChild={
              <div
                css={{
                  display: 'flex',
                  flexDirection: 'column',
                  overflow: 'hidden',
                  minHeight: 0,
                  height: '100%',
                  width: '100%',
                }}
              >
                {/* Scrollable content area */}
                <div
                  css={{
                    flex: 1,
                    overflowY: 'auto',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: theme.spacing.sm,
                    paddingBottom: theme.spacing.md,
                    paddingRight: theme.spacing.md,
                  }}
                >
                  <ScorerFormContent
                    mode={mode}
                    control={control}
                    setValue={setValue}
                    getValues={getValues}
                    scorerType={scorerType}
                    onScopeChange={handleScopeChange}
                  />
                </div>
              </div>
            }
            rightChild={
              <div
                css={{
                  width: '100%',
                  display: 'flex',
                  flexDirection: 'column',
                  overflow: 'hidden',
                  minHeight: 0,
                  height: '100%',
                  paddingLeft: theme.spacing.md,
                  borderLeft: `1px solid ${theme.colors.border}`,
                }}
              >
                <SampleScorerOutputPanelContainer
                  control={control}
                  experimentId={experimentId}
                  onScorerFinished={handleScorerFinished}
                  isSessionLevelScorer={isSessionLevelScorer}
                  selectedItemIds={selectedItemIds}
                  onSelectedItemIdsChange={setSelectedItemIds}
                  savedScorer={savedScorer}
                  hasUnsavedChanges={hasUnsavedChanges}
                />
              </div>
            }
          />
        </div>
      ) : (
        // Single-column layout (no sample scorer output panel)
        <div
          css={{
            flex: 1,
            overflowY: 'auto',
            display: 'flex',
            flexDirection: 'column',
            gap: theme.spacing.sm,
            paddingBottom: theme.spacing.md,
          }}
        >
          <ScorerFormContent
            mode={mode}
            control={control}
            setValue={setValue}
            getValues={getValues}
            scorerType={scorerType}
          />
        </div>
      )}
      {/* Sticky footer with error message and buttons */}
      <div
        css={{
          display: 'flex',
          justifyContent: 'flex-end',
          alignItems: 'center',
          gap: theme.spacing.sm,
          paddingTop: theme.spacing.md,
          position: 'sticky',
          bottom: 0,
          backgroundColor: theme.colors.backgroundPrimary,
        }}
      >
        {/* Error message - display with priority: local error first, then mutation error */}
        {(mutation.error || componentError) && (
          <Alert
            componentId="codegen_no_dynamic_mlflow_web_js_src_experiment_tracking_pages_experiment_scorers_scorerformrenderer_140"
            type="error"
            message={
              componentError ||
              formatJudgeModelError(mutation.error) ||
              mutation.error?.message ||
              mutation.error?.displayMessage
            }
            closable={false}
            css={{ flex: 1 }}
          />
        )}
        <Button
          componentId="codegen_no_dynamic_mlflow_web_js_src_experiment_tracking_pages_experiment_scorers_scorerformrenderer_293"
          onClick={handleCancel}
        >
          <FormattedMessage defaultMessage="Cancel" description="Cancel button text" />
        </Button>
        {/* Hide submit button for custom-code in create mode since it's always disabled */}
        {!(scorerType === 'custom-code' && mode === SCORER_FORM_MODE.CREATE) && (
          <Button
            componentId="codegen_no_dynamic_mlflow_web_js_src_experiment_tracking_pages_experiment_scorers_scorerformrenderer_298"
            type="primary"
            htmlType="submit"
            loading={mutation.isLoading}
            disabled={isSubmitDisabled}
          >
            {mode === SCORER_FORM_MODE.EDIT ? (
              <FormattedMessage defaultMessage="Save" description="Save judge button text" />
            ) : (
              <FormattedMessage defaultMessage="Create judge" description="Create judge button text" />
            )}
          </Button>
        )}
      </div>
    </form>
  );
};

export default ScorerFormRenderer;
