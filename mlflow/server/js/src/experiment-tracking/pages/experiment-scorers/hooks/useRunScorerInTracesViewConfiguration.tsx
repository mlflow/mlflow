import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { LLMScorer } from '../types';
import { LLM_TEMPLATE } from '../types';
import { useGetScheduledScorers } from './useGetScheduledScorers';
import { useExperimentIds } from '../../../components/experiment-page/hooks/useExperimentIds';
import { FormattedMessage, useIntl } from 'react-intl';
import { uniqueId } from 'lodash';
import {
  Alert,
  Button,
  getShadowScrollStyles,
  Input,
  Modal,
  PlusIcon,
  Checkbox,
  SearchIcon,
  Spinner,
  TableSkeleton,
  Typography,
  useDesignSystemTheme,
} from '@databricks/design-system';
import ScorerFormCreateContainer from '../ScorerFormCreateContainer';
import { ScorerEvaluationScope } from '../constants';
import { useRunSerializedScorer } from './useRunSerializedScorer';
import type { ModelTraceExplorerRunJudgeConfig } from '@databricks/web-shared/model-trace-explorer';
import type { ScorerEvaluation, ScorerFinishedEvent } from '../useEvaluateTracesAsync';
import { useTemplateOptions } from '../llmScorerUtils';
import { EndpointSelector } from '../../../components/EndpointSelector';
import {
  formatGatewayModelFromEndpoint,
  getEndpointNameFromGatewayModel,
  isExplicitGatewayModel,
} from '../../../../gateway/utils/gatewayUtils';
import { SERVER_FEATURE_KEYS, useFeatureEnabled } from '../../../hooks/useServerInfo';
import { TEMPLATE_INSTRUCTIONS_MAP } from '../prompts';
import { useQueryClient } from '@databricks/web-shared/query-client';
import { invalidateMlflowSearchTracesCache } from '../../../../shared/web-shared/model-trace-explorer/hooks/invalidateMlflowSearchTracesCache';
import { formatJudgeModelError } from '../utils/judgeModelErrors';
import { parseRegisteredScorerReference } from '../../../../shared/web-shared/model-trace-explorer/assessmentScorerMetadata';
import { RerunScorerButton } from './RerunScorerButton';

interface UseRunScorerInTracesViewConfigurationReturnType extends ModelTraceExplorerRunJudgeConfig {
  evaluateTraces: (scorer: LLMScorer | LLM_TEMPLATE, traceIds: string[], endpointName?: string) => void;
  allEvaluations: Record<string, ScorerEvaluation>;
}

export const useRunScorerInTracesViewConfiguration = (
  scope: ScorerEvaluationScope = ScorerEvaluationScope.TRACES,
): UseRunScorerInTracesViewConfigurationReturnType => {
  const [experimentId] = useExperimentIds();
  return useRunScorerInTracesViewConfigurationForExperiment(experimentId, scope);
};

// Callers with an experiment ID can avoid subscribing to unrelated route updates.
export const useRunScorerInTracesViewConfigurationForExperiment = (
  experimentId: string,
  scope: ScorerEvaluationScope = ScorerEvaluationScope.TRACES,
): UseRunScorerInTracesViewConfigurationReturnType => {
  const scorerFinishSubscribers = useRef<((event: ScorerFinishedEvent) => void)[]>([]);

  const onScorerFinished = useCallback((event: ScorerFinishedEvent) => {
    scorerFinishSubscribers.current.forEach((callback) => callback(event));
  }, []);

  const subscribeToScorerFinished = useCallback((callback: (event: ScorerFinishedEvent) => void) => {
    scorerFinishSubscribers.current.push(callback);
    return () => {
      scorerFinishSubscribers.current = scorerFinishSubscribers.current.filter(
        (currentCallback) => currentCallback !== callback,
      );
    };
  }, []);

  const { evaluateTraces, allEvaluations, reset } = useRunSerializedScorer({
    experimentId,
    onScorerFinished,
    scope,
  });

  const renderRunJudgeModal = useCallback<NonNullable<ModelTraceExplorerRunJudgeConfig['renderRunJudgeModal']>>(
    ({ itemId, onClose, visible }) => {
      return (
        <RunJudgeModalImpl
          experimentId={experimentId}
          scope={scope}
          visible={visible}
          itemIds={[itemId]}
          evaluateTraces={evaluateTraces}
          onClose={onClose}
        />
      );
    },
    [evaluateTraces, experimentId, scope],
  );

  const renderRerunScorerButton = useCallback<NonNullable<ModelTraceExplorerRunJudgeConfig['renderRerunScorerButton']>>(
    ({ assessment, rootSpanId }) => {
      const sourceType = assessment.source.source_type;
      if (assessment.valid === false || (sourceType !== 'LLM_JUDGE' && sourceType !== 'CODE')) {
        return null;
      }
      const reference = parseRegisteredScorerReference(assessment.metadata);
      if (reference?.scorerVersion === undefined) {
        return null;
      }
      return (
        <RerunScorerButton
          assessment={assessment}
          experimentId={experimentId}
          rootSpanId={rootSpanId}
          scorerName={reference.scorerName}
          scorerVersion={reference.scorerVersion}
        />
      );
    },
    [experimentId],
  );

  return {
    renderRunJudgeModal,
    renderRerunScorerButton: scope === ScorerEvaluationScope.TRACES ? renderRerunScorerButton : undefined,
    evaluations: allEvaluations as ModelTraceExplorerRunJudgeConfig['evaluations'],
    evaluateTraces,
    allEvaluations: allEvaluations ?? {},
    subscribeToScorerFinished:
      subscribeToScorerFinished as ModelTraceExplorerRunJudgeConfig['subscribeToScorerFinished'],
    reset,
    scope,
    formatErrorMessage: (errorMessage: string) => formatJudgeModelError({ message: errorMessage }),
  };
};

/**
 * Returns helpers for running judges on multiple selected traces from the table toolbar.
 * Accepts `evaluateTraces` and `allEvaluations` from a shared scorer instance so that
 * bulk evaluations are visible in `ModelTraceExplorerRunJudgesContext` (used by AssessmentCell).
 */
export const useRunJudgesOnTracesConfiguration = (
  evaluateTraces: (scorer: LLMScorer | LLM_TEMPLATE, traceIds: string[], endpointName?: string) => void,
  allEvaluations: Record<string, ScorerEvaluation> | undefined,
  subscribeToScorerFinished?: ModelTraceExplorerRunJudgeConfig['subscribeToScorerFinished'],
  scope: ScorerEvaluationScope = ScorerEvaluationScope.TRACES,
) => {
  const [experimentId] = useExperimentIds();
  return useRunJudgesOnTracesConfigurationForExperiment(
    experimentId,
    evaluateTraces,
    allEvaluations,
    subscribeToScorerFinished,
    scope,
  );
};

export const useRunJudgesOnTracesConfigurationForExperiment = (
  experimentId: string,
  evaluateTraces: (scorer: LLMScorer | LLM_TEMPLATE, traceIds: string[], endpointName?: string) => void,
  allEvaluations: Record<string, ScorerEvaluation> | undefined,
  subscribeToScorerFinished?: ModelTraceExplorerRunJudgeConfig['subscribeToScorerFinished'],
  scope: ScorerEvaluationScope = ScorerEvaluationScope.TRACES,
) => {
  const queryClient = useQueryClient();
  const [pendingTraceIds, setPendingTraceIds] = useState<string[]>([]);
  const [isModalVisible, setIsModalVisible] = useState(false);
  const [dismissedKeys, setDismissedKeys] = useState<Set<string>>(new Set());

  const showRunJudgesModal = useCallback((traceIds: string[]) => {
    setPendingTraceIds(traceIds);
    setIsModalVisible(true);
  }, []);

  const handleClose = useCallback(() => {
    setIsModalVisible(false);
    setPendingTraceIds([]);
  }, []);

  // Prune dismissed keys that no longer exist in allEvaluations to prevent unbounded growth
  useEffect(() => {
    if (!allEvaluations) return;
    const currentKeys = new Set(Object.values(allEvaluations).map((e) => e.requestKey));
    setDismissedKeys((prev) => {
      const pruned = new Set([...prev].filter((key) => currentKeys.has(key)));
      return pruned.size === prev.size ? prev : pruned;
    });
  }, [allEvaluations]);

  const activeEvaluations = useMemo(
    () => Object.values(allEvaluations ?? {}).filter((e) => !dismissedKeys.has(e.requestKey)),
    [allEvaluations, dismissedKeys],
  );

  const dismiss = useCallback((requestKey: string) => {
    setDismissedKeys((prev) => new Set([...prev, requestKey]));
  }, []);

  const JudgesStatusBanner = useMemo(
    () =>
      activeEvaluations.length > 0 ? (
        <JudgesEvaluationStatusBanner evaluations={activeEvaluations} onDismiss={dismiss} />
      ) : null,
    [activeEvaluations, dismiss],
  );

  const RunJudgesModal = useMemo(
    () => (
      <RunJudgeModalImpl
        experimentId={experimentId}
        scope={scope}
        visible={isModalVisible}
        itemIds={pendingTraceIds}
        evaluateTraces={evaluateTraces}
        onClose={handleClose}
      />
    ),
    [experimentId, scope, isModalVisible, pendingTraceIds, evaluateTraces, handleClose],
  );

  // Invalidate the traces search cache when a scorer finishes
  useEffect(() => {
    return subscribeToScorerFinished?.(() => {
      invalidateMlflowSearchTracesCache({ queryClient });
    });
  }, [subscribeToScorerFinished, queryClient]);

  return { showRunJudgesModal, RunJudgesModal, JudgesStatusBanner };
};

/**
 * Selects or creates judges to run on traces or sessions.
 */
const RunJudgeModalImpl = ({
  experimentId,
  itemIds,
  evaluateTraces,
  visible,
  onClose,
  scope = ScorerEvaluationScope.TRACES,
}: {
  experimentId: string;
  itemIds: string[];
  evaluateTraces: (scorer: LLMScorer | LLM_TEMPLATE, traceIds: string[], endpointName?: string) => void;
  visible: boolean;
  onClose: () => void;
  scope?: ScorerEvaluationScope;
}) => {
  const gatewayEnabled = useFeatureEnabled(SERVER_FEATURE_KEYS.GATEWAY);
  const { data, isLoading: loadingScorers } = useGetScheduledScorers(experimentId, { enabled: visible });
  const { templateOptions } = useTemplateOptions(scope);
  const intl = useIntl();
  const [templateDescriptionId] = useState(() => uniqueId('run-judge-template-'));

  const { theme } = useDesignSystemTheme();
  const [searchValue, setSearchValue] = useState<string>('');
  const [isCreatingScorer, setIsCreatingScorer] = useState(false);

  const [currentEndpointName, setCurrentEndpointName] = useState<string | undefined>(undefined);

  const displayedLLMScorers = useMemo(() => {
    const isDisplayingSessionLevelScorers = scope === ScorerEvaluationScope.SESSIONS;
    return (data?.scheduledScorers ?? []).filter(
      (scorer): scorer is LLMScorer =>
        scorer.type === 'llm' &&
        (scorer.isSessionLevelScorer ?? false) === isDisplayingSessionLevelScorers &&
        scorer.name.toLowerCase().includes(searchValue.toLowerCase()),
    );
  }, [data?.scheduledScorers, searchValue, scope]);

  const displayedTemplates = useMemo(() => {
    // We don't support custom judges or guidelines templates in the traces view.
    const disabledTemplates = [LLM_TEMPLATE.CUSTOM, LLM_TEMPLATE.GUIDELINES];
    return templateOptions.filter(
      (template) =>
        !disabledTemplates.includes(template.value) && template.label.toLowerCase().includes(searchValue.toLowerCase()),
    );
  }, [templateOptions, searchValue]);

  const [error, setError] = useState<Error | undefined>(undefined);
  const [selectedScorers, setSelectedScorers] = useState<LLMScorer[]>([]);
  const [selectedTemplates, setSelectedTemplates] = useState<LLM_TEMPLATE[]>([]);

  const selectedJudgeCount = selectedScorers.length + selectedTemplates.length;
  const hasSelectedTemplates = selectedTemplates.length > 0;
  const hasUnavailableSelection =
    !gatewayEnabled && (hasSelectedTemplates || selectedScorers.some((scorer) => isExplicitGatewayModel(scorer.model)));
  const runJudgeDisabled =
    selectedJudgeCount === 0 || (hasSelectedTemplates && !currentEndpointName) || hasUnavailableSelection;

  const toggleScorer = (scorer: LLMScorer) => {
    setSelectedScorers((prev) => {
      const isSelected = prev.some((s) => s.name === scorer.name);
      return isSelected ? prev.filter((s) => s.name !== scorer.name) : [...prev, scorer];
    });
  };

  const toggleTemplate = (template: LLM_TEMPLATE) => {
    setSelectedTemplates((prev) => {
      const isSelected = prev.includes(template);
      return isSelected ? prev.filter((t) => t !== template) : [...prev, template];
    });
  };

  const handleModalConfirm = async () => {
    if (runJudgeDisabled) {
      return;
    }
    setError(undefined);
    try {
      selectedScorers.forEach((scorer) => evaluateTraces(scorer, itemIds, currentEndpointName));
      selectedTemplates.forEach((template) => evaluateTraces(template, itemIds, currentEndpointName));
      onClose();
    } catch (error) {
      setError(error as Error);
    }
  };
  if (visible) {
    const picker = (
      <>
        <div css={{ display: 'flex', gap: 'var(--db-space-2)', marginBottom: 'var(--db-space-2)' }}>
          <Input
            componentId="mlflow.experiment-scorers.traces-view-judge-search"
            prefix={<SearchIcon />}
            value={searchValue}
            onChange={(e) => setSearchValue(e.target.value)}
            placeholder={intl.formatMessage({
              defaultMessage: 'Search judges',
              description: 'Placeholder for scorer search input',
            })}
          />
          <Button
            componentId="mlflow.experiment-scorers.traces-view-create-judge"
            icon={<PlusIcon />}
            onClick={() => setIsCreatingScorer(true)}
          >
            <FormattedMessage defaultMessage="Create judge" description="Button to create a new judge" />
          </Button>
        </div>
        {!gatewayEnabled && (
          <Alert
            componentId="mlflow.experiment-scorers.traces-view-judge-gateway-disabled"
            type="warning"
            message={
              <FormattedMessage
                defaultMessage="AI Gateway is disabled on this server. Judges that require a Gateway endpoint are unavailable."
                description="Warning when AI Gateway judges cannot be selected"
              />
            }
            closable={false}
            css={{ marginBottom: 'var(--db-space-2)' }}
          />
        )}
        {error && (
          <Alert
            message={error.message}
            type="error"
            componentId="mlflow.experiment-scorers.traces-view-judge-error"
            css={{ marginBottom: 'var(--db-space-2)' }}
            closable={false}
          />
        )}
        <div
          css={{
            maxHeight: 320,
            display: 'flex',
            flexDirection: 'column',
            gap: theme.spacing.sm,
            overflowY: 'auto',
            ...getShadowScrollStyles(theme, { orientation: 'vertical' }),
          }}
        >
          {loadingScorers && <TableSkeleton lines={3} />}
          {displayedLLMScorers.length > 0 && (
            <>
              <Typography.Text bold>
                <FormattedMessage
                  defaultMessage="Registered judges"
                  description="Heading for saved judges in the run judge picker"
                />
              </Typography.Text>
              {displayedLLMScorers.map((scorer) => {
                const selected = selectedScorers.some((item) => item.name === scorer.name);
                return (
                  <Checkbox
                    key={scorer.name}
                    componentId="mlflow.experiment-scorers.traces-view-judge-llm"
                    isChecked={selected}
                    isDisabled={!selected && !gatewayEnabled && isExplicitGatewayModel(scorer.model)}
                    onChange={() => toggleScorer(scorer)}
                  >
                    {scorer.name}
                  </Checkbox>
                );
              })}
            </>
          )}
          {displayedTemplates.length > 0 && (
            <>
              <Typography.Text bold>
                <FormattedMessage
                  defaultMessage="Pre-built judges"
                  description="Heading for built-in judges in the run judge picker"
                />
              </Typography.Text>
              {displayedTemplates.map((template) => {
                const selected = selectedTemplates.includes(template.value);
                const descriptionId = `${templateDescriptionId}-${template.value}`;
                return (
                  <div key={template.value} css={{ display: 'flex', flexDirection: 'column', flexShrink: 0 }}>
                    <Checkbox
                      componentId="mlflow.experiment-scorers.traces-view-judge-template"
                      isChecked={selected}
                      isDisabled={!selected && !gatewayEnabled}
                      aria-describedby={descriptionId}
                      onChange={() => toggleTemplate(template.value)}
                    >
                      {template.label}
                    </Checkbox>
                    <Typography.Hint id={descriptionId} css={{ paddingLeft: theme.spacing.lg }}>
                      {template.hint}
                    </Typography.Hint>
                  </div>
                );
              })}
            </>
          )}
          {!loadingScorers && displayedLLMScorers.length === 0 && displayedTemplates.length === 0 && (
            <Typography.Hint>
              <FormattedMessage
                defaultMessage="No judges match your search."
                description="Empty state for judge picker search"
              />
            </Typography.Hint>
          )}
        </div>
        {gatewayEnabled && hasSelectedTemplates && (
          <div
            css={{
              display: 'flex',
              marginTop: 'var(--db-space-2)',
              gap: 'var(--db-space-2)',
              flexDirection: 'column',
            }}
          >
            <Typography.Text bold>
              <FormattedMessage defaultMessage="Endpoint:" description="Label for endpoint selection" />
            </Typography.Text>
            <EndpointSelector
              currentEndpointName={getEndpointNameFromGatewayModel(currentEndpointName)}
              onEndpointSelect={(endpointName) => {
                const modelValue = formatGatewayModelFromEndpoint(endpointName);
                setCurrentEndpointName(modelValue);
              }}
              autoSelectFirstEndpoint
            />
          </div>
        )}
      </>
    );

    return (
      <Modal
        componentId="mlflow.experiment-scorers.traces-view-judge-select-modal"
        visible
        onCancel={() => {
          setIsCreatingScorer(false);
          onClose();
        }}
        title={
          isCreatingScorer ? (
            <FormattedMessage defaultMessage="Create LLM judge" description="Title for new LLM judge modal" />
          ) : scope === ScorerEvaluationScope.SESSIONS ? (
            <FormattedMessage
              defaultMessage="Run judge on session"
              description="Title for run judge modal in sessions view"
            />
          ) : itemIds.length > 1 ? (
            <FormattedMessage
              defaultMessage="Run judge on {count} traces"
              description="Title for run judge modal when running on multiple traces"
              values={{ count: itemIds.length }}
            />
          ) : (
            <FormattedMessage
              defaultMessage="Run judge on trace"
              description="Title for run judge modal in traces view"
            />
          )
        }
        cancelText={intl.formatMessage({
          defaultMessage: 'Cancel',
          description: 'Button text for canceling a judge run',
        })}
        okText={
          selectedJudgeCount > 1
            ? intl.formatMessage({
                defaultMessage: 'Run judges',
                description: 'Button text for running multiple judges',
              })
            : intl.formatMessage({
                defaultMessage: 'Run judge',
                description: 'Button text for running a judge',
              })
        }
        okButtonProps={{ disabled: runJudgeDisabled }}
        onOk={handleModalConfirm}
        {...(isCreatingScorer && {
          footer: null,
          size: 'wide' as const,
          verticalSizing: 'maxed_out' as const,
          css: { width: '100% !important' },
          dangerouslySetAntdProps: {
            bodyStyle: { display: 'flex', flexDirection: 'column', flex: 1, minHeight: 0, overflow: 'hidden' },
          },
        })}
      >
        {isCreatingScorer ? (
          <ScorerFormCreateContainer
            experimentId={experimentId}
            onClose={() => setIsCreatingScorer(false)}
            onCreated={() => setSearchValue('')}
            cancelLabel={
              <FormattedMessage
                defaultMessage="Back to judges"
                description="Button to return to the run judge picker"
              />
            }
            initialScope={scope}
            initialItemId={itemIds[0]}
          />
        ) : (
          picker
        )}
      </Modal>
    );
  }

  return null;
};

/**
 * A banner shown below the traces toolbar while judges are being evaluated
 * on selected traces. Shows one row per in-flight or completed evaluation,
 * with a spinner while loading and success/error states on completion.
 */
const AUTO_DISMISS_DELAY_MS = 10000;
const FADE_OUT_DURATION_MS = 1000;
const completedEvaluationFadeOutCss = {
  animation: `fadeOut ${FADE_OUT_DURATION_MS}ms ease-out ${AUTO_DISMISS_DELAY_MS - FADE_OUT_DURATION_MS}ms forwards`,
  '@keyframes fadeOut': { from: { opacity: 1 }, to: { opacity: 0 } },
} as const;

const JudgesEvaluationStatusBanner = ({
  evaluations,
  onDismiss,
}: {
  evaluations: ScorerEvaluation[];
  onDismiss: (requestKey: string) => void;
}) => {
  const intl = useIntl();
  const timersRef = useRef<Map<string, ReturnType<typeof setTimeout>>>(new Map());

  useEffect(() => {
    const completedKeys = new Set(evaluations.filter((e) => !e.isLoading).map((e) => e.requestKey));

    // Start timers for newly completed evaluations that don't have a timer yet
    completedKeys.forEach((key) => {
      if (!timersRef.current.has(key)) {
        const timer = setTimeout(() => {
          onDismiss(key);
          timersRef.current.delete(key);
        }, AUTO_DISMISS_DELAY_MS);
        timersRef.current.set(key, timer);
      }
    });

    // Clear timers for evaluations no longer in the list (e.g., already dismissed)
    timersRef.current.forEach((timer, key) => {
      if (!completedKeys.has(key)) {
        clearTimeout(timer);
        timersRef.current.delete(key);
      }
    });
  }, [evaluations, onDismiss]);

  // Clean up all pending timers on unmount
  useEffect(() => {
    const timers = timersRef.current;
    return () => {
      timers.forEach(clearTimeout);
    };
  }, []);

  return (
    <div css={{ display: 'flex', flexDirection: 'column', gap: 'var(--db-space-1)', padding: '0 0 var(--db-space-1)' }}>
      {evaluations.map((evaluation) => {
        if (evaluation.isLoading) {
          return (
            <Alert
              key={evaluation.requestKey}
              componentId="mlflow.experiment-scorers.judges-running-banner"
              type="info"
              closable={false}
              message={
                <div css={{ display: 'flex', alignItems: 'center', gap: 'var(--db-space-2)' }}>
                  <Spinner size="small" />
                  <span>
                    {intl.formatMessage(
                      {
                        defaultMessage: 'Running judge "{label}"…',
                        description: 'Banner message shown while a judge is running on selected traces',
                      },
                      { label: evaluation.label },
                    )}
                  </span>
                </div>
              }
            />
          );
        }

        if (evaluation.error) {
          return (
            <div key={evaluation.requestKey} css={completedEvaluationFadeOutCss}>
              <Alert
                componentId="mlflow.experiment-scorers.judges-error-banner"
                type="error"
                closable
                onClose={() => onDismiss(evaluation.requestKey)}
                message={intl.formatMessage(
                  {
                    defaultMessage: 'Judge "{label}" failed: {error}',
                    description: 'Banner message shown when a judge run fails',
                  },
                  {
                    label: evaluation.label,
                    error: formatJudgeModelError(evaluation.error) || evaluation.error.message,
                  },
                )}
              />
            </div>
          );
        }

        return (
          <div key={evaluation.requestKey} css={completedEvaluationFadeOutCss}>
            <Alert
              componentId="mlflow.experiment-scorers.judges-success-banner"
              type="info"
              closable
              onClose={() => onDismiss(evaluation.requestKey)}
              message={intl.formatMessage(
                {
                  defaultMessage: 'Judge "{label}" completed successfully.',
                  description: 'Banner message shown when a judge run completes successfully',
                },
                { label: evaluation.label },
              )}
            />
          </div>
        );
      })}
    </div>
  );
};
