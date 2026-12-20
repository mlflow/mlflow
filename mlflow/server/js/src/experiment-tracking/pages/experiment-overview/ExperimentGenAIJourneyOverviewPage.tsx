import { useEffect, useMemo, useRef, useState } from 'react';
import { FormattedMessage, useIntl } from 'react-intl';
import {
  Alert,
  BeakerIcon,
  Button,
  ChartLineIcon,
  ForkHorizontalIcon,
  InfoBookIcon,
  SparkleIcon,
  Spinner,
  Typography,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { shouldEnableExperimentIssuesTab, shouldEnableIssueDetection } from '../../../common/utils/FeatureUtils';
import { generatePath, useLocation, useNavigate, useParams } from '../../../common/utils/RoutingUtils';
import Routes, { RoutePaths } from '../../routes';
import { ExperimentPageTabName } from '../../constants';
import { useAssistant } from '../../../assistant';
import { useGenAIOverviewTraceState } from './hooks/useGenAIOverviewState';
import { useGenAIOverviewAnalyzeState } from './hooks/useGenAIOverviewAnalyzeState';
import { type GenAIOverviewEvalState, useGenAIOverviewEvalState } from './hooks/useGenAIOverviewEvalState';
import { useGenAIOverviewMonitorState } from './hooks/useGenAIOverviewMonitorState';
import { GenAIOverviewCompactStageCard, GenAIOverviewStageCard } from './components/GenAIOverviewStageCard';
import { GenAIOverviewPromptBox } from './components/GenAIOverviewPromptBox';
import { GenAIOverviewIssueSeverityChart } from './components/GenAIOverviewIssueSeverityChart';
import { GenAIOverviewEvalScoresChart } from './components/GenAIOverviewEvalScoresChart';
import {
  GenAIOverviewMonitorScorerSelector,
  GenAIOverviewMonitorTrendChart,
} from './components/GenAIOverviewMonitorTrendChart';
import { GenAIOverviewTraceActivityChart } from './components/GenAIOverviewTraceActivityChart';
import { GenAIOverviewStaleIssueDetectionAlert } from './components/GenAIOverviewStaleIssueDetectionAlert';
import { ManualTracingSetupLink, TracingSetup } from './components/GenAIOverviewTracingSetup';
import type { GenAIOverviewChartContext, GenAIOverviewStageStatus } from './genAIOverview.types';
import { IssueDetectionModal } from '../../components/experiment-page/components/traces-v3/IssueDetectionModal';
import { useGenAIOverviewIssueDetectionProgress } from './hooks/useGenAIOverviewIssueDetectionProgress';
import { OverviewTab } from './hooks/useOverviewTab';
import { useGenAIOverviewStaleIssueDetectionState } from './hooks/useGenAIOverviewStaleIssueDetectionState';
import { useDetectionTraceIds } from '../experiment-issues/useIssueDetection';

const GENAI_OVERVIEW_EVAL_SETUP_PROMPT =
  'Set up and run an offline evaluation for this MLflow experiment. Inspect its traces and issue-detection results, propose an evaluation dataset and offline evaluation scorers, and ask for confirmation. After confirmation, create the dataset and any scorer definitions needed only for this offline evaluation, then run it using MLflow so the result is logged as an evaluation run in this experiment. Do not register or schedule online scorers, enable monitoring, or change sampling settings.';

const ISSUE_DETECTION_DOCS_URL = 'https://mlflow.org/docs/latest/genai/eval-monitor/ai-insights/detect-issues/';

const EVAL_REGRESSION_MARGIN = 0.05;

const buildGenAIOverviewChartContextPrompt = (experimentId: string, chartContext: GenAIOverviewChartContext) => {
  const selectionSummary = (() => {
    switch (chartContext.stage) {
      case 'trace':
        return { traceCount: chartContext.traceCount };
      case 'analyze':
        return { issueCounts: chartContext.issueCounts };
      case 'eval':
        return {
          runCount: chartContext.runs.length,
          totalScoreCount: chartContext.totalScoreCount,
          runs: chartContext.runs.map(({ timestampMs, ...run }) => ({
            ...run,
            timestamp: new Date(timestampMs).toISOString(),
          })),
        };
      case 'monitor':
        return {
          scorerName: chartContext.scorerName,
          points: chartContext.points.map(({ timestampMs, value }) => ({
            timestamp: new Date(timestampMs).toISOString(),
            value,
          })),
        };
    }
  })();

  return [
    '## Selected Overview chart context',
    'The user explicitly attached this chart selection as context for their next question.',
    '```json',
    JSON.stringify(
      {
        experimentId,
        stage: chartContext.stage,
        startTime: new Date(chartContext.startTimeMs).toISOString(),
        endTimeExclusive: new Date(chartContext.endTimeMsExclusive).toISOString(),
        selectionSummary,
      },
      null,
      2,
    ),
    '```',
  ].join('\n');
};

const getEvalRegressionCount = (state: GenAIOverviewEvalState) => {
  if (state.status !== 'ready' || state.scorePoints.length < 2) return 0;
  const previousPoint = state.scorePoints[state.scorePoints.length - 2];
  const latestPoint = state.scorePoints[state.scorePoints.length - 1];
  if (!latestPoint.datasetName || latestPoint.datasetName !== previousPoint.datasetName) return 0;

  return state.assessmentScoreNames.filter((scoreName) => {
    const previousValue = previousPoint.scores[scoreName];
    const latestValue = latestPoint.scores[scoreName];
    if (
      typeof previousValue !== 'number' ||
      !Number.isFinite(previousValue) ||
      previousValue < 0 ||
      previousValue > 1 ||
      typeof latestValue !== 'number' ||
      !Number.isFinite(latestValue) ||
      latestValue < 0 ||
      latestValue > 1
    ) {
      return false;
    }
    return previousValue - latestValue >= EVAL_REGRESSION_MARGIN - Number.EPSILON;
  }).length;
};

export const ExperimentGenAIJourneyOverviewPage = () => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const { experimentId = '' } = useParams<{ experimentId: string }>();
  const { search } = useLocation();
  const navigate = useNavigate();
  const isIssueDetectionEnabled = shouldEnableIssueDetection();
  const isExperimentIssuesTabEnabled = shouldEnableExperimentIssuesTab();
  const useRollingSevenDayRange = false;
  const { canUseAssistant, openPanel, prefillPrompt, sendMessageWhenReady } = useAssistant();
  const { state: traceState, retry: retryTraceQuery } = useGenAIOverviewTraceState(
    experimentId,
    useRollingSevenDayRange,
  );
  const { state: analyzeState, refetch: refetchAnalyzeState } = useGenAIOverviewAnalyzeState(
    experimentId,
    useRollingSevenDayRange,
  );
  const evalState = useGenAIOverviewEvalState(experimentId);
  const monitorState = useGenAIOverviewMonitorState(experimentId);
  const [selectedMonitorScorerName, setSelectedMonitorScorerName] = useState<string>();
  const [promptChartContext, setPromptChartContext] = useState<GenAIOverviewChartContext>();
  const [isIssueDetectionModalOpen, setIsIssueDetectionModalOpen] = useState(false);
  const hasExistingIssues = analyzeState.status === 'completed' && analyzeState.issueCount > 0;
  const {
    phase: issueDetectionPhase,
    canStartDetection: canStartIssueDetection,
    cancelDetection: cancelIssueDetection,
    isCancelling: isCancellingIssueDetection,
    cancelError: cancelIssueDetectionError,
  } = useGenAIOverviewIssueDetectionProgress(experimentId);
  const staleIssueDetectionState = useGenAIOverviewStaleIssueDetectionState({
    experimentId,
    latestRunUuid: analyzeState.status === 'completed' ? analyzeState.runUuid : undefined,
    latestRunCompletedAtMs: analyzeState.status === 'completed' ? analyzeState.latestRunCompletedAtMs : undefined,
    enabled: isIssueDetectionEnabled,
  });
  const previousIssueDetectionPhaseRef = useRef(issueDetectionPhase);
  useEffect(() => {
    const previousPhase = previousIssueDetectionPhaseRef.current;
    previousIssueDetectionPhaseRef.current = issueDetectionPhase;
    const wasInProgress = previousPhase === 'starting' || previousPhase === 'running';
    const isInProgress = issueDetectionPhase === 'starting' || issueDetectionPhase === 'running';
    if (wasInProgress && !isInProgress) {
      void refetchAnalyzeState();
    }
  }, [issueDetectionPhase, refetchAnalyzeState]);
  const isIssueDetectionInProgress = issueDetectionPhase === 'starting' || issueDetectionPhase === 'running';
  const hasOlderTraces = traceState.status === 'empty' && traceState.hasOlderTraces;
  const yearRange = traceState.status === 'ready' ? traceState.yearRange : undefined;
  const activeTraceTimeLabel = yearRange ? 'LAST_YEAR' : hasOlderTraces ? 'ALL' : 'LAST_30_DAYS';
  const tracesRoute = useMemo(() => {
    const searchParams = new URLSearchParams(search);
    searchParams.set('startTimeLabel', activeTraceTimeLabel);
    searchParams.delete('startTime');
    searchParams.delete('endTime');
    searchParams.delete('page');
    return `${Routes.getExperimentPageTabRoute(experimentId, ExperimentPageTabName.Traces)}?${searchParams.toString()}`;
  }, [activeTraceTimeLabel, experimentId, search]);
  const showTracingOnboarding = traceState.status === 'empty' && !hasOlderTraces;
  const hasTraces = traceState.status === 'ready' || hasOlderTraces;
  const issueDetectionTraces = useDetectionTraceIds(experimentId, isIssueDetectionModalOpen);
  const scorersRoute = Routes.getExperimentPageTabRoute(experimentId, ExperimentPageTabName.Judges);
  const qualityDashboardRoute = generatePath(RoutePaths.experimentPageTabDashboard, {
    experimentId,
    overviewTab: OverviewTab.Quality,
  });

  const traceCaption = yearRange ? (
    <FormattedMessage defaultMessage="traces in last year" description="Trace stage caption for the previous year" />
  ) : (
    <FormattedMessage defaultMessage="traces" description="Trace step caption" />
  );
  const issueCaption = <FormattedMessage defaultMessage="issues" description="Analyze step caption" />;

  const defaultTraceDescription = (
    <FormattedMessage
      defaultMessage="Capture inputs, tool calls, latency, and cost to understand how your agent behaves."
      description="Trace step description"
    />
  );
  const tracingOnboardingDescription = (
    <FormattedMessage
      defaultMessage="Start tracing your agent with one command to send traces to MLflow."
      description="Tracing quick setup explanation"
    />
  );
  const tracePresentation = (() => {
    switch (traceState.status) {
      case 'warehouse-required':
        return {
          description: (
            <FormattedMessage
              defaultMessage="A SQL warehouse is required to load trace activity. Select or create one from the sidebar."
              description="Trace step SQL warehouse required state description"
            />
          ),
        };
      case 'permission-denied':
        return {
          description: (
            <FormattedMessage
              defaultMessage="You don't have permission to view trace activity. Ask an experiment owner for access."
              description="Trace step permission denied state description"
            />
          ),
        };
      case 'error':
        return {
          description: (
            <FormattedMessage
              defaultMessage="We couldn't load trace activity. Try again."
              description="Trace step error state description"
            />
          ),
          action: (
            <Button componentId="mlflow.genai-overview.retry-traces" size="small" onClick={retryTraceQuery}>
              <FormattedMessage defaultMessage="Retry" description="Retry loading trace activity action" />
            </Button>
          ),
        };
      case 'empty':
        return hasOlderTraces
          ? {
              description: (
                <FormattedMessage
                  defaultMessage="No traces in the last year."
                  description="The experiment has older traces"
                />
              ),
              action: (
                <Button
                  componentId="mlflow.genai-overview.view-all-traces"
                  size="small"
                  onClick={() => navigate(tracesRoute)}
                >
                  <FormattedMessage
                    defaultMessage="View all traces"
                    description="Open the Traces tab without a start time"
                  />
                </Button>
              ),
            }
          : { description: defaultTraceDescription };
      case 'loading':
      case 'ready':
      case 'unavailable':
        return { description: defaultTraceDescription };
    }
  })();
  const askAssistant = async (prompt: string, chartContext?: GenAIOverviewChartContext) => {
    if (!canUseAssistant) return 'unavailable' as const;
    try {
      openPanel();
      sendMessageWhenReady(
        chartContext ? `${prompt}\n\n${buildGenAIOverviewChartContextPrompt(experimentId, chartContext)}` : prompt,
      );
      return 'submitted' as const;
    } catch {
      return 'failed' as const;
    }
  };
  const openAssistantWithPrompt = (prompt: string) => {
    openPanel();
    prefillPrompt(prompt);
  };
  const primaryStage = showTracingOnboarding
    ? 'trace'
    : hasTraces
      ? analyzeState.status !== 'completed'
        ? 'analyze'
        : evalState.status !== 'ready'
          ? 'eval'
          : monitorState.status !== 'ready'
            ? 'monitor'
            : undefined
      : undefined;
  const analyzeCardState = useMemo<GenAIOverviewStageStatus>(() => {
    switch (analyzeState.status) {
      case 'loading':
        return { status: 'loading' };
      case 'completed':
        return { status: 'ready', totalCount: analyzeState.issueCount, activity: analyzeState.activity };
      case 'never-run':
        return { status: 'empty', activity: [] };
      case 'error':
        return { status: 'error' };
    }
  }, [analyzeState]);
  const evalCardState = useMemo<GenAIOverviewStageStatus>(() => {
    if (evalState.status === 'loading') return { status: 'loading' };
    if (evalState.status === 'ready') {
      return {
        status: 'ready',
        totalCount: evalState.runCount,
        activity: evalState.scorePoints.map(({ timestampMs }) => ({ timestampMs, count: 1 })),
      };
    }
    if (evalState.status === 'empty') return { status: 'empty', activity: [] };
    return { status: 'error' };
  }, [evalState]);
  const evalRegressionCount = useMemo(() => getEvalRegressionCount(evalState), [evalState]);
  const monitorCardState = useMemo<GenAIOverviewStageStatus>(() => {
    if (monitorState.status === 'loading') return { status: 'loading' };
    if (monitorState.status === 'ready') {
      return { status: 'ready', totalCount: monitorState.onlineScorerCount, activity: [] };
    }
    if (monitorState.status === 'empty') return { status: 'empty', activity: [] };
    return { status: 'error' };
  }, [monitorState]);
  const activeMonitorScorerName = useMemo(() => {
    if (monitorState.status !== 'ready') return undefined;
    if (selectedMonitorScorerName && monitorState.onlineScorerNames.includes(selectedMonitorScorerName)) {
      return selectedMonitorScorerName;
    }
    return (
      monitorState.onlineScorerNames.find((scorerName) =>
        monitorState.trendByScorerName
          ?.get(scorerName)
          ?.some((point) => typeof point.value === 'number' && Number.isFinite(point.value)),
      ) ?? monitorState.onlineScorerNames[0]
    );
  }, [monitorState, selectedMonitorScorerName]);
  const monitorTrendSummary = useMemo(() => {
    if (monitorState.status !== 'ready' || !activeMonitorScorerName) return undefined;
    const points = (monitorState.trendByScorerName?.get(activeMonitorScorerName) ?? [])
      .flatMap((point) =>
        typeof point.value === 'number' && Number.isFinite(point.value)
          ? [{ timestampMs: point.timestampMs, value: point.value }]
          : [],
      )
      .sort((firstPoint, secondPoint) => firstPoint.timestampMs - secondPoint.timestampMs);
    const latestPoint = points[points.length - 1];
    if (!latestPoint) return undefined;
    const values = points.map(({ value }) => value);
    const previousValue = points[points.length - 2]?.value;
    const isFractional = values.every((value) => value >= 0 && value <= 1);
    const delta = previousValue === undefined ? undefined : latestPoint.value - previousValue;
    const valueLabel = isFractional
      ? intl.formatNumber(latestPoint.value, {
          style: 'percent',
          maximumFractionDigits: 1,
        })
      : intl.formatNumber(latestPoint.value, { maximumFractionDigits: 3 });
    const deltaLabel =
      delta === undefined || delta === 0
        ? undefined
        : intl.formatMessage(
            {
              defaultMessage: '{direction} {delta}{unit}',
              description: 'Change from the previous monitoring score shown in the overview',
            },
            {
              direction: delta > 0 ? '↑' : '↓',
              delta: intl.formatNumber(Math.abs(delta) * (isFractional ? 100 : 1), {
                maximumFractionDigits: isFractional ? 1 : 3,
              }),
              unit: isFractional ? 'pt' : '',
            },
          );
    const latestDateLabel = intl.formatDate(latestPoint.timestampMs, {
      month: 'short',
      day: 'numeric',
      year: 'numeric',
      timeZone: 'UTC',
    });
    return { valueLabel, delta, deltaLabel, latestDateLabel };
  }, [activeMonitorScorerName, intl, monitorState]);
  const monitorDashboardAriaLabel =
    activeMonitorScorerName && monitorTrendSummary
      ? intl.formatMessage(
          {
            defaultMessage: 'View dashboard for {scorer}: {value}, last scored {date}',
            description: 'Accessible label for the selected quality monitoring dashboard',
          },
          {
            scorer: activeMonitorScorerName,
            value: monitorTrendSummary.valueLabel,
            date: monitorTrendSummary.latestDateLabel,
          },
        )
      : intl.formatMessage({
          defaultMessage: 'View quality monitoring dashboard',
          description: 'Accessible label for the quality monitoring dashboard',
        });
  const latestIssueDetectionRunRoute =
    analyzeState.status === 'completed'
      ? Routes.getExperimentPageTabRoute(experimentId, ExperimentPageTabName.Issues)
      : undefined;
  const startIssueDetection = () => {
    if (isIssueDetectionEnabled) {
      setIsIssueDetectionModalOpen(true);
    }
  };
  const analyzeAction =
    isIssueDetectionInProgress && !hasExistingIssues ? (
      <Button
        componentId="mlflow.genai-overview.cancel-issue-detection"
        size="small"
        loading={isCancellingIssueDetection}
        onClick={() => {
          if (cancelIssueDetection) void cancelIssueDetection().catch(() => undefined);
        }}
      >
        <FormattedMessage defaultMessage="Cancel" description="Cancel issue detection action" />
      </Button>
    ) : analyzeState.status === 'completed' ? undefined : !isIssueDetectionEnabled ? (
      <Button
        componentId="mlflow.genai-overview.issue-detection-docs"
        size="small"
        icon={<InfoBookIcon css={{ color: theme.colors.textSecondary, transform: 'scale(0.75)' }} />}
        href={ISSUE_DETECTION_DOCS_URL}
        target="_blank"
        rel="noopener noreferrer"
        aria-label={intl.formatMessage({
          defaultMessage: 'Learn more about enabling issue detection',
          description: 'Accessible label for the issue detection documentation button',
        })}
      >
        <FormattedMessage
          defaultMessage="Learn more"
          description="Analyze overview documentation button shown when issue detection is unavailable"
        />
      </Button>
    ) : hasTraces ? (
      <Button
        componentId="mlflow.genai-overview.detect-issues"
        type={primaryStage === 'analyze' ? 'primary' : undefined}
        size="small"
        loading={isIssueDetectionModalOpen && issueDetectionTraces.isFetching}
        onClick={startIssueDetection}
      >
        <FormattedMessage defaultMessage="Detect issues" description="Button to detect issues in traces" />
      </Button>
    ) : undefined;

  if (traceState.status === 'loading') {
    return (
      <main
        css={{
          display: 'flex',
          flex: 1,
          alignItems: 'center',
          justifyContent: 'center',
          overflowY: 'auto',
          padding: `${theme.spacing.sm}px ${theme.spacing.lg}px ${theme.spacing.lg}px`,
        }}
      >
        <Spinner
          label={<FormattedMessage defaultMessage="Loading overview" description="GenAI overview loading state" />}
        />
      </main>
    );
  }

  return (
    <main
      css={{
        display: 'flex',
        flexDirection: 'column',
        flex: 1,
        gap: theme.spacing.lg,
        overflowY: 'auto',
        padding: `${theme.spacing.sm}px ${theme.spacing.lg}px ${theme.spacing.lg}px`,
      }}
    >
      <div
        css={{
          width: '100%',
          maxWidth: 800,
          alignSelf: 'center',
          display: 'flex',
          flexDirection: 'column',
          gap: theme.spacing.xl,
          flex: 1,
          justifyContent: 'center',
        }}
      >
        <section css={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: theme.spacing.md }}>
          <div css={{ display: 'flex', lineHeight: 0 }}>
            <SparkleIcon aria-hidden="true" color="ai" css={{ fontSize: theme.spacing.md }} />
          </div>
          <Typography.Title level={2} withoutMargins>
            {showTracingOnboarding ? (
              <FormattedMessage
                defaultMessage="Send your first trace to MLflow in just a minute"
                description="First trace onboarding title"
              />
            ) : (
              <FormattedMessage
                defaultMessage="Let's improve your agent with MLflow"
                description="GenAI overview title"
              />
            )}
          </Typography.Title>
          {!showTracingOnboarding && canUseAssistant && (
            <GenAIOverviewPromptBox
              chartContext={promptChartContext}
              onClearChartContext={() => setPromptChartContext(undefined)}
              onSubmit={askAssistant}
            />
          )}
        </section>

        <section css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.md }}>
          {!showTracingOnboarding && (
            <div
              css={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: theme.spacing.lg }}
            >
              <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs }}>
                <Typography.Title level={3} withoutMargins>
                  <FormattedMessage
                    defaultMessage="Build a continuous quality loop in 4 steps"
                    description="Quality loop title"
                  />
                </Typography.Title>
                <Typography.Text color="secondary" size="sm">
                  <FormattedMessage
                    defaultMessage="Trace, analyze, evaluate, and monitor your agent as it evolves."
                    description="Quality loop description"
                  />
                </Typography.Text>
              </div>
              <Typography.Link
                componentId="mlflow.genai-overview.quality-loop-docs"
                href="https://mlflow.org/docs/latest/genai/"
                target="_blank"
                rel="noopener noreferrer"
              >
                <FormattedMessage defaultMessage="Learn how it works ↗" description="Quality loop documentation link" />
              </Typography.Link>
            </div>
          )}
          {showTracingOnboarding ? (
            <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.sm }}>
              <div
                css={{
                  overflow: 'hidden',
                  border: `1px solid ${theme.colors.border}`,
                  borderRadius: theme.borders.borderRadiusLg,
                  backgroundColor: theme.colors.backgroundPrimary,
                  boxShadow: theme.shadows.sm,
                }}
              >
                <GenAIOverviewStageCard
                  componentId="mlflow.genai-overview.stage.trace"
                  icon={<ForkHorizontalIcon />}
                  label={<FormattedMessage defaultMessage="1. Trace" description="Trace step" />}
                  caption={traceCaption}
                  description={tracingOnboardingDescription}
                  status={traceState}
                  content={<TracingSetup experimentIds={[experimentId]} />}
                  expanded
                />
              </div>
              <div css={{ display: 'flex', justifyContent: 'flex-end' }}>
                <ManualTracingSetupLink experimentIds={[experimentId]} />
              </div>
              <div
                css={{
                  display: 'flex',
                  flexDirection: 'column',
                  gap: theme.spacing.md,
                  marginTop: theme.spacing.sm,
                  paddingTop: theme.spacing.md,
                  borderTop: `1px solid ${theme.colors.border}`,
                }}
              >
                <Typography.Text color="secondary" size="sm">
                  <FormattedMessage
                    defaultMessage="Unlocks with your first trace"
                    description="Label for overview steps available after the first trace"
                  />
                </Typography.Text>
                <div
                  css={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(3, minmax(0, 1fr))',
                    gap: theme.spacing.lg,
                    '@media (max-width: 800px)': {
                      gridTemplateColumns: 'minmax(0, 1fr)',
                    },
                  }}
                >
                  <GenAIOverviewCompactStageCard
                    icon={<SparkleIcon />}
                    label={<FormattedMessage defaultMessage="2. Analyze" description="Analyze step" />}
                    description={
                      <FormattedMessage
                        defaultMessage="Review real traces to surface failure modes and quality issues worth fixing."
                        description="Analyze step description"
                      />
                    }
                  />
                  <GenAIOverviewCompactStageCard
                    icon={<BeakerIcon />}
                    label={<FormattedMessage defaultMessage="3. Eval / Test" description="Evaluation step" />}
                    description={
                      <FormattedMessage
                        defaultMessage="Turn issues into a regression test and catch them before you ship."
                        description="Evaluation step description"
                      />
                    }
                  />
                  <GenAIOverviewCompactStageCard
                    icon={<ChartLineIcon />}
                    label={<FormattedMessage defaultMessage="4. Monitor" description="Monitor step" />}
                    description={
                      <FormattedMessage
                        defaultMessage="Run scorers on live traffic to catch quality regressions in production."
                        description="Monitor step description"
                      />
                    }
                  />
                </div>
              </div>
            </div>
          ) : (
            <div
              css={{
                display: 'flex',
                flexDirection: 'column',
                overflow: 'visible',
                border: `1px solid ${theme.colors.border}`,
                borderRadius: theme.borders.borderRadiusLg,
                backgroundColor: theme.colors.backgroundPrimary,
                '& > :not(:last-child)': {
                  borderBottom: `1px solid ${theme.colors.border}`,
                },
                '& > article:first-of-type': {
                  borderTopLeftRadius: theme.borders.borderRadiusLg,
                  borderTopRightRadius: theme.borders.borderRadiusLg,
                },
                '& > article:last-of-type': {
                  borderBottomLeftRadius: theme.borders.borderRadiusLg,
                  borderBottomRightRadius: theme.borders.borderRadiusLg,
                },
              }}
            >
              <GenAIOverviewStageCard
                componentId="mlflow.genai-overview.stage.trace"
                icon={<ForkHorizontalIcon />}
                label={<FormattedMessage defaultMessage="Trace" description="Trace step" />}
                caption={traceCaption}
                description={tracePresentation.description}
                status={traceState}
                activityChart={
                  traceState.status === 'ready' ? (
                    <GenAIOverviewTraceActivityChart
                      activity={traceState.activity}
                      yearRange={yearRange}
                      experimentId={experimentId}
                      onAskAssistant={canUseAssistant ? setPromptChartContext : undefined}
                    />
                  ) : undefined
                }
                action={tracePresentation.action}
                artifactHref={tracesRoute}
                artifactLabel={<FormattedMessage defaultMessage="View traces" description="Trace artifacts action" />}
              />
              <div>
                <GenAIOverviewStageCard
                  componentId="mlflow.genai-overview.stage.analyze"
                  icon={<SparkleIcon />}
                  label={<FormattedMessage defaultMessage="Analyze" description="Analyze step" />}
                  caption={issueCaption}
                  description={
                    !isIssueDetectionEnabled && analyzeState.status !== 'completed' ? (
                      <FormattedMessage
                        defaultMessage="Issue detection is not enabled for this MLflow server. Ask an administrator to restart the server with MLFLOW_ENABLE_AI_GATEWAY=true."
                        description="Analyze overview description shown when issue detection is unavailable"
                      />
                    ) : (
                      <FormattedMessage
                        defaultMessage="Review real traces to surface failure modes and quality issues worth fixing."
                        description="Analyze step description"
                      />
                    )
                  }
                  status={analyzeCardState}
                  verticalPadding={
                    !isIssueDetectionEnabled && analyzeState.status !== 'completed' ? 'spacious' : undefined
                  }
                  headline={
                    analyzeState.status === 'completed' ? (
                      <>
                        <span>{analyzeState.issueCount.toLocaleString()}</span>
                        {analyzeState.issuesCreatedInLastSevenDays > 0 && (
                          <Typography.Text size="sm" color="error">
                            <FormattedMessage
                              defaultMessage="+{count, plural, one {# issue} other {# issues}}"
                              description="Number of issues created in the last seven days"
                              values={{ count: analyzeState.issuesCreatedInLastSevenDays }}
                            />
                          </Typography.Text>
                        )}
                      </>
                    ) : undefined
                  }
                  recommended={primaryStage === 'analyze'}
                  activityChart={
                    analyzeState.status === 'completed' && latestIssueDetectionRunRoute ? (
                      <GenAIOverviewIssueSeverityChart
                        activity={analyzeState.activity}
                        onAskAssistant={canUseAssistant ? setPromptChartContext : undefined}
                        issuesRoute={latestIssueDetectionRunRoute}
                      />
                    ) : undefined
                  }
                  action={analyzeAction}
                  artifactHref={latestIssueDetectionRunRoute}
                  artifactLabel={
                    isExperimentIssuesTabEnabled ? (
                      <FormattedMessage defaultMessage="View issues" description="Action to view detected issues" />
                    ) : (
                      <FormattedMessage
                        defaultMessage="View latest results"
                        description="Action to view the latest issue detection results"
                      />
                    )
                  }
                />
                <GenAIOverviewStaleIssueDetectionAlert
                  experimentId={experimentId}
                  state={staleIssueDetectionState}
                  issueDetectionPhase={issueDetectionPhase}
                  canStartDetection={canStartIssueDetection}
                  onDetectNewIssues={startIssueDetection}
                />
                {cancelIssueDetectionError && (
                  <div css={{ padding: `0 ${theme.spacing.lg}px ${theme.spacing.md}px` }}>
                    <Alert
                      componentId="mlflow.genai-overview.cancel-issue-detection-error"
                      type="error"
                      closable={false}
                      message={
                        <FormattedMessage
                          defaultMessage="Unable to cancel issue detection"
                          description="Issue detection cancellation error shown on the GenAI overview"
                        />
                      }
                      description={cancelIssueDetectionError.message}
                    />
                  </div>
                )}
                {isIssueDetectionModalOpen && issueDetectionTraces.error && (
                  <div css={{ padding: `0 ${theme.spacing.lg}px ${theme.spacing.md}px` }}>
                    <Alert
                      componentId="mlflow.genai-overview.issue-detection-traces-error"
                      type="error"
                      closable
                      closeIconLabel={intl.formatMessage({
                        defaultMessage: 'Dismiss trace loading error',
                        description: 'Accessible label for dismissing the issue detection trace loading error',
                      })}
                      onClose={() => setIsIssueDetectionModalOpen(false)}
                      message={
                        <FormattedMessage
                          defaultMessage="Unable to load traces for issue detection"
                          description="Issue detection trace loading error shown on the GenAI overview"
                        />
                      }
                      description={issueDetectionTraces.error.message}
                    />
                  </div>
                )}
              </div>
              <GenAIOverviewStageCard
                componentId="mlflow.genai-overview.stage.eval"
                icon={<BeakerIcon />}
                label={<FormattedMessage defaultMessage="Eval/Test" description="Evaluation step" />}
                caption={<FormattedMessage defaultMessage="eval runs" description="Evaluation step caption" />}
                description={
                  <FormattedMessage
                    defaultMessage="Turn issues into a regression test and catch them before you ship."
                    description="Evaluation step description"
                  />
                }
                status={evalCardState}
                headline={
                  evalState.status === 'ready' ? (
                    <>
                      <span>{evalState.runCount.toLocaleString()}</span>
                      {evalRegressionCount > 0 && (
                        <Typography.Text size="sm" color="error">
                          <FormattedMessage
                            defaultMessage="↓ {count, plural, one {# regression} other {# regressions}}"
                            description="Number of evaluation scores that regressed beyond the overview margin"
                            values={{ count: evalRegressionCount }}
                          />
                        </Typography.Text>
                      )}
                    </>
                  ) : undefined
                }
                recommended={primaryStage === 'eval'}
                activityChart={
                  evalState.status === 'ready' ? (
                    <GenAIOverviewEvalScoresChart
                      experimentId={experimentId}
                      assessmentScoreNames={evalState.assessmentScoreNames}
                      scorePoints={evalState.scorePoints}
                      onAskAssistant={canUseAssistant ? setPromptChartContext : undefined}
                    />
                  ) : undefined
                }
                action={
                  evalState.status === 'empty' && canUseAssistant ? (
                    <Button
                      componentId="mlflow.genai-overview.setup-eval"
                      type={primaryStage === 'eval' ? 'primary' : undefined}
                      size="small"
                      onClick={() => openAssistantWithPrompt(GENAI_OVERVIEW_EVAL_SETUP_PROMPT)}
                    >
                      <FormattedMessage defaultMessage="Set up eval" description="Action to set up an evaluation" />
                    </Button>
                  ) : undefined
                }
                artifactHref={
                  evalState.status === 'ready'
                    ? Routes.getExperimentPageTabRoute(experimentId, ExperimentPageTabName.EvaluationRuns)
                    : undefined
                }
                artifactLabel={
                  <FormattedMessage defaultMessage="View eval runs" description="Evaluation runs action" />
                }
              />
              <GenAIOverviewStageCard
                componentId="mlflow.genai-overview.stage.monitor"
                icon={<ChartLineIcon />}
                label={<FormattedMessage defaultMessage="Monitor" description="Monitor step" />}
                headline={
                  monitorState.status === 'ready' && monitorState.isTrendLoading ? (
                    <Spinner size="small" />
                  ) : (
                    <>
                      <span>{monitorTrendSummary?.valueLabel ?? '—'}</span>
                      {monitorTrendSummary?.deltaLabel && monitorTrendSummary.delta !== undefined && (
                        <Typography.Text size="sm" color={monitorTrendSummary.delta > 0 ? 'success' : 'error'}>
                          {monitorTrendSummary.deltaLabel}
                        </Typography.Text>
                      )}
                    </>
                  )
                }
                caption={intl.formatMessage({
                  defaultMessage: 'online scorers',
                  description: 'Monitor step caption before a scorer is selected',
                })}
                captionControl={
                  activeMonitorScorerName ? (
                    <div
                      css={{
                        display: 'flex',
                        flexDirection: 'column',
                        alignItems: 'flex-start',
                        gap: theme.spacing.xs,
                      }}
                    >
                      <GenAIOverviewMonitorScorerSelector
                        scorerNames={monitorState.status === 'ready' ? monitorState.onlineScorerNames : []}
                        activeScorerName={activeMonitorScorerName}
                        onScorerNameChange={setSelectedMonitorScorerName}
                      />
                      {monitorTrendSummary && (
                        <Typography.Text color="secondary" size="sm">
                          <FormattedMessage
                            defaultMessage="Last scored {date}"
                            description="Date of the latest online monitoring score"
                            values={{ date: monitorTrendSummary.latestDateLabel }}
                          />
                        </Typography.Text>
                      )}
                    </div>
                  ) : undefined
                }
                description={
                  <FormattedMessage
                    defaultMessage="Run scorers on live traffic to catch quality regressions in production."
                    description="Monitor step description"
                  />
                }
                status={monitorCardState}
                recommended={primaryStage === 'monitor'}
                activityChart={
                  monitorState.status === 'ready' ? (
                    <GenAIOverviewMonitorTrendChart
                      dashboardRoute={qualityDashboardRoute}
                      trendByScorerName={monitorState.trendByScorerName ?? new Map()}
                      isLoading={monitorState.isTrendLoading}
                      activeScorerName={activeMonitorScorerName}
                      onAskAssistant={canUseAssistant ? setPromptChartContext : undefined}
                    />
                  ) : undefined
                }
                action={
                  monitorState.status !== 'ready' ? (
                    <Button
                      componentId="mlflow.genai-overview.add-monitor"
                      type={primaryStage === 'monitor' ? 'primary' : undefined}
                      size="small"
                      onClick={() => navigate(scorersRoute)}
                    >
                      <FormattedMessage defaultMessage="Add monitor" description="Monitor setup action" />
                    </Button>
                  ) : undefined
                }
                artifactHref={monitorState.status === 'ready' ? qualityDashboardRoute : undefined}
                artifactLabel={
                  <FormattedMessage
                    defaultMessage="View dashboard"
                    description="Action to view the quality monitoring dashboard"
                  />
                }
                artifactAriaLabel={monitorDashboardAriaLabel}
              />
            </div>
          )}
        </section>
      </div>
      {isIssueDetectionModalOpen && issueDetectionTraces.data && (
        <IssueDetectionModal
          experimentId={experimentId}
          onClose={() => setIsIssueDetectionModalOpen(false)}
          availableTraceIds={issueDetectionTraces.data}
        />
      )}
    </main>
  );
};

export default ExperimentGenAIJourneyOverviewPage;
