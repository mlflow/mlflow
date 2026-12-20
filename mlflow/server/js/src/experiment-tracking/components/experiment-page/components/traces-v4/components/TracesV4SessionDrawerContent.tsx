import {
  Fragment,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type MutableRefObject,
  type ReactNode,
} from 'react';
import {
  ApplyDesignSystemContextOverrides,
  Button,
  DangerIcon,
  DropdownMenu,
  GenericSkeleton,
  importantify,
  ListIcon,
  ParagraphSkeleton,
  RefreshIcon,
  SlidersIcon,
  SpeechBubbleIcon,
  TitleSkeleton,
  TokenIcon,
  Tooltip,
  Typography,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { FormattedMessage, useIntl, type IntlShape } from '@databricks/i18n';
import {
  AssessmentSchemaContextProvider,
  AssessmentsPane,
  formatCostUSD,
  getModelTraceId,
  getTraceCost,
  getTraceTokenUsage,
  isEvaluatingTracesInDetailsViewEnabled,
  isSessionLevelAssessment,
  isV3ModelTraceInfo,
  ModelTraceExplorerResizablePane,
  ModelTraceExplorerUpdateTraceContextProvider,
  shouldEnableAssessmentsInSessions,
  SingleChatTurnAssessments,
  SingleChatTurnMessages,
  type ModelTrace,
  type ModelTraceInfoV3,
} from '@databricks/web-shared/model-trace-explorer';
import {
  ModelTraceExplorerContentExpansionProvider,
  useModelTraceExplorerContentExpansion,
} from '@databricks/web-shared/model-trace-explorer/ModelTraceExplorerContentExpansionContext';
// Not re-exported from the model-trace-explorer barrel in OSS — import from their modules.
import { AssessmentPaneToggle } from '@databricks/web-shared/model-trace-explorer/v2/assessments-pane/AssessmentPaneToggle';
import {
  ModelTraceExplorerViewStateProvider,
  useModelTraceExplorerViewState,
} from '@databricks/web-shared/model-trace-explorer/v2/ModelTraceExplorerViewStateContext';
import { formatTraceDuration } from '@databricks/web-shared/traces-table';
import { useGetTraces } from '@databricks/web-shared/genai-traces-table';
import { CopyActionButton } from '@databricks/web-shared/copy';
import { useRegisterAssistantContext } from '@mlflow/mlflow/src/assistant';
import { ExperimentSingleChatSessionMetrics } from '@mlflow/mlflow/src/experiment-tracking/pages/experiment-chat-sessions/single-chat-view/ExperimentSingleChatSessionMetrics';
import { SessionRunJudgesContextProvider } from '@mlflow/mlflow/src/experiment-tracking/pages/experiment-chat-sessions/single-chat-view/ExperimentSingleChatSessionScoreResults';
import {
  useExperimentSingleChatMetrics,
  type ExperimentSingleChatMetrics,
} from '@mlflow/mlflow/src/experiment-tracking/pages/experiment-chat-sessions/single-chat-view/useExperimentSingleChatMetrics';
import { getTrace as getTraceV3 } from '@mlflow/mlflow/src/experiment-tracking/utils/TraceUtils';
import { ExperimentSingleChatIcon } from '@mlflow/mlflow/src/experiment-tracking/pages/experiment-chat-sessions/single-chat-view/ExperimentSingleChatIcon';

import type { SessionHierarchyGroup } from '../utils/sessionHierarchy';
import { useTracesV4SessionTurns } from '../hooks/useTracesV4SessionTurns';

type TurnMetric = 'timestamp' | 'duration' | 'tokens' | 'cost';

interface TurnMetricDisplay {
  key: TurnMetric;
  value: string;
  title: string;
  icon?: ReactNode;
}

const TURN_METRIC_OPTIONS = ['timestamp', 'duration', 'tokens', 'cost'] as const satisfies readonly TurnMetric[];

const scrollTurnIntoView = (turn: HTMLDivElement | undefined, behavior: ScrollBehavior) => {
  const scrollContainer = turn?.parentElement;
  if (turn && scrollContainer) {
    const offset = turn.getBoundingClientRect().top - scrollContainer.getBoundingClientRect().top;
    scrollContainer.scrollTo({ top: scrollContainer.scrollTop + offset, behavior });
  }
};

const getTurnMetricLabel = (metric: TurnMetric, intl: IntlShape): string => {
  switch (metric) {
    case 'timestamp':
      return intl.formatMessage({ defaultMessage: 'Timestamp', description: 'Session turn metric option' });
    case 'duration':
      return intl.formatMessage({ defaultMessage: 'Duration', description: 'Session turn metric option' });
    case 'tokens':
      return intl.formatMessage({ defaultMessage: 'Total tokens', description: 'Session turn metric option' });
    case 'cost':
      return intl.formatMessage({ defaultMessage: 'Estimated LLM cost', description: 'Session turn metric option' });
  }
};

const SessionTurnDisplaySettings = ({
  visibleMetrics,
  setVisibleMetrics,
  onRefreshSession,
}: {
  visibleMetrics: TurnMetric[];
  setVisibleMetrics: (metrics: TurnMetric[]) => void;
  onRefreshSession: () => void;
}) => {
  const intl = useIntl();
  const settingsLabel = intl.formatMessage({
    defaultMessage: 'Turn display settings',
    description: 'Accessible label for session turn display settings button',
  });
  const selectedMetricSet = new Set(visibleMetrics);

  return (
    <ApplyDesignSystemContextOverrides getPopupContainer={() => document.body}>
      <DropdownMenu.Root>
        <Tooltip componentId="mlflow.traces-v4.session-turn-settings-tooltip" content={settingsLabel}>
          <DropdownMenu.Trigger asChild aria-label={settingsLabel}>
            <Button
              componentId="mlflow.traces-v4.session-turn-settings"
              icon={<SlidersIcon />}
              size="small"
              aria-label={settingsLabel}
            />
          </DropdownMenu.Trigger>
        </Tooltip>
        <DropdownMenu.Content align="end">
          <DropdownMenu.Sub>
            <DropdownMenu.SubTrigger>
              <DropdownMenu.IconWrapper>
                <ListIcon />
              </DropdownMenu.IconWrapper>
              {intl.formatMessage({
                defaultMessage: 'Display metric types',
                description: 'Session turn settings submenu for visible metrics',
              })}
            </DropdownMenu.SubTrigger>
            <DropdownMenu.SubContent>
              {TURN_METRIC_OPTIONS.map((metric) => (
                <DropdownMenu.CheckboxItem
                  key={metric}
                  componentId="mlflow.traces-v4.session-toggle-turn-metric"
                  checked={visibleMetrics.includes(metric)}
                  onSelect={(event) => event.preventDefault()}
                  onCheckedChange={(checked) => {
                    setVisibleMetrics(
                      TURN_METRIC_OPTIONS.filter((option) =>
                        option === metric ? checked : selectedMetricSet.has(option),
                      ),
                    );
                  }}
                >
                  <DropdownMenu.ItemIndicator />
                  {getTurnMetricLabel(metric, intl)}
                </DropdownMenu.CheckboxItem>
              ))}
            </DropdownMenu.SubContent>
          </DropdownMenu.Sub>
          <DropdownMenu.Separator />
          <DropdownMenu.Item componentId="mlflow.traces-v4.session-refresh" onSelect={onRefreshSession}>
            <DropdownMenu.IconWrapper>
              <RefreshIcon />
            </DropdownMenu.IconWrapper>
            {intl.formatMessage({
              defaultMessage: 'Refresh session',
              description: 'Action to refresh all turns in the open trace session',
            })}
          </DropdownMenu.Item>
        </DropdownMenu.Content>
      </DropdownMenu.Root>
    </ApplyDesignSystemContextOverrides>
  );
};

const SessionTurnMetrics = ({ trace, visibleMetrics }: { trace: ModelTrace; visibleMetrics: TurnMetric[] }) => {
  const intl = useIntl();
  const { theme } = useDesignSystemTheme();
  const info = isV3ModelTraceInfo(trace.info) ? trace.info : undefined;
  if (!info) {
    return null;
  }

  const duration = info.execution_duration
    ? (formatTraceDuration(info.execution_duration) ?? info.execution_duration)
    : undefined;
  const totalTokens = getTraceTokenUsage(info)?.total_tokens;
  const totalCost = getTraceCost(info)?.total_cost;
  const metrics = visibleMetrics.flatMap<TurnMetricDisplay>((metric) => {
    switch (metric) {
      case 'timestamp':
        return [];
      case 'duration':
        return duration
          ? [{ key: metric, value: duration, title: getTurnMetricLabel(metric, intl), icon: undefined }]
          : [];
      case 'tokens':
        return typeof totalTokens === 'number'
          ? [
              {
                key: metric,
                value: intl.formatNumber(totalTokens, { notation: 'compact', maximumFractionDigits: 1 }),
                title: intl.formatMessage(
                  { defaultMessage: '{count} total tokens', description: 'Tooltip for a session turn token count' },
                  { count: totalTokens },
                ),
                icon: <TokenIcon />,
              },
            ]
          : [];
      case 'cost':
        return typeof totalCost === 'number'
          ? [
              {
                key: metric,
                value: formatCostUSD(totalCost),
                title: getTurnMetricLabel(metric, intl),
                icon: undefined,
              },
            ]
          : [];
    }
    return [];
  });

  if (metrics.length === 0) {
    return null;
  }

  return (
    <div css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.sm, minWidth: 0 }}>
      {metrics.map((metric) => (
        <Fragment key={metric.key}>
          <Tooltip componentId="mlflow.traces-v4.session-turn-metric-tooltip" content={metric.title}>
            <Typography.Text
              size="sm"
              color="secondary"
              css={{ display: 'inline-flex', alignItems: 'center', gap: 2, whiteSpace: 'nowrap' }}
            >
              {metric.icon}
              {metric.value}
            </Typography.Text>
          </Tooltip>
        </Fragment>
      ))}
    </div>
  );
};

const SessionTurnsPane = ({
  traces,
  selectedTurnIndex,
  setSelectedTurnIndex,
  chatRefs,
  onRefreshSession,
  pagingControls,
  hasUnloadedTurns,
}: {
  pagingControls?: ReactNode;
  hasUnloadedTurns?: boolean;
  traces: ModelTrace[];
  selectedTurnIndex: number | null;
  setSelectedTurnIndex: (turnIndex: number | null) => void;
  chatRefs: MutableRefObject<Record<string, HTMLDivElement>>;
  onRefreshSession: () => void;
}) => {
  const intl = useIntl();
  const { theme } = useDesignSystemTheme();
  const [visibleMetrics, setVisibleMetrics] = useState<TurnMetric[]>([...TURN_METRIC_OPTIONS]);
  const scrollToTrace = useCallback(
    (trace: ModelTrace) => {
      scrollTurnIntoView(chatRefs.current[getModelTraceId(trace)], 'smooth');
    },
    [chatRefs],
  );

  return (
    <div
      css={{
        display: 'flex',
        flexDirection: 'column',
        flex: 1,
        width: '100%',
        minWidth: 0,
        minHeight: 0,
        borderRight: `1px solid ${theme.colors.border}`,
        overflow: 'hidden',
      }}
    >
      <div
        css={{
          padding: `${theme.spacing.xs}px ${theme.spacing.sm}px`,
          paddingBottom: 3,
          boxSizing: 'border-box',
          minHeight: theme.spacing.xl + 2 * theme.spacing.sm,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: theme.spacing.xs,
        }}
      >
        <div css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.sm }}>
          <Typography.Text bold>
            <FormattedMessage defaultMessage="Turns" description="Header for turns in the trace session drawer" />
          </Typography.Text>
          <Typography.Text size="sm" color="secondary">
            {hasUnloadedTurns ? (
              <FormattedMessage
                defaultMessage="{count, plural, one {# turn loaded} other {# turns loaded}}"
                description="Turn count when only part of a trace session is loaded"
                values={{ count: traces.length }}
              />
            ) : (
              <FormattedMessage
                defaultMessage="{count, plural, one {# turn} other {# turns}}"
                description="Turn count shown beside the turns pane title"
                values={{ count: traces.length }}
              />
            )}
          </Typography.Text>
        </div>
        <SessionTurnDisplaySettings
          visibleMetrics={visibleMetrics}
          setVisibleMetrics={setVisibleMetrics}
          onRefreshSession={onRefreshSession}
        />
      </div>
      {pagingControls}
      <div css={{ minHeight: 0, overflowY: 'auto' }}>
        {traces.map((trace, index) => {
          const info = isV3ModelTraceInfo(trace.info) ? trace.info : undefined;
          const requestTime = info?.request_time ? Date.parse(info.request_time) : Number.NaN;
          return (
            <div
              key={getModelTraceId(trace)}
              css={{
                display: 'flex',
                gap: theme.spacing.sm,
                position: 'relative',
                minHeight: 64,
                backgroundColor:
                  selectedTurnIndex === index ? theme.colors.actionDefaultBackgroundHover : 'transparent',
                padding: `${theme.spacing.sm}px ${theme.spacing.md}px`,
                boxSizing: 'border-box',
                cursor: 'pointer',
                ':hover': { backgroundColor: theme.colors.actionDefaultBackgroundHover },
                ':active': { backgroundColor: theme.colors.actionDefaultBackgroundPress },
                '::before': {
                  content: '""',
                  position: 'absolute',
                  left: theme.spacing.md + theme.general.iconSize / 2,
                  top: index === 0 ? theme.spacing.sm + theme.general.iconSize / 2 : 0,
                  bottom:
                    index === traces.length - 1 ? `calc(100% - ${theme.spacing.sm + theme.general.iconSize / 2}px)` : 0,
                  width: 1,
                  backgroundColor: theme.colors.branded.ai.gradientStart,
                },
              }}
              onClick={() => {
                setSelectedTurnIndex(index);
                scrollToTrace(trace);
              }}
              onMouseEnter={() => setSelectedTurnIndex(index)}
            >
              <div css={{ position: 'relative', zIndex: 1 }}>
                <ExperimentSingleChatIcon />
              </div>
              <div css={{ display: 'flex', flexDirection: 'column', minWidth: 0, flex: 1 }}>
                <div css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.sm, minWidth: 0 }}>
                  <Typography.Text bold css={{ whiteSpace: 'nowrap' }}>
                    <FormattedMessage
                      defaultMessage="Turn {turnNumber}"
                      description="Label for a turn in the session navigation pane"
                      values={{ turnNumber: index + 1 }}
                    />
                  </Typography.Text>
                  {visibleMetrics.includes('timestamp') && !Number.isNaN(requestTime) && (
                    <Typography.Text
                      size="sm"
                      color="secondary"
                      ellipsis
                      css={{ minWidth: 0, marginLeft: 'auto', textAlign: 'right' }}
                    >
                      {intl.formatDate(requestTime, {
                        month: '2-digit',
                        day: '2-digit',
                        hour: 'numeric',
                        minute: '2-digit',
                      })}
                    </Typography.Text>
                  )}
                </div>
                <div
                  css={{
                    display: 'flex',
                    marginTop: theme.spacing.sm,
                  }}
                >
                  <SessionTurnMetrics trace={trace} visibleMetrics={visibleMetrics} />
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};

const SessionConversation = ({
  traces,
  selectedTurnIndex,
  setSelectedTurnIndex,
  onViewTrace,
  chatRefs,
  getAssessmentTitle,
  pendingTraceIds,
}: {
  traces: ModelTrace[];
  selectedTurnIndex: number | null;
  setSelectedTurnIndex: (turnIndex: number | null) => void;
  onViewTrace: (trace: ModelTrace) => void;
  chatRefs: MutableRefObject<Record<string, HTMLDivElement>>;
  getAssessmentTitle: (assessmentName: string) => string;
  pendingTraceIds?: ReadonlySet<string>;
}) => {
  const { theme } = useDesignSystemTheme();
  const assessmentsEnabled = shouldEnableAssessmentsInSessions();
  return (
    <div
      css={{
        display: 'flex',
        flexDirection: 'column',
        flex: 1,
        minWidth: 0,
        minHeight: 0,
        overflowY: 'auto',
      }}
    >
      {traces.map((trace, index) => {
        const isActive = selectedTurnIndex === index;
        const traceId = getModelTraceId(trace);
        return (
          <div
            ref={(element) => {
              if (element) {
                chatRefs.current[traceId] = element;
              }
            }}
            key={traceId}
            css={{
              display: 'flex',
              position: 'relative',
              padding: theme.spacing.md,
              margin: `${theme.spacing.sm}px ${theme.spacing.sm}px 0`,
              borderRadius: theme.borders.borderRadiusMd,
              backgroundColor: isActive ? theme.colors.actionDefaultBackgroundHover : 'transparent',
              ':hover': { backgroundColor: theme.colors.actionDefaultBackgroundHover },
            }}
            onMouseEnter={() => setSelectedTurnIndex(index)}
          >
            <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.sm, flex: 1, minWidth: 0 }}>
              <div css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.sm }}>
                <Typography.Text bold>
                  <FormattedMessage
                    defaultMessage="Turn {turnNumber}"
                    description="Label for a single turn within an experiment chat session"
                    values={{ turnNumber: index + 1 }}
                  />
                </Typography.Text>
                {assessmentsEnabled && (
                  <div
                    css={{
                      flex: 1,
                      minWidth: 0,
                      '& > div': { marginTop: 0 },
                    }}
                  >
                    <SingleChatTurnAssessments trace={trace} getAssessmentTitle={getAssessmentTitle} />
                  </div>
                )}
                {!assessmentsEnabled && <div css={{ flex: 1 }} />}
                <Button
                  componentId="mlflow.traces-v4.session-view-trace"
                  size="small"
                  color="primary"
                  css={[
                    { visibility: isActive ? 'visible' : 'hidden' },
                    importantify({ backgroundColor: theme.colors.backgroundPrimary }),
                  ]}
                  onClick={() => onViewTrace(trace)}
                >
                  <FormattedMessage
                    defaultMessage="View full trace"
                    description="Button to view a full trace within a chat session"
                  />
                </Button>
              </div>
              {pendingTraceIds?.has(traceId) ? (
                <ParagraphSkeleton
                  seed={`session-turn-${traceId}`}
                  label={
                    <FormattedMessage
                      defaultMessage="Loading turn messages"
                      description="Accessible label for the placeholder shown while a session turn's messages load"
                    />
                  }
                />
              ) : (
                <SingleChatTurnMessages trace={trace} />
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
};

const SessionAssessmentsTitle = () => (
  <Typography.Title level={3} withoutMargins css={{ flexShrink: 0 }}>
    <FormattedMessage defaultMessage="Session assessments" description="Title for the session-level assessments pane" />
  </Typography.Title>
);

const SessionDrawerLoadingSkeleton = () => {
  const { theme } = useDesignSystemTheme();
  return (
    <div css={{ display: 'flex', flex: 1, minWidth: 0, minHeight: 0 }}>
      <div
        css={{
          display: 'flex',
          flexDirection: 'column',
          width: 280,
          flexShrink: 0,
          borderRight: `1px solid ${theme.colors.border}`,
        }}
      >
        <div
          css={{
            minHeight: theme.spacing.xl + 2 * theme.spacing.sm,
            display: 'flex',
            alignItems: 'center',
            padding: `${theme.spacing.xs}px ${theme.spacing.sm}px`,
          }}
        >
          <TitleSkeleton css={{ width: '35%' }} />
        </div>
        <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.sm, padding: theme.spacing.md }}>
          {[60, 75, 68].map((width) => (
            <GenericSkeleton key={width} css={{ width: `${width}%`, height: theme.general.heightBase }} />
          ))}
        </div>
      </div>
      <div css={{ display: 'flex', flexDirection: 'column', flex: 1, minWidth: 0 }}>
        <div
          css={{
            minHeight: theme.spacing.xl + 2 * theme.spacing.sm,
            display: 'flex',
            alignItems: 'center',
            padding: `${theme.spacing.xs}px ${theme.spacing.md}px`,
            borderBottom: `1px solid ${theme.colors.border}`,
          }}
        >
          <TitleSkeleton css={{ width: '25%' }} />
        </div>
        <div
          css={{
            display: 'flex',
            flexDirection: 'column',
            gap: theme.spacing.lg,
            padding: theme.spacing.md,
          }}
        >
          {[0, 1].map((section) => (
            <div key={section} css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.sm, width: '80%' }}>
              <TitleSkeleton css={{ width: '20%' }} />
              <ParagraphSkeleton seed={`session-drawer-${section}`} />
              <ParagraphSkeleton seed={`session-drawer-${section}-messages`} />
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};

const SessionConversationToggleAllButton = () => {
  const expansion = useModelTraceExplorerContentExpansion();
  return (
    <Button
      componentId="mlflow.traces-v4.session-toggle-all-messages"
      size="small"
      disabled={!expansion?.hasExpandableItems}
      onClick={expansion?.toggleAll}
    >
      {expansion?.allExpanded ? (
        <FormattedMessage
          defaultMessage="Collapse all"
          description="Collapse all truncated messages in the session drawer"
        />
      ) : (
        <FormattedMessage
          defaultMessage="Expand all"
          description="Expand all truncated messages in the session drawer"
        />
      )}
    </Button>
  );
};

const SessionConversationPane = ({
  sessionId,
  sessionLabel,
  traces,
  selectedTurnIndex,
  setSelectedTurnIndex,
  onViewTrace,
  chatRefs,
  getAssessmentTitle,
  sessionMetrics,
  hasUnloadedTurns,
  onRefreshSession,
  pendingTraceIds,
}: {
  sessionId: string;
  sessionLabel?: string;
  traces: ModelTrace[];
  sessionMetrics?: ExperimentSingleChatMetrics;
  hasUnloadedTurns?: boolean;
  onRefreshSession: () => void;
  selectedTurnIndex: number | null;
  setSelectedTurnIndex: (turnIndex: number | null) => void;
  onViewTrace: (trace: ModelTrace) => void;
  chatRefs: MutableRefObject<Record<string, HTMLDivElement>>;
  getAssessmentTitle: (assessmentName: string) => string;
  pendingTraceIds?: ReadonlySet<string>;
}) => {
  const { theme } = useDesignSystemTheme();
  const [paneWidth, setPaneWidth] = useState(500);
  const { assessmentsPaneExpanded } = useModelTraceExplorerViewState();
  const firstTrace = traces[0];
  const firstTraceInfo = firstTrace && isV3ModelTraceInfo(firstTrace.info) ? firstTrace.info : undefined;
  const sessionAssessments = useMemo(
    () => firstTraceInfo?.assessments?.filter(isSessionLevelAssessment) ?? [],
    [firstTraceInfo?.assessments],
  );

  const conversationContent = (
    <div css={{ display: 'flex', flexDirection: 'column', flex: 1, minWidth: 0, minHeight: 0, overflow: 'hidden' }}>
      <div
        css={{
          display: 'flex',
          alignItems: 'center',
          gap: theme.spacing.sm,
          minHeight: theme.spacing.xl + 2 * theme.spacing.sm,
          padding: `${theme.spacing.xs}px ${theme.spacing.md}px`,
          boxSizing: 'border-box',
          borderBottom: `1px solid ${theme.colors.border}`,
        }}
      >
        <div css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.xs, flexShrink: 0 }}>
          <span
            css={{
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              width: theme.spacing.xl,
              height: theme.spacing.xl,
              svg: {
                width: theme.typography.fontSizeLg,
                height: theme.typography.fontSizeLg,
              },
            }}
          >
            <SpeechBubbleIcon />
          </span>
          <Typography.Text bold size="lg">
            <FormattedMessage defaultMessage="Session" description="Title for the session conversation pane" />
          </Typography.Text>
        </div>
        <Tooltip componentId="mlflow.traces-v4.session-id-tooltip" content={sessionLabel ?? sessionId}>
          <Typography.Text color="secondary" ellipsis css={{ minWidth: 0 }}>
            {sessionLabel ?? sessionId}
          </Typography.Text>
        </Tooltip>
        {sessionLabel === undefined && (
          <CopyActionButton copyText={sessionId} componentId="mlflow.traces-v4.session-copy-id" />
        )}
        <div css={{ flex: 1 }} />
        <SessionConversationToggleAllButton />
        {sessionLabel === undefined && <AssessmentPaneToggle assessmentCount={sessionAssessments.length} />}
      </div>
      {sessionMetrics && shouldEnableAssessmentsInSessions() && (
        <div css={{ padding: `${theme.spacing.sm}px ${theme.spacing.md}px 0` }}>
          {hasUnloadedTurns && (
            <Typography.Text size="sm" color="secondary">
              <FormattedMessage
                defaultMessage="Metrics for loaded turns"
                description="Scope of the displayed metrics when only part of a trace session is loaded"
              />
            </Typography.Text>
          )}
          <ExperimentSingleChatSessionMetrics chatSessionMetrics={sessionMetrics} />
        </div>
      )}
      <SessionConversation
        traces={traces}
        selectedTurnIndex={selectedTurnIndex}
        setSelectedTurnIndex={setSelectedTurnIndex}
        onViewTrace={onViewTrace}
        chatRefs={chatRefs}
        getAssessmentTitle={getAssessmentTitle}
        pendingTraceIds={pendingTraceIds}
      />
    </div>
  );

  const conversation = (
    <ModelTraceExplorerContentExpansionProvider key={sessionId}>
      {conversationContent}
    </ModelTraceExplorerContentExpansionProvider>
  );
  if (sessionLabel !== undefined || !assessmentsPaneExpanded || !firstTraceInfo) {
    return conversation;
  }

  return (
    <ModelTraceExplorerResizablePane
      initialRatio={0.65}
      paneWidth={paneWidth}
      setPaneWidth={setPaneWidth}
      leftChild={conversation}
      leftMinWidth={160}
      rightChild={
        isEvaluatingTracesInDetailsViewEnabled() ? (
          // Judges can run on the whole session from here, as on the session page.
          <SessionRunJudgesContextProvider onRefreshSession={onRefreshSession} sessionId={sessionId}>
            <AssessmentsPane
              assessments={sessionAssessments}
              traceId={firstTraceInfo.trace_id}
              sessionId={sessionId}
              assessmentsTitleOverride={SessionAssessmentsTitle}
              enableRunScorer
            />
          </SessionRunJudgesContextProvider>
        ) : (
          <AssessmentsPane
            assessments={sessionAssessments}
            traceId={firstTraceInfo.trace_id}
            sessionId={sessionId}
            assessmentsTitleOverride={SessionAssessmentsTitle}
          />
        )
      }
      rightMinWidth={280}
    />
  );
};

export interface TracesV4SessionDrawerContentProps {
  sessionId: string;
  sessionLabel?: string;
  selectedTraceId?: string;
  onRefreshSession: () => void;
  traces: ModelTrace[];
  pendingTraceIds?: ReadonlySet<string>;
  isLoading: boolean;
  error?: unknown;
  getAssessmentTitle: (assessmentName: string) => string;
  onViewTrace: (traceInfo: ModelTraceInfoV3) => void;
  /** Session totals, simulation goal and persona, shown above the conversation. */
  sessionMetrics?: ExperimentSingleChatMetrics;
  pagingControls?: ReactNode;
  hasUnloadedTurns?: boolean;
}

export const TracesV4SessionDrawerContent = ({
  sessionId,
  sessionLabel,
  selectedTraceId,
  onRefreshSession,
  traces,
  pendingTraceIds,
  isLoading,
  error,
  getAssessmentTitle,
  onViewTrace,
  sessionMetrics,
  pagingControls,
  hasUnloadedTurns,
}: TracesV4SessionDrawerContentProps) => {
  const { theme } = useDesignSystemTheme();
  const [selectedTurnId, setSelectedTurnId] = useState<string | null>(null);
  const [turnsPaneWidth, setTurnsPaneWidth] = useState(280);
  const chatRefs = useRef<Record<string, HTMLDivElement>>({});
  const appliedInitialSelectionRef = useRef<string | undefined>(undefined);
  const orderedTraces = useMemo(
    () =>
      [...traces].sort((left, right) => {
        const leftTime = isV3ModelTraceInfo(left.info) ? Date.parse(left.info.request_time) : 0;
        const rightTime = isV3ModelTraceInfo(right.info) ? Date.parse(right.info.request_time) : 0;
        return leftTime - rightTime;
      }),
    [traces],
  );
  const selectedIndex = orderedTraces.findIndex((trace) => getModelTraceId(trace) === selectedTurnId);
  const selectedTurnIndex = selectedIndex < 0 ? null : selectedIndex;
  const setSelectedTurnIndex = (index: number | null) => {
    setSelectedTurnId(index === null ? null : getModelTraceId(orderedTraces[index]));
  };
  useEffect(() => {
    const initialSelectionKey = selectedTraceId ? `${sessionId}:${selectedTraceId}` : undefined;
    if (!selectedTraceId || !initialSelectionKey || appliedInitialSelectionRef.current === initialSelectionKey) {
      return;
    }
    const selectedIndex = orderedTraces.findIndex((trace) => getModelTraceId(trace) === selectedTraceId);
    if (selectedIndex < 0) {
      return;
    }
    appliedInitialSelectionRef.current = initialSelectionKey;
    setSelectedTurnId(selectedTraceId);
    scrollTurnIntoView(chatRefs.current[selectedTraceId], 'auto');
  }, [orderedTraces, selectedTraceId, sessionId]);
  const traceInfoById = useMemo(
    () =>
      new Map(
        orderedTraces.flatMap((trace) =>
          isV3ModelTraceInfo(trace.info) ? [[trace.info.trace_id, trace.info] as const] : [],
        ),
      ),
    [orderedTraces],
  );
  const handleViewTrace = useCallback(
    (trace: ModelTrace) => {
      const traceInfo = traceInfoById.get(getModelTraceId(trace));
      if (traceInfo) {
        onViewTrace(traceInfo);
      }
    },
    [onViewTrace, traceInfoById],
  );

  return (
    <div
      css={{
        height: '100%',
        minHeight: 0,
        display: 'flex',
        flexDirection: 'column',
        marginLeft: -theme.spacing.lg,
        marginRight: -theme.spacing.lg,
      }}
    >
      {isLoading ? (
        <SessionDrawerLoadingSkeleton />
      ) : error ? (
        <div
          css={{
            display: 'flex',
            flex: 1,
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            gap: theme.spacing.md,
          }}
        >
          <DangerIcon css={{ fontSize: 48, color: theme.colors.actionDangerPrimaryBackgroundDefault }} />
          <Typography.Title level={4}>
            <FormattedMessage
              defaultMessage="Failed to load session"
              description="Title shown in the V4 session drawer when the session fails to load"
            />
          </Typography.Title>
          <Button componentId="mlflow.traces-v4.session-load-error.retry" onClick={onRefreshSession}>
            <FormattedMessage
              defaultMessage="Retry"
              description="Button to retry loading a session in the V4 trace drawer"
            />
          </Button>
        </div>
      ) : orderedTraces.length === 0 ? (
        <div
          css={{ display: 'flex', flex: 1, flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }}
        >
          <Typography.Text color="secondary">
            <FormattedMessage
              defaultMessage="No conversation turns found in this session."
              description="Empty state in the V4 session drawer"
            />
          </Typography.Text>
          {pagingControls}
        </div>
      ) : (
        <ModelTraceExplorerResizablePane
          initialRatio={0.25}
          paneWidth={turnsPaneWidth}
          setPaneWidth={setTurnsPaneWidth}
          leftMinWidth={280}
          leftChild={
            <SessionTurnsPane
              traces={orderedTraces}
              selectedTurnIndex={selectedTurnIndex}
              setSelectedTurnIndex={setSelectedTurnIndex}
              chatRefs={chatRefs}
              onRefreshSession={onRefreshSession}
              pagingControls={pagingControls}
              hasUnloadedTurns={hasUnloadedTurns}
            />
          }
          rightMinWidth={320}
          rightChild={
            <ModelTraceExplorerUpdateTraceContextProvider
              modelTraceInfo={orderedTraces[0].info}
              chatSessionId={sessionLabel === undefined ? sessionId : undefined}
            >
              <ModelTraceExplorerViewStateProvider
                key={sessionId}
                modelTrace={orderedTraces[0]}
                assessmentsPaneEnabled
                initialAssessmentsPaneCollapsed
              >
                <SessionConversationPane
                  sessionId={sessionId}
                  sessionLabel={sessionLabel}
                  traces={orderedTraces}
                  selectedTurnIndex={selectedTurnIndex}
                  setSelectedTurnIndex={setSelectedTurnIndex}
                  onViewTrace={handleViewTrace}
                  chatRefs={chatRefs}
                  getAssessmentTitle={getAssessmentTitle}
                  sessionMetrics={sessionMetrics}
                  hasUnloadedTurns={hasUnloadedTurns}
                  onRefreshSession={onRefreshSession}
                  pendingTraceIds={pendingTraceIds}
                />
              </ModelTraceExplorerViewStateProvider>
            </ModelTraceExplorerUpdateTraceContextProvider>
          }
        />
      )}
    </div>
  );
};

export interface TracesV4SessionDrawerBodyProps {
  experimentId: string;
  sessionId: string;
  anchorTime?: string;
  isWaitingForAnchor: boolean;
  hierarchyGroup?: SessionHierarchyGroup;
  /** Turn to select and scroll to when the session opens. */
  selectedTraceId?: string;
  onViewTrace: (traceInfo: ModelTraceInfoV3) => void;
}

const getAssessmentTitle = (assessmentName: string) => assessmentName;

/** Loads a session's turns from the experiment and shows its conversation in the trace drawer. */
export const TracesV4SessionDrawerBody = ({
  experimentId,
  sessionId,
  anchorTime,
  isWaitingForAnchor,
  hierarchyGroup,
  selectedTraceId,
  onViewTrace,
}: TracesV4SessionDrawerBodyProps) => {
  const {
    traces: sortedTraceInfos,
    isLoading: isLoadingTraceInfos,
    older,
    newer,
  } = useTracesV4SessionTurns(experimentId, isWaitingForAnchor ? undefined : sessionId, anchorTime, hierarchyGroup);
  const { refetch: refetchOlder } = older;
  const { refetch: refetchNewer } = newer;
  const {
    data: traces,
    isLoading: isLoadingTraces,
    error: traceError,
    pendingTraceIds,
    invalidateSingleTraceQuery,
  } = useGetTraces(getTraceV3, sortedTraceInfos, { maxConcurrentFetches: 5 });
  const pendingTraceIdSet = useMemo(() => new Set(pendingTraceIds), [pendingTraceIds]);
  const displayTraces = useMemo(() => {
    const loadedTraces = new Map(traces.map((trace) => [getModelTraceId(trace), trace]));
    return sortedTraceInfos.flatMap((traceInfo) => {
      const loadedTrace = loadedTraces.get(traceInfo.trace_id);
      return loadedTrace
        ? [loadedTrace]
        : pendingTraceIdSet.has(traceInfo.trace_id)
          ? [{ info: traceInfo, data: { spans: [] } }]
          : [];
    });
  }, [pendingTraceIdSet, sortedTraceInfos, traces]);
  const refreshSession = useCallback(() => {
    refetchOlder();
    if (anchorTime) {
      refetchNewer();
    }
    sortedTraceInfos.forEach((traceInfo) => invalidateSingleTraceQuery(traceInfo.trace_id));
  }, [anchorTime, invalidateSingleTraceQuery, refetchNewer, refetchOlder, sortedTraceInfos]);
  const sessionMetrics = useExperimentSingleChatMetrics({ traceInfos: sortedTraceInfos });
  useRegisterAssistantContext('sessionId', hierarchyGroup ? undefined : sessionId);

  const assessments = useMemo(
    () => traces.flatMap((trace) => (isV3ModelTraceInfo(trace.info) ? (trace.info.assessments ?? []) : [])),
    [traces],
  );

  return (
    <AssessmentSchemaContextProvider assessments={assessments} experimentId={experimentId}>
      <TracesV4SessionDrawerContent
        sessionId={sessionId}
        sessionLabel={hierarchyGroup?.path.join(' › ')}
        selectedTraceId={selectedTraceId}
        onRefreshSession={refreshSession}
        traces={displayTraces}
        pendingTraceIds={pendingTraceIdSet}
        isLoading={displayTraces.length === 0 && (isWaitingForAnchor || isLoadingTraceInfos || isLoadingTraces)}
        error={displayTraces.length === 0 ? (older.error ?? newer.error ?? traceError) : undefined}
        hasUnloadedTurns={Boolean(
          older.hasNextPage ||
          newer.hasNextPage ||
          older.isError ||
          newer.isError ||
          isLoadingTraceInfos ||
          isLoadingTraces,
        )}
        pagingControls={
          (older.hasNextPage || newer.hasNextPage || (traces.length > 0 && (older.isError || newer.isError))) && (
            <div css={{ display: 'flex', justifyContent: 'center' }}>
              {older.hasNextPage && (
                <Button
                  componentId="mlflow.traces-v4.session-load-older"
                  size="small"
                  loading={older.isFetchingNextPage || (older.isSuccess && isLoadingTraces)}
                  disabled={older.isFetching || isLoadingTraces}
                  onClick={() => older.fetchNextTurnPage()}
                >
                  <FormattedMessage
                    defaultMessage="Load older"
                    description="Load earlier turns in this trace session"
                  />
                </Button>
              )}
              {newer.hasNextPage && (
                <Button
                  componentId="mlflow.traces-v4.session-load-newer"
                  size="small"
                  loading={newer.isFetchingNextPage || (newer.isSuccess && isLoadingTraces)}
                  disabled={newer.isFetching || isLoadingTraces}
                  onClick={() => newer.fetchNextTurnPage()}
                >
                  <FormattedMessage defaultMessage="Load newer" description="Load later turns in this trace session" />
                </Button>
              )}
              {(older.isError || newer.isError) && (
                <Button
                  componentId="mlflow.traces-v4.session-load-more-retry"
                  size="small"
                  disabled={older.isFetching || newer.isFetching}
                  onClick={() => {
                    for (const query of [older, newer]) {
                      if (query.isError && query.data && query.hasNextPage) {
                        void query.fetchNextTurnPage();
                      } else if (query.isError) {
                        void query.refetch();
                      }
                    }
                  }}
                >
                  <FormattedMessage
                    defaultMessage="Retry"
                    description="Retry searching for turns in this trace session"
                  />
                </Button>
              )}
            </div>
          )
        }
        getAssessmentTitle={getAssessmentTitle}
        onViewTrace={onViewTrace}
        sessionMetrics={sessionMetrics}
      />
    </AssessmentSchemaContextProvider>
  );
};
