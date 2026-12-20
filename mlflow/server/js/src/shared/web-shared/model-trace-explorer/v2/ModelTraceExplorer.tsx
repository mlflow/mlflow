import { useEffect, useState } from 'react';
import { ErrorBoundary } from 'react-error-boundary';

import { getLargeTraceDisplaySizeThreshold, shouldBlockLargeTraceDisplay } from '../FeatureUtils';
import type { ModelTrace, ModelTraceComparisonRole } from './ModelTrace.types';
import { getModelTraceId, getModelTraceSize } from './ModelTraceExplorer.utils';
import { ModelTraceExplorerContent } from './ModelTraceExplorerContent';
import { ModelTraceExplorerErrorState } from '../ModelTraceExplorerErrorState';
import { ModelTraceExplorerGenericErrorState } from '../ModelTraceExplorerGenericErrorState';
import { ModelTraceExplorerSkeleton } from '../ModelTraceExplorerSkeleton';
import { ModelTraceExplorerTraceTooLargeView } from '../ModelTraceExplorerTraceTooLargeView';
import { ModelTraceExplorerViewStateProvider, type SelectedSpanRequest } from './ModelTraceExplorerViewStateContext';
import { useGetModelTraceInfo } from '../hooks/useGetModelTraceInfo';
import { useTraceCachedActions } from '../hooks/useTraceCachedActions';

export const ContextProviders = ({ children }: { traceId: string; children: React.ReactNode }): JSX.Element => {
  return <ErrorBoundary fallbackRender={ModelTraceExplorerErrorState}>{children}</ErrorBoundary>;
};

export const ModelTraceExplorerImpl = ({
  modelTrace: initialModelTrace,
  className,
  selectedSpanId,
  selectedSpanRequest,
  onSelectSpan,
  collapseAssessmentPane,
  showLoadingState,
  isSpanContentLoading,
  // Seeds the initial tree-vs-timeline toggle; the AI Gateway opts into timeline (true).
  initialShowTimelineTreeGantt,
  enableGraphView = true,
  comparisonModelTrace,
  comparisonRole,
  showSpanTree = true,
  onShowSpanTreeChange,
  hideAssessments = false,
}: {
  modelTrace: ModelTrace;
  className?: string;
  selectedSpanId?: string;
  selectedSpanRequest?: SelectedSpanRequest;
  onSelectSpan?: (selectedSpanId?: string) => void;
  /**
   * If set to `false`, the assessments pane will be expanded if there are any assessments.
   * If set to `'force-open'`, the assessments pane will be expanded regardless of whether there are any assessments.
   */
  collapseAssessmentPane?: boolean | 'force-open';
  showLoadingState?: boolean;
  isSpanContentLoading?: (spanId: string) => boolean;
  initialShowTimelineTreeGantt?: boolean;
  /**
   * When `false`, the graph view canvas and its toggle button are hidden entirely.
   * Defaults to `true` to preserve existing behavior for all consumers.
   */
  enableGraphView?: boolean;
  comparisonModelTrace?: ModelTrace;
  comparisonRole?: ModelTraceComparisonRole;
  showSpanTree?: boolean;
  onShowSpanTreeChange?: (showSpanTree: boolean) => void;
  hideAssessments?: boolean;
  // Accepted for prop-shape parity with the legacy explorer so the shared entrypoint can forward one
  // prop set to either implementation; the redesigned explorer replaces the summary view and ignores it.
  initialActiveView?: 'summary' | 'detail';
}): JSX.Element => {
  const [modelTrace, setModelTrace] = useState(initialModelTrace);
  const isProgressivelyLoading = Boolean(isSpanContentLoading);
  const [wasProgressivelyLoading, setWasProgressivelyLoading] = useState(isProgressivelyLoading);
  if (wasProgressivelyLoading !== isProgressivelyLoading) {
    // The outline and the complete trace can have the same number of spans.
    setWasProgressivelyLoading(isProgressivelyLoading);
    setModelTrace(initialModelTrace);
  }
  const [forceDisplay, setForceDisplay] = useState(false);
  const traceId = getModelTraceId(initialModelTrace);
  // older traces don't have a size, so we default to 0 to always display them
  const size = getModelTraceSize(initialModelTrace) ?? 0;
  // always displayable if the feature flag is disabled
  const isDisplayable = shouldBlockLargeTraceDisplay() ? size < getLargeTraceDisplaySizeThreshold() : true;
  const spanLength = initialModelTrace.data?.spans?.length ?? 0;
  const [assessmentsPaneEnabled, setAssessmentsPaneEnabled] = useState(traceId.startsWith('tr-'));
  const [isMountingTrace, setIsMountingTrace] = useState(true);

  const { isFetching, refreshTrace, isRefreshingTrace } = useGetModelTraceInfo({
    traceId,
    setModelTrace,
    setAssessmentsPaneEnabled,
    enabled: isDisplayable && !isSpanContentLoading,
  });

  const isTraceInitialLoading = isMountingTrace && isFetching;

  useEffect(() => {
    setModelTrace(initialModelTrace);
    setIsMountingTrace(true);
    // reset the model trace when the traceId changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [traceId, spanLength]);

  useEffect(() => {
    if (isMountingTrace && !isFetching) {
      setIsMountingTrace(false);
    }
  }, [isMountingTrace, isFetching]);

  const resetActionCache = useTraceCachedActions((state) => state.resetCache);

  // Reset the cache each time a trace explorer is mounted
  useEffect(() => {
    resetActionCache();
  }, [resetActionCache]);

  if (!isDisplayable && !forceDisplay) {
    return <ModelTraceExplorerTraceTooLargeView traceId={traceId} setForceDisplay={setForceDisplay} />;
  }

  return (
    <ContextProviders traceId={traceId}>
      <ModelTraceExplorerViewStateProvider
        modelTrace={isProgressivelyLoading ? initialModelTrace : modelTrace}
        selectedSpanIdOnRender={selectedSpanId}
        selectedSpanRequestOnRender={selectedSpanRequest}
        assessmentsPaneEnabled={assessmentsPaneEnabled}
        initialAssessmentsPaneCollapsed={collapseAssessmentPane}
        isTraceInitialLoading={isTraceInitialLoading}
        isSpanContentLoading={isSpanContentLoading}
        initialShowTimelineTreeGantt={initialShowTimelineTreeGantt}
        refreshTrace={refreshTrace}
        isRefreshingTrace={isRefreshingTrace}
        comparisonModelTrace={comparisonModelTrace}
        comparisonRole={comparisonRole}
        hideAssessments={hideAssessments}
      >
        {showLoadingState ? (
          <ModelTraceExplorerSkeleton />
        ) : (
          <ModelTraceExplorerContent
            modelTraceInfo={modelTrace.info}
            className={className}
            selectedSpanId={selectedSpanId}
            isSpanContentLoading={isSpanContentLoading}
            onSelectSpan={onSelectSpan}
            enableGraphView={enableGraphView}
            showSpanTree={showSpanTree}
            onShowSpanTreeChange={onShowSpanTreeChange}
          />
        )}
      </ModelTraceExplorerViewStateProvider>
    </ContextProviders>
  );
};

export const ModelTraceExplorer: typeof ModelTraceExplorerImpl = ModelTraceExplorerImpl;
