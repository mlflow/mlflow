import { isNil } from 'lodash';
// eslint-disable-next-line @typescript-eslint/no-unused-vars
import React, { useCallback, useEffect, useMemo, useState } from 'react';

import {
  Button,
  ChevronLeftIcon,
  ChevronRightIcon,
  GenericSkeleton,
  LinkIcon,
  Modal,
  Notification,
  Tooltip,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { FormattedMessage } from '@databricks/i18n';
import { isV3ModelTraceInfo, isV4TraceId } from '../../model-trace-explorer/ModelTraceExplorer.utils';
import { ModelTraceExplorer } from '../../model-trace-explorer/ModelTraceExplorerEntrypoint';
import { ModelTraceExplorerDrawer } from '../../model-trace-explorer/ModelTraceExplorerDrawerEntrypoint';
import { ModelTraceExplorerSkeleton } from '../../model-trace-explorer/ModelTraceExplorerSkeleton';
import { shouldUseModelTraceExplorerDrawerUI } from '../../model-trace-explorer/FeatureUtils';
import { useModelTraceExplorerContext } from '../../model-trace-explorer/ModelTraceExplorerContext';
import type { ModelTrace } from '../../model-trace-explorer/ModelTrace.types';
import type { SelectedSpanRequest } from '../../model-trace-explorer/v2/ModelTraceExplorerViewStateContext';

import { EvaluationsReviewDetailsHeader } from './EvaluationsReviewDetails';
import { GenAiEvaluationTracesReview } from './GenAiEvaluationTracesReview';
import { GenAITracesTableContext } from '../GenAITracesTableContext';
import { useGenAITracesTableConfig } from '../hooks/useGenAITracesTableConfig';
import type { GetTraceFunction } from '../hooks/useGetTrace';
import { useGetTrace, useGetTraceByFullTraceId } from '../hooks/useGetTrace';
import type {
  AssessmentInfo,
  EvalTraceComparisonEntry,
  RunEvaluationTracesDataEntry,
  SaveAssessmentsQuery,
} from '../types';
import { convertTraceInfoV3ToRunEvalEntry, getSpansLocation, TRACKING_STORE_SPANS_LOCATION } from '../utils/TraceUtils';
import { copyToClipboard } from '../../../../common/utils/copyToClipboard';

const MODAL_SPACING_REM = 4;
const DEFAULT_MODAL_MARGIN_REM = 1;

const evalEntryMatchesEvaluationId = (evaluationId: string, entry?: RunEvaluationTracesDataEntry) => {
  if (isV4TraceId(evaluationId) && entry?.fullTraceId === evaluationId) {
    return true;
  }
  return entry?.evaluationId === evaluationId;
};

export const GenAiEvaluationTracesReviewModal = React.memo(
  // eslint-disable-next-line react-component-name/react-component-name -- TODO(FEINF-4716)
  ({
    experimentId,
    runUuid,
    evaluations,
    selectedEvaluationId,
    onChangeEvaluationId,
    runDisplayName,
    otherRunDisplayName,
    exportToEvalsInstanceEnabled = false,
    assessmentInfos,
    getTrace,
    saveAssessmentsQuery,
    selectedSpanId,
    selectedSpanRequest,
  }: {
    experimentId: string;
    runUuid?: string;
    evaluations: EvalTraceComparisonEntry[];
    selectedEvaluationId: string;
    onChangeEvaluationId: (evaluationId: string | undefined) => void;
    runDisplayName?: string;
    otherRunDisplayName?: string;
    exportToEvalsInstanceEnabled?: boolean;
    assessmentInfos: AssessmentInfo[];
    getTrace?: GetTraceFunction;
    saveAssessmentsQuery?: SaveAssessmentsQuery;
    /** Opens the single-trace view on this span, for a caller that knows which span it means. */
    selectedSpanId?: string;
    /** The latest request to open that span, with evidence excerpts to highlight. */
    selectedSpanRequest?: SelectedSpanRequest;
  }) => {
    const { theme } = useDesignSystemTheme();
    const [showAddToEvaluationDatasetModal, setShowAddToEvaluationDatasetModal] = useState(false);

    const handleClose = useCallback(() => {
      onChangeEvaluationId(undefined);
    }, [onChangeEvaluationId]);

    // The URL always has an evaluation id, so we look in either current or other for the eval.
    const findEval = useCallback(
      (entry: EvalTraceComparisonEntry) =>
        evalEntryMatchesEvaluationId(selectedEvaluationId, entry.currentRunValue) ||
        evalEntryMatchesEvaluationId(selectedEvaluationId, entry.otherRunValue),
      [selectedEvaluationId],
    );

    const previousEvaluationIdx = useMemo(
      () => (evaluations ? evaluations?.findIndex(findEval) - 1 : undefined),
      [evaluations, findEval],
    );
    const isPreviousAvailable = useMemo(
      () => previousEvaluationIdx !== undefined && previousEvaluationIdx >= 0,
      [previousEvaluationIdx],
    );

    const nextEvaluationIdx = useMemo(
      () => (evaluations ? evaluations?.findIndex(findEval) + 1 : undefined),
      [evaluations, findEval],
    );
    const isNextAvailable = useMemo(
      () => nextEvaluationIdx !== undefined && nextEvaluationIdx < evaluations.length,
      [nextEvaluationIdx, evaluations],
    );

    const selectPreviousEval = useCallback(() => {
      if (evaluations === null || previousEvaluationIdx === undefined) return;

      const newEvalId =
        evaluations[previousEvaluationIdx]?.currentRunValue?.evaluationId ||
        evaluations[previousEvaluationIdx]?.otherRunValue?.evaluationId;
      onChangeEvaluationId(newEvalId);
    }, [evaluations, previousEvaluationIdx, onChangeEvaluationId]);

    const { renderExportTracesToDatasetsModal } = useModelTraceExplorerContext();

    const selectNextEval = useCallback(() => {
      if (evaluations === null || nextEvaluationIdx === undefined) return;

      const newEvalId =
        evaluations[nextEvaluationIdx]?.currentRunValue?.evaluationId ||
        evaluations[nextEvaluationIdx]?.otherRunValue?.evaluationId;
      onChangeEvaluationId(newEvalId);
    }, [evaluations, nextEvaluationIdx, onChangeEvaluationId]);

    const evaluation = useMemo(() => evaluations?.find(findEval), [evaluations, findEval]);
    const tracesTableConfig = useGenAITracesTableConfig();

    // --- Auto-polling until trace is complete if the backend supports returning partial spans ---
    const spansLocation = getSpansLocation(evaluation?.currentRunValue?.traceInfo);
    const shouldEnablePolling = spansLocation === TRACKING_STORE_SPANS_LOCATION;

    // prettier-ignore
    const traceQueryResult = useGetTrace({
      getTrace,
      traceInfo:evaluation?.currentRunValue?.traceInfo,
      enablePolling: shouldEnablePolling,
    });
    // prettier-ignore
    const compareToTraceQueryResult = useGetTrace({
      getTrace,
      traceInfo:evaluation?.otherRunValue?.traceInfo,
      enablePolling: shouldEnablePolling,
    });
    // In case that the selected evaluation is not provided upstream (but the list is loaded), we lazily fetch the full trace data here
    const shouldFetchTraceBySearchParamId = useMemo(
      () => Boolean(evaluations) && !evaluation && Boolean(selectedEvaluationId),
      [evaluations, evaluation, selectedEvaluationId],
    );

    const traceBySearchParamQueryResult = useGetTraceByFullTraceId(
      getTrace,
      shouldFetchTraceBySearchParamId ? selectedEvaluationId : undefined,
    );

    // is true if only one of the two runs has a trace
    const isSingleTraceView = Boolean(evaluation?.currentRunValue) !== Boolean(evaluation?.otherRunValue);

    const currentTraceQueryResult = shouldFetchTraceBySearchParamId
      ? traceBySearchParamQueryResult
      : evalEntryMatchesEvaluationId(selectedEvaluationId, evaluation?.currentRunValue)
        ? traceQueryResult
        : compareToTraceQueryResult;

    if (isNil(evaluation) && !shouldFetchTraceBySearchParamId) {
      return <></>;
    }

    const renderModalTitle = () => {
      if (shouldFetchTraceBySearchParamId) {
        if (traceBySearchParamQueryResult.isLoading) {
          return (
            <GenericSkeleton
              css={{
                width: 200,
                height: theme.general.heightBase,
              }}
            />
          );
        }
        if (traceBySearchParamQueryResult.data?.info && isV3ModelTraceInfo(traceBySearchParamQueryResult.data?.info)) {
          const runEvalEntry = convertTraceInfoV3ToRunEvalEntry(traceBySearchParamQueryResult.data?.info);
          return <EvaluationsReviewDetailsHeader evaluationResult={runEvalEntry} />;
        }
      }
      return evaluation?.currentRunValue ? (
        <EvaluationsReviewDetailsHeader evaluationResult={evaluation.currentRunValue} />
      ) : evaluation?.otherRunValue ? (
        <EvaluationsReviewDetailsHeader evaluationResult={evaluation.otherRunValue} />
      ) : null;
    };

    const currentTraceInfo = evaluation?.currentRunValue?.traceInfo;

    // Define the content of the modal/drawer
    const content = (
      <>
        {/* Only show skeleton for the first fetch to avoid flickering when polling new spans */}
        {!shouldUseModelTraceExplorerDrawerUI() &&
          !currentTraceQueryResult.data &&
          currentTraceQueryResult.isLoading && (
            <GenericSkeleton
              label="Loading trace..."
              style={{
                // Size the width and height to fit the modal content area
                width: 'calc(100% - 45px)',
                height: 'calc(100% - 100px)',
                position: 'absolute',
                paddingRight: 500,
                zIndex: 2100,
                backgroundColor: theme.colors.backgroundPrimary,
              }}
            />
          )}
        {
          // Show ModelTraceExplorer only if there is no run to compare to and there's trace data.
          ((shouldFetchTraceBySearchParamId && traceBySearchParamQueryResult?.data) || isSingleTraceView) &&
          !isNil(currentTraceQueryResult.data) ? (
            <div
              css={{
                height: '100%',
                marginLeft: -theme.spacing.lg,
                marginRight: -theme.spacing.lg,
                marginBottom: -theme.spacing.lg,
                display: 'flex',
                flexDirection: 'column',
              }}
            >
              {/* prettier-ignore */}
              <ModelTraceExplorerModalBody
                traceData={currentTraceQueryResult.data}
                selectedSpanId={selectedSpanId}
                selectedSpanRequest={selectedSpanRequest}
              />
            </div>
          ) : (
            evaluation?.currentRunValue &&
            (shouldUseModelTraceExplorerDrawerUI() && currentTraceQueryResult.isLoading ? (
              <div css={{ marginLeft: -theme.spacing.lg, marginRight: -theme.spacing.lg }}>
                <ModelTraceExplorerSkeleton />
              </div>
            ) : (
              <div
                css={
                  shouldUseModelTraceExplorerDrawerUI() ? { overflow: 'auto', height: '100%' } : { display: 'contents' }
                }
              >
                <GenAiEvaluationTracesReview
                  experimentId={experimentId}
                  evaluation={evaluation.currentRunValue}
                  otherEvaluation={evaluation.otherRunValue}
                  selectNextEval={selectNextEval}
                  isNextAvailable={isNextAvailable}
                  css={{ flex: 1, overflow: 'hidden' }}
                  runUuid={runUuid}
                  isReadOnly={!tracesTableConfig.enableRunEvaluationWriteFeatures}
                  runDisplayName={runDisplayName}
                  compareToRunDisplayName={otherRunDisplayName}
                  exportToEvalsInstanceEnabled={exportToEvalsInstanceEnabled}
                  assessmentInfos={assessmentInfos}
                  traceQueryResult={traceQueryResult}
                  compareToTraceQueryResult={compareToTraceQueryResult}
                  saveAssessmentsQuery={saveAssessmentsQuery}
                />
              </div>
            ))
          )
        }
      </>
    );

    // Use ModelTraceExplorerDrawer when feature flag is enabled, otherwise use legacy wrappers
    if (shouldUseModelTraceExplorerDrawerUI()) {
      return (
        <ModelTraceExplorerDrawer
          handleClose={handleClose}
          isNextAvailable={isNextAvailable}
          isPreviousAvailable={isPreviousAvailable}
          selectNextEval={selectNextEval}
          selectPreviousEval={selectPreviousEval}
          renderModalTitle={renderModalTitle}
          isLoading={currentTraceQueryResult.isLoading}
          experimentId={experimentId}
          traceInfo={currentTraceInfo}
        >
          {content}
        </ModelTraceExplorerDrawer>
      );
    }

    // Legacy modal wrapper
    return (
      <ModalWrapper
        handleClose={handleClose}
        isNextAvailable={isNextAvailable}
        isPreviousAvailable={isPreviousAvailable}
        selectNextEval={selectNextEval}
        selectPreviousEval={selectPreviousEval}
        renderModalTitle={renderModalTitle}
      >
        {content}
        {renderExportTracesToDatasetsModal?.({
          experimentId,
          visible: showAddToEvaluationDatasetModal,
          setVisible: setShowAddToEvaluationDatasetModal,
          selectedTraceInfos: evaluation?.currentRunValue?.traceInfo ? [evaluation.currentRunValue.traceInfo] : [],
        })}
      </ModalWrapper>
    );
  },
);

const ModalWrapper = ({
  selectPreviousEval,
  selectNextEval,
  isPreviousAvailable,
  isNextAvailable,
  renderModalTitle,
  handleClose,
  children,
}: {
  children: React.ReactNode;
  selectPreviousEval: () => void;
  selectNextEval: () => void;
  isPreviousAvailable: boolean;
  isNextAvailable: boolean;
  renderModalTitle: () => React.ReactNode;
  handleClose: () => void;
}) => {
  const { theme, classNamePrefix } = useDesignSystemTheme();
  const useRadixModal = false;
  const [showCopiedNotification, setShowCopiedNotification] = useState(false);
  const [showCopyError, setShowCopyError] = useState(false);

  const handleShareClick = useCallback(async () => {
    const success = await copyToClipboard(window.location.href);
    if (success) {
      setShowCopiedNotification(true);
      setTimeout(() => setShowCopiedNotification(false), 2000);
    } else {
      setShowCopyError(true);
      setTimeout(() => setShowCopyError(false), 2000);
    }
  }, []);

  return (
    <div
      onKeyDown={(e) => {
        if (e.key === 'ArrowLeft') {
          selectPreviousEval();
        } else if (e.key === 'ArrowRight') {
          selectNextEval();
        }
      }}
    >
      <Modal
        componentId="mlflow.evaluations_review.modal"
        visible
        title={
          <div css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.sm }}>
            <div css={{ flex: 1, overflow: 'hidden' }}>{renderModalTitle()}</div>
            <Tooltip
              componentId="mlflow.evaluations_review.modal.share-tooltip"
              content={
                <FormattedMessage
                  defaultMessage="Copy link to trace"
                  description="Tooltip for the share trace button"
                />
              }
            >
              <Button
                componentId="mlflow.evaluations_review.modal.share-button"
                icon={<LinkIcon />}
                size="small"
                type="tertiary"
                onClick={handleShareClick}
                css={{ flexShrink: 0 }}
              >
                <FormattedMessage defaultMessage="Share" description="Label for the share trace button" />
              </Button>
            </Tooltip>
          </div>
        }
        onCancel={handleClose}
        size="wide"
        verticalSizing="maxed_out"
        css={{
          width: '100% !important',
          padding: useRadixModal ? undefined : `0 ${MODAL_SPACING_REM}rem !important`,
          [`& .${classNamePrefix}-modal-body`]: {
            flex: 1,
            paddingTop: 0,
          },
          [`& .${classNamePrefix}-modal-header`]: {
            paddingBottom: theme.spacing.sm,
          },
        }}
        footer={null} // Hide the footer
      >
        {children}
        <div
          css={{
            display: 'flex',
            justifyContent: 'flex-end',
            position: 'fixed',
            top: '50%',
            left: 0,
            zIndex: 2000,
            opacity: '.75',
            width: `${MODAL_SPACING_REM + DEFAULT_MODAL_MARGIN_REM}rem`,
            '&:hover': {
              opacity: '1.0',
            },
          }}
        >
          <div
            css={{
              backgroundColor: theme.colors.backgroundPrimary,
              borderRadius: theme.legacyBorders.borderRadiusMd,
              marginRight: theme.spacing.sm,
            }}
          >
            <Button
              disabled={!isPreviousAvailable}
              componentId="mlflow.evaluations_review.modal.previous_eval"
              icon={<ChevronLeftIcon />}
              onClick={() => selectPreviousEval()}
            />
          </div>
        </div>
        <div
          css={{
            display: 'flex',
            justifyContent: 'flex-start',
            position: 'fixed',
            top: '50%',
            right: 0,
            zIndex: 2000,
            width: `${MODAL_SPACING_REM + DEFAULT_MODAL_MARGIN_REM}rem`,
            opacity: '.75',
            '&:hover': {
              opacity: '1.0',
            },
          }}
        >
          <div
            css={{
              backgroundColor: theme.colors.backgroundPrimary,
              borderRadius: theme.legacyBorders.borderRadiusMd,
              marginLeft: theme.spacing.sm,
            }}
          >
            <Button
              disabled={!isNextAvailable}
              componentId="mlflow.evaluations_review.modal.next_eval"
              icon={<ChevronRightIcon />}
              onClick={(e) => selectNextEval()}
            />
          </div>
        </div>
      </Modal>
      {showCopiedNotification && (
        <Notification.Provider>
          <Notification.Root severity="success" componentId="mlflow.evaluations_review.modal.share-notification">
            <Notification.Title>
              <FormattedMessage
                defaultMessage="Copied to clipboard"
                description="Success message after copying trace link"
              />
            </Notification.Title>
          </Notification.Root>
          <Notification.Viewport />
        </Notification.Provider>
      )}
      {showCopyError && (
        <Notification.Provider>
          <Notification.Root severity="error" componentId="mlflow.evaluations_review.modal.share-error-notification">
            <Notification.Title>
              <FormattedMessage
                defaultMessage="Failed to copy to clipboard"
                description="Error message when clipboard copy fails"
              />
            </Notification.Title>
          </Notification.Root>
          <Notification.Viewport />
        </Notification.Provider>
      )}
    </div>
  );
};

// prettier-ignore
const ModelTraceExplorerModalBody = ({
  traceData,
  selectedSpanId,
  selectedSpanRequest,
}: {
  traceData: ModelTrace;
  selectedSpanId?: string;
  selectedSpanRequest?: SelectedSpanRequest;
}) => {
  // The explorer picks its selected node up from `selectedSpanId` on mount only, so stepping to
  // another trace would otherwise land on that trace's root while the URL names a span. Remount
  // it per trace and span when a caller asks for one; callers that pass none keep one instance.
  const spanSelectionKey = selectedSpanId
    ? `${isV3ModelTraceInfo(traceData.info) ? traceData.info.trace_id : ''}-${selectedSpanId}`
    : undefined;
  return (
    <ModelTraceExplorer
      key={spanSelectionKey}
      modelTrace={traceData}
      selectedSpanId={selectedSpanId}
      selectedSpanRequest={selectedSpanRequest}
    />
  );
};
