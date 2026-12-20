import { Button } from '@databricks/design-system';
import { FormattedMessage, useIntl } from '@databricks/i18n';
import { displayErrorNotification, type FeedbackAssessment } from '@databricks/web-shared/model-trace-explorer';
import { useMutation, useQuery } from '@databricks/web-shared/query-client';

import { TrackingJobStatus } from '../../../../common/hooks/useGetTrackingServerJobStatus';
import { useOverrideAssessment } from '../../../../shared/web-shared/model-trace-explorer/hooks/useOverrideAssessment';
import { getRegisteredScorer, getScorerInvokeJob, invokeScorer, SCORER_JOB_POLLING_INTERVAL } from '../api';
import { convertMLflowScorerToConfig, transformScorerConfig } from '../utils/scorerTransformUtils';

export const RerunScorerButton = ({
  assessment,
  experimentId,
  rootSpanId,
  scorerName,
  scorerVersion,
}: {
  assessment: FeedbackAssessment;
  experimentId: string;
  rootSpanId?: string;
  scorerName: string;
  scorerVersion: number;
}) => {
  const intl = useIntl();
  const traceId = assessment.trace_id;
  const { data: scorer } = useQuery({
    queryKey: ['mlflow', 'registered-scorer', experimentId, scorerName, scorerVersion],
    queryFn: () => getRegisteredScorer(experimentId, scorerName, scorerVersion),
    select: ({ scorer: registeredScorer }) => {
      const config = transformScorerConfig(convertMLflowScorerToConfig(registeredScorer));
      return config.type === 'llm' && !config.isSessionLevelScorer ? registeredScorer : null;
    },
    retry: false,
  });
  const { overrideAssessmentMutation, isLoading: isSaving } = useOverrideAssessment({ traceId });
  const { mutate: rerun, isLoading: isRunning } = useMutation({
    mutationFn: async (): Promise<FeedbackAssessment> => {
      const runFailed = intl.formatMessage({
        defaultMessage: 'The judge did not finish successfully.',
        description: 'Fallback message for a failed judge retry job',
      });
      if (!scorer) {
        throw new Error(runFailed);
      }
      const { jobs } = await invokeScorer({
        experimentId,
        registeredScorer: { name: scorerName, version: scorerVersion },
        serializedScorer: scorer.serialized_scorer,
        traceIds: [traceId],
        saveAssessment: false,
      });
      const jobId = jobs?.[0]?.job_id;
      if (!jobId) {
        throw new Error(runFailed);
      }
      let job = await getScorerInvokeJob(jobId);
      while (job.status === TrackingJobStatus.PENDING || job.status === TrackingJobStatus.RUNNING) {
        await new Promise((resolve) => setTimeout(resolve, SCORER_JOB_POLLING_INTERVAL));
        job = await getScorerInvokeJob(jobId);
      }
      if (job.status !== TrackingJobStatus.SUCCEEDED) {
        throw new Error(job.status === TrackingJobStatus.FAILED ? job.result : runFailed);
      }
      const result = job.result?.[traceId];
      // The harness attaches unscoped feedback to the root span when it logs it.
      const matches = result?.assessments?.filter(
        (feedback) =>
          feedback.assessment_name === assessment.assessment_name &&
          (feedback.span_id ?? rootSpanId) === (assessment.span_id ?? rootSpanId),
      );
      const [feedback] = matches ?? [];
      if (
        matches?.length !== 1 ||
        !feedback?.feedback ||
        feedback.feedback.error ||
        feedback.feedback.value === undefined
      ) {
        throw new Error(
          result?.failures?.[0]?.error_message ||
            intl.formatMessage({
              defaultMessage: 'The judge did not return a result for this feedback.',
              description: 'Error when a judge retry did not produce a replacement for the failed feedback',
            }),
        );
      }
      return feedback;
    },
    onSuccess: (result) => {
      overrideAssessmentMutation({
        oldAssessment: assessment,
        value: { feedback: result.feedback },
        source: result.source,
        metadata: result.metadata,
        rationale: result.rationale,
      });
    },
    onError: (error) => {
      displayErrorNotification(
        intl.formatMessage(
          {
            defaultMessage: 'Could not re-run the judge. {error}',
            description: 'Notification when a judge cannot be re-run on a trace',
          },
          { error: error instanceof Error ? error.message : String(error) },
        ),
      );
    },
  });

  if (!scorer) {
    return null;
  }
  return (
    <Button
      componentId="mlflow.experiment-scorers.traces-view-rerun-scorer"
      size="small"
      css={{ alignSelf: 'flex-start' }}
      loading={isRunning || isSaving}
      onClick={() => rerun()}
    >
      <FormattedMessage defaultMessage="Re-run" description="Run the registered judge again on the trace" />
    </Button>
  );
};
