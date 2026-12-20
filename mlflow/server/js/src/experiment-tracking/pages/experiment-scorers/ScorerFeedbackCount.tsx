import { Typography } from '@databricks/design-system';
import { FormattedMessage } from '@databricks/i18n';
import { useQuery } from '../../../common/utils/reactQueryHooks';
import {
  AggregationType,
  AssessmentDimensionKey,
  AssessmentFilterKey,
  AssessmentMetricKey,
  AssessmentTypeValue,
  createAssessmentFilter,
  MetricViewType,
} from '@databricks/web-shared/model-trace-explorer';
import { queryTraceMetrics } from '../experiment-overview/hooks/useTraceMetricsQuery';

const DAY_MS = 24 * 60 * 60 * 1000;
const MAX_ASSESSMENT_NAMES = 1000;

export function ScorerFeedbackCount({ experimentId, scorerName }: { experimentId: string; scorerName: string }) {
  const { data, isError } = useQuery({
    queryKey: ['scorer-feedback-counts', experimentId],
    queryFn: async () => {
      const endTimeMs = Date.now();
      const result = await queryTraceMetrics({
        experiment_ids: [experimentId],
        view_type: MetricViewType.ASSESSMENTS,
        metric_name: AssessmentMetricKey.ASSESSMENT_COUNT,
        aggregations: [{ aggregation_type: AggregationType.COUNT }],
        dimensions: [AssessmentDimensionKey.ASSESSMENT_NAME],
        filters: [createAssessmentFilter(AssessmentFilterKey.TYPE, AssessmentTypeValue.FEEDBACK)],
        start_time_ms: endTimeMs - DAY_MS,
        end_time_ms: endTimeMs,
        max_results: MAX_ASSESSMENT_NAMES,
      });
      const points = result.data_points ?? [];
      return {
        counts: Object.fromEntries(
          points.map(({ dimensions, values }) => [
            dimensions[AssessmentDimensionKey.ASSESSMENT_NAME],
            values[AggregationType.COUNT],
          ]),
        ),
        // shortcut: if the results reach the server limit, an absent name has an unknown count.
        complete: !result.next_page_token && points.length < MAX_ASSESSMENT_NAMES,
      };
    },
    staleTime: 60_000,
  });

  const count =
    data && (Object.hasOwn(data.counts, scorerName) ? data.counts[scorerName] : data.complete ? 0 : undefined);
  if (isError || count === undefined) return null;

  return (
    <Typography.Hint>
      <FormattedMessage
        defaultMessage="{count, plural, one {# feedback entry} other {# feedback entries}} on traces from the last 24 hours"
        description="Count of feedback entries with the judge's name on traces started during the past 24 hours"
        values={{ count }}
      />
    </Typography.Hint>
  );
}
