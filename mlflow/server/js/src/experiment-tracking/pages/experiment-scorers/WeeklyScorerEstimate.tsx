import { useState } from 'react';
import { FormattedMessage } from '@databricks/i18n';
import { Typography } from '@databricks/design-system';
import { useDebounce } from 'use-debounce';
import { searchMlflowTracesQueryFn } from '@databricks/web-shared/genai-traces-table';
import { useQuery } from '../../../common/utils/reactQueryHooks';

const WEEK_MS = 7 * 24 * 60 * 60 * 1000;
const TRACE_LIMIT = 500;
// Keep this in sync with EXCLUDE_EVAL_RUN_TRACES_FILTER in the online scorer.
const EXCLUDE_EVAL_RUN_TRACES_FILTER = 'metadata.`mlflow.sourceRun` IS NULL';

interface WeeklyScorerEstimateProps {
  experimentId: string;
  sampleRate: number;
  filter?: string;
}

export function WeeklyScorerEstimate({ experimentId, sampleRate, filter = '' }: WeeklyScorerEstimateProps) {
  const [endTimeMs] = useState(Date.now);
  const startTimeMs = endTimeMs - WEEK_MS;
  const trimmedFilter = filter.trim();
  const [debouncedFilter] = useDebounce(trimmedFilter, 400);
  const isCurrentFilter = trimmedFilter === debouncedFilter;
  const result = useQuery({
    queryKey: ['scorer-estimate-matching-traces', experimentId, debouncedFilter, startTimeMs, endTimeMs],
    queryFn: async ({ signal }) => {
      const filters = [`timestamp_ms >= ${startTimeMs}`, `timestamp_ms < ${endTimeMs}`, EXCLUDE_EVAL_RUN_TRACES_FILTER];
      if (debouncedFilter) filters.push(debouncedFilter);
      const traces = await searchMlflowTracesQueryFn({
        signal,
        locations: [{ type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: experimentId } }],
        filter: filters.join(' AND '),
        pageSize: 100,
        limit: TRACE_LIMIT,
      });
      return traces.length;
    },
    enabled: isCurrentFilter && Boolean(experimentId),
    retry: false,
  });

  if (!isCurrentFilter) return null;
  if (result.isError) {
    return (
      <Typography.Hint>
        <FormattedMessage
          defaultMessage="Weekly estimate unavailable"
          description="Judge run estimate failed to load"
        />
      </Typography.Hint>
    );
  }
  if (!result.isSuccess) return null;

  const count = result.data ?? 0;
  const runs = Math.round((count * sampleRate) / 100);
  // shortcut: a search that hits the cap only provides a lower bound.
  const atLeast = count >= TRACE_LIMIT;
  return (
    <Typography.Hint>
      {atLeast ? (
        <FormattedMessage
          defaultMessage="Estimated weekly judge runs: at least {runs, number}"
          description="Lower-bound estimate based on last week's matching trace volume and the current sample rate"
          values={{ runs }}
        />
      ) : (
        <FormattedMessage
          defaultMessage="Estimated weekly judge runs: {runs, number}"
          description="Estimate based on last week's trace volume and the current sample rate"
          values={{ runs }}
        />
      )}
    </Typography.Hint>
  );
}
