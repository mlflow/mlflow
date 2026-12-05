import { useEffect, useMemo, useRef, useState } from 'react';
import { useInfiniteQuery, useQueries, useQueryClient } from '@databricks/web-shared/query-client';
import { fetchAPI, getAjaxUrl } from '../../../common/utils/FetchUtils';
import { useActiveWorkspace } from '../../../workspaces/utils/WorkspaceUtils';
import {
  getSubmittedIssueDetectionJobs,
  ISSUE_DETECTION_JOB_SUBMITTED_EVENT,
  ISSUE_DETECTION_JOB_COMPLETED_EVENT,
  type SubmittedIssueDetectionJob,
} from '../../components/experiment-page/components/traces-v3/IssueDetectionJobNotifications';
import {
  FETCH_JOB_STATUS_QUERY_KEY,
  type FetchJobStatusResponse,
  isJobComplete,
} from '../../components/run-page/hooks/useFetchJobStatus';
import { SEARCH_ISSUES_QUERY_KEY } from '../../components/run-page/hooks/useSearchIssuesQuery';
import { GET_ISSUE_QUERY_KEY } from '../../components/run-page/hooks/useGetIssueQuery';
import { MlflowService } from '../../sdk/MlflowService';
import type { SearchRunsApiResponse } from '../../types';
import {
  DETECTION_RUN_FILTER,
  type DetectionRunRow,
  isDetectionRunSettled,
  toDetectionRunRow,
  ISSUE_DETECTION_RUN_HISTORY_QUERY_KEY,
} from './detectionRunHistory';
import { DETECTION_RUNS_QUERY_KEY } from './useDetectionRuns';
import { ISSUE_EVIDENCE_TRACES_QUERY_KEY } from './useIssueEvidenceTraces';

export const useIssueDetectionRunHistory = (experimentId: string) => {
  const workspace = useActiveWorkspace();
  const client = useQueryClient();
  const metadataKey = (runId: string) => ['ISSUE_DETECTION_RUN_METADATA', workspace, experimentId, runId];
  const [submitted, setSubmitted] = useState(getSubmittedIssueDetectionJobs);
  const query = useInfiniteQuery<SearchRunsApiResponse, Error>({
    queryKey: [ISSUE_DETECTION_RUN_HISTORY_QUERY_KEY, workspace, experimentId],
    queryFn: ({ pageParam }) =>
      MlflowService.searchRuns({
        experiment_ids: [experimentId],
        filter: DETECTION_RUN_FILTER,
        order_by: ['attributes.start_time DESC'],
        run_view_type: 'ACTIVE_ONLY',
        max_results: 25,
        page_token: pageParam,
      }),
    getNextPageParam: (page) => page.next_page_token || undefined,
    staleTime: Infinity,
    refetchOnWindowFocus: false,
    retry: false,
  });
  const rows = useMemo(() => {
    const listed = (query.data?.pages.flatMap((page) => page.runs ?? []) ?? [])
      .map(toDetectionRunRow)
      .filter((row): row is DetectionRunRow => Boolean(row));
    const byId = new Map<string, DetectionRunRow>();
    submitted
      .filter((job) => job.experimentId === experimentId && (job.workspace ?? null) === workspace)
      .forEach((job) =>
        byId.set(job.runId, {
          runId: job.runId,
          jobId: job.jobId,
          createdAtMs: job.submittedAtMs,
          status: 'RUNNING',
          trigger: 'adhoc',
        }),
      );
    listed.forEach((row) => byId.set(row.runId, { ...row, jobId: row.jobId ?? byId.get(row.runId)?.jobId }));
    return [...byId.values()].sort((a, b) => b.createdAtMs - a.createdAtMs);
  }, [experimentId, query.data, submitted, workspace]);
  const statuses = useQueries({
    queries: rows.map((row) => ({
      queryKey: [FETCH_JOB_STATUS_QUERY_KEY, row.jobId],
      queryFn: ({ signal }: { signal?: AbortSignal }): Promise<FetchJobStatusResponse> =>
        fetchAPI(getAjaxUrl(`ajax-api/3.0/mlflow/jobs/${encodeURIComponent(row.jobId ?? '')}`), { signal }),
      enabled:
        Boolean(row.jobId) &&
        !isDetectionRunSettled(row.status) &&
        !isDetectionRunSettled(client.getQueryData<DetectionRunRow>(metadataKey(row.runId))?.status),
      refetchInterval: (data: FetchJobStatusResponse | undefined) => (isJobComplete(data?.status) ? false : 10_000),
      refetchOnWindowFocus: false,
      retry: false,
    })),
  });
  // Shared runs remain readable when a job is private to its submitter.
  const metadata = useQueries({
    queries: rows.map((row, index) => ({
      queryKey: metadataKey(row.runId),
      queryFn: async () => toDetectionRunRow((await MlflowService.getRun({ run_id: row.runId })).run),
      enabled: !isDetectionRunSettled(row.status) && Boolean(statuses[index].error),
      refetchInterval: (data: DetectionRunRow | undefined, query: { state: { error: unknown } }) =>
        !query.state.error && !isDetectionRunSettled(data?.status ?? row.status) ? 10_000 : false,
      refetchOnWindowFocus: false,
      retry: false,
    })),
  });
  const runs = rows.map((listed, index) => {
    const refreshed = metadata[index].data;
    const row =
      !isDetectionRunSettled(listed.status) &&
      refreshed &&
      (statuses[index].error || isDetectionRunSettled(refreshed.status))
        ? refreshed
        : listed;
    const job = statuses[index];
    const status = job.data?.status;
    return {
      ...row,
      endedAtMs: isDetectionRunSettled(row.status) ? row.endedAtMs : undefined,
      status: isDetectionRunSettled(row.status)
        ? row.status
        : status === 'SUCCEEDED'
          ? 'FINISHED'
          : status === 'CANCELED'
            ? 'KILLED'
            : status === 'FAILED' || status === 'TIMEOUT'
              ? 'FAILED'
              : status === 'PENDING'
                ? 'SCHEDULED'
                : status === 'RUNNING'
                  ? 'RUNNING'
                  : row.status,
      statusUnavailable: !isDetectionRunSettled(row.status) && (Boolean(job.error) || !row.jobId),
    };
  });
  const { refetch } = query;
  const observedActive = useRef(new Set<string>());
  useEffect(() => {
    observedActive.current.clear();
  }, [experimentId, workspace]);
  useEffect(() => {
    for (const run of runs) {
      if (!isDetectionRunSettled(run.status)) observedActive.current.add(run.runId);
      else if (observedActive.current.delete(run.runId)) {
        void refetch({ refetchPage: (_page, index) => index === 0 });
        void client.invalidateQueries([SEARCH_ISSUES_QUERY_KEY]);
        void client.invalidateQueries([GET_ISSUE_QUERY_KEY]);
        void client.invalidateQueries([ISSUE_EVIDENCE_TRACES_QUERY_KEY]);
        void client.invalidateQueries([DETECTION_RUNS_QUERY_KEY, workspace, experimentId]);
      }
    }
  }, [client, experimentId, refetch, runs, workspace]);
  useEffect(() => {
    const refresh = (event: Event) => {
      const job = (event as CustomEvent<SubmittedIssueDetectionJob>).detail;
      if (job?.experimentId !== experimentId || (job.workspace ?? null) !== workspace) return;
      setSubmitted(getSubmittedIssueDetectionJobs());
      void refetch({ refetchPage: (_page, index) => index === 0 });
      void client.invalidateQueries([DETECTION_RUNS_QUERY_KEY, workspace, experimentId]);
      void client.invalidateQueries([SEARCH_ISSUES_QUERY_KEY]);
      void client.invalidateQueries([GET_ISSUE_QUERY_KEY]);
      void client.invalidateQueries([ISSUE_EVIDENCE_TRACES_QUERY_KEY]);
    };
    window.addEventListener(ISSUE_DETECTION_JOB_SUBMITTED_EVENT, refresh);
    window.addEventListener(ISSUE_DETECTION_JOB_COMPLETED_EVENT, refresh);
    return () => {
      window.removeEventListener(ISSUE_DETECTION_JOB_SUBMITTED_EVENT, refresh);
      window.removeEventListener(ISSUE_DETECTION_JOB_COMPLETED_EVENT, refresh);
    };
  }, [client, experimentId, refetch, workspace]);
  return {
    ...query,
    runs,
    activeCount: runs.filter((run) => run.jobId && (run.status === 'RUNNING' || run.status === 'SCHEDULED')).length,
  };
};
