import {
  SEARCH_ISSUES_QUERY_KEY,
  searchIssueIdsByStatus,
  type IssueStatus,
} from '@mlflow/mlflow/src/experiment-tracking/components/run-page/hooks/useSearchIssuesQuery';

import { useQuery } from '../../query-client/queryClient';

import {
  getUniqueIssueReferenceAssessments,
  getUniqueIssueReferences,
  type TraceIssueReference,
} from '../IssueAssessmentUtils';
import { useModelTraceExplorerContext } from '../ModelTraceExplorerContext';
import type { Assessment, IssueReferenceAssessment } from '../ModelTrace.types';
import { resolveTraceExperimentId } from '../ModelTraceExplorer.utils';
import { useParams } from '../RoutingUtils';

/** The status the Issues tab labels "Not an issue". `resolved` is not dismissed: it did happen. */
const DISMISSED_ISSUE_STATUS: IssueStatus = 'rejected';

/** Status is changed by hand and rarely, and paging through traces re-reads the same experiment. */
const DISMISSED_ISSUE_IDS_STALE_TIME_MS = 5 * 60 * 1000;

const NO_DISMISSED_ISSUE_IDS: ReadonlySet<string> = new Set();

/**
 * Every issue in the experiment that someone dismissed, by ID.
 *
 * One cached paginated lookup per experiment, not one request per issue on screen: the span tree,
 * the span's cards, the assessments pane and the traces table share this entry, so a table page
 * naming forty issues reads each of its experiments once (a large dismissed set still takes several
 * pages to assemble). A trace referencing no issue asks for nothing.
 *
 * Keyed under `SEARCH_ISSUES_QUERY_KEY` so that triaging an issue invalidates this alongside the
 * Issues tab's own reads.
 *
 * The experiment is the one the trace was logged to, since its issues live there: a host such as the
 * MCP server page lists traces from many experiments, so the host's own experiment would miss the
 * dismissals of every other one. The host's experiment, then the route's, stand in for a trace that
 * names none. Where none is known there is nothing to look up, so nothing is hidden -- the same
 * outcome as a lookup that fails.
 *
 * A failed lookup hides nothing, in either direction: `isError` is checked as well as `data`,
 * because React Query keeps the last successful set when a refetch fails, and serving that set
 * after triage invalidated it would go on hiding an issue someone had just reopened.
 */
const useDismissedIssueIds = (enabled: boolean, traceExperimentId: string | undefined): ReadonlySet<string> => {
  const { experimentId: hostExperimentId } = useModelTraceExplorerContext();
  const { experimentId: routeExperimentId } = useParams();
  const experimentId = resolveTraceExperimentId({ traceExperimentId, hostExperimentId, routeExperimentId });
  const { data, isError } = useQuery({
    queryKey: [SEARCH_ISSUES_QUERY_KEY, 'dismissed', experimentId],
    queryFn: async ({ signal }) =>
      new Set(await searchIssueIdsByStatus(experimentId ?? '', DISMISSED_ISSUE_STATUS, signal)),
    enabled: enabled && Boolean(experimentId),
    refetchOnWindowFocus: false,
    staleTime: DISMISSED_ISSUE_IDS_STALE_TIME_MS,
    retry: false,
  });

  return isError ? NO_DISMISSED_ISSUE_IDS : (data ?? NO_DISMISSED_ISSUE_IDS);
};

/**
 * Which of a span's referenced issues are still worth showing, by issue ID.
 *
 * A trace keeps its issue references forever -- marking an issue "Not an issue" does not retract
 * the reference detection wrote -- and the status lives on the issue rather than on the reference,
 * so it has to be read separately.
 *
 * The issue the host has selected is kept even when dismissed: arriving from that issue's own page
 * is how a reader reviews the evidence behind it. Issues also show until the dismissed set arrives
 * rather than being withheld until it does, so a trace whose issues are all open is never held back.
 *
 * `traceExperimentId` is the experiment the issues' trace was logged to, where the caller knows it.
 */
export const useVisibleIssueIds = (issueIds: string[], traceExperimentId?: string): ReadonlySet<string> => {
  const { selectedIssueId } = useModelTraceExplorerContext();
  const dismissedIssueIds = useDismissedIssueIds(issueIds.length > 0, traceExperimentId);

  return new Set(issueIds.filter((issueId) => issueId === selectedIssueId || !dismissedIssueIds.has(issueId)));
};

/** The issues a span is flagged for that nobody has dismissed, as the cards need them. */
export const useVisibleIssueReferences = (
  assessments: Assessment[] | undefined,
  traceExperimentId?: string,
): TraceIssueReference[] => {
  const references = getUniqueIssueReferences(assessments ?? []);
  const visibleIssueIds = useVisibleIssueIds(
    references.map(({ id }) => id),
    traceExperimentId,
  );
  return references.filter(({ id }) => visibleIssueIds.has(id));
};

/** The same selection, as the assessments they came from. */
export const useVisibleIssueReferenceAssessments = (
  assessments: IssueReferenceAssessment[],
  traceExperimentId?: string,
): IssueReferenceAssessment[] => {
  const references = getUniqueIssueReferenceAssessments(assessments);
  const visibleIssueIds = useVisibleIssueIds(
    references.map(({ assessment_name }) => assessment_name),
    traceExperimentId,
  );
  return references.filter(({ assessment_name }) => visibleIssueIds.has(assessment_name));
};
