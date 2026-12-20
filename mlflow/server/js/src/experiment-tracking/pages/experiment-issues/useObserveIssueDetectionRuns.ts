import { useEffect } from 'react';
import { useQuery } from '@databricks/web-shared/query-client';

import { shouldEnableIssueDetection } from '../../../common/utils/FeatureUtils';
import { fetchAPI, getAjaxUrl } from '../../../common/utils/FetchUtils';
import { getActiveWorkspace, useActiveWorkspace } from '../../../workspaces/utils/WorkspaceUtils';
import { ISSUE_DETECTION_RUNS_OBSERVED_EVENT } from '../../components/experiment-page/components/traces-v3/IssueDetectionJobNotifications';
import { DETECTION_RUN_FILTER, EXTERNAL_RUN_POLL_INTERVAL_MS, RUNNING_POLL_INTERVAL_MS } from './detectionRunHistory';

interface RunningDetectionsPage {
  runs?: { info?: { run_id?: string } }[];
  next_page_token?: string;
}

export const useObserveIssueDetectionRuns = (experimentId: string, enabled: boolean) => {
  const workspace = useActiveWorkspace();
  const { data: runIds } = useQuery({
    queryKey: ['ACTIVE_ISSUE_DETECTION_RUNS', workspace, experimentId],
    queryFn: async ({ signal }) => {
      const ids = new Set<string>();
      let pageToken: string | undefined;
      do {
        if (workspace !== getActiveWorkspace()) return [];
        const page: RunningDetectionsPage = await fetchAPI(getAjaxUrl('ajax-api/2.0/mlflow/runs/search'), {
          method: 'POST',
          signal,
          body: {
            experiment_ids: [experimentId],
            filter: `${DETECTION_RUN_FILTER} AND attributes.status = 'RUNNING'`,
            run_view_type: 'ACTIVE_ONLY',
            max_results: 1000,
            page_token: pageToken,
          },
        });
        for (const run of page.runs ?? []) {
          if (run.info?.run_id) ids.add(run.info.run_id);
        }
        pageToken = page.next_page_token;
      } while (pageToken);
      return [...ids];
    },
    cacheTime: 0,
    retry: false,
    enabled: enabled && shouldEnableIssueDetection(),
    refetchInterval: (runs) => (runs?.length ? RUNNING_POLL_INTERVAL_MS : EXTERNAL_RUN_POLL_INTERVAL_MS),
  });

  useEffect(() => {
    if (!runIds?.length || workspace !== getActiveWorkspace()) return;
    window.dispatchEvent(
      new CustomEvent(ISSUE_DETECTION_RUNS_OBSERVED_EVENT, {
        detail: runIds.map((runId) => ({ experimentId, workspace, runId })),
      }),
    );
  }, [experimentId, runIds, workspace]);
};
