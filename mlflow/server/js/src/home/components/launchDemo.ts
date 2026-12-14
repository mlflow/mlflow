import { PermissionError } from '@databricks/web-shared/errors';
import { fetchAPI, getAjaxUrl } from '../../common/utils/FetchUtils';

const DEMO_EXPERIMENT_NAME = 'MLflow Demo';
const DEMO_VERSION_TAG_PREFIX = 'mlflow.demo.version.';
const DEMO_OWNER_TAG = 'mlflow.demo.owner';

const findExistingDemoUrl = async (): Promise<string | undefined> => {
  try {
    const params = new URLSearchParams({ experiment_name: DEMO_EXPERIMENT_NAME });
    const { experiment } = await fetchAPI(getAjaxUrl(`ajax-api/2.0/mlflow/experiments/get-by-name?${params}`));
    const isDemo =
      experiment?.lifecycle_stage === 'active' &&
      (experiment.tags ?? []).some(
        (tag: { key: string }) => tag.key === DEMO_OWNER_TAG || tag.key.startsWith(DEMO_VERSION_TAG_PREFIX),
      );
    return isDemo ? `/experiments/${experiment.experiment_id}` : undefined;
  } catch {
    return undefined;
  }
};

/**
 * Generates the demo and returns the URL to open. Generation needs rights to change the demo
 * experiment once it exists, so when it is refused (403), open the existing demo with a plain
 * read instead: users who can only read the demo can still view it, without side effects. Other
 * failures are rethrown so they are not hidden behind a possibly half-refreshed demo.
 */
export const launchDemo = async (): Promise<string> => {
  try {
    const data = await fetchAPI(getAjaxUrl('ajax-api/3.0/mlflow/demo/generate'), { method: 'POST' });
    return data.navigation_url || '/experiments';
  } catch (error) {
    if (!(error instanceof PermissionError)) {
      throw error;
    }
    const existingDemoUrl = await findExistingDemoUrl();
    if (existingDemoUrl) {
      return existingDemoUrl;
    }
    throw error;
  }
};
