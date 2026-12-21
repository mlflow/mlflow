import { createMLflowRoutePath, generatePath } from '../common/utils/RoutingUtils';
import { type ExperimentPageTabName, ExperimentPageTabName as TabName } from './constants';
import { OverviewTab } from './pages/experiment-overview/hooks/useOverviewTab';

// Shared by the links that open the playground and the playground page that reads it.
export const PLAYGROUND_ENDPOINT_QUERY_PARAM = 'endpoint';

/**
 * Page identifiers for MLflow experiment tracking pages.
 * Keys should correspond to route paths.
 */
export enum PageId {
  home = 'mlflow.home',
  workspacesPage = 'mlflow.workspaces',
  settingsPage = 'mlflow.settings',
  promptsPage = 'mlflow.prompts',
  promptDetailsPage = 'mlflow.prompts.details',
  experimentPageTabbed = 'mlflow.experiment.details.tab',
  experimentLoggedModelDetailsPageTab = 'mlflow.logged-model.details.tab',
  experimentLoggedModelDetailsPage = 'mlflow.logged-model.details',
  experimentPage = 'mlflow.experiment.details',
  // Child routes for experiment page:
  experimentPageTabOverview = 'mlflow.experiment.tab.overview',
  experimentPageTabJourneyOverview = 'mlflow.experiment.tab.journey-overview',
  experimentPageTabDashboard = 'mlflow.experiment.tab.dashboard',
  experimentPageTabRuns = 'mlflow.experiment.tab.runs',
  experimentPageTabModels = 'mlflow.experiment.tab.models',
  experimentPageTabTraces = 'mlflow.experiment.tab.traces',
  experimentPageTabTraceDetail = 'mlflow.experiment.tab.trace-detail',
  experimentPageTabEvaluationRuns = 'mlflow.experiment.tab.evaluation-runs',
  experimentPageTabIssues = 'mlflow.experiment.tab.issues',
  experimentPageTabIssueDetectionRuns = 'mlflow.experiment.tab.issue-detection-runs',
  experimentPageTabEvaluationRunDetails = 'mlflow.experiment.tab.evaluation-run-details',
  experimentPageTabDatasets = 'mlflow.experiment.tab.datasets',
  experimentPageTabDatasetDetail = 'mlflow.experiment.tab.dataset-detail',
  experimentPageTabChatSessions = 'mlflow.experiment.tab.chat-sessions',
  experimentPageTabSingleChatSession = 'mlflow.experiment.tab.single-chat-session',
  experimentPageTabScorers = 'mlflow.experiment.tab.scorers',
  experimentPageTabReviewQueue = 'mlflow.experiment.tab.review-queue',
  experimentPageTabPlayground = 'mlflow.experiment.tab.playground',
  experimentPageTabSettings = 'mlflow.experiment.tab.settings',
  experimentPageTabPrompts = 'mlflow.experiment.prompts.list',
  experimentPageTabPromptDetails = 'mlflow.experiment.prompt.details',
  // Child routes for experiment page - end
  experimentPageSearch = 'mlflow.experiment.details.search',
  compareExperimentsSearch = 'mlflow.experiment.compare',
  runPageWithTab = 'mlflow.experiment.run.details',
  runPageDirect = 'mlflow.experiment.run.details.direct',
  compareRuns = 'mlflow.experiment.run.compare',
  metricPage = 'mlflow.metric.details',
  experimentPrompt = 'mlflow.experiment.prompt',
}

// Route path definitions (used in defining route elements)
// eslint-disable-next-line @typescript-eslint/no-extraneous-class -- TODO(FEINF-4274)
export class RoutePaths {
  static get rootRoute() {
    return createMLflowRoutePath('/');
  }
  static get experimentObservatory() {
    return createMLflowRoutePath('/experiments');
  }
  static get experimentPage() {
    return createMLflowRoutePath('/experiments/:experimentId');
  }
  // Child routes for experiment page:
  static get experimentPageTabOverview() {
    return createMLflowRoutePath('/experiments/:experimentId/overview/:overviewTab');
  }
  static get experimentPageTabJourneyOverview() {
    return createMLflowRoutePath('/experiments/:experimentId/overview');
  }
  static get experimentPageTabDashboard() {
    return createMLflowRoutePath('/experiments/:experimentId/dashboard/:overviewTab');
  }
  static get experimentPageTabRuns() {
    return createMLflowRoutePath('/experiments/:experimentId/runs');
  }
  static get experimentPageTabTraceDetail() {
    return createMLflowRoutePath('/experiments/:experimentId/traces/:traceId');
  }
  static get experimentPageTabTraces() {
    return createMLflowRoutePath('/experiments/:experimentId/traces');
  }
  static get experimentPageTabChatSessions() {
    return createMLflowRoutePath('/experiments/:experimentId/chat-sessions');
  }
  static get experimentPageTabSingleChatSession() {
    return createMLflowRoutePath('/experiments/:experimentId/chat-sessions/:sessionId');
  }
  static get experimentPageTabModels() {
    return createMLflowRoutePath('/experiments/:experimentId/models');
  }
  static get experimentPageTabEvaluationRuns() {
    return createMLflowRoutePath('/experiments/:experimentId/evaluation-runs');
  }
  static get experimentPageTabIssues() {
    return createMLflowRoutePath('/experiments/:experimentId/issues');
  }
  static get experimentPageTabIssueDetectionRuns() {
    return createMLflowRoutePath('/experiments/:experimentId/issues/runs');
  }
  static get experimentPageTabEvaluationRunDetails() {
    return createMLflowRoutePath('/experiments/:experimentId/evaluation-runs/:runUuid/details');
  }
  static get experimentPageTabDatasets() {
    return createMLflowRoutePath('/experiments/:experimentId/datasets');
  }
  static get experimentPageTabDatasetDetail() {
    return createMLflowRoutePath('/experiments/:experimentId/datasets/:datasetId');
  }
  static get experimentPageTabScorers() {
    return createMLflowRoutePath('/experiments/:experimentId/judges');
  }
  static get experimentPageTabReviewQueue() {
    return createMLflowRoutePath('/experiments/:experimentId/review-queue');
  }
  static get experimentPageTabSettings() {
    return createMLflowRoutePath('/experiments/:experimentId/settings');
  }
  // Child routes for experiment page - end
  static get experimentLoggedModelDetailsPageTab() {
    return createMLflowRoutePath('/experiments/:experimentId/models/:loggedModelId/:tabName');
  }
  static get experimentLoggedModelDetailsPage() {
    return createMLflowRoutePath('/experiments/:experimentId/models/:loggedModelId');
  }
  static get experimentPageTabbed() {
    return createMLflowRoutePath('/experiments/:experimentId/:tabName');
  }
  static get experimentPageSearch() {
    return createMLflowRoutePath('/experiments/:experimentId/s');
  }
  static get runPage() {
    return createMLflowRoutePath('/experiments/:experimentId/runs/:runUuid');
  }
  // More flexible route path, supporting subpages (tabs) and multi-slash artifact paths.
  // Will eventually replace "runPage" above.
  static get runPageWithTab() {
    return createMLflowRoutePath('/experiments/:experimentId/runs/:runUuid/*');
  }
  static get runPageWithArtifact() {
    return createMLflowRoutePath('/experiments/:experimentId/runs/:runUuid/artifactPath/*');
  }
  // OSS experiment prompt page routes
  static get experimentPageTabPrompts() {
    return createMLflowRoutePath('/experiments/:experimentId/prompts');
  }
  static get experimentPageTabPromptDetails() {
    return createMLflowRoutePath('/experiments/:experimentId/prompts/:promptName');
  }
  static get runPageDirect() {
    return createMLflowRoutePath('/runs/:runUuid');
  }
  static get metricPage() {
    return createMLflowRoutePath('/metric/*');
  }
  static get compareRuns() {
    return createMLflowRoutePath('/compare-runs');
  }
  static get compareExperiments() {
    return createMLflowRoutePath('/compare-experiments');
  }
  static get compareExperimentsSearch() {
    return createMLflowRoutePath('/compare-experiments/:searchString');
  }
  /**
   * Route paths for prompts management.
   * Featured exclusively in open source MLflow.
   */
  static get promptsPage() {
    return createMLflowRoutePath('/prompts');
  }
  static get promptDetailsPage() {
    return createMLflowRoutePath('/prompts/:promptName');
  }
  static get experimentPageTabPlayground() {
    return createMLflowRoutePath('/experiments/:experimentId/playground');
  }
  static get settingsPage() {
    return createMLflowRoutePath('/settings');
  }
  static get settingsSectionPage() {
    return createMLflowRoutePath('/settings/:section');
  }
}

// Concrete routes and functions for generating parametrized paths
// eslint-disable-next-line @typescript-eslint/no-extraneous-class -- TODO(FEINF-4274)
class Routes {
  static get rootRoute() {
    return RoutePaths.rootRoute;
  }

  static get experimentsObservatoryRoute() {
    return RoutePaths.experimentObservatory;
  }

  static get experimentPageRoute() {
    return RoutePaths.experimentPage;
  }

  static get experimentPageSearchRoute() {
    return RoutePaths.experimentPageSearch;
  }

  static get settingsPageRoute() {
    return RoutePaths.settingsPage;
  }

  static getSettingsSectionRoute(section: string) {
    return generatePath(RoutePaths.settingsSectionPage, { section });
  }

  static getExperimentPageRoute(experimentId: string, isComparingRuns = false, shareState?: string) {
    const path = generatePath(RoutePaths.experimentPage, { experimentId });
    if (shareState) {
      return `${path}?viewStateShareKey=${shareState}`;
    }
    if (isComparingRuns) {
      return `${path}?isComparingRuns=true`;
    }
    return path;
  }

  static getExperimentPageTracesTabRoute(experimentId: string) {
    return `${Routes.getExperimentPageRoute(experimentId)}/traces`;
  }

  static getExperimentPageTabRoute(experimentId: string, tabName: ExperimentPageTabName) {
    if (tabName === TabName.Overview) {
      return generatePath(RoutePaths.experimentPageTabJourneyOverview, { experimentId });
    }
    if (tabName === TabName.Dashboard) {
      return generatePath(RoutePaths.experimentPageTabDashboard, {
        experimentId,
        overviewTab: OverviewTab.Usage,
      });
    }
    return generatePath(RoutePaths.experimentPageTabbed, { experimentId, tabName });
  }

  static getIssueDetectionRunsRoute(experimentId: string) {
    return generatePath(RoutePaths.experimentPageTabIssueDetectionRuns, { experimentId });
  }

  static getExperimentPageTabSingleChatSessionRoute(experimentId: string, sessionId: string) {
    // generatePath does not encode params; useParams decodes them, so encode here to keep `/`, `#`, `?`, `%` intact.
    return generatePath(RoutePaths.experimentPageTabSingleChatSession, {
      experimentId,
      sessionId: encodeURIComponent(sessionId),
    });
  }

  static getExperimentPageDatasetDetailRoute(experimentId: string, datasetId: string) {
    return generatePath(RoutePaths.experimentPageTabDatasetDetail, { experimentId, datasetId });
  }

  static getExperimentPagePlaygroundRoute(experimentId: string, { endpointName }: { endpointName?: string } = {}) {
    const path = generatePath(RoutePaths.experimentPageTabPlayground, { experimentId });
    if (!endpointName) {
      return path;
    }
    const params = new URLSearchParams({ [PLAYGROUND_ENDPOINT_QUERY_PARAM]: endpointName });
    return `${path}?${params.toString()}`;
  }

  static getExperimentLoggedModelDetailsPage(experimentId: string, loggedModelId: string) {
    return generatePath(RoutePaths.experimentLoggedModelDetailsPage, { experimentId, loggedModelId });
  }

  static getExperimentLoggedModelDetailsPageRoute(experimentId: string, loggedModelId: string, tabName?: string) {
    if (tabName) {
      return generatePath(RoutePaths.experimentLoggedModelDetailsPageTab, { experimentId, loggedModelId, tabName });
    }
    return generatePath(RoutePaths.experimentLoggedModelDetailsPage, { experimentId, loggedModelId });
  }

  static searchRunsByUser(experimentId: string, userId: string) {
    const path = generatePath(RoutePaths.experimentPage, { experimentId });
    const filterString = `attributes.user_id = '${userId}'`;
    return `${path}?searchFilter=${encodeURIComponent(filterString)}`;
  }

  static searchRunsByLifecycleStage(experimentId: string, lifecycleStage: string) {
    const path = generatePath(RoutePaths.experimentPage, { experimentId });
    return `${path}?lifecycleFilter=${lifecycleStage}`;
  }

  static getRunPageRoute(experimentId: string, runUuid: string, artifactPath: string | null = null) {
    if (artifactPath) {
      const encodedArtifactPath = artifactPath.split('/').map(encodeURIComponent).join('/');
      return this.getRunPageTabRoute(experimentId, runUuid, ['artifacts', encodedArtifactPath].join('/'));
    }
    return generatePath(RoutePaths.runPage, { experimentId, runUuid });
  }

  static getDirectRunPageRoute(runUuid: string) {
    return generatePath(RoutePaths.runPageDirect, { runUuid });
  }

  static getRunPageTabRoute(experimentId: string, runUuid: string, tabPath?: string) {
    return generatePath(RoutePaths.runPageWithTab, {
      experimentId,
      runUuid,
      '*': tabPath,
    });
  }

  static getEvaluationRunDetailsRoute(experimentId: string, runUuid: string) {
    return generatePath(RoutePaths.experimentPageTabEvaluationRunDetails, { experimentId, runUuid });
  }

  /**
   * Get route to the metric plot page
   * @param runUuids - Array of string run IDs to plot
   * @param metricKey - Primary metric key in plot, shown in page breadcrumb
   * @param experimentIds - IDs of experiments to link to from page breadcrumb
   * @param plotMetricKeys - Array of string metric keys to plot
   * @param plotLayout - Object containing plot layout information in Plotly format. See
   *   https://plot.ly/javascript/plotlyjs-events/#update-data for an idea of object structure
   * @param selectedXAxis - Enum (string) describing type of X axis (wall time, relative time, step)
   * @param yAxisLogScale - Boolean - if true, y axis should be displayed on a log scale
   *   (y axis scale is assumed to be linear otherwise)
   * @param lineSmoothness - Float, coefficient >= 0 describing how much line smoothing to apply
   * @param showPoint - Boolean, whether or not to show dots at individual data points in the metric
   *   line plot
   * @param deselectedCurves - Array of strings where each string describes a curve that was
   *   deselected / toggled off by the user (a curve that should not be displayed in the metric
   *   plot). Strings are of the form "<runId>-<metricKey>". We describe the plot in terms
   *   of deselected curves as we don't know a-priori which runs from
   *   runUuids contain which of the metric keys in plotMetricKeys
   * @param lastLinearYAxisRange - Array containing most recent bounds of a linear-scale y axis.
   *   Used to keep track of the most-recent linear y-axis plot range, to handle the specific
   *   case where we toggle a plot with negative y-axis bounds from linear to log scale,
   *   and then back to linear scale (we save the initial negative linear y-axis bounds so
   *   that we can restore them when converting from log back to linear scale)
   */
  static getMetricPageRoute(
    runUuids: string[],
    metricKey: string,
    experimentIds: string[],
    plotMetricKeys: string[] | null = null,
    plotLayout: any = {},
    selectedXAxis: 'wall' | 'step' | 'relative' = 'step',
    yAxisLogScale = false,
    lineSmoothness = 1,
    showPoint = false,
    deselectedCurves: string[] = [],
    lastLinearYAxisRange: string[] = [],
  ) {
    // If runs to display are specified (e.g. if user filtered to specific runs in a metric
    // comparison plot), embed them in the URL, otherwise default to metricKey
    const finalPlotMetricKeys = plotMetricKeys || [metricKey];
    // Convert boolean to enum to keep URL format extensible to adding new types of y axis scales
    const yAxisScale = yAxisLogScale ? 'log' : 'linear';

    const queryString =
      `?runs=${JSON.stringify(runUuids)}` +
      `&metric=${encodeURIComponent(JSON.stringify(metricKey))}` +
      `&experiments=${JSON.stringify(experimentIds)}` +
      `&plot_metric_keys=${encodeURIComponent(JSON.stringify(finalPlotMetricKeys))}` +
      `&plot_layout=${JSON.stringify(plotLayout)}` +
      `&x_axis=${selectedXAxis}` +
      `&y_axis_scale=${yAxisScale}` +
      `&line_smoothness=${lineSmoothness}` +
      `&show_point=${showPoint}` +
      `&deselected_curves=${JSON.stringify(deselectedCurves)}` +
      `&last_linear_y_axis_range=${JSON.stringify(lastLinearYAxisRange)}`;

    return `${generatePath(RoutePaths.metricPage)}${queryString}`;
  }

  static getCompareRunPageRoute(runUuids: string[], experimentIds: string[]) {
    const queryString = `?runs=${JSON.stringify(runUuids)}&experiments=${JSON.stringify(experimentIds)}`;
    return `${generatePath(RoutePaths.compareRuns)}${queryString}`;
  }

  static get compareRunPageRoute() {
    return RoutePaths.compareRuns;
  }
  static get compareExperimentsPageRoute() {
    return RoutePaths.compareExperiments;
  }
  static getCompareExperimentsPageRoute(experimentIds: string[]) {
    const queryString = `?experiments=${JSON.stringify(experimentIds.slice().sort())}`;
    const path = generatePath(RoutePaths.compareExperimentsSearch, { searchString: 's' });
    return `${path}${queryString}`;
  }

  /**
   * Routes for prompts management.
   * Featured exclusively in open source MLflow.
   */

  static get promptsPageRoute() {
    return RoutePaths.promptsPage;
  }

  static getPromptDetailsPageRoute(promptName: string, experimentId?: string) {
    if (experimentId) {
      return generatePath(RoutePaths.experimentPageTabPromptDetails, { experimentId, promptName });
    }
    return generatePath(RoutePaths.promptDetailsPage, { promptName });
  }
}

export default Routes;
