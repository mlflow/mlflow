/**
 * NOTE: this code file was automatically migrated to TypeScript using ts-migrate and
 * may contain multiple `any` type annotations and `@ts-expect-error` directives.
 * If possible, please improve types while making changes to this file. If the type
 * annotations are already looking good, please remove this comment.
 */

import React, { Component } from 'react';
import { connect } from 'react-redux';
import { injectIntl, FormattedMessage, type IntlShape } from 'react-intl';
import { Spacer, Switch, Tabs, Tooltip, Typography, useDesignSystemTheme } from '@databricks/design-system';

import { getExperiment, getParams, getRunInfo, getRunTags } from '../reducers/Reducers';
import './CompareRunView.css';
import { CompareRunScatter } from './CompareRunScatter';
import { CompareRunBar } from './CompareRunBar';
import { CompareRunBox } from './CompareRunBox';
import CompareRunContour from './CompareRunContour';
import Routes from '../routes';
import { Link } from '../../common/utils/RoutingUtils';
import { getLatestMetrics } from '../reducers/MetricReducer';
import CompareRunUtil from './CompareRunUtil';
import Utils from '../../common/utils/Utils';
import ParallelCoordinatesPlotPanel from './ParallelCoordinatesPlotPanel';
import { PageHeader } from '../../shared/building_blocks/PageHeader';
import { CollapsibleSection } from '../../common/components/CollapsibleSection';
import type { RunInfoEntity } from '../types';
import { CompareRunArtifactView } from './CompareRunArtifactView';
import type { ScrollParams } from 'react-virtualized';
import type { CompareRunMetricTableRef } from '@mlflow/mlflow/src/experiment-tracking/components/CompareRunMetricTable';
import { CompareRunMetricTable } from '@mlflow/mlflow/src/experiment-tracking/components/CompareRunMetricTable';

type CompareRunViewProps = {
  experiments: any[]; // TODO: PropTypes.instanceOf(Experiment)
  experimentIds: string[];
  comparedExperimentIds?: string[];
  hasComparedExperimentsBefore?: boolean;
  runInfos: RunInfoEntity[];
  runUuids: string[];
  metricLists: any[][];
  paramLists: any[][];
  tagLists: any[][];
  runNames: string[];
  runDisplayNames: string[];
  colorByRunUuid: Record<string, string>;
  intl: IntlShape;
};

type CompareRunViewState = any;
class CompareRunView extends Component<CompareRunViewProps, CompareRunViewState> {
  compareRunViewRef: any;
  runDetailsTableRef: any;
  compareRunMetricTableRef: React.MutableRefObject<CompareRunMetricTableRef | null>;

  constructor(props: CompareRunViewProps) {
    super(props);
    this.state = {
      tableWidth: null,
      onlyShowParamDiff: false,
      onlyShowTagDiff: false,
      onlyShowMetricDiff: false,
    };
    this.onResizeHandler = this.onResizeHandler.bind(this);
    this.onCompareRunTableScrollHandler = this.onCompareRunTableScrollHandler.bind(this);

    this.runDetailsTableRef = React.createRef();
    this.compareRunViewRef = React.createRef();
    this.compareRunMetricTableRef = React.createRef();
  }

  onResizeHandler(e: any) {
    const table = this.runDetailsTableRef.current;
    if (table !== null) {
      const containerWidth = table.clientWidth;
      this.setState({ tableWidth: containerWidth });
    }
  }

  updateScrollLeftForCompareTables(scrollLeft: number) {
    const blocks = this.compareRunViewRef.current?.querySelectorAll('.mlflow-compare-run-table') || [];
    blocks.forEach((_: any, index: any) => {
      const block = blocks[index];
      block.scrollLeft = scrollLeft;
    });
    this.compareRunMetricTableRef.current?.setScrollLeft(scrollLeft);
  }

  onCompareRunTableScrollHandler(e: any) {
    this.updateScrollLeftForCompareTables(e.target.scrollLeft);
  }

  onCompareRunMetricTableScrollHandler(e: ScrollParams) {
    this.updateScrollLeftForCompareTables(e.scrollLeft);
  }

  componentDidMount() {
    const pageTitle = this.props.intl.formatMessage(
      {
        description: 'Page title for the compare runs page',
        defaultMessage: 'Comparing {runs} MLflow Runs',
      },
      {
        runs: this.props.runInfos.length,
      },
    );
    Utils.updatePageTitle(pageTitle);

    window.addEventListener('resize', this.onResizeHandler, true);
    window.dispatchEvent(new Event('resize'));
  }

  componentWillUnmount() {
    // Avoid registering `onResizeHandler` every time this component mounts
    window.removeEventListener('resize', this.onResizeHandler, true);
  }

  getTableColumnWidth() {
    const minColWidth = 200;
    let colWidth = minColWidth;

    // @ts-expect-error TS(4111): Property 'tableWidth' comes from an index signatur... Remove this comment to see the full error message
    if (this.state.tableWidth !== null) {
      // @ts-expect-error TS(4111): Property 'tableWidth' comes from an index signatur... Remove this comment to see the full error message
      colWidth = Math.round(this.state.tableWidth / (this.props.runInfos.length + 1));
      if (colWidth < minColWidth) {
        colWidth = minColWidth;
      }
    }
    return colWidth;
  }

  renderExperimentNameRowItems() {
    const { experiments } = this.props;
    const experimentNameMap = Utils.getExperimentNameMap(Utils.sortExperimentsById(experiments));
    return this.props.runInfos.map(({ experimentId, runUuid }) => {
      // @ts-expect-error TS(7053): Element implicitly has an 'any' type because expre... Remove this comment to see the full error message
      const { name, basename } = experimentNameMap[experimentId];
      return (
        <td className="meta-info" key={runUuid}>
          <Link
            componentId="mlflow.experiment_tracking.compare_runs.experiment_name_link"
            to={Routes.getExperimentPageRoute(experimentId)}
            title={name}
          >
            {basename}
          </Link>
        </td>
      );
    });
  }

  hasMultipleExperiments() {
    return this.props.experimentIds.length > 1;
  }

  shouldShowExperimentNameRow() {
    return this.props.hasComparedExperimentsBefore || this.hasMultipleExperiments();
  }

  getExperimentPageLink(experimentId: any, experimentName: any) {
    return (
      <Link
        componentId="mlflow.experiment_tracking.compare_runs.experiment_link"
        to={Routes.getExperimentPageRoute(experimentId)}
      >
        {experimentName}
      </Link>
    );
  }

  getCompareExperimentsPageLinkText(numExperiments: any) {
    return (
      <FormattedMessage
        defaultMessage="Displaying Runs from {numExperiments} Experiments"
        description="Breadcrumb nav item to link to compare-experiments page on compare runs page"
        values={{ numExperiments }}
      />
    );
  }

  getCompareExperimentsPageLink(experimentIds: any) {
    return (
      <Link
        componentId="mlflow.experiment_tracking.compare_runs.compare_experiments_link"
        to={Routes.getCompareExperimentsPageRoute(experimentIds)}
      >
        {this.getCompareExperimentsPageLinkText(experimentIds.length)}
      </Link>
    );
  }

  getExperimentLink() {
    const { comparedExperimentIds, hasComparedExperimentsBefore, experimentIds, experiments } = this.props;

    // Do not attempt to construct experiment links if they are not loaded
    if (!experimentIds[0] || !experiments[0]) {
      return '';
    }

    if (hasComparedExperimentsBefore) {
      return this.getCompareExperimentsPageLink(comparedExperimentIds);
    }

    if (this.hasMultipleExperiments()) {
      return this.getCompareExperimentsPageLink(experimentIds);
    }

    return this.getExperimentPageLink(experimentIds[0], experiments[0].name);
  }

  getTitle() {
    return this.hasMultipleExperiments() ? (
      <FormattedMessage
        defaultMessage="Comparing {numRuns} Runs from {numExperiments} Experiments"
        description="Breadcrumb title for compare runs page with multiple experiments"
        values={{
          numRuns: this.props.runInfos.length,
          numExperiments: this.props.experimentIds.length,
        }}
      />
    ) : (
      <FormattedMessage
        defaultMessage="Comparing {numRuns} Runs from 1 Experiment"
        description="Breadcrumb title for compare runs page with single experiment"
        values={{
          numRuns: this.props.runInfos.length,
        }}
      />
    );
  }

  renderParamTable(colWidth: any) {
    const dataRows = this.renderDataRows(
      this.props.paramLists,
      colWidth,
      // @ts-expect-error TS(4111): Property 'onlyShowParamDiff' comes from an index s... Remove this comment to see the full error message
      this.state.onlyShowParamDiff,
      true,
      (key: any, data: any) => key,
      (value) => {
        try {
          const jsonValue = parsePythonDictString(value);

          // Pretty print if parsed value is an object or array
          if (typeof jsonValue === 'object' && jsonValue !== null) {
            return this.renderPrettyJson(jsonValue);
          } else {
            return value;
          }
        } catch (e) {
          return value;
        }
      },
    );
    if (dataRows.length === 0) {
      return (
        <h2>
          <FormattedMessage
            defaultMessage="No parameters to display."
            description="Text shown when there are no parameters to display"
          />
        </h2>
      );
    }
    return (
      <CompareRunTable
        className="table mlflow-compare-table mlflow-compare-run-table"
        css={{ maxHeight: '500px' }}
        onScroll={this.onCompareRunTableScrollHandler}
      >
        <tbody>{dataRows}</tbody>
      </CompareRunTable>
    );
  }

  renderPrettyJson(jsonValue: any) {
    return <pre>{JSON.stringify(jsonValue, null, 2)}</pre>;
  }

  renderMetricTable(colWidth: any, experimentIds: any) {
    const preparedRows = this.prepareDataRows(
      this.props.metricLists,
      // @ts-expect-error TS(4111): Property 'onlyShowMetricDiff' comes from an index ... Remove this comment to see the full error message
      this.state.onlyShowMetricDiff,
      false,
    );
    if (preparedRows.length === 0) {
      return (
        <h2>
          <FormattedMessage
            defaultMessage="No metrics to display."
            description="Text shown when there are no metrics to display"
          />
        </h2>
      );
    }
    return (
      <CompareRunMetricTable
        ref={this.compareRunMetricTableRef}
        colWidth={colWidth}
        experimentIds={experimentIds}
        runInfos={this.props.runInfos}
        metricRows={preparedRows}
        onScroll={(e) => this.onCompareRunMetricTableScrollHandler(e)}
      />
    );
  }

  renderArtifactTable(colWidth: any) {
    return <CompareRunArtifactView runUuids={this.props.runUuids} runInfos={this.props.runInfos} colWidth={colWidth} />;
  }

  renderTagTable(colWidth: any) {
    const dataRows = this.renderDataRows(
      this.props.tagLists,
      colWidth,
      // @ts-expect-error TS(4111): Property 'onlyShowTagDiff' comes from an index sig... Remove this comment to see the full error message
      this.state.onlyShowTagDiff,
      true,
    );
    if (dataRows.length === 0) {
      return (
        <h2>
          <FormattedMessage
            defaultMessage="No tags to display."
            description="Text shown when there are no tags to display"
          />
        </h2>
      );
    }
    return (
      <CompareRunTable
        className="table mlflow-compare-table mlflow-compare-run-table"
        css={{ maxHeight: '500px' }}
        onScroll={this.onCompareRunTableScrollHandler}
      >
        <tbody>{dataRows}</tbody>
      </CompareRunTable>
    );
  }

  renderTimeRows(colWidthStyle: any) {
    const unknown = (
      <FormattedMessage
        defaultMessage="(unknown)"
        description="Filler text when run's time information is unavailable"
      />
    );
    const getTimeAttributes = (runInfo: RunInfoEntity) => {
      const startTime = runInfo.startTime;
      const endTime = runInfo.endTime;
      return {
        runUuid: runInfo.runUuid,
        startTime: startTime ? Utils.formatTimestamp(startTime, this.props.intl) : unknown,
        endTime: endTime ? Utils.formatTimestamp(endTime, this.props.intl) : unknown,
        duration: startTime && endTime ? Utils.getDuration(startTime, endTime) : unknown,
      };
    };
    const timeAttributes = this.props.runInfos.map(getTimeAttributes);
    const rows = [
      {
        key: 'startTime',
        title: (
          <FormattedMessage
            defaultMessage="Start Time:"
            description="Row title for the start time of runs on the experiment compare runs page"
          />
        ),
        data: timeAttributes.map(({ runUuid, startTime }) => [runUuid, startTime]),
      },
      {
        key: 'endTime',
        title: (
          <FormattedMessage
            defaultMessage="End Time:"
            description="Row title for the end time of runs on the experiment compare runs page"
          />
        ),
        data: timeAttributes.map(({ runUuid, endTime }) => [runUuid, endTime]),
      },
      {
        key: 'duration',
        title: (
          <FormattedMessage
            defaultMessage="Duration:"
            description="Row title for the duration of runs on the experiment compare runs page"
          />
        ),
        data: timeAttributes.map(({ runUuid, duration }) => [runUuid, duration]),
      },
    ];
    return rows.map(({ key, title, data }) => (
      <tr key={key}>
        <th scope="row" className="head-value mlflow-sticky-header" css={colWidthStyle}>
          {title}
        </th>
        {data.map(([runUuid, value]) => (
          <td className="data-value" key={runUuid as string} css={colWidthStyle}>
            <Tooltip
              componentId="mlflow.legacy_compare_run.time_row"
              content={value}
              side="top"
              align="end"
              maxWidth={400}
            >
              <Typography.Text>{value}</Typography.Text>
            </Tooltip>
          </td>
        ))}
      </tr>
    ));
  }

  render() {
    const { experimentIds } = this.props;
    const { runInfos, runNames, paramLists, metricLists, runUuids } = this.props;

    const colWidth = this.getTableColumnWidth();
    const colWidthStyle = this.genWidthStyle(colWidth);

    const title = this.getTitle();
    /* eslint-disable-next-line prefer-const */
    let breadcrumbs = [this.getExperimentLink()];

    const paramsLabel = this.props.intl.formatMessage({
      defaultMessage: 'Parameters',
      description: 'Row group title for parameters of runs on the experiment compare runs page',
    });

    const metricsLabel = this.props.intl.formatMessage({
      defaultMessage: 'Metrics',
      description: 'Row group title for metrics of runs on the experiment compare runs page',
    });

    const artifactsLabel = this.props.intl.formatMessage({
      defaultMessage: 'Artifacts',
      description: 'Row group title for artifacts of runs on the experiment compare runs page',
    });

    const tagsLabel = this.props.intl.formatMessage({
      defaultMessage: 'Tags',
      description: 'Row group title for tags of runs on the experiment compare runs page',
    });
    const diffOnlyLabel = this.props.intl.formatMessage({
      defaultMessage: 'Show diff only',
      description:
        'Label next to the switch that controls displaying only differing values in comparision tables on the compare runs page',
    });

    return (
      <div className="CompareRunView" ref={this.compareRunViewRef}>
        <PageHeader title={title} breadcrumbs={breadcrumbs} spacerSize="xs" />
        <CollapsibleSection
          title={this.props.intl.formatMessage({
            defaultMessage: 'Visualizations',
            description: 'Tabs title for plots on the compare runs page',
          })}
        >
          <Tabs.Root componentId="mlflow.compare-runs.visualizations-tabs" defaultValue="parallel-coordinates-plot">
            <Tabs.List>
              <Tabs.Trigger value="parallel-coordinates-plot">
                <FormattedMessage
                  defaultMessage="Parallel Coordinates Plot"
                  description="Tab pane title for parallel coordinate plots on the compare runs page"
                />
              </Tabs.Trigger>
              <Tabs.Trigger value="scatter-plot">
                <FormattedMessage
                  defaultMessage="Scatter Plot"
                  description="Tab pane title for scatterplots on the compare runs page"
                />
              </Tabs.Trigger>
              <Tabs.Trigger value="box-plot">
                <FormattedMessage
                  defaultMessage="Box Plot"
                  description="Tab pane title for box plot on the compare runs page"
                />
              </Tabs.Trigger>
              <Tabs.Trigger value="bar-chart">
                <FormattedMessage
                  defaultMessage="Bar Chart"
                  description="Tab pane title for the bar chart on the compare runs page"
                />
              </Tabs.Trigger>
              <Tabs.Trigger value="contour-plot">
                <FormattedMessage
                  defaultMessage="Contour Plot"
                  description="Tab pane title for contour plots on the compare runs page"
                />
              </Tabs.Trigger>
            </Tabs.List>
            <Tabs.Content value="parallel-coordinates-plot">
              <ParallelCoordinatesPlotPanel runUuids={this.props.runUuids} />
            </Tabs.Content>
            <Tabs.Content value="scatter-plot">
              <CompareRunScatter runUuids={this.props.runUuids} runDisplayNames={this.props.runDisplayNames} />
            </Tabs.Content>
            <Tabs.Content value="box-plot">
              <CompareRunBox
                runUuids={runUuids}
                runInfos={runInfos}
                paramLists={paramLists}
                metricLists={metricLists}
              />
            </Tabs.Content>
            <Tabs.Content value="bar-chart">
              <CompareRunBar
                runInfos={runInfos}
                runDisplayNames={this.props.runDisplayNames}
                paramLists={paramLists}
                metricLists={metricLists}
                colorByRunUuid={this.props.colorByRunUuid}
              />
            </Tabs.Content>
            <Tabs.Content value="contour-plot">
              <CompareRunContour runUuids={this.props.runUuids} runDisplayNames={this.props.runDisplayNames} />
            </Tabs.Content>
          </Tabs.Root>
        </CollapsibleSection>
        <CollapsibleSection
          title={this.props.intl.formatMessage({
            defaultMessage: 'Run details',
            description: 'Compare table title on the compare runs page',
          })}
        >
          <CompareRunTable
            className="table mlflow-compare-table mlflow-compare-run-table"
            ref={this.runDetailsTableRef}
            onScroll={this.onCompareRunTableScrollHandler}
          >
            <thead>
              <tr>
                <th scope="row" className="head-value mlflow-sticky-header" css={colWidthStyle}>
                  <FormattedMessage
                    defaultMessage="Run ID:"
                    description="Row title for the run id on the experiment compare runs page"
                  />
                </th>
                {this.props.runInfos.map((r) => (
                  <th scope="row" className="data-value" key={r.runUuid} css={colWidthStyle}>
                    <Tooltip
                      componentId="mlflow.legacy_compare_run.run_id"
                      content={r.runUuid}
                      side="top"
                      align="end"
                      maxWidth={400}
                    >
                      <Link
                        componentId="mlflow.experiment_tracking.compare_runs.run_uuid_link"
                        to={Routes.getRunPageRoute(r.experimentId ?? '0', r.runUuid ?? '')}
                      >
                        {r.runUuid}
                      </Link>
                    </Tooltip>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row" className="head-value mlflow-sticky-header" css={colWidthStyle}>
                  <FormattedMessage
                    defaultMessage="Run Name:"
                    description="Row title for the run name on the experiment compare runs page"
                  />
                </th>
                {runNames.map((runName, i) => {
                  return (
                    <td className="data-value" key={runInfos[i].runUuid} css={colWidthStyle}>
                      <div className="truncate-text single-line">
                        <Tooltip
                          componentId="mlflow.legacy_compare_run.run_name"
                          content={runName}
                          side="top"
                          align="end"
                          maxWidth={400}
                        >
                          <Typography.Text>{runName}</Typography.Text>
                        </Tooltip>
                      </div>
                    </td>
                  );
                })}
              </tr>
              {this.renderTimeRows(colWidthStyle)}
              {this.shouldShowExperimentNameRow() && (
                <tr>
                  <th scope="row" className="data-value">
                    <FormattedMessage
                      defaultMessage="Experiment Name:"
                      description="Row title for the experiment IDs of runs on the experiment compare runs page"
                    />
                  </th>
                  {this.renderExperimentNameRowItems()}
                </tr>
              )}
            </tbody>
          </CompareRunTable>
        </CollapsibleSection>
        <CollapsibleSection title={paramsLabel}>
          <Switch
            componentId="codegen_mlflow_app_src_experiment-tracking_components_comparerunview.tsx_570"
            label={diffOnlyLabel}
            aria-label={[paramsLabel, diffOnlyLabel].join(' - ')}
            // @ts-expect-error TS(4111): Property 'onlyShowParamDiff' comes from an index s... Remove this comment to see the full error message
            checked={this.state.onlyShowParamDiff}
            onChange={(checked, e) => this.setState({ onlyShowParamDiff: checked })}
          />
          <Spacer size="lg" />
          {this.renderParamTable(colWidth)}
        </CollapsibleSection>
        <CollapsibleSection title={metricsLabel}>
          <Switch
            componentId="codegen_mlflow_app_src_experiment-tracking_components_comparerunview.tsx_581"
            label={diffOnlyLabel}
            aria-label={[metricsLabel, diffOnlyLabel].join(' - ')}
            // @ts-expect-error TS(4111): Property 'onlyShowMetricDiff' comes from an index ... Remove this comment to see the full error message
            checked={this.state.onlyShowMetricDiff}
            onChange={(checked, e) => this.setState({ onlyShowMetricDiff: checked })}
          />
          <Spacer size="lg" />
          {this.renderMetricTable(colWidth, experimentIds)}
        </CollapsibleSection>
        <CollapsibleSection title={artifactsLabel}>{this.renderArtifactTable(colWidth)}</CollapsibleSection>
        <CollapsibleSection title={tagsLabel}>
          <Switch
            componentId="codegen_mlflow_app_src_experiment-tracking_components_comparerunview.tsx_592"
            label={diffOnlyLabel}
            aria-label={[tagsLabel, diffOnlyLabel].join(' - ')}
            // @ts-expect-error TS(4111): Property 'onlyShowTagDiff' comes from an index sig... Remove this comment to see the full error message
            checked={this.state.onlyShowTagDiff}
            onChange={(checked, e) => this.setState({ onlyShowTagDiff: checked })}
          />
          <Spacer size="lg" />
          {this.renderTagTable(colWidth)}
        </CollapsibleSection>
      </div>
    );
  }

  genWidthStyle(width: any) {
    return {
      width: `${width}px`,
      minWidth: `${width}px`,
      maxWidth: `${width}px`,
    };
  }

  prepareDataRows(list: any, onlyShowDiff: any, highlightDiff = false) {
    // @ts-expect-error TS(2554): Expected 2 arguments, but got 1.
    const keys = CompareRunUtil.getKeys(list);
    const data = {};
    const checkHasDiff = (values: any) => values.some((x: any) => x !== values[0]);
    // @ts-expect-error TS(7053): Element implicitly has an 'any' type because expre... Remove this comment to see the full error message
    keys.forEach((k) => (data[k] = { values: Array(list.length).fill(undefined) }));
    list.forEach((records: any, i: any) => {
      // @ts-expect-error TS(7053): Element implicitly has an 'any' type because expre... Remove this comment to see the full error message
      records.forEach((r: any) => (data[r.key].values[i] = r.value));
    });
    // @ts-expect-error TS(7053): Element implicitly has an 'any' type because expre... Remove this comment to see the full error message
    keys.forEach((k) => (data[k].hasDiff = checkHasDiff(data[k].values)));

    return (
      keys
        // @ts-expect-error TS(7053): Element implicitly has an 'any' type because expre... Remove this comment to see the full error message
        .filter((k) => !onlyShowDiff || data[k].hasDiff)
        .map((k) => {
          // @ts-expect-error TS(7053): Element implicitly has an 'any' type because expre... Remove this comment to see the full error message
          const { values, hasDiff } = data[k];
          return {
            key: k,
            highlightDiff: highlightDiff && hasDiff,
            values,
          };
        })
    );
  }

  // eslint-disable-next-line no-unused-vars
  renderDataRows(
    list: any,
    colWidth: any,
    onlyShowDiff: any,
    highlightDiff = false,
    headerMap = (key: any, data: any) => key,
    formatter = (value: any) => value,
  ) {
    const preparedRows = this.prepareDataRows(list, onlyShowDiff, highlightDiff);
    const colWidthStyle = this.genWidthStyle(colWidth);

    return preparedRows.map((row) => {
      const rowClass = row.highlightDiff ? 'diff-row' : undefined;
      return (
        <tr key={row.key} className={rowClass}>
          <th scope="row" className="head-value mlflow-sticky-header" css={colWidthStyle}>
            {headerMap(row.key, row.values)}
          </th>
          {row.values.map((value: any, i: any) => {
            const cellText = value === undefined ? '' : formatter(value);
            return (
              <td className="data-value" key={this.props.runInfos[i].runUuid} css={colWidthStyle}>
                <Tooltip
                  componentId="mlflow.compare_runs.data_cell"
                  content={cellText}
                  side="top"
                  align="start"
                  maxWidth={400}
                >
                  <span className="truncate-text single-line">{cellText}</span>
                </Tooltip>
              </td>
            );
          })}
        </tr>
      );
    });
  }
}

const mapStateToProps = (state: any, ownProps: any) => {
  const { comparedExperimentIds, hasComparedExperimentsBefore } = state.compareExperiments;
  const runInfos: any = [];
  const metricLists: any = [];
  const paramLists: any = [];
  const tagLists: any = [];
  const runNames: any = [];
  const runDisplayNames: any = [];
  const { experimentIds, runUuids } = ownProps;
  const experiments = experimentIds.map((experimentId: any) => getExperiment(experimentId, state));
  runUuids.forEach((runUuid: any) => {
    const runInfo = getRunInfo(runUuid, state);
    // Skip processing data if run info is not available yet
    if (!runInfo) {
      return;
    }
    runInfos.push(runInfo);
    metricLists.push(Object.values(getLatestMetrics(runUuid, state)));
    paramLists.push(Object.values(getParams(runUuid, state)));
    const runTags = getRunTags(runUuid, state);
    const visibleTags = Utils.getVisibleTagValues(runTags).map(([key, value]) => ({
      key,
      value,
    }));
    tagLists.push(visibleTags);
    runDisplayNames.push(Utils.getRunDisplayName(runInfo, runUuid));
    runNames.push(Utils.getRunName(runInfo));
  });
  return {
    experiments,
    runInfos,
    metricLists,
    paramLists,
    tagLists,
    runNames,
    runDisplayNames,
    colorByRunUuid: state.entities.colorByRunUuid || {},
    comparedExperimentIds,
    hasComparedExperimentsBefore,
  };
};

/**
 * Parse a Python dictionary in string format into a JSON object.
 * @param value The Python dictionary string to parse
 * @returns The parsed JSON object, or null if parsing fails
 */
const parsePythonDictString = (value: string) => {
  try {
    const jsonString = value.replace(/'/g, '"');
    return JSON.parse(jsonString);
  } catch (e) {
    return null;
  }
};

const CompareRunTable = React.forwardRef<HTMLTableElement, React.ComponentPropsWithoutRef<'table'>>(
  function CompareRunTable({ style, ...props }, ref) {
    const { theme } = useDesignSystemTheme();
    return (
      <table
        ref={ref}
        style={
          {
            '--mlflow-compare-border-color': theme.colors.border,
            '--mlflow-compare-header-color': theme.colors.textPrimary,
            '--mlflow-compare-header-bg': theme.colors.backgroundSecondary,
            '--mlflow-compare-diff-bg': theme.colors.backgroundWarning,
            '--mlflow-compare-diff-color': theme.colors.textSecondary,
            '--mlflow-compare-hover-bg': theme.colors.backgroundSecondary,
            ...style,
          } as React.CSSProperties
        }
        {...props}
      />
    );
  },
);

export default connect(mapStateToProps)(injectIntl(CompareRunView));
