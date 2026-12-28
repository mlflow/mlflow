/**
 * NOTE: this code file was automatically migrated to TypeScript using ts-migrate and
 * may contain multiple `any` type annotations and `@ts-expect-error` directives.
 * If possible, please improve types while making changes to this file. If the type
 * annotations are already looking good, please remove this comment.
 */

import { escape } from 'lodash';
import React, { Component } from 'react';
import { getParams, getRunInfo } from '../reducers/Reducers';
import { connect } from 'react-redux';
import { FormUI, SimpleSelect, SimpleSelectOption, SimpleSelectOptionGroup, Spacer } from '@databricks/design-system';
import Utils from '../../common/utils/Utils';
import { getLatestMetrics } from '../reducers/MetricReducer';
import CompareRunUtil from './CompareRunUtil';
import { FormattedMessage, injectIntl, type IntlShape } from 'react-intl';
import { LazyPlot } from './LazyPlot';
import { CompareRunPlotContainer } from './CompareRunPlotContainer';
import { getStableColorForRun } from '../utils/RunNameUtils';

type CompareRunScatterImplProps = {
  runUuids: string[];
  runInfos: any[]; // TODO: PropTypes.instanceOf(RunInfo)
  metricLists: any[][];
  paramLists: any[][];
  runDisplayNames: string[];
  runColors: string[];
  intl: IntlShape;
};

type CompareRunScatterImplState = any;

export class CompareRunScatterImpl extends Component<CompareRunScatterImplProps, CompareRunScatterImplState> {
  // Size limits for displaying keys and values in our plot axes and tooltips
  static MAX_PLOT_KEY_LENGTH = 40;
  static MAX_PLOT_VALUE_LENGTH = 60;

  metricKeys: any;
  paramKeys: any;

  constructor(props: CompareRunScatterImplProps) {
    super(props);

    this.metricKeys = CompareRunUtil.getKeys(this.props.metricLists, false);
    this.paramKeys = CompareRunUtil.getKeys(this.props.paramLists, false);

    if (this.paramKeys.length + this.metricKeys.length < 2) {
      this.state = { disabled: true };
    } else {
      this.state = {
        disabled: false,
        x:
          this.paramKeys.length > 0
            ? {
                key: this.paramKeys[0],
                isMetric: false,
              }
            : {
                key: this.metricKeys[1],
                isMetric: true,
              },
        y:
          this.metricKeys.length > 0
            ? {
                key: this.metricKeys[0],
                isMetric: true,
              }
            : {
                key: this.paramKeys[1],
                isMetric: false,
              },
      };
    }
  }

  /**
   * Get the value of the metric/param described by {key, isMetric}, in run i
   */
  getValue(i: any, { key, isMetric }: any) {
    const value = CompareRunUtil.findInList((isMetric ? this.props.metricLists : this.props.paramLists)[i], key);
    return value === undefined ? value : (value as any).value;
  }

  getLegendLabel(index: number) {
    const shortId = (this.props.runUuids[index] ?? '').slice(0, 8);
    const startTime = this.props.runInfos[index]?.startTime;
    const timestamp = startTime ? Utils.formatTimestamp(startTime, this.props.intl) : '';
    return timestamp ? `${shortId} · ${timestamp}` : shortId;
  }

  render() {
    // @ts-expect-error TS(4111): Property 'disabled' comes from an index signature,... Remove this comment to see the full error message
    if (this.state.disabled) {
      return <div />;
    }

    const keyLength = CompareRunScatterImpl.MAX_PLOT_KEY_LENGTH;

    const points: { x: any; y: any; tooltip: string; index: number }[] = [];

    this.props.runInfos.forEach((_, index) => {
      // @ts-expect-error TS(4111): Property 'x' comes from an index signature, so it ... Remove this comment to see the full error message
      const x = this.getValue(index, this.state.x);
      // @ts-expect-error TS(4111): Property 'y' comes from an index signature, so it ... Remove this comment to see the full error message
      const y = this.getValue(index, this.state.y);
      if (x === undefined || y === undefined) {
        return;
      }
      points.push({ x, y, tooltip: this.getPlotlyTooltip(index), index });
    });

    const data = points.map((point) => ({
      x: [point.x],
      y: [point.y],
      text: [point.tooltip],
      name: this.getLegendLabel(point.index),
      hoverinfo: 'text',
      type: 'scattergl',
      mode: 'markers',
      marker: {
        size: 10,
        color: this.props.runColors[point.index],
      },
      showlegend: true,
    }));

    return (
      <CompareRunPlotContainer
        controls={
          <>
            <div>
              <FormUI.Label htmlFor="x-axis-selector">
                <FormattedMessage
                  defaultMessage="X-axis:"
                  description="Label text for x-axis in scatter plot comparison in MLflow"
                />
              </FormUI.Label>
              {this.renderSelect('x')}
            </div>
            <Spacer />
            <div>
              <FormUI.Label htmlFor="y-axis-selector">
                <FormattedMessage
                  defaultMessage="Y-axis:"
                  description="Label text for y-axis in scatter plot comparison in MLflow"
                />
              </FormUI.Label>
              {this.renderSelect('y')}
            </div>
          </>
        }
      >
        <LazyPlot
          data={data}
          layout={{
            margin: {
              t: 30,
            },
            // Leave room for wrapped legend entries without shrinking the plot area.
            height: 450 + 24 * Math.max(0, data.length - 4),
            showlegend: true,
            legend: {
              orientation: 'h',
              y: -0.25,
              title: {
                text: this.props.intl.formatMessage({
                  defaultMessage: 'Run ID',
                  description: 'Title above the run color legend on the scatter plot in MLflow compare runs',
                }),
              },
            },
            hovermode: 'closest',
            xaxis: {
              title: escape(Utils.truncateString(this.state['x'].key, keyLength)),
            },
            yaxis: {
              title: escape(Utils.truncateString(this.state['y'].key, keyLength)),
            },
          }}
          css={styles.plot}
          config={{
            responsive: true,
            displaylogo: false,
            scrollZoom: true,
            modeBarButtonsToRemove: [
              'sendDataToCloud',
              'select2d',
              'lasso2d',
              'resetScale2d',
              'hoverClosestCartesian',
              'hoverCompareCartesian',
            ],
          }}
          useResizeHandler
        />
      </CompareRunPlotContainer>
    );
  }

  renderSelect(axis: any) {
    return (
      <SimpleSelect
        componentId="codegen_mlflow_app_src_experiment-tracking_components_comparerunscatter.tsx_182"
        css={styles.select}
        id={axis + '-axis-selector'}
        onChange={({ target }) => {
          const { value } = target;
          const [prefix, ...keyParts] = value.split('-');
          const key = keyParts.join('-');
          const isMetric = prefix === 'metric';
          this.setState({ [axis]: { isMetric, key } });
        }}
        value={(this.state[axis].isMetric ? 'metric-' : 'param-') + this.state[axis].key}
      >
        <SimpleSelectOptionGroup label="Parameter">
          {this.paramKeys.map((p: any) => (
            <SimpleSelectOption key={'param-' + p} value={'param-' + p}>
              {p}
            </SimpleSelectOption>
          ))}
        </SimpleSelectOptionGroup>
        <SimpleSelectOptionGroup label="Metric">
          {this.metricKeys.map((m: any) => (
            <SimpleSelectOption key={'metric-' + m} value={'metric-' + m}>
              {m}
            </SimpleSelectOption>
          ))}
        </SimpleSelectOptionGroup>
      </SimpleSelect>
    );
  }

  getPlotlyTooltip(index: any) {
    const keyLength = CompareRunScatterImpl.MAX_PLOT_KEY_LENGTH;
    const valueLength = CompareRunScatterImpl.MAX_PLOT_VALUE_LENGTH;
    const runName = this.props.runDisplayNames[index];
    let result = `<b>${escape(runName)}</b><br>`;
    const paramList = this.props.paramLists[index];
    paramList.forEach((p) => {
      result +=
        escape(Utils.truncateString(p.key, keyLength)) +
        ': ' +
        escape(Utils.truncateString(p.value, valueLength)) +
        '<br>';
    });
    const metricList = this.props.metricLists[index];
    if (metricList.length > 0) {
      result += paramList.length > 0 ? '<br>' : '';
      metricList.forEach((m) => {
        result += escape(Utils.truncateString(m.key, keyLength)) + ': ' + Utils.formatMetric(m.value) + '<br>';
      });
    }
    return result;
  }
}

const styles = {
  select: {
    width: '100%',
  },
  plot: {
    width: '100%',
  },
};

const mapStateToProps = (state: any, ownProps: any) => {
  const runInfos: any = [];
  const metricLists: any = [];
  const paramLists: any = [];
  const runColors: string[] = [];
  const { runUuids } = ownProps;
  const colorByRunUuid = state.entities.colorByRunUuid || {};
  runUuids.forEach((runUuid: any) => {
    runInfos.push(getRunInfo(runUuid, state));
    metricLists.push(Object.values(getLatestMetrics(runUuid, state)));
    paramLists.push(Object.values(getParams(runUuid, state)));
    runColors.push(colorByRunUuid[runUuid] || getStableColorForRun(runUuid));
  });
  return { runInfos, metricLists, paramLists, runColors };
};

export const CompareRunScatter = connect(mapStateToProps)(injectIntl(CompareRunScatterImpl));
