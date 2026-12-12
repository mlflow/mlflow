import React, { useContext } from 'react';
import type { RunsChartsGlobalImageChartConfig } from '../../experiment-page/models/ExperimentPageUIState';
import type { RunsChartsImageCardConfig } from '../runs-charts.types';
import { useServerInfo } from '../../../hooks/useServerInfo';

type ImageChartRunParamsConfig = Partial<Pick<RunsChartsImageCardConfig, 'showRunParams' | 'useGlobalShowRunParams'>>;

const RunsChartsGlobalImageChartConfigContext = React.createContext<RunsChartsGlobalImageChartConfig | undefined>(
  undefined,
);

/**
 * Provides the global image chart settings to the image charts rendered below it.
 */
export const RunsChartsGlobalImageChartConfigProvider = RunsChartsGlobalImageChartConfigContext.Provider;

export const useRunsChartsGlobalImageChartConfig = () => useContext(RunsChartsGlobalImageChartConfigContext);

/**
 * The server's default for showing run parameters, which applies until the global setting is changed.
 */
export const useDefaultImageChartShowRunParams = () => {
  const { data } = useServerInfo();
  return data?.image_chart_show_run_params ?? true;
};

export const getGlobalImageChartShowRunParams = (
  globalConfig?: RunsChartsGlobalImageChartConfig,
  defaultShowRunParams = true,
) => globalConfig?.showRunParams ?? defaultShowRunParams;

/**
 * Charts saved before the global setting existed have no `useGlobalShowRunParams`. Their
 * `showRunParams` was true unless someone turned it off, so only a false keeps the chart's own setting.
 */
export const isImageChartUsingGlobalShowRunParams = (config: ImageChartRunParamsConfig) =>
  config.useGlobalShowRunParams ?? config.showRunParams !== false;

export const getImageChartShowRunParams = (
  config: ImageChartRunParamsConfig,
  globalConfig?: RunsChartsGlobalImageChartConfig,
  defaultShowRunParams = true,
) =>
  isImageChartUsingGlobalShowRunParams(config)
    ? getGlobalImageChartShowRunParams(globalConfig, defaultShowRunParams)
    : config.showRunParams !== false;

/**
 * Returns whether an image chart shows the run parameters above its images.
 */
export const useImageChartShowRunParams = (config: ImageChartRunParamsConfig) => {
  const globalConfig = useRunsChartsGlobalImageChartConfig();
  const defaultShowRunParams = useDefaultImageChartShowRunParams();
  return getImageChartShowRunParams(config, globalConfig, defaultShowRunParams);
};
