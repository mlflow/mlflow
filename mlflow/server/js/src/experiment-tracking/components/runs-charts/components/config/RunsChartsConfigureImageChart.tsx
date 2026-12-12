import { useCallback } from 'react';
import type { RunsChartsCardConfig, RunsChartsImageCardConfig } from '../../runs-charts.types';
import { FormattedMessage, useIntl } from 'react-intl';
import { RunsChartsConfigureField } from './RunsChartsConfigure.common';
import {
  DialogCombobox,
  DialogComboboxContent,
  DialogComboboxOptionList,
  DialogComboboxOptionListCheckboxItem,
  DialogComboboxTrigger,
  Radio,
  Switch,
} from '@databricks/design-system';
import { useImageSliderStepMarks } from '../../hooks/useImageSliderStepMarks';
import type { RunsChartsRunData } from '../RunsCharts.common';
import { LineSmoothSlider } from '@mlflow/mlflow/src/experiment-tracking/components/LineSmoothSlider';
import {
  getImageChartShowRunParams,
  isImageChartUsingGlobalShowRunParams,
  useDefaultImageChartShowRunParams,
  useRunsChartsGlobalImageChartConfig,
} from '../../hooks/useImageChartShowRunParams';

export const RunsChartsConfigureImageChart = ({
  previewData,
  state,
  onStateChange,
  imageKeyList,
}: {
  previewData: RunsChartsRunData[];
  imageKeyList: string[];
  state: Partial<RunsChartsImageCardConfig>;
  onStateChange: (setter: (current: RunsChartsCardConfig) => RunsChartsImageCardConfig) => void;
}) => {
  const IMAGE_CONFIG_WIDTH = 275;

  const { stepMarks, maxMark, minMark } = useImageSliderStepMarks({
    data: previewData,
    selectedImageKeys: state.imageKeys || [],
  });

  const updateImageKeys = useCallback(
    (imageKeys: string[]) => {
      onStateChange((current) => {
        return { ...(current as RunsChartsImageCardConfig), imageKeys };
      });
    },
    [onStateChange],
  );

  const updateStep = useCallback(
    (step: number) => {
      onStateChange((current) => {
        return { ...(current as RunsChartsImageCardConfig), step };
      });
    },
    [onStateChange],
  );

  const globalImageChartConfig = useRunsChartsGlobalImageChartConfig();
  const defaultShowRunParams = useDefaultImageChartShowRunParams();
  const useGlobalShowRunParams = isImageChartUsingGlobalShowRunParams(state);

  const updateUseGlobalShowRunParams = useCallback(
    (useGlobal: boolean) => {
      onStateChange((current) => {
        const currentConfig = current as RunsChartsImageCardConfig;
        return {
          ...currentConfig,
          useGlobalShowRunParams: useGlobal,
          // A chart switched to its own setting starts from what it shows now
          showRunParams: getImageChartShowRunParams(currentConfig, globalImageChartConfig, defaultShowRunParams),
        };
      });
    },
    [onStateChange, globalImageChartConfig, defaultShowRunParams],
  );

  const updateShowRunParams = useCallback(
    (showRunParams: boolean) => {
      onStateChange((current) => {
        return { ...(current as RunsChartsImageCardConfig), showRunParams };
      });
    },
    [onStateChange],
  );

  const { formatMessage } = useIntl();

  const handleUpdate = (imageKey: string) => {
    onStateChange((current) => {
      const currentConfig = current as RunsChartsImageCardConfig;
      if (currentConfig.imageKeys?.includes(imageKey)) {
        return {
          ...currentConfig,
          imageKeys: currentConfig.imageKeys?.filter((key) => key !== imageKey),
        };
      } else {
        return { ...currentConfig, imageKeys: [...(currentConfig.imageKeys || []), imageKey] };
      }
    });
  };

  const handleClear = () => {
    onStateChange((current) => {
      return { ...(current as RunsChartsImageCardConfig), imageKeys: [] };
    });
  };

  return (
    <>
      <RunsChartsConfigureField
        title={formatMessage({
          defaultMessage: 'Images',
          description: 'Runs charts > components > config > RunsChartsConfigureImageGrid > Images section',
        })}
      >
        <DialogCombobox
          componentId="codegen_mlflow_app_src_experiment-tracking_components_runs-charts_components_config_runschartsconfigureimagechart.tsx_84"
          value={state.imageKeys}
          label="Images"
          multiSelect
        >
          <DialogComboboxTrigger onClear={handleClear} minWidth={IMAGE_CONFIG_WIDTH} />
          <DialogComboboxContent matchTriggerWidth>
            <DialogComboboxOptionList>
              {imageKeyList.map((imageKey) => {
                return (
                  <DialogComboboxOptionListCheckboxItem
                    key={imageKey}
                    value={imageKey}
                    onChange={handleUpdate}
                    checked={state.imageKeys?.includes(imageKey)}
                  />
                );
              })}
            </DialogComboboxOptionList>
          </DialogComboboxContent>
        </DialogCombobox>
      </RunsChartsConfigureField>
      <RunsChartsConfigureField title="Step">
        <LineSmoothSlider
          max={maxMark}
          min={minMark}
          marks={stepMarks}
          value={state.step}
          disabled={Object.keys(stepMarks).length <= 1}
          onChange={updateStep}
        />
      </RunsChartsConfigureField>
      <RunsChartsConfigureField
        title={formatMessage({
          defaultMessage: 'Run details',
          description: 'Runs charts > components > config > RunsChartsConfigureImageGrid > Run details section',
        })}
      >
        <Radio.Group
          componentId="mlflow.charts.image_grid_configure.use_global_show_run_params"
          name="use-global-show-run-params"
          value={useGlobalShowRunParams}
          onChange={({ target }) => updateUseGlobalShowRunParams(target.value === true)}
        >
          <Radio value>
            <FormattedMessage
              defaultMessage="Use workspace settings"
              description="Runs charts > components > config > RunsChartsConfigureImageGrid > Option to follow the global setting for showing run params"
            />
          </Radio>
          <Radio value={false}>
            <FormattedMessage
              defaultMessage="Custom"
              description="Runs charts > components > config > RunsChartsConfigureImageGrid > Option to set showing run params for this chart only"
            />
          </Radio>
        </Radio.Group>
        <Switch
          componentId="mlflow.charts.image_grid_configure.show_run_params"
          checked={getImageChartShowRunParams(state, globalImageChartConfig, defaultShowRunParams)}
          disabled={useGlobalShowRunParams}
          onChange={updateShowRunParams}
          label={formatMessage({
            defaultMessage: 'Show run parameters',
            description: 'Runs charts > components > config > RunsChartsConfigureImageGrid > Show run params toggle',
          })}
        />
      </RunsChartsConfigureField>
    </>
  );
};
