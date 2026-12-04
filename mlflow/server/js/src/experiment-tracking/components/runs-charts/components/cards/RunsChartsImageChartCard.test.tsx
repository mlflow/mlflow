import { beforeEach, describe, expect, jest, test } from '@jest/globals';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { useState } from 'react';
import { IntlProvider } from 'react-intl';
import { DesignSystemProvider } from '@databricks/design-system';
import { RunsChartsImageChartCard } from './RunsChartsImageChartCard';
import type { RunsChartsRunData } from '../RunsCharts.common';
import type { ExperimentRunsChartsUIConfiguration } from '../../../experiment-page/models/ExperimentPageUIState';
import { createExperimentPageUIState } from '../../../experiment-page/models/ExperimentPageUIState';
import {
  RunsChartsUIConfigurationContextProvider,
  useConfirmChartCardConfigurationFn,
} from '../../hooks/useRunsChartsUIConfiguration';
import { RunsChartsImageCardConfig } from '../../runs-charts.types';
import { RunsChartsGlobalImageChartConfigProvider } from '../../hooks/useImageChartShowRunParams';
import { RunsChartsGlobalChartSettingsDropdown } from '../RunsChartsGlobalChartSettingsDropdown';
import { LOG_IMAGE_TAG_INDICATOR } from '@mlflow/mlflow/src/experiment-tracking/constants';

// Server-info as the server reports it; tests change the default it advertises.
const mockServerInfo: { data?: { image_chart_show_run_params?: boolean } } = {};
jest.mock('../../../../hooks/useServerInfo', () => ({
  useServerInfo: () => mockServerInfo,
}));

const IMAGE_KEY = 'sample_output';

const buildImageCardConfig = (): RunsChartsImageCardConfig => ({
  ...new RunsChartsImageCardConfig(false, 'image-card-1'),
  imageKeys: [IMAGE_KEY],
});

const buildRunData = (): RunsChartsRunData =>
  ({
    uuid: 'run-1',
    displayName: 'training-run',
    metrics: {},
    params: { lr: { key: 'lr', value: 0.1 } },
    tags: { [LOG_IMAGE_TAG_INDICATOR]: { key: LOG_IMAGE_TAG_INDICATOR, value: 'true' } },
    images: {
      [IMAGE_KEY]: {
        sample_output_step_0: { filepath: 'a.png', step: 0, key: IMAGE_KEY } as any,
      },
    },
  }) as unknown as RunsChartsRunData;

describe('RunsChartsImageChartCard', () => {
  beforeEach(() => {
    mockServerInfo.data = undefined;
  });

  // Renders the card the way it appears on the runs page, alongside a helper button that
  // flips `showRunParams` through the same global-config path the configuration modal uses.
  const renderCard = (cardConfig: Partial<RunsChartsImageCardConfig> = buildImageCardConfig()) => {
    const TestComponent = () => {
      const [uiState, setUIState] = useState<ExperimentRunsChartsUIConfiguration>({
        ...createExperimentPageUIState(),
        compareRunCharts: [cardConfig as RunsChartsImageCardConfig],
      });

      const config = uiState.compareRunCharts?.[0] as RunsChartsImageCardConfig;

      return (
        <RunsChartsUIConfigurationContextProvider updateChartsUIState={setUIState}>
          <RunsChartsGlobalImageChartConfigProvider value={uiState.globalImageChartConfig}>
            <RunsChartsGlobalChartSettingsDropdown
              metricKeyList={[]}
              globalImageChartConfig={uiState.globalImageChartConfig}
              updateUIState={setUIState}
            />
            <RunsChartsImageChartCard
              config={config}
              chartRunData={[buildRunData()]}
              onDelete={() => {}}
              onEdit={() => {}}
              groupBy={null}
              onReorderWith={() => {}}
              canMoveUp={false}
              canMoveDown={false}
              canMoveToTop={false}
              canMoveToBottom={false}
            />
            <HideRunParamsButton config={config} />
          </RunsChartsGlobalImageChartConfigProvider>
        </RunsChartsUIConfigurationContextProvider>
      );
    };

    render(<TestComponent />, {
      wrapper: ({ children }) => (
        <IntlProvider locale="en">
          <DesignSystemProvider>{children}</DesignSystemProvider>
        </IntlProvider>
      ),
    });
  };

  test('reflects showRunParams changes on the runs page without a remount', async () => {
    renderCard();

    // Params are shown by default (showRunParams defaults to true).
    await waitFor(() => {
      expect(screen.getByText('lr=0.1')).toBeInTheDocument();
    });

    // Turning the setting off commits a new config to global state, exactly as saving the
    // configuration modal does. The card should reflect it immediately; without the tmpConfig
    // sync it would stay stale until a page refresh remounted the card.
    await userEvent.click(screen.getByText('Hide run params'));

    await waitFor(() => {
      expect(screen.queryByText('lr=0.1')).not.toBeInTheDocument();
    });
    expect(screen.getByText('training-run')).toBeInTheDocument();
  });

  const toggleGlobalShowRunParams = async () => {
    await userEvent.click(screen.getByLabelText('Configure charts'));
    await userEvent.click(screen.getByText('Show run parameters'));
  };

  test('hides run params when they are turned off for all image charts', async () => {
    renderCard();
    expect(await screen.findByText('lr=0.1')).toBeInTheDocument();

    await toggleGlobalShowRunParams();

    await waitFor(() => {
      expect(screen.queryByText('lr=0.1')).not.toBeInTheDocument();
    });
    expect(screen.getByText('training-run')).toBeInTheDocument();
  });

  test('applies the global setting to charts saved before it existed', async () => {
    const { useGlobalShowRunParams, ...savedConfig } = buildImageCardConfig();
    renderCard(savedConfig);
    expect(await screen.findByText('lr=0.1')).toBeInTheDocument();

    await toggleGlobalShowRunParams();

    await waitFor(() => {
      expect(screen.queryByText('lr=0.1')).not.toBeInTheDocument();
    });
  });

  test('keeps the setting of a chart that has its own', async () => {
    renderCard({ ...buildImageCardConfig(), useGlobalShowRunParams: false, showRunParams: true });
    expect(await screen.findByText('lr=0.1')).toBeInTheDocument();

    await toggleGlobalShowRunParams();

    expect(screen.getByText('lr=0.1')).toBeInTheDocument();
  });

  test('keeps run params hidden on a saved chart where they were turned off', async () => {
    const { useGlobalShowRunParams, ...savedConfig } = buildImageCardConfig();
    renderCard({ ...savedConfig, showRunParams: false });

    expect(await screen.findByText('training-run')).toBeInTheDocument();
    expect(screen.queryByText('lr=0.1')).not.toBeInTheDocument();
  });

  test('hides run params when the server turns them off by default', async () => {
    mockServerInfo.data = { image_chart_show_run_params: false };
    renderCard();

    expect(await screen.findByText('training-run')).toBeInTheDocument();
    expect(screen.queryByText('lr=0.1')).not.toBeInTheDocument();

    await toggleGlobalShowRunParams();

    expect(await screen.findByText('lr=0.1')).toBeInTheDocument();
  });
});

const HideRunParamsButton = ({ config }: { config: RunsChartsImageCardConfig }) => {
  const confirmChartCardConfiguration = useConfirmChartCardConfigurationFn();
  return (
    <button
      type="button"
      onClick={() =>
        confirmChartCardConfiguration({
          ...config,
          useGlobalShowRunParams: false,
          showRunParams: false,
        } as RunsChartsImageCardConfig)
      }
    >
      Hide run params
    </button>
  );
};
