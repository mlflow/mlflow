import { describe, it, expect, jest } from '@jest/globals';
import { act, screen } from '@testing-library/react';
import { render } from '@databricks/web-shared/test-utils/render';
import userEvent from '@testing-library/user-event';
import { memo, useState } from 'react';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';

import { MOCK_TRACE } from '../../ModelTraceExplorer.test-utils';
import type { ModelTrace } from '../ModelTrace.types';
import {
  ModelTraceExplorerPreferencesProvider,
  useModelTraceExplorerPreferences,
} from '../ModelTraceExplorerPreferencesContext';
import {
  ModelTraceExplorerViewStateProvider,
  useModelTraceExplorerViewControls,
  useModelTraceExplorerSpanRowState,
  useModelTraceExplorerViewState,
} from '../ModelTraceExplorerViewStateContext';
import { TEST_SPAN_FILTER_STATE } from './TimelineTree.test-utils';
import { TimelineTreeHeader } from './TimelineTreeHeader';

interface TestWrapperProps {
  refreshTrace?: () => Promise<void>;
  useClippingPopupContainer?: boolean;
}

const MetricSelectionReader = () => {
  const { timelineTreeMetrics } = useModelTraceExplorerPreferences();
  return <output aria-label="Selected timeline metrics">{timelineTreeMetrics.join(',')}</output>;
};

const TestWrapper = ({ refreshTrace, useClippingPopupContainer }: TestWrapperProps) => {
  const [showTimelineInfo, setShowTimelineInfo] = useState<boolean>(false);
  const [spanFilterState, setSpanFilterState] = useState(TEST_SPAN_FILTER_STATE);
  const [isRefreshingTrace, setIsRefreshingTrace] = useState(false);
  const [popupContainer, setPopupContainer] = useState<HTMLDivElement | null>(null);

  const handleRefresh = async () => {
    if (!refreshTrace) return;
    setIsRefreshingTrace(true);
    try {
      await refreshTrace();
    } finally {
      setIsRefreshingTrace(false);
    }
  };

  return (
    <IntlProvider locale="en">
      <DesignSystemProvider
        getPopupContainer={useClippingPopupContainer ? () => popupContainer ?? document.body : undefined}
      >
        <div data-testid="clipping-popup-container" ref={setPopupContainer} css={{ overflow: 'hidden' }} />
        <ModelTraceExplorerPreferencesProvider>
          <ModelTraceExplorerViewStateProvider
            modelTrace={MOCK_TRACE}
            assessmentsPaneEnabled={false}
            refreshTrace={refreshTrace ? handleRefresh : undefined}
            isRefreshingTrace={isRefreshingTrace}
          >
            <TimelineTreeHeader
              showTimelineInfo={showTimelineInfo}
              setShowTimelineInfo={setShowTimelineInfo}
              spanFilterState={spanFilterState}
              setSpanFilterState={setSpanFilterState}
            />
            <MetricSelectionReader />
          </ModelTraceExplorerViewStateProvider>
        </ModelTraceExplorerPreferencesProvider>
      </DesignSystemProvider>
    </IntlProvider>
  );
};

describe('TimelineTreeHeader', () => {
  it('portals the settings menu outside a clipping drawer container', async () => {
    render(<TestWrapper useClippingPopupContainer />);

    await userEvent.click(screen.getByRole('button', { name: 'Trace display settings' }));

    const settingsMenu = await screen.findByRole('menu');
    expect(screen.getByTestId('clipping-popup-container')).not.toContainElement(settingsMenu);
    expect(document.body).toContainElement(settingsMenu);
  });

  it('preserves canonical metric order when a metric is re-enabled', async () => {
    render(<TestWrapper />);

    await userEvent.click(screen.getByRole('button', { name: 'Trace display settings' }));
    await userEvent.hover(screen.getByRole('menuitem', { name: 'Display metric types' }));
    const tokenMetric = await screen.findByRole('menuitemcheckbox', { name: 'Total tokens' });
    await userEvent.click(tokenMetric);
    await userEvent.click(tokenMetric);

    expect(screen.getByLabelText('Selected timeline metrics')).toHaveTextContent('duration,tokens,cost');
  });

  it('keeps the settings menu open with a disabled action while refresh is pending', async () => {
    let finishRefresh = () => {};
    const refreshPromise = new Promise<void>((resolve) => {
      finishRefresh = resolve;
    });
    const refreshTrace = jest.fn(() => refreshPromise);
    render(<TestWrapper refreshTrace={refreshTrace} />);

    await userEvent.click(screen.getByRole('button', { name: 'Trace display settings' }));
    await userEvent.click(screen.getByRole('menuitem', { name: 'Refresh trace' }));

    expect(await screen.findByRole('menuitem', { name: 'Refreshing…' })).toHaveAttribute('aria-disabled', 'true');
    expect(refreshTrace).toHaveBeenCalledTimes(1);
    await act(async () => {
      finishRefresh();
      await refreshPromise;
    });
  });
});

const SelectedSpanReader = () => {
  const { selectedNode } = useModelTraceExplorerViewState();
  return <output aria-label="Selected span">{selectedNode?.title}</output>;
};

const SelectedSpanWrapper = ({ modelTrace }: { modelTrace: ModelTrace }) => (
  <IntlProvider locale="en">
    <DesignSystemProvider>
      <ModelTraceExplorerPreferencesProvider>
        <ModelTraceExplorerViewStateProvider modelTrace={modelTrace} assessmentsPaneEnabled={false}>
          <SelectedSpanReader />
        </ModelTraceExplorerViewStateProvider>
      </ModelTraceExplorerPreferencesProvider>
    </DesignSystemProvider>
  </IntlProvider>
);

describe('ModelTraceExplorerViewStateProvider refreshed selection', () => {
  it('keeps controls and row-state consumers stable when the trace tree refreshes', async () => {
    let renders = 0;
    const SliceReader = memo(function SliceReader() {
      const controls = useModelTraceExplorerViewControls();
      const rowState = useModelTraceExplorerSpanRowState();
      renders += 1;
      return <button onClick={() => rowState.setActiveTab('attributes')}>{controls.activeTab}</button>;
    });
    const Provider = ({ modelTrace }: { modelTrace: ModelTrace }) => (
      <ModelTraceExplorerPreferencesProvider>
        <ModelTraceExplorerViewStateProvider modelTrace={modelTrace} assessmentsPaneEnabled={false}>
          <SliceReader />
          <SelectedSpanReader />
        </ModelTraceExplorerViewStateProvider>
      </ModelTraceExplorerPreferencesProvider>
    );
    const { rerender } = render(<Provider modelTrace={MOCK_TRACE} />);
    const rendersBeforeRefresh = renders;

    rerender(
      <Provider
        modelTrace={{
          ...MOCK_TRACE,
          data: { spans: MOCK_TRACE.data.spans.map((span) => ({ ...span, name: `${span.name} refreshed` })) },
        }}
      />,
    );

    expect(screen.getByLabelText('Selected span')).toHaveTextContent('document-qa-chain refreshed');
    expect(rendersBeforeRefresh).toBeGreaterThan(0);
    expect(renders).toBe(rendersBeforeRefresh);
    await userEvent.click(screen.getByRole('button', { name: 'content' }));
    expect(screen.getByRole('button', { name: 'attributes' })).toBeInTheDocument();
    expect(renders).toBeGreaterThan(rendersBeforeRefresh);
  });

  it('selects the root when an in-progress multi-root trace becomes complete', () => {
    const inProgressTrace: ModelTrace = {
      ...MOCK_TRACE,
      data: {
        spans: MOCK_TRACE.data.spans.map((span, index) =>
          index === 1 ? { ...span, parent_id: 'missing-parent' } : span,
        ),
      },
    };
    const { rerender } = render(<SelectedSpanWrapper modelTrace={inProgressTrace} />);
    expect(screen.getByLabelText('Selected span')).toBeEmptyDOMElement();

    rerender(<SelectedSpanWrapper modelTrace={MOCK_TRACE} />);

    expect(screen.getByLabelText('Selected span')).toHaveTextContent('document-qa-chain');
  });
});
