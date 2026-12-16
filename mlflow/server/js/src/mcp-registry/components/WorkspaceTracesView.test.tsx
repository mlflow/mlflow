import { afterEach, beforeEach, describe, expect, it, jest } from '@jest/globals';
import { act, fireEvent, screen, waitFor, within } from '@testing-library/react';
import userEvent, { PointerEventsCheckLevel } from '@testing-library/user-event';
import type { ModelTraceInfoV3 } from '@databricks/web-shared/model-trace-explorer';
import { setupServer } from '../../common/utils/setup-msw';
import {
  makeIssueAssessment,
  makeSessionTrace,
} from '../../experiment-tracking/components/experiment-page/components/traces-v4/test-utils/mockTraces';
import { GROUPED_TRACES_LIMIT } from '../../experiment-tracking/components/experiment-page/components/traces-v4/hooks/useTracesV4Search';
import { WorkspaceTracesView, type WorkspaceTracesViewProps } from './WorkspaceTracesView';
import {
  createWorkspaceTracesBackend,
  findTraceRow,
  getLastLocationSearch,
  renderWithTracesProviders,
  traceInExperiment,
} from './WorkspaceTracesView.test-utils';

const BASE_FILTER = "tags.team = 'weather'";
const PATH = '/workspace-traces';

const sessionTraceInExperiment = (traceId: string, sessionId: string, experimentId: string): ModelTraceInfoV3 => ({
  ...makeSessionTrace(traceId, sessionId),
  trace_location: traceInExperiment(traceId, experimentId).trace_location,
});

const traceWithIssues = (traceId: string, experimentId: string): ModelTraceInfoV3 => ({
  ...traceInExperiment(traceId, experimentId),
  assessments: [
    makeIssueAssessment(`Dismissed in ${experimentId}`, { assessment_id: `a-dismissed-${traceId}`, trace_id: traceId }),
    makeIssueAssessment(`Open in ${experimentId}`, { assessment_id: `a-open-${traceId}`, trace_id: traceId }),
  ],
});
const DISMISSED_ISSUE_IDS = { '4': ['issue-Dismissed in 4'], '7': ['issue-Dismissed in 7'] };

const headerLabels = () => screen.getAllByRole('columnheader').map((header) => header.textContent);

const findSessionRows = async (sessionId: string) =>
  (await screen.findAllByRole('button', { name: `Expand session ${sessionId}` })).map(
    (toggle) => toggle.closest('[role="row"]') as HTMLElement,
  );

// Lays the headers out side by side, 100px each, so dnd-kit can measure them.
const layOutHeadersInRow = () =>
  jest.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(function (this: Element) {
    const header = this.closest('[role="columnheader"]');
    const left = header ? screen.getAllByRole('columnheader').indexOf(header as HTMLElement) * 100 : 0;
    return { x: left, y: 0, left, top: 0, right: left + 100, bottom: 40, width: 100, height: 40 } as DOMRect;
  });

const dispatchPointer = (type: string, target: EventTarget, clientX: number) => {
  // dnd-kit's pointer sensor only starts on a primary button press, which jsdom's MouseEvent doesn't mark.
  const event = new MouseEvent(type, { bubbles: true, cancelable: true, button: 0, clientX, clientY: 20 });
  Object.defineProperty(event, 'isPrimary', { value: true });
  act(() => {
    target.dispatchEvent(event);
  });
};

const TracesView = (props: Partial<WorkspaceTracesViewProps>) => (
  <WorkspaceTracesView
    baseFilter={BASE_FILTER}
    persistenceId="test.traces"
    cacheScope={undefined}
    noTracesState={<span>No trace matches the base filter</span>}
    nothingSelectedState={<span>Nothing is selected</span>}
    {...props}
  />
);

const renderTracesView = ({
  initialUrl = PATH,
  ...props
}: Partial<WorkspaceTracesViewProps> & { initialUrl?: string } = {}) =>
  renderWithTracesProviders(<TracesView {...props} />, { path: PATH, initialUrl });

describe('WorkspaceTracesView', () => {
  const backend = createWorkspaceTracesBackend();
  setupServer(...backend.handlers);

  beforeEach(() => {
    backend.reset([traceInExperiment('tr-000', '4'), traceInExperiment('tr-001', '7')]);
  });

  afterEach(() => {
    window.localStorage.clear();
    jest.restoreAllMocks();
  });

  it('shows the experiment of each trace, linked to that experiment Traces page', async () => {
    renderTracesView();
    await findTraceRow('tr-000');

    const labels = headerLabels();
    expect(labels.indexOf('Experiment')).toBe(labels.indexOf('Time') + 1);
    const link = await screen.findByRole('link', { name: 'Open experiment agent-demo' });
    expect(link).toHaveAttribute('href', '/experiments/4/traces');
    expect(link).toHaveTextContent('agent-demo');
    expect(screen.getByRole('link', { name: 'Open experiment weather-evals' })).toHaveAttribute(
      'href',
      '/experiments/7/traces',
    );
  });

  it('shows the experiment id as plain text when the experiment is not found', async () => {
    backend.traces = [traceInExperiment('tr-000', '4'), traceInExperiment('tr-001', '9')];
    renderTracesView();
    await findTraceRow('tr-001');

    expect(await screen.findByRole('link', { name: 'Open experiment agent-demo' })).toBeInTheDocument();
    const experimentId = await screen.findByText('9');
    expect(experimentId.closest('a')).toBeNull();
    expect(screen.getAllByRole('link', { name: /^Open experiment/ })).toHaveLength(1);
  });

  it('opens the experiment Traces page without a trace from the Experiment column', async () => {
    renderTracesView();
    await findTraceRow('tr-000');

    fireEvent.click(await screen.findByRole('link', { name: 'Open experiment agent-demo' }));

    expect(await screen.findByTestId('experiment-traces-page')).toBeInTheDocument();
    expect(new URLSearchParams(getLastLocationSearch()).has('traceId')).toBe(false);
  });

  it('links each row to its trace on the Traces page of its own experiment', async () => {
    renderTracesView();

    expect(await findTraceRow('tr-000')).toHaveAttribute('href', '/experiments/4/traces?traceId=tr-000');
    expect(await findTraceRow('tr-001')).toHaveAttribute('href', '/experiments/7/traces?traceId=tr-001');
  });

  it('offers no selection and no action on the traces', async () => {
    renderTracesView();
    await findTraceRow('tr-000');

    expect(screen.queryAllByRole('checkbox')).toHaveLength(0);
    expect(screen.queryByRole('button', { name: /Detect issues/i })).not.toBeInTheDocument();
    expect(screen.queryByText('Default view')).not.toBeInTheDocument();
  });

  it('opens a trace in the drawer from its row, without the dataset and review actions', async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderTracesView();

    await user.click(await findTraceRow('tr-001'));

    const drawer = await screen.findByRole('dialog');
    expect(new URLSearchParams(getLastLocationSearch()).get('traceId')).toBe('tr-001');
    expect(await within(drawer).findByRole('button', { name: 'Close trace panel' })).toBeInTheDocument();
    // The root span's output: the trace has loaded, so any action that needs it would show by now.
    expect(await within(drawer).findByText('world')).toBeInTheDocument();
    expect(within(drawer).queryByRole('button', { name: 'Add to dataset' })).not.toBeInTheDocument();
    expect(within(drawer).queryByRole('button', { name: 'Flag for review' })).not.toBeInTheDocument();
  });

  it('offers View All when traces matching the base filter exist outside the time range', async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    backend.traces = [];
    backend.allTimeTraces = [traceInExperiment('tr-old', '4')];
    renderTracesView();

    expect(await screen.findByText(/Some traces are hidden by your time range filter/)).toBeInTheDocument();
    expect(screen.queryByText('No trace matches the base filter')).not.toBeInTheDocument();
    expect(backend.lastRowFilter()).toContain('attributes.timestamp_ms >');
    const searchesBeforeViewAll = backend.rowSearches().length;

    await user.click(screen.getByRole('button', { name: 'View All' }));

    await waitFor(() => expect(new URLSearchParams(getLastLocationSearch()).get('startTimeLabel')).toBe('ALL'));
    await waitFor(() => expect(backend.rowSearches().length).toBeGreaterThan(searchesBeforeViewAll));
    // All time still ends now, but starts nowhere.
    const filter = backend.lastRowFilter();
    expect(filter.startsWith(`${BASE_FILTER} AND `)).toBe(true);
    expect(filter).not.toContain('attributes.timestamp_ms >');
  });

  it('never lifts the Experiment header, though the same press and move lifts another header', async () => {
    renderTracesView();
    await findTraceRow('tr-000');
    layOutHeadersInRow();
    const header = (label: string) => screen.getByRole('columnheader', { name: label });
    // Past the 8px activation distance, without leaving the header.
    const pressAndMove = (label: string) => {
      const { left } = header(label).getBoundingClientRect();
      dispatchPointer('pointerdown', within(header(label)).getByText(label), left + 40);
      dispatchPointer('pointermove', document, left + 60);
    };
    const release = () => dispatchPointer('pointerup', document, 0);

    pressAndMove('Time');
    expect(header('Time')).toHaveStyle({ zIndex: '1' });
    release();

    pressAndMove('Experiment');
    expect(header('Experiment')).not.toHaveStyle({ zIndex: '1' });
    release();
  });

  it('keeps sessions with the same id in different experiments apart, linking each to its experiment', async () => {
    backend.traces = [
      sessionTraceInExperiment('tr-000', 'chat-1', '4'),
      sessionTraceInExperiment('tr-001', 'chat-1', '7'),
      sessionTraceInExperiment('tr-002', 'chat-1', '4'),
    ];
    renderTracesView({ initialUrl: `${PATH}?groupBy=session` });

    expect(await screen.findAllByRole('button', { name: 'Expand session chat-1' })).toHaveLength(2);
    expect(screen.getAllByRole('link', { name: 'chat-1' }).map((link) => link.getAttribute('href'))).toEqual([
      '/experiments/4/chat-sessions/chat-1?selectedTraceId=tr-000',
      '/experiments/7/chat-sessions/chat-1?selectedTraceId=tr-001',
    ]);
  });

  it('shows the experiment of each collapsed session, with the same id in different experiments', async () => {
    backend.traces = [
      sessionTraceInExperiment('tr-000', 'chat-1', '4'),
      sessionTraceInExperiment('tr-001', 'chat-1', '7'),
    ];
    renderTracesView({ initialUrl: `${PATH}?groupBy=session` });

    const [firstSession, secondSession] = await findSessionRows('chat-1');
    expect(await within(firstSession).findByRole('link', { name: 'Open experiment agent-demo' })).toHaveAttribute(
      'href',
      '/experiments/4/traces',
    );
    const secondLink = await within(secondSession).findByRole('link', { name: 'Open experiment weather-evals' });
    expect(secondLink).toHaveAttribute('href', '/experiments/7/traces');

    // Opens the experiment, not the session.
    fireEvent.click(secondLink);
    expect(await screen.findByTestId('experiment-traces-page')).toBeInTheDocument();
  });

  it('keeps the experiment of each collapsed session when a next page may hold the rest of it', async () => {
    backend.traces = Array.from({ length: GROUPED_TRACES_LIMIT }, (_, index) =>
      sessionTraceInExperiment(`tr-${index}`, 'chat-1', index % 2 ? '7' : '4'),
    );
    backend.nextPageToken = 'page-2';
    renderTracesView({ initialUrl: `${PATH}?groupBy=session` });

    const [firstSession, secondSession] = await findSessionRows('chat-1');
    expect(screen.getByRole('button', { name: 'Next page' })).toBeEnabled();
    expect(await within(firstSession).findByRole('link', { name: 'Open experiment agent-demo' })).toBeInTheDocument();
    expect(
      await within(secondSession).findByRole('link', { name: 'Open experiment weather-evals' }),
    ).toBeInTheDocument();
  });

  it('lists the Experiment column in the Display menu as a group whose header is its checkbox', async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderTracesView();
    await findTraceRow('tr-000');

    await user.click(screen.getByLabelText('Display', { selector: 'button' }));
    const menu = await screen.findByRole('menu', { name: 'Display' });
    await user.click(within(menu).getByRole('menuitem', { name: /Columns/ }));
    const experimentItem = await screen.findByRole('menuitemcheckbox', { name: 'Experiment' });
    expect(experimentItem).toBeChecked();
    expect(experimentItem).toHaveAttribute(
      'data-component-id',
      'mlflow.mcp_registry.detail.traces.column_selector.experiment',
    );

    // Radix submenu items don't respond to userEvent's pointer sequence under jsdom.
    fireEvent.click(experimentItem);

    await waitFor(() => expect(screen.queryByRole('columnheader', { name: 'Experiment' })).not.toBeInTheDocument());
  });

  it('searches again on refresh, even over a fixed time range', async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    const range = new URLSearchParams({
      startTimeLabel: 'CUSTOM',
      startTime: '2026-09-01T00:00:00.000Z',
      endTime: '2026-09-02T00:00:00.000Z',
    });
    renderTracesView({ initialUrl: `${PATH}?${range.toString()}` });
    await findTraceRow('tr-000');
    const searches = backend.rowSearches().length;

    // The refresh button is named after the time of the last refresh, such as "now".
    await user.click(
      document.querySelector('[data-component-id="mlflow.traces-v4.refresh-date-button"]') as HTMLElement,
    );

    await waitFor(() => expect(backend.rowSearches()).toHaveLength(searches + 1));
    expect(backend.lastRowFilter()).toBe(backend.rowSearches()[searches - 1].filter);
  });

  it("keeps hiding the other experiments' dismissed issues while a trace is open", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    backend.traces = [traceWithIssues('tr-000', '4'), traceWithIssues('tr-001', '7')];
    backend.dismissedIssueIds = DISMISSED_ISSUE_IDS;
    renderTracesView();
    await findTraceRow('tr-000');
    await waitFor(() => expect(screen.queryByText('Dismissed in 7')).not.toBeInTheDocument());

    await user.click(await findTraceRow('tr-000'));
    const drawer = await screen.findByRole('dialog');
    expect(await within(drawer).findByLabelText('Issue detected: Open in 4')).toBeInTheDocument();

    // The drawer shows experiment 4's trace, so experiment 7's issue is in the table alone.
    expect(screen.getByText('Open in 7')).toBeInTheDocument();
    expect(screen.queryByText('Dismissed in 7')).not.toBeInTheDocument();
    expect(screen.queryByText('Dismissed in 4')).not.toBeInTheDocument();
  });

  it('hides the dismissed issues of an open trace that is not on the page', async () => {
    backend.traces = [traceInExperiment('tr-000', '4')];
    backend.unlistedTraces = [traceWithIssues('tr-999', '7')];
    backend.dismissedIssueIds = DISMISSED_ISSUE_IDS;
    renderTracesView({ initialUrl: `${PATH}?traceId=tr-999` });

    const drawer = await screen.findByRole('dialog');
    // The issue card on the selected root span, and the count on its row in the span tree.
    expect(await within(drawer).findByLabelText('Issue detected: Open in 7')).toBeInTheDocument();
    expect(within(drawer).getByText('Open in 7')).toBeInTheDocument();
    expect(within(drawer).queryByText('Dismissed in 7')).not.toBeInTheDocument();
    expect(backend.dismissedIssueSearches).toEqual(['7']);
  });
});
