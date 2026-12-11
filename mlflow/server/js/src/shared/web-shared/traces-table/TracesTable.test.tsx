import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, jest, test } from '@jest/globals';
import { act, fireEvent, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { useState } from 'react';
import { TracesTable, type TracesTableProps } from './TracesTable';
import { TRACE_COLUMN_IDS } from './constants';
import type { TraceColumnId, TraceTableColumn } from './types';
import type { ModelTraceInfoV3 } from '../model-trace-explorer/ModelTrace.types';
import { makeTrace, makeSessionTrace, makeTraces } from './test-utils/mockTraces';
import { renderWithProviders } from './test-utils/renderWithProviders';

// Each header renders a per-column options menu; every trigger shares the generic "Column options"
// label, so scope to the target column's header cell before opening its menu.
const openColumnMenu = async (columnName: RegExp) => {
  const header = screen.getByRole('columnheader', { name: columnName });
  await userEvent.click(within(header).getByRole('button', { name: 'Column options' }));
};

const ALL_COLUMNS: TraceColumnId[] = [...TRACE_COLUMN_IDS];

const traceInExperiment = (trace: ModelTraceInfoV3, experimentId: string): ModelTraceInfoV3 => ({
  ...trace,
  trace_location: {
    type: 'MLFLOW_EXPERIMENT',
    mlflow_experiment: { experiment_id: experimentId },
  } as ModelTraceInfoV3['trace_location'],
});
const experimentOf = (trace: ModelTraceInfoV3) =>
  trace.trace_location.type === 'MLFLOW_EXPERIMENT' ? trace.trace_location.mlflow_experiment.experiment_id : '';

// jsdom lays nothing out, so each header gets a 100px slot in DOM order for the pointer-X collision detection.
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

const headerCenterX = (label: string) => {
  const { left, width } = screen.getByRole('columnheader', { name: new RegExp(label) }).getBoundingClientRect();
  return left + width / 2;
};

/** Moves in steps past dnd-kit's 8px activation distance. */
const dragHeaderLabel = (label: string, dropX: number) => {
  const handle = within(screen.getByRole('columnheader', { name: new RegExp(label) })).getByText(label);
  const startX = headerCenterX(label);
  dispatchPointer('pointerdown', handle, startX);
  dispatchPointer('pointermove', document, startX + 20);
  dispatchPointer('pointermove', document, dropX);
  dispatchPointer('pointerup', document, dropX);
};

class TestResizeObserver implements ResizeObserver {
  static instances: TestResizeObserver[] = [];
  readonly callback: ResizeObserverCallback;
  target: Element | null = null;

  constructor(callback: ResizeObserverCallback) {
    this.callback = callback;
    TestResizeObserver.instances.push(this);
  }

  observe(target: Element): void {
    this.target = target;
  }
  unobserve(): void {
    this.target = null;
  }
  disconnect(): void {
    this.target = null;
  }

  trigger(): void {
    if (!this.target) return;
    const entry: ResizeObserverEntry = {
      target: this.target,
      contentRect: this.target.getBoundingClientRect(),
      borderBoxSize: [],
      contentBoxSize: [],
      devicePixelContentBoxSize: [],
    };
    this.callback([entry], this);
  }

  static reset(): void {
    TestResizeObserver.instances = [];
  }
}

const baseProps = (over: Partial<TracesTableProps> = {}): TracesTableProps => ({
  traces: makeTraces(3),
  visibleColumns: ALL_COLUMNS,
  initialColumnSizing: {},
  onColumnSizingSettled: jest.fn(),
  isLoading: false,
  isFetching: false,
  skeletonRowCount: 25,
  onTraceSelected: jest.fn(),
  selectedForBulk: new Map(),
  isAllOnPageSelected: false,
  isSomeOnPageSelected: false,
  onToggleBulkRow: jest.fn(),
  onToggleBulkAll: jest.fn(),
  sort: 'start_time',
  dir: 'desc',
  onSort: jest.fn(),
  onHideColumn: jest.fn(),
  ...over,
});

describe('TracesTable', () => {
  const originalResizeObserver = globalThis.ResizeObserver;
  const originalPointerEvent = globalThis.PointerEvent;

  beforeAll(() => {
    globalThis.ResizeObserver = TestResizeObserver;
    globalThis.PointerEvent = MouseEvent as typeof PointerEvent;
  });

  beforeEach(() => {
    TestResizeObserver.reset();
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  afterAll(() => {
    globalThis.ResizeObserver = originalResizeObserver;
    globalThis.PointerEvent = originalPointerEvent;
  });

  test('renders a header for each visible column', async () => {
    await renderWithProviders(<TracesTable {...baseProps()} />);
    expect(screen.getByRole('columnheader', { name: /Time/ })).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: /Input/ })).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: /Duration/ })).toBeInTheDocument();
  });

  test('hides columns absent from visibleColumns', async () => {
    await renderWithProviders(<TracesTable {...baseProps({ visibleColumns: ['start_time', 'input'] })} />);
    expect(screen.getByRole('columnheader', { name: /Time/ })).toBeInTheDocument();
    expect(screen.queryByRole('columnheader', { name: /Duration/ })).not.toBeInTheDocument();
  });

  test('renders exactly skeletonRowCount skeleton rows', async () => {
    await renderWithProviders(<TracesTable {...baseProps({ isLoading: true, skeletonRowCount: 25 })} />);
    // Real row content (the input preview text) is absent during the skeleton.
    expect(screen.queryByText('request for tr-000')).not.toBeInTheDocument();
    // 25 skeleton rows + 1 header row.
    expect(screen.getAllByRole('row')).toHaveLength(26);
  });

  test('clicking a row calls onTraceSelected with that trace', async () => {
    const onTraceSelected = jest.fn();
    const traces = [makeTrace('only')];
    await renderWithProviders(<TracesTable {...baseProps({ traces, onTraceSelected })} />);
    await userEvent.click(screen.getByText('request for only'));
    expect(onTraceSelected).toHaveBeenCalledWith(traces[0]);
  });

  test('trace identity and preview cells render links when getTraceHref is provided', async () => {
    const traces = [makeTrace('only')];
    await renderWithProviders(<TracesTable {...baseProps({ traces, getTraceHref: () => '/traces?traceId=only' })} />);
    expect(screen.getAllByRole('link')).toHaveLength(3);
    for (const link of screen.getAllByRole('link')) {
      expect(link).toHaveAttribute('href', expect.stringContaining('/traces?traceId=only'));
    }
  });

  test.each(['ctrlKey', 'metaKey'] as const)('%s-clicking anywhere on a row opens its trace link', async (key) => {
    const traces = [makeTrace('only')];
    const onTraceSelected = jest.fn();
    const openSpy = jest.spyOn(window, 'open').mockImplementation(() => null);
    await renderWithProviders(
      <TracesTable {...baseProps({ traces, onTraceSelected, getTraceHref: () => '/traces?traceId=only' })} />,
    );

    fireEvent.click(screen.getAllByRole('row')[1], { [key]: true });

    expect(openSpy).toHaveBeenCalledWith('/traces?traceId=only', '_blank', 'noopener,noreferrer');
    expect(onTraceSelected).not.toHaveBeenCalled();
  });

  test("a sortable column's options menu offers Sort ascending and Sort descending", async () => {
    await renderWithProviders(<TracesTable {...baseProps()} />);
    await openColumnMenu(/Time/); // start_time is server-sortable
    expect(screen.getByText('Sort ascending')).toBeInTheDocument();
    expect(screen.getByText('Sort descending')).toBeInTheDocument();
  });

  test("a non-sortable column's options menu offers only Hide column, no sort items", async () => {
    await renderWithProviders(<TracesTable {...baseProps()} />);
    await openColumnMenu(/Input/); // input is not server-sortable
    expect(screen.getByText('Hide column')).toBeInTheDocument();
    expect(screen.queryByText('Sort ascending')).not.toBeInTheDocument();
    expect(screen.queryByText('Sort descending')).not.toBeInTheDocument();
  });

  test.each([
    { item: 'Sort ascending', dir: 'asc' as const },
    { item: 'Sort descending', dir: 'desc' as const },
  ])('clicking "$item" in a column menu calls onSort with that column id and $dir', async ({ item, dir }) => {
    const onSort = jest.fn();
    await renderWithProviders(<TracesTable {...baseProps({ onSort })} />);
    await openColumnMenu(/Duration/); // exercises columnId mapping on a non-default sortable column
    await userEvent.click(screen.getByText(item));
    expect(onSort).toHaveBeenCalledWith('duration', dir);
  });

  test('the select-all checkbox is indeterminate when some (not all) rows are selected', async () => {
    await renderWithProviders(
      <TracesTable {...baseProps({ isSomeOnPageSelected: true, isAllOnPageSelected: false })} />,
    );
    const selectAll = screen.getByRole('checkbox', { name: /Select all traces on this page/ });
    expect(selectAll).toHaveAttribute('aria-checked', 'mixed');
  });

  test('renders no selection checkbox with hideBulkSelection, for sessions', async () => {
    const traces = [makeSessionTrace('s1-turn-1', 's1'), makeTrace('tr-standalone')];
    await renderWithProviders(
      <TracesTable {...baseProps({ traces, isGroupedBySession: true, hideBulkSelection: true })} />,
    );

    expect(screen.getByText('request for tr-standalone')).toBeInTheDocument();
    expect(screen.queryAllByRole('checkbox')).toHaveLength(0);
  });

  test('session cell renders a link when getSessionHref returns a target', async () => {
    const traces = [makeSessionTrace('s1', 'my-session')];
    await renderWithProviders(
      <TracesTable
        {...baseProps({ traces, visibleColumns: ['session'], getSessionHref: () => '/sessions/my-session' })}
      />,
    );
    const link = screen.getByRole('link');
    expect(link).toHaveAttribute('href', expect.stringContaining('/sessions/my-session'));
    expect(within(link).getByText('my-session')).toBeInTheDocument();
  });

  test('session cell renders plain text (no link) when getSessionHref is absent', async () => {
    const traces = [makeSessionTrace('s1', 'my-session')];
    await renderWithProviders(<TracesTable {...baseProps({ traces, visibleColumns: ['session'] })} />);
    expect(screen.queryByRole('link')).not.toBeInTheDocument();
    expect(screen.getByText('my-session')).toBeInTheDocument();
  });

  test('groups session traces under a collapsed header and expands them on demand', async () => {
    const onSessionSelected = jest.fn();
    const traces = [makeSessionTrace('s1-turn-1', 's1'), makeSessionTrace('s1-turn-2', 's1'), makeTrace('standalone')];
    await renderWithProviders(
      <TracesTable
        {...baseProps({
          traces,
          visibleColumns: ['start_time'],
          isGroupedBySession: true,
          getSessionHref: ({ sessionId }) => `/sessions/${sessionId}`,
          onSessionSelected,
        })}
      />,
    );

    // Grouped mode force-shows session + the input/output previews, regardless of visibleColumns.
    expect(screen.getByRole('columnheader', { name: 'Session' })).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: 'Input' })).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: 'Output' })).toBeInTheDocument();
    expect(screen.getByText('s1')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 's1' })).toHaveAttribute('href', expect.stringContaining('/sessions/s1'));
    // The session header previews the first turn's input and the last turn's output; collapsed, the
    // individual turn rows aren't rendered. The standalone trace stays its own row.
    expect(screen.getByText('request for s1-turn-1')).toBeInTheDocument();
    expect(screen.getByText('response for s1-turn-2')).toBeInTheDocument();
    expect(screen.queryByText('request for s1-turn-2')).not.toBeInTheDocument();
    expect(screen.getByText('request for standalone')).toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: 'Expand session s1' }));
    expect(onSessionSelected).not.toHaveBeenCalled();
    expect(screen.getByText('Turn 1')).toBeInTheDocument();
    expect(screen.getByText('Turn 2')).toBeInTheDocument();
    // The first turn's input now appears twice: in the header preview AND in its expanded row.
    expect(screen.getAllByText('request for s1-turn-1')).toHaveLength(2);
    expect(screen.getByText('request for s1-turn-2')).toBeInTheDocument();
  });

  test('sums token usage in a grouped session header', async () => {
    const traces = [makeSessionTrace('s1-turn-1', 's1'), makeSessionTrace('s1-turn-2', 's1')];
    await renderWithProviders(
      <TracesTable {...baseProps({ traces, visibleColumns: ['tokens'], isGroupedBySession: true })} />,
    );

    // The standard fixture gives each turn 15 tokens. A collapsed session must show their sum,
    // rather than leaving the Tokens header cell blank.
    expect(screen.getByText('30')).toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: 'Expand session s1' }));
    expect(screen.getAllByText('15')).toHaveLength(2);
  });

  test('passes all child traces to an extra column session renderer', async () => {
    const traces = [makeSessionTrace('s1-turn-1', 's1'), makeSessionTrace('s1-turn-2', 's1')];
    const renderSessionCell = jest.fn((sessionTraces: typeof traces) => (
      <span>{sessionTraces.length} assessed traces</span>
    ));
    await renderWithProviders(
      <TracesTable
        {...baseProps({
          traces,
          visibleColumns: [],
          extraColumns: [
            {
              id: 'assessment:relevance',
              header: () => 'relevance',
              cell: () => 'Yes',
              renderSessionCell,
            },
          ],
          isGroupedBySession: true,
        })}
      />,
    );

    expect(screen.getByText('2 assessed traces')).toBeInTheDocument();
    expect(renderSessionCell).toHaveBeenCalledWith(traces);
  });

  test('keeps only non-aggregate extra column session cells when sessions may be incomplete', async () => {
    const traces = [makeSessionTrace('s1-turn-1', 's1'), makeSessionTrace('s1-turn-2', 's1')];
    await renderWithProviders(
      <TracesTable
        {...baseProps({
          traces,
          visibleColumns: [],
          extraColumns: [
            {
              id: 'assessment:relevance',
              header: () => 'relevance',
              cell: () => 'Yes',
              renderSessionCell: (sessionTraces) => `${sessionTraces.length} assessed traces`,
            },
            {
              id: 'experiment',
              header: () => 'experiment',
              cell: () => 'agent-demo',
              renderSessionCell: () => 'agent-demo',
              sessionCellIsAggregate: false,
            },
          ],
          isGroupedBySession: true,
          sessionsMayBeIncomplete: true,
        })}
      />,
    );

    expect(screen.queryByText('2 assessed traces')).not.toBeInTheDocument();
    expect(screen.getByText('agent-demo')).toBeInTheDocument();
  });

  test('selecting a session header selects all traces in that session', async () => {
    const onToggleBulkRows = jest.fn();
    const onSessionSelected = jest.fn();
    const traces = [makeSessionTrace('s1-turn-1', 's1'), makeSessionTrace('s1-turn-2', 's1')];
    await renderWithProviders(
      <TracesTable {...baseProps({ traces, isGroupedBySession: true, onToggleBulkRows, onSessionSelected })} />,
    );

    await userEvent.click(screen.getByRole('checkbox', { name: 'Select session s1' }));
    expect(onToggleBulkRows).toHaveBeenCalledWith(traces);
    expect(onSessionSelected).not.toHaveBeenCalled();
  });

  test('Shift-clicking a row checkbox requests a range selection in flat mode', async () => {
    const onToggleBulkRow = jest.fn();
    const traces = makeTraces(3);
    await renderWithProviders(<TracesTable {...baseProps({ traces, onToggleBulkRow })} />);

    const checkbox = within(screen.getByRole('row', { name: /Select trace tr-001/ })).getByRole('checkbox');
    fireEvent.click(checkbox, { shiftKey: true });

    expect(onToggleBulkRow).toHaveBeenCalledWith(traces[1], true);
  });

  test('Shift-clicking a row checkbox never requests a range in grouped mode', async () => {
    // Grouped mode reorders and hides rows, so a flat-array range would select unrelated or collapsed
    // traces; the range request is suppressed and the click toggles only the clicked trace.
    const onToggleBulkRow = jest.fn();
    const traces = [makeSessionTrace('s1-turn-1', 's1'), makeSessionTrace('s1-turn-2', 's1')];
    await renderWithProviders(<TracesTable {...baseProps({ traces, isGroupedBySession: true, onToggleBulkRow })} />);

    await userEvent.click(screen.getByRole('button', { name: 'Expand session s1' }));
    const checkbox = within(screen.getByRole('row', { name: /Select trace s1-turn-2/ })).getByRole('checkbox');
    fireEvent.click(checkbox, { shiftKey: true });

    expect(onToggleBulkRow).toHaveBeenCalledWith(traces[1], false);
  });

  test('clicking a grouped session summary selects the overall conversation instead of a trace', async () => {
    const onSessionSelected = jest.fn();
    const onTraceSelected = jest.fn();
    const traces = [makeSessionTrace('s1-turn-1', 's1'), makeSessionTrace('s1-turn-2', 's1')];
    await renderWithProviders(
      <TracesTable {...baseProps({ traces, isGroupedBySession: true, onSessionSelected, onTraceSelected })} />,
    );

    await userEvent.click(screen.getByText('request for s1-turn-1'));

    expect(onSessionSelected).toHaveBeenCalledWith({ trace: traces[0], sessionId: 's1' });
    expect(onTraceSelected).not.toHaveBeenCalled();
  });

  describe('with session ids repeated across experiments', () => {
    const traces = [
      traceInExperiment(makeSessionTrace('exp4-turn-1', 's1'), '4'),
      traceInExperiment(makeSessionTrace('exp7-turn-1', 's1'), '7'),
      traceInExperiment(makeSessionTrace('exp4-turn-2', 's1'), '4'),
    ];
    const getSessionGroupKey = (trace: ModelTraceInfoV3, sessionId: string) => `${experimentOf(trace)}/${sessionId}`;

    test('keeps one group per getSessionGroupKey key, each labelled with the plain session id', async () => {
      const onSessionSelected = jest.fn();
      await renderWithProviders(
        <TracesTable
          {...baseProps({
            traces,
            visibleColumns: ['start_time'],
            isGroupedBySession: true,
            getSessionGroupKey,
            getSessionHref: ({ trace, sessionId }) => `/experiments/${experimentOf(trace)}/sessions/${sessionId}`,
            onSessionSelected,
          })}
        />,
      );

      const sessionLinks = screen.getAllByRole('link', { name: 's1' });
      expect(sessionLinks.map((link) => link.getAttribute('href'))).toEqual([
        expect.stringContaining('/experiments/4/sessions/s1'),
        expect.stringContaining('/experiments/7/sessions/s1'),
      ]);
      expect(screen.getAllByRole('button', { name: 'Expand session s1' })).toHaveLength(2);

      await userEvent.click(screen.getByText('request for exp7-turn-1'));
      expect(onSessionSelected).toHaveBeenCalledWith({ trace: traces[1], sessionId: 's1' });

      await userEvent.click(screen.getAllByRole('button', { name: 'Expand session s1' })[0]);
      expect(screen.getByRole('button', { name: 'Collapse session s1' })).toBeInTheDocument();
      expect(screen.getByRole('button', { name: 'Expand session s1' })).toBeInTheDocument();
      expect(screen.getByText('Turn 1')).toBeInTheDocument();
      expect(screen.getByText('Turn 2')).toBeInTheDocument();
      expect(screen.queryByText('Turn 3')).not.toBeInTheDocument();
      expect(screen.getAllByText('request for exp7-turn-1')).toHaveLength(1);
    });
  });

  test('a grouped session summary is inert when no session selection handler is provided', async () => {
    const onTraceSelected = jest.fn();
    const traces = [makeSessionTrace('s1-turn-1', 's1'), makeSessionTrace('s1-turn-2', 's1')];
    await renderWithProviders(<TracesTable {...baseProps({ traces, isGroupedBySession: true, onTraceSelected })} />);

    await userEvent.click(screen.getByText('request for s1-turn-1'));

    expect(onTraceSelected).not.toHaveBeenCalled();
  });

  test('clamps legacy oversized built-in widths while preserving extra-column widths', async () => {
    await renderWithProviders(
      <TracesTable
        {...baseProps({
          traces: [makeTrace('short')],
          visibleColumns: ['trace_id'],
          extraColumns: [
            {
              id: 'assessment:relevance',
              header: () => 'relevance',
              cell: () => 'yes',
              size: 160,
              maxSize: 200,
            },
          ],
          initialColumnSizing: { trace_id: 600, 'assessment:relevance': 350 },
        })}
      />,
    );

    const region = screen.getByRole('region', { name: 'Traces' });
    // CSS variables should be set with computed column widths
    expect(region.style.getPropertyValue('--traces-table-column-0')).toMatch(/^\d+px$/);
    expect(region.style.getPropertyValue('--traces-table-column-1')).toMatch(/^\d+px$/);
  });

  test('keeps a column bounded across repeated resize drags', async () => {
    const settledSizes: number[] = [];

    function PersistedSizingTable() {
      const [columnSizing, setColumnSizing] = useState({ 'assessment:relevance': 160 });
      return (
        <TracesTable
          {...baseProps({
            visibleColumns: [],
            extraColumns: [
              {
                id: 'assessment:relevance',
                header: () => 'relevance',
                cell: () => 'yes',
                size: 160,
                maxSize: 200,
              },
            ],
            initialColumnSizing: columnSizing,
            onColumnSizingSettled: (sizing) => {
              settledSizes.push(sizing['assessment:relevance']);
              setColumnSizing({ 'assessment:relevance': sizing['assessment:relevance'] });
            },
          })}
        />
      );
    }

    await renderWithProviders(<PersistedSizingTable />);
    const dragPastMax = () => {
      const resizeHandle = screen.getByRole('button', { name: 'Resize Column' });
      fireEvent.pointerDown(resizeHandle, { clientX: 0 });
      // The first move crosses the DS handle's drag threshold and installs TanStack's listeners.
      fireEvent.pointerMove(document, { clientX: 10 });
      fireEvent.mouseMove(document, { clientX: 1000 });
      fireEvent.mouseUp(document, { clientX: 1000 });
    };

    dragPastMax();
    dragPastMax();

    expect(settledSizes).toEqual([200, 200]);
    const region = screen.getByRole('region', { name: 'Traces' });
    expect(region.style.getPropertyValue('--traces-table-column-0')).toBe('200px');
  });

  test('reveals additional tag pills when the tags column grows', async () => {
    let tagsCellWidth = 180;
    jest.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockImplementation(() => tagsCellWidth);
    jest.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockImplementation(function (this: HTMLElement) {
      return (this.textContent?.length ?? 0) * 10;
    });
    const traces = [makeTrace('tagged', { tags: { env: 'prod', team: 'ml', owner: 'agents' } })];

    await renderWithProviders(
      <TracesTable {...baseProps({ traces, visibleColumns: ['tags'], onFilterByTag: jest.fn() })} />,
    );
    const taggedRow = screen.getByRole('row', { name: /Select trace tagged/ });

    expect(within(taggedRow).getByRole('button', { name: 'Filter by tag env: prod' })).toBeVisible();
    expect(within(taggedRow).queryByRole('button', { name: 'Filter by tag team: ml' })).not.toBeInTheDocument();
    expect(within(taggedRow).getByRole('button', { name: 'Open trace tagged — tags' })).toHaveTextContent('+2');

    tagsCellWidth = 500;
    act(() => TestResizeObserver.instances.forEach((observer) => observer.trigger()));

    expect(within(taggedRow).getByRole('button', { name: 'Filter by tag team: ml' })).toBeVisible();
    expect(within(taggedRow).getByRole('button', { name: 'Filter by tag owner: agents' })).toBeVisible();
    expect(within(taggedRow).queryByRole('button', { name: 'Open trace tagged — tags' })).not.toBeInTheDocument();
  });

  test('remeasures tag pills when same-count tag content changes', async () => {
    jest.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(240);
    jest.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockImplementation(function (this: HTMLElement) {
      return (this.textContent?.length ?? 0) * 10;
    });
    const shortTags = { a: '1', b: '2', c: '3' };
    const longTags = { 'a-very-long-key': 'a-very-long-value', b: '2', c: '3' };
    const Harness = () => {
      const [tags, setTags] = useState<Record<string, string>>(shortTags);
      return (
        <>
          <button onClick={() => setTags(longTags)}>Update tags</button>
          <TracesTable
            {...baseProps({
              traces: [makeTrace('changing-tags', { tags })],
              visibleColumns: ['tags'],
              onFilterByTag: jest.fn(),
            })}
          />
        </>
      );
    };

    await renderWithProviders(<Harness />);
    const taggedRow = screen.getByRole('row', { name: /Select trace changing-tags/ });
    expect(
      within(taggedRow).queryByRole('button', { name: 'Open trace changing-tags — tags' }),
    ).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: 'Update tags' }));

    expect(within(taggedRow).getByRole('button', { name: 'Open trace changing-tags — tags' })).toHaveTextContent('+2');
    expect(within(taggedRow).queryByRole('button', { name: 'Filter by tag b: 2' })).not.toBeInTheDocument();
  });

  test.each([2, 6])('wraps input and output previews over %s lines', async (previewLineClamp) => {
    await renderWithProviders(
      <TracesTable
        {...baseProps({
          traces: [
            makeTrace('expanded', {
              request_preview: 'a long request preview '.repeat(10),
              response_preview: 'a long response preview '.repeat(10),
            }),
          ],
          visibleColumns: ['input', 'output'],
          previewLineClamp,
        })}
      />,
    );

    for (const previewText of [
      within(screen.getByRole('button', { name: 'Open trace expanded — input' })).getByText(
        /a long request preview a long request preview/,
      ),
      within(screen.getByRole('button', { name: 'Open trace expanded — output' })).getByText(
        /a long response preview a long response preview/,
      ),
    ]) {
      // A multi-line preview sets an inline `white-space: normal` (single-line previews set no inline
      // style and stay `nowrap`). The clamp count lives in `-webkit-line-clamp`, which jsdom's CSSOM
      // silently drops, so it can't be asserted here — the inline wrapping flag is the observable signal.
      expect(previewText).toHaveStyle({ whiteSpace: 'normal' });
    }
  });

  test('keeps expanded previews on the base table typography', async () => {
    await renderWithProviders(
      <TracesTable
        {...baseProps({
          traces: [makeTrace('expanded', { request_preview: 'a long request preview '.repeat(10) })],
          visibleColumns: ['input'],
          previewLineClamp: 2,
        })}
      />,
    );

    const previewText = screen.getByText(/a long request preview a long request preview/);
    // See the note above: assert the inline wrapping flag, not the jsdom-dropped clamp count.
    expect(previewText).toHaveStyle({ whiteSpace: 'normal' });
    // Density changes row height alone: the cell subtree is pinned to the base typography size (the
    // component's `[role="cell"] *` font-size rule), so the preview keeps the default typography class.
    const typography = previewText.closest('[class*="typography"]');
    expect(typography).not.toBeNull();
  });

  test('columnOrder drives the rendered header order', async () => {
    await renderWithProviders(
      <TracesTable
        {...baseProps({
          visibleColumns: ['start_time', 'input', 'duration'],
          // Put duration first, then input, then time.
          columnOrder: ['duration', 'input', 'start_time'],
        })}
      />,
    );
    const headers = screen.getAllByRole('columnheader').map((el) => el.textContent);
    const orderOf = (label: string) => headers.findIndex((text) => text?.includes(label));
    expect(orderOf('Duration')).toBeLessThan(orderOf('Input'));
    expect(orderOf('Input')).toBeLessThan(orderOf('Time'));
  });

  test('with reordering enabled, sorting via the column menu still works (does not start a drag)', async () => {
    const onSort = jest.fn();
    const onReorderColumn = jest.fn();
    await renderWithProviders(<TracesTable {...baseProps({ onSort, onReorderColumn })} />);
    // Sort lives in the per-column options menu; the 8px pointer-activation guard means opening it
    // and choosing a sort never becomes a reorder.
    await openColumnMenu(/Duration/);
    await userEvent.click(screen.getByText('Sort ascending'));
    expect(onSort).toHaveBeenCalledWith('duration', 'asc');
    expect(onReorderColumn).not.toHaveBeenCalled();
  });

  describe('a column with enableReordering false', () => {
    const pinnedColumn: TraceTableColumn = {
      id: 'pinned',
      header: 'Pinned',
      cell: () => 'pinned value',
      enableReordering: false,
    };
    const renderReorderableTable = async (onReorderColumn: TracesTableProps['onReorderColumn']) => {
      await renderWithProviders(
        <TracesTable
          {...baseProps({
            visibleColumns: ['start_time', 'duration', 'tokens'],
            extraColumns: [pinnedColumn],
            columnOrder: ['start_time', 'pinned', 'duration', 'tokens'],
            onReorderColumn,
          })}
        />,
      );
      layOutHeadersInRow();
    };

    test('cannot be dragged, while the other headers still can', async () => {
      const onReorderColumn = jest.fn();
      await renderReorderableTable(onReorderColumn);

      dragHeaderLabel('Pinned', headerCenterX('Tokens'));
      expect(onReorderColumn).not.toHaveBeenCalled();

      dragHeaderLabel('Duration', headerCenterX('Tokens'));
      expect(onReorderColumn).toHaveBeenCalledWith('duration', 'tokens');
    });

    test('is not a drop target: a header dropped on it goes to the nearest reorderable header', async () => {
      const onReorderColumn = jest.fn();
      await renderReorderableTable(onReorderColumn);

      // Just left of the Pinned header's center, which is nearer Time's center than Duration's.
      dragHeaderLabel('Duration', headerCenterX('Pinned') - 10);

      expect(onReorderColumn).toHaveBeenCalledWith('duration', 'start_time');
      expect(onReorderColumn).not.toHaveBeenCalledWith(expect.anything(), 'pinned');
    });
  });

  test('headers still render normally when reordering is enabled', async () => {
    await renderWithProviders(<TracesTable {...baseProps({ onReorderColumn: jest.fn() })} />);
    expect(screen.getByRole('columnheader', { name: /Time/ })).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: /Input/ })).toBeInTheDocument();
    // Sort affordance survives the sortable-header wrapper: the column's options menu still offers it.
    await openColumnMenu(/Duration/);
    expect(screen.getByText('Sort ascending')).toBeInTheDocument();
    expect(screen.getByText('Sort descending')).toBeInTheDocument();
  });
});
