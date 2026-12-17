import { describe, jest, it, expect } from '@jest/globals';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import React from 'react';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';

import { ReviewQueueList } from './ReviewQueueList';
import type { ReviewQueueItem, ReviewStatus } from './types';

const mockTraces = jest.fn().mockReturnValue({ data: [] });
jest.mock('@databricks/web-shared/model-trace-explorer', () => ({
  useGetTracesById: (...args: unknown[]) => mockTraces(...args),
}));

const renderWithProviders = (ui: React.ReactElement) =>
  render(
    <IntlProvider locale="en">
      <DesignSystemProvider>{ui}</DesignSystemProvider>
    </IntlProvider>,
  );

const item = (
  itemId: string,
  status: ReviewStatus,
  completedBy?: string,
  creationTimeMs = 1_780_000_000_000,
): ReviewQueueItem => ({
  queue_id: 'rq-1',
  item_type: 'TRACE',
  item_id: itemId,
  status,
  completed_by: completedBy,
  creation_time_ms: creationTimeMs,
  last_update_time_ms: creationTimeMs,
});

const NOW = 1_780_000_010_000;

describe('ReviewQueueList', () => {
  it('renders all column headers', () => {
    renderWithProviders(<ReviewQueueList items={[item('tr-1', 'PENDING')]} onOpen={jest.fn()} nowMs={NOW} />);
    expect(screen.getByText('Request')).toBeInTheDocument();
    expect(screen.getByText('Response')).toBeInTheDocument();
    expect(screen.getByText('Status')).toBeInTheDocument();
    expect(screen.getByText('Date added')).toBeInTheDocument();
  });

  it('shows minute/second-fidelity relative time for the date added', () => {
    // Regression: a freshly-added trace used to render "1h ago" because the
    // formatter clamped its smallest unit to 1 hour.
    const items = [
      item('tr-just-now', 'PENDING', undefined, NOW - 10_000),
      item('tr-min', 'PENDING', undefined, NOW - 5 * 60_000),
      item('tr-hr', 'PENDING', undefined, NOW - 2 * 60 * 60_000),
      item('tr-day', 'PENDING', undefined, NOW - 3 * 24 * 60 * 60_000),
    ];
    renderWithProviders(<ReviewQueueList items={items} onOpen={jest.fn()} nowMs={NOW} />);
    expect(screen.getByText('just now')).toBeInTheDocument();
    expect(screen.getByText('5m ago')).toBeInTheDocument();
    expect(screen.getByText('2h ago')).toBeInTheDocument();
    expect(screen.getByText('3d ago')).toBeInTheDocument();
  });

  it('floors each tier so a near-boundary age never rounds up to the next unit', () => {
    // 59.5 min and 23.5h must read "59m ago" / "23h ago", not round up to
    // "1h ago" / "1d ago" (which would reintroduce the clamping bug a level down).
    const items = [
      item('tr-min-boundary', 'PENDING', undefined, NOW - (59 * 60 + 30) * 1000),
      item('tr-hr-boundary', 'PENDING', undefined, NOW - (23 * 60 + 30) * 60 * 1000),
    ];
    renderWithProviders(<ReviewQueueList items={items} onOpen={jest.fn()} nowMs={NOW} />);
    expect(screen.getByText('59m ago')).toBeInTheDocument();
    expect(screen.getByText('23h ago')).toBeInTheDocument();
  });

  it('renders status tags for all items in a flat list', () => {
    renderWithProviders(
      <ReviewQueueList
        items={[item('tr-1', 'PENDING'), item('tr-2', 'COMPLETE', 'bob')]}
        onOpen={jest.fn()}
        nowMs={NOW}
      />,
    );
    expect(screen.getByText('Needs review')).toBeInTheDocument();
    expect(screen.getByText('Reviewed')).toBeInTheDocument();
  });

  it('renders request and response previews from trace data', () => {
    mockTraces.mockReturnValueOnce({
      data: [{ info: { trace_id: 'tr-1', request_preview: 'Hello world', response_preview: 'Hi there' } }],
    });
    renderWithProviders(<ReviewQueueList items={[item('tr-1', 'PENDING')]} onOpen={jest.fn()} nowMs={NOW} />);
    expect(screen.getByText('Hello world')).toBeInTheDocument();
    expect(screen.getByText('Hi there')).toBeInTheDocument();
  });

  it('renders an empty state when there are no traces', () => {
    renderWithProviders(<ReviewQueueList items={[]} onOpen={jest.fn()} nowMs={NOW} />);
    expect(screen.getByText('No traces in this queue yet')).toBeInTheDocument();
  });

  it('shows an "Add traces" CTA in the empty state that calls onGoToTraces', () => {
    const onGoToTraces = jest.fn();
    renderWithProviders(<ReviewQueueList items={[]} onOpen={jest.fn()} nowMs={NOW} onGoToTraces={onGoToTraces} />);
    fireEvent.click(screen.getByText('Add traces'));
    expect(onGoToTraces).toHaveBeenCalledTimes(1);
  });

  it('omits the "Add traces" CTA when onGoToTraces is not provided', () => {
    renderWithProviders(<ReviewQueueList items={[]} onOpen={jest.fn()} nowMs={NOW} />);
    expect(screen.queryByText('Add traces')).not.toBeInTheDocument();
  });

  it('calls onOpen when a row is clicked', () => {
    const onOpen = jest.fn();
    renderWithProviders(<ReviewQueueList items={[item('tr-1', 'PENDING')]} onOpen={onOpen} nowMs={NOW} />);
    fireEvent.click(screen.getByText('Needs review'));
    expect(onOpen).toHaveBeenCalledTimes(1);
    expect(onOpen).toHaveBeenCalledWith(expect.objectContaining({ item_id: 'tr-1' }));
  });

  it.each([
    { activation: 'Enter', key: '{Enter}', status: 'COMPLETE' as const, selectable: false },
    { activation: 'Space', key: ' ', status: 'DECLINED' as const, selectable: false },
    { activation: 'Enter', key: '{Enter}', status: 'COMPLETE' as const, selectable: true },
    { activation: 'Space', key: ' ', status: 'DECLINED' as const, selectable: true },
  ])(
    'opens a non-first $status item with $activation when selectable=$selectable',
    async ({ key, status, selectable }) => {
      const user = userEvent.setup();
      const onOpen = jest.fn();
      const target = item('tr-2', status);
      renderWithProviders(
        <ReviewQueueList
          items={[item('tr-1', 'PENDING'), target]}
          onOpen={onOpen}
          nowMs={NOW}
          onRemoveItems={
            selectable ? jest.fn<(ids: string[]) => Promise<void>>().mockResolvedValue(undefined) : undefined
          }
        />,
      );

      const openButton = screen.getByRole('button', { name: 'Open trace tr-2 for review' });
      for (let tab = 0; tab < 20 && document.activeElement !== openButton; tab++) {
        await user.tab();
      }
      expect(openButton).toHaveFocus();
      await user.keyboard(key);

      expect(onOpen).toHaveBeenCalledTimes(1);
      expect(onOpen).toHaveBeenCalledWith(target);
      const checkboxes = screen.queryAllByRole('checkbox');
      expect(checkboxes).toHaveLength(selectable ? 3 : 0);
      checkboxes.forEach((checkbox) => expect(checkbox).not.toBeChecked());
    },
  );

  it('keeps keyboard selection separate from the row open action', async () => {
    const user = userEvent.setup();
    const onOpen = jest.fn();
    const target = item('tr-1', 'COMPLETE');
    renderWithProviders(
      <ReviewQueueList
        items={[target, item('tr-2', 'DECLINED')]}
        onOpen={onOpen}
        nowMs={NOW}
        onRemoveItems={jest.fn<(ids: string[]) => Promise<void>>().mockResolvedValue(undefined)}
      />,
    );

    const rowCheckbox = screen.getAllByRole('checkbox')[1];
    for (let tab = 0; tab < 20 && document.activeElement !== rowCheckbox; tab++) {
      await user.tab();
    }
    expect(rowCheckbox).toHaveFocus();
    await user.keyboard(' ');
    expect(rowCheckbox).toBeChecked();
    expect(onOpen).not.toHaveBeenCalled();

    await user.tab();
    expect(screen.getByRole('button', { name: 'Open trace tr-1 for review' })).toHaveFocus();
    await user.keyboard('{Enter}');
    expect(onOpen).toHaveBeenCalledTimes(1);
    expect(onOpen).toHaveBeenCalledWith(target);
    expect(rowCheckbox).toBeChecked();
  });

  it('opens the chosen item once on a button click without selecting it', async () => {
    const user = userEvent.setup();
    const onOpen = jest.fn();
    const target = item('tr-2', 'DECLINED');
    renderWithProviders(
      <ReviewQueueList
        items={[item('tr-1', 'PENDING'), target]}
        onOpen={onOpen}
        nowMs={NOW}
        onRemoveItems={jest.fn<(ids: string[]) => Promise<void>>().mockResolvedValue(undefined)}
      />,
    );

    await user.click(screen.getByRole('button', { name: 'Open trace tr-2 for review' }));
    expect(onOpen).toHaveBeenCalledTimes(1);
    expect(onOpen).toHaveBeenCalledWith(target);
    screen.getAllByRole('checkbox').forEach((checkbox) => expect(checkbox).not.toBeChecked());
  });

  it.each([undefined, 'Same request'])('identifies each open action when request previews are %s', (preview) => {
    mockTraces.mockReturnValueOnce({
      data: [
        { info: { trace_id: 'tr-1', request_preview: preview } },
        { info: { trace_id: 'tr-2', request_preview: preview } },
      ],
    });
    renderWithProviders(
      <ReviewQueueList items={[item('tr-1', 'COMPLETE'), item('tr-2', 'DECLINED')]} onOpen={jest.fn()} nowMs={NOW} />,
    );

    for (const traceId of ['tr-1', 'tr-2']) {
      const openButton = screen.getByRole('button', { name: `Open trace ${traceId} for review` });
      expect(openButton.closest('[role="cell"]')).toHaveTextContent(preview ?? '—');
    }
  });

  it('renders the declined status label', () => {
    renderWithProviders(<ReviewQueueList items={[item('tr-3', 'DECLINED', 'carol')]} onOpen={jest.fn()} nowMs={NOW} />);
    expect(screen.getByText('Declined')).toBeInTheDocument();
  });

  it('filters to only pending items when Needs review is clicked', () => {
    renderWithProviders(
      <ReviewQueueList
        items={[item('tr-1', 'PENDING'), item('tr-2', 'COMPLETE', 'bob')]}
        onOpen={jest.fn()}
        nowMs={NOW}
      />,
    );
    expect(screen.getByText('Needs review')).toBeInTheDocument();
    expect(screen.getByText('Reviewed')).toBeInTheDocument();
    fireEvent.click(screen.getByText('Needs review (1)'));
    expect(screen.getByText('Needs review')).toBeInTheDocument();
    expect(screen.queryByText('Reviewed')).not.toBeInTheDocument();
  });

  it('filters to only completed items when Completed is clicked', () => {
    renderWithProviders(
      <ReviewQueueList
        items={[item('tr-1', 'PENDING'), item('tr-2', 'COMPLETE', 'bob')]}
        onOpen={jest.fn()}
        nowMs={NOW}
      />,
    );
    fireEvent.click(screen.getByText('Completed (1)'));
    expect(screen.queryByText('Needs review')).not.toBeInTheDocument();
    expect(screen.getByText('Reviewed')).toBeInTheDocument();
  });

  it('sorts by Date added when the column header is clicked', () => {
    mockTraces.mockReturnValue({
      data: [
        { info: { trace_id: 'early', request_preview: 'req-early' } },
        { info: { trace_id: 'late', request_preview: 'req-late' } },
      ],
    });
    const items = [
      item('early', 'PENDING', undefined, 1_780_000_000_000),
      item('late', 'PENDING', undefined, 1_780_000_090_000),
    ];
    renderWithProviders(<ReviewQueueList items={items} onOpen={jest.fn()} nowMs={NOW + 100_000} />);
    const dateHeader = screen.getByText('Date added');
    fireEvent.click(dateHeader);
    const rows = screen.getAllByText(/req-early|req-late/);
    expect(rows[0].textContent).toBe('req-early');
    expect(rows[1].textContent).toBe('req-late');
    fireEvent.click(dateHeader);
    const rowsDesc = screen.getAllByText(/req-early|req-late/);
    expect(rowsDesc[0].textContent).toBe('req-late');
    expect(rowsDesc[1].textContent).toBe('req-early');
    mockTraces.mockReturnValue({ data: [] });
  });

  it('clears the sort on the third Date added click (asc -> desc -> none)', () => {
    mockTraces.mockReturnValue({
      data: [
        { info: { trace_id: 'early', request_preview: 'req-early' } },
        { info: { trace_id: 'late', request_preview: 'req-late' } },
      ],
    });
    // Provided late-first; with no sort the rows keep this input order.
    const items = [
      item('late', 'PENDING', undefined, 1_780_000_090_000),
      item('early', 'PENDING', undefined, 1_780_000_000_000),
    ];
    renderWithProviders(<ReviewQueueList items={items} onOpen={jest.fn()} nowMs={NOW + 100_000} />);
    const dateHeader = screen.getByText('Date added');
    fireEvent.click(dateHeader); // asc
    fireEvent.click(dateHeader); // desc
    fireEvent.click(dateHeader); // none -> back to input order
    const rows = screen.getAllByText(/req-early|req-late/);
    expect(rows[0].textContent).toBe('req-late');
    expect(rows[1].textContent).toBe('req-early');
    mockTraces.mockReturnValue({ data: [] });
  });

  it('shows an empty state when the active filter matches no traces', () => {
    renderWithProviders(<ReviewQueueList items={[item('tr-1', 'PENDING')]} onOpen={jest.fn()} nowMs={NOW} />);
    // No completed items, so the "Completed (0)" bucket renders the empty message.
    fireEvent.click(screen.getByText('Completed (0)'));
    expect(screen.getByText('No traces match this filter.')).toBeInTheDocument();
  });

  it('clears row selection when the status filter changes', () => {
    renderWithProviders(
      <ReviewQueueList
        items={[item('tr-1', 'PENDING'), item('tr-2', 'COMPLETE', 'bob')]}
        onOpen={jest.fn()}
        nowMs={NOW}
        onRemoveItems={jest.fn<(ids: string[]) => Promise<void>>().mockResolvedValue(undefined)}
      />,
    );
    // checkboxes[0] is select-all; [1] is the first row.
    const checkboxes = screen.getAllByRole('checkbox');
    fireEvent.click(checkboxes[1]);
    expect(screen.getByRole('button', { name: 'Unassign' })).toBeInTheDocument();
    // Switching filters resets the selection so hidden rows can't be deleted.
    fireEvent.click(screen.getByText('Completed (1)'));
    expect(screen.queryByRole('button', { name: 'Unassign' })).not.toBeInTheDocument();
  });

  it('clears the selection only after a successful removal', async () => {
    const onRemoveItems = jest.fn<(ids: string[]) => Promise<void>>().mockResolvedValue(undefined);
    renderWithProviders(
      <ReviewQueueList
        items={[item('tr-1', 'PENDING')]}
        onOpen={jest.fn()}
        nowMs={NOW}
        onRemoveItems={onRemoveItems}
      />,
    );
    fireEvent.click(screen.getAllByRole('checkbox')[1]);
    fireEvent.click(screen.getByRole('button', { name: 'Unassign' }));
    await waitFor(() => expect(onRemoveItems).toHaveBeenCalledTimes(1));
    expect(onRemoveItems).toHaveBeenCalledWith(['tr-1']);
    // The Unassign button only shows with a selection, so its absence proves the
    // selection was cleared once the removal landed.
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Unassign' })).not.toBeInTheDocument());
  });

  it('keeps the selection when the removal fails, so the reviewer can retry', async () => {
    const onRemoveItems = jest.fn<(ids: string[]) => Promise<void>>().mockRejectedValue(new Error('boom'));
    renderWithProviders(
      <ReviewQueueList
        items={[item('tr-1', 'PENDING')]}
        onOpen={jest.fn()}
        nowMs={NOW}
        onRemoveItems={onRemoveItems}
      />,
    );
    const firstRow = screen.getAllByRole('checkbox')[1];
    fireEvent.click(firstRow);
    fireEvent.click(screen.getByRole('button', { name: 'Unassign' }));
    await waitFor(() => expect(onRemoveItems).toHaveBeenCalledTimes(1));
    expect(onRemoveItems).toHaveBeenCalledWith(['tr-1']);
    // The rejection is swallowed in handleDelete's no-op catch (no state update),
    // so the row stays checked and its Unassign button persists. waitFor lets the
    // rejected promise settle before asserting, mirroring the success test.
    await waitFor(() => {
      expect(firstRow).toBeChecked();
      expect(screen.getByRole('button', { name: 'Unassign' })).toBeInTheDocument();
    });
  });

  it('clears only the removed ids, preserving rows selected mid-removal', async () => {
    // Row checkboxes stay enabled during an in-flight removal, so a reviewer can
    // select more rows before it lands. Clearing the whole selection on success
    // would wipe those; only the submitted ids should be dropped.
    let resolveRemoval!: () => void;
    const onRemoveItems = jest
      .fn<(ids: string[]) => Promise<void>>()
      .mockReturnValue(new Promise<void>((resolve) => (resolveRemoval = resolve)));
    renderWithProviders(
      <ReviewQueueList
        items={[item('tr-1', 'PENDING'), item('tr-2', 'PENDING')]}
        onOpen={jest.fn()}
        nowMs={NOW}
        onRemoveItems={onRemoveItems}
      />,
    );
    const [, row1, row2] = screen.getAllByRole('checkbox'); // [0] is select-all
    fireEvent.click(row1);
    fireEvent.click(screen.getByRole('button', { name: 'Unassign' }));
    await waitFor(() => expect(onRemoveItems).toHaveBeenCalledWith(['tr-1']));
    // Select another row while the removal is still in flight.
    fireEvent.click(row2);
    expect(row2).toBeChecked();
    // The removal lands: only tr-1 is dropped; the mid-flight tr-2 selection survives.
    resolveRemoval();
    await waitFor(() => expect(row1).not.toBeChecked());
    expect(row2).toBeChecked();
  });

  it('offers copy-link menu items in the share dropdown', async () => {
    const onCopyLink = jest.fn();
    renderWithProviders(
      <ReviewQueueList
        items={[item('tr-1', 'PENDING')]}
        title="My queue"
        onOpen={jest.fn()}
        nowMs={NOW}
        onCopyLink={onCopyLink}
      />,
    );
    expect(screen.queryByRole('button', { name: 'Queue settings' })).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: 'Share queue' }));
    await userEvent.click(screen.getByText('Share queue link'));
    expect(onCopyLink).toHaveBeenCalledWith({ startReview: false });

    await userEvent.click(screen.getByRole('button', { name: 'Share queue' }));
    await userEvent.click(screen.getByText('Share review link'));
    expect(onCopyLink).toHaveBeenCalledWith({ startReview: true });
  });

  it('hides the gear menu when no actions are available', () => {
    renderWithProviders(
      <ReviewQueueList items={[item('tr-1', 'PENDING')]} title="My queue" onOpen={jest.fn()} nowMs={NOW} />,
    );
    expect(screen.queryByRole('button', { name: 'Queue settings' })).not.toBeInTheDocument();
  });
});
