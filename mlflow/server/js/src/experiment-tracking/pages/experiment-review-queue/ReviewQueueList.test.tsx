import { describe, jest, it, expect } from '@jest/globals';
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import React from 'react';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';

import { ReviewQueueItemAssigneesModal } from './ReviewQueueItemAssigneesModal';
import { ReviewQueueList } from './ReviewQueueList';
import type { ReviewQueueItem, ReviewStatus } from './types';

const mockSetAssignees = jest.fn();
jest.mock('./hooks/useSetReviewQueueItemAssigneesMutation', () => ({
  useSetReviewQueueItemAssigneesMutation: () => ({ mutate: mockSetAssignees }),
}));

const mockTraces = jest.fn().mockReturnValue({ data: [] });
jest.mock('@databricks/web-shared/model-trace-explorer', () => ({
  useGetTracesById: (...args: unknown[]) => mockTraces(...args),
}));

const renderWithProviders = (ui: React.ReactElement) =>
  render(ui, {
    wrapper: ({ children }) => (
      <IntlProvider locale="en">
        <DesignSystemProvider>{children}</DesignSystemProvider>
      </IntlProvider>
    ),
  });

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
  it('selects and clears an inclusive range and moves focus to the clicked checkbox', async () => {
    const onOpen = jest.fn();
    renderWithProviders(
      <ReviewQueueList
        items={['a', 'b', 'c', 'd'].map((id) => item(id, 'PENDING'))}
        onOpen={onOpen}
        onRemoveItems={jest.fn<() => Promise<void>>()}
        nowMs={NOW}
      />,
    );
    const [, first, second, third, fourth] = screen.getAllByRole('checkbox');
    first.focus();
    fireEvent.click(first);
    const label = fourth.closest('label') as HTMLLabelElement;
    fireEvent.mouseDown(label, { shiftKey: true });
    fireEvent.click(label, { shiftKey: true });
    expect(fourth).toHaveFocus();
    for (const checkbox of [first, second, third, fourth]) {
      expect(checkbox).toBeChecked();
    }

    second.focus();
    fireEvent.click(second);
    fireEvent.mouseDown(fourth, { shiftKey: true });
    fireEvent.click(fourth, { shiftKey: true });
    expect(fourth).toHaveFocus();
    expect(first).toBeChecked();
    for (const checkbox of [second, third, fourth]) {
      expect(checkbox).not.toBeChecked();
    }
    await userEvent.setup().keyboard(' ');
    expect(fourth).toBeChecked();
    expect(second).not.toBeChecked();
    expect(onOpen).not.toHaveBeenCalled();
  });

  it('drops the range anchor when the status filter changes', () => {
    renderWithProviders(
      <ReviewQueueList
        items={[item('a', 'PENDING'), item('b', 'COMPLETE'), item('c', 'PENDING')]}
        onOpen={jest.fn()}
        onRemoveItems={jest.fn<() => Promise<void>>()}
        nowMs={NOW}
      />,
    );
    fireEvent.click(screen.getAllByRole('checkbox')[1]);
    fireEvent.click(screen.getByText('Needs review (2)'));

    const [, first, last] = screen.getAllByRole('checkbox');
    fireEvent.click(last, { shiftKey: true });
    expect(first).not.toBeChecked();
    expect(last).toBeChecked();
  });

  it('filters custom queue rows by assignee and clears the selection and range anchor', async () => {
    const user = userEvent.setup();
    const items = [
      { ...item('tr-1', 'PENDING'), assignees: ['Alice'] },
      { ...item('tr-2', 'PENDING'), assignees: ['bob'] },
      { ...item('tr-3', 'COMPLETE'), assignees: ['alice'] },
      item('tr-4', 'PENDING'),
    ];
    const props: React.ComponentProps<typeof ReviewQueueList> = {
      title: 'Customer support',
      queueReviewers: ['alice', 'bob'],
      onOpen: jest.fn(),
      onRemoveItems: jest.fn<(ids: string[]) => Promise<void>>(),
      nowMs: NOW,
      items,
    };
    const { rerender } = renderWithProviders(<ReviewQueueList {...props} />);

    await user.click(screen.getAllByRole('checkbox')[1]);
    await user.click(screen.getByRole('combobox', { name: 'Filter by assignee' }));
    await user.click(screen.getByRole('option', { name: 'alice' }));
    expect(screen.getAllByRole('checkbox')).toHaveLength(3);
    expect(screen.queryByText('bob')).not.toBeInTheDocument();
    expect(screen.getByText('All (2)')).toBeInTheDocument();
    expect(screen.getByText('Needs review (1)')).toBeInTheDocument();
    expect(screen.getByText('Completed (1)')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Unassign' })).not.toBeInTheDocument();

    const [, first, last] = screen.getAllByRole('checkbox');
    fireEvent.click(last, { shiftKey: true });
    expect(first).not.toBeChecked();
    expect(last).toBeChecked();

    rerender(
      <ReviewQueueList
        {...props}
        items={items.map((row) => (row.item_id === 'tr-3' ? { ...row, assignees: ['bob'] } : row))}
      />,
    );
    expect(screen.getAllByRole('checkbox')).toHaveLength(2);
    expect(screen.queryByRole('button', { name: 'Unassign' })).not.toBeInTheDocument();

    fireEvent.click(screen.getAllByRole('checkbox')[1]);
    rerender(<ReviewQueueList {...props} queueReviewers={['bob']} />);
    expect(screen.getByRole('combobox', { name: 'Filter by assignee' })).toHaveTextContent('All assignees');
    expect(screen.getByText('All (4)')).toBeInTheDocument();
    const [, restoredFirst, , , restoredLast] = screen.getAllByRole('checkbox');
    expect(restoredFirst).not.toBeChecked();
    fireEvent.click(restoredLast, { shiftKey: true });
    expect(restoredFirst).not.toBeChecked();
    expect(restoredLast).toBeChecked();
  });

  it('shows assignees in a custom queue and limits editing to managers', () => {
    renderWithProviders(
      <ReviewQueueList
        items={[{ ...item('tr-1', 'PENDING'), assignees: ['alice'] }, item('tr-2', 'PENDING')]}
        queueReviewers={['alice', 'bob']}
        onOpen={jest.fn()}
        nowMs={NOW}
      />,
    );
    expect(screen.getByText('Assignees')).toBeInTheDocument();
    expect(screen.getByText('alice')).toBeInTheDocument();
    expect(screen.getByText('Unassigned')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Edit assignees' })).not.toBeInTheDocument();
  });

  it('edits assignees with the queue membership without opening the review', () => {
    const onOpen = jest.fn();
    renderWithProviders(
      <ReviewQueueList
        items={[{ ...item('tr-1', 'PENDING'), assignees: ['alice'] }]}
        queueReviewers={['alice', 'bob']}
        canAssignItems
        onOpen={onOpen}
        nowMs={NOW}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Edit assignees' }));
    expect(onOpen).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('combobox'));
    expect(screen.getByRole('checkbox', { name: 'alice' })).toBeChecked();
    fireEvent.click(screen.getByRole('checkbox', { name: 'alice' }));
    fireEvent.click(screen.getByRole('checkbox', { name: 'bob' }));
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    expect(mockSetAssignees).toHaveBeenCalledWith(
      { queue_id: 'rq-1', item_id: 'tr-1', assignees: ['bob'] },
      expect.objectContaining({ onSuccess: expect.any(Function) }),
    );
  });

  it('adds assignees to the selected items without replacing their existing assignments', () => {
    renderWithProviders(
      <ReviewQueueItemAssigneesModal
        target={{ queueId: 'rq-1', itemIds: ['tr-1', 'tr-2'], operation: 'add' }}
        reviewers={['alice', 'bob']}
        onClose={jest.fn()}
      />,
    );
    fireEvent.click(screen.getByRole('combobox'));
    fireEvent.click(screen.getByRole('checkbox', { name: 'bob' }));
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    expect(mockSetAssignees).toHaveBeenLastCalledWith(
      { queue_id: 'rq-1', item_ids: ['tr-1', 'tr-2'], operation: 'add', assignees: ['bob'] },
      expect.objectContaining({ onSuccess: expect.any(Function) }),
    );
  });

  it('retries bulk assignment on remaining traces and disables Save when they are all detached', async () => {
    const user = userEvent.setup();
    const items = [item('tr-1', 'PENDING'), item('tr-2', 'PENDING')];
    const props = {
      onOpen: jest.fn(),
      onRemoveItems: jest.fn<(ids: string[]) => Promise<void>>(),
      queueReviewers: ['alice', 'bob'],
      canAssignItems: true,
      nowMs: NOW,
    };
    const { rerender } = renderWithProviders(<ReviewQueueList {...props} items={items} />);

    await user.click(screen.getAllByRole('checkbox')[0]);
    await user.click(screen.getByRole('button', { name: 'Edit selected assignees' }));
    await user.click(screen.getByRole('menuitem', { name: 'Add assignees' }));
    const dialog = within(screen.getByRole('dialog', { name: 'Add assignees' }));
    const save = dialog.getByRole('button', { name: 'Save' });
    const picker = dialog.getByRole('combobox');
    await user.click(picker);
    await user.click(screen.getByRole('option', { name: 'bob' }));
    await user.click(picker);
    await user.click(save);
    expect(mockSetAssignees).toHaveBeenLastCalledWith(
      { queue_id: 'rq-1', item_ids: ['tr-1', 'tr-2'], operation: 'add', assignees: ['bob'] },
      expect.anything(),
    );

    rerender(<ReviewQueueList {...props} items={items.slice(1)} />);
    await user.click(save);
    expect(mockSetAssignees).toHaveBeenLastCalledWith(
      { queue_id: 'rq-1', item_ids: ['tr-2'], operation: 'add', assignees: ['bob'] },
      expect.anything(),
    );

    rerender(<ReviewQueueList {...props} items={[]} />);
    expect(save).toBeDisabled();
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

  it('checks new questions against each personal source queue', () => {
    const completedTime = 100;
    renderWithProviders(
      <ReviewQueueList
        items={[
          { ...item('tr-1', 'COMPLETE'), queue_id: 'rq-1', completed_time_ms: completedTime },
          { ...item('tr-2', 'COMPLETE'), queue_id: 'rq-2', completed_time_ms: completedTime },
        ]}
        onOpen={jest.fn()}
        nowMs={NOW}
        latestQuestionCreatedAtMsByQueueId={
          new Map([
            ['rq-1', completedTime - 1],
            ['rq-2', completedTime + 1],
          ])
        }
      />,
    );
    expect(screen.getAllByText('New questions')).toHaveLength(1);
  });
});
