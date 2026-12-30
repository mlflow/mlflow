import { describe, jest, it, expect, beforeEach, afterEach } from '@jest/globals';
import { act, render, screen, fireEvent, waitFor, within } from '@testing-library/react';
import React from 'react';

import { DesignSystemEventProvider, DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';

import { FocusedReview } from './FocusedReview';
import type { LabelSchema } from '../../components/label-schemas';
import type { ReviewQueueItem } from './types';
import Utils from '../../../common/utils/Utils';
import { shouldEnableReviewQueueManagedParity } from '../../../common/utils/FeatureUtils';

jest.mock('../../../common/utils/FeatureUtils', () => ({
  ...jest.requireActual<typeof import('../../../common/utils/FeatureUtils')>('../../../common/utils/FeatureUtils'),
  shouldEnableReviewQueueManagedParity: jest.fn(() => false),
}));

const FEEDBACK_SUBMITTED_COMPONENT_ID = 'mlflow.experiment-review-queue.focused-review.feedback-submitted';

let mockTraceData: unknown[] = [];
jest.mock('@databricks/web-shared/model-trace-explorer', () => ({
  useGetTracesById: () => ({ data: mockTraceData, isLoading: false }),
}));

const mockCreateAssessment = jest.fn();
jest.mock('./hooks/useCreateReviewAssessmentMutation', () => ({
  useCreateReviewAssessmentMutation: () => ({
    createReviewAssessmentAsync: mockCreateAssessment,
    isCreatingAssessment: false,
  }),
}));
let mockPriorAnswersResult: { priorAnswers: unknown[]; isLoading: boolean; isFetching: boolean } = {
  priorAnswers: [],
  isLoading: false,
  isFetching: false,
};
jest.mock('./hooks/useTraceAssessmentsQuery', () => ({
  useTraceAssessmentsQuery: () => mockPriorAnswersResult,
}));

const passFailSchema = (schemaId = 's1', name = 'Looks good?', enableComment = false): LabelSchema => ({
  schema_id: schemaId,
  experiment_id: 'exp-1',
  name,
  type: 'FEEDBACK',
  input: { pass_fail: { positive_label: 'Pass', negative_label: 'Fail' } },
  enable_comment: enableComment,
});

const numericSchema = (schemaId: string, name: string): LabelSchema => ({
  schema_id: schemaId,
  experiment_id: 'exp-1',
  name,
  type: 'FEEDBACK',
  input: { numeric: {} },
  enable_comment: false,
});

const multiSelectSchema = (schemaId: string, name: string, options: string[]): LabelSchema => ({
  schema_id: schemaId,
  experiment_id: 'exp-1',
  name,
  type: 'FEEDBACK',
  input: { categorical: { options, multi_select: true } },
  enable_comment: false,
});

const questionSchema = (name: string, input: LabelSchema['input']): LabelSchema => ({
  schema_id: `s-${name}`,
  experiment_id: 'exp-1',
  name,
  type: 'FEEDBACK',
  input,
  enable_comment: false,
});

const pendingItem: ReviewQueueItem = {
  queue_id: 'rq-1',
  item_type: 'TRACE',
  item_id: 'tr-1',
  status: 'PENDING',
  creation_time_ms: 1_780_000_000_000,
  last_update_time_ms: 1_780_000_000_000,
};

const renderFocused = (
  schemas: LabelSchema[],
  onSetStatus: (status: string) => Promise<void>,
  opts: {
    canReview?: boolean;
    isAvailableForReview?: (item: ReviewQueueItem) => boolean;
    item?: ReviewQueueItem;
    items?: ReviewQueueItem[];
    onSelect?: () => void;
    onBack?: () => void;
    eventCallback?: (e: { componentId: string }) => void;
    resolveNextPendingItem?: (candidates: ReviewQueueItem[]) => Promise<{ nextItemKey?: string }>;
  } = {},
) => {
  const item = opts.item ?? pendingItem;
  return render(
    <DesignSystemEventProvider callback={opts.eventCallback ?? (() => {})}>
      <IntlProvider locale="en">
        <DesignSystemProvider>
          <FocusedReview
            item={item}
            items={opts.items ?? [item]}
            schemas={schemas}
            completedBy="tester"
            isSettingStatus={false}
            canReview={opts.canReview ?? true}
            isAvailableForReview={opts.isAvailableForReview}
            onBack={opts.onBack ?? jest.fn()}
            onSelect={opts.onSelect ?? jest.fn()}
            onSetStatus={onSetStatus}
            resolveNextPendingItem={opts.resolveNextPendingItem}
          />
        </DesignSystemProvider>
      </IntlProvider>
    </DesignSystemEventProvider>,
  );
};

const completeItem: ReviewQueueItem = {
  ...pendingItem,
  status: 'COMPLETE',
  completed_by: 'tester',
  completed_time_ms: 1_780_000_001_000,
};

const declinedItem: ReviewQueueItem = { ...pendingItem, status: 'DECLINED' };

describe('FocusedReview single Pass/Fail auto-submit', () => {
  beforeEach(() => {
    mockCreateAssessment.mockReset();
    mockCreateAssessment.mockImplementation(() => Promise.resolve());
  });

  it('hides Submit and auto-submits the picked answer when the only question is a Pass/Fail', async () => {
    const onSetStatus = jest.fn((_status: string) => Promise.resolve());
    renderFocused([passFailSchema()], onSetStatus);

    // No explicit Submit button — picking the answer submits.
    expect(screen.queryByText('Submit')).not.toBeInTheDocument();

    fireEvent.click(screen.getByText('Pass'));

    await waitFor(() => expect(onSetStatus).toHaveBeenCalledWith('COMPLETE'));
    expect(mockCreateAssessment).toHaveBeenCalledWith(
      expect.objectContaining({ name: 'Looks good?', value: true, assessmentKind: 'feedback' }),
    );
  });

  it('rechecks pending candidates after the status write', async () => {
    let finishStatusWrite!: () => void;
    const onSetStatus = jest.fn((_status: string) => new Promise<void>((resolve) => (finishStatusWrite = resolve)));
    const resolveNextPendingItem = jest.fn(async (_candidates: ReviewQueueItem[]) => ({}));
    const assignedElsewhere = { ...pendingItem, item_id: 'tr-2', assignees: ['other'] };
    const nextItem = { ...pendingItem, item_id: 'tr-3' };
    const onSelect = jest.fn();
    renderFocused([passFailSchema()], onSetStatus, {
      items: [pendingItem, assignedElsewhere, nextItem],
      isAvailableForReview: (item) => !item.assignees?.length,
      resolveNextPendingItem,
      onSelect,
    });

    fireEvent.click(screen.getByRole('button', { name: 'Next trace' }));
    expect(onSelect).toHaveBeenLastCalledWith('tr-2');
    fireEvent.click(screen.getByRole('button', { name: 'Next unreviewed' }));
    expect(onSelect).toHaveBeenLastCalledWith('tr-3');
    fireEvent.click(screen.getByText('Pass'));

    await waitFor(() => expect(onSetStatus).toHaveBeenCalledWith('COMPLETE'));
    expect(resolveNextPendingItem).not.toHaveBeenCalled();
    finishStatusWrite();
    await waitFor(() => expect(resolveNextPendingItem).toHaveBeenCalledWith([nextItem]));
  });

  it('allows only one Submit while checking the next trace', async () => {
    const next = { ...pendingItem, item_id: 'next' };
    let finishRefetch!: (result: { nextItemKey: string }) => void;
    const resolveNextPendingItem = jest.fn(
      () => new Promise<{ nextItemKey: string }>((resolve) => (finishRefetch = resolve)),
    );
    const onSetStatus = jest.fn(async () => {});
    const onSelect = jest.fn();
    renderFocused([passFailSchema('s1', 'Looks good?', true)], onSetStatus, {
      items: [pendingItem, next],
      resolveNextPendingItem,
      onSelect,
    });

    fireEvent.click(screen.getByText('Pass'));
    const submit = screen.getByRole('button', { name: 'Submit' });
    fireEvent.click(submit);
    await waitFor(() => expect(resolveNextPendingItem).toHaveBeenCalledTimes(1));

    expect(submit).toBeDisabled();
    fireEvent.click(submit);
    await act(async () => finishRefetch({ nextItemKey: next.item_id }));
    expect(mockCreateAssessment).toHaveBeenCalledTimes(1);
    expect(onSetStatus).toHaveBeenCalledTimes(1);
    expect(resolveNextPendingItem).toHaveBeenCalledTimes(1);
    expect(onSelect.mock.calls).toEqual([[next.item_id]]);
  });

  it.each(['Exit review', 'Previous trace'])('honors %s while the queue is refreshing after submit', async (action) => {
    const previous = { ...pendingItem, item_id: 'previous', status: 'COMPLETE' as const };
    const next = { ...pendingItem, item_id: 'next' };
    let finishRefetch!: (result: { nextItemKey: string }) => void;
    const resolveNextPendingItem = jest.fn(
      (_candidates: ReviewQueueItem[]) =>
        new Promise<{ nextItemKey: string }>((resolve) => {
          finishRefetch = resolve;
        }),
    );
    const onSelect = jest.fn();
    const onBack = jest.fn();
    renderFocused([passFailSchema()], async () => {}, {
      items: [previous, pendingItem, next],
      resolveNextPendingItem,
      onSelect,
      onBack,
    });

    fireEvent.click(screen.getByText('Pass'));
    await waitFor(() => expect(resolveNextPendingItem).toHaveBeenCalledWith([next]));
    fireEvent.click(screen.getByRole('button', { name: action }));
    await act(async () => finishRefetch({ nextItemKey: next.item_id }));

    if (action === 'Exit review') {
      expect(onBack).toHaveBeenCalledTimes(1);
      expect(onSelect).not.toHaveBeenCalled();
    } else {
      expect(onSelect.mock.calls).toEqual([[previous.item_id]]);
      expect(onBack).not.toHaveBeenCalled();
    }
  });

  it('keeps the Submit button and does not auto-submit with more than one question', () => {
    const onSetStatus = jest.fn((_status: string) => Promise.resolve());
    renderFocused([passFailSchema(), passFailSchema('s2', 'Also good?')], onSetStatus);

    expect(screen.getByText('Submit')).toBeInTheDocument();
    fireEvent.click(screen.getAllByText('Pass')[0]);
    expect(onSetStatus).not.toHaveBeenCalled();
    expect(mockCreateAssessment).not.toHaveBeenCalled();
  });

  it('does not auto-submit a single Pass/Fail that also collects a rationale', () => {
    const onSetStatus = jest.fn((_status: string) => Promise.resolve());
    renderFocused([passFailSchema('s1', 'Looks good?', true)], onSetStatus);

    expect(screen.getByText('Submit')).toBeInTheDocument();
    fireEvent.click(screen.getByText('Pass'));
    expect(onSetStatus).not.toHaveBeenCalled();
  });
});

describe('FocusedReview submit requires at least one answer', () => {
  let errorToastSpy: jest.SpiedFunction<typeof Utils.displayGlobalErrorNotification>;
  beforeEach(() => {
    errorToastSpy = jest.spyOn(Utils, 'displayGlobalErrorNotification').mockImplementation(() => {});
    mockCreateAssessment.mockReset();
    mockCreateAssessment.mockImplementation(() => Promise.resolve());
  });
  afterEach(() => {
    errorToastSpy.mockRestore();
    mockPriorAnswersResult = { priorAnswers: [], isLoading: false, isFetching: false };
  });

  it('disables Submit until a question is answered, then completes', async () => {
    const onSetStatus = jest.fn((_status: string) => Promise.resolve());
    // Two questions so the explicit Submit button renders (not the auto-submit case).
    renderFocused([passFailSchema(), passFailSchema('s2', 'Also good?')], onSetStatus);

    // Nothing answered yet — completing now would record no assessments.
    expect(screen.getByText('Submit').closest('button')).toBeDisabled();

    fireEvent.click(screen.getAllByText('Pass')[0]);
    expect(screen.getByText('Submit').closest('button')).not.toBeDisabled();

    fireEvent.click(screen.getByText('Submit'));
    await waitFor(() => expect(onSetStatus).toHaveBeenCalledWith('COMPLETE'));
    expect(mockCreateAssessment).toHaveBeenCalledTimes(1);
    expect(mockCreateAssessment).toHaveBeenCalledWith(
      expect.objectContaining({ name: 'Looks good?', value: true, assessmentKind: 'feedback' }),
    );
  });

  it('does not offer a Decline action on a pending trace (decline removed from the UI)', () => {
    const onSetStatus = jest.fn((_status: string) => Promise.resolve());
    renderFocused([passFailSchema(), passFailSchema('s2', 'Also good?')], onSetStatus);
    // Decline is gone; a pending trace's only action is Submit (Move to Todo is
    // terminal-only).
    expect(screen.queryByText('Decline')).not.toBeInTheDocument();
    expect(screen.queryByText('Move to Todo')).not.toBeInTheDocument();
    expect(screen.getByText('Submit')).toBeInTheDocument();
  });

  it('logs a feedback-submitted telemetry event once the review is submitted', async () => {
    const eventCallback = jest.fn();
    const onSetStatus = jest.fn((_status: string) => Promise.resolve());
    renderFocused([passFailSchema(), passFailSchema('s2', 'Also good?')], onSetStatus, { eventCallback });

    fireEvent.click(screen.getAllByText('Pass')[0]);
    fireEvent.click(screen.getByText('Submit'));
    await waitFor(() =>
      expect(eventCallback).toHaveBeenCalledWith(
        expect.objectContaining({ componentId: FEEDBACK_SUBMITTED_COMPONENT_ID }),
      ),
    );
  });

  it('logs the feedback-submitted event on the single Pass/Fail auto-submit path too', async () => {
    const eventCallback = jest.fn();
    const onSetStatus = jest.fn((_status: string) => Promise.resolve());
    // Single Pass/Fail -> picking the answer auto-submits (no explicit Submit click).
    renderFocused([passFailSchema()], onSetStatus, { eventCallback });

    fireEvent.click(screen.getByText('Pass'));
    await waitFor(() =>
      expect(eventCallback).toHaveBeenCalledWith(
        expect.objectContaining({ componentId: FEEDBACK_SUBMITTED_COMPONENT_ID }),
      ),
    );
  });

  it('does not log the feedback-submitted event when the assessment write fails', async () => {
    mockCreateAssessment.mockImplementation(() => Promise.reject(new Error('boom')));
    const eventCallback = jest.fn();
    const onSetStatus = jest.fn((_status: string) => Promise.resolve());
    renderFocused([passFailSchema(), passFailSchema('s2', 'Also good?')], onSetStatus, { eventCallback });

    fireEvent.click(screen.getAllByText('Pass')[0]);
    fireEvent.click(screen.getByText('Submit'));
    // The error surfaces as a toast; the event must not fire (it sits after the writes succeed).
    await waitFor(() => expect(errorToastSpy).toHaveBeenCalledTimes(1));
    expect(errorToastSpy.mock.calls[0][0]).toMatch(/could not save your review/i);
    expect(eventCallback).not.toHaveBeenCalledWith(
      expect.objectContaining({ componentId: FEEDBACK_SUBMITTED_COMPONENT_ID }),
    );
  });

  it('enables Submit on load when a prior answer prefills a question', () => {
    // A reopened trace whose answer comes from prefill (no edit) must still count
    // toward answeredCount, exercising the `prefilled` branch of the memo.
    mockPriorAnswersResult = {
      priorAnswers: [{ name: 'Looks good?', kind: 'feedback', value: true, valid: true }],
      isLoading: false,
      isFetching: false,
    };
    const onSetStatus = jest.fn((_status: string) => Promise.resolve());
    renderFocused([passFailSchema(), passFailSchema('s2', 'Also good?')], onSetStatus);

    expect(screen.getByText('Submit').closest('button')).not.toBeDisabled();
  });
});

describe('FocusedReview view-only when not assigned', () => {
  beforeEach(() => {
    mockCreateAssessment.mockReset();
    mockCreateAssessment.mockImplementation(() => Promise.resolve());
  });

  it('shows a not-assigned notice and disables submitting when canReview is false', () => {
    const onSetStatus = jest.fn((_status: string) => Promise.resolve());
    // Two questions so the Submit button renders (not the auto-submit case).
    renderFocused([passFailSchema(), passFailSchema('s2', 'Also good?')], onSetStatus, { canReview: false });

    expect(screen.getByText(/not assigned to this queue/i)).toBeInTheDocument();
    expect(screen.getByText('Submit').closest('button')).toBeDisabled();
    fireEvent.click(screen.getAllByText('Pass')[0]);
    expect(mockCreateAssessment).not.toHaveBeenCalled();
    expect(onSetStatus).not.toHaveBeenCalled();
  });
});

describe('FocusedReview waits for prior answers to settle before submitting', () => {
  beforeEach(() => {
    mockCreateAssessment.mockReset();
    mockCreateAssessment.mockImplementation(() => Promise.resolve());
  });
  afterEach(() => {
    mockPriorAnswersResult = { priorAnswers: [], isLoading: false, isFetching: false };
  });

  it('disables the Submit button while the prior-answers query is refetching', () => {
    // Supersede ids come from this query; submitting against a stale snapshot
    // could leave two live assessments for one question.
    mockPriorAnswersResult = { priorAnswers: [], isLoading: false, isFetching: true };
    const onSetStatus = jest.fn((_status: string) => Promise.resolve());
    renderFocused([passFailSchema(), passFailSchema('s2', 'Also good?')], onSetStatus);

    expect(screen.getByText('Submit').closest('button')).toBeDisabled();
  });

  it('does not auto-submit while the prior-answers query is refetching', () => {
    mockPriorAnswersResult = { priorAnswers: [], isLoading: false, isFetching: true };
    const onSetStatus = jest.fn((_status: string) => Promise.resolve());
    // Single Pass/Fail -> auto-submit on pick; the fetch guard must suppress it.
    renderFocused([passFailSchema()], onSetStatus);

    fireEvent.click(screen.getByText('Pass'));
    expect(mockCreateAssessment).not.toHaveBeenCalled();
    expect(onSetStatus).not.toHaveBeenCalled();
  });
});

describe('FocusedReview trace content rendering', () => {
  const onSetStatus = jest.fn((_status: string) => Promise.resolve());

  afterEach(() => {
    mockTraceData = [];
  });

  it('renders markdown for plain-text response content', () => {
    mockTraceData = [{ info: { trace_id: 'tr-1', request_preview: null, response_preview: 'Hello **world**' } }];
    renderFocused([passFailSchema()], onSetStatus);
    expect(screen.getByText('world')).toBeInTheDocument();
  });

  it('renders JSON content as a preformatted code block, not markdown', () => {
    const json = JSON.stringify({ key: '# not a heading', list: [1, 2] });
    mockTraceData = [{ info: { trace_id: 'tr-1', request_preview: null, response_preview: json } }];
    renderFocused([passFailSchema()], onSetStatus);

    // JSON keys/values with markdown-like characters must NOT be parsed as
    // headings or bold — they should appear as literal text in a <pre>.
    expect(screen.queryByRole('heading')).not.toBeInTheDocument();
    expect(screen.getByText(/# not a heading/)).toBeInTheDocument();
  });

  it('falls back to truncated plain text for content exceeding the size limit', () => {
    const huge = 'x'.repeat(1_100_000);
    mockTraceData = [{ info: { trace_id: 'tr-1', request_preview: null, response_preview: huge } }];
    renderFocused([passFailSchema()], onSetStatus);

    // The rendered text should be capped at 10 000 chars (the slice limit).
    const preElement = screen.getByText((_, el) => el?.tagName === 'PRE' && (el.textContent?.length ?? 0) <= 10_001);
    expect(preElement).toBeInTheDocument();
  });
});

describe('FocusedReview edit-in-place on a completed trace', () => {
  let toastSpy: jest.SpiedFunction<typeof Utils.displayGlobalInfoNotification>;
  let errorToastSpy: jest.SpiedFunction<typeof Utils.displayGlobalErrorNotification>;
  beforeEach(() => {
    toastSpy = jest.spyOn(Utils, 'displayGlobalInfoNotification').mockImplementation(() => {});
    errorToastSpy = jest.spyOn(Utils, 'displayGlobalErrorNotification').mockImplementation(() => {});
    mockCreateAssessment.mockReset();
    mockCreateAssessment.mockImplementation(() => Promise.resolve());
    // The completed trace prefills its prior answer (with its assessment id, so a
    // re-save supersedes it rather than duplicating), so the form is pre-populated.
    mockPriorAnswersResult = {
      priorAnswers: [{ name: 'Looks good?', kind: 'feedback', value: true, valid: true, assessmentId: 'a-prior' }],
      isLoading: false,
      isFetching: false,
    };
  });
  afterEach(() => {
    toastSpy.mockRestore();
    errorToastSpy.mockRestore();
    mockPriorAnswersResult = { priorAnswers: [], isLoading: false, isFetching: false };
  });

  it('keeps a completed trace editable and re-saves (superseding the prior) without changing status or navigating', async () => {
    const onSetStatus = jest.fn((_status: string) => Promise.resolve());
    const onSelect = jest.fn();
    const onBack = jest.fn();
    // Two questions so the explicit primary button renders (not the auto-submit case).
    renderFocused([passFailSchema(), passFailSchema('s2', 'Also good?')], onSetStatus, {
      item: completeItem,
      onSelect,
      onBack,
    });

    // The primary action re-saves edits rather than completing afresh, and the
    // inputs stay editable (not disabled like a declined trace). With no edit yet
    // it's a no-op, so the button is disabled until the reviewer actually changes
    // something — a passive prefill must not re-supersede identical assessments.
    expect(screen.queryByText('Submit')).not.toBeInTheDocument();
    expect(screen.getByText('Save changes').closest('button')).toBeDisabled();

    // Edit the second question (the editable inputs are what "stays editable" means).
    fireEvent.click(screen.getAllByText('Pass')[1]);
    expect(screen.getByText('Save changes').closest('button')).not.toBeDisabled();
    fireEvent.click(screen.getByText('Save changes'));

    await waitFor(() => expect(mockCreateAssessment).toHaveBeenCalled());
    // The prior answer is superseded via `overrides` (not duplicated), with the
    // right value/source — the core edit-in-place contract.
    expect(mockCreateAssessment).toHaveBeenCalledWith(
      expect.objectContaining({
        traceId: 'tr-1',
        name: 'Looks good?',
        value: true,
        sourceId: 'tester',
        overrides: 'a-prior',
      }),
    );
    // Re-saving rewrites the answers but must NOT flip the status or move the
    // reviewer off the trace — it stays COMPLETE / off the to-do list.
    expect(onSetStatus).not.toHaveBeenCalled();
    expect(onSelect).not.toHaveBeenCalled();
    expect(onBack).not.toHaveBeenCalled();
    // The save is confirmed by a global toast (not an inline alert that would
    // reflow the action buttons).
    await waitFor(() => expect(toastSpy).toHaveBeenCalledWith('Changes saved'));
  });

  it('shows the save error and suppresses the saved confirmation when an in-place re-save fails', async () => {
    mockCreateAssessment.mockImplementation(() => Promise.reject(new Error('boom')));
    const onSetStatus = jest.fn((_status: string) => Promise.resolve());
    renderFocused([passFailSchema(), passFailSchema('s2', 'Also good?')], onSetStatus, { item: completeItem });

    fireEvent.click(screen.getAllByText('Pass')[1]);
    fireEvent.click(screen.getByText('Save changes'));

    await waitFor(() => expect(errorToastSpy).toHaveBeenCalledTimes(1));
    expect(errorToastSpy.mock.calls[0][0]).toMatch(/could not save your review/i);
    expect(toastSpy).not.toHaveBeenCalledWith('Changes saved');
    expect(onSetStatus).not.toHaveBeenCalled();
  });

  it('still offers Move to Todo as the explicit way to send a completed trace back to the to-do list', async () => {
    const onSetStatus = jest.fn((_status: string) => Promise.resolve());
    renderFocused([passFailSchema(), passFailSchema('s2', 'Also good?')], onSetStatus, { item: completeItem });

    fireEvent.click(screen.getByText('Move to Todo'));
    await waitFor(() => expect(onSetStatus).toHaveBeenCalledWith('PENDING'));
  });

  it('locks a declined trace and offers only Move to Todo (no save/submit)', () => {
    const onSetStatus = jest.fn((_status: string) => Promise.resolve());
    renderFocused([passFailSchema(), passFailSchema('s2', 'Also good?')], onSetStatus, { item: declinedItem });

    expect(screen.getByText('Move to Todo')).toBeInTheDocument();
    expect(screen.queryByText('Save changes')).not.toBeInTheDocument();
    expect(screen.queryByText('Submit')).not.toBeInTheDocument();
    // The lock is the inputs being disabled, not just the missing button.
    expect(screen.getAllByRole('radio', { name: 'Pass' })[0]).toBeDisabled();
  });
});

describe('FocusedReview blocks saving a cleared prior answer', () => {
  beforeEach(() => {
    mockCreateAssessment.mockReset();
    mockCreateAssessment.mockImplementation(() => Promise.resolve());
  });
  afterEach(() => {
    mockPriorAnswersResult = { priorAnswers: [], isLoading: false, isFetching: false };
  });

  const hintTestId = 'mlflow.experiment-review-queue.focused-review.cleared-answer-hint';
  const saveButton = () => screen.getByText('Save changes').closest('button');

  it('disables Save changes and explains when a cleared numeric answer would drop a prior', async () => {
    // A completed trace whose two questions both have this reviewer's saved answers.
    mockPriorAnswersResult = {
      priorAnswers: [
        { name: 'Score', kind: 'feedback', value: 5, valid: true, assessmentId: 'a1' },
        { name: 'Looks good?', kind: 'feedback', value: true, valid: true, assessmentId: 'a2' },
      ],
      isLoading: false,
      isFetching: false,
    };
    renderFocused(
      [numericSchema('s1', 'Score'), passFailSchema('s2', 'Looks good?')],
      jest.fn((_status: string) => Promise.resolve()),
      { item: completeItem },
    );

    // No edits yet: nothing to save, and no warning.
    expect(saveButton()).toBeDisabled();
    expect(screen.queryByTestId(hintTestId)).not.toBeInTheDocument();

    // Clear the numeric answer. Saving here would silently drop it and leave the
    // prior 5 live, so the button stays disabled with an explanation instead.
    fireEvent.change(screen.getByRole('spinbutton'), { target: { value: '' } });
    expect(saveButton()).toBeDisabled();
    expect(screen.getByTestId(hintTestId)).toBeInTheDocument();

    // Entering a new value clears the block and the save goes through.
    fireEvent.change(screen.getByRole('spinbutton'), { target: { value: '7' } });
    expect(saveButton()).not.toBeDisabled();
    expect(screen.queryByTestId(hintTestId)).not.toBeInTheDocument();
    fireEvent.click(screen.getByText('Save changes'));
    // The re-entered value is what actually gets written, not a stale/empty one.
    await waitFor(() =>
      expect(mockCreateAssessment).toHaveBeenCalledWith(
        expect.objectContaining({ name: 'Score', value: 7, assessmentKind: 'feedback' }),
      ),
    );
  });

  it('blocks the save when a previously-selected multi-select answer is cleared', () => {
    mockPriorAnswersResult = {
      priorAnswers: [
        { name: 'Tags', kind: 'feedback', value: ['low'], valid: true, assessmentId: 'a1' },
        { name: 'Looks good?', kind: 'feedback', value: true, valid: true, assessmentId: 'a2' },
      ],
      isLoading: false,
      isFetching: false,
    };
    renderFocused(
      [multiSelectSchema('s1', 'Tags', ['low', 'high']), passFailSchema('s2', 'Looks good?')],
      jest.fn((_status: string) => Promise.resolve()),
      { item: completeItem },
    );

    expect(saveButton()).toBeDisabled();
    // Deselect the only chosen tag, clearing the answer to an empty list.
    fireEvent.click(screen.getByRole('combobox'));
    fireEvent.click(within(screen.getByRole('listbox')).getByText('low'));

    expect(saveButton()).toBeDisabled();
    expect(screen.getByTestId(hintTestId)).toBeInTheDocument();
  });
});

describe('FocusedReview with review queue managed parity on', () => {
  const onSetStatus = jest.fn((_status: string) => Promise.resolve());
  const submitButton = () => screen.getByText('Submit').closest('button');
  const scoreSchema = questionSchema('Score', { numeric: { min_value: 1, max_value: 5 } });

  beforeEach(() => {
    jest.mocked(shouldEnableReviewQueueManagedParity).mockReturnValue(true);
    mockCreateAssessment.mockReset();
    mockCreateAssessment.mockImplementation(() => Promise.resolve());
  });
  afterEach(() => {
    jest.mocked(shouldEnableReviewQueueManagedParity).mockReturnValue(false);
    mockPriorAnswersResult = { priorAnswers: [], isLoading: false, isFetching: false };
  });

  it('blocks Submit while a numeric answer is out of range, then submits the fixed answer', async () => {
    renderFocused([scoreSchema], onSetStatus);

    fireEvent.change(screen.getByRole('spinbutton'), { target: { value: '7' } });
    expect(screen.getByText('Must be at most 5.')).toBeInTheDocument();
    expect(submitButton()).toBeDisabled();

    fireEvent.change(screen.getByRole('spinbutton'), { target: { value: '0' } });
    expect(screen.getByText('Must be at least 1.')).toBeInTheDocument();
    expect(submitButton()).toBeDisabled();

    fireEvent.change(screen.getByRole('spinbutton'), { target: { value: '3' } });
    expect(screen.queryByText(/^Must be at/)).not.toBeInTheDocument();
    fireEvent.click(screen.getByText('Submit'));
    await waitFor(() => expect(onSetStatus).toHaveBeenCalledWith('COMPLETE'));
    expect(mockCreateAssessment).toHaveBeenCalledTimes(1);
    expect(mockCreateAssessment).toHaveBeenCalledWith(expect.objectContaining({ name: 'Score', value: 3 }));
  });

  it('flags a text answer longer than max_length and keeps Submit disabled', () => {
    mockPriorAnswersResult = {
      priorAnswers: [{ name: 'Summary', kind: 'feedback', value: 'x'.repeat(11), valid: true }],
      isLoading: false,
      isFetching: false,
    };
    renderFocused([questionSchema('Summary', { text: { max_length: 10 } })], onSetStatus);

    expect(screen.getByText('Must be at most 10 characters.')).toBeInTheDocument();
    expect(submitButton()).toBeDisabled();
  });

  it('hides validation errors on a declined trace, whose answers cannot be edited', () => {
    mockPriorAnswersResult = {
      priorAnswers: [{ name: 'Score', kind: 'feedback', value: 7, valid: true }],
      isLoading: false,
      isFetching: false,
    };
    renderFocused([scoreSchema], onSetStatus, { item: declinedItem });

    expect(screen.getByRole('spinbutton')).toBeDisabled();
    expect(screen.queryByText('Must be at most 5.')).not.toBeInTheDocument();
  });

  it('hides validation errors when the reviewer cannot review the trace', () => {
    mockPriorAnswersResult = {
      priorAnswers: [{ name: 'Score', kind: 'feedback', value: 7, valid: true }],
      isLoading: false,
      isFetching: false,
    };
    renderFocused([scoreSchema], onSetStatus, { canReview: false });

    expect(screen.queryByText('Must be at most 5.')).not.toBeInTheDocument();
    expect(submitButton()).toBeDisabled();
  });

  it('blocks Save changes on a completed trace while a prior answer is out of range', () => {
    mockPriorAnswersResult = {
      priorAnswers: [{ name: 'Score', kind: 'feedback', value: 7, valid: true, assessmentId: 'a-prior' }],
      isLoading: false,
      isFetching: false,
    };
    renderFocused([scoreSchema, passFailSchema('s2', 'Also good?')], onSetStatus, { item: completeItem });
    const saveButton = () => screen.getByText('Save changes').closest('button');

    fireEvent.click(screen.getByText('Pass'));
    expect(screen.getByText('Must be at most 5.')).toBeInTheDocument();
    expect(saveButton()).toBeDisabled();

    fireEvent.change(screen.getByRole('spinbutton'), { target: { value: '3' } });
    expect(screen.queryByText('Must be at most 5.')).not.toBeInTheDocument();
    expect(saveButton()).not.toBeDisabled();
  });

  it('keeps a single Pass/Fail with a non-boolean prior answer from submitting until the reviewer picks', async () => {
    mockPriorAnswersResult = {
      priorAnswers: [{ name: 'Looks good?', kind: 'feedback', value: 'yes', valid: true }],
      isLoading: false,
      isFetching: false,
    };
    renderFocused([passFailSchema()], onSetStatus);

    expect(screen.getByText('Enter a valid answer.')).toBeInTheDocument();
    expect(submitButton()).toBeDisabled();
    expect(mockCreateAssessment).not.toHaveBeenCalled();

    fireEvent.click(screen.getByText('Fail'));
    await waitFor(() => expect(onSetStatus).toHaveBeenCalledWith('COMPLETE'));
    expect(mockCreateAssessment).toHaveBeenCalledWith(expect.objectContaining({ name: 'Looks good?', value: false }));
  });

  it('flags a numeric answer that overflows to Infinity', () => {
    renderFocused([numericSchema('s1', 'Count')], onSetStatus);

    // jsdom sanitizes a number input's value to '' when it overflows, but browsers keep '1e400'.
    const spinbutton = screen.getByRole('spinbutton');
    Object.defineProperty(spinbutton, 'value', { configurable: true, get: () => '1e400', set: () => {} });
    fireEvent.change(spinbutton);
    expect(screen.getByText('Enter a valid answer.')).toBeInTheDocument();
    expect(submitButton()).toBeDisabled();
  });

  it('flags a categorical answer that is not a listed option and keeps Submit disabled', () => {
    mockPriorAnswersResult = {
      priorAnswers: [{ name: 'Tone', kind: 'feedback', value: 'medium', valid: true }],
      isLoading: false,
      isFetching: false,
    };
    renderFocused([questionSchema('Tone', { categorical: { options: ['low', 'high'] } })], onSetStatus);

    expect(screen.getByText('Select a valid option.')).toBeInTheDocument();
    expect(submitButton()).toBeDisabled();
  });

  it('drops a removed multi-select option once the reviewer edits the answer, then submits', async () => {
    mockPriorAnswersResult = {
      priorAnswers: [{ name: 'Tags', kind: 'feedback', value: ['medium'], valid: true }],
      isLoading: false,
      isFetching: false,
    };
    renderFocused([multiSelectSchema('s1', 'Tags', ['low', 'high'])], onSetStatus);

    expect(screen.getByText('Select a valid option.')).toBeInTheDocument();
    expect(submitButton()).toBeDisabled();

    fireEvent.click(screen.getByRole('combobox'));
    fireEvent.click(within(screen.getByRole('listbox')).getByText('low'));

    expect(screen.queryByText('Select a valid option.')).not.toBeInTheDocument();
    expect(submitButton()).not.toBeDisabled();
    fireEvent.click(screen.getByText('Submit'));
    await waitFor(() => expect(onSetStatus).toHaveBeenCalledWith('COMPLETE'));
    expect(mockCreateAssessment).toHaveBeenCalledWith(expect.objectContaining({ name: 'Tags', value: ['low'] }));
  });

  it('replaces Exit review with a Close review button that leaves the review', () => {
    const onBack = jest.fn();
    renderFocused([passFailSchema()], onSetStatus, { onBack });

    expect(screen.queryByRole('button', { name: 'Exit review' })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Close review' }));
    expect(onBack).toHaveBeenCalledTimes(1);
  });

  it('shows the empty state when the queue has no questions', () => {
    renderFocused([], onSetStatus);
    expect(screen.getByText('No questions configured for this queue.')).toBeInTheDocument();
  });
});

describe('FocusedReview with review queue managed parity off', () => {
  it('neither validates answers nor shows Close review', () => {
    renderFocused(
      [questionSchema('Score', { numeric: { min_value: 1, max_value: 5 } })],
      jest.fn((_status: string) => Promise.resolve()),
    );

    fireEvent.change(screen.getByRole('spinbutton'), { target: { value: '7' } });
    expect(screen.queryByText('Must be at most 5.')).not.toBeInTheDocument();
    expect(screen.getByText('Submit').closest('button')).not.toBeDisabled();
    expect(screen.getByRole('button', { name: 'Exit review' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Close review' })).not.toBeInTheDocument();
  });
});
