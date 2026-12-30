import { describe, jest, it, expect, beforeEach, afterEach } from '@jest/globals';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import React from 'react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';
import type { ModelTraceExplorerDisplayMode } from '@databricks/web-shared/model-trace-explorer';

import type { LabelSchema } from '../../components/label-schemas';
import ExperimentReviewQueuePage from './ExperimentReviewQueuePage';
import type { PersonalReviewItem } from './hooks/usePersonalReviewItems';
import type { ReviewQueue, ReviewQueueItem } from './types';

const queue: ReviewQueue = {
  queue_id: 'rq-1',
  experiment_id: 'exp-1',
  name: 'Team queue',
  queue_type: 'CUSTOM',
  schema_ids: ['schema-1'],
  creation_time_ms: 1,
  last_update_time_ms: 1,
  users: ['alice'],
};
const secondQueue: ReviewQueue = {
  ...queue,
  queue_id: 'rq-2',
  name: 'Safety review',
  schema_ids: ['schema-2'],
};
const makeItem = (itemId: string, queueId = 'rq-1'): ReviewQueueItem => ({
  queue_id: queueId,
  item_type: 'TRACE',
  item_id: itemId,
  status: 'PENDING',
  creation_time_ms: 1,
  last_update_time_ms: 1,
});

let mockReviewItems: ReviewQueueItem[];
const mockRefetchQueueItems = jest.fn<() => Promise<{ data: { items: ReviewQueueItem[] } }>>();
let mockReviewQueues: ReviewQueue[] = [queue];
let mockLabelSchemas: LabelSchema[] = [];
let mockPersonalReview: {
  sourceQueues: ReviewQueue[];
  rows: PersonalReviewItem[];
  isLoading: boolean;
  failedSourceNames: string[];
} = { sourceQueues: [], rows: [], isLoading: false, failedSourceNames: [] };
jest.mock('./hooks/useListReviewQueuesQuery', () => ({
  useListReviewQueuesQuery: () => ({ reviewQueues: mockReviewQueues, isLoading: false }),
}));
jest.mock('./hooks/useListReviewQueueItemsQuery', () => ({
  useListReviewQueueItemsQuery: () => ({
    items: mockReviewItems,
    isLoading: false,
    refetch: mockRefetchQueueItems,
  }),
}));
jest.mock('../../components/label-schemas', () => ({
  ...jest.requireActual<typeof import('../../components/label-schemas')>('../../components/label-schemas'),
  useListLabelSchemasQuery: () => ({ labelSchemas: mockLabelSchemas }),
}));
jest.mock('./hooks/usePersonalReviewItems', () => ({
  ...jest.requireActual<typeof import('./hooks/usePersonalReviewItems')>('./hooks/usePersonalReviewItems'),
  usePersonalReviewItems: () => mockPersonalReview,
}));
jest.mock('./hooks/useSetReviewQueueItemStatusMutation', () => ({
  useSetReviewQueueItemStatusMutation: () => ({ setReviewQueueItemStatusAsync: jest.fn(), isSettingStatus: false }),
}));
jest.mock('./hooks/useRemoveItemsFromReviewQueueMutation', () => ({
  useRemoveItemsFromReviewQueueMutation: () => ({ removeItemsFromReviewQueueAsync: jest.fn(), isRemovingItems: false }),
}));
jest.mock('./hooks/useDeleteReviewQueueMutation', () => ({
  useDeleteReviewQueueMutation: () => ({ deleteReviewQueueAsync: jest.fn(), isDeletingQueue: false }),
}));
jest.mock('./hooks/useUpdateReviewQueueMutation', () => ({
  useUpdateReviewQueueMutation: () => ({ updateReviewQueueAsync: jest.fn(), isUpdatingQueue: false }),
}));
jest.mock('./hooks/useGetOrCreateUserQueueMutation', () => ({
  useGetOrCreateUserQueueMutation: () => ({ getOrCreateUserQueueAsync: jest.fn(() => Promise.resolve()) }),
}));
let mockCanEdit = true;
let mockCanManage = false;
jest.mock('./hooks/useCanManageReviews', () => ({
  useCanManageReviews: () => mockCanManage,
  useCanEditReviews: () => mockCanEdit,
}));
jest.mock('../../../account/hooks', () => ({
  ...jest.requireActual<typeof import('../../../account/hooks')>('../../../account/hooks'),
  useIsAuthAvailable: () => true,
}));
jest.mock('./hooks/useReviewer', () => ({
  ...jest.requireActual<typeof import('./hooks/useReviewer')>('./hooks/useReviewer'),
  useReviewer: () => 'alice',
  useIsReviewerResolved: () => true,
}));
jest.mock('@databricks/web-shared/model-trace-explorer', () => ({
  ...jest.requireActual<typeof import('@databricks/web-shared/model-trace-explorer')>(
    '@databricks/web-shared/model-trace-explorer',
  ),
  useGetTracesById: () => ({ data: [], isLoading: false }),
}));
// The sidebar has its own tests; it is stubbed so this test only needs the page's own data.
jest.mock('./ReviewQueueSidebar', () => ({ ReviewQueueSidebar: () => null }));
// The provider's loading and read-only behavior is covered by ExperimentCustomViewProvider.test.tsx;
// the stub shows whether the page mounted it, and for which experiment.
const mockProviderMounts = jest.fn();
jest.mock('../../components/experiment-page/components/traces-v3/ExperimentCustomViewDefinitionProvider', () => ({
  ExperimentCustomViewDefinitionProvider: ({ experimentId, children }: { experimentId?: string; children: any }) => {
    // eslint-disable-next-line @typescript-eslint/no-require-imports, global-require
    const { useEffect } = require('react');
    useEffect(() => mockProviderMounts(), []);
    return (
      <div data-testid="custom-view-definitions" data-experiment-id={experimentId}>
        {children}
      </div>
    );
  },
}));
// FocusedReview's own view switching is covered by FocusedReview.customView.test.tsx; the stub exposes the
// props the page hands it so this test checks the page's wiring.
jest.mock('./ManageQuestionsModal', () => ({ ManageQuestionsModal: () => <div>manage questions modal</div> }));
jest.mock('./FocusedReview', () => ({
  FocusedReview: ({
    item,
    traceViewDisplayMode,
    onTraceViewDisplayModeChange,
    onCreateCustomView,
    onSelect,
    onBack,
    resolveNextPendingItem,
  }: {
    item: ReviewQueueItem;
    traceViewDisplayMode?: ModelTraceExplorerDisplayMode;
    onTraceViewDisplayModeChange?: (mode: ModelTraceExplorerDisplayMode) => void;
    onCreateCustomView?: () => void;
    onSelect: (itemId: string) => void;
    onBack: () => void;
    resolveNextPendingItem: (candidates: ReviewQueueItem[]) => Promise<{ nextItemKey?: string }>;
  }) => (
    <div>
      <div>{`focused ${item.item_id} in ${traceViewDisplayMode} mode`}</div>
      <button onClick={() => onTraceViewDisplayModeChange?.('custom')}>Choose saved view</button>
      <button onClick={() => onSelect('tr-2')}>Go to next item</button>
      <button onClick={onBack}>Back to list</button>
      <button
        onClick={async () => {
          const { nextItemKey } = await resolveNextPendingItem(mockReviewItems.slice(1));
          if (nextItemKey) onSelect(nextItemKey);
        }}
      >
        Check next pending item
      </button>
      {onCreateCustomView && <button onClick={onCreateCustomView}>Create custom view</button>}
    </div>
  ),
}));

const renderPage = (search = '?selectedQueueId=rq-1&selectedItemId=tr-1') =>
  render(
    <IntlProvider locale="en">
      <DesignSystemProvider>
        <MemoryRouter initialEntries={[`/experiments/exp-1/review-queues${search}`]}>
          <Routes>
            <Route path="/experiments/:experimentId/*" element={<ExperimentReviewQueuePage />} />
          </Routes>
        </MemoryRouter>
      </DesignSystemProvider>
    </IntlProvider>,
  );

describe('ExperimentReviewQueuePage', () => {
  const windowOpen = jest.spyOn(window, 'open').mockImplementation(() => null);

  beforeEach(() => {
    mockCanEdit = true;
    mockReviewQueues = [queue];
    mockReviewItems = [makeItem('tr-1'), makeItem('tr-2')];
    mockLabelSchemas = [];
    mockPersonalReview = { sourceQueues: [], rows: [], isLoading: false, failedSourceNames: [] };
    windowOpen.mockClear();
    mockProviderMounts.mockClear();
    mockRefetchQueueItems.mockReset();
  });

  afterEach(() => {
    windowOpen.mockClear();
  });

  it('skips newly reassigned or completed candidates when the queue refreshes after a review', async () => {
    mockReviewItems = ['tr-1', 'tr-2', 'tr-3', 'tr-4', 'tr-5'].map((id) => makeItem(id));
    mockRefetchQueueItems.mockResolvedValue({
      data: {
        items: [
          { ...makeItem('tr-2'), assignees: ['bob'] },
          { ...makeItem('tr-3'), status: 'COMPLETE' },
          // tr-4 was removed from the queue.
          { ...makeItem('tr-5'), assignees: ['alice'] },
        ],
      },
    });

    renderPage();
    await userEvent.click(await screen.findByRole('button', { name: 'Check next pending item' }));
    expect(await screen.findByText('focused tr-5 in default mode')).toBeInTheDocument();
  });

  it('mounts the experiment saved views and keeps the selected mode across item navigation', async () => {
    renderPage();

    expect(await screen.findByTestId('custom-view-definitions')).toHaveAttribute('data-experiment-id', 'exp-1');
    expect(screen.getByText('focused tr-1 in default mode')).toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: 'Choose saved view' }));
    expect(screen.getByText('focused tr-1 in custom mode')).toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: 'Go to next item' }));
    expect(await screen.findByText('focused tr-2 in custom mode')).toBeInTheDocument();
    // The provider (and the chosen saved view it holds) is not remounted by item navigation.
    expect(mockProviderMounts).toHaveBeenCalledTimes(1);
  });

  it.each([false, true])(
    'skips items assigned to another reviewer when starting review (deep link: %s)',
    async (deepLink) => {
      mockReviewItems = [
        { ...makeItem('tr-1'), assignees: ['bob'] },
        { ...makeItem('tr-2'), assignees: ['alice'] },
      ];
      renderPage(`?selectedQueueId=rq-1${deepLink ? '&startReview=true' : ''}`);
      if (!deepLink) {
        await userEvent.click(await screen.findByRole('button', { name: 'Start review' }));
      }
      expect(await screen.findByText('focused tr-2 in default mode')).toBeInTheDocument();
    },
  );

  it('does not load saved views for the queue list', async () => {
    renderPage('?selectedQueueId=rq-1');

    expect(await screen.findByText('Team queue')).toBeInTheDocument();
    expect(screen.queryByTestId('custom-view-definitions')).not.toBeInTheDocument();
  });

  it('starts the next focused review on Default view after going back to the list', async () => {
    renderPage();

    await userEvent.click(await screen.findByRole('button', { name: 'Choose saved view' }));
    expect(screen.getByText('focused tr-1 in custom mode')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: 'Back to list' }));
    expect(screen.queryByTestId('custom-view-definitions')).not.toBeInTheDocument();

    await userEvent.click(screen.getAllByRole('row')[1]);
    expect(await screen.findByText('focused tr-1 in default mode')).toBeInTheDocument();
  });

  it('opens custom-view creation for the trace in a new Traces tab for an experiment editor', async () => {
    renderPage('?selectedQueueId=rq-1&selectedItemId=tr-1&startReview=true&spanId=s-1&workspace=team-ws');

    await userEvent.click(await screen.findByRole('button', { name: 'Create custom view' }));

    expect(windowOpen).toHaveBeenCalledTimes(1);
    const [url, target, features] = windowOpen.mock.calls[0];
    expect(target).toBe('_blank');
    expect(features).toBe('noopener,noreferrer');
    const [path, query] = String(url).split('?');
    expect(path).toBe('#/experiments/exp-1/traces');
    const params = new URLSearchParams(query);
    expect(params.get('selectedEvaluationId')).toBe('tr-1');
    expect(params.get('createCustomView')).toBe('true');
    expect(params.get('workspace')).toBe('team-ws');
    expect(params.has('selectedQueueId')).toBe(false);
    expect(params.has('selectedItemId')).toBe(false);
    expect(params.has('startReview')).toBe(false);
    expect(params.has('spanId')).toBe(false);
  });

  it('does not offer custom-view creation to a user without experiment EDIT', async () => {
    mockCanEdit = false;
    renderPage();

    expect(await screen.findByText('focused tr-1 in default mode')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Create custom view' })).not.toBeInTheDocument();
  });

  it('keeps the personal source questions and focused item isolated', async () => {
    mockReviewQueues = [queue, secondQueue];
    mockLabelSchemas = [
      { schema_id: 'schema-1', experiment_id: 'exp-1', name: 'Quality', type: 'FEEDBACK', input: {}, created_at: 1 },
      { schema_id: 'schema-2', experiment_id: 'exp-1', name: 'Safety', type: 'FEEDBACK', input: {}, created_at: 1 },
    ];
    mockPersonalReview = {
      sourceQueues: [queue, secondQueue],
      rows: [
        { key: 'rq-1/tr-1', item: makeItem('tr-1'), queue },
        { key: 'rq-2/tr-2', item: makeItem('tr-2', 'rq-2'), queue: secondQueue },
      ],
      isLoading: false,
      failedSourceNames: [],
    };

    renderPage('?reviewView=my-reviews&reviewSource=rq-1&selectedItemId=rq-2%2Ftr-2');

    expect(await screen.findByText('1 question')).toBeInTheDocument();
    expect(screen.queryByText(/focused tr-2/)).not.toBeInTheDocument();
  });
});

describe('ExperimentReviewQueuePage empty state', () => {
  beforeEach(() => {
    mockReviewQueues = [];
  });

  afterEach(() => {
    mockReviewQueues = [queue];
    mockCanEdit = true;
    mockCanManage = false;
  });

  it('offers queue creation and question management to a user who can do both', async () => {
    mockCanEdit = true;
    mockCanManage = true;
    renderPage('');

    expect(await screen.findByText('Set up human review for your traces')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'New queue' })).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: 'Manage questions' }));
    expect(screen.getByText('manage questions modal')).toBeInTheDocument();
  });

  it('offers only queue creation to an editor who cannot manage questions', async () => {
    mockCanEdit = true;
    mockCanManage = false;
    renderPage('');

    expect(await screen.findByRole('button', { name: 'New queue' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Manage questions' })).not.toBeInTheDocument();
  });

  it('shows the onboarding text without actions to a view-only user', async () => {
    mockCanEdit = false;
    mockCanManage = false;
    renderPage('');

    expect(await screen.findByText('Set up human review for your traces')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'New queue' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Manage questions' })).not.toBeInTheDocument();
  });
});
