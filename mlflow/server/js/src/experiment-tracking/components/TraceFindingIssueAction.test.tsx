import { afterEach, expect, test } from '@jest/globals';
import { act } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { rest } from 'msw';

import { QueryClient, QueryClientProvider } from '../../common/utils/reactQueryHooks';
import { MemoryRouter } from '../../common/utils/RoutingUtils';
import { setupServer } from '../../common/utils/setup-msw';
import { renderWithDesignSystem, screen } from '../../common/utils/TestUtils.react18';
import type { IssueReferenceAssessment } from '../../shared/web-shared/model-trace-explorer/ModelTrace.types';
import { setActiveWorkspace } from '../../workspaces/utils/WorkspaceUtils';
import { TraceFindingIssueAction } from './TraceFindingIssueAction';

const description = 'The retriever found no matching article.';
const endpoint = '*/ajax-api/3.0/mlflow';

afterEach(() => setActiveWorkspace(null));
const server = setupServer(
  rest.get(`${endpoint}/server-info`, (_req, res, ctx) => res(ctx.json({ store_type: 'SqlStore' }))),
);

const mount = (assessments?: IssueReferenceAssessment[]) =>
  renderWithDesignSystem(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>
        <TraceFindingIssueAction
          experimentId="1"
          traceId="tr-test"
          spanId="span-test"
          description={description}
          assessments={assessments}
        />
      </MemoryRouter>
    </QueryClientProvider>,
  );

test('creates an issue only on click and retries a failed evidence write with the same IDs after remounting', async () => {
  const user = userEvent.setup();
  const issueRequests: { issue_id: string; experiment_id: string; name: string; description: string }[] = [];
  const assessmentRequests: IssueReferenceAssessment[] = [];
  server.use(
    rest.post(`${endpoint}/issues`, async (req, res, ctx) => {
      const body = await req.json();
      issueRequests.push(body);
      return issueRequests.length === 1
        ? res(ctx.json({ issue: body }))
        : res(ctx.status(400), ctx.json({ error_code: 'RESOURCE_ALREADY_EXISTS' }));
    }),
    rest.get(`${endpoint}/issues/:id`, (_req, res, ctx) => res(ctx.json({ issue: issueRequests[0] }))),
    rest.post(`${endpoint}/traces/tr-test/assessments`, async (req, res, ctx) => {
      const { assessment } = await req.json();
      assessmentRequests.push(assessment);
      return res(ctx.status(500), ctx.json({ message: 'Evidence write failed' }));
    }),
    rest.get(`${endpoint}/traces/tr-test/assessments/:id`, (_req, res, ctx) =>
      assessmentRequests.length === 1 ? res(ctx.status(404)) : res(ctx.json({ assessment: assessmentRequests[1] })),
    ),
  );

  const first = mount();
  const action = await screen.findByRole('button', { name: 'Track issue' });
  expect(issueRequests).toHaveLength(0);
  await user.click(action);
  expect(await screen.findByRole('alert')).toHaveTextContent('Could not track this issue');
  first.unmount();
  setActiveWorkspace('default');

  const retry = mount();
  await user.click(await screen.findByRole('button', { name: 'Track issue' }));
  const issueId = issueRequests[0].issue_id;
  expect(await screen.findByRole('link', { name: 'View issue' })).toHaveAttribute(
    'href',
    expect.stringContaining(`/experiments/1/issues?selectedIssueId=${issueId}`),
  );
  expect(issueRequests).toHaveLength(2);
  expect(issueRequests[1]).toEqual({ issue_id: issueId, experiment_id: '1', name: description, description });
  expect(assessmentRequests).toHaveLength(2);
  expect(assessmentRequests[1]).toEqual(assessmentRequests[0]);
  expect(assessmentRequests[1]).toMatchObject({
    assessment_name: issueId,
    trace_id: 'tr-test',
    span_id: 'span-test',
    issue: { issue_name: description },
    rationale: description,
  });

  retry.unmount();
  mount([assessmentRequests[0]]);
  expect(await screen.findByRole('link', { name: 'View issue' })).toBeVisible();
  expect(screen.queryByRole('button', { name: 'Track issue' })).not.toBeInTheDocument();
  expect(issueRequests).toHaveLength(2);
});

test('opens the original Issue from a workspace-dependent reference after enabling the default workspace', async () => {
  const originalIssueId = 'iss-00000000000000000000000000000001';
  const timestamp = '2026-12-20T00:00:00.000Z';
  mount([
    {
      assessment_id: 'a-existing',
      assessment_name: originalIssueId,
      trace_id: 'tr-test',
      span_id: 'span-test',
      source: { source_type: 'CODE', source_id: 'mlflow.trace_analysis' },
      issue: { issue_name: description },
      rationale: description,
      create_time: timestamp,
      last_update_time: timestamp,
    },
  ]);

  const link = await screen.findByRole('link', { name: 'View issue' });
  expect(link).toHaveAttribute('href', expect.stringContaining(`selectedIssueId=${originalIssueId}`));

  act(() => setActiveWorkspace('default'));

  expect(screen.getByRole('link', { name: 'View issue' })).toHaveAttribute(
    'href',
    expect.stringContaining(`selectedIssueId=${originalIssueId}`),
  );
  expect(screen.queryByRole('button', { name: 'Track issue' })).not.toBeInTheDocument();
});
