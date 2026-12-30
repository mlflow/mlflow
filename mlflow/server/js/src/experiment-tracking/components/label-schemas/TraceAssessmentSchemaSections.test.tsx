import { DesignSystemProvider } from '@databricks/design-system';
import { QueryClient, QueryClientProvider } from '@databricks/web-shared/query-client';
import { describe, expect, it, jest } from '@jest/globals';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { rest } from 'msw';
import { IntlProvider } from 'react-intl';

import { setupServer } from '../../../common/utils/setup-msw';
import { TraceAssessmentSchemaSections, useTraceAssessmentSchemas } from './TraceAssessmentSchemaSections';
import type { LabelSchema } from './types';

const feedback: LabelSchema = {
  experiment_id: '1',
  schema_id: 'accurate',
  name: 'Accurate answer',
  type: 'FEEDBACK',
  instruction: 'Check the answer against the order details.',
  input: { text: {} },
};
const expectation: LabelSchema = {
  ...feedback,
  schema_id: 'tracking',
  name: 'Expected tracking link',
  type: 'EXPECTATION',
  instruction: 'Link to the shipment details.',
};

const Harness = () => (
  <TraceAssessmentSchemaSections state={useTraceAssessmentSchemas('1')} answers={new Map()} traceId="trace-1" />
);

describe('TraceAssessmentSchemaSections', () => {
  const server = setupServer();

  function renderQuestions(permission: 'EDIT' | 'MANAGE' | 'READ' | 'DENY') {
    const tags = new Map([['mlflow.traceAssessmentSchema.tracking', 'true']]);
    const write = jest.fn();
    server.use(
      rest.get('*/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => res(ctx.json({ workspaces_enabled: false }))),
      rest.get('*/ajax-api/2.0/mlflow/users/current', (_req, res, ctx) =>
        res(ctx.json({ user: { username: 'reviewer', is_admin: false } })),
      ),
      rest.get('*/ajax-api/3.0/mlflow/users/permissions/get', (_req, res, ctx) => res(ctx.json({ permission }))),
      rest.get('*/ajax-api/3.0/mlflow/label-schemas/list', (req, res, ctx) =>
        res(
          ctx.json(
            req.url.searchParams.get('page_token') === 'second-page'
              ? { label_schemas: [feedback] }
              : { label_schemas: [expectation], next_page_token: 'second-page' },
          ),
        ),
      ),
      rest.get('*/ajax-api/2.0/mlflow/experiments/get', (req, res, ctx) =>
        res(ctx.json({ experiment: { tags: Array.from(tags, ([key, value]) => ({ key, value })) } })),
      ),
      rest.post('*/ajax-api/2.0/mlflow/experiments/set-experiment-tag', async (req, res, ctx) => {
        const tag = await req.json();
        write(tag);
        tags.set(tag.key, tag.value);
        return res(ctx.json({}));
      }),
      rest.post('*/ajax-api/2.0/mlflow/experiments/delete-experiment-tag', async (req, res, ctx) => {
        const tag = await req.json();
        write(tag);
        tags.delete(tag.key);
        return res(ctx.json({}));
      }),
    );

    const client = new QueryClient();
    render(
      <IntlProvider locale="en">
        <DesignSystemProvider>
          <QueryClientProvider client={client}>
            <Harness />
          </QueryClientProvider>
        </DesignSystemProvider>
      </IntlProvider>,
    );
    return { write, client };
  }

  it('shows configured questions and makes questions from later pages selectable and removable', async () => {
    const { write } = renderQuestions('EDIT');
    const user = userEvent.setup();
    const expectations = await screen.findByRole('region', { name: 'Expectation questions' });
    expect(within(expectations).getByText('Link to the shipment details.')).toBeVisible();

    const feedbackRegion = await screen.findByRole('region', { name: 'Feedback questions' });
    await user.click(within(feedbackRegion).getByRole('combobox'));
    const option = await screen.findByRole('option', { name: 'Accurate answer' });
    expect(screen.queryByRole('button', { name: 'Create question' })).not.toBeInTheDocument();
    await user.click(option);
    expect(await within(feedbackRegion).findByText('Check the answer against the order details.')).toBeVisible();
    expect(within(feedbackRegion).getByRole('combobox', { name: /1 options selected: Accurate answer/ })).toBeVisible();
    expect(write).toHaveBeenNthCalledWith(1, {
      experiment_id: '1',
      key: 'mlflow.traceAssessmentSchema.accurate',
      value: 'true',
    });

    await user.click(screen.getByRole('option', { name: 'Accurate answer' }));
    await waitFor(() =>
      expect(within(feedbackRegion).queryByText('Check the answer against the order details.')).not.toBeInTheDocument(),
    );
    expect(write).toHaveBeenNthCalledWith(2, { experiment_id: '1', key: 'mlflow.traceAssessmentSchema.accurate' });
    expect(within(expectations).getByText('Link to the shipment details.')).toBeVisible();
  });

  it.each([
    ['Enter', '{Enter}'],
    ['Space', ' '],
  ])('reaches Create question with Tab and Shift+Tab and opens it with %s', async (_key, activation) => {
    renderQuestions('MANAGE');
    const user = userEvent.setup();
    const expectations = await screen.findByRole('region', { name: 'Expectation questions' });
    await user.click(within(expectations).getByRole('combobox'));
    const picker = within(await screen.findByRole('listbox', { name: 'Expectation questions options' }));
    const search = picker.getByRole('searchbox');
    const option = picker.getByRole('option', { name: 'Expected tracking link' });
    const create = picker.getByRole('button', { name: 'Create question' });

    expect(search).toHaveFocus();
    await user.tab();
    expect(create).toHaveFocus();
    await user.tab();
    expect(option).toHaveFocus();
    await user.tab({ shift: true });
    expect(create).toHaveFocus();

    await user.keyboard(activation);
    expect(await screen.findByRole('dialog', { name: 'Add question' })).toBeVisible();
  });

  it.each(['READ', 'DENY'] as const)('shows selected questions without pickers for %s', async (permission) => {
    const { write, client } = renderQuestions(permission);
    const expectations = await screen.findByRole('region', { name: 'Expectation questions' });
    expect(within(expectations).getByText('Expected tracking link')).toBeVisible();
    expect(screen.queryByRole('region', { name: 'Feedback questions' })).not.toBeInTheDocument();
    await waitFor(() =>
      expect(client.getQueryData(['experiment-edit-permission', 'reviewer', null, '1'])).toEqual({ permission }),
    );
    expect(screen.queryByRole('combobox')).not.toBeInTheDocument();
    expect(write).not.toHaveBeenCalled();
  });
});
