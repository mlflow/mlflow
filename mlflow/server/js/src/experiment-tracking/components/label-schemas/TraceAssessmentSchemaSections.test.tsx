import { DesignSystemProvider } from '@databricks/design-system';
import { QueryClient, QueryClientProvider } from '@databricks/web-shared/query-client';
import { describe, expect, it, jest } from '@jest/globals';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { rest } from 'msw';
import { IntlProvider } from 'react-intl';

import { setupServer } from '../../../common/utils/setup-msw';
import { TraceAssessmentSchemaSections } from './TraceAssessmentSchemaSections';
import type { LabelSchema } from './types';

const feedback: LabelSchema = {
  experiment_id: '1',
  schema_id: 'accurate',
  name: 'Accurate answer',
  type: 'FEEDBACK',
  input: { text: {} },
};
const expectation: LabelSchema = {
  ...feedback,
  schema_id: 'tracking',
  name: 'Expected tracking link',
  type: 'EXPECTATION',
  instruction: 'Link to the shipment details.',
};

describe('TraceAssessmentSchemaSections', () => {
  const server = setupServer();

  it('shows configured questions, and makes questions from later pages selectable and removable', async () => {
    const tags = new Map([['mlflow.traceAssessmentSchema.tracking', 'true']]);
    const write = jest.fn();
    server.use(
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
            <TraceAssessmentSchemaSections experimentId="1" />
          </QueryClientProvider>
        </DesignSystemProvider>
      </IntlProvider>,
    );
    const user = userEvent.setup();
    const expectations = await screen.findByRole('region', { name: 'Expectation questions' });
    expect(within(expectations).getByText('Expected tracking link')).toBeVisible();
    expect(within(expectations).getByText('Link to the shipment details.')).toBeVisible();

    const feedbackRegion = screen.getByRole('region', { name: 'Feedback questions' });
    await user.click(within(feedbackRegion).getByRole('combobox'));
    const option = await screen.findByText('Accurate answer');
    await user.click(option);
    expect(await within(feedbackRegion).findByText('Accurate answer')).toBeVisible();
    expect(write).toHaveBeenNthCalledWith(1, {
      experiment_id: '1',
      key: 'mlflow.traceAssessmentSchema.accurate',
      value: 'true',
    });

    await user.click(screen.getByRole('option', { name: 'Accurate answer' }));
    await waitFor(() => expect(within(feedbackRegion).queryByText('Accurate answer')).not.toBeInTheDocument());
    expect(write).toHaveBeenNthCalledWith(2, { experiment_id: '1', key: 'mlflow.traceAssessmentSchema.accurate' });
    expect(within(expectations).getByText('Expected tracking link')).toBeVisible();
  });
});
