import { expect, jest, test } from '@jest/globals';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';
import { QueryClient, QueryClientProvider } from '@databricks/web-shared/query-client';

import ScorerCardContainer from './ScorerCardContainer';
import { listRegisteredScorerVersions } from './api';
import { LLM_TEMPLATE } from './types';

jest.mock('./api', () => ({ listRegisteredScorerVersions: jest.fn() }));
jest.mock('./ScorerModalRenderer', () => ({ __esModule: true, default: () => null }));

test('browses an older version read-only and returns to the editable current judge', async () => {
  jest.mocked(listRegisteredScorerVersions).mockResolvedValueOnce({
    scorers: [
      {
        experiment_id: 1,
        scorer_name: 'quality',
        scorer_id: 'judge-1',
        scorer_version: 2,
        creation_time: 0,
        serialized_scorer: JSON.stringify({
          instructions_judge_pydantic_data: { instructions: 'Check relevance.' },
        }),
      },
    ],
  });
  render(
    <IntlProvider locale="en">
      <DesignSystemProvider>
        <QueryClientProvider client={new QueryClient()}>
          <ScorerCardContainer
            scorer={{
              name: 'quality',
              type: 'llm',
              version: 3,
              llmTemplate: LLM_TEMPLATE.CUSTOM,
              instructions: 'Check relevance and accuracy.',
              is_instructions_judge: true,
            }}
            experimentId="1"
          />
        </QueryClientProvider>
      </DesignSystemProvider>
    </IntlProvider>,
  );

  expect(listRegisteredScorerVersions).not.toHaveBeenCalled();
  const user = userEvent.setup();
  await user.click(screen.getByRole('heading', { name: 'quality' }));
  await user.click(await screen.findByRole('combobox', { name: 'Judge version' }));
  await user.click(screen.getByRole('option', { name: 'Version 2' }));

  expect(listRegisteredScorerVersions).toHaveBeenCalledWith('1', 'quality');
  expect(await screen.findByDisplayValue('Check relevance.')).toBeInTheDocument();
  expect(screen.getByText('Read-only')).toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Edit' })).not.toBeInTheDocument();

  await user.click(screen.getByRole('combobox', { name: 'Judge version' }));
  await user.click(screen.getByRole('option', { name: 'Version 3 (current)' }));

  expect(await screen.findByDisplayValue('Check relevance and accuracy.')).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Edit' })).toBeInTheDocument();
  expect(screen.queryByText('Read-only')).not.toBeInTheDocument();
});
