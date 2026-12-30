import { expect, jest, test } from '@jest/globals';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';
import { QueryClient, QueryClientProvider } from '@databricks/web-shared/query-client';

import { MemoryRouter } from '../../../common/utils/RoutingUtils';
import ScorerCardContainer from './ScorerCardContainer';
import { listRegisteredScorerVersions } from './api';
import { LLM_TEMPLATE } from './types';

jest.mock('./api', () => ({ listRegisteredScorerVersions: jest.fn() }));
jest.mock('./ScorerModalRenderer', () => ({ __esModule: true, default: () => null }));

test('browses an older version read-only and returns to the editable current judge', async () => {
  const latestInstructions = 'Check relevance, accuracy, and tone.';
  const priorInstructions = 'Check relevance and accuracy.';
  jest.mocked(listRegisteredScorerVersions).mockResolvedValue({
    scorers: [
      {
        experiment_id: 1,
        scorer_name: 'quality',
        scorer_id: 'judge-1',
        scorer_version: 3,
        creation_time: 1,
        serialized_scorer: JSON.stringify({
          instructions_judge_pydantic_data: { instructions: priorInstructions },
        }),
      },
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
  const queryClient = new QueryClient();
  const card = (version: number, instructions: string) => (
    <MemoryRouter>
      <IntlProvider locale="en">
        <DesignSystemProvider>
          <QueryClientProvider client={queryClient}>
            <ScorerCardContainer
              scorer={{
                name: 'quality',
                type: 'llm',
                version,
                llmTemplate: LLM_TEMPLATE.CUSTOM,
                instructions,
                is_instructions_judge: true,
              }}
              experimentId="1"
            />
          </QueryClientProvider>
        </DesignSystemProvider>
      </IntlProvider>
    </MemoryRouter>
  );
  const { rerender } = render(card(3, priorInstructions));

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

  expect(await screen.findByDisplayValue(priorInstructions)).toBeInTheDocument();

  rerender(card(4, latestInstructions));
  await user.click(await screen.findByRole('combobox', { name: 'Judge version' }));
  expect(await screen.findByRole('option', { name: 'Version 3' })).toBeInTheDocument();
  await user.keyboard('{Escape}');
  expect(screen.getByDisplayValue(latestInstructions)).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Edit' })).toBeInTheDocument();
  expect(screen.queryByText('Read-only')).not.toBeInTheDocument();
});
