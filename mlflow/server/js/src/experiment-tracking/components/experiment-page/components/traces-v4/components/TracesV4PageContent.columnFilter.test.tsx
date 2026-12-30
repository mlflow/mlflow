import { describe, expect, jest, test } from '@jest/globals';
import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { shouldEnableNewEvalRunsUi } from '@mlflow/mlflow/src/common/utils/FeatureUtils';
import { makeFeedbackAssessment, makeSessionTrace, makeTrace } from '../test-utils/mockTraces';
import { findTraceRow, renderPage, state, URL } from '../test-utils/tracesV4PageContentTestBed';

jest.mock('@mlflow/mlflow/src/common/utils/FeatureUtils', () => ({
  ...jest.requireActual<typeof import('@mlflow/mlflow/src/common/utils/FeatureUtils')>(
    '@mlflow/mlflow/src/common/utils/FeatureUtils',
  ),
  shouldEnableNewEvalRunsUi: jest.fn(),
}));

jest.mock('@mlflow/mlflow/src/experiment-tracking/hooks/useExperimentQuery', () => ({
  useGetExperimentQuery: () => ({ data: { tags: [] }, refetch: () => Promise.resolve({}) }),
}));

const filterByColumn = async (user: ReturnType<typeof userEvent.setup>, column: string) => {
  const menus = await screen.findAllByRole('button', { name: /^Column options/ });
  const menu = menus.find((button) => button.parentElement?.parentElement?.textContent === column);
  expect(menu).toBeDefined();
  await user.click(menu!);
  await user.click(await screen.findByRole('menuitem', { name: 'Filter by this column' }));
};

describe('Traces V4 column filters', () => {
  test('opens the standalone filter editor from a grouped session column and discards a cancelled draft', async () => {
    jest.mocked(shouldEnableNewEvalRunsUi).mockReturnValue(false);
    state.pages = {
      '': { traces: [makeSessionTrace('tr-000', 'support-1'), makeSessionTrace('tr-001', 'support-1')] },
    };
    const user = userEvent.setup();
    renderPage({ initialUrl: `${URL}?groupBy=session` });

    await screen.findByRole('button', { name: 'Expand session support-1' });
    const searches = state.searchCalls.length;
    await filterByColumn(user, 'Session');
    const field = await screen.findByRole('combobox', { name: 'Filter field' });
    expect(field).toHaveTextContent('Session');
    await waitFor(() => expect(field).toHaveFocus());
    await user.click(screen.getByRole('textbox', { name: 'Filter value' }));
    await user.paste('discard me');
    await user.keyboard('{Escape}');

    expect(screen.queryByRole('button', { name: 'Apply filters' })).not.toBeInTheDocument();
    expect(state.searchCalls).toHaveLength(searches);
    await filterByColumn(user, 'Session');
    expect(await screen.findByRole('textbox', { name: 'Filter value' })).toHaveValue('');
    await user.click(screen.getByRole('textbox', { name: 'Filter value' }));
    await user.paste('support-1');
    await user.click(screen.getByRole('button', { name: 'Apply filters' }));
    await waitFor(() => expect(state.searchCalls.at(-1)?.filter).toContain('support-1'));
  }, 20000);

  test('preselects a feedback key in unified search and preserves applied filters and pending edits', async () => {
    jest.mocked(shouldEnableNewEvalRunsUi).mockReturnValue(true);
    state.pages = {
      '': { traces: [makeTrace('tr-000', { assessments: [makeFeedbackAssessment('quality', 'pass')] })] },
    };
    const user = userEvent.setup();
    renderPage({ initialUrl: `${URL}?tag=env%3Dprod` });
    await findTraceRow('tr-000');
    const searches = state.searchCalls.length;

    await filterByColumn(user, 'quality');
    const editor = within(await screen.findByRole('dialog'));
    await waitFor(() => expect(editor.getAllByRole('combobox', { name: 'Filter field' }).at(-1)).toHaveFocus());
    await waitFor(() =>
      expect(editor.getAllByRole('combobox', { name: 'Filter key' }).at(-1)).toHaveTextContent('quality'),
    );
    const values = await editor.findAllByRole('combobox', { name: 'Filter value' });
    await user.click(values[1]);
    await user.click(await screen.findByRole('option', { name: 'pass' }));
    await filterByColumn(user, 'Input');
    await waitFor(() =>
      expect(editor.getAllByRole('combobox', { name: 'Filter field' }).map((field) => field.textContent)).toEqual([
        'Tag',
        'Feedback',
        'Input',
      ]),
    );
    await waitFor(() => expect(editor.getAllByRole('combobox', { name: 'Filter field' }).at(-1)).toHaveFocus());
    expect(state.searchCalls).toHaveLength(searches);
    await user.click(editor.getByRole('button', { name: 'Apply filters' }));
    await waitFor(() => expect(state.searchCalls.at(-1)?.filter).toContain("feedback.`quality` = 'pass'"));
    expect(state.searchCalls.at(-1)?.filter).toContain("tags.env = 'prod'");
  }, 20000);
});
