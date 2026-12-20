import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';
import { describe, expect, jest, test } from '@jest/globals';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { SCORER_TYPE, ScorerEvaluationScope } from './constants';
import { ScorerCreationPicker, type ScorerCreationOption } from './ScorerCreationPicker';
import { LLM_TEMPLATE } from './types';

const openPicker = async () => {
  const onSelect = jest.fn<(option: ScorerCreationOption) => void>();
  render(
    <IntlProvider locale="en">
      <DesignSystemProvider>
        <ScorerCreationPicker onSelect={onSelect} />
      </DesignSystemProvider>
    </IntlProvider>,
  );
  await userEvent.click(screen.getByRole('button', { name: 'New judge' }));
  const search = await screen.findByPlaceholderText('Search judge templates');
  expect(screen.getByRole('listbox', { name: /search judge templates/i })).toBeVisible();
  return { onSelect, search };
};

describe('ScorerCreationPicker', () => {
  test('searches localized template descriptions and preserves the selected session scope', async () => {
    const { onSelect, search } = await openPicker();
    expect(screen.getByText('Trace templates')).toBeVisible();
    expect(screen.getByText('Session templates')).toBeVisible();

    fireEvent.change(search, { target: { value: 'earlier in the conversation' } });
    expect(screen.queryByText('Trace templates')).not.toBeInTheDocument();
    await userEvent.click(screen.getByText('Knowledge retention'));
    await waitFor(() => expect(screen.queryByPlaceholderText('Search judge templates')).not.toBeInTheDocument());
    expect(onSelect).toHaveBeenCalledWith({
      type: SCORER_TYPE.LLM,
      scope: ScorerEvaluationScope.SESSIONS,
      template: LLM_TEMPLATE.KNOWLEDGE_RETENTION,
    });
  });

  test('can select the custom code setup from the same picker', async () => {
    const { onSelect, search } = await openPicker();
    fireEvent.change(search, { target: { value: 'python' } });
    await userEvent.click(screen.getByText('Custom code judge'));
    expect(onSelect).toHaveBeenCalledWith({ type: SCORER_TYPE.CUSTOM_CODE });
  });
});
