import { DesignSystemProvider } from '@databricks/design-system';
import { describe, expect, jest, test } from '@jest/globals';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { IntlProvider } from '@databricks/i18n';

import { ScorerTagPills, type UpdateScorerTags } from './ScorerTagPills';

const renderTags = (onUpdate?: UpdateScorerTags) =>
  render(
    <IntlProvider locale="en">
      <DesignSystemProvider>
        <ScorerTagPills tags={{ team: 'quality', environment: 'test' }} onUpdate={onUpdate} />
      </DesignSystemProvider>
    </IntlProvider>,
  );

describe('ScorerTagPills', () => {
  test('saves a rename atomically, preserving the draft after a failure', async () => {
    const update = jest
      .fn<UpdateScorerTags>()
      .mockRejectedValueOnce(new Error('Save failed'))
      .mockResolvedValueOnce(undefined);
    renderTags(update);
    await userEvent.click(screen.getByRole('button', { name: 'Edit tag team: quality' }));

    const dialog = within(await screen.findByRole('dialog', { name: 'Edit judge tag' }));
    const key = dialog.getByRole('textbox', { name: 'Tag key' });
    const save = dialog.getByRole('button', { name: 'Save' });
    fireEvent.change(key, { target: { value: 'environment ' } });
    expect(save).toBeDisabled();

    fireEvent.change(key, { target: { value: ' owner ' } });
    await userEvent.click(save);
    expect(await dialog.findByText('Save failed')).toBeVisible();
    expect(key).toHaveValue(' owner ');
    expect(update).toHaveBeenLastCalledWith({ owner: 'quality' }, ['team']);

    await userEvent.click(save);
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    expect(update).toHaveBeenCalledTimes(2);
    expect(update).toHaveBeenLastCalledWith({ owner: 'quality' }, ['team']);
  });

  test('can add a tag without a value and remove an existing tag', async () => {
    const update = jest.fn<UpdateScorerTags>().mockResolvedValue(undefined);
    renderTags(update);
    await userEvent.click(screen.getByRole('button', { name: 'Add tag' }));
    const dialog = within(await screen.findByRole('dialog', { name: 'Add judge tag' }));
    fireEvent.change(dialog.getByRole('textbox', { name: 'Tag key' }), { target: { value: 'reviewed' } });
    await userEvent.click(dialog.getByRole('button', { name: 'Save' }));
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    expect(update).toHaveBeenLastCalledWith({ reviewed: '' }, []);

    await userEvent.click(screen.getByRole('button', { name: 'Edit tag environment: test' }));
    await userEvent.click(screen.getByRole('button', { name: 'Remove tag' }));
    expect(update).toHaveBeenLastCalledWith({}, ['environment']);
  });

  test('shows pills without edit controls when read-only', () => {
    renderTags();
    expect(screen.getByText('team: quality')).toBeVisible();
    expect(screen.queryByRole('button')).not.toBeInTheDocument();
  });
});
