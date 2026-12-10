import { describe, expect, jest, test } from '@jest/globals';
import { useState } from 'react';
import userEvent from '@testing-library/user-event';
import { fireEvent, waitFor } from '@testing-library/react';
import { renderWithDesignSystem, screen } from '../../../common/utils/TestUtils.react18';
import { ModelSelect } from './ModelSelect';

jest.mock('../../hooks/useModelsQuery', () => ({
  useModelsQuery: () => ({ data: [], isLoading: false }),
}));

describe('ModelSelect', () => {
  test.each(['{Enter}', ' '])('opens with %s and restores focus after Escape', async (key) => {
    const user = userEvent.setup();
    const onSubmit = jest.fn((event: React.FormEvent) => event.preventDefault());
    renderWithDesignSystem(
      <form onSubmit={onSubmit}>
        <ModelSelect provider="openai" value="" onChange={jest.fn()} />
      </form>,
    );
    const trigger = screen.getByRole('button', { name: /Model Click to select a model/ });
    expect(trigger).toHaveAttribute('aria-haspopup', 'dialog');
    expect(trigger).toHaveAttribute('aria-expanded', 'false');
    await user.tab();
    expect(trigger).toHaveFocus();
    await user.keyboard(key);
    expect(await screen.findByRole('dialog', { name: 'Select model' })).toBeVisible();
    expect(trigger).toHaveAttribute('aria-expanded', 'true');
    expect(onSubmit).not.toHaveBeenCalled();
    fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape', keyCode: 27 });
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    await waitFor(() => expect(trigger).toHaveFocus());
    expect(trigger).toHaveAttribute('aria-expanded', 'false');
  });

  test('selects a custom model with the keyboard and displays the new value', async () => {
    const user = userEvent.setup();
    const onChange = jest.fn();
    const Example = () => {
      const [value, setValue] = useState('existing-model');
      return (
        <ModelSelect
          provider="openai"
          value={value}
          onChange={(model) => {
            onChange(model);
            setValue(model);
          }}
        />
      );
    };
    renderWithDesignSystem(<Example />);
    const trigger = screen.getByRole('button', { name: 'Model existing-model' });
    await user.tab();
    await user.keyboard('{Enter}');
    const customInput = screen.getByPlaceholderText('Enter model name...');
    expect(customInput).toHaveValue('existing-model');
    await user.clear(customInput);
    await user.type(customInput, 'custom-model');
    const confirm = screen.getByRole('button', { name: 'Select' });
    confirm.focus();
    await user.keyboard('{Enter}');
    expect(onChange).toHaveBeenCalledWith('custom-model');
    await waitFor(() => expect(trigger).toHaveFocus());
    expect(trigger).toHaveAccessibleName('Model custom-model');
  });

  test.each([
    { provider: '', disabled: false },
    { provider: 'openai', disabled: true },
  ])('does not open when unavailable: %o', async (props) => {
    const user = userEvent.setup();
    renderWithDesignSystem(<ModelSelect {...props} value="" onChange={jest.fn()} />);
    const trigger = screen.getByRole('button', { name: /Model/ });
    expect(trigger).toBeDisabled();
    await user.click(trigger);
    await user.tab();
    expect(trigger).not.toHaveFocus();
    await user.keyboard('{Enter} ');
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });

  test('supports pointer activation, custom labels, and accessible errors', async () => {
    const user = userEvent.setup();
    renderWithDesignSystem(
      <ModelSelect provider="openai" value="" onChange={jest.fn()} label="Fallback model" error="Model is required" />,
    );
    const trigger = screen.getByRole('button', { name: /Fallback model/ });
    expect(trigger).toHaveAttribute('aria-invalid', 'true');
    expect(trigger).toHaveAccessibleDescription('Model is required');
    await user.click(trigger);
    expect(await screen.findByRole('dialog', { name: 'Select model' })).toBeVisible();
    await user.click(screen.getByRole('button', { name: 'Cancel' }));
    await waitFor(() => expect(trigger).toHaveFocus());
  });
});
