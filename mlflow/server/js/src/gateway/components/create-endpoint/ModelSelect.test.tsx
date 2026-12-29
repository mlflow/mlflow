import { describe, expect, jest, test, beforeEach } from '@jest/globals';
import { useState } from 'react';
import userEvent from '@testing-library/user-event';
import { act, fireEvent, waitFor, within } from '@testing-library/react';
import { renderWithDesignSystem, screen } from '../../../common/utils/TestUtils.react18';
import { ModelSelect } from './ModelSelect';
import { useModelsQuery } from '../../hooks/useModelsQuery';
import type { ProviderModel } from '../../types';

jest.mock('../../hooks/useModelsQuery');

describe('ModelSelect', () => {
  const mockModels = (models: ProviderModel[] = []) => {
    jest.mocked(useModelsQuery).mockReturnValue({
      data: models,
      isLoading: false,
      error: undefined,
      refetch: jest.fn() as ReturnType<typeof useModelsQuery>['refetch'],
    });
  };

  beforeEach(() => mockModels());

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
    expect(screen.getByRole('dialog')).toContainElement(document.activeElement as HTMLElement);
    fireEvent.keyDown(document.activeElement as HTMLElement, { key: 'Escape', keyCode: 27 });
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
    act(() => confirm.focus());
    await user.keyboard('{Enter}');
    expect(onChange).toHaveBeenCalledWith('custom-model');
    await waitFor(() => expect(trigger).toHaveFocus());
    expect(trigger).toHaveAccessibleName('Model custom-model');
  });

  test('selects a catalog model and preserves its capabilities', async () => {
    const user = userEvent.setup();
    mockModels([{ model: 'gpt-4o', provider: 'openai', supports_function_calling: true }]);
    const onChange = jest.fn();
    const { rerender } = renderWithDesignSystem(<ModelSelect provider="openai" value="" onChange={onChange} />);
    const trigger = screen.getByRole('button', { name: /Model Click to select a model/ });
    await user.tab();
    await user.keyboard('{Enter}');
    await user.click(screen.getByRole('radio'));
    act(() => screen.getByRole('button', { name: 'Select' }).focus());
    await user.keyboard('{Enter}');
    expect(onChange).toHaveBeenCalledWith('gpt-4o');
    await waitFor(() => expect(trigger).toHaveFocus());
    rerender(<ModelSelect provider="openai" value="gpt-4o" onChange={onChange} />);
    expect(trigger).toHaveAccessibleName('Model gpt-4o');
    expect(within(trigger.parentElement as HTMLElement).getByText('Tools')).toBeInTheDocument();
  });

  test('recognizes the existing model when the catalog finishes loading', async () => {
    const user = userEvent.setup();
    const onChange = jest.fn();
    const { rerender } = renderWithDesignSystem(<ModelSelect provider="openai" value="gpt-4o" onChange={onChange} />);
    await user.tab();
    await user.keyboard('{Enter}');
    expect(screen.getByPlaceholderText('Enter model name...')).toHaveValue('gpt-4o');
    mockModels([{ model: 'gpt-4o', provider: 'openai', supports_function_calling: true }]);
    rerender(<ModelSelect provider="openai" value="gpt-4o" onChange={onChange} />);
    expect(screen.getByRole('radio')).toBeChecked();
    expect(screen.getByPlaceholderText('Enter model name...')).toHaveValue('');
    act(() => screen.getByRole('button', { name: 'Select' }).focus());
    await user.keyboard('{Enter}');
    expect(onChange).toHaveBeenCalledWith('gpt-4o');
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
