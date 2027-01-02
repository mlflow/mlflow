import { describe, expect, jest, test } from '@jest/globals';
import userEvent from '@testing-library/user-event';
import { renderWithDesignSystem, screen } from '../../utils/TestUtils.react18';
import { NavigableCombobox } from './NavigableCombobox';
import type { ComboboxMenuItem, NavigableComboboxConfig } from './types';

const apple = { type: 'item' as const, key: 'apple', label: 'Apple', value: 'apple' };
const fruit = { type: 'group' as const, key: 'fruit', label: 'Fruit', children: [apple] };
const others = {
  type: 'modal-trigger' as const,
  key: 'others',
  label: 'Other providers',
  modalTitle: 'Synthetic providers',
  modalItems: [{ key: 'mock', label: 'Mock', value: 'mock' }],
};

function setup(items: ComboboxMenuItem[], views: NavigableComboboxConfig['views'] = []) {
  const user = userEvent.setup();
  const onChange = jest.fn();
  const onSubmit = jest.fn((event: React.FormEvent) => event.preventDefault());
  renderWithDesignSystem(
    <form onSubmit={onSubmit}>
      <NavigableCombobox
        componentId="test-combobox"
        config={{ initialViewId: 'main', views: [{ id: 'main', items }, ...views] }}
        value={null}
        onChange={onChange}
      />
    </form>,
  );
  return { user, input: screen.getByRole('textbox'), onChange, onSubmit };
}

async function activate(
  user: ReturnType<typeof userEvent.setup>,
  input: HTMLElement,
  key: string,
  method: 'keyboard' | 'pointer',
) {
  const option = screen.getByTestId(`test-combobox.option.${key}`);
  if (method === 'keyboard') {
    expect(option.id).toBeTruthy();
    expect(input).toHaveAttribute('aria-activedescendant', option.id);
    await user.keyboard('{Enter}');
  } else {
    await user.click(option);
  }
}

describe('NavigableCombobox', () => {
  test.each(['keyboard', 'pointer'] as const)('browses a group and selects a child with %s', async (method) => {
    const { user, input, onChange, onSubmit } = setup([fruit]);
    await user.click(input);
    await user.keyboard('{ArrowDown}');
    await activate(user, input, 'fruit', method);
    expect(screen.getByRole('option', { name: 'Apple' })).toBeVisible();
    expect(input).toHaveFocus();
    expect(input).toHaveValue('');
    expect(onChange).not.toHaveBeenCalled();
    expect(onSubmit).not.toHaveBeenCalled();

    await user.keyboard('{Home}');
    await activate(user, input, 'back-nav-main', method);
    expect(screen.getByRole('option', { name: 'Fruit' })).toBeVisible();
    await user.keyboard('{Home}');
    await activate(user, input, 'fruit', method);
    await user.keyboard('{Home}{ArrowDown}');
    await activate(user, input, 'apple', method);
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(onChange).toHaveBeenCalledWith('apple');
    expect(screen.queryByRole('option')).not.toBeInTheDocument();
  });

  test.each(['keyboard', 'pointer'] as const)('follows navigation rows with %s', async (method) => {
    const { user, input, onChange, onSubmit } = setup(
      [{ type: 'navigation', key: 'more', label: 'More', targetViewId: 'more', direction: 'forward' }],
      [{ id: 'more', items: [apple], backNavigation: { label: 'Back', targetViewId: 'main' } }],
    );
    await user.click(input);
    await user.keyboard('{ArrowDown}');
    await activate(user, input, 'more', method);
    expect(screen.getByRole('option', { name: 'Apple' })).toBeVisible();
    await user.keyboard('{Home}');
    await activate(user, input, 'back-nav-main', method);
    expect(screen.getByRole('option', { name: 'More' })).toBeVisible();
    expect(input).toHaveFocus();
    expect(onChange).not.toHaveBeenCalled();
    expect(onSubmit).not.toHaveBeenCalled();
    await user.keyboard('{Escape}');
    expect(screen.queryByRole('option')).not.toBeInTheDocument();
  });

  test.each(['keyboard', 'pointer'] as const)('opens the selector modal with %s', async (method) => {
    const { user, input, onChange, onSubmit } = setup([others]);
    await user.click(input);
    await user.keyboard('{ArrowDown}');
    await activate(user, input, 'others', method);
    expect(await screen.findByRole('dialog', { name: 'Synthetic providers' })).toBeVisible();
    expect(screen.getByTestId('test-combobox.modal.item.mock')).toBeVisible();
    expect(onSubmit).not.toHaveBeenCalled();
    await user.click(screen.getByTestId('test-combobox.modal.item.mock'));
    expect(onChange).toHaveBeenCalledWith('mock');
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });

  test.each([
    ['ordinary leaf', [apple], '', 'apple'],
    ['group search result', [fruit], 'Apple', 'apple'],
    ['modal search result', [others], 'Mock', 'mock'],
  ] as const)('selects a %s with the keyboard', async (_label, items, query, expectedValue) => {
    const { user, input, onChange } = setup([...items]);
    await user.click(input);
    if (query) await user.type(input, query);
    await user.keyboard('{ArrowDown}');
    await activate(user, input, expectedValue, 'keyboard');
    expect(onChange).toHaveBeenCalledWith(expectedValue);
    expect(screen.queryByRole('option')).not.toBeInTheDocument();
  });
});
