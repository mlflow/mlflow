import { describe, test, expect, jest } from '@jest/globals';
import React from 'react';
import userEvent from '@testing-library/user-event';
import { renderWithDesignSystem, screen, waitFor } from '@mlflow/mlflow/src/common/utils/TestUtils.react18';
import { EditableEndpointName } from './EditableEndpointName';
import type { Endpoint } from '../../types';

const endpoint: Endpoint = {
  endpoint_id: 'ep-1',
  name: 'my-endpoint',
  created_at: 1735689600000,
  last_updated_at: 1735689600000,
  model_mappings: [],
};

const renderComponent = (props: Partial<React.ComponentProps<typeof EditableEndpointName>> = {}) =>
  renderWithDesignSystem(
    <EditableEndpointName
      endpoint={endpoint}
      existingEndpoints={[endpoint]}
      onNameUpdate={jest.fn(async () => {})}
      {...props}
    />,
  );

describe('EditableEndpointName', () => {
  test('lets the user rename an endpoint without traces', async () => {
    const onNameUpdate = jest.fn(async (_newName: string) => {});
    renderComponent({ onNameUpdate });

    await userEvent.click(screen.getByRole('button', { name: 'Edit endpoint name' }));
    const input = screen.getByPlaceholderText('my-endpoint');
    await userEvent.clear(input);
    await userEvent.type(input, 'renamed-endpoint');
    await userEvent.click(screen.getByRole('button', { name: 'Save' }));

    expect(onNameUpdate).toHaveBeenCalledWith('renamed-endpoint');
  });

  test('disables renaming and explains why when the endpoint has traces', async () => {
    renderComponent({ hasTraces: true });

    const editButton = screen.getByRole('button', { name: 'Edit endpoint name' });
    expect(editButton).toBeDisabled();

    await userEvent.hover(editButton.parentElement as HTMLElement);
    expect(await screen.findByRole('tooltip')).toHaveTextContent(
      'This endpoint has logged traces that reference its current name, so it cannot be renamed.',
    );
  });

  test.each([false, true])(
    'explains the rename restriction using the keyboard when submitting is %s',
    async (isSubmitting) => {
      const onNameUpdate = jest.fn(async () => {});
      renderComponent({ hasTraces: true, isSubmitting, onNameUpdate });

      const editButton = screen.getByRole('button', { name: 'Edit endpoint name' });
      await userEvent.tab();

      expect(editButton.parentElement).toHaveFocus();
      expect(await screen.findByRole('tooltip')).toHaveTextContent(
        'This endpoint has logged traces that reference its current name, so it cannot be renamed.',
      );

      await userEvent.keyboard('{Enter}');
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
      expect(onNameUpdate).not.toHaveBeenCalled();

      await userEvent.keyboard('{Escape}');
      await waitFor(() => expect(screen.queryByRole('tooltip')).not.toBeInTheDocument());
    },
  );

  test('opens the rename form from the keyboard without an extra tab stop when there are no traces', async () => {
    renderComponent();

    await userEvent.tab();
    expect(screen.getByRole('button', { name: 'Edit endpoint name' })).toHaveFocus();

    await userEvent.keyboard('{Enter}');
    expect(await screen.findByRole('dialog')).toBeInTheDocument();
  });

  test('explains a pending trace check using the keyboard without claiming traces exist', async () => {
    renderComponent({ isCheckingTraces: true });
    const editButton = screen.getByRole('button', { name: 'Edit endpoint name' });

    expect(editButton).toBeDisabled();
    await userEvent.tab();
    expect(editButton.parentElement).toHaveFocus();
    expect(await screen.findByRole('tooltip')).toHaveTextContent('Checking whether this endpoint can be renamed.');
  });

  test.each([{ hasTraces: true }, { isCheckingTraces: true }])(
    'prevents saving an open rename form when its trace state changes to %j',
    async (traceState) => {
      const onNameUpdate = jest.fn(async () => {});
      const { rerender } = renderComponent({ onNameUpdate });
      await userEvent.click(screen.getByRole('button', { name: 'Edit endpoint name' }));
      const input = screen.getByPlaceholderText('my-endpoint');
      await userEvent.clear(input);
      await userEvent.type(input, 'renamed-endpoint');
      expect(screen.getByRole('button', { name: 'Save' })).toBeEnabled();

      rerender(
        <EditableEndpointName
          endpoint={endpoint}
          existingEndpoints={[endpoint]}
          onNameUpdate={onNameUpdate}
          {...traceState}
        />,
      );

      expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled();
      await userEvent.keyboard('{Enter}');
      expect(onNameUpdate).not.toHaveBeenCalled();
      expect(screen.getByRole('dialog')).toBeInTheDocument();
      expect(input).toHaveValue('renamed-endpoint');
    },
  );

  test('shows the server error when a rename is rejected', async () => {
    const onNameUpdate = jest.fn(async () => {
      throw new Error("Cannot rename endpoint 'my-endpoint' because it has logged traces");
    });
    renderComponent({ onNameUpdate });

    await userEvent.click(screen.getByRole('button', { name: 'Edit endpoint name' }));
    const input = screen.getByPlaceholderText('my-endpoint');
    await userEvent.clear(input);
    await userEvent.type(input, 'renamed-endpoint');
    await userEvent.click(screen.getByRole('button', { name: 'Save' }));

    await waitFor(() =>
      expect(screen.getByText("Cannot rename endpoint 'my-endpoint' because it has logged traces")).toBeInTheDocument(),
    );
  });
});
