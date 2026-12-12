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
