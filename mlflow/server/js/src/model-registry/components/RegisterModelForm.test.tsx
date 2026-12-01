import { jest, describe, beforeEach, test, expect } from '@jest/globals';
import React from 'react';
import userEvent from '@testing-library/user-event';
import { act, renderWithDesignSystem, screen, waitFor } from '@mlflow/mlflow/src/common/utils/TestUtils.react18';
import { RegisterModelForm, SELECTED_MODEL_FIELD } from './RegisterModelForm';
import { mockRegisteredModelDetailed } from '../test-utils';

describe('RegisterModelForm', () => {
  let minimalProps: any;

  beforeEach(() => {
    minimalProps = {
      modelByName: {},
      innerRef: React.createRef(),
      onSearchRegisteredModels: jest.fn(),
    };
  });

  const renderForm = (props = minimalProps) => renderWithDesignSystem(<RegisterModelForm {...props} />);

  const openModelSelect = async () => {
    await userEvent.click(screen.getByRole('combobox'));
  };

  test('restores the selected model when search text loses focus', async () => {
    const innerRef = React.createRef<any>();
    renderForm({
      ...minimalProps,
      innerRef,
      modelByName: { 'Model A': mockRegisteredModelDetailed('Model A', []) },
    });
    await openModelSelect();
    await userEvent.click(screen.getByRole('option', { name: 'Model A' }));

    const modelInput = screen.getByRole('textbox', { name: 'Model' });
    await userEvent.click(modelInput);
    await userEvent.paste('Model B');
    await userEvent.tab();

    expect(modelInput).toHaveValue('Model A');
    expect(innerRef.current.getFieldValue(SELECTED_MODEL_FIELD)).toBe('Model A');
  });

  test('clears the selected model after the form is reset', async () => {
    const innerRef = React.createRef<any>();
    renderForm({
      ...minimalProps,
      innerRef,
      modelByName: { 'Model A': mockRegisteredModelDetailed('Model A', []) },
    });
    await openModelSelect();
    await userEvent.click(screen.getByRole('option', { name: 'Model A' }));

    act(() => innerRef.current.resetFields());

    await waitFor(() => expect(screen.getByRole('textbox', { name: 'Model' })).toHaveValue(''));
  });

  test('uses the copy form label as the combobox accessible name', () => {
    renderForm({ ...minimalProps, isCopy: true });

    expect(screen.getByRole('combobox', { name: 'Copy to model' })).toBeInTheDocument();
  });
});
