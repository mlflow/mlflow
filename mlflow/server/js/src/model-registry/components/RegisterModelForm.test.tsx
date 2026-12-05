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

  test('preserves keyboard search and restores the selected model on blur', async () => {
    const innerRef = React.createRef<any>();
    renderForm({
      ...minimalProps,
      innerRef,
      modelByName: { 'Model A': mockRegisteredModelDetailed('Model A', []) },
    });
    await openModelSelect();
    await userEvent.click(screen.getByRole('option', { name: 'Model A' }));

    const modelInput = screen.getByRole('textbox', { name: 'Model' });
    await userEvent.tab();
    await userEvent.tab({ shift: true });
    expect(modelInput).toHaveFocus();
    await userEvent.keyboard('x');

    expect(modelInput).toHaveValue('Model Ax');
    expect(minimalProps.onSearchRegisteredModels).toHaveBeenLastCalledWith('Model Ax');
    await userEvent.tab();

    expect(modelInput).toHaveValue('Model A');
    expect(innerRef.current.getFieldValue(SELECTED_MODEL_FIELD)).toBe('Model A');
  });

  test('clears the selected model and requires a new selection', async () => {
    const innerRef = React.createRef<any>();
    renderForm({
      ...minimalProps,
      innerRef,
      modelByName: { 'Model A': mockRegisteredModelDetailed('Model A', []) },
    });
    await openModelSelect();
    await userEvent.click(screen.getByRole('option', { name: 'Model A' }));

    await userEvent.click(screen.getByRole('button', { name: 'Clear selection' }));

    expect(screen.getByRole('textbox', { name: 'Model' })).toHaveValue('');
    expect(innerRef.current.getFieldValue(SELECTED_MODEL_FIELD)).toBeNull();
    await act(async () => {
      await expect(innerRef.current.validateFields()).rejects.toMatchObject({
        errorFields: [{ name: [SELECTED_MODEL_FIELD], errors: ['Please select a model or create a new one.'] }],
      });
    });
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
