import { describe, test, expect, jest } from '@jest/globals';
import React from 'react';
import userEvent from '@testing-library/user-event';
import { renderWithDesignSystem, screen } from '@mlflow/mlflow/src/common/utils/TestUtils.react18';
import { UsageTrackingConfigurator, UsageTrackingModeSelect } from './UsageTrackingConfigurator';

describe('UsageTrackingConfigurator', () => {
  test('labels the radio group for assistive technology', () => {
    renderWithDesignSystem(<UsageTrackingConfigurator mode="full" onChange={jest.fn()} />);

    expect(screen.getByRole('radiogroup', { name: 'Usage tracking' })).toBeInTheDocument();
  });

  test('renders all three mode options with descriptions', () => {
    const onChange = jest.fn();

    renderWithDesignSystem(<UsageTrackingConfigurator mode="off" onChange={onChange} />);

    expect(screen.getByRole('radio', { name: /^Off/ })).toBeChecked();
    expect(screen.getByRole('radio', { name: /^Redact message content/ })).not.toBeChecked();
    expect(screen.getByRole('radio', { name: /^Full/ })).not.toBeChecked();
    expect(screen.getByText(/prompts, messages, and model responses are redacted/i)).toBeInTheDocument();
    expect(screen.getByText(/complete request and response content/i)).toBeInTheDocument();
  });

  test('reflects the selected mode', () => {
    const onChange = jest.fn();

    renderWithDesignSystem(<UsageTrackingConfigurator mode="metadata_only" onChange={onChange} />);

    expect(screen.getByRole('radio', { name: /^Redact message content/ })).toBeChecked();
  });

  test('calls onChange with the selected mode', async () => {
    const onChange = jest.fn();

    renderWithDesignSystem(<UsageTrackingConfigurator mode="off" onChange={onChange} />);

    await userEvent.click(screen.getByRole('radio', { name: /^Redact message content/ }));
    expect(onChange).toHaveBeenCalledWith('metadata_only');

    await userEvent.click(screen.getByRole('radio', { name: /^Full/ }));
    expect(onChange).toHaveBeenCalledWith('full');
  });

  test('selects an option when its description is clicked', async () => {
    const onChange = jest.fn();

    renderWithDesignSystem(<UsageTrackingConfigurator mode="full" onChange={onChange} />);

    await userEvent.click(screen.getByText(/prompts, messages, and model responses are redacted/i));
    expect(onChange).toHaveBeenCalledWith('metadata_only');
  });

  test('the select variant reports only the chosen mode', async () => {
    const onChange = jest.fn();

    renderWithDesignSystem(<UsageTrackingModeSelect mode="full" onChange={onChange} />);

    const select = screen.getByRole('combobox', { name: /Usage tracking/ });
    expect(select).toHaveTextContent('Full');
    expect(screen.queryByText(/complete request and response content/i)).not.toBeInTheDocument();

    await userEvent.click(select);
    await userEvent.click(await screen.findByRole('option', { name: 'Redact message content' }));
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(onChange).toHaveBeenCalledWith('metadata_only');
  });
});
