import { describe, test, expect, jest } from '@jest/globals';
import React from 'react';
import userEvent from '@testing-library/user-event';
import { renderWithDesignSystem, screen } from '@mlflow/mlflow/src/common/utils/TestUtils.react18';
import { UsageTrackingConfigurator } from './UsageTrackingConfigurator';

describe('UsageTrackingConfigurator', () => {
  test('tracking off hides advanced settings and enables full tracking when switched on', async () => {
    const onChange = jest.fn();
    renderWithDesignSystem(<UsageTrackingConfigurator mode="off" onChange={onChange} />);

    const tracking = screen.getByRole('switch', { name: 'Usage tracking' });
    expect(tracking).not.toBeChecked();
    expect(screen.queryByRole('button', { name: 'Advanced settings' })).not.toBeInTheDocument();
    expect(screen.queryByRole('radio')).not.toBeInTheDocument();
    await userEvent.click(tracking);
    expect(onChange).toHaveBeenCalledWith('full');
  });

  test('redaction is nested in collapsed advanced settings and opening them does not save', async () => {
    const onChange = jest.fn();
    renderWithDesignSystem(<UsageTrackingConfigurator mode="full" onChange={onChange} />);

    expect(screen.getByRole('switch', { name: 'Usage tracking' })).toBeChecked();
    const advanced = screen.getByRole('button', { name: 'Advanced settings' });
    expect(advanced).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByRole('switch', { name: 'Redact message content' })).not.toBeInTheDocument();
    await userEvent.click(advanced);
    expect(onChange).not.toHaveBeenCalled();
    expect(advanced).toHaveAttribute('aria-expanded', 'true');
    await userEvent.click(screen.getByRole('switch', { name: 'Redact message content' }));
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(onChange).toHaveBeenCalledWith('metadata_only');
    await userEvent.click(advanced);
    expect(onChange).toHaveBeenCalledTimes(1);
  });

  test('existing redaction is visible and can be disabled independently of tracking', async () => {
    const onChange = jest.fn();
    renderWithDesignSystem(<UsageTrackingConfigurator mode="metadata_only" onChange={onChange} />);

    expect(screen.getByRole('switch', { name: 'Usage tracking' })).toBeChecked();
    const redaction = screen.getByRole('switch', { name: 'Redact message content' });
    expect(redaction).toBeChecked();
    await userEvent.click(redaction);
    expect(onChange).toHaveBeenLastCalledWith('full');
    await userEvent.click(screen.getByRole('switch', { name: 'Usage tracking' }));
    expect(onChange).toHaveBeenLastCalledWith('off');
  });

  test('reflects saved mode changes and disables both switches while saving', async () => {
    const onChange = jest.fn();
    const { rerender } = renderWithDesignSystem(<UsageTrackingConfigurator mode="metadata_only" onChange={onChange} />);
    rerender(<UsageTrackingConfigurator mode="full" onChange={onChange} disabled />);

    expect(screen.getByRole('switch', { name: 'Usage tracking' })).toBeChecked();
    const redaction = screen.getByRole('switch', { name: 'Redact message content' });
    expect(redaction).not.toBeChecked();
    expect(redaction).toBeDisabled();
    expect(screen.getByRole('switch', { name: 'Usage tracking' })).toBeDisabled();
    await userEvent.click(redaction);
    expect(onChange).not.toHaveBeenCalled();
  });
});
