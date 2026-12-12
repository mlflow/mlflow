import { describe, test, expect, jest } from '@jest/globals';
import React from 'react';
import { render, screen, fireEvent } from '@testing-library/react';
import { IntlProvider } from 'react-intl';
import { DesignSystemProvider } from '@databricks/design-system';
import {
  RateLimitsConfigurator,
  areRateLimitsEqual,
  toGatewayRateLimitConfig,
  toRateLimitFormRows,
  validateRateLimitRows,
  type RateLimitFormRow,
} from './RateLimitsConfigurator';

function renderConfigurator(initialRows: RateLimitFormRow[] = [], onChange = jest.fn()) {
  return render(
    <IntlProvider locale="en">
      <DesignSystemProvider>
        <RateLimitsConfigurator value={initialRows} onChange={onChange} />
      </DesignSystemProvider>
    </IntlProvider>,
  );
}

describe('RateLimitsConfigurator', () => {
  test('renders empty state and adds next unused scope/period pair', () => {
    const onChange = jest.fn();
    renderConfigurator([], onChange);

    expect(screen.getByText(/No rate limits configured/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Add rate limit/i }));

    expect(onChange).toHaveBeenCalledWith([{ key: 'SERVICE', renewal_period: 'MINUTE', requests: '60' }]);
  });

  test('disables Add button when all 4 scope/period rules are present', () => {
    const fourRows: RateLimitFormRow[] = [
      { key: 'SERVICE', renewal_period: 'MINUTE', requests: '600' },
      { key: 'USER_DEFAULT', renewal_period: 'MINUTE', requests: '60' },
      { key: 'SERVICE', renewal_period: 'HOUR', requests: '20000' },
      { key: 'USER_DEFAULT', renewal_period: 'HOUR', requests: '2000' },
    ];
    renderConfigurator(fourRows);

    expect(screen.getByRole('button', { name: /Add rate limit/i })).toBeDisabled();
  });

  test('removes a row when clicking remove button', () => {
    const onChange = jest.fn();
    const rows: RateLimitFormRow[] = [
      { key: 'SERVICE', renewal_period: 'MINUTE', requests: '100' },
      { key: 'USER_DEFAULT', renewal_period: 'MINUTE', requests: '10' },
    ];
    renderConfigurator(rows, onChange);

    const removeButtons = screen.getAllByRole('button', { name: /Remove rate limit/i });
    fireEvent.click(removeButtons[0]);

    expect(onChange).toHaveBeenCalledWith([{ key: 'USER_DEFAULT', renewal_period: 'MINUTE', requests: '10' }]);
  });

  test('shows error for duplicate scope and renewal period pairs', () => {
    const duplicateRows: RateLimitFormRow[] = [
      { key: 'SERVICE', renewal_period: 'MINUTE', requests: '100' },
      { key: 'SERVICE', renewal_period: 'MINUTE', requests: '200' },
    ];
    renderConfigurator(duplicateRows);

    expect(screen.getByText(/Duplicate rate limit/i)).toBeInTheDocument();
    expect(validateRateLimitRows(duplicateRows).isValid).toBe(false);
  });

  test('shows error for negative or empty request counts and warns on 0', () => {
    const zeroRows: RateLimitFormRow[] = [{ key: 'SERVICE', renewal_period: 'MINUTE', requests: '0' }];
    renderConfigurator(zeroRows);
    expect(screen.getByText(/A limit of 0 requests blocks all traffic/i)).toBeInTheDocument();
    expect(validateRateLimitRows(zeroRows).isValid).toBe(true);

    expect(validateRateLimitRows([{ key: 'SERVICE', renewal_period: 'MINUTE', requests: '' }]).isValid).toBe(false);
    expect(validateRateLimitRows([{ key: 'SERVICE', renewal_period: 'MINUTE', requests: '-5' }]).isValid).toBe(false);
  });

  test('round-trips config helpers and detects equality accurately', () => {
    const config = {
      rate_limits: [
        { key: 'SERVICE' as const, renewal_period: 'MINUTE' as const, requests: 600 },
        { key: 'USER_DEFAULT' as const, renewal_period: 'HOUR' as const, requests: 0 },
      ],
    };
    const rows = toRateLimitFormRows(config);
    expect(areRateLimitsEqual(rows, config)).toBe(true);
    expect(toGatewayRateLimitConfig(rows)).toEqual(config);
    expect(areRateLimitsEqual([], config)).toBe(false);
    expect(areRateLimitsEqual([], undefined)).toBe(true);
  });
});
