import { describe, test, expect } from '@jest/globals';
import { createIntl, createIntlCache } from 'react-intl';
import type { BudgetAction, BudgetPolicy, DurationUnit } from '../../types';
import {
  budgetActionMessages,
  durationUnitMessages,
  formatBudgetAmount,
  formatBudgetPolicySummary,
  formatDuration,
  formatOnExceeded,
  singlePeriodMessages,
} from './budgetFormatUtils';

const intl = createIntl({ locale: 'en' }, createIntlCache());

describe('formatBudgetAmount', () => {
  test.each([
    [100, 2, '$100'],
    [1234.5, 2, '$1,234.5'],
    [0.1234567, 6, '$0.123457'],
  ])('formats %d with up to %d decimals as %s', (amount, digits, expected) => {
    expect(formatBudgetAmount(intl, amount, 'USD', digits)).toBe(expected);
  });

  test('uses the number format of the app locale', () => {
    const germanIntl = createIntl({ locale: 'de-DE' }, createIntlCache());
    expect(formatBudgetAmount(germanIntl, 1234.5, 'USD')).toBe('$1.234,5');
  });
});

describe('formatDuration', () => {
  test.each([
    [1, 'MINUTES' as const, '1 Minute'],
    [15, 'MINUTES' as const, '15 Minutes'],
    [1, 'HOURS' as const, 'Hourly'],
    [6, 'HOURS' as const, '6 Hours'],
    [1, 'DAYS' as const, 'Daily'],
    [2, 'WEEKS' as const, '2 Weeks'],
    [1, 'MONTHS' as const, 'Monthly'],
    [1000, 'MONTHS' as const, '1,000 Months'],
  ])('formats %d %s as %s', (value, unit, expected) => {
    expect(formatDuration(intl, value, unit)).toBe(expected);
  });

  test('shows a unit that has no message as the raw value', () => {
    expect(formatDuration(intl, 5, 'YEARS' as DurationUnit)).toBe('5 YEARS');
    expect(formatDuration(intl, 1, 'YEARS' as DurationUnit)).toBe('1 YEARS');
  });
});

describe('formatOnExceeded', () => {
  test.each([
    ['ALERT' as const, 'Alert'],
    ['REJECT' as const, 'Reject'],
  ])('formats %s as %s', (action, expected) => {
    expect(formatOnExceeded(intl, action)).toBe(expected);
  });

  test('shows an action that has no message as the raw value', () => {
    expect(formatOnExceeded(intl, 'THROTTLE' as BudgetAction)).toBe('THROTTLE');
  });
});

describe('formatBudgetPolicySummary', () => {
  test('combines the amount, the reset period, and the action', () => {
    const policy: BudgetPolicy = {
      budget_policy_id: 'bp-1',
      budget_unit: 'USD',
      budget_amount: 100,
      duration: { unit: 'MINUTES', value: 15 },
      target_scope: 'GLOBAL',
      budget_action: 'REJECT',
      created_at: 0,
      last_updated_at: 0,
    };

    expect(formatBudgetPolicySummary(intl, policy)).toBe('$100 / 15 Minutes — Reject');
  });

  test('uses one number format when the app locale has no translations for the labels', () => {
    const untranslatedIntl = createIntl({ locale: 'de-DE', messages: {}, onError: () => {} }, createIntlCache());
    const policy: BudgetPolicy = {
      budget_policy_id: 'bp-2',
      budget_unit: 'USD',
      budget_amount: 1234.5,
      duration: { unit: 'MONTHS', value: 1000 },
      target_scope: 'GLOBAL',
      budget_action: 'ALERT',
      created_at: 0,
      last_updated_at: 0,
    };

    expect(formatBudgetPolicySummary(untranslatedIntl, policy)).toBe('$1.234,5 / 1.000 Months — Alert');
  });
});

describe('with a translated catalog', () => {
  // babel-plugin-formatjs adds the extracted id to each descriptor in Jest, the same as in the build.
  const translatedIntl = createIntl(
    {
      locale: 'fr',
      defaultLocale: 'en',
      messages: {
        [singlePeriodMessages.HOURS!.id!]: 'Toutes les heures',
        [durationUnitMessages.MINUTES.id!]: '{count, plural, one {minute} other {minutes}}',
        [budgetActionMessages.REJECT.id!]: 'Rejeter',
      },
      // The catalog above is partial on purpose; untranslated messages fall back to English.
      onError: () => {},
    },
    createIntlCache(),
  );

  test('shows the translated labels', () => {
    expect(formatDuration(translatedIntl, 1, 'HOURS')).toBe('Toutes les heures');
    expect(formatDuration(translatedIntl, 15, 'MINUTES')).toBe('15 minutes');
    expect(formatOnExceeded(translatedIntl, 'REJECT')).toBe('Rejeter');
  });
});
