import { defineMessages, type IntlShape, type MessageDescriptor } from 'react-intl';
import type { BudgetAction, BudgetPolicy, BudgetUnit, DurationUnit } from '../../types';

/** Unit names, shared by the reset period selector and the policy list so their translations can't drift apart. */
export const durationUnitMessages: Record<DurationUnit, MessageDescriptor> = defineMessages({
  MINUTES: {
    defaultMessage: '{count, plural, one {Minute} other {Minutes}}',
    description:
      'Budget reset period unit. It follows a number in both places it appears: the unit selector next to the length input, and the budget policy list, for example "15 Minutes"',
  },
  HOURS: {
    defaultMessage: '{count, plural, one {Hour} other {Hours}}',
    description:
      'Budget reset period unit. It follows a number in both places it appears: the unit selector next to the length input, and the budget policy list, for example "6 Hours"',
  },
  DAYS: {
    defaultMessage: '{count, plural, one {Day} other {Days}}',
    description:
      'Budget reset period unit. It follows a number in both places it appears: the unit selector next to the length input, and the budget policy list, for example "2 Days"',
  },
  WEEKS: {
    defaultMessage: '{count, plural, one {Week} other {Weeks}}',
    description:
      'Budget reset period unit. It follows a number in both places it appears: the unit selector next to the length input, and the budget policy list, for example "2 Weeks"',
  },
  MONTHS: {
    defaultMessage: '{count, plural, one {Month} other {Months}}',
    description:
      'Budget reset period unit. It follows a number in both places it appears: the unit selector next to the length input, and the budget policy list, for example "3 Months"',
  },
});

export const singlePeriodMessages: Partial<Record<DurationUnit, MessageDescriptor>> = defineMessages({
  HOURS: { defaultMessage: 'Hourly', description: 'Budget reset period of 1 hour' },
  DAYS: { defaultMessage: 'Daily', description: 'Budget reset period of 1 day' },
  WEEKS: { defaultMessage: 'Weekly', description: 'Budget reset period of 1 week' },
  MONTHS: { defaultMessage: 'Monthly', description: 'Budget reset period of 1 month' },
});

export const budgetActionMessages: Record<BudgetAction, MessageDescriptor> = defineMessages({
  ALERT: { defaultMessage: 'Alert', description: 'Budget policy action that sends a webhook alert' },
  REJECT: { defaultMessage: 'Reject', description: 'Budget policy action that rejects requests' },
});

/** Options of the "On exceeded" selector, shared by the create and edit budget policy dialogs. */
export const budgetActionOptionMessages: Record<BudgetAction, MessageDescriptor> = defineMessages({
  ALERT: {
    defaultMessage: 'Alert',
    description: 'Option of the budget policy "On exceeded" selector that sends a webhook alert',
  },
  REJECT: {
    defaultMessage: 'Reject requests',
    description: 'Option of the budget policy "On exceeded" selector that rejects requests',
  },
});

export function formatBudgetAmount(
  intl: IntlShape,
  amount: number,
  budgetUnit: BudgetUnit,
  digits: number = 2,
): string {
  if (budgetUnit === 'USD') {
    return `$${intl.formatNumber(amount, { maximumFractionDigits: digits })}`;
  }
  return `${amount}`;
}

// A unit or action added by a newer server has no message in an older bundle. The formatters below show
// the raw value for it, because `intl.formatMessage(undefined)` throws and would break the whole list.

export function formatDuration(intl: IntlShape, value: number, unit: DurationUnit): string {
  const singlePeriodMessage = value === 1 ? singlePeriodMessages[unit] : undefined;
  if (singlePeriodMessage) {
    return intl.formatMessage(singlePeriodMessage);
  }
  const unitMessage: MessageDescriptor | undefined = durationUnitMessages[unit];
  return intl.formatMessage(
    {
      defaultMessage: '{count} {unit}',
      description: 'Budget reset period as a formatted length and a unit, for example "15 Minutes"',
    },
    {
      // Not `{count, number}`: formatjs formats an untranslated message in the default locale, so the length
      // would not match the amount and dates, which `intl.formatNumber` and `formatDate` give in the app locale.
      count: intl.formatNumber(value),
      unit: unitMessage ? intl.formatMessage(unitMessage, { count: value }) : unit,
    },
  );
}

export function formatOnExceeded(intl: IntlShape, action: BudgetAction): string {
  const actionMessage: MessageDescriptor | undefined = budgetActionMessages[action];
  return actionMessage ? intl.formatMessage(actionMessage) : action;
}

export function formatBudgetPolicySummary(intl: IntlShape, policy: BudgetPolicy): string {
  return intl.formatMessage(
    {
      defaultMessage: '{amount} / {duration} — {action}',
      description: 'One-line budget policy summary, for example "$100 / Monthly — Reject"',
    },
    {
      amount: formatBudgetAmount(intl, policy.budget_amount, policy.budget_unit),
      duration: formatDuration(intl, policy.duration.value, policy.duration.unit),
      action: formatOnExceeded(intl, policy.budget_action),
    },
  );
}
