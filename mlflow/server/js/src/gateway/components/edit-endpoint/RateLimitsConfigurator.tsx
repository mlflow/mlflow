import {
  Alert,
  Button,
  FormUI,
  Input,
  PlusIcon,
  SimpleSelect,
  SimpleSelectOption,
  TrashIcon,
  Typography,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';
import type { GatewayRateLimit, GatewayRateLimitConfig, RateLimitKey, RateLimitRenewalPeriod } from '../../types';

export interface RateLimitFormRow {
  key: RateLimitKey;
  renewal_period: RateLimitRenewalPeriod;
  // Kept as raw input string so clearing the input isn't prematurely coerced to 0.
  requests: string;
}

export const MAX_RATE_LIMITS = 4;

const RATE_LIMIT_COMBINATIONS: Array<{ key: RateLimitKey; renewal_period: RateLimitRenewalPeriod }> = [
  { key: 'SERVICE', renewal_period: 'MINUTE' },
  { key: 'USER_DEFAULT', renewal_period: 'MINUTE' },
  { key: 'SERVICE', renewal_period: 'HOUR' },
  { key: 'USER_DEFAULT', renewal_period: 'HOUR' },
];

export const isValidRateLimitRequests = (value: string): boolean => {
  const trimmed = value.trim();
  if (!/^\d+$/.test(trimmed)) return false;
  const parsed = Number(trimmed);
  return Number.isSafeInteger(parsed) && parsed >= 0;
};

export interface RateLimitValidationResult {
  isValid: boolean;
  hasDuplicates: boolean;
  hasInvalidRequests: boolean;
  hasZeroLimit: boolean;
  duplicateIndices: Set<number>;
}

export const validateRateLimitRows = (rows: RateLimitFormRow[]): RateLimitValidationResult => {
  const seen = new Map<string, number>();
  const duplicateIndices = new Set<number>();
  let hasInvalidRequests = false;
  let hasZeroLimit = false;

  rows.forEach((row, index) => {
    const pairKey = `${row.key}:${row.renewal_period}`;
    const prev = seen.get(pairKey);
    if (prev !== undefined) {
      duplicateIndices.add(prev);
      duplicateIndices.add(index);
    } else {
      seen.set(pairKey, index);
    }
    if (!isValidRateLimitRequests(row.requests)) {
      hasInvalidRequests = true;
    } else if (Number(row.requests.trim()) === 0) {
      hasZeroLimit = true;
    }
  });

  const hasDuplicates = duplicateIndices.size > 0;
  return {
    isValid: !hasDuplicates && !hasInvalidRequests && rows.length <= MAX_RATE_LIMITS,
    hasDuplicates,
    hasInvalidRequests,
    hasZeroLimit,
    duplicateIndices,
  };
};

export const toRateLimitFormRows = (config?: GatewayRateLimitConfig): RateLimitFormRow[] =>
  (config?.rate_limits ?? []).map((limit) => ({
    key: limit.key,
    renewal_period: limit.renewal_period,
    requests: String(limit.requests),
  }));

export const toGatewayRateLimitConfig = (rows: RateLimitFormRow[]): GatewayRateLimitConfig => ({
  rate_limits: rows.map((row) => ({
    key: row.key,
    renewal_period: row.renewal_period,
    requests: Number(row.requests.trim()),
  })),
});

export const areRateLimitsEqual = (rows: RateLimitFormRow[], config?: GatewayRateLimitConfig): boolean => {
  const existing: GatewayRateLimit[] = config?.rate_limits ?? [];
  if (rows.length !== existing.length) return false;
  return rows.every((row, index) => {
    const target = existing[index];
    return (
      row.key === target.key &&
      row.renewal_period === target.renewal_period &&
      isValidRateLimitRequests(row.requests) &&
      Number(row.requests.trim()) === target.requests
    );
  });
};

type ComponentIds = 'mlflow.gateway.edit-endpoint.rate-limits' | 'mlflow.gateway.create-endpoint.rate-limits';

export interface RateLimitsConfiguratorProps {
  value: RateLimitFormRow[];
  onChange: (value: RateLimitFormRow[]) => void;
  componentId?: ComponentIds;
  disabled?: boolean;
}

export const RateLimitsConfigurator = ({
  value,
  onChange,
  componentId = 'mlflow.gateway.edit-endpoint.rate-limits',
  disabled = false,
}: RateLimitsConfiguratorProps) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const validation = validateRateLimitRows(value);

  const handleAdd = () => {
    if (value.length >= MAX_RATE_LIMITS) return;
    const usedPairs = new Set(value.map((r) => `${r.key}:${r.renewal_period}`));
    const nextPair =
      RATE_LIMIT_COMBINATIONS.find((combo) => !usedPairs.has(`${combo.key}:${combo.renewal_period}`)) ??
      RATE_LIMIT_COMBINATIONS[0];
    onChange([
      ...value,
      {
        key: nextPair.key,
        renewal_period: nextPair.renewal_period,
        requests: '60',
      },
    ]);
  };

  const handleUpdate = (index: number, patch: Partial<RateLimitFormRow>) => {
    onChange(value.map((row, idx) => (idx === index ? { ...row, ...patch } : row)));
  };

  const handleRemove = (index: number) => {
    onChange(value.filter((_, idx) => idx !== index));
  };

  return (
    <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.sm }}>
      <Typography.Text color="secondary" css={{ fontSize: theme.typography.fontSizeSm }}>
        <FormattedMessage
          defaultMessage="Cap request counts per minute or hour across all callers or per individual caller. Configure up to 4 rules (one per scope and renewal period)."
          description="Helper description for gateway endpoint request rate limits"
        />
      </Typography.Text>

      {value.length === 0 ? (
        <Typography.Text color="secondary" css={{ fontSize: theme.typography.fontSizeSm }}>
          <FormattedMessage
            defaultMessage="No rate limits configured. Requests are unlimited unless capped by a budget policy."
            description="Empty state text when no rate limits are configured on a gateway endpoint"
          />
        </Typography.Text>
      ) : (
        <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.sm }}>
          {value.map((row, index) => {
            const isDuplicate = validation.duplicateIndices.has(index);
            const isInvalidRequests = !isValidRateLimitRequests(row.requests);
            return (
              <div
                key={index}
                css={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: theme.spacing.sm,
                  flexWrap: 'wrap',
                }}
              >
                <div css={{ flexShrink: 0 }}>
                  <SimpleSelect
                    id={`${componentId}.scope.${index}`}
                    componentId={`${componentId}.scope`}
                    label={intl.formatMessage({
                      defaultMessage: 'Scope',
                      description: 'Accessible label for rate limit scope selector',
                    })}
                    value={row.key}
                    disabled={disabled}
                    validationState={isDuplicate ? 'error' : undefined}
                    onChange={({ target }) => handleUpdate(index, { key: target.value as RateLimitKey })}
                  >
                    <SimpleSelectOption value="SERVICE">
                      {intl.formatMessage({
                        defaultMessage: 'All callers',
                        description: 'Rate limit scope label for SERVICE (shared across all callers)',
                      })}
                    </SimpleSelectOption>
                    <SimpleSelectOption value="USER_DEFAULT">
                      {intl.formatMessage({
                        defaultMessage: 'Per caller',
                        description: 'Rate limit scope label for USER_DEFAULT (independent per caller)',
                      })}
                    </SimpleSelectOption>
                  </SimpleSelect>
                </div>

                <div css={{ width: theme.spacing.lg * 3.5 }}>
                  <Input
                    componentId={`${componentId}.requests`}
                    aria-label={intl.formatMessage({
                      defaultMessage: 'Requests',
                      description: 'Accessible label for maximum requests input in rate limit rule',
                    })}
                    type="number"
                    min={0}
                    step={1}
                    disabled={disabled}
                    value={row.requests}
                    validationState={isInvalidRequests ? 'error' : undefined}
                    onChange={(e) => handleUpdate(index, { requests: e.target.value })}
                    placeholder={intl.formatMessage({
                      defaultMessage: 'Requests',
                      description: 'Placeholder for maximum requests per window input',
                    })}
                  />
                </div>

                <div css={{ flexShrink: 0 }}>
                  <SimpleSelect
                    id={`${componentId}.period.${index}`}
                    componentId={`${componentId}.period`}
                    label={intl.formatMessage({
                      defaultMessage: 'Renewal period',
                      description: 'Accessible label for rate limit renewal period selector',
                    })}
                    value={row.renewal_period}
                    disabled={disabled}
                    validationState={isDuplicate ? 'error' : undefined}
                    onChange={({ target }) =>
                      handleUpdate(index, { renewal_period: target.value as RateLimitRenewalPeriod })
                    }
                  >
                    <SimpleSelectOption value="MINUTE">
                      {intl.formatMessage({
                        defaultMessage: 'Per minute',
                        description: 'Rate limit renewal period option for MINUTE',
                      })}
                    </SimpleSelectOption>
                    <SimpleSelectOption value="HOUR">
                      {intl.formatMessage({
                        defaultMessage: 'Per hour',
                        description: 'Rate limit renewal period option for HOUR',
                      })}
                    </SimpleSelectOption>
                  </SimpleSelect>
                </div>

                <Button
                  componentId={`${componentId}.remove`}
                  type="tertiary"
                  icon={<TrashIcon />}
                  disabled={disabled}
                  onClick={() => handleRemove(index)}
                  aria-label={intl.formatMessage({
                    defaultMessage: 'Remove rate limit',
                    description: 'Accessible label for remove rate limit button',
                  })}
                />
              </div>
            );
          })}
        </div>
      )}

      {validation.hasDuplicates && (
        <FormUI.Message
          type="error"
          message={intl.formatMessage({
            defaultMessage: 'Duplicate rate limit: each scope and renewal period pair can only be configured once.',
            description: 'Validation error shown when two rate limit rows share the same scope and renewal period',
          })}
        />
      )}

      {validation.hasInvalidRequests && (
        <FormUI.Message
          type="error"
          message={intl.formatMessage({
            defaultMessage: 'Requests must be a whole number of 0 or greater.',
            description: 'Validation error shown when rate limit requests input is invalid',
          })}
        />
      )}

      {validation.hasZeroLimit && (
        <Alert
          componentId={`${componentId}.zero-warning`}
          type="warning"
          closable={false}
          message={intl.formatMessage({
            defaultMessage: 'A limit of 0 requests blocks all traffic to this endpoint.',
            description: 'Warning shown when a rate limit rule is set to 0 requests',
          })}
        />
      )}

      <div>
        <Button
          componentId={`${componentId}.add`}
          icon={<PlusIcon />}
          disabled={disabled || value.length >= MAX_RATE_LIMITS}
          onClick={handleAdd}
        >
          <FormattedMessage defaultMessage="Add rate limit" description="Button to add a new rate limit rule" />
        </Button>
      </div>
    </div>
  );
};
