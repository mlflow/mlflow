import {
  Radio,
  SimpleSelect,
  SimpleSelectOption,
  Typography,
  useDesignSystemTheme,
  type RadioChangeEvent,
} from '@databricks/design-system';
import { useState } from 'react';
import { FormattedMessage, useIntl } from 'react-intl';
import { USAGE_TRACKING_MODES, type UsageTrackingMode } from '../../utils/gatewayUtils';

const useUsageTrackingModeLabels = () => {
  const intl = useIntl();
  return {
    control: intl.formatMessage({
      defaultMessage: 'Usage tracking',
      description: 'Accessible name for the usage tracking mode control',
    }),
    modes: {
      off: intl.formatMessage({ defaultMessage: 'Off', description: 'Usage tracking mode: tracing disabled' }),
      metadata_only: intl.formatMessage({
        defaultMessage: 'Redact message content',
        description: 'Usage tracking mode: message content redacted',
      }),
      full: intl.formatMessage({ defaultMessage: 'Full', description: 'Usage tracking mode: full tracing' }),
    } satisfies Record<UsageTrackingMode, string>,
  };
};

export interface UsageTrackingModeControlProps {
  mode: UsageTrackingMode;
  onChange: (mode: UsageTrackingMode) => void;
  disabled?: boolean;
}

/** Radio group with a description per mode, for forms that save on submit. */
export const UsageTrackingConfigurator = ({ mode, onChange, disabled }: UsageTrackingModeControlProps) => {
  const { theme } = useDesignSystemTheme();
  const labels = useUsageTrackingModeLabels();
  // Unique per instance so two mounted forms' radio groups don't share a native group
  const [name] = useState(() => `usage-tracking-mode-${Math.random().toString(36).slice(2, 9)}`);

  const descriptions = {
    off: (
      <FormattedMessage
        defaultMessage="Requests to this endpoint are not logged as traces."
        description="Description for tracing off mode"
      />
    ),
    metadata_only: (
      <FormattedMessage
        defaultMessage="Requests are logged as traces with usage metadata such as token consumption, latency, and status. Prompts, messages, and model responses are redacted."
        description="Description for redacted message content tracing mode"
      />
    ),
    full: (
      <FormattedMessage
        defaultMessage="Requests are logged as traces with complete request and response content. This allows you to monitor usage, debug issues, and analyze performance."
        description="Description for full tracing mode"
      />
    ),
  } satisfies Record<UsageTrackingMode, React.ReactNode>;

  return (
    <Radio.Group
      componentId="mlflow.gateway.create-endpoint.usage-tracking.mode"
      name={name}
      aria-label={labels.control}
      value={mode}
      onChange={(e: RadioChangeEvent) => onChange(e.target.value as UsageTrackingMode)}
      disabled={disabled}
      layout="vertical"
      css={{ width: '100%', '& label': { alignItems: 'flex-start' } }}
    >
      {USAGE_TRACKING_MODES.map((value) => (
        // Descriptions live inside each radio's label so they are announced with the option
        // and clicking them selects it.
        <Radio key={value} value={value}>
          <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs, width: '100%' }}>
            {labels.modes[value]}
            <Typography.Text color="secondary" css={{ fontSize: theme.typography.fontSizeSm }}>
              {descriptions[value]}
            </Typography.Text>
          </div>
        </Radio>
      ))}
    </Radio.Group>
  );
};

/**
 * Compact select for places that save on every change (e.g. the edit sidebar). Not a radio
 * group: arrow-key navigation through radios would save each mode it passes on the way.
 */
export const UsageTrackingModeSelect = ({ mode, onChange, disabled }: UsageTrackingModeControlProps) => {
  const labels = useUsageTrackingModeLabels();
  return (
    <SimpleSelect
      id="mlflow.gateway.edit-endpoint.usage-tracking.mode"
      componentId="mlflow.gateway.edit-endpoint.usage-tracking.mode"
      aria-label={labels.control}
      value={mode}
      onChange={({ target }) => onChange(target.value as UsageTrackingMode)}
      disabled={disabled}
    >
      {USAGE_TRACKING_MODES.map((value) => (
        <SimpleSelectOption key={value} value={value}>
          {labels.modes[value]}
        </SimpleSelectOption>
      ))}
    </SimpleSelect>
  );
};
