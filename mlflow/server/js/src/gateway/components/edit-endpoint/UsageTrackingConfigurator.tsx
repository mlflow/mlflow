import {
  Button,
  ChevronDownIcon,
  ChevronRightIcon,
  Switch,
  Typography,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { useEffect, useState } from 'react';
import { FormattedMessage, useIntl } from 'react-intl';
import type { UsageTrackingMode } from '../../utils/gatewayUtils';

export interface UsageTrackingModeControlProps {
  mode: UsageTrackingMode;
  onChange: (mode: UsageTrackingMode) => void;
  disabled?: boolean;
  compact?: boolean;
}

export const UsageTrackingConfigurator = ({ mode, onChange, disabled, compact }: UsageTrackingModeControlProps) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const [advancedOpen, setAdvancedOpen] = useState(mode === 'metadata_only');
  const enabled = mode !== 'off';

  useEffect(() => {
    if (mode === 'metadata_only') {
      setAdvancedOpen(true);
    }
  }, [mode]);

  return (
    <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.sm }}>
      <Switch
        componentId="mlflow.gateway.usage-tracking.enabled"
        css={{ alignSelf: 'flex-start' }}
        aria-label={intl.formatMessage({
          defaultMessage: 'Usage tracking',
          description: 'Accessible name for the usage tracking mode control',
        })}
        checked={enabled}
        onChange={(checked) => onChange(checked ? 'full' : 'off')}
        disabled={disabled}
      />
      {!compact && (
        <Typography.Text color="secondary">
          <FormattedMessage
            defaultMessage="Log requests as traces to monitor token consumption, latency, and status."
            description="Description of endpoint usage tracking"
          />
        </Typography.Text>
      )}
      {enabled && (
        <div css={{ paddingLeft: theme.spacing.md, borderLeft: `1px solid ${theme.colors.border}` }}>
          <Button
            componentId="mlflow.gateway.usage-tracking.advanced"
            type="tertiary"
            size="small"
            icon={advancedOpen ? <ChevronDownIcon /> : <ChevronRightIcon />}
            aria-expanded={advancedOpen}
            onClick={() => setAdvancedOpen((open) => !open)}
          >
            <FormattedMessage
              defaultMessage="Advanced settings"
              description="Expand advanced usage tracking settings"
            />
          </Button>
          {advancedOpen && (
            <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs, marginTop: theme.spacing.sm }}>
              <Switch
                componentId="mlflow.gateway.usage-tracking.redact-content"
                label={intl.formatMessage({
                  defaultMessage: 'Redact message content',
                  description: 'Usage tracking mode: message content redacted',
                })}
                checked={mode === 'metadata_only'}
                onChange={(checked) => onChange(checked ? 'metadata_only' : 'full')}
                disabled={disabled}
              />
              <Typography.Text color="secondary" css={{ fontSize: theme.typography.fontSizeSm }}>
                <FormattedMessage
                  defaultMessage="Keep usage metadata, but exclude prompts, messages, and model responses from traces. Saved changes may take up to the configured gateway cache lifetime to affect requests. Existing traces are not modified."
                  description="Description of the message content redaction setting"
                />
              </Typography.Text>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
