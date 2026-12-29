import {
  BracketsErrorIcon,
  CheckCircleIcon,
  CodeIcon,
  Tabs,
  Typography,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { defineMessages, FormattedMessage, useIntl } from 'react-intl';

const labels = defineMessages({
  detect: {
    defaultMessage: 'Detect',
    description: 'Experiment issues tab > Intro preview > Detect phase tab',
  },
  fix: {
    defaultMessage: 'Fix',
    description: 'Experiment issues tab > Intro preview > Fix phase tab',
  },
  monitor: {
    defaultMessage: 'Stay fixed',
    description: 'Experiment issues tab > Intro preview > Monitor for recurrence phase tab',
  },
});

const phases = [
  {
    value: 'detect',
    Icon: BracketsErrorIcon,
    title: (
      <FormattedMessage
        defaultMessage="Availability searches time out"
        description="Experiment issues tab > Example issue found in traces"
      />
    ),
    detail: (
      <FormattedMessage
        defaultMessage="Issue detection groups repeated tool failures and shows traces with examples."
        description="Experiment issues tab > Intro preview > Detect phase"
      />
    ),
  },
  {
    value: 'fix',
    Icon: CodeIcon,
    title: (
      <FormattedMessage
        defaultMessage="Add a timeout to availability searches"
        description="Experiment issues tab > Example fix for a repeated tool failure"
      />
    ),
    detail: (
      <FormattedMessage
        defaultMessage="Review the evidence and copy the suggested fix prompt into your coding agent."
        description="Experiment issues tab > Intro preview > Fix phase"
      />
    ),
  },
  {
    value: 'monitor',
    Icon: CheckCircleIcon,
    title: (
      <FormattedMessage
        defaultMessage="No timeouts in the latest scan"
        description="Experiment issues tab > Example of a repeated failure no longer detected"
      />
    ),
    detail: (
      <FormattedMessage
        defaultMessage="After you ship the fix, mark the issue resolved. Run detection again to watch for recurrence."
        description="Experiment issues tab > Intro preview > Monitor for recurrence phase"
      />
    ),
  },
] as const;

export const IssueDetectionIntroPreview = () => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  return (
    <Tabs.Root
      componentId="mlflow.experiment-issues.intro-preview"
      defaultValue="detect"
      css={{ width: theme.responsive.breakpoints.sm, maxWidth: '100%', marginBottom: theme.spacing.lg }}
    >
      <Tabs.List
        aria-label={intl.formatMessage({
          defaultMessage: 'Example issue detection workflow',
          description: 'Experiment issues tab > Accessible label for the intro preview phases',
        })}
        css={{ justifyContent: 'center' }}
      >
        {phases.map(({ value }) => (
          <Tabs.Trigger key={value} value={value}>
            {intl.formatMessage(labels[value])}
          </Tabs.Trigger>
        ))}
      </Tabs.List>
      {phases.map(({ value, Icon, title, detail }) => (
        <Tabs.Content key={value} value={value}>
          <div
            css={{
              display: 'flex',
              gap: theme.spacing.md,
              alignItems: 'flex-start',
              padding: theme.spacing.lg,
              marginTop: theme.spacing.sm,
              borderRadius: theme.borders.borderRadiusMd,
              border: `1px solid ${theme.colors.borderDecorative}`,
              backgroundColor: theme.colors.backgroundSecondary,
              textAlign: 'start',
              minHeight: 84,
            }}
          >
            <Icon css={{ flexShrink: 0, color: theme.colors.textSecondary }} aria-hidden />
            <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs }}>
              <Typography.Hint>
                <FormattedMessage
                  defaultMessage="Example"
                  description="Experiment issues tab > Identifies a fictional example in the first-run preview"
                />
              </Typography.Hint>
              <Typography.Text bold>{title}</Typography.Text>
              <Typography.Text color="secondary">{detail}</Typography.Text>
            </div>
          </div>
        </Tabs.Content>
      ))}
    </Tabs.Root>
  );
};
