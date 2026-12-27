import {
  Button,
  CheckCircleIcon,
  ChevronDownIcon,
  Popover,
  Typography,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';
import { useHasExperimentIssues } from './useExperimentIssues';

export const ExperimentIssuesNextSteps = ({
  experimentId,
  onOpenSchedule,
  onFilterOpenIssues,
}: {
  experimentId: string;
  onOpenSchedule?: () => void;
  onFilterOpenIssues: () => void;
}) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const resolved = useHasExperimentIssues(experimentId, true, 'resolved');
  if (!resolved.isSuccess || resolved.data.issues?.length) {
    return null;
  }
  const checklistLabel = intl.formatMessage({
    defaultMessage: 'Next steps',
    description: 'Experiment issues tab > Setup checklist title',
  });

  return (
    <Popover.Root componentId="mlflow.experiment-issues.next-steps">
      <Popover.Trigger asChild>
        <Button componentId="mlflow.experiment-issues.next-steps.trigger" endIcon={<ChevronDownIcon />}>
          {checklistLabel}
        </Button>
      </Popover.Trigger>
      <Popover.Content align="end" aria-label={checklistLabel} css={{ maxWidth: 360 }}>
        <Typography.Text bold>{checklistLabel}</Typography.Text>
        <ol css={{ paddingInlineStart: theme.spacing.lg, marginBottom: 0 }}>
          <li css={{ marginBottom: theme.spacing.md }}>
            <div css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.xs }}>
              <CheckCircleIcon css={{ color: theme.colors.textValidationSuccess }} aria-hidden />
              <Typography.Text bold>
                <FormattedMessage
                  defaultMessage="First detection complete"
                  description="Experiment issues tab > Completed first detection step"
                />
              </Typography.Text>
            </div>
            {onOpenSchedule && (
              <Popover.Close asChild>
                <Button
                  componentId="mlflow.experiment-issues.next-steps.schedule"
                  type="tertiary"
                  onClick={onOpenSchedule}
                >
                  <FormattedMessage
                    defaultMessage="Set a schedule"
                    description="Experiment issues tab > Open the detection schedule from the checklist"
                  />
                </Button>
              </Popover.Close>
            )}
          </li>
          <li>
            <Typography.Text bold>
              <FormattedMessage
                defaultMessage="Resolve an issue"
                description="Experiment issues tab > Resolve an issue checklist step"
              />
            </Typography.Text>
            <Typography.Paragraph color="secondary">
              <FormattedMessage
                defaultMessage="Mark an issue resolved after you ship a fix. If the problem returns, detection reports it as a new issue."
                description="Experiment issues tab > How to complete the resolution step"
              />
            </Typography.Paragraph>
            <Popover.Close asChild>
              <Button
                componentId="mlflow.experiment-issues.next-steps.open-issues"
                size="small"
                onClick={onFilterOpenIssues}
              >
                <FormattedMessage
                  defaultMessage="Filter to open issues"
                  description="Experiment issues tab > Filter the issue list to open status from the checklist"
                />
              </Button>
            </Popover.Close>
          </li>
        </ol>
      </Popover.Content>
    </Popover.Root>
  );
};
