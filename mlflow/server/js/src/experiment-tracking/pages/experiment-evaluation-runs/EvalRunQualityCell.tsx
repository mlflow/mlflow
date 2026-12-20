import {
  Button,
  CheckCircleIcon,
  PencilIcon,
  Tooltip,
  Typography,
  WarningIcon,
  XCircleIcon,
} from '@databricks/design-system';
import { defineMessage, useIntl, type MessageDescriptor } from 'react-intl';
import {
  doesMetricValueMeetQualityRule,
  EvalRunQualityComparator,
  EvalRunQualityOutcome,
  type EvalRunQualityResult,
  type EvalRunQualityRule,
} from './EvalRunQualityCriteria';
import { formatEvalRunsNumericValue } from './ExperimentEvaluationRunsNumberFormat';

const EVAL_RUN_QUALITY_OUTCOME_LABELS: Record<EvalRunQualityOutcome, MessageDescriptor> = {
  [EvalRunQualityOutcome.NOT_CONFIGURED]: defineMessage({
    defaultMessage: 'Not set',
    description: 'Quality criteria have not been set',
  }),
  [EvalRunQualityOutcome.PASSES]: defineMessage({
    defaultMessage: 'Meets all quality criteria',
    description: 'Accessible label for an evaluation run that meets all quality criteria',
  }),
  [EvalRunQualityOutcome.FAILS]: defineMessage({
    defaultMessage: 'Does not meet quality criteria',
    description: 'Accessible label for an evaluation run that does not meet all quality criteria',
  }),
  [EvalRunQualityOutcome.INCOMPLETE]: defineMessage({
    defaultMessage: 'Missing metric values',
    description: 'Accessible label for an evaluation run missing values for selected metrics',
  }),
};

const EVAL_RUN_METRIC_QUALITY_LABELS = {
  [EvalRunQualityOutcome.PASSES]: defineMessage({
    defaultMessage: 'Meets target',
    description: 'An evaluation run metric meets its quality target',
  }),
  [EvalRunQualityOutcome.FAILS]: defineMessage({
    defaultMessage: 'Misses target',
    description: 'An evaluation run metric misses its quality target',
  }),
  [EvalRunQualityOutcome.INCOMPLETE]: defineMessage({
    defaultMessage: 'Missing value',
    description: 'An evaluation run metric has a quality target and no value',
  }),
};

const qualityIcons = {
  [EvalRunQualityOutcome.PASSES]: <CheckCircleIcon color="success" />,
  [EvalRunQualityOutcome.FAILS]: <XCircleIcon color="danger" />,
  [EvalRunQualityOutcome.INCOMPLETE]: <WarningIcon css={{ color: 'var(--db-text-subtle)' }} />,
};

export const EvalRunQualityCell = ({ result, onEdit }: { result: EvalRunQualityResult; onEdit?: () => void }) => {
  const intl = useIntl();
  const { outcome, failedMetricKeys, missingMetricKeys } = result;
  const label = intl.formatMessage(EVAL_RUN_QUALITY_OUTCOME_LABELS[outcome]);

  const metricKeys = outcome === EvalRunQualityOutcome.FAILS ? failedMetricKeys : missingMetricKeys;
  const metricList = intl.formatList(metricKeys.slice(0, 3), { type: 'conjunction' });
  const description = metricKeys.length
    ? intl.formatMessage(
        {
          defaultMessage: '{status}: {metrics}{remaining, plural, =0 {} other { and # more}}',
          description: 'Quality status and a list of the metrics that failed their criteria or are missing',
        },
        { status: label, metrics: metricList, remaining: Math.max(0, metricKeys.length - 3) },
      )
    : label;
  const isConfigured = outcome !== EvalRunQualityOutcome.NOT_CONFIGURED;
  const status = isConfigured ? qualityIcons[outcome] : <Typography.Text color="secondary">{label}</Typography.Text>;

  if (onEdit) {
    return (
      <Tooltip componentId="mlflow.eval-runs.quality-status.edit-tooltip" content={description}>
        <Button
          type="tertiary"
          size="small"
          componentId="mlflow.eval-runs.quality-status.edit"
          endIcon={<PencilIcon />}
          aria-label={intl.formatMessage(
            {
              defaultMessage: 'Edit quality criteria: {status}',
              description: 'Accessible label for editing an evaluation run’s quality criteria',
            },
            { status: description },
          )}
          onClick={(event) => {
            event.stopPropagation();
            onEdit();
          }}
        >
          {status}
        </Button>
      </Tooltip>
    );
  }
  if (!isConfigured) return status;
  return (
    <Tooltip componentId="mlflow.eval-runs.quality-status.tooltip" content={description}>
      <span role="img" aria-label={description} css={{ display: 'inline-flex' }}>
        <span css={{ display: 'inline-flex' }} aria-hidden="true">
          {qualityIcons[outcome]}
        </span>
      </span>
    </Tooltip>
  );
};

export const EvalRunMetricQualityValue = ({ rule, value }: { rule: EvalRunQualityRule; value?: number }) => {
  const intl = useIntl();
  const hasValue = value !== undefined && Number.isFinite(value);
  const outcome = hasValue
    ? doesMetricValueMeetQualityRule(value, rule)
      ? EvalRunQualityOutcome.PASSES
      : EvalRunQualityOutcome.FAILS
    : EvalRunQualityOutcome.INCOMPLETE;
  const description = intl.formatMessage(
    {
      defaultMessage: '{status}. Value: {value}. Target: {operator} {target}.',
      description: 'Current value and the target for an evaluation run metric with a quality criterion',
    },
    {
      status: intl.formatMessage(EVAL_RUN_METRIC_QUALITY_LABELS[outcome]),
      value: hasValue ? String(value) : '—',
      operator: rule.comparator === EvalRunQualityComparator.GREATER_THAN_OR_EQUAL ? '≥' : '≤',
      target: String(rule.threshold),
    },
  );

  return (
    <Tooltip componentId="mlflow.eval-runs.quality-metric.tooltip" content={description}>
      <span role="img" aria-label={description} css={{ display: 'inline-flex', alignItems: 'center' }}>
        <span aria-hidden="true" css={{ display: 'inline-flex', alignItems: 'center', gap: 'var(--db-space-1)' }}>
          {qualityIcons[outcome]}
          <span>{hasValue ? formatEvalRunsNumericValue(value) : '—'}</span>
        </span>
      </span>
    </Tooltip>
  );
};
