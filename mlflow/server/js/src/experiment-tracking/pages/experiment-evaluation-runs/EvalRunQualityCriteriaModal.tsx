import {
  Alert,
  Button,
  DangerModal,
  FormUI,
  Input,
  Modal,
  PlusIcon,
  SimpleSelect,
  SimpleSelectOption,
  TrashIcon,
  Typography,
} from '@databricks/design-system';
import { useState } from 'react';
import { defineMessage, FormattedMessage, useIntl } from 'react-intl';
import type { RunEntity } from '../../types';
import { getUUID } from '../../../common/utils/ActionUtils';
import { ErrorWrapper } from '../../../common/utils/ErrorWrapper';
import {
  EvalRunQualityComparator,
  getEvalRunQualityCriteria,
  getEvalRunQualityMetricKeys,
  type EvalRunQualityCriteria,
  type EvalRunQualityRule,
} from './EvalRunQualityCriteria';
import { useSetEvalRunQualityCriteria } from './hooks/useSetEvalRunQualityCriteria';

interface DraftRule extends Omit<EvalRunQualityRule, 'threshold'> {
  id: string;
  threshold: string;
}

const clearCriteriaMessage = defineMessage({
  defaultMessage: 'Clear criteria',
  description: 'Button to clear all run quality criteria',
});

const createRule = (metricKey: string): DraftRule => ({
  id: getUUID(),
  metricKey,
  comparator: EvalRunQualityComparator.GREATER_THAN_OR_EQUAL,
  threshold: '0.9',
});

export const EvalRunQualityCriteriaModal = ({ run, onClose }: { run: RunEntity; onClose: () => void }) => {
  const intl = useIntl();
  const criteria = getEvalRunQualityCriteria(run);
  const metricKeys = getEvalRunQualityMetricKeys([run], criteria);
  const [showClearConfirmation, setShowClearConfirmation] = useState(false);
  const [rules, setRules] = useState<DraftRule[]>(
    () =>
      criteria?.rules.map((rule) => ({ ...rule, id: getUUID(), threshold: String(rule.threshold) })) ??
      (metricKeys.length ? [createRule(metricKeys[0])] : []),
  );
  const { mutateAsync, isLoading, error, reset } = useSetEvalRunQualityCriteria(
    run.info.experimentId,
    run.info.runUuid,
  );
  const selectedKeys = new Set(rules.map((rule) => rule.metricKey));
  const unselectedKeys = metricKeys.filter((key) => !selectedKeys.has(key));
  const canSave =
    rules.length > 0 && rules.every((rule) => rule.threshold.trim() && Number.isFinite(Number(rule.threshold)));
  const updateRule = (index: number, next: DraftRule) =>
    setRules((current) => current.map((rule, ruleIndex) => (ruleIndex === index ? next : rule)));

  const save = async (nextCriteria?: EvalRunQualityCriteria) => {
    if (isLoading) return;
    try {
      await mutateAsync(nextCriteria);
      onClose();
    } catch {
      // Keep the input and show the mutation error so the user can retry.
    }
  };

  const errorAlert = error ? (
    <Alert
      componentId="mlflow.eval-runs.quality-criteria.error"
      type="error"
      closable={false}
      message={
        (error instanceof ErrorWrapper
          ? error.getMessageField()
          : error instanceof Error
            ? error.message
            : undefined) ||
        intl.formatMessage({
          defaultMessage: 'Could not update quality criteria. Try again.',
          description: 'Fallback error shown when the quality criteria mutation fails',
        })
      }
    />
  ) : null;

  if (showClearConfirmation) {
    return (
      <DangerModal
        componentId="mlflow.eval-runs.quality-criteria.clear-confirmation"
        visible
        title={intl.formatMessage({
          defaultMessage: 'Clear quality criteria?',
          description: 'Title for confirming that all run quality criteria should be cleared',
        })}
        okText={intl.formatMessage(clearCriteriaMessage)}
        okButtonProps={{ loading: isLoading }}
        cancelButtonProps={{ disabled: isLoading }}
        onOk={() => save()}
        onCancel={() => {
          if (!isLoading) {
            reset();
            setShowClearConfirmation(false);
          }
        }}
      >
        <FormattedMessage
          defaultMessage="This removes the criteria for {runName}. The run keeps its metric values."
          description="Explanation of clearing the quality criteria for one evaluation run"
          values={{ runName: run.info.runName }}
        />
        {errorAlert}
      </DangerModal>
    );
  }

  return (
    <Modal
      componentId="mlflow.eval-runs.quality-criteria.modal"
      visible
      title={intl.formatMessage({
        defaultMessage: 'Define run quality criteria',
        description: 'Title for the evaluation run quality criteria editor',
      })}
      onCancel={isLoading ? undefined : onClose}
      footer={null}
      size="wide"
    >
      <form
        onSubmit={(event) => {
          event.preventDefault();
          if (canSave) {
            void save({
              rules: rules.map(({ metricKey, comparator, threshold }) => ({
                metricKey,
                comparator,
                threshold: Number(threshold),
              })),
            });
          }
        }}
        css={{ display: 'flex', flexDirection: 'column', gap: 'var(--db-space-3)' }}
      >
        <Typography.Paragraph color="secondary">
          <FormattedMessage
            defaultMessage="{runName} meets its quality criteria when every rule passes. Enter a raw metric value, such as 0.9 for a 90% pass rate."
            description="Explanation of evaluation run quality criteria and numeric targets"
            values={{ runName: run.info.runName }}
          />
        </Typography.Paragraph>
        {rules.map((rule, index) => (
          <div
            key={rule.id}
            css={{
              display: 'grid',
              gridTemplateColumns: 'minmax(0, 2fr) minmax(0, 1fr) minmax(0, 1fr) auto',
              gap: 'var(--db-space-2)',
              alignItems: 'end',
            }}
          >
            <div>
              <FormUI.Label htmlFor={`quality-criteria-metric-${index}`}>
                <FormattedMessage defaultMessage="Metric" description="Label for a quality rule metric" />
              </FormUI.Label>
              <SimpleSelect
                componentId="mlflow.eval-runs.quality-criteria.metric"
                id={`quality-criteria-metric-${index}`}
                css={{ width: '100%' }}
                value={rule.metricKey}
                disabled={isLoading}
                onChange={(event) => updateRule(index, { ...rule, metricKey: event.target.value })}
              >
                {[rule.metricKey, ...unselectedKeys].sort().map((metricKey) => (
                  <SimpleSelectOption key={metricKey} value={metricKey}>
                    {metricKey}
                  </SimpleSelectOption>
                ))}
              </SimpleSelect>
            </div>
            <div>
              <FormUI.Label htmlFor={`quality-criteria-operator-${index}`}>
                <FormattedMessage defaultMessage="Passes when" description="Label for a quality rule comparator" />
              </FormUI.Label>
              <SimpleSelect
                componentId="mlflow.eval-runs.quality-criteria.comparator"
                id={`quality-criteria-operator-${index}`}
                css={{ width: '100%' }}
                value={rule.comparator}
                disabled={isLoading}
                onChange={(event) =>
                  updateRule(index, { ...rule, comparator: event.target.value as EvalRunQualityComparator })
                }
              >
                <SimpleSelectOption value={EvalRunQualityComparator.GREATER_THAN_OR_EQUAL}>
                  <FormattedMessage defaultMessage="≥" description="Greater-than-or-equal quality rule comparator" />
                </SimpleSelectOption>
                <SimpleSelectOption value={EvalRunQualityComparator.LESS_THAN_OR_EQUAL}>
                  <FormattedMessage defaultMessage="≤" description="Less-than-or-equal quality rule comparator" />
                </SimpleSelectOption>
              </SimpleSelect>
            </div>
            <div>
              <FormUI.Label htmlFor={`quality-criteria-threshold-${index}`}>
                <FormattedMessage defaultMessage="Target" description="Label for a quality rule threshold" />
              </FormUI.Label>
              <Input
                componentId="mlflow.eval-runs.quality-criteria.threshold"
                id={`quality-criteria-threshold-${index}`}
                type="number"
                step="any"
                value={rule.threshold}
                disabled={isLoading}
                onChange={(event) => updateRule(index, { ...rule, threshold: event.target.value })}
              />
            </div>
            <Button
              componentId="mlflow.eval-runs.quality-criteria.remove-rule"
              icon={<TrashIcon />}
              aria-label={intl.formatMessage(
                {
                  defaultMessage: 'Remove rule for {metric}',
                  description: 'Accessible label for removing a run quality rule',
                },
                { metric: rule.metricKey },
              )}
              disabled={isLoading}
              onClick={() => setRules((current) => current.filter((_, ruleIndex) => index !== ruleIndex))}
            />
          </div>
        ))}
        <Button
          componentId="mlflow.eval-runs.quality-criteria.add-rule"
          type="tertiary"
          css={{ alignSelf: 'flex-start' }}
          icon={<PlusIcon />}
          disabled={unselectedKeys.length === 0 || isLoading}
          onClick={() => {
            const rule = createRule(unselectedKeys[0]);
            setRules((current) => [...current, rule]);
          }}
        >
          <FormattedMessage defaultMessage="Add rule" description="Button to add a metric quality rule" />
        </Button>
        {errorAlert}
        <div css={{ display: 'flex', justifyContent: 'flex-end', gap: 'var(--db-space-2)' }}>
          {criteria && (
            <Button
              componentId="mlflow.eval-runs.quality-criteria.clear"
              css={{ marginRight: 'auto' }}
              danger
              disabled={isLoading}
              onClick={() => {
                reset();
                setShowClearConfirmation(true);
              }}
            >
              <FormattedMessage {...clearCriteriaMessage} />
            </Button>
          )}
          <Button componentId="mlflow.eval-runs.quality-criteria.cancel" disabled={isLoading} onClick={onClose}>
            <FormattedMessage defaultMessage="Cancel" description="Cancel run quality criteria editing" />
          </Button>
          <Button
            componentId="mlflow.eval-runs.quality-criteria.save"
            type="primary"
            htmlType="submit"
            loading={isLoading}
            disabled={!canSave || isLoading}
          >
            <FormattedMessage defaultMessage="Save criteria" description="Save run quality criteria" />
          </Button>
        </div>
      </form>
    </Modal>
  );
};
