import {
  Alert,
  Button,
  DialogCombobox,
  DialogComboboxContent,
  DialogComboboxOptionList,
  DialogComboboxOptionListCheckboxItem,
  DialogComboboxOptionListSearch,
  DialogComboboxTrigger,
  Typography,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { useMutation, useQuery, useQueryClient } from '@databricks/web-shared/query-client';
import { useMemo, useState } from 'react';
import { FormattedMessage, useIntl } from 'react-intl';

import { NOTES_ASSESSMENT_NAME } from '@databricks/web-shared/model-trace-explorer/constants';
import type { Assessment } from '@databricks/web-shared/model-trace-explorer/v2/ModelTrace.types';

import { useCurrentUserQuery } from '../../../account/hooks';
import { useExperimentPermission } from '../../hooks/useCanEditExperiment';
import { DEFAULT_REVIEWER } from '../../pages/experiment-review-queue/hooks/useReviewer';
import { MlflowService } from '../../sdk/MlflowService';
import { useListLabelSchemasQuery } from './hooks/useListLabelSchemasQuery';
import type { LabelSchema, LabelSchemaType } from './types';
import { LabelSchemaFormModal } from './LabelSchemaFormModal';
import { TraceAssessmentSchemaAnswer } from './TraceAssessmentSchemaAnswer';

const SCHEMA_TAG_PREFIX = 'mlflow.traceAssessmentSchema.';

export const useTraceAssessmentSchemas = (experimentId?: string) => {
  const {
    labelSchemas: availableSchemas,
    isLoading: loadingSchemas,
    error: schemaError,
  } = useListLabelSchemasQuery({
    experimentId: experimentId ?? '',
    fetchAll: true,
  });
  const labelSchemas = useMemo(
    () => availableSchemas.filter(({ name }) => name !== NOTES_ASSESSMENT_NAME),
    [availableSchemas],
  );
  const permission = useExperimentPermission(experimentId ?? '');
  const canManage = permission === 'MANAGE';
  const canEdit = canManage || permission === 'EDIT';
  const user = useCurrentUserQuery();
  const noAuth = !user.isSuccess && canEdit;
  const sourceId = noAuth ? DEFAULT_REVIEWER : user.isSuccess ? user.data.user?.username : undefined;
  const queryClient = useQueryClient();
  const selectionKey = ['trace-assessment-schema-selection', experimentId];
  const {
    data: selectedIds,
    isLoading: loadingSelection,
    error: selectionError,
  } = useQuery({
    queryKey: selectionKey,
    enabled: Boolean(experimentId) && !loadingSchemas && !schemaError,
    queryFn: async () => {
      const { experiment } = await MlflowService.getExperiment({ experiment_id: experimentId });
      return new Set(
        experiment.tags
          ?.filter(({ key, value }) => key.startsWith(SCHEMA_TAG_PREFIX) && value === 'true')
          .map(({ key }) => key.slice(SCHEMA_TAG_PREFIX.length)),
      );
    },
  });

  const toggleSelection = useMutation({
    mutationFn: async ({ schema, checked }: { schema: LabelSchema; checked: boolean }) => {
      const tag = { experiment_id: experimentId, key: SCHEMA_TAG_PREFIX + schema.schema_id };
      if (checked) {
        await MlflowService.setExperimentTag({ ...tag, value: 'true' });
      } else {
        await MlflowService.deleteExperimentTag(tag);
      }
    },
    onSettled: () => queryClient.invalidateQueries({ queryKey: selectionKey }),
  });
  // Label schemas are only available on SQL tracking stores.
  const hidden = !experimentId || loadingSchemas || loadingSelection || Boolean(schemaError);
  const selected = useMemo(
    () => (hidden || selectionError ? [] : labelSchemas.filter(({ schema_id }) => selectedIds?.has(schema_id))),
    [hidden, selectionError, labelSchemas, selectedIds],
  );
  return {
    experimentId,
    labelSchemas,
    selected,
    selectedIds,
    selectionError,
    toggleSelection,
    hidden,
    canEdit,
    canManage,
    sourceId,
    noAuth,
  };
};

export const TraceAssessmentSchemaSections = ({
  state: {
    experimentId,
    labelSchemas,
    selected: selectedSchemas,
    selectedIds,
    selectionError,
    toggleSelection,
    hidden,
    canEdit,
    canManage,
    sourceId,
  },
  answers,
  traceId,
}: {
  state: ReturnType<typeof useTraceAssessmentSchemas>;
  answers: Map<string, Assessment>;
  traceId: string;
}) => {
  const intl = useIntl();
  const { theme } = useDesignSystemTheme();
  const [openPicker, setOpenPicker] = useState<LabelSchemaType>();
  const [creationType, setCreationType] = useState<LabelSchemaType>();
  if (hidden || !experimentId) {
    return null;
  }
  if (selectionError || !selectedIds) {
    return (
      <Alert
        componentId="mlflow.trace-assessment-schema.load-error"
        type="error"
        message={
          <FormattedMessage
            defaultMessage="Could not load the trace question selection."
            description="Error loading the experiment's selected questions for trace assessments"
          />
        }
      />
    );
  }

  const sections: { type: LabelSchemaType; title: string }[] = [
    {
      type: 'FEEDBACK',
      title: intl.formatMessage({
        defaultMessage: 'Feedback questions',
        description: 'Section for schema-defined feedback on a trace',
      }),
    },
    {
      type: 'EXPECTATION',
      title: intl.formatMessage({
        defaultMessage: 'Expectation questions',
        description: 'Section for schema-defined expectations on a trace',
      }),
    },
  ];

  return (
    <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.sm, marginBottom: theme.spacing.sm }}>
      {sections.map(({ type, title }) => {
        const schemas = labelSchemas.filter((schema) => schema.type === type);
        const selected = selectedSchemas.filter((schema) => schema.type === type);
        if (canEdit ? !canManage && schemas.length === 0 : selected.length === 0) {
          return null;
        }
        return (
          <section
            key={type}
            aria-label={title}
            css={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr)', gap: theme.spacing.sm }}
          >
            {canEdit ? (
              <DialogCombobox
                componentId="mlflow.trace-assessment-schema.picker"
                label={title}
                value={selected.map(({ name }) => name)}
                multiSelect
                open={openPicker === type}
                onOpenChange={(open) =>
                  setOpenPicker((current) => (open ? type : current === type ? undefined : current))
                }
              >
                <DialogComboboxTrigger allowClear={false} disabled={toggleSelection.isLoading} maxWidth="100%" />
                <DialogComboboxContent align="start" maxHeight={280} maxWidth={240}>
                  <DialogComboboxOptionList>
                    <DialogComboboxOptionListSearch
                      style={{ flex: 1, minWidth: 0, width: 0 }}
                      rightSearchControls={
                        canManage && (
                          <Button
                            componentId="mlflow.trace-assessment-schema.create-question"
                            type="tertiary"
                            size="small"
                            css={{ flexShrink: 0 }}
                            onClick={() => {
                              setOpenPicker(undefined);
                              setCreationType(type);
                            }}
                          >
                            <FormattedMessage
                              defaultMessage="Create question"
                              description="Action in the trace assessment schema picker to create an experiment question"
                            />
                          </Button>
                        )
                      }
                    >
                      {schemas.map((schema) => (
                        <DialogComboboxOptionListCheckboxItem
                          key={schema.schema_id}
                          value={schema.name}
                          checked={selectedIds.has(schema.schema_id)}
                          disabled={toggleSelection.isLoading}
                          onChange={() =>
                            toggleSelection.mutate({ schema, checked: !selectedIds.has(schema.schema_id) })
                          }
                        />
                      ))}
                    </DialogComboboxOptionListSearch>
                  </DialogComboboxOptionList>
                </DialogComboboxContent>
              </DialogCombobox>
            ) : (
              <Typography.Text bold>{title}</Typography.Text>
            )}
            {selected.map((schema) => {
              const assessment = answers.get(schema.schema_id);
              return (
                <TraceAssessmentSchemaAnswer
                  key={JSON.stringify([
                    schema.schema_id,
                    traceId,
                    sourceId,
                    assessment?.assessment_id,
                    assessment?.last_update_time,
                  ])}
                  schema={schema}
                  traceId={traceId}
                  sourceId={sourceId}
                  assessment={assessment}
                />
              );
            })}
          </section>
        );
      })}
      {canManage && creationType && (
        <div onKeyDown={(event) => event.stopPropagation()}>
          <LabelSchemaFormModal
            visible
            experimentId={experimentId}
            editingSchema={null}
            traceQuestionType={creationType}
            onClose={() => {
              setOpenPicker(creationType);
              setCreationType(undefined);
            }}
          />
        </div>
      )}
      {toggleSelection.isError && (
        <Alert
          componentId="mlflow.trace-assessment-schema.save-error"
          type="error"
          message={
            <FormattedMessage
              defaultMessage="Could not update the trace question selection. Try again."
              description="Error saving the experiment's selected questions for trace assessments"
            />
          }
        />
      )}
    </div>
  );
};
