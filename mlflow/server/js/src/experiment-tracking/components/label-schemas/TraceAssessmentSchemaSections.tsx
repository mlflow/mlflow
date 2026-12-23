import {
  Alert,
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
import { FormattedMessage, useIntl } from 'react-intl';

import { useCanEditReviews } from '../../pages/experiment-review-queue/hooks/useCanManageReviews';
import { MlflowService } from '../../sdk/MlflowService';
import { useListLabelSchemasQuery } from './hooks/useListLabelSchemasQuery';
import type { LabelSchema, LabelSchemaType } from './types';

const SCHEMA_TAG_PREFIX = 'mlflow.traceAssessmentSchema.';

export const TraceAssessmentSchemaSections = ({ experimentId }: { experimentId: string }) => {
  const {
    labelSchemas,
    isLoading: loadingSchemas,
    error: schemaError,
  } = useListLabelSchemasQuery({
    experimentId,
    fetchAll: true,
  });
  const canEdit = useCanEditReviews(experimentId);
  const queryClient = useQueryClient();
  const selectionKey = ['trace-assessment-schema-selection', experimentId];
  const {
    data: selectedIds,
    isLoading: loadingSelection,
    error: selectionError,
  } = useQuery({
    queryKey: selectionKey,
    enabled: !loadingSchemas && !schemaError,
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
  const intl = useIntl();
  const { theme } = useDesignSystemTheme();

  // Label schemas are only available on SQL tracking stores.
  if (loadingSchemas || loadingSelection || schemaError) {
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
        const selected = schemas.filter(({ schema_id }) => selectedIds.has(schema_id));
        if (canEdit ? schemas.length === 0 : selected.length === 0) {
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
              >
                <DialogComboboxTrigger allowClear={false} disabled={toggleSelection.isLoading} maxWidth="100%" />
                <DialogComboboxContent align="start" maxHeight={280}>
                  <DialogComboboxOptionList>
                    <DialogComboboxOptionListSearch>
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
            {selected.map((schema) => (
              <div
                key={schema.schema_id}
                css={{
                  padding: theme.spacing.sm,
                  border: `1px solid ${theme.colors.border}`,
                  borderRadius: theme.borders.borderRadiusSm,
                  overflowWrap: 'anywhere',
                }}
              >
                <Typography.Text bold>{schema.name}</Typography.Text>
                {schema.instruction && <Typography.Paragraph>{schema.instruction}</Typography.Paragraph>}
              </div>
            ))}
          </section>
        );
      })}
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
