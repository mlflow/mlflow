import { useState } from 'react';

import { Button, Input, Typography, useDesignSystemTheme } from '@databricks/design-system';
import { useCreateAssessment } from '@databricks/web-shared/model-trace-explorer/hooks/useCreateAssessment';
import { useDeleteAssessment } from '@databricks/web-shared/model-trace-explorer/hooks/useDeleteAssessment';
import { useUpdateAssessment } from '@databricks/web-shared/model-trace-explorer/hooks/useUpdateAssessment';
import type { Assessment } from '@databricks/web-shared/model-trace-explorer/v2/ModelTrace.types';
import { FormattedMessage, useIntl } from 'react-intl';

import { getTraceSchemaValue, isValidTraceSchemaValue, SCHEMA_ID_METADATA_KEY } from './traceSchemaAnswers';
import type { LabelSchema } from './types';
import { LabelSchemaInputRenderer, type LabelSchemaValue } from './widgets/LabelSchemaInputRenderer';

export const TraceAssessmentSchemaAnswer = ({
  schema,
  traceId,
  sourceId,
  assessment,
}: {
  schema: LabelSchema;
  traceId: string;
  sourceId?: string;
  assessment?: Assessment;
}) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const [value, setValue] = useState<LabelSchemaValue>(() => assessment && getTraceSchemaValue(assessment));
  const [rationale, setRationale] = useState(assessment?.rationale ?? '');
  const [dirty, setDirty] = useState(false);
  // The refreshed assessment key remounts the form with the saved value.
  const [awaitingRefresh, setAwaitingRefresh] = useState(false);
  const waitForRefresh = () => setAwaitingRefresh(true);
  const { createAssessmentMutation, isLoading: creating } = useCreateAssessment({
    traceId,
    onSuccess: waitForRefresh,
  });
  const { updateAssessmentMutation, isLoading: updating } = useUpdateAssessment({
    assessment,
    onSuccess: waitForRefresh,
  });
  const { deleteAssessmentMutation, isLoading: deleting } = useDeleteAssessment({
    assessment,
    onSuccess: waitForRefresh,
  });
  const busy = creating || updating || deleting || awaitingRefresh;
  const disabled = !sourceId || busy;
  const input = schema.input;
  const rationaleLabel = intl.formatMessage({
    defaultMessage: 'Comment',
    description: 'Optional comment on a trace schema answer',
  });

  return (
    <form
      noValidate
      aria-label={schema.name}
      aria-busy={busy}
      css={{
        display: 'flex',
        flexDirection: 'column',
        gap: theme.spacing.sm,
        padding: theme.spacing.sm,
        border: `1px solid ${theme.colors.border}`,
        borderRadius: theme.borders.borderRadiusSm,
        overflowWrap: 'anywhere',
      }}
      onSubmit={(event) => {
        event.preventDefault();
        if (!sourceId || busy || !dirty || !isValidTraceSchemaValue(input, value)) {
          return;
        }
        const kind = schema.type === 'FEEDBACK' ? 'feedback' : 'expectation';
        const answer = schema.type === 'FEEDBACK' ? { feedback: { value } } : { expectation: { value } };
        const comment = schema.enable_comment ? rationale : (assessment?.rationale ?? '');
        if (assessment) {
          updateAssessmentMutation({ assessment: { ...answer, rationale: comment }, update_mask: `${kind},rationale` });
        } else {
          createAssessmentMutation({
            assessment: {
              ...answer,
              assessment_name: schema.name,
              trace_id: traceId,
              source: { source_type: 'HUMAN', source_id: sourceId },
              metadata: { [SCHEMA_ID_METADATA_KEY]: schema.schema_id },
              rationale: comment,
            },
          });
        }
      }}
    >
      <Typography.Text bold>{schema.name}</Typography.Text>
      {schema.instruction && <Typography.Paragraph>{schema.instruction}</Typography.Paragraph>}
      <LabelSchemaInputRenderer
        input={input}
        value={value}
        onChange={(next) => {
          setValue(next);
          setDirty(true);
        }}
        disabled={disabled}
        componentId="mlflow.trace-assessment-schema.answer"
        label={schema.name}
      />
      {schema.enable_comment ? (
        <Input.TextArea
          componentId="mlflow.trace-assessment-schema.comment"
          aria-label={rationaleLabel}
          placeholder={rationaleLabel}
          value={rationale}
          onChange={(event) => {
            setRationale(event.target.value);
            setDirty(true);
          }}
          disabled={disabled}
        />
      ) : (
        assessment?.rationale && <Typography.Paragraph>{assessment.rationale}</Typography.Paragraph>
      )}
      <div css={{ display: 'flex', justifyContent: 'flex-end', gap: theme.spacing.sm }}>
        {assessment && (
          <Button
            componentId="mlflow.trace-assessment-schema.reset"
            size="small"
            type="tertiary"
            disabled={disabled}
            onClick={() => deleteAssessmentMutation()}
          >
            {assessment.overrides ? (
              <FormattedMessage
                defaultMessage="Restore previous answer"
                description="Remove a trace schema answer and restore the one it superseded"
              />
            ) : (
              <FormattedMessage defaultMessage="Remove answer" description="Remove the recorded trace schema answer" />
            )}
          </Button>
        )}
        <Button
          componentId="mlflow.trace-assessment-schema.save"
          size="small"
          type="primary"
          htmlType="submit"
          disabled={disabled || !dirty || !isValidTraceSchemaValue(input, value)}
          loading={creating || updating}
        >
          <FormattedMessage defaultMessage="Save" description="Save the answer to a trace assessment question" />
        </Button>
      </div>
    </form>
  );
};
