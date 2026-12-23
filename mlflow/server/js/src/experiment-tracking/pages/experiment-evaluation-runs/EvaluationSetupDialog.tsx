import { Button, ChartLineIcon, CodeIcon, Modal, Typography, useDesignSystemTheme } from '@databricks/design-system';
import { CopyButton } from '@mlflow/mlflow/src/shared/building_blocks/CopyButton';
import { CodeSnippet } from '@mlflow/mlflow/src/shared/web-shared/snippet';
import { useState } from 'react';
import { FormattedMessage } from 'react-intl';
import { useTrackingSnippetConnection } from '../../../common/utils/trackingSnippetConnection';
import { getDatasetCodeSnippet } from './evaluationCodeSnippets';

export const EvaluationSetupDialog = ({
  experimentId,
  onEvaluateTraces,
  onClose,
}: {
  experimentId: string;
  onEvaluateTraces: () => void;
  onClose: () => void;
}) => {
  const { theme } = useDesignSystemTheme();
  const [showCode, setShowCode] = useState(false);
  const connection = useTrackingSnippetConnection();
  const code = showCode ? getDatasetCodeSnippet(experimentId, undefined, connection) : '';

  return (
    <Modal
      key={showCode ? 'code' : 'setup'}
      componentId="mlflow.eval-runs.setup"
      visible
      size="wide"
      title={
        showCode ? (
          <FormattedMessage
            defaultMessage="Run evaluation with Python"
            description="Title of the evaluation code dialog"
          />
        ) : (
          <FormattedMessage defaultMessage="Set up an evaluation" description="Title of the evaluation setup dialog" />
        )
      }
      onCancel={onClose}
      footer={
        <Button componentId="mlflow.eval-runs.setup.dismiss" onClick={onClose}>
          {showCode ? (
            <FormattedMessage defaultMessage="Done" description="Close the evaluation code dialog" />
          ) : (
            <FormattedMessage defaultMessage="Cancel" description="Cancel the evaluation setup dialog" />
          )}
        </Button>
      }
    >
      {showCode ? (
        <div css={{ display: 'flex', flexDirection: 'column', gap: 'var(--db-space-3)' }}>
          <div
            css={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 'var(--db-space-3)' }}
          >
            <Typography.Text>
              <FormattedMessage
                defaultMessage="Run this example in Python to start an evaluation in this experiment."
                description="Instructions for the evaluation code example"
              />
            </Typography.Text>
            <CopyButton componentId="mlflow.eval-runs.setup.copy-code" copyText={code} />
          </div>
          <div css={{ maxHeight: '50vh', overflow: 'auto' }}>
            <CodeSnippet theme={theme.isDarkMode ? 'duotoneDark' : 'light'} language="python">
              {code}
            </CodeSnippet>
          </div>
        </div>
      ) : (
        <div css={{ display: 'flex', flexWrap: 'wrap', gap: 'var(--db-space-4)' }}>
          <div css={{ flex: '1 1 180px', display: 'grid', gap: 'var(--db-space-2)' }}>
            <Button
              componentId="mlflow.eval-runs.setup.evaluate-traces"
              icon={<ChartLineIcon />}
              onClick={onEvaluateTraces}
            >
              <FormattedMessage defaultMessage="Evaluate traces" description="Option to evaluate traces in the UI" />
            </Button>
            <Typography.Text color="secondary">
              <FormattedMessage
                defaultMessage="Pick traces and choose judges to run on them."
                description="Description of the trace evaluation setup option"
              />
            </Typography.Text>
          </div>
          <div css={{ flex: '1 1 180px', display: 'grid', gap: 'var(--db-space-2)' }}>
            <Button componentId="mlflow.eval-runs.setup.use-code" icon={<CodeIcon />} onClick={() => setShowCode(true)}>
              <FormattedMessage defaultMessage="Use code" description="Option to run evaluation with Python" />
            </Button>
            <Typography.Text color="secondary">
              <FormattedMessage
                defaultMessage="Run an evaluation from a Python script or notebook."
                description="Description of the code-based evaluation setup option"
              />
            </Typography.Text>
          </div>
        </div>
      )}
    </Modal>
  );
};
