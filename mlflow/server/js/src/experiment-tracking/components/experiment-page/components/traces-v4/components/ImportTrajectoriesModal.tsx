import { useRef, useState } from 'react';

import { Alert, Button, Modal, Typography, useDesignSystemTheme } from '@databricks/design-system';
import { NetworkRequestError } from '@databricks/web-shared/errors';
import { FormattedMessage, useIntl } from '@databricks/i18n';
import { fetchOrFail, getAjaxUrl } from '@mlflow/mlflow/src/common/utils/FetchUtils';

type FileResult = { fileName: string; traceCount?: number; error?: string };

// The server answers failures with `{error_code, message}`, which fetchOrFail leaves unread on the error.
const readErrorMessage = async (error: unknown): Promise<string> => {
  if (error instanceof NetworkRequestError && error.response) {
    const message = await error.response
      .json()
      .then((body) => body.message)
      .catch(() => undefined);
    if (message) {
      return message;
    }
  }
  return error instanceof Error ? error.message : String(error);
};

export const ImportTrajectoriesModal = ({
  experimentId,
  onClose,
  onImported,
}: {
  experimentId: string;
  onClose: () => void;
  onImported: () => void;
}) => {
  const intl = useIntl();
  const { theme } = useDesignSystemTheme();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [files, setFiles] = useState<File[]>([]);
  const [results, setResults] = useState<FileResult[]>([]);
  const [isImporting, setIsImporting] = useState(false);

  const handleImport = async () => {
    setIsImporting(true);
    // One request per file, in order, so each file gets its own result and the server's size cap applies per file.
    const outcomes: FileResult[] = [];
    for (const file of files) {
      try {
        const response = await fetchOrFail(getAjaxUrl('ajax-api/3.0/mlflow/traces/import-atif'), {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ experiment_id: experimentId, content: await file.text() }),
        });
        const { trace_ids } = (await response.json()) as { trace_ids: string[] };
        outcomes.push({ fileName: file.name, traceCount: trace_ids.length });
      } catch (error) {
        outcomes.push({ fileName: file.name, error: await readErrorMessage(error) });
      }
    }
    setResults(outcomes);
    setIsImporting(false);
    if (outcomes.some((outcome) => outcome.error === undefined)) {
      onImported();
    }
  };

  return (
    <Modal
      componentId="mlflow.traces-v4.import-trajectories.modal"
      title={intl.formatMessage({
        defaultMessage: 'Import trajectories',
        description: 'Title of the modal that imports ATIF trajectory files as traces',
      })}
      visible
      onCancel={onClose}
      okText={intl.formatMessage({
        defaultMessage: 'Import',
        description: 'Button that imports the selected trajectory files',
      })}
      onOk={handleImport}
      okButtonProps={{ disabled: files.length === 0 || isImporting, loading: isImporting }}
    >
      <div css={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-start', gap: theme.spacing.sm }}>
        <Typography.Text color="secondary">
          <FormattedMessage
            defaultMessage="Import ATIF v2.x trajectory files (.jsonl or .json) as traces in this experiment."
            description="Hint in the import trajectories modal describing the accepted files"
          />
        </Typography.Text>
        <Button
          componentId="mlflow.traces-v4.import-trajectories.choose-files"
          onClick={() => fileInputRef.current?.click()}
        >
          <FormattedMessage
            defaultMessage="Choose files"
            description="Button that opens the file picker in the import trajectories modal"
          />
        </Button>
        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept=".json,.jsonl"
          hidden
          aria-label={intl.formatMessage({
            defaultMessage: 'Trajectory files',
            description: 'Aria label for the hidden file input in the import trajectories modal',
          })}
          onChange={(event) => {
            setFiles(Array.from(event.target.files ?? []));
            setResults([]);
          }}
        />
        {files.map((file) => (
          <Typography.Text key={file.name}>{file.name}</Typography.Text>
        ))}
        {results.map((result) => (
          <Alert
            key={result.fileName}
            componentId="mlflow.traces-v4.import-trajectories.result"
            type={result.error === undefined ? 'success' : 'error'}
            closable={false}
            message={
              result.error !== undefined
                ? `${result.fileName}: ${result.error}`
                : intl.formatMessage(
                    {
                      defaultMessage: '{fileName}: {count, plural, one {# trace imported} other {# traces imported}}',
                      description: 'Per-file result after importing ATIF trajectories as traces',
                    },
                    { fileName: result.fileName, count: result.traceCount },
                  )
            }
          />
        ))}
      </div>
    </Modal>
  );
};
