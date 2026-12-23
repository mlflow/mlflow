import { useEffect, useState } from 'react';
import {
  Alert,
  Button,
  FormUI,
  Input,
  Modal,
  SparkleIcon,
  Tooltip,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';

import { EndpointSelector } from './EndpointSelector';
import { SERVER_FEATURE_KEYS, useFeatureEnabled } from '../hooks/useServerInfo';
import { PlaygroundApi } from '../pages/playground/api';
import { useActiveWorkspace } from '../../workspaces/utils/WorkspaceUtils';

interface AiFilterProps<T> {
  instructions: string;
  parseFilter: (predicates: string[]) => { filter: T; expression: string } | undefined;
  onApply: (filter: T) => void;
}

const parsePredicates = (content: string | null | undefined): string[] => {
  try {
    const predicates: unknown = JSON.parse(content?.trim().replace(/^```(?:json)?\s*|\s*```$/gi, '') ?? '');
    if (Array.isArray(predicates) && predicates.every((item) => typeof item === 'string' && item.trim())) {
      return predicates.map((item: string) => item.trim());
    }
  } catch {
    // The model did not return a JSON array as requested.
  }
  return [];
};

function AiFilterDialog<T>({
  instructions,
  parseFilter,
  onApply,
  onClose,
}: AiFilterProps<T> & { onClose: () => void }) {
  const { theme } = useDesignSystemTheme();
  const [endpoint, setEndpoint] = useState('');
  const [request, setRequest] = useState('');
  const [preview, setPreview] = useState<ReturnType<typeof parseFilter>>();
  const [error, setError] = useState<'gateway' | 'invalid'>();
  const [generating, setGenerating] = useState(false);

  const generate = async () => {
    const query = request.trim();
    if (!endpoint || !query || generating) return;
    setPreview(undefined);
    setError(undefined);
    setGenerating(true);
    try {
      const response = await PlaygroundApi.chatCompletion({
        model: endpoint,
        messages: [
          {
            role: 'system',
            content: `Translate the user's request into filter predicates joined by AND. Return only a JSON array of strings, one predicate per string. If the request cannot be represented, return []. ${instructions}`,
          },
          { role: 'user', content: query },
        ],
      });
      const predicates = parsePredicates(response.choices?.[0]?.message?.content);
      const result = predicates.length ? parseFilter(predicates) : undefined;
      setPreview(result);
      if (!result) setError('invalid');
    } catch {
      setError('gateway');
    } finally {
      setGenerating(false);
    }
  };

  return (
    <Modal
      componentId="mlflow.ai-filter.dialog"
      visible
      title={<FormattedMessage defaultMessage="Filter with AI" description="AI search filter dialog title" />}
      onCancel={onClose}
      okText={<FormattedMessage defaultMessage="Apply filter" description="Apply the AI-generated search filter" />}
      okButtonProps={{ disabled: !preview }}
      onOk={() => {
        if (preview) {
          onApply(preview.filter);
          onClose();
        }
      }}
    >
      <div css={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-start', gap: theme.spacing.sm }}>
        <EndpointSelector
          currentEndpointName={endpoint}
          disabled={generating}
          onEndpointSelect={(next) => {
            setEndpoint(next);
            setPreview(undefined);
            setError(undefined);
          }}
        />
        <div css={{ width: '100%' }}>
          <FormUI.Label htmlFor="mlflow.ai-filter.request">
            <FormattedMessage defaultMessage="Describe your filter" description="Natural-language filter input label" />
          </FormUI.Label>
          <Input.TextArea
            id="mlflow.ai-filter.request"
            componentId="mlflow.ai-filter.request"
            rows={3}
            value={request}
            disabled={generating}
            onChange={(event) => {
              setRequest(event.target.value);
              setPreview(undefined);
              setError(undefined);
            }}
          />
        </div>
        <Button
          componentId="mlflow.ai-filter.generate"
          onClick={generate}
          loading={generating}
          disabled={!endpoint || !request.trim() || generating}
        >
          <FormattedMessage defaultMessage="Generate filter" description="Generate a filter with the selected model" />
        </Button>
        {error && (
          <Alert
            componentId="mlflow.ai-filter.error"
            type="error"
            message={
              error === 'gateway' ? (
                <FormattedMessage
                  defaultMessage="Could not reach the selected model. Check the endpoint or try another."
                  description="Gateway filter generation request failed"
                />
              ) : (
                <FormattedMessage
                  defaultMessage="The model did not return a supported filter. Try a simpler request."
                  description="Invalid AI-generated search filter"
                />
              )
            }
          />
        )}
        {preview && (
          <div css={{ width: '100%' }} aria-live="polite">
            <FormattedMessage
              defaultMessage="Generated filter"
              description="AI-generated search filter preview label"
            />
            <pre css={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{preview.expression}</pre>
          </div>
        )}
      </div>
    </Modal>
  );
}

export function AiFilterButton<T>(props: AiFilterProps<T>) {
  const intl = useIntl();
  const enabled = useFeatureEnabled(SERVER_FEATURE_KEYS.GATEWAY);
  const workspace = useActiveWorkspace();
  const [openInWorkspace, setOpenInWorkspace] = useState<string | null>();
  useEffect(() => setOpenInWorkspace(undefined), [workspace]);
  if (!enabled) return null;

  const label = intl.formatMessage({ defaultMessage: 'Filter with AI', description: 'Open AI filter dialog' });
  return (
    <>
      <Tooltip componentId="mlflow.ai-filter.open-tooltip" content={label}>
        <Button
          componentId="mlflow.ai-filter.open"
          type="link"
          size="small"
          aria-label={label}
          icon={<SparkleIcon />}
          onClick={() => setOpenInWorkspace(workspace)}
        />
      </Tooltip>
      {openInWorkspace === workspace && <AiFilterDialog {...props} onClose={() => setOpenInWorkspace(undefined)} />}
    </>
  );
}
