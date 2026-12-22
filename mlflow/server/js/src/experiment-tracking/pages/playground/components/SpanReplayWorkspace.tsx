import {
  Button,
  FormUI,
  SegmentedControlButton,
  SegmentedControlGroup,
  Typography,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { useMemo, useState } from 'react';
import { FormattedMessage, useIntl } from 'react-intl';
import { useMutation } from '../../../../common/utils/reactQueryHooks';
import { useSearchParams } from '../../../../common/utils/RoutingUtils';
import { useEndpointsQuery } from '../../../../gateway/hooks/useEndpointsQuery';
import { EndpointSelector } from '../../../components/EndpointSelector';
import { PLAYGROUND_ENDPOINT_QUERY_PARAM } from '../../../routes';
import { LazyJsonRecordEditor } from '../../experiment-evaluation-datasets-v2/components/LazyJsonRecordEditor';
import { formatReplayRequest, prepareNativeReplay, runNativeReplay } from '../spanReplayApi';
import {
  findReplayEndpoint,
  replayOutputMessages,
  replayTokenUsage,
  type RecordedModelRequest,
  type SpanReplay,
} from '../spanReplay';
import { SpanReplayComparison, type SpanReplayResult } from './SpanReplayComparison';

const requestText = (request: RecordedModelRequest) => formatReplayRequest(request.requestJson);

const ReplayRequestWorkspace = ({ replay, request }: { replay: SpanReplay; request: RecordedModelRequest }) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const [searchParams] = useSearchParams();
  const { data: endpoints } = useEndpointsQuery();
  const [chosenEndpoint, setEndpoint] = useState<string | undefined>(
    () => searchParams.get(PLAYGROUND_ENDPOINT_QUERY_PARAM) ?? undefined,
  );
  const endpoint = chosenEndpoint ?? findReplayEndpoint(request.model ?? replay.model, endpoints) ?? '';
  const [text, setText] = useState(() => requestText(request));
  const [result, setResult] = useState<SpanReplayResult | null>(null);
  const fingerprint = JSON.stringify({ endpoint, text });
  const parsed = useMemo(() => {
    try {
      prepareNativeReplay(request.protocol, endpoint, text, request.model);
      return { payload: text };
    } catch (error) {
      return { error: error instanceof Error ? error.message : 'Invalid request.' };
    }
  }, [text, endpoint, request.protocol, request.model]);
  const { mutate, isLoading } = useMutation({
    mutationFn: async ({ payload, submittedFingerprint }: { payload: string; submittedFingerprint: string }) => {
      const startedAt = performance.now();
      try {
        const response = await runNativeReplay(request.protocol, endpoint, payload, request.model);
        const messages = replayOutputMessages(response, request.protocol);
        return {
          fingerprint: submittedFingerprint,
          model: response['model'] ?? response['modelVersion'] ?? endpoint,
          message: {
            role: 'assistant' as const,
            content: messages.map((message) => message.content ?? '').join('\n\n'),
            tool_calls: messages.flatMap((message) => message.tool_calls ?? []),
          },
          usage: replayTokenUsage(response),
          latencyMs: performance.now() - startedAt,
        };
      } catch (error) {
        return {
          fingerprint: submittedFingerprint,
          model: endpoint,
          error: error instanceof Error ? error.message : String(error),
          latencyMs: performance.now() - startedAt,
        };
      }
    },
    onSuccess: setResult,
  });
  const original = replay.requests.length === 1 ? replay.original : request.original;
  return (
    <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.md }}>
      <EndpointSelector
        componentIdPrefix="mlflow.span_replay.endpoint"
        currentEndpointName={endpoint}
        onEndpointSelect={setEndpoint}
        disabled={isLoading}
        showCreateButton
      />
      <Typography.Hint>
        <FormattedMessage
          defaultMessage="Edit system prompts, message history, tool schemas, and model settings in the recorded request. The selected endpoint controls the target model and must support the recorded API."
          description="Help for editing an actual provider request in span replay"
        />
      </Typography.Hint>
      <FormUI.Label id="span-replay-request-label">
        <FormattedMessage defaultMessage="Recorded request" description="Label for the native model request editor" />
      </FormUI.Label>
      <LazyJsonRecordEditor
        ariaLabel={intl.formatMessage({
          defaultMessage: 'Recorded request',
          description: 'Label for the native model request editor',
        })}
        labelledById="span-replay-request-label"
        value={text}
        onChange={setText}
        height="320px"
        maxHeight="600px"
        readOnly={isLoading}
        errorMessage={parsed.error}
      />
      <Typography.Hint>
        <FormattedMessage
          defaultMessage="Replay uses the recorded request body with the selected model. Streaming is collected as one response. Recorded tool results are reused; application tools are not executed."
          description="Explains the explicit model and transport differences when replaying a captured request"
        />
      </Typography.Hint>
      <div css={{ display: 'flex', gap: theme.spacing.sm }}>
        <Button
          componentId="mlflow.span_replay.submit"
          type="primary"
          loading={isLoading}
          disabled={!parsed.payload || isLoading}
          onClick={() => {
            if (!parsed.payload) return;
            setResult(null);
            mutate({ payload: parsed.payload, submittedFingerprint: fingerprint });
          }}
        >
          <FormattedMessage defaultMessage="Replay" description="Run the recorded model request" />
        </Button>
        <Button
          componentId="mlflow.span_replay.reset"
          disabled={isLoading}
          onClick={() => {
            setText(requestText(request));
            setResult(null);
          }}
        >
          <FormattedMessage defaultMessage="Reset request" description="Restore the recorded native request body" />
        </Button>
      </div>
      <SpanReplayComparison
        replay={{ ...replay, model: request.model ?? replay.model, original }}
        result={result}
        isLoading={isLoading}
        outdated={Boolean(result && result.fingerprint !== fingerprint)}
      />
    </div>
  );
};

export const SpanReplayWorkspace = ({ replay }: { replay: SpanReplay }) => {
  const { theme } = useDesignSystemTheme();
  const [selectedId, setSelectedId] = useState(() => replay.requests[replay.requests.length - 1].spanId);
  const request = replay.requests.find((item) => item.spanId === selectedId);
  return (
    <div
      css={{
        display: 'flex',
        flexDirection: 'column',
        gap: theme.spacing.md,
        padding: theme.spacing.md,
        overflow: 'auto',
      }}
    >
      <Typography.Title level={2} withoutMargins>
        <FormattedMessage
          defaultMessage="Replay: {span}"
          description="Title of the selected span replay"
          values={{ span: replay.spanName }}
        />
      </Typography.Title>
      {replay.requests.length > 1 && (
        <SegmentedControlGroup
          componentId="mlflow.span_replay.request_selector"
          name="recorded-request"
          value={selectedId}
          onChange={(event) => setSelectedId(String(event.target.value))}
        >
          {replay.requests.map((item, index) => (
            <SegmentedControlButton key={item.spanId} value={item.spanId}>
              <FormattedMessage
                defaultMessage="Request {number}"
                description="Select a recorded request or retry within a model span"
                values={{ number: index + 1 }}
              />
            </SegmentedControlButton>
          ))}
        </SegmentedControlGroup>
      )}
      {request && <ReplayRequestWorkspace key={request.spanId} replay={replay} request={request} />}
    </div>
  );
};
