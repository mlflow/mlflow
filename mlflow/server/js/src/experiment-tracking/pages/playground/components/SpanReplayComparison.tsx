import { Alert, Typography, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';
import { useMemo } from 'react';
import { diffWords, type Change } from 'diff';
import { formatJsonPreservingNumbers } from '../../../../shared/web-shared/model-trace-explorer/formatJsonPreservingNumbers';
import type { ChatMessage, ChatCompletionUsage } from '../types';
import type { SpanReplay } from '../spanReplay';

export interface SpanReplayResult {
  message?: ChatMessage;
  error?: string;
  model: string;
  latencyMs: number;
  usage?: ChatCompletionUsage;
  fingerprint: string;
}

const textOf = (messages: ChatMessage[]) =>
  messages
    .map((message) => message.content ?? '')
    .filter(Boolean)
    .join('\n\n');
const toolsOf = (messages: ChatMessage[]) =>
  messages.flatMap((message) => {
    const calls = message.tool_calls?.map((call) => call.function) ?? [];
    if (message.function_call) calls.push(message.function_call);
    return calls.map((call) => {
      const raw = call?.arguments ?? '';
      let args = raw;
      try {
        args = formatJsonPreservingNumbers(raw);
      } catch {
        /* Keep incomplete tool arguments visible. */
      }
      return `${call?.name ?? ''}\n${args}`;
    });
  });

export interface SpanReplayDiffTextProps {
  parts: Change[];
  side: 'original' | 'replay';
}

const DiffText = ({ parts, side }: SpanReplayDiffTextProps) => {
  const { theme } = useDesignSystemTheme();
  return (
    <pre css={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere', margin: 0, fontFamily: 'inherit' }}>
      {parts
        .filter((part) => (side === 'original' ? !part.added : !part.removed))
        .map((part, index) => (
          <span
            key={index}
            css={{
              backgroundColor: part.added
                ? theme.isDarkMode
                  ? theme.colors.green700
                  : theme.colors.green300
                : part.removed
                  ? theme.isDarkMode
                    ? theme.colors.red700
                    : theme.colors.red300
                  : undefined,
              textDecoration: part.removed ? 'line-through' : undefined,
            }}
          >
            {part.value}
          </span>
        ))}
    </pre>
  );
};

export interface SpanReplayComparisonProps {
  replay: SpanReplay;
  result: SpanReplayResult | null;
  isLoading: boolean;
  outdated: boolean;
}

export const SpanReplayComparison = ({ replay, result, isLoading, outdated }: SpanReplayComparisonProps) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const originalMessages = replay.original.messages;
  const newMessages = useMemo(() => (result?.message ? [result.message] : []), [result?.message]);
  const textDiff = useMemo(
    () => diffWords(textOf(originalMessages), textOf(newMessages)),
    [originalMessages, newMessages],
  );
  const originalTools = useMemo(() => toolsOf(originalMessages), [originalMessages]);
  const newTools = useMemo(() => toolsOf(newMessages), [newMessages]);
  const toolDiff = useMemo(
    () => diffWords(originalTools.join('\n\n'), newTools.join('\n\n')),
    [originalTools, newTools],
  );
  const hasTools = originalTools.length > 0 || newTools.length > 0;
  const formatMs = (value?: number) => (value === undefined ? '—' : `${Math.round(value)} ms`);
  const latencyDelta =
    result && replay.original.latencyMs !== undefined ? result.latencyMs - replay.original.latencyMs : undefined;
  const tokenDelta =
    result?.usage?.total_tokens !== undefined && replay.original.totalTokens !== undefined
      ? result.usage.total_tokens - replay.original.totalTokens
      : undefined;
  const signed = (value: number) => `${value > 0 ? '+' : ''}${Math.round(value)}`;

  return (
    <section
      aria-label={intl.formatMessage({
        defaultMessage: 'Span replay comparison',
        description: 'Accessible name of the original and replayed span comparison',
      })}
      css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.sm }}
    >
      <Typography.Title level={3} withoutMargins>
        <FormattedMessage
          defaultMessage="Compare with original span"
          description="Heading for the original versus replayed span outputs"
        />
      </Typography.Title>
      {outdated && (
        <Alert
          componentId="mlflow.span_replay.outdated"
          type="warning"
          closable={false}
          message={
            <FormattedMessage
              defaultMessage="The request changed after this replay. Submit again to compare the updated request."
              description="Warning when replay results belong to an earlier edit"
            />
          }
        />
      )}
      <div css={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: theme.spacing.md }}>
        {(['original', 'replay'] as const).map((side) => {
          const original = side === 'original';
          const error = original ? replay.original.error : result?.error;
          return (
            <div
              key={side}
              data-testid={`span-replay-${side}`}
              css={{
                border: `1px solid ${theme.colors.border}`,
                borderRadius: theme.general.borderRadiusBase,
                padding: theme.spacing.md,
                minWidth: 0,
                display: 'flex',
                flexDirection: 'column',
                gap: theme.spacing.sm,
              }}
            >
              <Typography.Text bold>
                {original ? (
                  <FormattedMessage
                    defaultMessage="Original"
                    description="Label for the original recorded span output"
                  />
                ) : (
                  <FormattedMessage defaultMessage="Replay" description="Label for the newly replayed model output" />
                )}
              </Typography.Text>
              <Typography.Hint>{original ? (replay.model ?? '—') : (result?.model ?? '—')}</Typography.Hint>
              <Typography.Text>
                <FormattedMessage
                  defaultMessage="Latency: {latency}"
                  description="Latency of a recorded or replayed span"
                  values={{ latency: formatMs(original ? replay.original.latencyMs : result?.latencyMs) }}
                />
              </Typography.Text>
              <Typography.Text>
                <FormattedMessage
                  defaultMessage="Tokens: {tokens}"
                  description="Token usage of a recorded or replayed span"
                  values={{
                    tokens: original ? (replay.original.totalTokens ?? '—') : (result?.usage?.total_tokens ?? '—'),
                  }}
                />
              </Typography.Text>
              {error && (
                <Alert componentId="mlflow.span_replay.output.error" type="error" closable={false} message={error} />
              )}
              {original || result ? (
                <>
                  <DiffText
                    parts={result?.message ? textDiff : [{ value: original ? textOf(originalMessages) : '' }]}
                    side={side}
                  />
                  {hasTools && (
                    <>
                      <Typography.Text bold>
                        <FormattedMessage
                          defaultMessage="Tool calls and arguments"
                          description="Section showing differences in model tool calls"
                        />
                      </Typography.Text>
                      <DiffText
                        parts={result?.message ? toolDiff : [{ value: original ? originalTools.join('\n\n') : '' }]}
                        side={side}
                      />
                    </>
                  )}
                </>
              ) : (
                <Typography.Hint>
                  {isLoading ? (
                    <FormattedMessage
                      defaultMessage="Replaying…"
                      description="Replay comparison placeholder while the model request runs"
                    />
                  ) : (
                    <FormattedMessage
                      defaultMessage="Submit the request to compare outputs."
                      description="Replay comparison placeholder before the first request"
                    />
                  )}
                </Typography.Hint>
              )}
            </div>
          );
        })}
      </div>
      {result && (
        <Typography.Text>
          <FormattedMessage
            defaultMessage="Latency Δ: {latency}; tokens Δ: {tokens}"
            description="Difference between replay and original span metrics"
            values={{
              latency: latencyDelta === undefined ? '—' : `${signed(latencyDelta)} ms`,
              tokens: tokenDelta === undefined ? '—' : signed(tokenDelta),
            }}
          />
        </Typography.Text>
      )}
      <Typography.Hint>
        <FormattedMessage
          defaultMessage="Replay latency includes network and gateway overhead. Tool results from the recorded history are reused; application tools are not executed."
          description="Explains replay latency measurement and tool execution behavior"
        />
      </Typography.Hint>
    </section>
  );
};
