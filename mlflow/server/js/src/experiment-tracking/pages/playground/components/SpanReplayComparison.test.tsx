import { describe, expect, it } from '@jest/globals';
import { render, screen } from '@testing-library/react';
import { IntlProvider } from 'react-intl';
import { DesignSystemProvider } from '@databricks/design-system';
import { SpanReplayComparison } from './SpanReplayComparison';
import { buildSpanReplay } from '../spanReplay';
import { makeReplayTrace, recordedModelSpanId, recordedExperimentId } from '../spanReplay.test-utils';

describe('SpanReplayComparison', () => {
  it('compares text, semantic tool arguments, metrics, and the request used for the result', () => {
    const replay = buildSpanReplay(makeReplayTrace(), recordedModelSpanId, recordedExperimentId);
    render(
      <IntlProvider locale="en">
        <DesignSystemProvider>
          <SpanReplayComparison
            replay={replay}
            isLoading={false}
            outdated
            result={{
              fingerprint: 'request',
              model: 'new-model',
              latencyMs: replay.original.latencyMs! + 200,
              usage: { total_tokens: 20 },
              message: {
                role: 'assistant',
                content: 'It is rainy.',
                tool_calls: [
                  {
                    id: 'new-output-id',
                    type: 'function',
                    function: { name: 'weather', arguments: '{"city":"Paris"}' },
                  },
                ],
              },
            }}
          />
        </DesignSystemProvider>
      </IntlProvider>,
    );
    const original = screen.getByTestId('span-replay-original');
    const result = screen.getByTestId('span-replay-replay');
    expect(original).toHaveTextContent('Paris is sunny at 21 C.');
    expect(result).toHaveTextContent('It is rainy.');
    expect(original).toHaveTextContent('Paris');
    expect(result).toHaveTextContent('Paris');
    expect(result).not.toHaveTextContent('new-output-id');
    expect(screen.getByText('Latency Δ: +200 ms; tokens Δ: -32')).toBeInTheDocument();
    expect(screen.getByText(/request changed after this replay/)).toBeInTheDocument();
  });
  it('shows replay errors without replacing the original failure', () => {
    const replay = buildSpanReplay(makeReplayTrace(), recordedModelSpanId, recordedExperimentId);
    replay.original.error = 'Original timeout';
    render(
      <IntlProvider locale="en">
        <DesignSystemProvider>
          <SpanReplayComparison
            replay={replay}
            isLoading={false}
            outdated={false}
            result={{ error: 'Replay rejected', model: 'new-model', latencyMs: 10, fingerprint: 'request' }}
          />
        </DesignSystemProvider>
      </IntlProvider>,
    );
    expect(screen.getByTestId('span-replay-original')).toHaveTextContent('Original timeout');
    expect(screen.getByTestId('span-replay-replay')).toHaveTextContent('Replay rejected');
    const original = screen.getByTestId('span-replay-original');
    const candidate = screen.getByTestId('span-replay-replay');
    expect(original).toHaveTextContent('Paris is sunny at 21 C.');
    expect(original).toHaveTextContent('Paris');
    for (const part of original.querySelectorAll('pre span')) {
      expect(part).not.toHaveStyle({ textDecoration: 'line-through' });
    }
    expect(candidate).not.toHaveTextContent('Paris is sunny at 21 C.');
    expect(candidate).not.toHaveTextContent('Paris');
    for (const output of candidate.querySelectorAll('pre')) expect(output.textContent).toBe('');
  });
});
