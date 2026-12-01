import { describe, expect, it } from '@jest/globals';
import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';
import userEvent from '@testing-library/user-event';
import { render, screen } from '@databricks/web-shared/test-utils/render';

import { ModelTraceExplorerPayloadCacheProvider } from './ModelTraceExplorerPayloadCache';
import { ModelTraceExplorerDefaultSpanView } from './ModelTraceExplorerDefaultSpanView';
import { MOCK_CHAT_SPAN } from '../../ModelTraceExplorer.test-utils';
import type { ModelTraceSpanNode } from '../ModelTrace.types';
import { QueryClient, QueryClientProvider } from '../../../query-client/queryClient';

const payload = { document: { body: 'unchanged synthetic payload café 日本語 🙂' } };
const buildSpan = (): ModelTraceSpanNode => ({
  ...MOCK_CHAT_SPAN,
  key: 'payload-span',
  chatMessageFormat: undefined,
  chatMessages: undefined,
  chatTools: undefined,
  inputs: payload,
  outputs: undefined,
});
const Providers = ({ children }: { children: React.ReactNode }) => (
  <IntlProvider locale="en">
    <DesignSystemProvider>
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <ModelTraceExplorerPayloadCacheProvider>{children}</ModelTraceExplorerPayloadCacheProvider>
      </QueryClientProvider>
    </DesignSystemProvider>
  </IntlProvider>
);
const spanView = (span: ModelTraceSpanNode) => (
  <ModelTraceExplorerDefaultSpanView activeSpan={span} searchFilter="" activeMatch={null} defaultRenderMode="default" />
);

describe('selected payload reuse', () => {
  it('shows null when switching a fallback conversation with undefined inputs to JSON', async () => {
    const span = {
      ...buildSpan(),
      inputs: undefined,
      chatMessages: [{ role: 'user' as const, content: 'fallback user text' }],
    };
    render(spanView(span), { wrapper: Providers });
    expect(screen.getByTestId('model-trace-explorer-default-span-view')).toHaveTextContent('fallback user text');
    await userEvent.click(screen.getByRole('button', { name: 'Pretty' }));
    await userEvent.click(screen.getByRole('menuitemradio', { name: 'JSON' }));
    expect(screen.getByTestId('model-trace-explorer-default-span-view')).toHaveTextContent('null');
    expect(screen.getByTestId('model-trace-explorer-default-span-view')).not.toHaveTextContent('fallback user text');
  });

  it('reuses serialized fields after tab content remounts and displays replacement payloads', () => {
    const pane = (span?: ModelTraceSpanNode) => (
      <ModelTraceExplorerPayloadCacheProvider>{span && spanView(span)}</ModelTraceExplorerPayloadCacheProvider>
    );
    const { rerender } = render(pane(buildSpan()), { wrapper: Providers });
    rerender(pane());
    rerender(pane(buildSpan()));
    expect(screen.getByTestId('model-trace-explorer-default-span-view')).toHaveTextContent(
      'unchanged synthetic payload café 日本語',
    );
    rerender(pane({ ...buildSpan(), inputs: { document: { body: 'replacement payload' } } }));
    expect(screen.getByTestId('model-trace-explorer-default-span-view')).toHaveTextContent('replacement payload');
    expect(screen.getByTestId('model-trace-explorer-default-span-view')).not.toHaveTextContent(
      'unchanged synthetic payload',
    );
  });
});
