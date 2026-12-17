import { jest, describe, it, expect, beforeEach } from '@jest/globals';
import { screen, waitFor } from '@testing-library/react';
import { render } from '@databricks/web-shared/test-utils/render';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';
import { QueryClient, QueryClientProvider } from '../../../query-client/queryClient';

import { ModelTraceExplorerChatMessage } from './ModelTraceExplorerChatMessage';

jest.mock('../../ModelTraceExplorer.request.utils', () => ({
  ...jest.requireActual<typeof import('../../ModelTraceExplorer.request.utils')>(
    '../../ModelTraceExplorer.request.utils',
  ),
  fetchOrFail: jest.fn(() =>
    Promise.resolve({ arrayBuffer: () => Promise.resolve(new TextEncoder().encode('<p>attachment</p>').buffer) }),
  ),
}));

const renderWithProviders = (ui: React.ReactElement) => {
  const queryClient = new QueryClient();
  return render(
    <QueryClientProvider client={queryClient}>
      <DesignSystemProvider>
        <IntlProvider locale="en">{ui}</IntlProvider>
      </DesignSystemProvider>
    </QueryClientProvider>,
  );
};

describe('ModelTraceExplorerChatMessage attachments', () => {
  const blobsByUrl = new Map<string, Blob>();

  beforeEach(() => {
    blobsByUrl.clear();
    let counter = 0;
    URL.createObjectURL = jest.fn((blob: Blob) => {
      const url = `blob:mock-${counter++}`;
      blobsByUrl.set(url, blob);
      return url;
    });
    URL.revokeObjectURL = jest.fn();
  });

  it('renders a non-audio attachment as a download of untyped bytes', async () => {
    renderWithProviders(
      <ModelTraceExplorerChatMessage
        message={{
          role: 'user',
          content: 'Voicemail attached.',
          audioParts: [{ data: 'mlflow-attachment://att-1?content_type=text%2Fhtml&trace_id=tr-1', format: 'wav' }],
        }}
      />,
    );

    const link = (await screen.findByText(/Download text\/html/)).closest('a') as HTMLAnchorElement;
    expect(link).toHaveAttribute('download');
    expect(blobsByUrl.get(link.getAttribute('href') as string)?.type).toBe('application/octet-stream');
  });

  it.each(['image/svg+xml', 'image/SVG+XML; charset=utf-8'])(
    'renders a %s image attachment as a download of untyped bytes',
    async (contentType) => {
      const { container } = renderWithProviders(
        <ModelTraceExplorerChatMessage
          message={{
            role: 'user',
            content: `![diagram](mlflow-attachment://att-3?content_type=${encodeURIComponent(contentType)}&trace_id=tr-1)`,
          }}
        />,
      );

      const link = (await screen.findByText(/^Download image/i)).closest('a') as HTMLAnchorElement;
      expect(link).toHaveAttribute('download');
      expect(blobsByUrl.get(link.getAttribute('href') as string)?.type).toBe('application/octet-stream');
      expect(container.querySelector('img')).toBeNull();
    },
  );

  it('keeps the declared type for an audio attachment rendered inline', async () => {
    const { container } = renderWithProviders(
      <ModelTraceExplorerChatMessage
        message={{
          role: 'user',
          content: 'Voicemail attached.',
          audioParts: [{ data: 'mlflow-attachment://att-2?content_type=audio%2Fwav&trace_id=tr-1', format: 'wav' }],
        }}
      />,
    );

    await waitFor(() => expect(container.querySelector('audio')).toHaveAttribute('src'));
    const src = container.querySelector('audio')?.getAttribute('src') as string;
    expect(blobsByUrl.get(src)?.type).toBe('audio/wav');
  });
});
