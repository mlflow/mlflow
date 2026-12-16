import { jest, describe, it, expect, beforeEach, afterEach } from '@jest/globals';
import { screen, waitFor } from '@testing-library/react';
import { render } from '@databricks/web-shared/test-utils/render';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';
import { QueryClient, QueryClientProvider } from '../../../query-client/queryClient';

import { ModelTraceExplorerAttachmentRenderer } from './ModelTraceExplorerAttachmentRenderer';

// Mock the useTraceAttachment hook
const mockUseTraceAttachment = jest.fn<() => { objectUrl: string | null; isLoading: boolean; error: unknown }>();
jest.mock('../../hooks/useTraceAttachment', () => ({
  useTraceAttachment: () => mockUseTraceAttachment(),
}));

const mockPdfDocumentProps =
  jest.fn<(props: { file: { data: Uint8Array }; options: Record<string, unknown> }) => void>();
let mockPdfLoadFails = false;
jest.mock('react-pdf', () => {
  // eslint-disable-next-line @typescript-eslint/no-require-imports
  const { useEffect } = require('react');
  return {
    Document: ({ children, onLoadError, ...props }: any) => {
      mockPdfDocumentProps(props);
      useEffect(() => {
        if (mockPdfLoadFails) onLoadError(new Error('Invalid PDF structure'));
      }, [onLoadError]);
      return <div data-testid="pdf-document">{children}</div>;
    },
    Page: ({ pageNumber }: { pageNumber: number }) => <div data-testid="pdf-page">{`Page ${pageNumber}`}</div>,
    pdfjs: { GlobalWorkerOptions: { workerSrc: '' } },
  };
});
jest.mock(
  '@mlflow/mlflow/src/experiment-tracking/components/artifact-view-components/utils/setupReactPDFWorker',
  () => ({
    setupReactPDFWorker: jest.fn(),
  }),
);

const originalFetch = global.fetch;
const mockFetchedBytes = (text: string) => {
  const bytes = new TextEncoder().encode(text);
  global.fetch = jest.fn(() => Promise.resolve({ arrayBuffer: () => Promise.resolve(bytes.buffer) })) as any;
};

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

describe('ModelTraceExplorerAttachmentRenderer', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockPdfLoadFails = false;
  });

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it('shows spinner while loading', () => {
    mockUseTraceAttachment.mockReturnValue({ objectUrl: null, isLoading: true, error: null });
    renderWithProviders(
      <ModelTraceExplorerAttachmentRenderer
        title="Test"
        attachmentId="abc-123"
        traceId="tr-456"
        contentType="image/png"
      />,
    );
    expect(screen.getByRole('heading', { hidden: true })).toBeInTheDocument(); // LegacySkeleton renders as heading
  });

  it('renders an image for image content types', () => {
    mockUseTraceAttachment.mockReturnValue({ objectUrl: 'blob:mock-url', isLoading: false, error: null });
    renderWithProviders(
      <ModelTraceExplorerAttachmentRenderer
        title="Test Image"
        attachmentId="abc-123"
        traceId="tr-456"
        contentType="image/png"
      />,
    );
    expect(screen.getByAltText('Attachment abc-123')).toBeInTheDocument();
    expect(screen.getByText('Test Image')).toBeInTheDocument();
  });

  it('renders audio element for audio content types', () => {
    mockUseTraceAttachment.mockReturnValue({ objectUrl: 'blob:mock-url', isLoading: false, error: null });
    renderWithProviders(
      <ModelTraceExplorerAttachmentRenderer
        title="Test Audio"
        attachmentId="abc-123"
        traceId="tr-456"
        contentType="audio/wav"
      />,
    );
    expect(screen.getByText('Test Audio')).toBeInTheDocument();
  });

  it('renders download link for unknown content types', () => {
    mockUseTraceAttachment.mockReturnValue({ objectUrl: 'blob:mock-url', isLoading: false, error: null });
    renderWithProviders(
      <ModelTraceExplorerAttachmentRenderer
        title="Test File"
        attachmentId="abc-123"
        traceId="tr-456"
        contentType="application/octet-stream"
      />,
    );
    expect(screen.getByRole('link')).toBeInTheDocument();
  });

  it('shows error message when fetch fails', () => {
    mockUseTraceAttachment.mockReturnValue({ objectUrl: null, isLoading: false, error: new Error('fail') });
    renderWithProviders(
      <ModelTraceExplorerAttachmentRenderer
        title="Test"
        attachmentId="abc-123"
        traceId="tr-456"
        contentType="image/png"
      />,
    );
    expect(screen.getByText('Failed to load attachment')).toBeInTheDocument();
  });

  it('renders PDF attachments with pdf.js instead of an iframe', async () => {
    mockUseTraceAttachment.mockReturnValue({ objectUrl: 'blob:mock-url', isLoading: false, error: null });
    mockFetchedBytes('%PDF-1.7\n%fake pdf body');
    const { container } = renderWithProviders(
      <ModelTraceExplorerAttachmentRenderer
        title="Test PDF"
        attachmentId="abc-123"
        traceId="tr-456"
        contentType="application/pdf"
      />,
    );
    expect(await screen.findByTestId('pdf-document')).toBeInTheDocument();
    expect(screen.getByText('Page 1')).toBeInTheDocument();
    expect(screen.getByText('Test PDF')).toBeInTheDocument();
    expect(container.querySelector('iframe')).toBeNull();
    expect(global.fetch).toHaveBeenCalledWith('blob:mock-url');
    const { file, options } = mockPdfDocumentProps.mock.calls[0][0];
    expect(new TextDecoder().decode(file.data)).toBe('%PDF-1.7\n%fake pdf body');
    expect(options).toEqual({ isEvalSupported: false });
  });

  it('falls back to a download link when application/pdf bytes are not a PDF', async () => {
    mockUseTraceAttachment.mockReturnValue({ objectUrl: 'blob:mock-url', isLoading: false, error: null });
    mockFetchedBytes('<html><body>not a pdf</body></html>');
    const { container } = renderWithProviders(
      <ModelTraceExplorerAttachmentRenderer
        title="Test PDF"
        attachmentId="abc-123"
        traceId="tr-456"
        contentType="application/pdf"
      />,
    );
    const link = await screen.findByRole('link', { name: 'Download attachment (application/pdf)' });
    expect(link).toHaveAttribute('href', 'blob:mock-url');
    expect(link).toHaveAttribute('download', 'attachment-abc-123');
    expect(screen.queryByTestId('pdf-document')).not.toBeInTheDocument();
    expect(container.querySelector('iframe')).toBeNull();
    expect(mockPdfDocumentProps).not.toHaveBeenCalled();
  });

  it('falls back to a download link when pdf.js fails to parse the PDF', async () => {
    mockUseTraceAttachment.mockReturnValue({ objectUrl: 'blob:mock-url', isLoading: false, error: null });
    mockFetchedBytes('%PDF-1.7\ntruncated');
    mockPdfLoadFails = true;
    renderWithProviders(
      <ModelTraceExplorerAttachmentRenderer
        title="Test PDF"
        attachmentId="abc-123"
        traceId="tr-456"
        contentType="application/pdf"
      />,
    );
    await waitFor(() =>
      expect(screen.getByRole('link', { name: 'Download attachment (application/pdf)' })).toBeInTheDocument(),
    );
    expect(screen.queryByTestId('pdf-document')).not.toBeInTheDocument();
  });
});
