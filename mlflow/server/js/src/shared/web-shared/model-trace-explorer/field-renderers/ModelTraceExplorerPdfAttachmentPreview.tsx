import React, { useCallback, useState } from 'react';

import { LegacySkeleton } from '@databricks/design-system';

import { useQuery } from '../../query-client/queryClient';

// "%PDF-"
const PDF_MAGIC_BYTES = [0x25, 0x50, 0x44, 0x46, 0x2d];

export const hasPdfMagicBytes = (bytes: Uint8Array): boolean =>
  bytes.length >= PDF_MAGIC_BYTES.length && PDF_MAGIC_BYTES.every((byte, index) => bytes[index] === byte);

const LazyModelTraceExplorerPdfDocument = React.lazy(() => import('./ModelTraceExplorerPdfDocument'));

/**
 * Renders a PDF attachment with pdf.js (canvas only, no text or annotation layers) instead of
 * handing the blob to the browser's document viewer. Bytes that don't start with the PDF header,
 * or that pdf.js fails to parse, render `fallback` instead.
 */
export const ModelTraceExplorerPdfAttachmentPreview = ({
  objectUrl,
  attachmentId,
  fallback,
}: {
  objectUrl: string;
  attachmentId: string;
  fallback: React.ReactNode;
}): React.ReactElement => {
  const [loadFailed, setLoadFailed] = useState(false);
  const { data: pdfBytes, isLoading } = useQuery({
    queryKey: ['traceAttachmentPdfBytes', objectUrl],
    queryFn: async () => {
      const response = await fetch(objectUrl);
      const bytes = new Uint8Array(await response.arrayBuffer());
      return hasPdfMagicBytes(bytes) ? bytes : null;
    },
    retry: false,
    refetchOnWindowFocus: false,
  });

  const handleLoadError = useCallback(() => setLoadFailed(true), []);

  if (isLoading) {
    return <LegacySkeleton />;
  }

  if (!pdfBytes || loadFailed) {
    return <>{fallback}</>;
  }

  return (
    <React.Suspense fallback={<LegacySkeleton />}>
      <LazyModelTraceExplorerPdfDocument data={pdfBytes} attachmentId={attachmentId} onLoadError={handleLoadError} />
    </React.Suspense>
  );
};
