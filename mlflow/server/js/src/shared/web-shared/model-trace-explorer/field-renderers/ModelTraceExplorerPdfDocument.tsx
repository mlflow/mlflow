import { useCallback, useMemo, useState } from 'react';
import { Document, Page, pdfjs } from 'react-pdf';

import { Pagination, Spinner, useDesignSystemTheme } from '@databricks/design-system';
import { setupReactPDFWorker } from '@mlflow/mlflow/src/experiment-tracking/components/artifact-view-components/utils/setupReactPDFWorker';

setupReactPDFWorker(pdfjs);

// Font programs embedded in the PDF are interpreted instead of compiled with `new Function`.
const PDF_DOCUMENT_OPTIONS = { isEvalSupported: false };

const ModelTraceExplorerPdfDocument = ({
  data,
  attachmentId,
  onLoadError,
}: {
  data: Uint8Array;
  attachmentId: string;
  onLoadError: () => void;
}) => {
  const { theme } = useDesignSystemTheme();
  const [numPages, setNumPages] = useState(1);
  const [currentPage, setCurrentPage] = useState(1);

  // pdf.js transfers the buffer to its worker, so hand it a copy.
  const file = useMemo(() => ({ data: data.slice() }), [data]);

  const handleLoadSuccess = useCallback(({ numPages: loadedNumPages }: { numPages: number }) => {
    setNumPages(loadedNumPages);
    setCurrentPage(1);
  }, []);

  return (
    <div
      aria-label={`PDF Attachment ${attachmentId}`}
      role="document"
      css={{
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        gap: theme.spacing.sm,
        maxHeight: 600,
        overflow: 'auto',
        padding: theme.spacing.sm,
        border: `1px solid ${theme.colors.border}`,
        borderRadius: theme.borders.borderRadiusSm,
      }}
    >
      <Pagination
        componentId="shared.model-trace-explorer.attachment-pdf-pagination"
        currentPageIndex={currentPage}
        numTotal={numPages}
        pageSize={1}
        hideOnSinglePage
        onChange={setCurrentPage}
      />
      <Document
        file={file}
        options={PDF_DOCUMENT_OPTIONS}
        onLoadSuccess={handleLoadSuccess}
        onLoadError={onLoadError}
        loading={<Spinner />}
      >
        <Page pageNumber={currentPage} loading={<Spinner />} renderTextLayer={false} renderAnnotationLayer={false} />
      </Document>
    </div>
  );
};

export default ModelTraceExplorerPdfDocument;
