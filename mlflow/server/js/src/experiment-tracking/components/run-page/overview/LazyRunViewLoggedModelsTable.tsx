import React from 'react';
import type { ComponentProps } from 'react';
import { TableSkeleton } from '@databricks/design-system';
import { SectionErrorBoundary } from '../../../../common/components/error-boundaries/SectionErrorBoundary';
import type { RunViewLoggedModelsTable as RunViewLoggedModelsTableComponent } from './RunViewLoggedModelsTable';

export type RunViewLoggedModelsTableProps = ComponentProps<typeof RunViewLoggedModelsTableComponent>;

// The table pulls in ag-grid, which a run without logged models never renders.
const RunViewLoggedModelsTable = React.lazy(() =>
  import('./RunViewLoggedModelsTable').then((module) => ({ default: module.RunViewLoggedModelsTable })),
);

export const LazyRunViewLoggedModelsTable = (props: RunViewLoggedModelsTableProps) => (
  <SectionErrorBoundary>
    <React.Suspense fallback={<TableSkeleton lines={3} />}>
      <RunViewLoggedModelsTable {...props} />
    </React.Suspense>
  </SectionErrorBoundary>
);
