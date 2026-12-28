import React from 'react';
import { LegacySkeleton } from '@databricks/design-system';

const TraceTagValuesChart = React.lazy(() =>
  import('./TraceTagValuesChart').then((module) => ({ default: module.TraceTagValuesChart })),
);

export const LazyTraceTagValuesChart = () => (
  <React.Suspense fallback={<LegacySkeleton active />}>
    <TraceTagValuesChart />
  </React.Suspense>
);
