import React from 'react';
import { LegacySkeleton } from '@databricks/design-system';

const GatewayFeatureRequestsChart = React.lazy(() =>
  import('./GatewayFeatureRequestsChart').then((module) => ({ default: module.GatewayFeatureRequestsChart })),
);

export const LazyGatewayFeatureRequestsChart = () => (
  <React.Suspense fallback={<LegacySkeleton active />}>
    <GatewayFeatureRequestsChart />
  </React.Suspense>
);
