import type { ReactNode } from 'react';
import React from 'react';
import { SectionErrorBoundary } from '../../../common/components/error-boundaries/SectionErrorBoundary';

export const RunPageLazyTab = ({
  tab,
  resetKey,
  fallback,
  children,
}: {
  tab: string;
  resetKey: string;
  fallback: NonNullable<ReactNode> | null;
  children: ReactNode;
}) => (
  <SectionErrorBoundary key={`${tab}:${resetKey}`}>
    <React.Suspense fallback={fallback}>{children}</React.Suspense>
  </SectionErrorBoundary>
);
