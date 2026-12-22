import React from 'react';
import { TitleSkeleton, Typography } from '@databricks/design-system';

/**
 * Props for the StatCard component
 */
export interface StatCardProps {
  icon: React.ReactNode;
  iconColor: string;
  iconBgColor: string;
  value: string | number;
  label: React.ReactNode;
  isLoading?: boolean;
}

/**
 * Reusable stat card component for displaying metrics with an icon
 */
export const StatCard: React.FC<StatCardProps> = ({ icon, iconColor, iconBgColor, value, label, isLoading }) => {
  return (
    <div
      css={{
        display: 'flex',
        alignItems: 'center',
        gap: 'var(--db-space-2)',
        padding: 'var(--db-space-2) var(--db-space-4)',
        backgroundColor: 'var(--db-surface-base)',
        borderRadius: 'var(--db-shape-container-small)',
        border: '1px solid var(--db-border-base)',
        flex: 1,
        minWidth: 160,
      }}
    >
      <div
        css={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          width: 'var(--db-size-6)',
          height: 'var(--db-size-6)',
          borderRadius: 'var(--db-shape-container-small)',
          backgroundColor: iconBgColor,
          color: iconColor,
          flexShrink: 0,
        }}
      >
        {icon}
      </div>
      <div css={{ display: 'flex', flexDirection: 'column' }}>
        {isLoading ? (
          <TitleSkeleton css={{ width: '60%' }} />
        ) : (
          <Typography.Text bold size="lg">
            {value}
          </Typography.Text>
        )}
        <Typography.Text color="secondary" size="sm">
          {label}
        </Typography.Text>
      </div>
    </div>
  );
};

/**
 * Reusable container for tab content with consistent styling
 */
export const TabContentContainer: React.FC<{ children?: React.ReactNode }> = ({ children }) => {
  return (
    <div
      css={{
        display: 'flex',
        flexDirection: 'column',
        gap: 'var(--db-space-6)',
        padding: 'var(--db-space-4) var(--db-space-4) var(--db-space-4) 0',
      }}
    >
      {children}
    </div>
  );
};

/**
 * Reusable grid layout for side-by-side charts
 */
export const ChartGrid: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  return (
    <div
      css={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(400px, 1fr))',
        gap: 'var(--db-space-6)',
      }}
    >
      {children}
    </div>
  );
};
