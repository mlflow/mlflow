import type { ReactNode } from 'react';

import { Tooltip, useDesignSystemTheme } from '@databricks/design-system';

export const MetadataItem = ({ children, tooltip }: { children: ReactNode; tooltip: ReactNode }) => {
  const { theme } = useDesignSystemTheme();

  return (
    <Tooltip componentId="shared.model-trace-explorer.right-pane-header-metadata-tooltip" content={tooltip}>
      <span
        css={{
          display: 'inline-flex',
          alignItems: 'center',
          gap: theme.spacing.xs,
          minWidth: 0,
          color: theme.colors.textSecondary,
          svg: {
            color: theme.colors.textSecondary,
            width: 12,
            height: 12,
          },
        }}
      >
        {children}
      </span>
    </Tooltip>
  );
};
