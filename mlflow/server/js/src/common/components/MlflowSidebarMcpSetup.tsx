import { LinkIcon, Tooltip, useDesignSystemTheme } from '@databricks/design-system';
import React, { lazy, useState } from 'react';
import { useIntl } from 'react-intl';
import { SERVER_FEATURE_KEYS, useFeatureEnabled } from '../../experiment-tracking/hooks/useServerInfo';
import { getSidebarItemStyles } from './MlflowSidebarLink';

const TrackingMcpDrawer = lazy(() =>
  import('../../home/components/features/TrackingMcpDrawer').then(({ TrackingMcpDrawer }) => ({
    default: TrackingMcpDrawer,
  })),
);

export const MlflowSidebarMcpSetup = ({ collapsed }: { collapsed: boolean }) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const enabled = useFeatureEnabled(SERVER_FEATURE_KEYS.TRACKING_MCP, false);
  const [open, setOpen] = useState(false);

  if (!enabled) return null;

  const label = intl.formatMessage({
    defaultMessage: 'Connect via MCP',
    description: 'Sidebar action opening the tracking server MCP connection drawer',
  });
  return (
    <>
      <Tooltip
        componentId="mlflow.sidebar.tracking_mcp.tooltip"
        open={!collapsed ? false : undefined}
        content={label}
        side="right"
        delayDuration={0}
      >
        <button
          type="button"
          aria-label={label}
          aria-haspopup="dialog"
          onClick={() => setOpen(true)}
          css={{
            ...getSidebarItemStyles(theme, collapsed),
            background: 'transparent',
            border: 'none',
            cursor: 'pointer',
            font: 'inherit',
          }}
        >
          <LinkIcon />
          {!collapsed && label}
        </button>
      </Tooltip>
      {open && (
        <React.Suspense fallback={null}>
          <TrackingMcpDrawer onOpenChange={setOpen} />
        </React.Suspense>
      )}
    </>
  );
};
