import { ChevronDownIcon, ChevronRightIcon, Typography, useDesignSystemTheme } from '@databricks/design-system';
import { useState } from 'react';
import { FormattedMessage } from 'react-intl';
import { featureDefinitions } from './feature-definitions';
import { LaunchDemoCard } from './LaunchDemoCard';
import { FeatureCard } from './FeatureCard';
import { useLocalStorage } from '@databricks/web-shared/hooks';
import { SERVER_FEATURE_KEYS, useFeatureEnabled } from '../../../experiment-tracking/hooks/useServerInfo';
import { useHomePageViewState } from '../../HomePageViewStateContext';
import { TrackingMcpDrawer } from './TrackingMcpDrawer';

const COLLAPSED_KEY = 'mlflow.home.getting-started.collapsed';
const COLLAPSED_KEY_VERSION = 1;

export const FeaturesSection = () => {
  const { theme } = useDesignSystemTheme();
  const gatewayEnabled = useFeatureEnabled(SERVER_FEATURE_KEYS.GATEWAY);
  const mcpEnabled = useFeatureEnabled(SERVER_FEATURE_KEYS.TRACKING_MCP, false) === true;
  const [mcpOpen, setMcpOpen] = useState(false);
  const { openLogTracesDrawer } = useHomePageViewState();
  const drawerActions: Partial<Record<string, () => void>> = {
    tracing: openLogTracesDrawer,
    'tracking-mcp': () => setMcpOpen(true),
  };

  const [isCollapsed, setIsCollapsed] = useLocalStorage({
    key: COLLAPSED_KEY,
    version: COLLAPSED_KEY_VERSION,
    initialValue: false,
  });

  return (
    <section css={{ display: 'flex', flexDirection: 'column' }}>
      <button
        type="button"
        onClick={() => setIsCollapsed(!isCollapsed)}
        css={{
          display: 'flex',
          alignItems: 'center',
          gap: theme.spacing.xs,
          background: 'none',
          border: 'none',
          padding: 0,
          cursor: 'pointer',
          font: 'inherit',
          color: 'inherit',
        }}
      >
        <Typography.Title level={3} css={{ '&&': { margin: 0 } }}>
          <FormattedMessage defaultMessage="Getting Started" description="Home page features section title" />
        </Typography.Title>
        <span css={{ display: 'inline-flex', alignItems: 'center', color: theme.colors.textSecondary }}>
          {isCollapsed ? <ChevronRightIcon /> : <ChevronDownIcon />}
        </span>
      </button>
      {!isCollapsed && (
        <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.mid, marginTop: theme.spacing.md }}>
          <LaunchDemoCard />
          <div
            css={{
              display: 'flex',
              gap: theme.spacing.sm,
              overflowX: 'auto',
              paddingBottom: theme.spacing.xs,
              scrollbarWidth: 'thin',
              '&::-webkit-scrollbar': {
                height: 4,
              },
              '&::-webkit-scrollbar-thumb': {
                background: theme.colors.borderDecorative,
                borderRadius: theme.borders.borderRadiusFull,
              },
            }}
          >
            {featureDefinitions
              .filter((feature) => feature.id !== 'ai-gateway' || gatewayEnabled)
              .filter((feature) => feature.id !== 'tracking-mcp' || mcpEnabled)
              .map((feature) => (
                <FeatureCard
                  key={feature.id}
                  feature={feature}
                  componentId={feature.componentId}
                  onOpen={drawerActions[feature.id]}
                />
              ))}
          </div>
        </div>
      )}
      {mcpEnabled && mcpOpen && <TrackingMcpDrawer onOpenChange={setMcpOpen} />}
    </section>
  );
};
