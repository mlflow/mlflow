/* eslint-disable @databricks/no-singleton-query-client -- OSS MLflow (oss_MLFlowRoot) uses singleton, file copied to OSS */
import React, { useCallback, useMemo } from 'react';
import { Global } from '@emotion/react';
import { ApolloProvider } from '@mlflow/mlflow/src/common/utils/graphQLHooks';
import { RawIntlProvider } from 'react-intl';

import 'font-awesome/css/font-awesome.css';
import './index.css';

import {
  ApplyGlobalStyles,
  DesignSystemEventProvider,
  LegacySkeleton,
  useDesignSystemTheme,
} from '@databricks/design-system';
import '@databricks/design-system/dist/index.css';
import '@databricks/design-system/dist/index-dark.css';
import { Provider } from 'react-redux';
import store from './store';
import { useI18nInit } from './i18n/I18nUtils';
import { DesignSystemContainer } from './common/components/DesignSystemContainer';
import { QueryClientProvider } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { createMlflowQueryClient } from '@mlflow/mlflow/src/shared/web-shared/query-client/createMlflowQueryClient';
import { createApolloClient } from './graphql/client';
// eslint-disable-next-line no-useless-rename
import { MlflowRouter as MlflowRouter } from './MlflowRouter';
import { useMLflowDarkTheme } from './common/hooks/useMLflowDarkTheme';
import { DarkThemeProvider } from './common/contexts/DarkThemeContext';
import { telemetryClient } from './telemetry';
import { ServerInfoProvider } from './experiment-tracking/hooks/useServerInfo';

const DesignTokenCompatibilityStyles = () => {
  const { theme } = useDesignSystemTheme();

  // shortcut: OSS dbui CSS omits these tokens; remove this shim when the vendored stylesheet defines them.
  return (
    <Global
      styles={{
        ':root': {
          '--db-accent-surface': theme.isDarkMode ? '#4299E0' : '#2272B4',
          '--db-accent-text': theme.isDarkMode ? '#4299E0' : '#2272B4',
          '--db-text-on-accent-surface': theme.isDarkMode ? '#11171C' : '#FFFFFF',
          '--db-caution-surface': theme.isDarkMode ? '#5f1b02' : '#fceaca',
          '--db-space-1': `${theme.spacing.xs}px`,
          '--db-space-2': `${theme.spacing.sm}px`,
          '--db-space-4': `${theme.spacing.md}px`,
          '--db-space-6': `${theme.spacing.lg}px`,
          '--db-border-base': theme.colors.border,
          '--db-shape-container-small': `${theme.borders.borderRadiusMd}px`,
          '--db-font-size-xs': '11px',
          '--db-font-size-sm': `${theme.typography.fontSizeSm}px`,
          '--db-font-size-lg': '18px',
          '--db-line-height-base': '20px',
          '--db-font-family': '"DM Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
          '--db-mono-font-family': 'ui-monospace, SFMono-Regular, Menlo, monospace',
          '--db-font-weight-semibold': 600,
          '--db-surface-base': theme.colors.backgroundPrimary,
          '--db-surface-subtle': theme.colors.backgroundSecondary,
          '--db-text-base': theme.isDarkMode ? '#E8ECF0' : '#161616',
          '--db-text-subtle': theme.colors.textSecondary,
          '--db-text-disabled': theme.isDarkMode ? '#5F7281' : '#A2A2A2',
          '--db-negative-text': theme.colors.textValidationDanger,
          '--db-elevation-low':
            '0px 2px 3px -1px rgba(0, 0, 0, 0.05), 0px 1px 0px 0px rgba(0, 0, 0, 0.02)',
        },
      }}
    />
  );
};

export function MLFlowRoot() {
  // eslint-disable-next-line react-hooks/rules-of-hooks
  const intl = useI18nInit();

  // eslint-disable-next-line react-hooks/rules-of-hooks
  const apolloClient = useMemo(() => createApolloClient(), []);
  // eslint-disable-next-line react-hooks/rules-of-hooks
  const queryClient = useMemo(() => createMlflowQueryClient(), []);

  // eslint-disable-next-line react-hooks/rules-of-hooks
  const [isDarkTheme, setIsDarkTheme, MlflowThemeGlobalStyles] = useMLflowDarkTheme();

  // eslint-disable-next-line react-hooks/rules-of-hooks
  const logObservabilityEvent = useCallback((event: any) => {
    telemetryClient.logEvent(event);
  }, []);

  if (!intl) {
    return (
      <DesignSystemContainer>
        <LegacySkeleton />
      </DesignSystemContainer>
    );
  }

  return (
    <ApolloProvider client={apolloClient}>
      <RawIntlProvider value={intl} key={intl.locale}>
        <Provider store={store}>
          <DesignSystemEventProvider callback={logObservabilityEvent}>
            <DesignSystemContainer isDarkTheme={isDarkTheme}>
              <ApplyGlobalStyles />
              <DesignTokenCompatibilityStyles />
              <MlflowThemeGlobalStyles />
              <DarkThemeProvider setIsDarkTheme={setIsDarkTheme}>
                <QueryClientProvider client={queryClient}>
                  <ServerInfoProvider>
                    <MlflowRouter />
                  </ServerInfoProvider>
                </QueryClientProvider>
              </DarkThemeProvider>
            </DesignSystemContainer>
          </DesignSystemEventProvider>
        </Provider>
      </RawIntlProvider>
    </ApolloProvider>
  );
}
