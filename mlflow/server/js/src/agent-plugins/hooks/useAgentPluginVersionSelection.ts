import { useCallback, useEffect } from 'react';

import { isNotFoundError, parseAgentPluginVersion, resolveDefaultAgentPluginVersion } from '../utils';
import { useSearchParams } from '../../common/utils/RoutingUtils';
import { AgentPluginStatus, type AgentPlugin } from '../types';
import { useAgentPluginVersionQuery, useAgentPluginVersionsQuery } from './useAgentPluginVersionQuery';

const VERSION_QUERY_PARAM = 'version';

const useSelectedAgentPluginVersion = () => {
  const [searchParams, setSearchParams] = useSearchParams();

  const versionParam = searchParams.get(VERSION_QUERY_PARAM);

  const setSelectedVersion = useCallback(
    (version: string) => {
      setSearchParams(
        (params) => {
          params.set(VERSION_QUERY_PARAM, version);
          return params;
        },
        { replace: true },
      );
    },
    [setSearchParams],
  );

  return [versionParam, setSelectedVersion] as const;
};

/**
 * Loads the version list and resolves the version selected in the URL. If the loaded pages don't contain that
 * version, fetch it on its own without advancing the rail's pagination.
 */
export const useAgentPluginVersionSelection = (name: string, organization: string, plugin: AgentPlugin | undefined) => {
  const [versionParam, setSelectedVersion] = useSelectedAgentPluginVersion();
  const versionsQuery = useAgentPluginVersionsQuery(name, organization);
  const { versions, isLoading: versionsLoading } = versionsQuery;
  const selectedVersion =
    versionParam == null
      ? plugin
        ? resolveDefaultAgentPluginVersion(plugin, versions)
        : undefined
      : parseAgentPluginVersion(versionParam);

  const fromList = versions.find((version) => version.version === selectedVersion);
  const shouldFetch = selectedVersion != null && !fromList && !versionsLoading;
  const fetched = useAgentPluginVersionQuery(name, organization, selectedVersion, shouldFetch);
  const fetchSettled = shouldFetch && !fetched.isLoading;

  const isMissing =
    (versionParam != null && selectedVersion == null) ||
    (fetchSettled && (isNotFoundError(fetched.error) || fetched.data?.status === AgentPluginStatus.DELETED));
  const currentVersion = isMissing ? undefined : (fromList ?? fetched.data);
  const error = fetchSettled && !isMissing ? (fetched.error ?? undefined) : undefined;
  const isLoading = !currentVersion && !isMissing && !error && (versionsLoading || (shouldFetch && fetched.isLoading));

  // Pick a default version once the plugin (and, without latest_version, the list) is known.
  useEffect(() => {
    if (versionParam == null && selectedVersion != null) setSelectedVersion(selectedVersion);
  }, [versionParam, selectedVersion, setSelectedVersion]);

  return {
    versionsQuery,
    selectedVersion,
    setSelectedVersion,
    currentVersion,
    isLoading,
    isMissing,
    error,
  };
};
