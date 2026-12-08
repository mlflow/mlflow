import { useEffect } from 'react';

import { isNotFoundError, parseAgentPluginVersion, resolveDefaultAgentPluginVersion } from '../utils';
import { useCallback } from 'react';
import { useSearchParams } from '../../common/utils/RoutingUtils';
import { AgentPluginStatus, type AgentPlugin } from '../types';
import { useAgentPluginVersionQuery, useAgentPluginVersionsQuery } from './useAgentPluginVersionQuery';

const VERSION_QUERY_PARAM = 'version';

const useSelectedAgentPluginVersion = () => {
  const [searchParams, setSearchParams] = useSearchParams();

  const selectedVersion = parseAgentPluginVersion(searchParams.get(VERSION_QUERY_PARAM));

  const setSelectedVersion = useCallback(
    (version: string | undefined) => {
      setSearchParams(
        (params) => {
          if (version == null) {
            params.delete(VERSION_QUERY_PARAM);
          } else {
            params.set(VERSION_QUERY_PARAM, version);
          }
          return params;
        },
        { replace: true },
      );
    },
    [setSearchParams],
  );

  return [selectedVersion, setSelectedVersion] as const;
};

/**
 * Loads the version list and resolves the version selected in the URL. A selected version outside the loaded
 * page is fetched on its own; a deleted or missing one is reported as missing rather than as an error.
 * Copied from skills registry
 */
export const useAgentPluginVersionSelection = (name: string, organization: string, plugin: AgentPlugin | undefined) => {
  const [selectedVersion, setSelectedVersion] = useSelectedAgentPluginVersion();
  const versionsQuery = useAgentPluginVersionsQuery(name, organization);
  const { data: versions, isLoading: versionsLoading } = versionsQuery;

  const fromList = versions?.find((version) => version.version === selectedVersion);
  const shouldFetch = selectedVersion != null && !fromList && !versionsLoading;
  const fetched = useAgentPluginVersionQuery(name, organization, selectedVersion, shouldFetch);
  const fetchSettled = shouldFetch && !fetched.isLoading;

  const isMissing =
    fetchSettled && (isNotFoundError(fetched.error) || fetched.data?.status === AgentPluginStatus.DELETED);
  const currentVersion = isMissing ? undefined : (fromList ?? fetched.data);
  const error = fetchSettled && !isMissing ? (fetched.error ?? undefined) : undefined;
  const isLoading =
    selectedVersion != null && !currentVersion && !isMissing && !error && (versionsLoading || fetched.isLoading);

  // Pick a default version once the plugin (and, without latest_version, the list) is known.
  useEffect(() => {
    if (selectedVersion != null || !plugin) return;
    if (plugin.latest_version == null && versionsLoading) return;
    const next = resolveDefaultAgentPluginVersion(plugin, versions);
    if (next != null) setSelectedVersion(next);
  }, [selectedVersion, plugin, versions, versionsLoading, setSelectedVersion]);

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
