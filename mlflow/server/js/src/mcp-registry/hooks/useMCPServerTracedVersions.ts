import { useCallback, useMemo } from 'react';
import { useSearchParamSelector } from '../../common/utils/RoutingUtils';
import { PAGE_PARAM } from '../../experiment-tracking/components/experiment-page/components/traces-v4/hooks/useTracesV4UrlState';
import type { MCPServerVersion } from '../types';

const MCP_VERSION_QUERY_PARAM = 'mcpVersion';

// Undefined while "all traces" is on. Compared deeply, so the same versions keep the same array.
const selectURLVersions = (params: URLSearchParams) =>
  params.has(MCP_VERSION_QUERY_PARAM) ? params.getAll(MCP_VERSION_QUERY_PARAM) : undefined;

/**
 * `tracedVersions` filter the traces: undefined while "all traces" is on, empty while nothing is ticked.
 * `tickedVersions` are shown ticked: every listed version while "all traces" is on.
 *
 * In the URL as a repeatable `mcpVersion`, absent for "all traces" and one empty value for none. Unlisted
 * versions, such as a deleted one, are ignored.
 */
export const useMCPServerTracedVersions = (versions: MCPServerVersion[] | undefined) => {
  const [urlVersions, setSearchParams] = useSearchParamSelector(selectURLVersions);

  const listedVersions = useMemo(() => versions?.map(({ version }) => version) ?? [], [versions]);

  const showAllTraces = urlVersions === undefined;

  const tracedVersions = useMemo(
    () => urlVersions && listedVersions.filter((version) => urlVersions.includes(version)),
    [urlVersions, listedVersions],
  );

  const tickedVersions = tracedVersions ?? listedVersions;

  const writeTracedVersions = useCallback(
    (getNextVersions: (currentVersions: string[] | undefined) => string[] | undefined) => {
      setSearchParams(
        (params) => {
          const nextVersions = getNextVersions(selectURLVersions(params));
          params.delete(MCP_VERSION_QUERY_PARAM);
          // The cursors belong to the old versions; a later page reset would add a history entry Back returns to.
          params.delete(PAGE_PARAM);
          if (nextVersions) {
            (nextVersions.length ? nextVersions : ['']).forEach((version) =>
              params.append(MCP_VERSION_QUERY_PARAM, version),
            );
          }
          return params;
        },
        { replace: true },
      );
    },
    [setSearchParams],
  );

  // While "all traces" is on every version shows ticked, so unticking one keeps the others ticked.
  const toggleTracedVersion = useCallback(
    (version: string) => {
      if (!listedVersions.includes(version)) {
        return;
      }
      writeTracedVersions((currentVersions) => {
        const ticked = currentVersions ?? listedVersions;
        return listedVersions.filter((listedVersion) =>
          listedVersion === version ? !ticked.includes(listedVersion) : ticked.includes(listedVersion),
        );
      });
    },
    [listedVersions, writeTracedVersions],
  );

  const setShowAllTraces = useCallback(
    (allTraces: boolean) => writeTracedVersions(() => (allTraces ? undefined : [])),
    [writeTracedVersions],
  );

  return { showAllTraces, tracedVersions, tickedVersions, toggleTracedVersion, setShowAllTraces };
};
