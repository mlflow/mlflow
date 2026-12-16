import { memo } from 'react';
import { TableSkeleton } from '@databricks/design-system';
import { FormattedMessage } from 'react-intl';
import { useActiveWorkspace } from '../../workspaces/utils/WorkspaceUtils';
import { buildMCPServerTraceFilter } from '../traceFilter';
import { MCPRegistryEmptyState } from './MCPRegistryEmptyState';
import { WorkspaceTracesView } from './WorkspaceTracesView';

/**
 * Server names are unique only within a workspace, so the key holds the workspace, then a `:`, which no server
 * name contains.
 */
const getMCPServerTracesPersistenceId = (workspace: string | null, serverName: string) =>
  workspace ? `mcp-server.${workspace}:${serverName}` : `mcp-server.${serverName}`;

const MCPServerNoTracesState = ({ isFilteredByVersion }: { isFilteredByVersion: boolean }) => (
  <MCPRegistryEmptyState
    fullHeight
    title={
      <FormattedMessage
        defaultMessage="No traces found"
        description="Title of the empty state of the traces view of an MCP server, shown when no trace is linked to it"
      />
    }
    description={
      isFilteredByVersion ? (
        <FormattedMessage
          defaultMessage="No traces linked to the selected versions were found in the experiments you can access."
          description="Description of the empty state of the traces view of an MCP server, shown when no trace is linked to any of the selected versions"
        />
      ) : (
        <FormattedMessage
          defaultMessage="No traces linked to this MCP server were found in the experiments you can access."
          description="Description of the empty state of the traces view of an MCP server, shown when no trace is linked to the server"
        />
      )
    }
  />
);

const MCPServerNoVersionSelectedState = () => (
  <MCPRegistryEmptyState
    fullHeight
    title={
      <FormattedMessage
        defaultMessage="No version selected"
        description="Title of the empty state of the traces mode of the MCP server details page, shown when the All traces toggle is off and no version is ticked"
      />
    }
    description={
      <FormattedMessage
        defaultMessage="Select one or more versions, or All traces, to view traces."
        description="Description of the empty state of the traces mode of the MCP server details page, shown when the All traces toggle is off and no version is ticked"
      />
    }
  />
);

interface MCPServerTracesViewProps {
  serverName: string;
  /** Memoized. Undefined shows every trace linked to the server, even without a version; empty shows none. */
  versions?: string[];
  isLoadingVersions?: boolean;
}

/** Searches every readable experiment of the active workspace. */
export const MCPServerTracesView = memo(function MCPServerTracesView({
  serverName,
  versions,
  isLoadingVersions = false,
}: MCPServerTracesViewProps) {
  const activeWorkspace = useActiveWorkspace();
  // Versions ticked in the URL count only once the list confirms them.
  if (versions && isLoadingVersions) {
    return <TableSkeleton lines={4} />;
  }
  return (
    <WorkspaceTracesView
      baseFilter={versions?.length === 0 ? null : buildMCPServerTraceFilter({ serverName, versions })}
      persistenceId={getMCPServerTracesPersistenceId(activeWorkspace, serverName)}
      cacheScope={activeWorkspace ?? undefined}
      noTracesState={<MCPServerNoTracesState isFilteredByVersion={versions !== undefined} />}
      nothingSelectedState={<MCPServerNoVersionSelectedState />}
    />
  );
});
