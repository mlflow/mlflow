import { useCallback, useMemo, useRef, useState } from 'react';
import { useReactTable_unverifiedWithReact18 as useReactTable } from '@databricks/web-shared/react-table';
import type { CursorPaginationProps } from '@databricks/design-system';
import {
  CursorPagination,
  Table,
  TableCell,
  TableHeader,
  TableRow,
  TableSkeletonRows,
  Tag,
  Tooltip,
  useDesignSystemTheme,
} from '@databricks/design-system';
import type { CellContext, ColumnDef } from '@tanstack/react-table';
import { flexRender, getCoreRowModel } from '@tanstack/react-table';
import { FormattedMessage, useIntl } from 'react-intl';

import {
  formatAgentPluginIdentity,
  formatAgentPluginOrganization,
  formatAgentPluginSourceLabel,
  isAgentPluginDimmed,
  STATUS_TAG_COLOR,
} from '../utils';
import { Link } from '../../common/utils/RoutingUtils';
import Utils from '../../common/utils/Utils';
import { AgentPluginStatus, type AgentPlugin } from '../types';
import AgentPluginRegistryRoutes from '../routes';
import { flexRowStyles, textEllipsisStyles, noShrinkStyles } from '../../common/styles/registry-styles';
import { AgentPluginIcon } from './AgentPluginIcon';
import { AgentPluginsEmptyState } from './AgentPluginsEmptyState';
import { AgentPluginTags } from './AgentPluginTags';
import { emptyValuePlaceholder as emptyCellPlaceholder } from './const';

const coreRowModel = getCoreRowModel<AgentPlugin>();
const getRowId = (row: AgentPlugin) => formatAgentPluginIdentity(row.name, row.organization);

const getAgentPluginTableColumnFlex = (columnId: string) => {
  if (columnId === 'description') return 2;
  if (columnId === 'use') return '0 0 72px';
  return 1;
};

const AgentPluginMembersCell = ({ row }: CellContext<AgentPlugin, unknown>) => {
  const { skills, mcp_servers: mcpServers } = row.original.asset_counts;

  if (!skills && !mcpServers) return emptyCellPlaceholder;

  return (
    <div>
      {skills > 0 && (
        <Tag color="indigo" componentId="mlflow.agent_plugin_registry.table.skill_count">
          <FormattedMessage
            defaultMessage="{count, plural, one {# skill} other {# skills}}"
            description="Skill member count in the agent plugin table"
            values={{ count: skills }}
          />
        </Tag>
      )}
      {mcpServers > 0 && (
        <Tag color="teal" componentId="mlflow.agent_plugin_registry.table.mcp_server_count">
          <FormattedMessage
            defaultMessage="{count, plural, one {# mcp server} other {# mcp servers}}"
            description="MCP member count in the agent plugin table"
            values={{ count: mcpServers }}
          />
        </Tag>
      )}
    </div>
  );
};

const AgentPluginNameCell = ({ row }: CellContext<AgentPlugin, unknown>) => {
  const { theme } = useDesignSystemTheme();
  return (
    <span css={{ ...flexRowStyles(theme), minWidth: 0, width: '100%' }}>
      <AgentPluginIcon icons={row.original.icons} name={row.original.name} />
      <Tooltip content={row.original.name} componentId="mlflow.agent_plugin_registry.table.name_tooltip">
        <span css={{ minWidth: 0, flex: 1, ...textEllipsisStyles }}>
          <Link
            componentId="mlflow.agent_plugin_registry.table.name_link"
            to={AgentPluginRegistryRoutes.getDetailRoute(row.original.name, row.original.organization)}
            css={{ ...textEllipsisStyles, display: 'block' }}
          >
            {row.original.name}
          </Link>
        </span>
      </Tooltip>
    </span>
  );
};

const AgentPluginDescriptionCell = ({ getValue }: CellContext<AgentPlugin, unknown>) => {
  const value = getValue() as string | null | undefined;
  const ref = useRef<HTMLSpanElement>(null);
  const [isTruncated, setIsTruncated] = useState(false);

  const checkTruncation = useCallback(() => {
    if (ref.current) {
      setIsTruncated(ref.current.scrollWidth > ref.current.clientWidth);
    }
  }, []);

  if (!value) return emptyCellPlaceholder;

  const content = (
    <span ref={ref} onMouseEnter={checkTruncation} css={{ display: 'block', ...textEllipsisStyles }}>
      {value}
    </span>
  );

  return isTruncated ? (
    <Tooltip content={value} componentId="mlflow.agent_plugin_registry.table.description_tooltip">
      {content}
    </Tooltip>
  ) : (
    content
  );
};

const AgentPluginStatusCell = ({ row }: CellContext<AgentPlugin, unknown>) => {
  const status = row.original.status;
  if (!status) return emptyCellPlaceholder;
  return (
    <Tag componentId="mlflow.agent_plugin_registry.table.status" color={STATUS_TAG_COLOR[status]}>
      {status === AgentPluginStatus.ACTIVE ? (
        <FormattedMessage defaultMessage="Active" description="Agent plugin catalog status label for active" />
      ) : status === AgentPluginStatus.DRAFT ? (
        <FormattedMessage defaultMessage="Draft" description="Agent plugin catalog status label for draft" />
      ) : status === AgentPluginStatus.DEPRECATED ? (
        <FormattedMessage defaultMessage="Deprecated" description="Agent plugin catalog status label for deprecated" />
      ) : (
        status
      )}
    </Tag>
  );
};

const AgentPluginSourceCell = ({ row }: CellContext<AgentPlugin, unknown>) => {
  const label = formatAgentPluginSourceLabel(row.original.source_type);
  if (!label) return '-';
  return (
    <Tag componentId="mlflow.agent_plugin_registry.table.source" color="charcoal">
      {label}
    </Tag>
  );
};

const AgentPluginUseCell = ({ row }: CellContext<AgentPlugin, unknown>) => <>TODO</>;

const useAgentPluginTableColumns = () => {
  const intl = useIntl();
  return useMemo(() => {
    const columns: ColumnDef<AgentPlugin>[] = [
      {
        header: intl.formatMessage({
          defaultMessage: 'Name',
          description: 'Header for the name column in the Agent Plugin Registry table',
        }),
        id: 'name',
        cell: AgentPluginNameCell,
      },
      {
        header: intl.formatMessage({
          defaultMessage: 'Organization',
          description: 'Header for the organization column in the Agent Plugin Registry table',
        }),
        id: 'organization',
        accessorFn: (row) => formatAgentPluginOrganization(row.organization) || emptyCellPlaceholder,
      },
      {
        header: intl.formatMessage({
          defaultMessage: 'Description',
          description: 'Header for the description column in the Agent Plugin Registry table',
        }),
        accessorKey: 'description',
        id: 'description',
        cell: AgentPluginDescriptionCell,
      },
      {
        header: intl.formatMessage({
          defaultMessage: 'Latest version',
          description: 'Header for the latest version column in the Agent Plugin Registry table',
        }),
        id: 'latestVersion',
        accessorFn: (row) => (row.latest_version != null ? `v${row.latest_version}` : emptyCellPlaceholder),
      },
      {
        header: intl.formatMessage({
          defaultMessage: 'Members',
          description: 'Header for the members column in the Agent Plugin Registry table',
        }),
        id: 'members',
        cell: AgentPluginMembersCell,
      },
      {
        header: intl.formatMessage({
          defaultMessage: 'Status',
          description: 'Header for the derived parent status column in the Agent Plugin Registry table',
        }),
        id: 'status',
        cell: AgentPluginStatusCell,
      },
      {
        header: intl.formatMessage({
          defaultMessage: 'Source',
          description: 'Header for the parent source type column in the Agent Plugin Registry table',
        }),
        id: 'source',
        cell: AgentPluginSourceCell,
      },
      {
        header: intl.formatMessage({
          defaultMessage: 'Last modified',
          description: 'Header for the last modified column in the Agent Plugin Registry table',
        }),
        id: 'lastModified',
        accessorFn: ({ last_updated_timestamp }) =>
          last_updated_timestamp ? Utils.formatTimestamp(last_updated_timestamp, intl) : emptyCellPlaceholder,
      },
      {
        header: intl.formatMessage({
          defaultMessage: 'Tags',
          description: 'Header for the last modified column in the Agent Plugin Registry table',
        }),
        id: 'tags',
        cell: ({ row }) => <AgentPluginTags tags={row.original.tags} />,
      },
      {
        header: intl.formatMessage({
          defaultMessage: 'Use',
          description: 'Header for the use-agent-plugin action column in the Agent Plugin Registry table',
        }),
        id: 'use',
        cell: AgentPluginUseCell,
      },
    ];
    return columns;
  }, [intl]);
};

export const AgentPluginListTable = ({
  agentPlugins,
  hasNextPage,
  hasPreviousPage,
  isLoading,
  isFiltered,
  onCreateAgentPlugin,
  onNextPage,
  onPreviousPage,
  pageSizeSelect,
}: {
  agentPlugins?: AgentPlugin[];
  hasNextPage: boolean;
  hasPreviousPage: boolean;
  isLoading?: boolean;
  isFiltered?: boolean;
  onCreateAgentPlugin?: () => void;
  onNextPage: () => void;
  onPreviousPage: () => void;
  pageSizeSelect?: CursorPaginationProps['pageSizeSelect'];
}) => {
  const { theme } = useDesignSystemTheme();
  const columns = useAgentPluginTableColumns();

  const table = useReactTable('mlflow/server/js/src/agent-plugins/components/AgentPluginListTable.tsx', {
    data: agentPlugins ?? [],
    columns,
    getCoreRowModel: coreRowModel,
    getRowId,
  });

  const isEmptyList = !isLoading && (!agentPlugins || agentPlugins.length === 0);
  const pagination = (
    <CursorPagination
      hasNextPage={hasNextPage}
      hasPreviousPage={hasPreviousPage}
      onNextPage={onNextPage}
      onPreviousPage={onPreviousPage}
      pageSizeSelect={pageSizeSelect}
      componentId="mlflow.agent_plugin_registry.table.pagination"
    />
  );
  // The table drops its pagination while it shows an empty state, so an empty later page keeps it here instead.
  const emptyState = isEmptyList ? (
    <>
      <AgentPluginsEmptyState isFiltered={isFiltered} onCreatePlugin={onCreateAgentPlugin} />
      {(hasNextPage || hasPreviousPage) && (
        <div css={{ display: 'flex', justifyContent: 'flex-end', paddingBlock: theme.spacing.sm }}>{pagination}</div>
      )}
    </>
  ) : null;

  return (
    <Table scrollable pagination={pagination} empty={emptyState}>
      <TableRow isHeader>
        {table.getLeafHeaders().map((header) => (
          <TableHeader
            componentId="mlflow.agent_plugin_registry.table.header"
            key={header.id}
            align="left"
            style={{ flex: getAgentPluginTableColumnFlex(header.column.id) }}
          >
            {flexRender(header.column.columnDef.header, header.getContext())}
          </TableHeader>
        ))}
      </TableRow>
      {isLoading ? (
        <TableSkeletonRows table={table} />
      ) : (
        table.getRowModel().rows.map((row) => {
          const isDimmed = isAgentPluginDimmed(row.original);
          return (
            <TableRow key={row.id} css={{ height: theme.general.buttonHeight }}>
              {row.getAllCells().map((cell) => (
                <TableCell
                  key={cell.id}
                  css={{
                    alignItems: 'center',
                    minWidth: 0,
                    overflow: 'hidden',
                    ...(cell.column.id === 'use' ? noShrinkStyles : {}),
                  }}
                  align="left"
                  style={{
                    flex: getAgentPluginTableColumnFlex(cell.column.id),
                    opacity: isDimmed ? 0.5 : 1,
                  }}
                >
                  {flexRender(cell.column.columnDef.cell, cell.getContext())}
                </TableCell>
              ))}
            </TableRow>
          );
        })
      )}
    </Table>
  );
};
