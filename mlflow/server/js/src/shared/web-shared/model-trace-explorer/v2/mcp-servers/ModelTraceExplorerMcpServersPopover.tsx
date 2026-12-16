import { McpIcon, Typography } from '@databricks/design-system';
import { FormattedMessage, useIntl } from '@databricks/i18n';

import { ModelTraceExplorerLinkedItemsPopover } from '../../linked-items/ModelTraceExplorerLinkedItemsPopover';
import { getMcpServerRoute } from './utils';

// A trace can link any number of servers; the popover lists the first ones and counts the rest.
const MAX_LISTED_MCP_SERVERS = 50;

export interface ModelTraceExplorerMcpServersPopoverProps {
  serverNames: string[];
}

export const ModelTraceExplorerMcpServersPopover = ({
  serverNames,
}: ModelTraceExplorerMcpServersPopoverProps): JSX.Element | null => {
  const intl = useIntl();

  if (serverNames.length === 0) {
    return null;
  }

  const mcpServersLabel = intl.formatMessage(
    {
      defaultMessage: '{count, plural, one {# linked MCP server} other {# linked MCP servers}}',
      description: 'Number of distinct MCP servers linked to the spans of a trace, shown in the trace explorer header',
    },
    { count: serverNames.length },
  );
  const triggerLabel = intl.formatMessage(
    {
      defaultMessage: '{mcpServersLabel} in trace metadata',
      description: 'Accessible label for the MCP servers used by a trace in the trace explorer metadata',
    },
    { mcpServersLabel },
  );

  const unlistedCount = serverNames.length - MAX_LISTED_MCP_SERVERS;

  return (
    <ModelTraceExplorerLinkedItemsPopover
      componentId="shared.model-trace-explorer.mcp-servers-popover"
      trigger={{
        componentId: 'shared.model-trace-explorer.mcp-servers-metadata',
        icon: <McpIcon />,
        label: mcpServersLabel,
        ariaLabel: triggerLabel,
      }}
      title={intl.formatMessage({
        defaultMessage: 'Linked MCP servers',
        description:
          'Title for the popover listing the MCP servers linked to the spans of a trace in the trace explorer',
      })}
      items={serverNames.slice(0, MAX_LISTED_MCP_SERVERS).map((name) => ({
        key: name,
        label: name,
        to: getMcpServerRoute({ name }),
        componentId: 'shared.model-trace-explorer.mcp-servers-popover.server-link',
      }))}
      footer={
        unlistedCount > 0 ? (
          <Typography.Text color="secondary">
            <FormattedMessage
              defaultMessage="{count, plural, one {and # more MCP server} other {and # more MCP servers}}"
              description="Last line of the popover listing the MCP servers linked to the spans of a trace in the trace explorer, counting the servers left out of the list"
              values={{ count: unlistedCount }}
            />
          </Typography.Text>
        ) : undefined
      }
    />
  );
};
