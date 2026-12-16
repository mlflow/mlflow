import { McpIcon, Typography } from '@databricks/design-system';
import { FormattedMessage, useIntl } from '@databricks/i18n';

import { Link } from '../../RoutingUtils';
import type { ModelTraceSpanMcpServer } from '../ModelTrace.types';
import { MetadataItem } from '../right-pane/ModelTraceExplorerHeaderMetadataItem';
import { getMcpServerRoute } from './utils';

export const McpServerMetadataItem = ({
  mcpServer,
  spanName,
}: {
  mcpServer: ModelTraceSpanMcpServer;
  spanName?: string;
}) => {
  const intl = useIntl();
  const { name, version, tool } = mcpServer;

  const getTooltip = () => {
    if (version && tool) {
      return intl.formatMessage(
        {
          defaultMessage: 'MCP server: {name}, version {version}, tool {tool}',
          description: 'Tooltip for the MCP server and tool a span is linked to, in the trace explorer span header',
        },
        { name, version, tool },
      );
    }
    if (version) {
      return intl.formatMessage(
        {
          defaultMessage: 'MCP server: {name}, version {version}',
          description: 'Tooltip for the MCP server a span is linked to, in the trace explorer span header',
        },
        { name, version },
      );
    }
    if (tool) {
      return intl.formatMessage(
        {
          defaultMessage: 'MCP server: {name}, version unknown, tool {tool}',
          description:
            'Tooltip for the MCP server and tool a span is linked to, in the trace explorer span header, when the trace does not record which version of the server ran',
        },
        { name, tool },
      );
    }
    return intl.formatMessage(
      {
        defaultMessage: 'MCP server: {name}, version unknown',
        description:
          'Tooltip for the MCP server a span is linked to, in the trace explorer span header, when the trace does not record which version of the server ran',
      },
      { name },
    );
  };

  const serverLink = (
    <Link
      componentId="shared.model-trace-explorer.right-pane-header.mcp-server-link"
      to={getMcpServerRoute({ name, version })}
      target="_blank"
      rel="noreferrer"
    >
      {version
        ? intl.formatMessage(
            {
              defaultMessage: '{name} · {version}',
              description: 'MCP server name and its version, in the trace explorer span header',
            },
            { name, version },
          )
        : name}
    </Link>
  );

  return (
    <MetadataItem tooltip={getTooltip()}>
      <McpIcon css={{ flexShrink: 0 }} />
      <Typography.Text
        color="secondary"
        size="sm"
        css={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', maxWidth: 360 }}
      >
        {tool && tool !== spanName ? (
          <FormattedMessage
            defaultMessage="{server} · {tool}"
            description="MCP server and the tool called on it, in the trace explorer span header"
            values={{ server: serverLink, tool }}
          />
        ) : (
          serverLink
        )}
      </Typography.Text>
    </MetadataItem>
  );
};
