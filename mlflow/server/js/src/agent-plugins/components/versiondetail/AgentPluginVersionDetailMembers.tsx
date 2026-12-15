import type { ReactNode } from 'react';
import {
  Table,
  TableCell,
  TableHeader,
  TableRow,
  Tag,
  Typography,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { FormattedMessage, FormattedNumber, useIntl } from 'react-intl';

import { Link } from '../../../common/utils/RoutingUtils';
import MCPRegistryRoutes from '../../../mcp-registry/routes';
import SkillRegistryRoutes from '../../../skill-registry/routes';
import { formatSkillIdentity, parsePinnedSkillUri } from '../../../skill-registry/utils';
import type { AgentPluginStatus, AgentPluginVersion } from '../../types';
import { formatAgentPluginStatusLabel, STATUS_TAG_COLOR } from '../../utils';
import { emptyValuePlaceholder } from '../const';

const memberLinkStyles = {
  // Override Du Bois typography's nested link colors, including hover and focus.
  '&&:any-link': { color: 'inherit' },
  '&:hover': { textDecoration: 'underline' },
  '&:focus-visible': { outline: '2px solid currentColor', outlineOffset: 1 },
};

const MemberState = ({ status }: { status?: AgentPluginStatus }) => {
  const intl = useIntl();
  return status ? (
    <Tag color={STATUS_TAG_COLOR[status]} componentId="mlflow.agent_plugin_registry.detail.members.state">
      {formatAgentPluginStatusLabel(intl, status)}
    </Tag>
  ) : (
    <Typography.Text color="secondary">
      <FormattedMessage defaultMessage="Unavailable" description="Agent Plugin member state is unavailable" />
    </Typography.Text>
  );
};

const SkillMemberRow = ({ uri, status }: { uri: string; status?: AgentPluginStatus }) => {
  const pinned = parsePinnedSkillUri(uri);

  return (
    <TableRow>
      <TableCell>
        <Tag color="indigo" componentId="mlflow.agent_plugin_registry.detail.members.skill_name">
          {pinned ? (
            <Link
              componentId="mlflow.agent_plugin_registry.detail.members.skill_link"
              to={SkillRegistryRoutes.getSkillDetailRoute(pinned.name, pinned.organization, pinned.version)}
              css={memberLinkStyles}
            >
              {formatSkillIdentity(pinned.name, pinned.organization)}
            </Link>
          ) : (
            uri
          )}
        </Tag>
      </TableCell>
      <TableCell>{pinned?.version ?? emptyValuePlaceholder}</TableCell>
      <TableCell>
        <MemberState status={status} />
      </TableCell>
    </TableRow>
  );
};

const MCPServerMemberRow = ({
  name,
  version,
  status,
}: {
  name: string;
  version?: string;
  status?: AgentPluginStatus;
}) => (
  <TableRow>
    <TableCell>
      <Tag color="teal" componentId="mlflow.agent_plugin_registry.detail.members.mcp_name">
        <Link
          componentId="mlflow.agent_plugin_registry.detail.members.mcp_link"
          to={MCPRegistryRoutes.getMCPServerDetailRoute(name, version)}
          css={memberLinkStyles}
        >
          {name}
        </Link>
      </Tag>
    </TableCell>
    <TableCell>{version ?? emptyValuePlaceholder}</TableCell>
    <TableCell>
      <MemberState status={status} />
    </TableCell>
  </TableRow>
);

const MemberTable = ({
  headingId,
  title,
  color,
  emptyMessage,
  rows,
}: {
  headingId: string;
  title: ReactNode;
  color: 'indigo' | 'teal';
  emptyMessage: ReactNode;
  rows: ReactNode[];
}) => {
  const { theme } = useDesignSystemTheme();

  return (
    <section aria-labelledby={headingId}>
      <div css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.xs, marginBottom: theme.spacing.xs }}>
        <Typography.Title id={headingId} level={4} withoutMargins>
          {title}
        </Typography.Title>
        <Tag color={color} componentId="mlflow.agent_plugin_registry.detail.members.count">
          <FormattedNumber value={rows.length} />
        </Tag>
      </div>
      {rows.length === 0 ? (
        <Typography.Text color="secondary">{emptyMessage}</Typography.Text>
      ) : (
        <Table size="small" noMinHeight>
          <TableRow isHeader>
            <TableHeader componentId="mlflow.agent_plugin_registry.detail.members.name_header">
              <FormattedMessage defaultMessage="Member" description="Agent Plugin member name column header" />
            </TableHeader>
            <TableHeader componentId="mlflow.agent_plugin_registry.detail.members.reference_header">
              <FormattedMessage
                defaultMessage="Pinned version"
                description="Agent Plugin member pinned version column header"
              />
            </TableHeader>
            <TableHeader componentId="mlflow.agent_plugin_registry.detail.members.state_header">
              <FormattedMessage defaultMessage="State" description="Agent Plugin member version state column header" />
            </TableHeader>
          </TableRow>
          {rows}
        </Table>
      )}
    </section>
  );
};

const AgentPluginVersionDetailMembers = ({ version }: { version: AgentPluginVersion }) => (
  <>
    <MemberTable
      headingId="agent-plugin-skill-members-heading"
      color="indigo"
      title={<FormattedMessage defaultMessage="Skills" description="Agent Plugin version skill members heading" />}
      emptyMessage={
        <FormattedMessage defaultMessage="No skills in this version." description="Empty Agent Plugin skill members" />
      }
      rows={(version.skills ?? []).map((uri) => (
        <SkillMemberRow key={uri} uri={uri} status={version.dev_member_metadata?.skill_statuses?.[uri]} />
      ))}
    />
    <MemberTable
      headingId="agent-plugin-mcp-members-heading"
      color="teal"
      title={<FormattedMessage defaultMessage="MCP servers" description="Agent Plugin version MCP members heading" />}
      emptyMessage={
        <FormattedMessage
          defaultMessage="No MCP servers in this version."
          description="Empty Agent Plugin MCP members"
        />
      }
      rows={Object.keys(version.mcp_servers ?? {}).map((name) => (
        <MCPServerMemberRow key={name} name={name} {...version.dev_member_metadata?.mcp_versions?.[name]} />
      ))}
    />
  </>
);

export default AgentPluginVersionDetailMembers;
