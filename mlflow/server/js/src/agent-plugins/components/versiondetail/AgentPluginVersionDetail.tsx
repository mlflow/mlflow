import type { ReactNode } from 'react';
import { Spacer, Tabs, Tag, Typography, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';

import { AgentPluginSourceType, type AgentPlugin, type AgentPluginVersion } from '../../types';
import {
  formatAgentPluginSourceLabel,
  formatAgentPluginStatusLabel,
  formatAgentPluginUri,
  STATUS_TAG_COLOR,
} from '../../utils';
import { AgentPluginLatestAliasTag } from '../AgentPluginLatestAliasTag';
import { AgentPluginTags } from '../AgentPluginTags';
import { AliasTag } from '../../../common/components/AliasTag';
import {
  flexColumnGapStyles,
  flexRowStyles,
  flexRowWrapStyles,
  inlineCodeStyles,
  tagListStyles,
} from '../../../common/styles/registry-styles';
import { sanitizeHref } from '../../../common/utils/registryIcons';
import Utils from '../../../common/utils/Utils';
import { isPermissionDeniedError } from '../../../skill-registry/utils';
import { emptyValuePlaceholder } from '../const';
import AgentPluginVersionDetailMembers from './AgentPluginVersionDetailMembers';
import AgentPluginVersionDetailFiles from './AgentPluginVersionDetailFiles';
import AgentPluginVersionDetailJSON from './AgentPluginVersionDetailJSON';
import AgentPluginVersionDetailUsedBy from './AgentPluginVersionDetailUsedBy';

enum PluginTabs {
  MEMBERS = 'members',
  FILES = 'files',
  JSON = 'json',
  USEDBY = 'usedby',
}

const MetadataLabel = ({ children }: { children: ReactNode }) => <Typography.Text bold>{children}</Typography.Text>;

const MetadataValue = ({ children }: { children: ReactNode }) => (
  <Typography.Text css={{ minWidth: 0, overflowWrap: 'anywhere' }}>{children}</Typography.Text>
);

const InlineCode = ({ children }: { children: string }) => {
  const { theme } = useDesignSystemTheme();
  return <code css={inlineCodeStyles(theme)}>{children}</code>;
};

const PaneMessage = ({ children, centered = false }: { children: ReactNode; centered?: boolean }) => {
  const { theme } = useDesignSystemTheme();
  return (
    <div
      css={{
        flex: 1,
        padding: centered ? theme.spacing.lg : theme.spacing.md,
        ...(centered ? { display: 'flex', alignItems: 'center', justifyContent: 'center' } : {}),
      }}
    >
      <Typography.Text color="secondary">{children}</Typography.Text>
    </div>
  );
};

const AgentPluginSourceDetails = ({ version }: { version: AgentPluginVersion }) => {
  const { theme } = useDesignSystemTheme();
  const label = formatAgentPluginSourceLabel(version.source_type);
  const source = version.source?.trim();
  const href = sanitizeHref(source);
  if (!label && !source) {
    return <MetadataValue>{emptyValuePlaceholder}</MetadataValue>;
  }

  return (
    <div
      css={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-start', gap: theme.spacing.xs, minWidth: 0 }}
    >
      <span css={{ ...flexRowStyles(theme), flexWrap: 'wrap', minWidth: 0 }}>
        {label && (
          <Tag componentId="mlflow.agent_plugin_registry.detail.version.source_type" color="charcoal">
            {label}
          </Tag>
        )}
        {source &&
          (href ? (
            <Typography.Link
              componentId="mlflow.agent_plugin_registry.detail.version.source"
              href={href}
              target="_blank"
              rel="noopener noreferrer"
              css={{ maxWidth: '100%', overflowWrap: 'anywhere' }}
            >
              {source}
            </Typography.Link>
          ) : (
            <InlineCode>{source}</InlineCode>
          ))}
      </span>
      {version.subpath && (
        <Typography.Text color="secondary">
          <FormattedMessage
            defaultMessage="Path: {path}"
            description="Agent Plugin version source subpath"
            values={{ path: version.subpath }}
          />
        </Typography.Text>
      )}
      {version.source_type === 'git' && version.ref && (
        <Typography.Text color="secondary">
          <FormattedMessage
            defaultMessage="Ref: {ref}"
            description="Agent Plugin version git ref"
            values={{ ref: version.ref }}
          />
        </Typography.Text>
      )}
      {href && (
        <Typography.Text color="secondary" size="sm">
          <FormattedMessage
            defaultMessage="Opens a third-party site. Check you trust the source before using what it contains."
            description="Warning shown when an Agent Plugin version source links to an external site"
          />
        </Typography.Text>
      )}
    </div>
  );
};

export const AgentPluginVersionDetail = ({
  plugin,
  version,
  isLoading,
  isMissing,
  error,
}: {
  plugin: AgentPlugin;
  version?: AgentPluginVersion;
  isLoading?: boolean;
  isMissing?: boolean;
  error?: Error | null;
}) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();

  if (isLoading) {
    return (
      <PaneMessage>
        <FormattedMessage
          defaultMessage="Loading version..."
          description="Loading state for Agent Plugin version detail"
        />
      </PaneMessage>
    );
  }
  if (isPermissionDeniedError(error)) {
    return (
      <PaneMessage>
        <FormattedMessage
          defaultMessage="You do not have permission to view this version."
          description="Permission denied message for the selected Agent Plugin version"
        />
      </PaneMessage>
    );
  }
  if (error) {
    return (
      <PaneMessage>
        {error.message || (
          <FormattedMessage
            defaultMessage="Failed to load this version."
            description="Agent Plugin detail message when the selected version cannot be loaded"
          />
        )}
      </PaneMessage>
    );
  }
  if (isMissing) {
    return (
      <PaneMessage centered>
        <FormattedMessage
          defaultMessage="This version is no longer available."
          description="Agent Plugin detail message when the selected version is unavailable"
        />
      </PaneMessage>
    );
  }
  if (!version) {
    return (
      <PaneMessage centered>
        <FormattedMessage
          defaultMessage="No version to display."
          description="Agent Plugin detail placeholder when no version can be selected"
        />
      </PaneMessage>
    );
  }

  const isAssembled = version.source_type === AgentPluginSourceType.Assembled;
  const aliases = [
    ...new Set([
      ...plugin.aliases.filter((alias) => alias.version === version.version).map((alias) => alias.alias),
      ...version.aliases,
    ]),
  ].filter((alias) => alias !== 'latest');
  const isLatest = version.version === plugin.latest_version;
  const referenceUris = [
    formatAgentPluginUri(plugin.name, plugin.organization, { version: version.version }),
    ...aliases.map((alias) => formatAgentPluginUri(plugin.name, plugin.organization, { alias })),
  ];

  return (
    <div css={{ flex: 1, paddingBlock: theme.spacing.md, paddingLeft: theme.spacing.md, overflow: 'auto' }}>
      <Typography.Title level={3} withoutMargins>
        <FormattedMessage
          defaultMessage="Viewing version {version}"
          description="Agent Plugin version detail heading"
          values={{ version: version.version }}
        />
      </Typography.Title>

      <Spacer shrinks={false} />
      <div
        css={{
          display: 'grid',
          gridTemplateColumns: '120px minmax(0, 1fr)',
          gridAutoRows: `minmax(${theme.typography.lineHeightLg}, auto)`,
          alignItems: 'flex-start',
          rowGap: theme.spacing.xs,
          columnGap: theme.spacing.sm,
        }}
      >
        <MetadataLabel>
          <FormattedMessage defaultMessage="Aliases:" description="Agent Plugin version aliases label" />
        </MetadataLabel>
        <div css={tagListStyles(theme)}>
          {isLatest && <AgentPluginLatestAliasTag />}
          {aliases.map((alias) => (
            <AliasTag key={alias} value={alias} />
          ))}
          {!isLatest && aliases.length === 0 && (
            <Typography.Hint
              aria-label={intl.formatMessage({
                defaultMessage: 'No aliases',
                description: 'Accessible label for an empty Agent Plugin alias list',
              })}
            >
              {emptyValuePlaceholder}
            </Typography.Hint>
          )}
        </div>

        <MetadataLabel>
          <FormattedMessage defaultMessage="Status:" description="Agent Plugin version stored status label" />
        </MetadataLabel>
        <div css={flexRowWrapStyles(theme)}>
          <Tag
            componentId="mlflow.agent_plugin_registry.detail.version.status"
            color={STATUS_TAG_COLOR[version.status]}
          >
            {formatAgentPluginStatusLabel(intl, version.status)}
          </Tag>
          {version.status_reason && <MetadataValue>{version.status_reason}</MetadataValue>}
        </div>

        <MetadataLabel>
          <FormattedMessage defaultMessage="Kind:" description="Agent Plugin version kind label" />
        </MetadataLabel>
        <MetadataValue>
          {version.source_type == null ? (
            emptyValuePlaceholder
          ) : isAssembled ? (
            <FormattedMessage defaultMessage="Assembled" description="Kind of a plugin made from references" />
          ) : (
            <FormattedMessage defaultMessage="Packaged" description="Kind of a plugin made from a package" />
          )}
        </MetadataValue>

        {version.source_type != null && !isAssembled && (
          <>
            <MetadataLabel>
              <FormattedMessage defaultMessage="Source:" description="Agent Plugin version source label" />
            </MetadataLabel>
            <AgentPluginSourceDetails version={version} />
          </>
        )}

        <MetadataLabel>
          <FormattedMessage
            defaultMessage="Registered at:"
            description="Agent Plugin version creation timestamp label"
          />
        </MetadataLabel>
        <MetadataValue>
          {version.creation_timestamp != null
            ? Utils.formatTimestamp(version.creation_timestamp, intl)
            : emptyValuePlaceholder}
        </MetadataValue>

        {/* Without auth the server records no user, so an empty creator is hidden rather than shown as "—". */}
        {version.created_by && (
          <>
            <MetadataLabel>
              <FormattedMessage defaultMessage="Created by:" description="Agent Plugin version creator label" />
            </MetadataLabel>
            <MetadataValue>{version.created_by}</MetadataValue>
          </>
        )}

        <MetadataLabel>
          <FormattedMessage defaultMessage="Metadata:" description="Agent Plugin version tags label" />
        </MetadataLabel>
        <AgentPluginTags tags={version.tags || {}} wrap />

        <MetadataLabel>
          <FormattedMessage
            defaultMessage="Reference URIs:"
            description="Agent Plugin version and alias reference URI label"
          />
        </MetadataLabel>
        <div css={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-start', gap: theme.spacing.xs }}>
          {referenceUris.map((referenceUri) => (
            <InlineCode key={referenceUri}>{referenceUri}</InlineCode>
          ))}
        </div>
      </div>

      <Tabs.Root
        key={version.version}
        componentId="mlflow.agent_plugin_registry.detail.version_tabs"
        valueHasNoPii
        defaultValue={PluginTabs.MEMBERS}
        css={{ marginTop: theme.spacing.md, '& svg': { width: 14, height: 14 } }}
      >
        <Tabs.List>
          <Tabs.Trigger value={PluginTabs.MEMBERS}>
            <FormattedMessage defaultMessage="Members" description="Agent plugin version detail members tab" />
          </Tabs.Trigger>
          <Tabs.Trigger value={PluginTabs.FILES}>
            <FormattedMessage defaultMessage="Files" description="Agent plugin version detail files tab" />
          </Tabs.Trigger>
          <Tabs.Trigger value={PluginTabs.JSON}>
            <FormattedMessage defaultMessage="plugin.json" description="Agent plugin version detail plugin JSON tab" />
          </Tabs.Trigger>
          <Tabs.Trigger value={PluginTabs.USEDBY}>
            <FormattedMessage
              defaultMessage="Used by agents"
              description="Agent plugin version detail used by agents tab"
            />
          </Tabs.Trigger>
        </Tabs.List>

        <Tabs.Content value={PluginTabs.MEMBERS} css={flexColumnGapStyles(theme, theme.spacing.md)}>
          <AgentPluginVersionDetailMembers version={version} />
        </Tabs.Content>

        <Tabs.Content value={PluginTabs.FILES} css={{ ...flexColumnGapStyles(theme, theme.spacing.md) }}>
          <AgentPluginVersionDetailFiles />
        </Tabs.Content>
        <Tabs.Content value={PluginTabs.JSON} css={{ ...flexColumnGapStyles(theme, theme.spacing.md) }}>
          <AgentPluginVersionDetailJSON manifest={version.plugin_json} />
        </Tabs.Content>
        <Tabs.Content value={PluginTabs.USEDBY} css={{ ...flexColumnGapStyles(theme, theme.spacing.md) }}>
          <AgentPluginVersionDetailUsedBy />
        </Tabs.Content>
      </Tabs.Root>
    </div>
  );
};
