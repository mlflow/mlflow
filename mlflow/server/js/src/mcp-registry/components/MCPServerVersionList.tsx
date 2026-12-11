import { useCallback } from 'react';
import { Empty, Tag, ToggleButton, Typography, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';

import { RegistryVersionList, type RegistryVersionRowMode } from '../../common/components/RegistryVersionList';
import { flexColumnGapStyles, flexRowWrapStyles, textEllipsisStyles } from '../styles';
import type { MCPServerVersion } from '../types';
import { MCPServerDetailViewMode } from '../types';
import { STATUS_TAG_COLOR } from '../utils';
import { MCPServerVersionDiffSelectorButton } from './MCPServerVersionDiffSelectorButton';
import { MCPServerAliasesCell } from './MCPServerAliasesCell';
import Utils from '../../common/utils/Utils';

const getVersionKey = (version: MCPServerVersion) => version.version;

export interface MCPServerVersionTracesSelection {
  tickedVersions: string[];
  onToggleVersion: (version: string) => void;
  showAllTraces: boolean;
  onShowAllTracesChange: (showAllTraces: boolean) => void;
}

const MCPServerVersionSummary = ({
  version,
  serverDisplayName,
  aliases,
}: {
  version: MCPServerVersion;
  serverDisplayName: string;
  aliases: string[];
}) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();

  const rawTitle = version.server_json?.title;
  const versionTitle = rawTitle && rawTitle !== serverDisplayName ? rawTitle : undefined;

  return (
    <div css={flexColumnGapStyles(theme)}>
      <div css={flexRowWrapStyles(theme)}>
        <Typography.Text bold>
          <FormattedMessage
            defaultMessage="{version}"
            description="MCP server version item label"
            values={{ version: version.version }}
          />
        </Typography.Text>
        <Tag componentId="mlflow.mcp_registry.detail.version_status_tag" color={STATUS_TAG_COLOR[version.status]}>
          {version.status}
        </Tag>
        <MCPServerAliasesCell aliases={aliases} />
      </div>
      {versionTitle && (
        <Typography.Text size="sm" color="secondary" css={textEllipsisStyles} title={versionTitle}>
          {versionTitle}
        </Typography.Text>
      )}
      {version.creation_timestamp && (
        <Typography.Text size="sm" color="secondary">
          {Utils.formatTimestamp(version.creation_timestamp, intl)}
        </Typography.Text>
      )}
    </div>
  );
};

interface MCPServerVersionListBaseProps {
  versions?: MCPServerVersion[];
  selectedVersion?: string;
  comparedVersion?: string;
  onSelectVersion: (version: string) => void;
  onSelectComparedVersion?: (version: string) => void;
  isLoading?: boolean;
  serverDisplayName: string;
  aliasesByVersion: Record<string, string[]>;
  hasMoreVersions?: boolean;
}

type MCPServerVersionListProps = MCPServerVersionListBaseProps &
  (
    | { mode: MCPServerDetailViewMode.TRACES; tracesSelection: MCPServerVersionTracesSelection }
    | {
        mode?: MCPServerDetailViewMode.PREVIEW | MCPServerDetailViewMode.COMPARE;
        /** Read only in the traces mode. */
        tracesSelection?: MCPServerVersionTracesSelection;
      }
  );

export const MCPServerVersionList = (props: MCPServerVersionListProps) => {
  const {
    versions,
    selectedVersion,
    comparedVersion,
    onSelectVersion,
    onSelectComparedVersion,
    isLoading,
    serverDisplayName,
    aliasesByVersion,
    hasMoreVersions,
  } = props;
  const intl = useIntl();
  const renderVersion = useCallback(
    (version: MCPServerVersion) => (
      <MCPServerVersionSummary
        version={version}
        serverDisplayName={serverDisplayName}
        aliases={aliasesByVersion[version.version] || []}
      />
    ),
    [serverDisplayName, aliasesByVersion],
  );

  const rowMode: RegistryVersionRowMode | undefined =
    props.mode === MCPServerDetailViewMode.COMPARE
      ? {
          type: 'compare',
          comparedKey: comparedVersion,
          renderControls: (version, { isSelected, isCompared }) => (
            <MCPServerVersionDiffSelectorButton
              isSelectedBaseline={isSelected}
              isSelectedCompared={isCompared}
              onSelectBaseline={() => onSelectVersion(version)}
              onSelectCompared={() => onSelectComparedVersion?.(version)}
            />
          ),
        }
      : props.mode === MCPServerDetailViewMode.TRACES
        ? {
            type: 'select',
            selectedKeys: props.tracesSelection.tickedVersions,
            onToggle: props.tracesSelection.onToggleVersion,
            headerAction: (
              <ToggleButton
                componentId="mlflow.mcp_registry.detail.versions.all_traces"
                size="small"
                pressed={props.tracesSelection.showAllTraces}
                onPressedChange={props.tracesSelection.onShowAllTracesChange}
              >
                <FormattedMessage
                  defaultMessage="All traces"
                  description="Toggle in the header of the MCP server versions table in traces mode. Pressed, it shows every trace linked to the server and every version is ticked; unpressed, only the traces of the ticked versions are shown"
                />
              </ToggleButton>
            ),
            getSelectLabel: (version) =>
              intl.formatMessage(
                {
                  defaultMessage: 'Select version {version}',
                  description: 'Aria label for the checkbox of a row of the MCP server versions table in traces mode',
                },
                { version },
              ),
          }
        : undefined;

  return (
    <RegistryVersionList
      versions={versions}
      getVersionKey={getVersionKey}
      renderVersion={renderVersion}
      selectedKey={selectedVersion}
      onSelect={onSelectVersion}
      header={intl.formatMessage({
        defaultMessage: 'Versions',
        description: 'Header for the version column in the MCP server versions table',
      })}
      componentId="mlflow.mcp_registry.detail.versions"
      emptyState={
        <Empty
          title={
            <FormattedMessage defaultMessage="No versions" description="Empty state when MCP server has no versions" />
          }
          description={null}
        />
      }
      isLoading={isLoading}
      hasMoreVersions={hasMoreVersions}
      rowMode={rowMode}
    />
  );
};
