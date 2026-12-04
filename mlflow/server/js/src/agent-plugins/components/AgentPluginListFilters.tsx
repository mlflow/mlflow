import { TableFilterInput, TableFilterLayout, ToggleButton } from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';
import { AgentPluginSearchInputHelpTooltip } from './AgentPluginSearchInputHelpTooltip';
import { AgentPluginMemberTypeahead, type MemberOption } from './typeaheads/AgentPluginMemberTypeahead';
import { AgentPluginOrganizationTypeahead } from './typeaheads/AgentPluginOrganizationTypeahead';
import { EMPTY_MEMBER_NAMES, SEARCH_FILTER_WIDTH, ALL_VALUE } from './const';

const compactFilterInputProps = (width: number) => ({
  ignoreFilterMediaSizing: true,
  css: { width: '100%' },
  containerProps: { style: { width, flex: '0 0 auto' } },
});

export const AgentPluginListFilters = ({
  searchFilter,
  onSearchFilterChange,
  isActive,
  onIsActiveChange,
  organization,
  onOrganizationChange,
  organizations,
  member,
  onMemberChange,
  skillNames = EMPTY_MEMBER_NAMES,
  mcpServerNames = EMPTY_MEMBER_NAMES,
}: {
  searchFilter: string;
  onSearchFilterChange: (value: string) => void;
  isActive: boolean;
  onIsActiveChange: (value: boolean) => void;
  organization: string;
  onOrganizationChange: (value: string) => void;
  organizations: string[];
  member: MemberOption | null;
  onMemberChange: (value: MemberOption | null) => void;
  skillNames?: string[];
  mcpServerNames?: string[];
}) => {
  const intl = useIntl();

  return (
    <TableFilterLayout css={{ marginBottom: '16px', width: '100%' }}>
      <TableFilterInput
        placeholder={intl.formatMessage({
          defaultMessage: 'Search Agent Plugins',
          description: 'Placeholder for Agent Plugin Registry free-text search',
        })}
        componentId="mlflow.agent_plugin_registry.search"
        value={searchFilter}
        onChange={(e) => onSearchFilterChange(e.target.value)}
        suffix={<AgentPluginSearchInputHelpTooltip />}
        {...compactFilterInputProps(SEARCH_FILTER_WIDTH)}
      />
      <ToggleButton
        componentId="mlflow.agent_plugin_registry.filter.active"
        pressed={isActive}
        onPressedChange={(pressed) => onIsActiveChange(pressed)}
        aria-label={intl.formatMessage({
          defaultMessage: 'Filter by active status',
          description: 'Aria label for Agent Plugin Registry active status filter toggle',
        })}
      >
        <FormattedMessage
          defaultMessage="Active"
          description="Filter toggle for agent plugins with an active latest version"
        />
      </ToggleButton>
      <AgentPluginOrganizationTypeahead
        key={organization || ALL_VALUE}
        organization={organization}
        onOrganizationChange={onOrganizationChange}
        organizations={organizations}
      />
      <AgentPluginMemberTypeahead value={member} onChange={onMemberChange} />
    </TableFilterLayout>
  );
};
