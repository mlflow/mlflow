import {
  SimpleSelect,
  SimpleSelectOption,
  TableFilterInput,
  TableFilterLayout,
  ToggleButton,
} from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';
import { formatAgentPluginSourceLabel } from '../utils';
import type { AgentPluginSourceType } from '../types';
import { AgentPluginSearchInputHelpTooltip } from './AgentPluginSearchInputHelpTooltip';
import { AgentPluginMemberTypeahead, type MemberOption } from './typeaheads/AgentPluginMemberTypeahead';
import { AgentPluginOrganizationTypeahead } from './typeaheads/AgentPluginOrganizationTypeahead';
import { AGENT_PLUGIN_CATALOG_SOURCE_TYPE_OPTIONS, SEARCH_FILTER_WIDTH, SOURCE_FILTER_WIDTH, ALL_VALUE } from './const';

const compactFilterInputProps = (width: number) => ({
  ignoreFilterMediaSizing: true,
  css: { width: '100%' },
  containerProps: { style: { width, flex: '0 0 auto' } },
});

const compactSelectStyles = {
  width: SOURCE_FILTER_WIDTH,
  flex: '0 0 auto',
};

export const AgentPluginListFilters = ({
  searchFilter,
  onSearchFilterChange,
  isActive,
  onIsActiveChange,
  organization,
  onOrganizationChange,
  organizations,
  sourceType,
  onSourceTypeChange,
  member,
  onMemberChange,
}: {
  searchFilter: string;
  onSearchFilterChange: (value: string) => void;
  isActive: boolean;
  onIsActiveChange: (value: boolean) => void;
  organization: string;
  onOrganizationChange: (value: string) => void;
  organizations: string[];
  sourceType: AgentPluginSourceType | undefined;
  onSourceTypeChange: (value: AgentPluginSourceType | undefined) => void;
  member: MemberOption | null;
  onMemberChange: (value: MemberOption | null) => void;
}) => {
  const intl = useIntl();
  const sourceTypeLabel = intl.formatMessage({
    defaultMessage: 'Source',
    description: 'Aria label for Agent Plugin Registry source type filter',
  });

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
      <SimpleSelect
        id="mlflow.agent_plugin_registry.filter.source_type"
        componentId="mlflow.agent_plugin_registry.filter.source_type"
        aria-label={sourceTypeLabel}
        value={sourceType || ALL_VALUE}
        onChange={({ target }) =>
          onSourceTypeChange(target.value === ALL_VALUE ? undefined : (target.value as AgentPluginSourceType))
        }
        css={compactSelectStyles}
      >
        <SimpleSelectOption value={ALL_VALUE}>
          <FormattedMessage
            defaultMessage="All sources"
            description="Agent Plugin catalog source filter option for any source"
          />
        </SimpleSelectOption>
        {AGENT_PLUGIN_CATALOG_SOURCE_TYPE_OPTIONS.map((option) => (
          <SimpleSelectOption key={option} value={option}>
            {formatAgentPluginSourceLabel(option)}
          </SimpleSelectOption>
        ))}
      </SimpleSelect>
      <AgentPluginMemberTypeahead value={member} onChange={onMemberChange} />
    </TableFilterLayout>
  );
};
