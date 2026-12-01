import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  SimpleSelect,
  SimpleSelectOption,
  TableFilterInput,
  TableFilterLayout,
  TypeaheadComboboxInput,
  TypeaheadComboboxMenu,
  TypeaheadComboboxMenuItem,
  TypeaheadComboboxRoot,
  useComboboxState,
} from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';
import { formatAgentPluginSourceLabel, formatAgentPluginStatusLabel } from '../utils';
import { AgentPluginStatus } from '../types';
import { AgentPluginSourceType } from '../types';
import { AgentPluginSearchInputHelpTooltip } from './AgentPluginSearchInputHelpTooltip';

const ALL_VALUE = 'all';
const SEARCH_FILTER_WIDTH = 240;
const ORGANIZATION_FILTER_WIDTH = 200;
const SOURCE_FILTER_WIDTH = 180;
export const AGENT_PLUGIN_CATALOG_SOURCE_TYPE_OPTIONS: AgentPluginSourceType[] = Object.values(
  AgentPluginSourceType,
) as Array<AgentPluginSourceType>;
export const AGENT_PLUGIN_STATUS_OPTIONS: AgentPluginStatus[] = Object.values(
  AgentPluginStatus,
) as Array<AgentPluginStatus>;

const compactFilterInputProps = (width: number) => ({
  ignoreFilterMediaSizing: true,
  css: { width: '100%' },
  containerProps: { style: { width, flex: '0 0 auto' } },
});

const compactSelectStyles = {
  width: SOURCE_FILTER_WIDTH,
  flex: '0 0 auto',
};

const normalizeOrganization = (value: string) => value.trim().replace(/^@/, '');

const AgentPluginOrganizationTypeahead = ({
  organization,
  onOrganizationChange,
  organizations,
}: {
  organization: string;
  onOrganizationChange: (value: string) => void;
  organizations: string[];
}) => {
  const intl = useIntl();
  const items = useMemo(() => organizations.filter(Boolean).map((org) => `@${org}`), [organizations]);
  const [filteredItems, setFilteredItems] = useState(items);

  useEffect(() => {
    setFilteredItems(items);
  }, [items]);

  const selected = organization ? `@${organization}` : undefined;
  const applyOrganization = useCallback(
    (item: string | null | undefined) => {
      const next = typeof item === 'string' ? normalizeOrganization(item) : '';
      if (next === organization) {
        return;
      }
      queueMicrotask(() => onOrganizationChange(next));
    },
    [organization, onOrganizationChange],
  );

  const comboboxState = useComboboxState<string>({
    componentId: 'mlflow.agent_plugin_registry.filter.organization',
    allItems: items,
    items: filteredItems,
    setItems: setFilteredItems,
    multiSelect: false,
    allowNewValue: true,
    itemToString: (item) => item ?? '',
    matcher: (item, query) => {
      const needle = query.replace(/^@/, '').toLowerCase();
      return item?.replace(/^@/, '').toLowerCase().includes(needle) ?? false;
    },
    formValue: selected,
    initialInputValue: selected ?? '',
    formOnChange: applyOrganization,
  });

  return (
    <div css={{ width: ORGANIZATION_FILTER_WIDTH, flex: '0 0 auto' }}>
      <TypeaheadComboboxRoot id="mlflow.agent_plugin_registry.filter.organization" comboboxState={comboboxState}>
        <TypeaheadComboboxInput
          placeholder={intl.formatMessage({
            defaultMessage: 'All organizations',
            description:
              'Placeholder for Agent Plugin Registry organization typeahead when no organization is selected',
          })}
          comboboxState={comboboxState}
          formOnChange={applyOrganization}
          allowClear
          clearInputValueOnFocus={false}
          showComboboxToggleButton
        />
        <TypeaheadComboboxMenu comboboxState={comboboxState} matchTriggerWidth>
          {filteredItems.map((item, index) => (
            <TypeaheadComboboxMenuItem key={item} item={item} index={index} comboboxState={comboboxState}>
              {item}
            </TypeaheadComboboxMenuItem>
          ))}
        </TypeaheadComboboxMenu>
      </TypeaheadComboboxRoot>
    </div>
  );
};

export const AgentPluginListFilters = ({
  searchFilter,
  onSearchFilterChange,
  status,
  onStatusChange,
  organization,
  onOrganizationChange,
  organizations,
  sourceType,
  onSourceTypeChange,
  tagKey,
  onTagKeyChange,
  tagValue,
  onTagValueChange,
}: {
  searchFilter: string;
  onSearchFilterChange: (value: string) => void;
  status: AgentPluginStatus | undefined;
  onStatusChange: (value: AgentPluginStatus | undefined) => void;
  organization: string;
  onOrganizationChange: (value: string) => void;
  organizations: string[];
  sourceType: AgentPluginSourceType | undefined;
  onSourceTypeChange: (value: AgentPluginSourceType | undefined) => void;
  tagKey: string;
  onTagKeyChange: (value: string) => void;
  tagValue: string;
  onTagValueChange: (value: string) => void;
}) => {
  const intl = useIntl();
  const sourceTypeLabel = intl.formatMessage({
    defaultMessage: 'Source',
    description: 'Aria label for Agent Plugin Registry source type filter',
  });
  const statusLabel = intl.formatMessage({
    defaultMessage: 'Status',
    description: 'Aria label for Agent Plugin Registry status filter',
  });
  const tagKeyLabel = intl.formatMessage({
    defaultMessage: 'Tag key',
    description: 'Label for the agent plugin tag-key filter',
  });
  const tagValueLabel = intl.formatMessage({
    defaultMessage: 'Tag value',
    description: 'Label for the agent plugin tag-value filter',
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
      <AgentPluginOrganizationTypeahead
        key={organization || ALL_VALUE}
        organization={organization}
        onOrganizationChange={onOrganizationChange}
        organizations={organizations}
      />
      <SimpleSelect
        id="mlflow.agent_plugin_registry.filter.status"
        componentId="mlflow.agent_plugin_registry.filter.status"
        aria-label={statusLabel}
        value={status || ALL_VALUE}
        onChange={({ target }) =>
          onStatusChange(target.value === ALL_VALUE ? undefined : (target.value as AgentPluginStatus))
        }
        css={compactSelectStyles}
      >
        <SimpleSelectOption value={ALL_VALUE}>
          <FormattedMessage
            defaultMessage="All statuses"
            description="Agent Plugin catalog source filter option for any status"
          />
        </SimpleSelectOption>
        {AGENT_PLUGIN_STATUS_OPTIONS.map((option) => (
          <SimpleSelectOption key={option} value={option}>
            {formatAgentPluginStatusLabel(option)}
          </SimpleSelectOption>
        ))}
      </SimpleSelect>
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
      <TableFilterInput
        componentId="mlflow.agent_plugin_registry.filter.tag_key"
        aria-label={tagKeyLabel}
        placeholder={tagKeyLabel}
        value={tagKey}
        onChange={(event) => onTagKeyChange(event.target.value)}
        {...compactFilterInputProps(160)}
      />
      <TableFilterInput
        componentId="mlflow.agent_plugin_registry.filter.tag_value"
        aria-label={tagValueLabel}
        placeholder={tagValueLabel}
        value={tagValue}
        onChange={(event) => onTagValueChange(event.target.value)}
        {...compactFilterInputProps(160)}
      />
    </TableFilterLayout>
  );
};
