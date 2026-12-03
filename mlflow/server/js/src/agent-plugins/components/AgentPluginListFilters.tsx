import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  TableFilterInput,
  TableFilterLayout,
  ToggleButton,
  TypeaheadComboboxInput,
  TypeaheadComboboxMenu,
  TypeaheadComboboxMenuItem,
  TypeaheadComboboxRoot,
  useComboboxState,
} from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';
import { AgentPluginSourceType } from '../types';
import { AgentPluginSearchInputHelpTooltip } from './AgentPluginSearchInputHelpTooltip';

const ALL_VALUE = 'all';
const SEARCH_FILTER_WIDTH = 240;
const ORGANIZATION_FILTER_WIDTH = 200;
const SOURCE_FILTER_WIDTH = 180;
export const AGENT_PLUGIN_CATALOG_SOURCE_TYPE_OPTIONS: AgentPluginSourceType[] = Object.values(
  AgentPluginSourceType,
) as Array<AgentPluginSourceType>;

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
  isActive,
  onIsActiveChange,
  organization,
  onOrganizationChange,
  organizations,
}: {
  searchFilter: string;
  onSearchFilterChange: (value: string) => void;
  isActive: boolean;
  onIsActiveChange: (value: boolean) => void;
  organization: string;
  onOrganizationChange: (value: string) => void;
  organizations: string[];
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
    </TableFilterLayout>
  );
};
