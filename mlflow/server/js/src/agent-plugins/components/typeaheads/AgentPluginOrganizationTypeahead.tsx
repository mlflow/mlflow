import {
  useComboboxState,
  TypeaheadComboboxRoot,
  TypeaheadComboboxInput,
  TypeaheadComboboxMenu,
  TypeaheadComboboxMenuItem,
} from '@databricks/design-system';
import { useMemo, useState, useEffect, useCallback } from 'react';
import { useIntl } from 'react-intl';
import { TYPEAHEAD_FILTER_WIDTH } from '../const';
const normalizeOrganization = (value: string) => value.trim().replace(/^@/, '');

export const AgentPluginOrganizationTypeahead = ({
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
    <div css={{ width: TYPEAHEAD_FILTER_WIDTH, flex: '0 0 auto' }}>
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
