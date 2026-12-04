import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  TypeaheadComboboxInput,
  TypeaheadComboboxMenu,
  TypeaheadComboboxMenuItem,
  TypeaheadComboboxRoot,
  TypeaheadComboboxSectionHeader,
  useComboboxState,
} from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';
import { TYPEAHEAD_FILTER_WIDTH } from '../const';
import { useAgentPluginMembers } from '../../hooks/useAgentPluginMembers';
import { formatSkillIdentity } from '../../../skill-registry/utils';
import { parseSkillIdentityInput } from '../../../skill-registry/sourceLocation';

export enum MemberKind {
  SKILL = 'skill',
  MCP = 'mcp',
}

export type MemberOption =
  | { kind: MemberKind.SKILL; name: string; organization: string }
  | { kind: MemberKind.MCP; name: string };

const getLabel = (item: MemberOption | null | undefined): string => {
  if (!item) return '';

  return item.kind === MemberKind.SKILL ? formatSkillIdentity(item.name, item.organization) : item.name;
};

const getMemberKey = (item: MemberOption | null | undefined): string => (item ? `${item.kind}:${getLabel(item)}` : '');

type MemberTypeaheadProps = {
  value: MemberOption | null;
  onChange: (value: MemberOption | null) => void;
};

export const AgentPluginMemberTypeahead = ({ value, onChange }: MemberTypeaheadProps) => {
  const intl = useIntl();
  const [query, setQuery] = useState('');
  const [isOpen, setIsOpen] = useState(false);

  const { skills, mcpServerNames, isFetching, error } = useAgentPluginMembers(isOpen);

  const items = useMemo(() => {
    const text = query.trim();
    const needle = text.toLowerCase();

    const skillOptions: MemberOption[] = skills.map(({ name, organization }) => ({
      kind: MemberKind.SKILL,
      name,
      organization,
    }));
    const mcpOptions: MemberOption[] = mcpServerNames.map((name) => ({ kind: MemberKind.MCP, name }));

    if (text) {
      const identity = parseSkillIdentityInput(text);
      if (!('error' in identity)) {
        skillOptions.push({ kind: MemberKind.SKILL, ...identity });
      }
      mcpOptions.push({ kind: MemberKind.MCP, name: text });
    }

    const uniqueOptions = new Map([...skillOptions, ...mcpOptions].map((item) => [getMemberKey(item), item]));
    return [...uniqueOptions.values()].filter((item) => getLabel(item).toLowerCase().includes(needle));
  }, [query, skills, mcpServerNames]);

  const applyValue = useCallback(
    (next: MemberOption | null | undefined) => {
      if (next === undefined) return;
      if (getMemberKey(next) === getMemberKey(value)) return;

      queueMicrotask(() => onChange(next));
    },
    [value, onChange],
  );

  const comboboxState = useComboboxState<MemberOption>({
    componentId: 'mlflow.agent_plugin_registry.filter.member',
    allItems: items,
    items,
    setItems: useCallback(() => {}, []),
    setInputValue: setQuery,
    multiSelect: false,
    allowNewValue: false,
    preventUnsetOnBlur: true,
    itemToString: getLabel,
    formValue: value ?? undefined,
    formOnChange: applyValue,
    initialInputValue: getLabel(value),
    onIsOpenChange: ({ isOpen }) => setIsOpen(Boolean(isOpen)),
  });

  const { setInputValue } = comboboxState;
  useEffect(() => {
    setInputValue(getLabel(value));
  }, [value, setInputValue]);

  const label = intl.formatMessage({
    defaultMessage: 'Any member',
    description: 'Placeholder for the combined agent plugin member filter',
  });

  return (
    <div css={{ width: TYPEAHEAD_FILTER_WIDTH, flex: '0 0 auto' }}>
      <TypeaheadComboboxRoot id="mlflow.agent_plugin_registry.filter.member" comboboxState={comboboxState}>
        <TypeaheadComboboxInput
          aria-label={label}
          placeholder={label}
          comboboxState={comboboxState}
          formOnChange={applyValue}
          allowClear
          clearInputValueOnFocus
          showComboboxToggleButton
        />
        <TypeaheadComboboxMenu
          loading={isFetching}
          comboboxState={comboboxState}
          matchTriggerWidth
          emptyText={
            error
              ? intl.formatMessage({
                  defaultMessage: 'Unable to load suggestions. Type a name to filter.',
                  description: 'Fallback when agent plugin member suggestions fail to load',
                })
              : undefined
          }
        >
          {items.flatMap((item, index) => [
            // Add the headers in based on first element or first non-skill element
            index === 0 || items[index - 1].kind !== item.kind ? (
              <TypeaheadComboboxSectionHeader key={`header:${item.kind}`}>
                {item.kind === MemberKind.SKILL ? (
                  <FormattedMessage defaultMessage="Skills" description="Heading for skill member filter suggestions" />
                ) : (
                  <FormattedMessage
                    defaultMessage="MCP Servers"
                    description="Heading for MCP server filter suggestions"
                  />
                )}
              </TypeaheadComboboxSectionHeader>
            ) : null,
            <TypeaheadComboboxMenuItem key={getMemberKey(item)} item={item} index={index} comboboxState={comboboxState}>
              {getLabel(item)}
            </TypeaheadComboboxMenuItem>,
          ])}
        </TypeaheadComboboxMenu>
      </TypeaheadComboboxRoot>
    </div>
  );
};
