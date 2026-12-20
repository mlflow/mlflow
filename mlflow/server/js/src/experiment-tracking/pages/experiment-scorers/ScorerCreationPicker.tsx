import { useState } from 'react';
import {
  Button,
  CodeIcon,
  DialogCombobox,
  DialogComboboxContent,
  DialogComboboxCustomButtonTriggerWrapper,
  DialogComboboxHintRow,
  DialogComboboxOptionList,
  DialogComboboxOptionListSearch,
  DialogComboboxOptionListSelectItem,
  DialogComboboxSectionHeader,
  PlusIcon,
  SparkleDoubleIcon,
} from '@databricks/design-system';
import { FormattedMessage, useIntl } from '@databricks/i18n';

import { SCORER_TYPE, ScorerEvaluationScope } from './constants';
import { useTemplateOptions } from './llmScorerUtils';
import { LLM_TEMPLATE } from './types';

export type ScorerCreationOption =
  | { type: typeof SCORER_TYPE.CUSTOM_CODE }
  | { type: typeof SCORER_TYPE.LLM; template: string; scope: ScorerEvaluationScope };

export function ScorerCreationPicker({ onSelect }: { onSelect: (option: ScorerCreationOption) => void }) {
  const intl = useIntl();
  const [open, setOpen] = useState(false);
  const [search, setSearch] = useState('');
  const changeOpen = (nextOpen: boolean) => {
    setOpen(nextOpen);
    if (!nextOpen) {
      setSearch('');
    }
  };
  const { templateOptions: traceTemplates } = useTemplateOptions(ScorerEvaluationScope.TRACES);
  const { templateOptions: sessionTemplates } = useTemplateOptions(ScorerEvaluationScope.SESSIONS);
  const customCode = {
    value: SCORER_TYPE.CUSTOM_CODE,
    label: intl.formatMessage({
      defaultMessage: 'Custom code judge',
      description: 'Menu item text to create a new custom code judge',
    }),
    hint: intl.formatMessage({
      defaultMessage: 'Define a judge in Python',
      description: 'Description of the custom code option in the judge creation picker',
    }),
  };
  const groups = [
    {
      label: intl.formatMessage({
        defaultMessage: 'Custom judges',
        description: 'Custom options in the judge creation picker',
      }),
      options: [customCode, ...traceTemplates.filter(({ value }) => value === LLM_TEMPLATE.CUSTOM)],
      scope: ScorerEvaluationScope.TRACES,
    },
    {
      label: intl.formatMessage({
        defaultMessage: 'Trace templates',
        description: 'Trace options in the judge creation picker',
      }),
      options: traceTemplates.filter(({ value }) => value !== LLM_TEMPLATE.CUSTOM),
      scope: ScorerEvaluationScope.TRACES,
    },
    {
      label: intl.formatMessage({
        defaultMessage: 'Session templates',
        description: 'Session options in the judge creation picker',
      }),
      options: sessionTemplates.filter(({ value }) => value !== LLM_TEMPLATE.CUSTOM),
      scope: ScorerEvaluationScope.SESSIONS,
    },
  ];
  const query = search.trim().toLowerCase();
  const items = groups.flatMap(({ label, options, scope }) => {
    const matches = options.filter(({ label, hint }) => (label + ' ' + hint).toLowerCase().includes(query));
    if (!matches.length) {
      return [];
    }
    return [
      <DialogComboboxSectionHeader key={label}>{label}</DialogComboboxSectionHeader>,
      ...matches.map(({ value, label, hint }) => (
        <DialogComboboxOptionListSelectItem
          key={value}
          value={value}
          checked={false}
          icon={value === SCORER_TYPE.CUSTOM_CODE ? <CodeIcon /> : <SparkleDoubleIcon />}
          onChange={() => {
            changeOpen(false);
            onSelect(
              value === SCORER_TYPE.CUSTOM_CODE
                ? { type: SCORER_TYPE.CUSTOM_CODE }
                : { type: SCORER_TYPE.LLM, template: value, scope },
            );
          }}
        >
          {label}
          <DialogComboboxHintRow>{hint}</DialogComboboxHintRow>
        </DialogComboboxOptionListSelectItem>
      )),
    ];
  });
  const searchLabel = intl.formatMessage({
    defaultMessage: 'Search judge templates',
    description: 'Search label for the judge creation picker',
  });

  return (
    <DialogCombobox
      componentId="mlflow.experiment-scorers.creation-picker"
      id="mlflow-experiment-scorers-creation-picker"
      label={searchLabel}
      open={open}
      onOpenChange={changeOpen}
    >
      <DialogComboboxCustomButtonTriggerWrapper>
        <Button componentId="mlflow.experiment-scorers.new-scorer-button" type="primary" icon={<PlusIcon />}>
          <FormattedMessage defaultMessage="New judge" description="Button that opens the judge creation picker" />
        </Button>
      </DialogComboboxCustomButtonTriggerWrapper>
      <DialogComboboxContent align="end" minWidth={340} maxHeight={390}>
        <DialogComboboxOptionList>
          <DialogComboboxOptionListSearch
            aria-label={searchLabel}
            placeholder={searchLabel}
            controlledValue={search}
            setControlledValue={setSearch}
          >
            {items}
          </DialogComboboxOptionListSearch>
        </DialogComboboxOptionList>
      </DialogComboboxContent>
    </DialogCombobox>
  );
}
