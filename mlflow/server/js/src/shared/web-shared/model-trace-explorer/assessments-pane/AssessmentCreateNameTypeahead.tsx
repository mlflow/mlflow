import type { Dispatch, SetStateAction } from 'react';
import { useCallback, useEffect, useMemo, useState } from 'react';

import {
  FormUI,
  TypeaheadComboboxInput,
  TypeaheadComboboxMenu,
  TypeaheadComboboxMenuItem,
  TypeaheadComboboxRoot,
  TypeaheadComboboxSectionHeader,
  TypeaheadComboboxSeparator,
  useComboboxState,
} from '@databricks/design-system';
import { defineMessages, FormattedMessage, useIntl } from '@databricks/i18n';

import type { AssessmentSchema } from '../contexts/AssessmentSchemaContext';
import { useAssessmentSchemas } from '../contexts/AssessmentSchemaContext';

const placeholderMessages = defineMessages({
  feedback: {
    defaultMessage: 'Enter a feedback name',
    description: 'Placeholder for the feedback name typeahead',
  },
  expectation: {
    defaultMessage: 'Enter an expectation name',
    description: 'Placeholder for the expectation name typeahead',
  },
});

const getDefaultSchema = (name: string): AssessmentSchema => ({
  name,
  assessmentType: 'feedback',
  dataType: 'boolean',
});

export const AssessmentCreateNameTypeahead = ({
  name,
  setName,
  nameError,
  setNameError,
  handleChangeSchema,
  assessmentType,
}: {
  name: string;
  setName: Dispatch<SetStateAction<string>>;
  nameError: React.ReactNode | null;
  setNameError: Dispatch<SetStateAction<React.ReactNode | null>>;
  handleChangeSchema: (schema: AssessmentSchema | null) => void;
  assessmentType: 'feedback' | 'expectation';
}) => {
  const { schemas, recentFeedbackSchemas } = useAssessmentSchemas();
  const intl = useIntl();
  const recentNames = useMemo(
    () => new Set(assessmentType === 'feedback' ? recentFeedbackSchemas.map((schema) => schema.name) : []),
    [assessmentType, recentFeedbackSchemas],
  );
  const orderedSchemas = useMemo(
    () =>
      recentNames.size === 0
        ? schemas
        : [...recentFeedbackSchemas, ...schemas.filter((schema) => !recentNames.has(schema.name))],
    [recentFeedbackSchemas, recentNames, schemas],
  );
  const schemaNames = useMemo(() => orderedSchemas.map((schema) => schema.name), [orderedSchemas]);

  const [selectedItem, setSelectedItem] = useState<AssessmentSchema | null>(null);
  const [itemsTest, setItemsTest] = useState<(AssessmentSchema | null)[]>(orderedSchemas);

  const items = useMemo(() => {
    const filteredItems = [...itemsTest];

    // hack to allow creating a new assessment name even if it's not in
    // the schemas. basically creates a fake schema with the name of the
    // input value so it always shows up in the typeahead
    if (name && !schemaNames.includes(name)) {
      const newSchema = getDefaultSchema(name);
      filteredItems.unshift(newSchema);
    }

    return filteredItems;
  }, [name, itemsTest, schemaNames]);

  const formOnChange = useCallback(
    (newSelectedItem: AssessmentSchema | null) => {
      setSelectedItem(newSelectedItem);
      setNameError(null);
    },
    [setNameError],
  );

  useEffect(() => {
    handleChangeSchema(selectedItem);
  }, [handleChangeSchema, selectedItem]);

  const comboboxState = useComboboxState<AssessmentSchema | null>({
    componentId: 'shared.model-trace-explorer.assessment-name-typeahead',
    allItems: orderedSchemas,
    items,
    setItems: setItemsTest,
    multiSelect: false,
    setInputValue: (value) => {
      setName(value);
      setNameError(null);
    },
    itemToString: (item) => item?.name ?? '',
    matcher: (item, query) => item?.name?.toLowerCase().includes(query.toLowerCase()) ?? false,
    formValue: selectedItem,
    formOnChange,
    preventUnsetOnBlur: true,
  });

  const firstRecentIndex = items.findIndex((item) => item && recentNames.has(item.name));
  const otherIndex =
    firstRecentIndex === -1
      ? -1
      : items.findIndex((item, index) => index > firstRecentIndex && item && !recentNames.has(item.name));

  return (
    <TypeaheadComboboxRoot
      onKeyDown={(e) => {
        // disable left and right to prevent the previous/next
        // trace interaction while typing an assessment name,
        // but still allow up and down for tabbing through
        // typeahead options
        if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
          e.stopPropagation();
        }
      }}
      id="shared.model-trace-explorer.assessment-name-typeahead"
      comboboxState={comboboxState}
    >
      <TypeaheadComboboxInput
        data-testid="assessment-name-typeahead-input"
        placeholder={intl.formatMessage(placeholderMessages[assessmentType])}
        validationState={nameError ? 'error' : undefined}
        comboboxState={comboboxState}
        formOnChange={formOnChange}
        onPressEnter={() => {
          if (items.length > 0) {
            formOnChange(items[0]);
          }
        }}
        allowClear
        showComboboxToggleButton
      />
      {nameError && <FormUI.Message type="error" message={nameError} />}
      <TypeaheadComboboxMenu comboboxState={comboboxState}>
        {items.flatMap((item, index) => [
          index === firstRecentIndex && (
            <TypeaheadComboboxSectionHeader key="recent-header">
              <FormattedMessage
                defaultMessage="Recently used"
                description="Heading for recently used human feedback names in the assessment form"
              />
            </TypeaheadComboboxSectionHeader>
          ),
          index === otherIndex && <TypeaheadComboboxSeparator key="other-separator" />,
          index === otherIndex && (
            <TypeaheadComboboxSectionHeader key="other-header">
              <FormattedMessage
                defaultMessage="Other"
                description="Heading for other assessment names in the feedback name suggestions"
              />
            </TypeaheadComboboxSectionHeader>
          ),
          <TypeaheadComboboxMenuItem
            data-testid={`assessment-name-typeahead-item-${item?.name ?? ''}`}
            key={`assessment-name-typeahead-${item?.name ?? ''}`}
            item={item}
            index={index}
            comboboxState={comboboxState}
          >
            {item?.name ?? ''}
          </TypeaheadComboboxMenuItem>,
        ])}
      </TypeaheadComboboxMenu>
    </TypeaheadComboboxRoot>
  );
};
