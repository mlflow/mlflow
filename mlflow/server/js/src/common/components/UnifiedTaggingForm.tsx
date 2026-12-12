import { Button, PlusIcon } from '@databricks/design-system';
import {
  useTagAssignmentForm,
  TagAssignmentRoot,
  TagAssignmentRow,
  TagAssignmentLabel,
  TagAssignmentKey,
  TagAssignmentValue,
  TagAssignmentRemoveButton,
} from '@databricks/web-shared/unified-tagging';
import type { UseFormReturn } from 'react-hook-form';
import { FormattedMessage, useIntl } from 'react-intl';
import type { KeyValueEntity } from '../types';

const keyProperty = 'key';
const valueProperty = 'value';

interface Props {
  name: string;
  form: UseFormReturn<any>;
  initialTags?: KeyValueEntity[];
  /** Rows are added only by an "Add new tag" button, not automatically when the last key is typed in. */
  showAddTagButton?: boolean;
}

/**
 * A component used for displaying the unified tagging form.
 */
export const UnifiedTaggingForm = ({ form, name, initialTags, showAddTagButton }: Props) => {
  const intl = useIntl();

  const tagsForm = useTagAssignmentForm({
    name,
    emptyValue: { key: '', value: '' },
    keyProperty,
    valueProperty,
    form,
    defaultValues: initialTags,
  });

  return (
    <TagAssignmentRoot
      {...tagsForm}
      appendIfPossible={showAddTagButton ? () => {} : tagsForm.appendIfPossible}
      removeOrUpdate={showAddTagButton ? tagsForm.originalRemove : tagsForm.removeOrUpdate}
    >
      <TagAssignmentRow>
        <TagAssignmentLabel>
          <FormattedMessage defaultMessage="Key" description="Tag assignment modal > Key label" />
        </TagAssignmentLabel>
        <TagAssignmentLabel>
          <FormattedMessage defaultMessage="Value" description="Tag assignment modal > Value label" />
        </TagAssignmentLabel>
      </TagAssignmentRow>

      {tagsForm.fields.map((field, index) => {
        return (
          <TagAssignmentRow key={field.id}>
            <TagAssignmentKey
              index={index}
              rules={{
                validate: {
                  unique: (value) => {
                    const tags = tagsForm.getTagsValues();
                    if (value && tags?.findIndex((tag) => tag[keyProperty] === value) !== index) {
                      return intl.formatMessage({
                        defaultMessage: 'Key must be unique',
                        description: 'Error message for unique key in tag assignment modal',
                      });
                    }
                    return true;
                  },
                  required: (value) => {
                    const tags = tagsForm.getTagsValues();
                    if (tags?.at(index)?.[valueProperty] && !value) {
                      return intl.formatMessage({
                        defaultMessage: 'Key is required if value is present',
                        description: 'Error message for required key in tag assignment modal',
                      });
                    }
                    return true;
                  },
                },
              }}
            />
            <TagAssignmentValue index={index} />
            <TagAssignmentRemoveButton index={index} componentId="endpoint-tags-section.remove-button" />
          </TagAssignmentRow>
        );
      })}
      {showAddTagButton && (
        <div>
          <Button
            componentId="mlflow.unified-tagging-form.add-tag-button"
            icon={<PlusIcon />}
            onClick={() => tagsForm.originalAppend(tagsForm.emptyValue)}
          >
            <FormattedMessage
              defaultMessage="Add new tag"
              description="Tag assignment modal > Button that adds an empty key-value row"
            />
          </Button>
        </div>
      )}
    </TagAssignmentRoot>
  );
};
