import { Button, ChevronDownIcon, ChevronRightIcon, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage, useIntl } from '@databricks/i18n';
import { size, truncate } from 'lodash';
import { createContext, useContext, useState, type ReactNode } from 'react';

export const MAX_JSON_STRING_LENGTH = 1000;

export const isLongJsonString = (value: unknown): value is string =>
  typeof value === 'string' && value.length > MAX_JSON_STRING_LENGTH && size(value) > MAX_JSON_STRING_LENGTH;

export const JsonStringExpansionContext = createContext<{
  onExpand: () => void;
  disabled?: boolean;
} | null>(null);

export function JsonStringToggle({
  expanded,
  onToggle,
  fieldName,
  length,
  chevron = false,
}: {
  expanded: boolean;
  onToggle: () => void;
  fieldName?: string;
  length?: number;
  chevron?: boolean;
}) {
  const intl = useIntl();
  const { theme } = useDesignSystemTheme();
  return (
    <span data-trace-search-skip css={{ display: 'inline-flex', alignItems: 'baseline', gap: theme.spacing.xs }}>
      {chevron ? (
        <Button
          componentId="shared.model-trace-explorer.json-field-chevron"
          type="tertiary"
          size="small"
          icon={expanded ? <ChevronDownIcon /> : <ChevronRightIcon />}
          aria-label={intl.formatMessage(
            {
              defaultMessage: '{expanded, select, true {Collapse} other {Expand}} {field}',
              description: 'Accessible label for expanding or collapsing a JSON string',
            },
            {
              expanded: String(expanded),
              field:
                fieldName ||
                intl.formatMessage({
                  defaultMessage: 'long string',
                  description: 'A JSON string without a field name',
                }),
            },
          )}
          aria-expanded={expanded}
          onClick={onToggle}
        />
      ) : (
        <>
          <Button
            componentId="shared.model-trace-explorer.json-field-toggle"
            type="link"
            size="small"
            aria-expanded={expanded}
            onClick={onToggle}
          >
            {expanded ? (
              <FormattedMessage defaultMessage="See less" description="Collapse a JSON string field" />
            ) : (
              <FormattedMessage defaultMessage="See more" description="Expand a JSON string field" />
            )}
          </Button>
          {!expanded && length !== undefined && (
            <span css={{ color: theme.colors.textSecondary }}>
              <FormattedMessage
                defaultMessage="{count, number} characters"
                description="Length of the full JSON string"
                values={{ count: length }}
              />
            </span>
          )}
        </>
      )}
    </span>
  );
}

export function ExpandableJsonString({
  value,
  fieldName,
  color,
  suffix,
}: {
  value: string;
  fieldName?: string;
  color: string;
  suffix?: ReactNode;
}) {
  const context = useContext(JsonStringExpansionContext);
  const [expandedValue, setExpandedValue] = useState<string>();
  const expanded = expandedValue === value && !context?.disabled;
  const toggle = () => {
    if (!expanded) context?.onExpand();
    setExpandedValue(expanded ? undefined : value);
  };

  return (
    <span css={{ minWidth: 0, overflowWrap: 'anywhere', whiteSpace: 'pre-wrap' }}>
      {!context?.disabled && <JsonStringToggle chevron expanded={expanded} onToggle={toggle} fieldName={fieldName} />}
      <span css={{ color }}>"{expanded ? value : truncate(value, { length: MAX_JSON_STRING_LENGTH })}"</span>
      {suffix}
      {!context?.disabled && <JsonStringToggle expanded={expanded} onToggle={toggle} length={size(value)} />}
    </span>
  );
}
