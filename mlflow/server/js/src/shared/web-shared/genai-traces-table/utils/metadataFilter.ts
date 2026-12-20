import type { IntlShape } from '@databricks/i18n';

export const getMetadataFilterField = (key: string): string | undefined => {
  if (/[`";\\]|--|\/\*|\*\//.test(key) || [...key].some((character) => character < ' ')) return undefined;
  // Quote custom keys because the filter parser can interpret them as keywords.
  return `request_metadata.\`${key}\``;
};

export const getMetadataFilterError = (keys: string[], intl: IntlShape): string | undefined =>
  keys.some((key) => key && !getMetadataFilterField(key))
    ? intl.formatMessage({
        defaultMessage:
          'Metadata keys cannot contain backticks, double quotes, backslashes, comments, semicolons, or control characters.',
        description: 'Trace filter validation error for an unsupported metadata key',
      })
    : undefined;
