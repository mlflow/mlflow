import { Button, ChevronDownIcon, DropdownMenu, Typography, useDesignSystemTheme } from '@databricks/design-system';
import { safeDump } from 'js-yaml';
import { useState } from 'react';
import { defineMessages, useIntl } from 'react-intl';
import type { useDatasetRecordEditorState } from '../hooks/useDatasetRecordEditorState';
import { LazyJsonRecordEditor } from './LazyJsonRecordEditor';

const formats = ['pretty', 'json', 'yaml'] as const;
type Format = (typeof formats)[number];

const labels = defineMessages({
  pretty: { defaultMessage: 'Pretty', description: 'Pretty view for an evaluation dataset record field' },
  json: { defaultMessage: 'JSON', description: 'JSON editor for an evaluation dataset record field' },
  yaml: { defaultMessage: 'YAML', description: 'YAML editor for an evaluation dataset record field' },
  invalidJson: {
    defaultMessage: 'Invalid JSON',
    description:
      'Inline error shown under a dataset record JSON editor when the contents do not parse as a JSON object',
  },
  invalidYaml: {
    defaultMessage: 'Invalid YAML',
    description: 'Inline error shown when a dataset record field is not a valid YAML mapping',
  },
});

interface DatasetRecordFieldProps {
  field: ReturnType<typeof useDatasetRecordEditorState>;
  ariaLabel: string;
  onSave: () => void;
}

export const DatasetRecordField = ({ field, ariaLabel, onSave }: DatasetRecordFieldProps) => {
  const intl = useIntl();
  const { theme } = useDesignSystemTheme();
  const [format, setFormat] = useState<Format>('json');
  const isYaml = format === 'yaml';
  const entries = Object.entries(field.parsed ?? {});
  if (entries.length === 0) entries.push(['', {}]);
  return (
    <>
      <div css={{ display: 'flex', justifyContent: 'flex-end', marginBottom: theme.spacing.xs }}>
        <DropdownMenu.Root>
          <DropdownMenu.Trigger asChild>
            <Button
              componentId="mlflow.eval-datasets-v2.side-panel.field-format"
              type="tertiary"
              size="small"
              endIcon={<ChevronDownIcon />}
              disabled={!field.isValid}
              aria-label={intl.formatMessage(
                { defaultMessage: '{field} format', description: 'Accessible label for the dataset field format menu' },
                { field: ariaLabel },
              )}
            >
              {intl.formatMessage(labels[format])}
            </Button>
          </DropdownMenu.Trigger>
          <DropdownMenu.Content align="end">
            <DropdownMenu.RadioGroup
              componentId="mlflow.eval-datasets-v2.side-panel.field-format-options"
              value={format}
              onValueChange={(value) => {
                const next = formats.find((option) => option === value);
                if (next) setFormat(next);
              }}
            >
              {formats.map((option) => (
                <DropdownMenu.RadioItem key={option} value={option}>
                  <DropdownMenu.ItemIndicator />
                  {intl.formatMessage(labels[option])}
                </DropdownMenu.RadioItem>
              ))}
            </DropdownMenu.RadioGroup>
          </DropdownMenu.Content>
        </DropdownMenu.Root>
      </div>
      {format === 'pretty' ? (
        <div css={{ display: 'grid', gap: theme.spacing.sm }}>
          {entries.map(([name, value]) => (
            <div
              key={name}
              css={{
                border: `1px solid ${theme.colors.border}`,
                borderRadius: theme.borders.borderRadiusSm,
                padding: theme.spacing.sm,
                backgroundColor: theme.colors.backgroundSecondary,
                overflowWrap: 'anywhere',
              }}
            >
              {name && (
                <Typography.Text bold size="sm">
                  {name}
                </Typography.Text>
              )}
              <pre css={{ margin: 0, whiteSpace: 'pre-wrap' }}>
                {typeof value === 'string' ? value : JSON.stringify(value, null, 2)}
              </pre>
            </div>
          ))}
        </div>
      ) : (
        <LazyJsonRecordEditor
          key={format}
          language={format}
          value={isYaml ? (field.yamlDraft ?? safeDump(field.parsed, { noRefs: true }).trimEnd()) : field.text}
          onChange={isYaml ? field.setYamlText : field.setText}
          ariaLabel={ariaLabel}
          errorMessage={
            field.isValid ? undefined : intl.formatMessage(isYaml ? labels.invalidYaml : labels.invalidJson)
          }
          onSaveShortcut={onSave}
        />
      )}
    </>
  );
};
