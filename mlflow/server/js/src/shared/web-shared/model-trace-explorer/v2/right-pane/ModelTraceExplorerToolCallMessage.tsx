import { Button, LinkIcon, Tooltip, Typography, useDesignSystemTheme } from '@databricks/design-system';
import { useIntl } from '@databricks/i18n';

import { useCopyController } from '../../../copy/useCopyController';
import { CodeSnippetRenderMode, ModelIconType, type ModelTraceToolCall } from '../ModelTrace.types';
import { getJsonColors } from '../CollapsibleJsonViewer';
import { ModelTraceExplorerCodeSnippetBody } from '../ModelTraceExplorerCodeSnippetBody';
import { ModelTraceExplorerIcon } from '../ModelTraceExplorerIcon';
import { LARGE_TRACE_TEXT_LIMIT, ModelTraceExplorerLargeText } from '../ModelTraceExplorerLargeText';
import { getToolCallCode } from './toolCallCode';

const getToolCallArguments = (rawArguments: string): Array<[string, unknown]> => {
  if (!rawArguments) {
    return [];
  }

  try {
    const parsedArguments = JSON.parse(rawArguments);
    return parsedArguments && typeof parsedArguments === 'object' && !Array.isArray(parsedArguments)
      ? Object.entries(parsedArguments)
      : [['arguments', parsedArguments]];
  } catch {
    return [['arguments', rawArguments]];
  }
};

const getStructuredArgument = (value: unknown): string | undefined => {
  if (value && typeof value === 'object') {
    return JSON.stringify(value, null, 2);
  }
  if (typeof value === 'string' && /^\s*[[{]/.test(value)) {
    try {
      return JSON.stringify(JSON.parse(value), null, 2);
    } catch {
      return undefined;
    }
  }
  return undefined;
};

export function ModelTraceExplorerToolIcon(): React.ReactElement | null {
  return <ModelTraceExplorerIcon type={ModelIconType.WRENCH} />;
}

export function ModelTraceExplorerToolCallIdLink({ toolCallId }: { toolCallId: string }): React.ReactElement | null {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const copyTooltip = intl.formatMessage({
    defaultMessage: 'Copy tool call ID',
    description: 'Tooltip for copying a tool call ID in the trace chat renderer',
  });
  const { ariaLabel, copy, handleTooltipOpenChange, tooltipMessage, tooltipOpen } = useCopyController(
    toolCallId,
    copyTooltip,
  );

  return (
    <Tooltip
      componentId="shared.model-trace-explorer.tool-call-id-tooltip"
      content={tooltipMessage}
      onOpenChange={handleTooltipOpenChange}
      open={tooltipOpen}
    >
      <Button
        aria-label={ariaLabel}
        componentId="shared.model-trace-explorer.copy-tool-call-id"
        icon={<LinkIcon />}
        onClick={(event) => {
          event.stopPropagation();
          copy();
        }}
        size="small"
        type="tertiary"
        css={{
          alignSelf: 'center',
          width: theme.spacing.md,
          minWidth: theme.spacing.md,
          height: theme.spacing.md,
          padding: 0,
          color: theme.colors.textSecondary,
          flexShrink: 0,
          opacity: 0.75,
          verticalAlign: 'middle',
          svg: {
            width: theme.typography.fontSizeSm,
            height: theme.typography.fontSizeSm,
          },
          '&:hover': {
            opacity: 1,
          },
        }}
      />
    </Tooltip>
  );
}

export function ModelTraceExplorerToolCallMessage({
  toolCall,
}: {
  toolCall: ModelTraceToolCall;
}): React.ReactElement | null {
  const { theme } = useDesignSystemTheme();
  const argumentRows = getToolCallArguments(toolCall.function.arguments);
  const colors = getJsonColors(theme.isDarkMode, theme.colors.textPrimary, theme.colors.textSecondary);

  return (
    <div key={toolCall.id} css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs }}>
      <div
        css={{
          display: 'flex',
          flexDirection: 'row',
          alignItems: 'center',
          gap: theme.spacing.sm,
          padding: `0 ${theme.spacing.sm + theme.spacing.xs}px`,
        }}
      >
        <ModelTraceExplorerToolIcon />
        <Typography.Text bold css={{ whiteSpace: 'nowrap' }}>
          {toolCall.function.name}
        </Typography.Text>
        <ModelTraceExplorerToolCallIdLink toolCallId={toolCall.id} />
      </div>
      {argumentRows.length > 0 && (
        <div
          css={{
            display: 'flex',
            flexDirection: 'column',
            gap: theme.spacing.xs,
            paddingLeft: theme.spacing.sm + theme.spacing.xs + theme.general.iconSize + theme.spacing.sm,
            paddingRight: theme.spacing.sm + theme.spacing.xs,
          }}
        >
          {argumentRows.map(([key, value]) => {
            const json = getStructuredArgument(value);
            const code = !json && typeof value === 'string' ? getToolCallCode(value) : undefined;
            const largeText =
              !json && !code && typeof value === 'string' && value.length > LARGE_TRACE_TEXT_LIMIT ? value : undefined;
            const isBlock = Boolean(json || code || largeText);
            const valueColor =
              value === null
                ? colors.null
                : typeof value === 'number'
                  ? colors.number
                  : typeof value === 'boolean'
                    ? colors.boolean
                    : colors.string;
            return (
              <div
                key={key}
                css={{
                  display: 'flex',
                  flexDirection: isBlock ? 'column' : 'row',
                  alignItems: isBlock ? 'stretch' : 'baseline',
                  gap: isBlock ? theme.spacing.xs : theme.spacing.md,
                  minWidth: 0,
                }}
              >
                <Typography.Text
                  color="secondary"
                  bold
                  css={{ minWidth: theme.spacing.xl * 3, overflowWrap: 'anywhere' }}
                >
                  {key}
                </Typography.Text>
                {largeText !== undefined ? (
                  <ModelTraceExplorerLargeText text={largeText} copyText={largeText} searchWithinField />
                ) : isBlock ? (
                  <ModelTraceExplorerCodeSnippetBody
                    data={code?.code ?? json ?? ''}
                    language={code?.language}
                    renderMode={code ? CodeSnippetRenderMode.TEXT : CodeSnippetRenderMode.JSON}
                  />
                ) : (
                  <Typography.Text
                    css={{
                      whiteSpace: 'pre-wrap',
                      overflowWrap: 'anywhere',
                      minWidth: 0,
                      fontFamily: 'monospace',
                    }}
                  >
                    <span css={{ color: valueColor }}>{String(value)}</span>
                  </Typography.Text>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
