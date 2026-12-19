import { useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react';

import {
  ChevronDownIcon,
  ChevronRightIcon,
  Typography,
  WrenchIcon,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { FormattedMessage } from '@databricks/i18n';

import {
  extractSessionTurnTrajectory,
  type SessionThoughtStep,
  type SessionToolCallGroup,
  type SessionToolCallItem,
} from './sessionTrajectory';
import { TurnAssessmentsStrip } from './TurnAssessmentsStrip';
import { GenAIMarkdownRenderer } from '../../../genai-markdown-renderer/GenAIMarkdownRenderer';
import { MARKDOWN_RENDER_SIZE_LIMIT } from '../../constants';
import { ModelIconType, type ModelTrace } from '../ModelTrace.types';
import { ModelTraceExplorerIcon } from '../ModelTraceExplorerIcon';
import { ModelTraceExplorerFieldRenderer } from '../field-renderers/ModelTraceExplorerFieldRenderer';
import { spanTimeFormatter } from '../timeline-tree/TimelineTree.utils';

const ClampedText = ({ text, lines, renderMarkdown }: { text: string; lines: number; renderMarkdown: boolean }) => {
  const { theme } = useDesignSystemTheme();
  const ref = useRef<HTMLDivElement>(null);
  const [expanded, setExpanded] = useState(false);
  const [overflows, setOverflows] = useState(false);
  // Parsing multi-MB markdown blocks the tab, so large content falls back to plain text.
  const markdown = renderMarkdown && text.length <= MARKDOWN_RENDER_SIZE_LIMIT;

  useLayoutEffect(() => {
    const el = ref.current;
    if (el && !expanded) setOverflows(el.scrollHeight > el.clientHeight + 2);
  }, [text, expanded]);

  return (
    <>
      <div
        ref={ref}
        css={{
          wordBreak: 'break-word',
          ...(markdown ? { '& p:last-child': { marginBottom: 0 } } : { whiteSpace: 'pre-wrap' }),
          ...(expanded
            ? {}
            : { display: '-webkit-box', WebkitBoxOrient: 'vertical', WebkitLineClamp: lines, overflow: 'hidden' }),
        }}
      >
        {markdown ? <GenAIMarkdownRenderer>{text}</GenAIMarkdownRenderer> : text}
      </div>
      {overflows && (
        <div css={{ alignSelf: 'flex-start', marginTop: theme.spacing.xs }}>
          <Typography.Link
            componentId="mlflow.traces-v4.session-trajectory.toggle-message"
            onClick={() => setExpanded((v) => !v)}
          >
            {expanded ? (
              <FormattedMessage defaultMessage="See less" description="Collapse an expanded session message" />
            ) : (
              <FormattedMessage defaultMessage="See more" description="Expand a truncated session message" />
            )}
          </Typography.Link>
        </div>
      )}
    </>
  );
};

const ToolPayloadFields = ({ payload }: { payload: unknown }) => {
  const { theme } = useDesignSystemTheme();
  const fields = useMemo<[string, string][]>(() => {
    const entries =
      typeof payload === 'object' && payload !== null && !Array.isArray(payload)
        ? Object.entries(payload)
        : [['', payload] as [string, unknown]];
    return entries.map(([key, value]) => [key, JSON.stringify(value)]);
  }, [payload]);

  return (
    <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.sm }}>
      {fields.map(([key, data], idx) => (
        <ModelTraceExplorerFieldRenderer key={key || idx} title={key} data={data} renderMode="default" />
      ))}
    </div>
  );
};

const ChevronToggle = ({ open }: { open: boolean }) => {
  const { theme } = useDesignSystemTheme();
  return (
    <span aria-hidden="true" css={{ display: 'inline-flex', color: theme.colors.textSecondary, flexShrink: 0 }}>
      {open ? <ChevronDownIcon /> : <ChevronRightIcon />}
    </span>
  );
};

const useToggleButtonCss = () => {
  const { theme } = useDesignSystemTheme();
  return {
    display: 'inline-flex',
    alignItems: 'center',
    flexWrap: 'wrap' as const,
    alignSelf: 'flex-start',
    gap: theme.spacing.xs,
    padding: `2px ${theme.spacing.xs}px`,
    border: 'none',
    borderRadius: theme.borders.borderRadiusSm,
    backgroundColor: 'transparent',
    textAlign: 'left' as const,
    cursor: 'pointer',
    ':hover': { backgroundColor: theme.colors.actionDefaultBackgroundHover },
  };
};

const ThoughtStepBlock = ({ step }: { step: SessionThoughtStep }) => {
  const { theme } = useDesignSystemTheme();
  const buttonCss = useToggleButtonCss();
  const [open, setOpen] = useState(false);
  const duration =
    step.durationUs !== undefined && step.durationUs >= 1_000_000 ? spanTimeFormatter(step.durationUs) : '';

  return (
    <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs }}>
      <button type="button" aria-expanded={open} onClick={() => setOpen((v) => !v)} css={buttonCss}>
        <Typography.Text size="sm" bold>
          <FormattedMessage defaultMessage="Thought" description="Prefix label for a collapsible LLM reasoning step" />
        </Typography.Text>
        <Typography.Text size="sm" color="secondary">
          {duration ? (
            <FormattedMessage
              defaultMessage="for {duration}"
              description="Duration suffix for an LLM reasoning step, e.g. Thought for 2.1s"
              values={{ duration }}
            />
          ) : (
            <FormattedMessage
              defaultMessage="for a moment"
              description="Duration suffix for a brief LLM reasoning step"
            />
          )}
        </Typography.Text>
        <ChevronToggle open={open} />
      </button>
      {open && (
        <div
          css={{
            marginLeft: theme.spacing.sm,
            paddingLeft: theme.spacing.md,
            borderLeft: `2px solid ${theme.colors.border}`,
            color: theme.colors.textSecondary,
            '& p:last-child': { marginBottom: 0 },
          }}
        >
          <GenAIMarkdownRenderer>{step.text}</GenAIMarkdownRenderer>
        </div>
      )}
    </div>
  );
};

const PayloadSection = ({ label, payload }: { label: ReactNode; payload: unknown }) => {
  const { theme } = useDesignSystemTheme();
  return (
    <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs }}>
      <Typography.Text size="sm" color="secondary" bold>
        {label}
      </Typography.Text>
      <ToolPayloadFields payload={payload} />
    </div>
  );
};

const ToolCallCard = ({ item }: { item: SessionToolCallItem }) => {
  const { theme } = useDesignSystemTheme();
  const [open, setOpen] = useState(false);
  const duration =
    item.durationUs !== undefined && item.durationUs >= 0 ? spanTimeFormatter(item.durationUs) : undefined;

  return (
    <div
      css={{
        borderRadius: theme.borders.borderRadiusSm,
        border: `1px solid ${item.failed ? theme.colors.actionDangerDefaultBackgroundDefault : theme.colors.border}`,
        overflow: 'hidden',
      }}
    >
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
        css={{
          display: 'flex',
          alignItems: 'center',
          gap: theme.spacing.sm,
          width: '100%',
          padding: `${theme.spacing.xs}px ${theme.spacing.sm}px`,
          border: 'none',
          backgroundColor: 'transparent',
          textAlign: 'left',
          cursor: 'pointer',
          ':hover': { backgroundColor: theme.colors.actionDefaultBackgroundHover },
        }}
      >
        <ChevronToggle open={open} />
        <ModelTraceExplorerIcon type={ModelIconType.WRENCH} hasException={item.failed} />
        <Typography.Text size="sm" bold color={item.failed ? 'error' : 'primary'}>
          {item.name}
        </Typography.Text>
        {item.argsJson && (
          <span title={item.argsJson} css={{ flex: 1, minWidth: 0 }}>
            <Typography.Text size="sm" color="secondary" ellipsis>
              {item.argsJson}
            </Typography.Text>
          </span>
        )}
        {duration && (
          <span css={{ marginLeft: item.argsJson ? 0 : 'auto' }}>
            <Typography.Text size="sm" color="secondary">
              {duration}
            </Typography.Text>
          </span>
        )}
      </button>
      {open && (
        <div
          css={{
            display: 'flex',
            flexDirection: 'column',
            gap: theme.spacing.md,
            padding: theme.spacing.md,
            borderTop: `1px solid ${theme.colors.border}`,
          }}
        >
          {item.argsJson && item.rawInputs != null && (
            <PayloadSection
              label={<FormattedMessage defaultMessage="Inputs" description="Label for tool call input payload" />}
              payload={item.rawInputs}
            />
          )}
          {item.outputText && item.rawOutputs != null && (
            <PayloadSection
              label={
                item.failed ? (
                  <FormattedMessage defaultMessage="Error" description="Label for failed tool call output" />
                ) : (
                  <FormattedMessage defaultMessage="Outputs" description="Label for tool call output payload" />
                )
              }
              payload={item.rawOutputs}
            />
          )}
        </div>
      )}
    </div>
  );
};

const ToolGroupBlock = ({ group }: { group: SessionToolCallGroup }) => {
  const { theme } = useDesignSystemTheme();
  const buttonCss = useToggleButtonCss();
  const [open, setOpen] = useState(false);
  const count = group.items.length;

  return (
    <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs }}>
      <button type="button" aria-expanded={open} onClick={() => setOpen((v) => !v)} css={buttonCss}>
        <WrenchIcon aria-hidden css={{ color: theme.colors.textSecondary }} />
        <Typography.Text size="sm" color="secondary">
          <FormattedMessage
            defaultMessage="{parallel, select, true {<b>{count} parallel</b> {count, plural, one {tool call} other {tool calls}}} other {<b>{count}</b> {count, plural, one {tool call} other {tool calls}}}}"
            description="Summary of the tool calls in a session turn, e.g. '3 tool calls' or '2 parallel tool calls'; the bold part is the count"
            values={{
              count,
              parallel: String(group.isParallel && count > 1),
              b: (chunks: ReactNode) => (
                <Typography.Text size="sm" bold>
                  {chunks}
                </Typography.Text>
              ),
            }}
          />
        </Typography.Text>
        {group.failedCount > 0 && (
          <Typography.Text size="sm" color="error">
            <FormattedMessage
              defaultMessage="· {count} failed"
              description="Count of failed tool calls in a summary row"
              values={{ count: group.failedCount }}
            />
          </Typography.Text>
        )}
        <ChevronToggle open={open} />
      </button>
      {open && (
        <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs, paddingLeft: theme.spacing.lg }}>
          {group.items.map((item) => (
            <ToolCallCard key={item.id} item={item} />
          ))}
        </div>
      )}
    </div>
  );
};

export const SingleChatTurnTrajectory = ({ trace }: { trace: ModelTrace }) => {
  const { theme } = useDesignSystemTheme();
  const extracted = useMemo(() => extractSessionTurnTrajectory(trace), [trace]);
  const bubbleCss = {
    display: 'flex',
    flexDirection: 'column' as const,
    padding: `${theme.spacing.sm}px ${theme.spacing.md}px`,
    borderRadius: theme.borders.borderRadiusMd,
  };

  return (
    <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.md }}>
      {extracted.requestPreview && (
        <div css={{ display: 'flex', justifyContent: 'flex-end' }}>
          <div css={{ ...bubbleCss, maxWidth: '75%', backgroundColor: theme.colors.actionDefaultBackgroundPress }}>
            <ClampedText text={extracted.requestPreview} lines={4} renderMarkdown={false} />
          </div>
        </div>
      )}
      {extracted.steps.length > 0 && (
        <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs }}>
          {extracted.steps.map((step) =>
            step.kind === 'thought' ? (
              <ThoughtStepBlock key={step.key} step={step} />
            ) : (
              <ToolGroupBlock key={step.key} group={step.group} />
            ),
          )}
        </div>
      )}
      {extracted.responsePreview && (
        <div css={{ display: 'flex', justifyContent: 'flex-start' }}>
          <div
            css={{
              ...bubbleCss,
              maxWidth: '82%',
              backgroundColor: theme.colors.backgroundSecondary,
              border: `1px solid ${theme.colors.border}`,
            }}
          >
            <ClampedText text={extracted.responsePreview} lines={5} renderMarkdown />
          </div>
        </div>
      )}
      <TurnAssessmentsStrip trace={trace} />
    </div>
  );
};
