import React from 'react';
import type { Control, UseFormSetValue, UseFormGetValues } from 'react-hook-form';
import {
  Typography,
  Tag,
  Button,
  Card,
  ChevronDownIcon,
  ChevronRightIcon,
  CircleIcon,
  PencilIcon,
  OverflowIcon,
  DropdownMenu,
  TrashIcon,
} from '@databricks/design-system';
import { FormattedMessage, useIntl } from '@databricks/i18n';
import { isNil } from 'lodash';
import type { ScheduledScorer } from './types';
import { getTypeDisplayName, getTypeIcon, getTypeColor, getStatusTag } from './scorerCardUtils';
import LLMScorerFormRenderer, { type LLMScorerFormData } from './LLMScorerFormRenderer';
import CustomCodeScorerFormRenderer, { type CustomCodeScorerFormData } from './CustomCodeScorerFormRenderer';
import { SCORER_FORM_MODE } from './constants';
import { ScorerFeedbackCount } from './ScorerFeedbackCount';
import { scorerTagLabel } from './utils/scorerFilters';

interface ScorerCardOverflowMenuProps {
  onDelete: () => void;
}

const ScorerCardOverflowMenu: React.FC<ScorerCardOverflowMenuProps> = ({ onDelete }) => {
  const handleClick = React.useCallback(
    (e: React.MouseEvent) => {
      e.stopPropagation();
      onDelete();
    },
    [onDelete],
  );

  return (
    <DropdownMenu.Root>
      <DropdownMenu.Trigger asChild>
        <Button
          componentId="codegen_no_dynamic_mlflow_web_js_src_experiment_tracking_pages_experiment_scorers_scorercardrenderer_41"
          size="small"
          icon={<OverflowIcon />}
        />
      </DropdownMenu.Trigger>
      <DropdownMenu.Content align="end">
        <DropdownMenu.Item
          componentId="codegen_no_dynamic_mlflow_web_js_src_experiment_tracking_pages_experiment_scorers_scorercardrenderer_45"
          onClick={handleClick}
        >
          <DropdownMenu.IconWrapper>
            <TrashIcon />
          </DropdownMenu.IconWrapper>
          <FormattedMessage defaultMessage="Delete" description="Delete judge button" />
        </DropdownMenu.Item>
      </DropdownMenu.Content>
    </DropdownMenu.Root>
  );
};

interface ScorerCardRendererProps {
  scorer: ScheduledScorer;
  feedbackCount?: number;
  readOnly?: boolean;
  isExpanded: boolean;
  onCardClick: () => void;
  onExpandToggle: (e: React.MouseEvent) => void;
  onEditClick: (e: React.MouseEvent) => void;
  onDeleteClick: () => void;
  control: Control<LLMScorerFormData | CustomCodeScorerFormData>;
  setValue: UseFormSetValue<LLMScorerFormData | CustomCodeScorerFormData>;
  getValues: UseFormGetValues<LLMScorerFormData | CustomCodeScorerFormData>;
}

const ScorerCardRenderer: React.FC<ScorerCardRendererProps> = ({
  scorer,
  feedbackCount,
  readOnly,
  isExpanded,
  onCardClick,
  onExpandToggle,
  onEditClick,
  onDeleteClick,
  control,
  setValue,
  getValues,
}) => {
  const intl = useIntl();

  return (
    <Card
      componentId="codegen_no_dynamic_mlflow_web_js_src_experiment_tracking_pages_experiment_scorers_scorercardrenderer_85"
      css={{
        padding: 'var(--db-space-4)',
        position: 'relative',
        width: '100%',
        boxSizing: 'border-box',
        cursor: 'pointer',
      }}
      onClick={onCardClick}
    >
      {/* Header with title, expand button and action buttons */}
      <div
        css={{
          display: 'grid',
          gridTemplateColumns: 'auto 1fr auto',
          gap: 'var(--db-space-1)',
          alignItems: 'flex-start',
        }}
      >
        <Button
          componentId="codegen_no_dynamic_mlflow_web_js_src_experiment_tracking_pages_experiment_scorers_scorercardrenderer_106"
          icon={isExpanded ? <ChevronDownIcon /> : <ChevronRightIcon />}
          size="small"
          type="tertiary"
          onClick={onExpandToggle}
          css={{
            padding: 'var(--db-space-1)',
          }}
          disabled={false}
        />
        <div css={{ display: 'flex', flexDirection: 'column', gap: 'var(--db-space-1)' }}>
          <div css={{ display: 'flex', alignItems: 'flex-start', gap: 'var(--db-space-2)' }}>
            <Typography.Title level={4} css={{ margin: 0, marginBottom: '0 !important' }}>
              {scorer.name}
            </Typography.Title>
            <Tag
              componentId="codegen_no_dynamic_mlflow_web_js_src_experiment_tracking_pages_experiment_scorers_scorercardrenderer_123"
              color={getTypeColor(scorer)}
              icon={getTypeIcon(scorer)}
            >
              {getTypeDisplayName(scorer, intl)}
            </Tag>
          </div>
          {feedbackCount !== undefined && <ScorerFeedbackCount count={feedbackCount} />}
          {scorer.tags && Object.keys(scorer.tags).length > 0 && (
            <div css={{ display: 'flex', flexWrap: 'wrap', gap: 'var(--db-space-1)', minWidth: 0 }}>
              {Object.entries(scorer.tags).map(([key, value]) => {
                const label = scorerTagLabel(key, value);
                return (
                  <Tag key={key} componentId="mlflow.experiment-scorers.tag" css={{ maxWidth: '100%' }}>
                    <Typography.Text title={label} ellipsis css={{ maxWidth: 240 }}>
                      {label}
                    </Typography.Text>
                  </Tag>
                );
              })}
            </div>
          )}
          {(!isExpanded || readOnly) && (!isNil(scorer.sampleRate) || scorer.filterString || !isNil(scorer.version)) ? (
            <div
              css={{
                display: 'flex',
                gap: 'var(--db-space-2)',
                alignItems: 'center',
              }}
            >
              {!isNil(scorer.sampleRate) && (
                <div css={{ display: 'flex', alignItems: 'center', gap: 'var(--db-space-1)' }}>
                  <Typography.Hint>
                    <FormattedMessage defaultMessage="Sample rate:" description="Sample rate label for scorer" />
                  </Typography.Hint>
                  <Typography.Hint>
                    <FormattedMessage
                      defaultMessage="{sampleRatePercent}%"
                      description="Sample rate value for scorer"
                      values={{ sampleRatePercent: scorer.sampleRate }}
                    />
                  </Typography.Hint>
                </div>
              )}
              {!isNil(scorer.sampleRate) && scorer.filterString && (
                <CircleIcon css={{ color: 'var(--db-text-subtle)', fontSize: '6px' }} />
              )}
              {scorer.filterString && (
                <Typography.Hint>
                  <FormattedMessage
                    defaultMessage="Filter: {filterString}"
                    description="Filter display for scorer"
                    values={{ filterString: scorer.filterString }}
                  />
                </Typography.Hint>
              )}
              {!isNil(scorer.version) && (
                <Typography.Hint>
                  <FormattedMessage
                    defaultMessage="Version {version}"
                    description="Version display for judge"
                    values={{ version: scorer.version }}
                  />
                </Typography.Hint>
              )}
            </div>
          ) : null}
        </div>
        {!readOnly && (
          <div css={{ display: 'flex', alignItems: 'center', gap: 'var(--db-space-1)' }}>
            <Tag
              componentId="mlflow.experiment-scorers.scorer-status-tag"
              color={getStatusTag(scorer, intl).color}
              icon={getStatusTag(scorer, intl).icon}
            >
              {getStatusTag(scorer, intl).text}
            </Tag>
            <Button
              componentId="codegen_no_dynamic_mlflow_web_js_src_experiment_tracking_pages_experiment_scorers_scorercardrenderer_179"
              size="small"
              icon={<PencilIcon />}
              onClick={onEditClick}
            >
              <FormattedMessage defaultMessage="Edit" description="Edit button for judge" />
            </Button>
            <ScorerCardOverflowMenu onDelete={onDeleteClick} />
          </div>
        )}
      </div>
      {/* Expanded content - aligned with scorer name, display mode only */}
      {isExpanded && (
        <div
          css={{
            gridColumn: '2 / -1',
            marginTop: 'var(--db-space-4)',
            cursor: 'auto',
          }}
          onClick={(e) => e.stopPropagation()}
        >
          {scorer.type === 'llm' && (
            <LLMScorerFormRenderer
              mode={SCORER_FORM_MODE.DISPLAY}
              hideMonitoring={readOnly}
              control={control as Control<LLMScorerFormData>}
              setValue={setValue as UseFormSetValue<LLMScorerFormData>}
              getValues={getValues as UseFormGetValues<LLMScorerFormData>}
            />
          )}
          {scorer.type === 'custom-code' && (
            <CustomCodeScorerFormRenderer
              control={control as Control<CustomCodeScorerFormData>}
              mode={SCORER_FORM_MODE.DISPLAY}
              hideMonitoring={readOnly}
            />
          )}
        </div>
      )}
    </Card>
  );
};

export default ScorerCardRenderer;
