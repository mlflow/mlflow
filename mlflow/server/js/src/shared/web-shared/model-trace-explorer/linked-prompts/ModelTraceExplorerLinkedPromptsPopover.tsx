import { TextBoxIcon } from '@databricks/design-system';
import { useIntl } from '@databricks/i18n';
import { useMemo } from 'react';

import type { ModelTraceInfoV3 } from '../ModelTrace.types';
import { getTraceInfoExperimentId, resolveTraceExperimentId } from '../ModelTraceExplorer.utils';
import { useParams } from '../RoutingUtils';
import { ModelTraceExplorerLinkedItemsPopover } from '../linked-items/ModelTraceExplorerLinkedItemsPopover';
import { getLinkedPromptRoute, MLFLOW_LINKED_PROMPTS_TAG, parseLinkedPrompts } from './utils';

export interface ModelTraceExplorerLinkedPromptsPopoverProps {
  experimentId?: string;
  traceInfo?: ModelTraceInfoV3;
}

export const ModelTraceExplorerLinkedPromptsPopover = ({
  experimentId,
  traceInfo,
}: ModelTraceExplorerLinkedPromptsPopoverProps): JSX.Element | null => {
  const intl = useIntl();
  const { experimentId: experimentIdFromParams } = useParams();
  const linkedPrompts = useMemo(
    () => parseLinkedPrompts(traceInfo?.tags?.[MLFLOW_LINKED_PROMPTS_TAG]),
    [traceInfo?.tags],
  );
  const promptExperimentId = resolveTraceExperimentId({
    traceExperimentId: getTraceInfoExperimentId(traceInfo),
    hostExperimentId: experimentId,
    routeExperimentId: experimentIdFromParams,
  });

  if (!promptExperimentId || linkedPrompts.length === 0) {
    return null;
  }

  const linkedPromptsLabel = intl.formatMessage(
    {
      defaultMessage: '{count, plural, one {# linked prompt} other {# linked prompts}}',
      description: 'Linked prompts count in the trace explorer',
    },
    { count: linkedPrompts.length },
  );
  const triggerLabel = intl.formatMessage(
    {
      defaultMessage: '{linkedPromptsLabel} in trace metadata',
      description: 'Accessible label for linked prompts in the trace explorer metadata',
    },
    { linkedPromptsLabel },
  );

  return (
    <ModelTraceExplorerLinkedItemsPopover
      componentId="shared.model-trace-explorer.linked-prompts-popover"
      trigger={{
        componentId: 'shared.model-trace-explorer.linked-prompts-metadata',
        icon: <TextBoxIcon />,
        label: linkedPromptsLabel,
        ariaLabel: triggerLabel,
      }}
      title={intl.formatMessage({
        defaultMessage: 'Linked prompts',
        description: 'Title for the linked prompts popover in the trace explorer',
      })}
      items={linkedPrompts.map(({ name, version }) => ({
        key: `${name}-${version}`,
        label: name,
        to: getLinkedPromptRoute({ experimentId: promptExperimentId, name, version }),
        componentId: 'shared.model-trace-explorer.linked-prompts-popover.prompt-link',
        secondaryText: intl.formatMessage(
          {
            defaultMessage: 'Version {version}',
            description: 'Prompt version shown in the linked prompts popover',
          },
          { version },
        ),
      }))}
      minWidth={320}
    />
  );
};
