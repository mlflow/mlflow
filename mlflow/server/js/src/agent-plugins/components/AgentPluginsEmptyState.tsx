import type { ReactElement, ReactNode } from 'react';
import { Button, Empty, NoIcon, PlusIcon, SearchIcon } from '@databricks/design-system';
import { FormattedMessage } from 'react-intl';
import { emptyCenterStyles } from '../../common/styles/registry-styles';

export const AgentPluginRegistryEmptyState = ({
  title,
  description,
  button,
  image,
}: {
  title: ReactNode;
  description?: ReactNode;
  button?: ReactElement;
  image?: ReactElement;
}) => {
  return (
    <div css={emptyCenterStyles}>
      <Empty title={title} description={description ?? null} button={button} image={image} />
    </div>
  );
};

/** `onCreatePlugin` is set only when the whole catalog is empty, matching the MCP registry's empty state. */
export const AgentPluginsEmptyState = ({
  isFiltered,
  onCreatePlugin,
}: {
  isFiltered?: boolean;
  onCreatePlugin?: () => void;
}) => {
  if (isFiltered) {
    return (
      <AgentPluginRegistryEmptyState
        image={<SearchIcon />}
        title={
          <FormattedMessage
            defaultMessage="No agent plugins found"
            description="Empty state when agent plugin search returns no results"
          />
        }
        description={
          <FormattedMessage
            defaultMessage="Try clearing your filters or searching for a different term."
            description="Empty-search description for the Agent Plugin Registry catalog"
          />
        }
      />
    );
  }
  if (onCreatePlugin) {
    return (
      <AgentPluginRegistryEmptyState
        title={<FormattedMessage defaultMessage="Create agent plugin" description="Empty state title for the " />}
        description={
          <FormattedMessage
            defaultMessage="Register and catalog agent plugins for your organization."
            description="Empty state description for an empty Agent Plugin Registry"
          />
        }
        button={
          <Button
            componentId="mlflow.agent_plugin_registry.empty_state.create"
            type="primary"
            icon={<PlusIcon />}
            onClick={onCreatePlugin}
          >
            <FormattedMessage
              defaultMessage="Create agent plugin"
              description="Agent Plugin Registry empty state call to action"
            />
          </Button>
        }
      />
    );
  }
  return (
    <AgentPluginRegistryEmptyState
      image={<NoIcon />}
      title={
        <FormattedMessage
          defaultMessage="No agent plugins yet"
          description="Empty state title for a Agent Plugin Registry page"
        />
      }
      description={
        <FormattedMessage
          defaultMessage="Agent Plugins you can read will appear here once they are registered."
          description="Empty state description for a Agent Plugin Registry page without plugins"
        />
      }
    />
  );
};
