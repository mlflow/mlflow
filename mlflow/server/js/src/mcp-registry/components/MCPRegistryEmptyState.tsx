import type { ReactElement, ReactNode } from 'react';
import { Button, Empty, NoIcon, PlusIcon } from '@databricks/design-system';
import { FormattedMessage } from 'react-intl';
import { emptyCenterStyles, fullHeightEmptyCenterStyles } from '../styles';

export const MCPRegistryEmptyState = ({
  title,
  description,
  button,
  image,
  fullHeight = false,
}: {
  title: ReactNode;
  description?: ReactNode;
  button?: ReactElement;
  image?: ReactElement;
  /** Fills its container and centers in it, instead of sitting near the top. */
  fullHeight?: boolean;
}) => {
  return (
    <div css={fullHeight ? fullHeightEmptyCenterStyles : emptyCenterStyles}>
      <Empty title={title} description={description ?? null} button={button} image={image} />
    </div>
  );
};

export const MCPServersEmptyState = ({
  isFiltered,
  componentId,
  onCreateServer,
}: {
  isFiltered?: boolean;
  componentId: string;
  onCreateServer?: () => void;
}) => {
  if (isFiltered) {
    return (
      <MCPRegistryEmptyState
        image={<NoIcon />}
        title={
          <FormattedMessage
            defaultMessage="No servers found"
            description="Empty state when MCP server search returns no results"
          />
        }
      />
    );
  }
  return (
    <MCPRegistryEmptyState
      title={<FormattedMessage defaultMessage="Create MCP server" description="Empty state title for MCP servers" />}
      description={
        <FormattedMessage
          defaultMessage="Register and catalog MCP servers for your organization."
          description="Empty state description for MCP servers"
        />
      }
      button={
        <Button
          componentId={componentId}
          type="primary"
          icon={<PlusIcon />}
          disabled={!onCreateServer}
          onClick={onCreateServer}
        >
          <FormattedMessage defaultMessage="Create MCP server" description="MCP servers empty state CTA button" />
        </Button>
      }
    />
  );
};
