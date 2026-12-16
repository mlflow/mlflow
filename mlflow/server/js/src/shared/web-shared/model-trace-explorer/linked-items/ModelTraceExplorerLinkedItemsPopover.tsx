import type { ReactNode } from 'react';
import {
  ApplyDesignSystemContextOverrides,
  Button,
  Popover,
  Typography,
  useDesignSystemTheme,
} from '@databricks/design-system';

import { Link } from '../RoutingUtils';

export interface ModelTraceExplorerLinkedItem {
  key: string;
  label: string;
  to: string;
  componentId: string;
  secondaryText?: string;
}

interface LinkedItemsTriggerProps {
  componentId: string;
  icon: ReactNode;
  label: string;
  ariaLabel: string;
}

export interface ModelTraceExplorerLinkedItemsPopoverProps {
  componentId: string;
  trigger: LinkedItemsTriggerProps;
  title: string;
  items: ModelTraceExplorerLinkedItem[];
  footer?: ReactNode;
  minWidth?: number;
}

const LinkedItemsTrigger = ({ componentId, icon, label, ariaLabel }: LinkedItemsTriggerProps) => (
  <Popover.Trigger asChild>
    <Button componentId={componentId} aria-label={ariaLabel} icon={icon} size="small" type="tertiary">
      {label}
    </Button>
  </Popover.Trigger>
);

export const ModelTraceExplorerLinkedItemsPopover = ({
  componentId,
  trigger,
  title,
  items,
  footer,
  minWidth = 0,
}: ModelTraceExplorerLinkedItemsPopoverProps): JSX.Element => {
  const { theme } = useDesignSystemTheme();

  return (
    <ApplyDesignSystemContextOverrides getPopupContainer={() => document.body}>
      <Popover.Root componentId={componentId}>
        <LinkedItemsTrigger {...trigger} />
        <Popover.Content align="end" minWidth={minWidth} maxWidth={400}>
          <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.sm }}>
            <Typography.Text bold>{title}</Typography.Text>
            <ul
              css={{
                display: 'flex',
                flexDirection: 'column',
                gap: theme.spacing.sm,
                listStyle: 'none',
                margin: 0,
                padding: `${theme.spacing.sm}px 0 0`,
                borderTop: `1px solid ${theme.colors.border}`,
                maxHeight: 240,
                overflowY: 'auto',
              }}
            >
              {items.map((item) => (
                <li
                  key={item.key}
                  css={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: theme.spacing.sm,
                    minWidth: 0,
                    whiteSpace: 'nowrap',
                  }}
                >
                  <Link
                    componentId={item.componentId}
                    to={item.to}
                    target="_blank"
                    rel="noreferrer"
                    css={{
                      flex: 1,
                      minWidth: 0,
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}
                  >
                    {item.label}
                  </Link>
                  {item.secondaryText && (
                    <span css={{ flexShrink: 0, whiteSpace: 'nowrap' }}>
                      <Typography.Text color="secondary">{item.secondaryText}</Typography.Text>
                    </span>
                  )}
                </li>
              ))}
            </ul>
            {footer}
          </div>
        </Popover.Content>
      </Popover.Root>
    </ApplyDesignSystemContextOverrides>
  );
};
