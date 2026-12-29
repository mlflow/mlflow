import {
  ArrowUpIcon,
  Button,
  CheckIcon,
  ChevronDownIcon,
  DropdownMenu,
  FilterIcon,
  SortAscendingIcon,
  SortDescendingIcon,
  Tooltip,
  Typography,
  UserIcon,
  useDesignSystemTheme,
  VisibleOffIcon,
} from '@databricks/design-system';
import { FormattedMessage, useIntl } from '@databricks/i18n';
import { useRef } from 'react';
import type { SortDirection, TraceColumnHeaderAction } from './types';

// Static componentId prefix — the `@databricks/no-dynamic-property-value` rule needs static literals.
const COMPONENT_ID = 'web-shared.traces-table.header-menu';

// Keep row/resize handlers from firing when the user interacts with the menu trigger.
const stopPropagation = (event: React.MouseEvent) => event.stopPropagation();

interface TraceColumnHeaderMenuProps {
  sortable: boolean;
  sortDirection: SortDirection | 'none';
  onSortAscending: () => void;
  onSortDescending: () => void;
  /** Omit → no Hide item (and, on a non-sortable column, no menu at all). */
  onHide?: () => void;
  onFilter?: () => void;
  action?: TraceColumnHeaderAction;
  /** Product options rendered above Hide column. */
  menuContent?: React.ReactNode;
  triggerLabel: string;
}

/** The per-column header dropdown: Sort ascending/descending (sortable columns) and Hide column. */
export const TraceColumnHeaderMenu = ({
  sortable,
  sortDirection,
  onSortAscending,
  onSortDescending,
  onHide,
  onFilter,
  action,
  menuContent,
  triggerLabel,
}: TraceColumnHeaderMenuProps): JSX.Element => {
  const { theme } = useDesignSystemTheme();
  const iconCss = { marginRight: theme.spacing.sm };
  const pendingFilterRef = useRef<() => void>();

  return (
    <DropdownMenu.Root modal={false}>
      <DropdownMenu.Trigger asChild>
        <Button
          componentId={`${COMPONENT_ID}.trigger`}
          size="small"
          type="tertiary"
          icon={<ChevronDownIcon css={{ color: theme.colors.textSecondary }} />}
          aria-label={triggerLabel}
          onClick={stopPropagation}
          data-trace-column-filter-menu={onFilter ? '' : undefined}
        />
      </DropdownMenu.Trigger>
      <DropdownMenu.Content
        align="start"
        data-trace-column-filter-menu={onFilter ? '' : undefined}
        onCloseAutoFocus={(event) => {
          const filter = pendingFilterRef.current;
          pendingFilterRef.current = undefined;
          if (filter) {
            event.preventDefault();
            filter();
          }
        }}
      >
        {sortable && (
          <>
            <DropdownMenu.Item componentId={`${COMPONENT_ID}.sort-ascending`} onClick={onSortAscending}>
              <SortAscendingIcon css={iconCss} />
              <FormattedMessage
                defaultMessage="Sort ascending"
                description="Traces table column header menu item to sort the column in ascending order"
              />
              {sortDirection === 'asc' && (
                <DropdownMenu.HintColumn>
                  <CheckIcon />
                </DropdownMenu.HintColumn>
              )}
            </DropdownMenu.Item>
            <DropdownMenu.Item componentId={`${COMPONENT_ID}.sort-descending`} onClick={onSortDescending}>
              <SortDescendingIcon css={iconCss} />
              <FormattedMessage
                defaultMessage="Sort descending"
                description="Traces table column header menu item to sort the column in descending order"
              />
              {sortDirection === 'desc' && (
                <DropdownMenu.HintColumn>
                  <CheckIcon />
                </DropdownMenu.HintColumn>
              )}
            </DropdownMenu.Item>
          </>
        )}
        {sortable && (action || onFilter) && <DropdownMenu.Separator />}
        {action && (
          <DropdownMenu.Item componentId={`${COMPONENT_ID}.action`} onClick={action.onClick}>
            <DropdownMenu.IconWrapper>{action.icon}</DropdownMenu.IconWrapper>
            {action.label}
          </DropdownMenu.Item>
        )}
        {onFilter && (
          <DropdownMenu.Item
            componentId="web-shared.traces-table.header-menu.filter-by-column"
            onSelect={() => {
              pendingFilterRef.current = onFilter;
            }}
          >
            <FilterIcon css={iconCss} />
            <FormattedMessage
              defaultMessage="Filter by this column"
              description="Menu option to open the trace filters for the selected column"
            />
          </DropdownMenu.Item>
        )}
        {menuContent}
        {onHide && (sortable || action || onFilter || menuContent) && <DropdownMenu.Separator />}
        {onHide && (
          <DropdownMenu.Item componentId={`${COMPONENT_ID}.hide-column`} onClick={onHide}>
            <VisibleOffIcon css={iconCss} />
            <FormattedMessage
              defaultMessage="Hide column"
              description="Traces table column header menu item to hide the column"
            />
          </DropdownMenu.Item>
        )}
      </DropdownMenu.Content>
    </DropdownMenu.Root>
  );
};

export interface TraceColumnHeaderProps {
  columnId: string;
  label: React.ReactNode;
  /** Plain-text column name for the menu trigger's accessible label. */
  labelText?: string;
  sortable: boolean;
  sortDirection: SortDirection | 'none';
  onSortAscending: () => void;
  onSortDescending: () => void;
  onHide?: () => void;
  onFilter?: () => void;
  action?: TraceColumnHeaderAction;
  /** Product options rendered in the column menu, above Hide column. */
  menuContent?: React.ReactNode;
  /** Consumer-owned explanation shown on the active sort toggle. */
  sortTooltip?: string;
  /** `'rich'` renders the label as a block that fills the header and overlays the menu trigger. */
  headerVariant?: 'standard' | 'rich';
  /** Consumer-computed summary rendered beneath the column title. */
  summary?: React.ReactNode;
  titleMinHeight?: number;
}

/**
 * Header-cell content with a per-column options menu. Replaces DuBois `sortable` (can't nest a menu
 * inside its button trigger); sort moved into the menu dropdown.
 */
export const TraceColumnHeader = ({
  columnId,
  label,
  labelText,
  sortable,
  sortDirection,
  onSortAscending,
  onSortDescending,
  onHide,
  onFilter,
  action,
  menuContent,
  sortTooltip,
  headerVariant = 'standard',
  summary,
  titleMinHeight,
}: TraceColumnHeaderProps): JSX.Element => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();

  const triggerLabel = labelText
    ? intl.formatMessage(
        {
          defaultMessage: 'Column options for {column}',
          description: 'Accessible label for the per-column options menu button in the traces table header',
        },
        { column: labelText },
      )
    : intl.formatMessage({
        defaultMessage: 'Column options',
        description: 'Accessible label for the per-column options menu button in the traces table header',
      });

  const showMenu = sortable || Boolean(onHide) || Boolean(action) || Boolean(onFilter) || Boolean(menuContent);
  const hasSummary = summary !== undefined && summary !== null;
  // A summary stacks under the title, so the menu trigger pins to the title's top like a rich header.
  const isBlockHeader = headerVariant === 'rich' || hasSummary;

  const columnIcon =
    columnId === 'input' ? (
      <UserIcon />
    ) : columnId === 'output' ? (
      <ArrowUpIcon css={{ transform: 'rotate(45deg)' }} />
    ) : null;

  const sortToggleLabel = labelText
    ? intl.formatMessage(
        {
          defaultMessage: 'Sort by {column}',
          description: 'Accessible label for the clickable sort-direction toggle in a traces table column header',
        },
        { column: labelText },
      )
    : intl.formatMessage({
        defaultMessage: 'Sort',
        description: 'Accessible label for the clickable sort-direction toggle in a traces table column header',
      });

  const sortToggle = (
    <Button
      componentId={`${COMPONENT_ID}.sort-toggle`}
      size="small"
      icon={sortDirection === 'asc' ? <SortAscendingIcon /> : <SortDescendingIcon />}
      aria-label={sortToggleLabel}
      onClick={(event) => {
        stopPropagation(event);
        if (sortDirection === 'asc') {
          onSortDescending();
        } else {
          onSortAscending();
        }
      }}
    />
  );

  const title = (
    <div
      css={{
        display: 'flex',
        alignItems: 'center',
        gap: theme.spacing.xs,
        width: '100%',
        minWidth: 0,
        position: isBlockHeader ? 'relative' : undefined,
        ...(titleMinHeight !== undefined ? { minHeight: titleMinHeight } : {}),
      }}
    >
      {columnIcon && (
        <span
          aria-hidden
          css={{
            display: 'inline-flex',
            flexShrink: 0,
            color: theme.colors.textSecondary,
            fontSize: theme.typography.fontSizeBase,
          }}
        >
          {columnIcon}
        </span>
      )}
      {headerVariant === 'rich' ? (
        <div css={{ minWidth: 0, flex: '1 1 auto' }}>{label}</div>
      ) : (
        <Typography.Text bold size="sm" color="secondary" ellipsis css={{ minWidth: 0, flex: '0 1 auto' }}>
          {label}
        </Typography.Text>
      )}
      {sortable && sortDirection !== 'none' && (
        // Clicking the active-sort icon flips direction, so reversing sort doesn't need the menu.
        <span css={{ flexShrink: 0 }}>
          {sortTooltip ? (
            <Tooltip componentId={`${COMPONENT_ID}.sort-tooltip`} content={sortTooltip}>
              {sortToggle}
            </Tooltip>
          ) : (
            sortToggle
          )}
        </span>
      )}
      {showMenu && (
        <span
          className="traces-table-header-menu-trigger"
          css={{
            display: 'inline-flex',
            flexShrink: 0,
            opacity: 0,
            transition: 'opacity 0.1s ease',
            ...(isBlockHeader
              ? { position: 'absolute', top: 0, right: 0, backgroundColor: theme.colors.backgroundPrimary }
              : {}),
          }}
        >
          <TraceColumnHeaderMenu
            sortable={sortable}
            sortDirection={sortDirection}
            onSortAscending={onSortAscending}
            onSortDescending={onSortDescending}
            onHide={onHide}
            onFilter={onFilter}
            action={action}
            menuContent={menuContent}
            triggerLabel={triggerLabel}
          />
        </span>
      )}
    </div>
  );

  return hasSummary ? (
    <div css={{ width: '100%', minWidth: 0, display: 'flex', flexDirection: 'column', gap: theme.spacing.xs }}>
      {title}
      {summary}
    </div>
  ) : (
    title
  );
};
