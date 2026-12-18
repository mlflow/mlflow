import { useMemo, useState } from 'react';
import {
  Button,
  ChevronLeftIcon,
  ChevronRightIcon,
  CreditCardIcon,
  Empty,
  PencilIcon,
  Spinner,
  Table,
  TableCell,
  TableHeader,
  TableRow,
  Tag,
  Tooltip,
  TrashIcon,
  Typography,
  WarningFillIcon,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';
import { useBudgetPoliciesQuery } from '../../hooks/useBudgetPoliciesQuery';
import { useBudgetWindowsQuery } from '../../hooks/useBudgetWindowsQuery';
import { useEndpointsQuery } from '../../hooks/useEndpointsQuery';
import { formatBudgetAmount, formatDuration, formatOnExceeded } from './budgetFormatUtils';
import { useBudgetScopeLabels } from './useBudgetScopeLabels';
import { TimeAgo } from '../../../shared/web-shared/browse/TimeAgo';
import { Link } from '../../../common/utils/RoutingUtils';
import GatewayRoutes from '../../routes';
import type { BudgetPolicy } from '../../types';

const PAGE_SIZE = 10;

// Window boundaries are in UTC but shown in local time, so even a daily or monthly window usually ends at a
// time of day, sometimes on the previous date. The zone name makes it clear that the time is not UTC.
const WINDOW_END_DATE_FORMAT: Intl.DateTimeFormatOptions = { month: 'short', day: 'numeric', year: 'numeric' };
const WINDOW_END_TIME_FORMAT: Intl.DateTimeFormatOptions = {
  hour: 'numeric',
  minute: '2-digit',
  timeZoneName: 'short',
};
// Fields instead of `timeStyle: 'long'`, which adds seconds that are always :00 on a window boundary.
const WINDOW_END_TOOLTIP_FORMAT: Intl.DateTimeFormatOptions = {
  weekday: 'long',
  year: 'numeric',
  month: 'long',
  day: 'numeric',
  hour: 'numeric',
  minute: '2-digit',
  timeZoneName: 'long',
};

interface BudgetsListProps {
  onEditClick?: (policy: BudgetPolicy) => void;
  onDeleteClick?: (policy: BudgetPolicy) => void;
}

export const BudgetsList = ({ onEditClick, onDeleteClick }: BudgetsListProps) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const { formatMessage, formatDate } = intl;
  const [pageToken, setPageToken] = useState<string | undefined>(undefined);
  const [pageTokenHistory, setPageTokenHistory] = useState<string[]>([]);

  const { data: budgetPolicies, nextPageToken, isLoading } = useBudgetPoliciesQuery(PAGE_SIZE, pageToken);
  const { data: budgetWindows } = useBudgetWindowsQuery();
  const { data: endpoints, isLoading: isEndpointsLoading, error: endpointsError } = useEndpointsQuery();
  const scopeLabels = useBudgetScopeLabels();
  // Absence from an endpoint list we don't actually have yet (still loading, or
  // the request failed) says nothing about the endpoint, so fall back to the plain id.
  const hasEndpointList = !isEndpointsLoading && !endpointsError;

  const endpointNamesById = useMemo(
    () => new Map(endpoints.map((endpoint) => [endpoint.endpoint_id, endpoint.name])),
    [endpoints],
  );

  // The tag comes first and keeps its size, so a long id or username is
  // ellipsized instead of pushing the tag out of the cell.
  const taggedValueStyles = { display: 'flex', alignItems: 'center', gap: theme.spacing.xs, minWidth: 0 };

  const renderScope = (policy: BudgetPolicy) => {
    if (policy.target_scope === 'ENDPOINT') {
      const endpointName = endpointNamesById.get(policy.target_value ?? '');
      if (endpointName) {
        return <Typography.Text>{endpointName}</Typography.Text>;
      }
      if (!hasEndpointList) {
        return <Typography.Text>{policy.target_value}</Typography.Text>;
      }
      // The endpoint is missing from a list that did load. It was deleted
      // (deletion doesn't cascade to budget policies), or auth filtered it out
      // of the list for this user, and the two look the same from here.
      return (
        <Tooltip
          componentId="mlflow.gateway.budgets-list.unavailable-endpoint-tooltip"
          content={formatMessage({
            defaultMessage:
              "This endpoint was deleted, or you don't have access to it. If it was deleted, edit the policy to choose another endpoint, or delete the policy.",
            description:
              'Tooltip explaining that an endpoint-scoped budget policy points at an endpoint missing from the endpoint list',
          })}
        >
          <span css={taggedValueStyles}>
            <Tag componentId="mlflow.gateway.budgets-list.unavailable-endpoint-tag" css={{ flexShrink: 0 }}>
              <FormattedMessage
                defaultMessage="Unavailable"
                description="Tag marking a budget policy whose target endpoint is missing from the endpoint list"
              />
            </Tag>
            <Typography.Text color="secondary" ellipsis css={{ minWidth: 0 }}>
              {policy.target_value}
            </Typography.Text>
          </span>
        </Tooltip>
      );
    }
    if (policy.target_scope === 'USER') {
      // Tag the principal so a username is never mistaken for an endpoint name.
      return (
        <span css={taggedValueStyles}>
          <Tag componentId="mlflow.gateway.budgets-list.user-scope-tag" css={{ flexShrink: 0 }}>
            <FormattedMessage defaultMessage="User" description="Tag marking a per-user budget policy" />
          </Tag>
          <Typography.Text ellipsis css={{ minWidth: 0 }}>
            {policy.target_value}
          </Typography.Text>
        </span>
      );
    }
    return <Typography.Text>{scopeLabels.all[policy.target_scope]}</Typography.Text>;
  };

  const handleNextPage = () => {
    if (nextPageToken) {
      setPageTokenHistory((prev) => [...prev, pageToken ?? '']);
      setPageToken(nextPageToken);
    }
  };

  const handlePreviousPage = () => {
    setPageTokenHistory((prev) => {
      const newHistory = [...prev];
      const prevToken = newHistory.pop();
      setPageToken(prevToken || undefined);
      return newHistory;
    });
  };

  const currentPageIndex = pageTokenHistory.length + 1;
  const hasPreviousPage = pageTokenHistory.length > 0;
  const hasNextPage = Boolean(nextPageToken);

  if (isLoading) {
    return (
      <div
        css={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          gap: theme.spacing.sm,
          padding: theme.spacing.lg,
          minHeight: 200,
        }}
      >
        <Spinner size="small" />
        <FormattedMessage defaultMessage="Loading budget policies..." description="Loading message for budgets list" />
      </div>
    );
  }

  const getEmptyState = () => {
    if (budgetPolicies.length === 0 && !hasPreviousPage) {
      return (
        <Empty
          image={<CreditCardIcon />}
          title={
            <FormattedMessage
              defaultMessage="No budget policies created"
              description="Empty state title for budgets list"
            />
          }
          description={
            <>
              <FormattedMessage
                defaultMessage="Set spending limits and control costs across your endpoints."
                description="Empty state message for budgets list"
              />
              <br />
              <Link componentId="mlflow.gateway.budgets.go_to_endpoints_link" to={GatewayRoutes.gatewayPageRoute}>
                <FormattedMessage defaultMessage="Go to Endpoints" description="Link to endpoints page" />
              </Link>
            </>
          }
        />
      );
    }
    return null;
  };

  return (
    <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.md }}>
      <Table
        scrollable
        noMinHeight
        empty={getEmptyState()}
        css={{
          borderLeft: `1px solid ${theme.colors.border}`,
          borderRight: `1px solid ${theme.colors.border}`,
          borderTop: `1px solid ${theme.colors.border}`,
          borderBottom: budgetPolicies.length === 0 ? `1px solid ${theme.colors.border}` : 'none',
          borderRadius: theme.general.borderRadiusBase,
          overflow: 'hidden',
        }}
      >
        <TableRow isHeader>
          <TableHeader componentId="mlflow.gateway.budgets-list.limit-header" css={{ flex: 1 }}>
            <FormattedMessage defaultMessage="Budget" description="Budget amount column header" />
          </TableHeader>
          <TableHeader componentId="mlflow.gateway.budgets-list.scope-header" css={{ flex: 1 }}>
            <FormattedMessage defaultMessage="Applies to" description="Budget scope column header" />
          </TableHeader>
          <TableHeader componentId="mlflow.gateway.budgets-list.duration-header" css={{ flex: 1 }}>
            <FormattedMessage defaultMessage="Reset period" description="Budget reset period column header" />
          </TableHeader>
          <TableHeader componentId="mlflow.gateway.budgets-list.action-header" css={{ flex: 1 }}>
            <FormattedMessage defaultMessage="On Exceeded" description="Budget on exceeded column header" />
          </TableHeader>
          <TableHeader componentId="mlflow.gateway.budgets-list.window-start-header" css={{ flex: 1 }}>
            <FormattedMessage defaultMessage="Window Start" description="Budget window start date column header" />
          </TableHeader>
          {/* Twice the width of the other columns, so the date, time, and zone fit on one line at common widths. */}
          <TableHeader componentId="mlflow.gateway.budgets-list.window-end-header" css={{ flex: 2 }}>
            <FormattedMessage defaultMessage="Window End" description="Budget window end date column header" />
          </TableHeader>
          <TableHeader componentId="mlflow.gateway.budgets-list.current-spend-header" css={{ flex: 1 }}>
            <FormattedMessage defaultMessage="Current Spend" description="Budget current spend column header" />
          </TableHeader>
          <TableHeader componentId="mlflow.gateway.budgets-list.updated-header" css={{ flex: 1 }}>
            <FormattedMessage defaultMessage="Last updated" description="Last updated column header" />
          </TableHeader>
          <TableHeader
            componentId="mlflow.gateway.budgets-list.actions-header"
            css={{ flex: 0, minWidth: 96, maxWidth: 96 }}
          />
        </TableRow>
        {budgetPolicies.map((policy: BudgetPolicy) => {
          const window = budgetWindows[policy.budget_policy_id];
          return (
            <TableRow key={policy.budget_policy_id}>
              <TableCell css={{ flex: 1 }}>
                <Tooltip
                  componentId="mlflow.gateway.budgets-list.budget-amount-tooltip"
                  content={formatBudgetAmount(intl, policy.budget_amount, policy.budget_unit, 6)}
                >
                  <span>
                    <Typography.Text>
                      {formatBudgetAmount(intl, policy.budget_amount, policy.budget_unit)}
                    </Typography.Text>
                  </span>
                </Tooltip>
              </TableCell>
              <TableCell css={{ flex: 1 }}>{renderScope(policy)}</TableCell>
              <TableCell css={{ flex: 1 }}>
                <Typography.Text>{formatDuration(intl, policy.duration.value, policy.duration.unit)}</Typography.Text>
              </TableCell>
              <TableCell css={{ flex: 1 }}>
                <Typography.Text>{formatOnExceeded(intl, policy.budget_action)}</Typography.Text>
              </TableCell>
              <TableCell css={{ flex: 1 }}>
                {window ? (
                  <TimeAgo date={new Date(window.window_start_ms)} />
                ) : (
                  <Typography.Text color="secondary">—</Typography.Text>
                )}
              </TableCell>
              {/* Wraps instead of truncating, so a narrow column doesn't cut off the time of day. */}
              <TableCell css={{ flex: 2 }} multiline>
                {window ? (
                  <Tooltip
                    componentId="mlflow.gateway.budgets-list.window-end-tooltip"
                    content={formatDate(window.window_end_ms, WINDOW_END_TOOLTIP_FORMAT)}
                  >
                    <span>
                      <Typography.Text>
                        {/* The time moves to the next line as a whole when it doesn't fit after the date, and
                            wraps inside only when the column is narrower than the time itself, so nothing is cut off. */}
                        {formatDate(window.window_end_ms, WINDOW_END_DATE_FORMAT)}{' '}
                        <span css={{ display: 'inline-block' }}>
                          {formatDate(window.window_end_ms, WINDOW_END_TIME_FORMAT)}
                        </span>
                      </Typography.Text>
                    </span>
                  </Tooltip>
                ) : (
                  <Typography.Text color="secondary">—</Typography.Text>
                )}
              </TableCell>
              <TableCell css={{ flex: 1 }}>
                {window ? (
                  (() => {
                    const isBudgetExceeded = window.current_spend >= policy.budget_amount;
                    return (
                      <Tooltip
                        componentId="mlflow.gateway.budgets-list.current-spend-tooltip"
                        content={formatBudgetAmount(intl, window.current_spend, policy.budget_unit, 6)}
                      >
                        <div css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.xs }}>
                          <Typography.Text color={isBudgetExceeded ? 'error' : undefined}>
                            {formatBudgetAmount(intl, window.current_spend, policy.budget_unit)}
                          </Typography.Text>
                          {isBudgetExceeded && (
                            <Tooltip
                              componentId="mlflow.gateway.budgets-list.budget-exceeded-tooltip"
                              content={formatMessage(
                                {
                                  defaultMessage: 'Budget exceeded: {spend} of {limit} spent',
                                  description: 'Tooltip shown when current spend exceeds the budget limit',
                                },
                                {
                                  spend: formatBudgetAmount(intl, window.current_spend, policy.budget_unit, 6),
                                  limit: formatBudgetAmount(intl, policy.budget_amount, policy.budget_unit, 6),
                                },
                              )}
                            >
                              <WarningFillIcon
                                aria-label={formatMessage({
                                  defaultMessage: 'Budget exceeded',
                                  description: 'Warning icon label for exceeded budget',
                                })}
                                css={{
                                  fontSize: theme.typography.fontSizeSm,
                                  color: theme.colors.textValidationDanger,
                                }}
                              />
                            </Tooltip>
                          )}
                        </div>
                      </Tooltip>
                    );
                  })()
                ) : (
                  <Typography.Text color="secondary">—</Typography.Text>
                )}
              </TableCell>
              <TableCell css={{ flex: 1 }}>
                <TimeAgo date={new Date(policy.last_updated_at)} />
              </TableCell>
              <TableCell css={{ flex: 0, minWidth: 96, maxWidth: 96 }}>
                <div css={{ display: 'flex', gap: theme.spacing.xs }}>
                  <Button
                    componentId="mlflow.gateway.budgets-list.edit-button"
                    type="primary"
                    icon={<PencilIcon />}
                    aria-label={formatMessage({
                      defaultMessage: 'Edit budget policy',
                      description: 'Gateway > Budgets list > Edit budget policy button aria label',
                    })}
                    onClick={() => onEditClick?.(policy)}
                  />
                  <Button
                    componentId="mlflow.gateway.budgets-list.delete-button"
                    type="primary"
                    icon={<TrashIcon />}
                    aria-label={formatMessage({
                      defaultMessage: 'Delete budget policy',
                      description: 'Gateway > Budgets list > Delete budget policy button aria label',
                    })}
                    onClick={() => onDeleteClick?.(policy)}
                  />
                </div>
              </TableCell>
            </TableRow>
          );
        })}
      </Table>
      {(hasPreviousPage || hasNextPage) && (
        <div css={{ display: 'flex', justifyContent: 'center', alignItems: 'center', gap: theme.spacing.sm }}>
          <Button
            componentId="mlflow.gateway.budgets-list.previous-page"
            type="tertiary"
            icon={<ChevronLeftIcon />}
            disabled={!hasPreviousPage}
            onClick={handlePreviousPage}
          >
            <FormattedMessage defaultMessage="Previous" description="Previous page button" />
          </Button>
          <Typography.Text color="secondary">
            <FormattedMessage
              defaultMessage="Page {page}"
              description="Current page indicator"
              values={{ page: currentPageIndex }}
            />
          </Typography.Text>
          <Button
            componentId="mlflow.gateway.budgets-list.next-page"
            type="tertiary"
            endIcon={<ChevronRightIcon />}
            disabled={!hasNextPage}
            onClick={handleNextPage}
          >
            <FormattedMessage defaultMessage="Next" description="Next page button" />
          </Button>
        </div>
      )}
    </div>
  );
};
