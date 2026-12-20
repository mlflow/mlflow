import { Button, HistoryIcon, Input, SearchIcon, Tooltip, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';
import { DetectIssuesButton } from '@databricks/web-shared/genai-traces-table/components/DetectIssuesButton';
import { useNavigate } from '../../../common/utils/RoutingUtils';
import Routes from '../../routes';
import { CancelIssueDetectionButton } from './CancelIssueDetectionButton';
import { IssueDetectionSettingsControl } from './IssueDetectionSettingsControl';
import { ExperimentIssuesScheduleControl, type LastDetectionRun } from './ExperimentIssuesScheduleControl';
import { ExperimentIssuesNextSteps } from './ExperimentIssuesNextSteps';
import { ExperimentIssuesFilterControl } from './ExperimentIssuesToolbar';
import type { ExperimentIssuesToolbarControls } from './useExperimentIssuesListControls';

const COMPONENT_ID = 'mlflow.experiment-issues.action-bar';

export interface ExperimentIssuesActionBarProps {
  experimentId: string;
  showNextSteps: boolean;
  controls: ExperimentIssuesToolbarControls;
  /** The search box's text as typed, which may not have been committed to the search yet. */
  searchInput: string;
  onSearchInputChange: (value: string) => void;
  /** Commits the typed search now, rather than after the debounce. */
  onSearchSubmit: () => void;
  onSearchClear: () => void;
  /** Loading state comes from the OSS job lifecycle. */
  isDetecting: boolean;
  detectionEnabled: boolean;
  lastRun: LastDetectionRun;

  onRunDetection: () => void;
  /**
   * Ends the detection in progress. Unset while there is no run to end -- either none is in
   * flight, or one is still being created -- which is what keeps the button spinning rather
   * than offering to cancel something that does not exist yet.
   */
  onCancelDetection?: () => Promise<void>;
}

/**
 * The row above the issue list and detail: the title search and filters that narrow
 * the list, then the actions that produce new Issues. The active filter chips sit with the list.
 */
export const ExperimentIssuesActionBar = ({
  experimentId,
  showNextSteps,
  controls,
  searchInput,
  onSearchInputChange,
  onSearchSubmit,
  onSearchClear,
  isDetecting,
  detectionEnabled,
  lastRun,
  onRunDetection,
  onCancelDetection,
}: ExperimentIssuesActionBarProps) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const navigate = useNavigate();
  const renderNextSteps = (openSchedule?: () => void) =>
    showNextSteps && (
      <ExperimentIssuesNextSteps
        experimentId={experimentId}
        onOpenSchedule={openSchedule}
        onFilterOpenIssues={() => controls.setStatuses(['pending'])}
      />
    );
  return (
    <div
      role="toolbar"
      aria-label={intl.formatMessage({
        defaultMessage: 'Search and detect issues',
        description:
          'Experiment issues tab > Accessible label of the row with the search, filters and detection actions',
      })}
      css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.sm }}
    >
      {/* Sized by its wrapper, so the box shrinks before the actions on the right wrap. */}
      <div css={{ flex: '0 1 400px', minWidth: 0 }}>
        <Input
          componentId={`${COMPONENT_ID}.search`}
          prefix={<SearchIcon />}
          allowClear
          value={searchInput}
          onChange={(event) => onSearchInputChange(event.target.value)}
          onClear={onSearchClear}
          onPressEnter={onSearchSubmit}
          placeholder={intl.formatMessage({
            defaultMessage: 'Search issues by title',
            description: 'Experiment issues tab > Placeholder of the search box that matches issue titles',
          })}
          aria-label={intl.formatMessage({
            defaultMessage: 'Search issues by title',
            description: 'Experiment issues tab > Accessible label of the search box that matches issue titles',
          })}
        />
      </div>
      <ExperimentIssuesFilterControl controls={controls} align="start" />
      <div css={{ flex: 1 }} />
      {/* Leads the detection group on the right, but outside its `detectionEnabled` gate: this
          reads the runs an experiment has already recorded, which outlive whatever made them
          possible. A tooltip because the icon alone does not say which history it means. */}
      <Tooltip
        componentId={`${COMPONENT_ID}.run-history.tooltip`}
        content={
          <FormattedMessage
            defaultMessage="Issue detection run history"
            description="Experiment issues tab > Tooltip on the toolbar button opening the detection run history"
          />
        }
      >
        <Button
          componentId={`${COMPONENT_ID}.run-history`}
          icon={<HistoryIcon />}
          aria-label={intl.formatMessage({
            defaultMessage: 'Issue detection run history',
            description: 'Experiment issues tab > Accessible label for the toolbar button opening the run history',
          })}
          onClick={() => navigate(Routes.getIssueDetectionRunsRoute(experimentId))}
        />
      </Tooltip>
      {detectionEnabled ? (
        <>
          <IssueDetectionSettingsControl experimentId={experimentId} />
          <ExperimentIssuesScheduleControl
            experimentId={experimentId}
            lastRun={lastRun}
            renderNextSteps={renderNextSteps}
          />
        </>
      ) : (
        renderNextSteps()
      )}
      {detectionEnabled &&
        // A run that exists can be cancelled, so the action becomes that rather than a disabled
        // button with no way out of a run that has stopped reporting progress. While one is still
        // being created there is nothing to cancel, so the detect button spins instead.
        (isDetecting && onCancelDetection ? (
          <CancelIssueDetectionButton
            componentId="mlflow.experiment-issues.cancel-detection"
            onCancel={onCancelDetection}
          />
        ) : (
          <DetectIssuesButton
            componentId="mlflow.experiment-issues.detect"
            onClick={onRunDetection}
            loading={isDetecting}
          />
        ))}
    </div>
  );
};
