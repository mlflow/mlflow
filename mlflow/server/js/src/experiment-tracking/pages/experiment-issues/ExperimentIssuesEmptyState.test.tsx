import { expect, jest, test } from '@jest/globals';
import userEvent from '@testing-library/user-event';
import { renderWithDesignSystem, screen } from '../../../common/utils/TestUtils.react18';
import { ExperimentIssuesEmptyState } from './ExperimentIssuesEmptyState';

test('lets users explore the example workflow and still open issue detection', async () => {
  const onRunIssueDetection = jest.fn();
  renderWithDesignSystem(
    <ExperimentIssuesEmptyState
      detectionEnabled
      hasCompletedDetectionRuns={false}
      hasFailedDetectionRun={false}
      hasTimedOutDetectionRun={false}
      isDetecting={false}
      onRunIssueDetection={onRunIssueDetection}
    />,
  );
  const detect = screen.getByRole('tab', { name: 'Detect' });
  expect(detect).toHaveAttribute('aria-selected', 'true');
  expect(screen.getByRole('tabpanel', { name: 'Detect' })).toHaveTextContent('Availability searches time out');

  await userEvent.click(screen.getByRole('tab', { name: 'Fix' }));
  expect(screen.getByRole('tabpanel', { name: 'Fix' })).toHaveTextContent('copy the suggested fix prompt');
  await userEvent.click(screen.getByRole('tab', { name: 'Stay fixed' }));
  expect(screen.getByRole('tabpanel', { name: 'Stay fixed' })).toHaveTextContent('No timeouts in the latest scan');

  await userEvent.click(screen.getByRole('button', { name: 'Run issue detection' }));
  expect(onRunIssueDetection).toHaveBeenCalledTimes(1);
});
