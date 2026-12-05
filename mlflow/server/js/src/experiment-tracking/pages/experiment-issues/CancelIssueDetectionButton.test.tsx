import { afterEach, describe, expect, jest, test } from '@jest/globals';
import userEvent from '@testing-library/user-event';
import { renderWithDesignSystem, screen, waitFor, within } from '../../../common/utils/TestUtils.react18';
import Utils from '../../../common/utils/Utils';
import { CancelIssueDetectionButton } from './CancelIssueDetectionButton';

afterEach(() => {
  jest.restoreAllMocks();
});

describe('CancelIssueDetectionButton', () => {
  test('cancels only after confirmation and lets the user keep the run', async () => {
    const cancel = jest.fn<() => Promise<void>>().mockResolvedValue(undefined);
    renderWithDesignSystem(<CancelIssueDetectionButton componentId="test.cancel" onCancel={cancel} />);
    await userEvent.click(screen.getByRole('button', { name: 'Cancel detection' }));
    const dialog = screen.getByRole('dialog');
    expect(dialog).toHaveTextContent('Cancelling discards the analysis done so far');
    expect(cancel).not.toHaveBeenCalled();
    await userEvent.click(within(dialog).getByRole('button', { name: 'Keep running' }));
    expect(cancel).not.toHaveBeenCalled();
    await userEvent.click(screen.getByRole('button', { name: 'Cancel detection' }));
    await userEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Cancel detection' }));
    expect(cancel).toHaveBeenCalledTimes(1);
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
  });

  test('reports a failed cancellation and keeps the dialog retryable', async () => {
    const cancel = jest
      .fn<() => Promise<void>>()
      .mockRejectedValueOnce(new Error('Not the job owner'))
      .mockResolvedValueOnce(undefined);
    const report = jest.spyOn(Utils, 'logErrorAndNotifyUser').mockImplementation(() => {});
    renderWithDesignSystem(<CancelIssueDetectionButton componentId="test.cancel" onCancel={cancel} />);
    await userEvent.click(screen.getByRole('button', { name: 'Cancel detection' }));
    await userEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Cancel detection' }));
    await waitFor(() => expect(report).toHaveBeenCalledWith(expect.stringContaining('Not the job owner')));
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    await userEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Cancel detection' }));
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    expect(cancel).toHaveBeenCalledTimes(2);
  });
});
