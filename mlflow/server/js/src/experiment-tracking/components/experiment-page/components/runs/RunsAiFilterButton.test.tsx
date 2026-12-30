import { expect, jest, test } from '@jest/globals';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { RunsAiFilterButton } from './RunsAiFilterButton';

jest.mock('../../../AiFilterButton', () => ({
  AiFilterButton: ({
    parseFilter,
    onApply,
  }: {
    parseFilter: (parts: string[]) => { filter: string } | undefined;
    onApply: (filter: string) => void;
  }) => {
    const apply = (parts: string[]) => {
      const parsed = parseFilter(parts);
      if (parsed) onApply(parsed.filter);
    };
    return (
      <>
        <button onClick={() => apply(["attributes.status = 'FAILED'", 'metrics.accuracy >= 0.9'])}>Valid filter</button>
        <button onClick={() => apply(["attributes.status = 'FAILED'", 'rows with no labels'])}>Invalid filter</button>
      </>
    );
  },
}));

test('sends valid predicates to run search and rejects a suggestion containing an invalid predicate', async () => {
  const user = userEvent.setup();
  const onApply = jest.fn();
  render(<RunsAiFilterButton onApply={onApply} />);

  await user.click(screen.getByRole('button', { name: 'Invalid filter' }));
  expect(onApply).not.toHaveBeenCalled();

  await user.click(screen.getByRole('button', { name: 'Valid filter' }));
  expect(onApply).toHaveBeenCalledWith("attributes.status = 'FAILED' AND metrics.accuracy >= 0.9");
});
