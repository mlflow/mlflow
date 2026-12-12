import { describe, expect, jest, test } from '@jest/globals';
import { act, render, renderHook } from '@testing-library/react';
import { useTracesTableSearchDraftValue, type TracesTableSearchDraft } from '@databricks/web-shared/traces-table';
import { useTracesV4SearchDraft } from './useTracesV4SearchDraft';

const DraftValue = ({ draft }: { draft: TracesTableSearchDraft }) => (
  <span>{useTracesTableSearchDraftValue(draft)}</span>
);

describe('useTracesV4SearchDraft', () => {
  test('updates only subscribers and submits the latest text', () => {
    const onCommit = jest.fn();
    const ownerRender = jest.fn();
    const { result } = renderHook(() => {
      ownerRender();
      return useTracesV4SearchDraft({ committedValue: '', onCommit, scopeKey: 'experiment-1' });
    });
    const initialOwnerRenders = ownerRender.mock.calls.length;
    const screen = render(<DraftValue draft={result.current.draft} />);

    act(() => result.current.setInput('new query'));

    expect(screen.getByText('new query')).toBeVisible();
    expect(ownerRender).toHaveBeenCalledTimes(initialOwnerRenders);
    act(() => result.current.submit());
    expect(onCommit).toHaveBeenCalledWith('new query');
  });
});
