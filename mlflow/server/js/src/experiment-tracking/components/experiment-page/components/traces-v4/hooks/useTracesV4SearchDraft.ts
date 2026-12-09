import { useCallback, useEffect, useMemo, useRef } from 'react';
import type { TracesTableSearchDraft } from '@databricks/web-shared/traces-table';

export interface UseTracesV4SearchDraftResult {
  draft: TracesTableSearchDraft;
  setInput: (next: string) => void;
  clear: () => void;
  submit: () => void;
}

export const useTracesV4SearchDraft = ({
  committedValue,
  onCommit,
  scopeKey,
}: {
  committedValue: string;
  onCommit: (next: string) => void;
  scopeKey: string;
}): UseTracesV4SearchDraftResult => {
  const valueRef = useRef(committedValue);
  const listenersRef = useRef(new Set<() => void>());

  const setInput = useCallback((next: string) => {
    if (valueRef.current !== next) {
      valueRef.current = next;
      listenersRef.current.forEach((listener) => listener());
    }
  }, []);

  useEffect(() => setInput(committedValue), [committedValue, scopeKey, setInput]);

  const draft = useMemo<TracesTableSearchDraft>(
    () => ({
      get: () => valueRef.current,
      subscribe: (listener) => {
        listenersRef.current.add(listener);
        return () => listenersRef.current.delete(listener);
      },
    }),
    [],
  );
  const clear = useCallback(() => {
    setInput('');
    onCommit('');
  }, [onCommit, setInput]);
  const submit = useCallback(() => onCommit(valueRef.current), [onCommit]);

  return useMemo(() => ({ draft, setInput, clear, submit }), [clear, draft, setInput, submit]);
};
