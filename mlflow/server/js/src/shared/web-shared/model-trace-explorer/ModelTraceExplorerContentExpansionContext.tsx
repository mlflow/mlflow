import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';

interface ExpansionCommand {
  version: number;
  expanded: boolean;
}

const ContentExpansionContext = createContext<{
  command: ExpansionCommand | undefined;
  allExpandedNow: () => boolean;
  report: (id: symbol, expanded: boolean | undefined) => void;
} | null>(null);

const ContentExpansionSummaryContext = createContext<{
  hasExpandableItems: boolean;
  allExpanded: boolean;
  toggleAll: () => void;
} | null>(null);

export const ModelTraceExplorerContentExpansionProvider = ({ children }: { children: ReactNode }) => {
  const items = useRef(new Map<symbol, boolean>());
  const [command, setCommand] = useState<ExpansionCommand>();
  const [summary, setSummary] = useState({ hasExpandableItems: false, allExpanded: false });

  const allExpandedNow = useCallback(
    () => items.current.size > 0 && Array.from(items.current.values()).every(Boolean),
    [],
  );
  const report = useCallback(
    (id: symbol, expanded: boolean | undefined) => {
      if (expanded === undefined) {
        if (!items.current.delete(id)) {
          return;
        }
      } else {
        if (items.current.get(id) === expanded) {
          return;
        }
        items.current.set(id, expanded);
      }
      const hasExpandableItems = items.current.size > 0;
      const allExpanded = allExpandedNow();
      setSummary((previous) =>
        previous.hasExpandableItems === hasExpandableItems && previous.allExpanded === allExpanded
          ? previous
          : { hasExpandableItems, allExpanded },
      );
    },
    [allExpandedNow],
  );

  const toggleAll = useCallback(() => {
    if (items.current.size > 0) {
      const expanded = !allExpandedNow();
      setCommand((current) => ({ version: (current?.version ?? 0) + 1, expanded }));
    }
  }, [allExpandedNow]);
  const controller = useMemo(() => ({ command, allExpandedNow, report }), [command, allExpandedNow, report]);
  const controls = useMemo(() => ({ ...summary, toggleAll }), [summary, toggleAll]);

  return (
    <ContentExpansionContext.Provider value={controller}>
      <ContentExpansionSummaryContext.Provider value={controls}>{children}</ContentExpansionSummaryContext.Provider>
    </ContentExpansionContext.Provider>
  );
};

export const useModelTraceExplorerContentExpansion = () => useContext(ContentExpansionSummaryContext);

export const useModelTraceExplorerExpandableContent = (isExpandable: boolean, initiallyExpanded = false) => {
  const controller = useContext(ContentExpansionContext);
  const command = controller?.command;
  const report = controller?.report;
  const [id] = useState(() => Symbol());
  const [state, setState] = useState(() => ({
    version: command?.version,
    expanded: Boolean(command?.expanded && controller?.allExpandedNow()) || initiallyExpanded,
  }));
  const expanded = command && state.version !== command.version ? command.expanded : state.expanded;
  if (command && state.version !== command.version) {
    setState(command);
  }

  useEffect(() => {
    report?.(id, isExpandable ? expanded : undefined);
  }, [report, id, isExpandable, expanded]);
  useEffect(() => () => report?.(id, undefined), [report, id]);
  const setExpanded = (next: boolean) => setState({ version: command?.version, expanded: next });
  return [expanded, setExpanded] as const;
};
