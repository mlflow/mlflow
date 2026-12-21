import type { ModelTraceSpanNode, SearchMatch } from '../ModelTrace.types';
import { getMatchesFromSpan } from '../ModelTraceExplorer.utils';

const BATCH_MS = 8;

export function collectModelTraceSearchMatches(
  roots: ModelTraceSpanNode[],
  filter: string,
  onComplete: (matches: Map<ModelTraceSpanNode, SearchMatch[]>) => void,
): () => void {
  const pending = [...roots];
  const matches = new Map<ModelTraceSpanNode, SearchMatch[]>();
  let timer: ReturnType<typeof setTimeout> | undefined;

  const collectBatch = () => {
    const deadline = performance.now() + BATCH_MS;
    while (pending.length) {
      const span = pending.pop();
      if (span && !matches.has(span)) {
        matches.set(span, getMatchesFromSpan(span, filter));
        for (const child of span.children ?? []) pending.push(child);
      }
      if (performance.now() >= deadline) break;
    }
    if (pending.length) {
      timer = setTimeout(collectBatch, 0);
    } else {
      onComplete(matches);
    }
  };

  collectBatch();
  return () => clearTimeout(timer);
}
