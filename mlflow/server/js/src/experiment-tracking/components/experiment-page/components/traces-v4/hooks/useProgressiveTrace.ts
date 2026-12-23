import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { useQueryClient } from '@databricks/web-shared/query-client';
import {
  getModelTraceSpanId,
  type ModelTrace,
  type ModelTraceInfoV3,
  type ModelTraceSpan,
  type ModelTraceSpanV3,
} from '@databricks/web-shared/model-trace-explorer';
import { getTraceSpanContent } from '@databricks/web-shared/model-trace-explorer/api';
import { getDrawerTraceQueryKey } from './useGetTrace';

const SPAN_BATCH_SIZE = 32;

type Load = {
  outline: ModelTraceSpanV3[];
  spans: Map<string, ModelTraceSpan>;
  failed?: boolean;
};

export function useProgressiveTrace(
  traceId: string,
  info: ModelTraceInfoV3 | undefined,
  outline: ModelTraceSpanV3[] | undefined,
  linkedSpanId: string | undefined,
) {
  const queryClient = useQueryClient();
  const active = useRef<Load>();
  const [progress, setProgress] = useState<Load>();
  const focus = useRef(linkedSpanId);
  const infoRef = useRef(info);
  useLayoutEffect(() => {
    focus.current = linkedSpanId;
  }, [linkedSpanId, traceId]);
  useLayoutEffect(() => {
    infoRef.current = info;
  }, [info]);

  const prioritizeSpan = useCallback((spanId?: string) => {
    focus.current = spanId;
    const load = active.current;
    if (spanId && load?.spans.has(spanId)) {
      setProgress({ ...load, spans: new Map(load.spans) });
    }
  }, []);

  useEffect(() => {
    setProgress(undefined);
    if (!outline?.length || !infoRef.current) return;
    const triggerInfo = infoRef.current;
    const controller = new AbortController();
    const load: Load = { outline, spans: new Map() };
    active.current = load;
    const outlineIds = new Set(outline.map((span) => span.span_id));
    const pending = new Set(outlineIds);
    const root = outline.find((span) => !span.parent_span_id)?.span_id ?? outline[0].span_id;
    const getFocus = () => {
      const spanId = focus.current;
      return spanId && outlineIds.has(spanId) ? spanId : root;
    };
    const hydrate = async () => {
      while (pending.size) {
        const focused = getFocus();
        const spanIds: string[] = pending.has(focused) ? [focused] : [];
        if (!spanIds.length) {
          for (const id of pending) {
            spanIds.push(id);
            if (spanIds.length === SPAN_BATCH_SIZE) break;
          }
        }
        const spans = await getTraceSpanContent(triggerInfo.trace_id, spanIds, controller.signal);
        if (controller.signal.aborted) return;
        const requested = new Set(spanIds);
        for (const span of spans) {
          const id = getModelTraceSpanId(span);
          if (requested.delete(id)) {
            load.spans.set(id, span);
            pending.delete(id);
          }
        }
        // A span can disappear from the SQL store if the trace is archived during the load.
        if (requested.size) throw new Error('The requested span content is no longer available');
        if (pending.size && spanIds.includes(getFocus())) {
          setProgress({ ...load, spans: new Map(load.spans) });
        }
      }
      queryClient.setQueryData<ModelTrace>(getDrawerTraceQueryKey(traceId), {
        info: infoRef.current ?? triggerInfo,
        data: { spans: outline.map((span) => load.spans.get(span.span_id) ?? span) },
      });
    };
    void hydrate().catch(() => {
      if (!controller.signal.aborted) {
        load.failed = true;
        setProgress({ ...load });
      }
    });
    return () => {
      active.current = undefined;
      controller.abort();
    };
  }, [outline, queryClient, traceId]);

  const content = progress?.outline === outline ? progress?.spans : undefined;
  const spans = useMemo(
    () => (content ? outline?.map((span) => content.get(span.span_id) ?? span) : outline),
    [content, outline],
  );
  return {
    spans,
    hasSpanContent: (spanId: string) => content?.has(spanId) ?? false,
    prioritizeSpan,
    failed: progress?.outline === outline && progress?.failed === true,
  };
}
