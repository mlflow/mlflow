import type { Dispatch, RefObject, SetStateAction } from 'react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import type { ModelTraceSpanNode } from '../ModelTrace.types';
import {
  getSpanNodeParentIds,
  getTimelineTreeNodesMap,
  useTimelineTreeExpandedNodes,
  DEFAULT_EXPAND_DEPTH,
} from '../timeline-tree/TimelineTree.utils';
import type { WorkflowNode } from './GraphView.types';

export interface UseGraphTreeLinkedStateResult {
  selectedWorkflowNode: WorkflowNode | null;
  setSelectedWorkflowNode: Dispatch<SetStateAction<WorkflowNode | null>>;
  navigatorNode: WorkflowNode | null;
  currentSpanIndex: number;
  sortedSpans: ModelTraceSpanNode[];
  expandedKeys: Set<string | number>;
  setExpandedKeys: Dispatch<SetStateAction<Set<string | number>>>;
  treeContainerRef: RefObject<HTMLDivElement>;
  revealSpanInTree: (span: ModelTraceSpanNode) => void;
  focusSpanInTree: (span: ModelTraceSpanNode) => void;
  handleSelectWorkflowNode: (node: WorkflowNode | null) => void;
  handleNavigateSpan: (index: number) => void;
  selectedNode: ModelTraceSpanNode | undefined;
  setSelectedNode: (node: ModelTraceSpanNode | undefined) => void;
}

export interface UseGraphTreeLinkedStateOptions {
  workflowNodes?: WorkflowNode[];
  selectedNode: ModelTraceSpanNode | undefined;
  setSelectedNode: (node: ModelTraceSpanNode | undefined) => void;
  topLevelNodes: ModelTraceSpanNode[];
}

export const useGraphTreeLinkedState = ({
  workflowNodes,
  selectedNode,
  setSelectedNode,
  topLevelNodes,
}: UseGraphTreeLinkedStateOptions): UseGraphTreeLinkedStateResult => {
  // selectedWorkflowNode tracks which graph node is highlighted (set by both tree sync and graph click)
  const [selectedWorkflowNode, setSelectedWorkflowNode] = useState<WorkflowNode | null>(null);
  // navigatorNode tracks which node the span navigator displays (set only by explicit graph clicks)
  const [navigatorNode, setNavigatorNode] = useState<WorkflowNode | null>(null);
  const [currentSpanIndex, setCurrentSpanIndex] = useState(0);

  // Flag to prevent circular updates when graph selection triggers tree selection
  const isGraphSelectingRef = useRef(false);

  const { expandedKeys, setExpandedKeys } = useTimelineTreeExpandedNodes({
    rootNodes: topLevelNodes,
    initialExpandDepth: DEFAULT_EXPAND_DEPTH,
  });

  const treeContainerRef = useRef<HTMLDivElement>(null);

  const nodeMap = useMemo(() => getTimelineTreeNodesMap(topLevelNodes), [topLevelNodes]);

  const sortedSpans = useMemo(() => {
    if (!selectedWorkflowNode) {
      return [];
    }
    return [...selectedWorkflowNode.spans].sort((a, b) => a.start - b.start);
  }, [selectedWorkflowNode]);

  const revealFrame = useRef<number>();

  const revealSpanInTree = useCallback(
    (span: ModelTraceSpanNode) => {
      const parents = getSpanNodeParentIds(span, nodeMap);
      setExpandedKeys((prev) => new Set([...prev, ...parents]));

      cancelAnimationFrame(revealFrame.current ?? 0);
      revealFrame.current = requestAnimationFrame(() => {
        const rows = treeContainerRef.current?.querySelectorAll<HTMLElement>(
          '[data-testid^="timeline-tree-node-"], [data-testid^="timeline-tree-gantt-node-"]',
        );
        const row =
          rows &&
          Array.from(rows).find(
            ({ dataset }) =>
              dataset['testid'] === `timeline-tree-node-${span.key}` ||
              dataset['testid'] === `timeline-tree-gantt-node-${span.key}`,
          );
        row?.scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'nearest' });
      });
    },
    [nodeMap, setExpandedKeys],
  );

  const focusSpanInTree = useCallback(
    (span: ModelTraceSpanNode) => {
      setSelectedNode(span);
      revealSpanInTree(span);
    },
    [setSelectedNode, revealSpanInTree],
  );

  const handleSelectWorkflowNode = useCallback(
    (node: WorkflowNode | null) => {
      isGraphSelectingRef.current = true;
      setSelectedWorkflowNode(node);
      setNavigatorNode(node);
      if (node && node.spans.length > 0) {
        setCurrentSpanIndex(0);
        const sorted = [...node.spans].sort((a, b) => a.start - b.start);
        focusSpanInTree(sorted[0]);
      }
      // Reset flag after the current event loop to allow subsequent tree selections
      requestAnimationFrame(() => {
        isGraphSelectingRef.current = false;
      });
    },
    [focusSpanInTree],
  );

  const handleNavigateSpan = useCallback(
    (index: number) => {
      if (index < 0 || index >= sortedSpans.length) {
        return;
      }
      isGraphSelectingRef.current = true;
      setCurrentSpanIndex(index);
      focusSpanInTree(sortedSpans[index]);
      requestAnimationFrame(() => {
        isGraphSelectingRef.current = false;
      });
    },
    [sortedSpans, focusSpanInTree],
  );

  // Bidirectional linking: when a span is selected in the tree (not from graph click),
  // find and highlight the corresponding workflow node in the graph
  useEffect(() => {
    if (isGraphSelectingRef.current || !workflowNodes || workflowNodes.length === 0) {
      return;
    }

    if (!selectedNode) {
      setSelectedWorkflowNode(null);
      return;
    }

    const matchingNode = workflowNodes.find((wn) => wn.spans.some((s) => s.key === selectedNode.key)) ?? null;
    if (matchingNode && matchingNode.id !== selectedWorkflowNode?.id) {
      setSelectedWorkflowNode(matchingNode);
      const spanIndex = [...matchingNode.spans]
        .sort((a, b) => a.start - b.start)
        .findIndex((s) => s.key === selectedNode.key);
      setCurrentSpanIndex(Math.max(0, spanIndex));
    }
  }, [selectedNode, workflowNodes, selectedWorkflowNode?.id]);

  return {
    selectedWorkflowNode,
    setSelectedWorkflowNode,
    navigatorNode,
    currentSpanIndex,
    sortedSpans,
    expandedKeys,
    setExpandedKeys,
    treeContainerRef,
    revealSpanInTree,
    focusSpanInTree,
    handleSelectWorkflowNode,
    handleNavigateSpan,
    selectedNode,
    setSelectedNode,
  };
};
