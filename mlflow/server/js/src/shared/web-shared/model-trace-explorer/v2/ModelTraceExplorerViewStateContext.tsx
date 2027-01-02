import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';

import type {
  ModelTrace,
  ModelTraceComparisonRole,
  ModelTraceExplorerTab,
  ModelTraceExplorerView,
  ModelTraceSpanNode,
  SearchMatch,
} from './ModelTrace.types';
import {
  buildModelTraceComparisonForest,
  getDefaultActiveTab,
  getMatchesFromSpan,
  getSpanExceptionCount,
  hasSpanContent,
  parseModelTraceToTreeWithMultipleRoots,
} from './ModelTraceExplorer.utils';
import { getTimelineTreeNodesMap } from './timeline-tree/TimelineTree.utils';
import { useModelTraceExplorerPreferences } from './ModelTraceExplorerPreferencesContext';

type PaneSizeRatios = {
  detailsSidebar: number;
  detailsPane: number;
  graphPane: number;
};

const EMPTY_COMPARISON_NODE_MAP: Record<string, ModelTraceSpanNode> = {};
const EMPTY_COMPARISON_NODE_ROLE_MAP: Record<string, ModelTraceComparisonRole> = {};

/** One explicit request to reopen a span, optionally on an evidence excerpt. */
export interface SelectedSpanRequest {
  highlights?: string[];
}

// Default ratios of pane sizes in the model trace explorer.
const getDefaultPaneSizeRatios = (): PaneSizeRatios => ({
  // Details sidebar
  detailsSidebar: 0.7,
  // Details pane (based on the window width)
  detailsPane: window.innerWidth <= 768 ? 0.33 : 0.25,
  // Graph view pane — balanced with details pane
  graphPane: 0.5,
});

export type ModelTraceExplorerViewState = {
  rootNode: ModelTraceSpanNode | null;
  nodeMap: Record<string, ModelTraceSpanNode>;
  activeView: ModelTraceExplorerView;
  setActiveView: (view: ModelTraceExplorerView) => void;
  selectedNode: ModelTraceSpanNode | undefined;
  setSelectedNode: (node: ModelTraceSpanNode | undefined) => void;
  spanEvidenceMatch?: { searchFilter: string; match: SearchMatch };
  spanEvidenceSelection?: { request: SelectedSpanRequest; span: ModelTraceSpanNode };
  setSelectedNodeAndTab: (node: ModelTraceSpanNode, tab: ModelTraceExplorerTab) => void;
  activeTab: ModelTraceExplorerTab;
  setActiveTab: (tab: ModelTraceExplorerTab) => void;
  showGraph: boolean;
  setShowGraph: (show: boolean) => void;
  showTimelineTreeGantt: boolean;
  setShowTimelineTreeGantt: (show: boolean) => void;
  assessmentsPaneExpanded: boolean;
  setAssessmentsPaneExpanded: (expanded: boolean) => void;
  isTraceInitialLoading?: boolean;
  assessmentsPaneEnabled: boolean;
  updatePaneSizeRatios: (sizes: Partial<PaneSizeRatios>) => void;
  getPaneSizeRatios: () => PaneSizeRatios;
  readOnly?: boolean;
  hideAssessments: boolean;
  // NB: There can be multiple top-level spans in the trace when it is in-progress. They are not
  // root spans, but used as a tentative roots until the trace is complete.
  topLevelNodes: ModelTraceSpanNode[];
  subscribeToHighlightEvent: (assessmentId: string, callback: () => void) => () => void;
  highlightAssessment: (assessmentId: string) => void;
  refreshTrace?: () => Promise<void>;
  isRefreshingTrace?: boolean;
  comparisonRole?: ModelTraceComparisonRole;
  comparisonNodeMap: Record<string, ModelTraceSpanNode>;
  comparisonNodeRoleMap: Record<string, ModelTraceComparisonRole>;
  selectedComparisonNode?: ModelTraceSpanNode;
  selectedNodeComparisonRole?: ModelTraceComparisonRole;
  selectedSpanIdOnRenderDisplayId?: string;
};

const DEFAULT_VIEW_STATE: ModelTraceExplorerViewState = {
  rootNode: null,
  nodeMap: {},
  activeView: 'detail',
  setActiveView: () => {},
  selectedNode: undefined,
  setSelectedNode: () => {},
  setSelectedNodeAndTab: () => {},
  activeTab: 'content',
  setActiveTab: () => {},
  showGraph: false,
  setShowGraph: () => {},
  showTimelineTreeGantt: false,
  setShowTimelineTreeGantt: () => {},
  assessmentsPaneExpanded: false,
  setAssessmentsPaneExpanded: () => {},
  isTraceInitialLoading: false,
  assessmentsPaneEnabled: true,
  updatePaneSizeRatios: () => {},
  getPaneSizeRatios: () => getDefaultPaneSizeRatios(),
  readOnly: false,
  hideAssessments: false,
  topLevelNodes: [],
  subscribeToHighlightEvent: () => () => {},
  highlightAssessment: () => {},
  refreshTrace: undefined,
  isRefreshingTrace: false,
  comparisonRole: undefined,
  comparisonNodeMap: {},
  comparisonNodeRoleMap: {},
  selectedComparisonNode: undefined,
  selectedNodeComparisonRole: undefined,
  selectedSpanIdOnRenderDisplayId: undefined,
};

export const ModelTraceExplorerViewStateContext = createContext(DEFAULT_VIEW_STATE);

// Row actions ignore selection and tabs; comparison refreshes still update the row pairing maps.
export type ModelTraceExplorerSpanRowState = Pick<
  ModelTraceExplorerViewState,
  'setActiveTab' | 'setAssessmentsPaneExpanded' | 'comparisonNodeMap' | 'comparisonNodeRoleMap'
>;
export const ModelTraceExplorerSpanRowStateContext = createContext<ModelTraceExplorerSpanRowState>(DEFAULT_VIEW_STATE);
export const useModelTraceExplorerSpanRowState = () => useContext(ModelTraceExplorerSpanRowStateContext);

// Comparison consumers still receive refreshed pairing and selection data in this slice.
export type ModelTraceExplorerViewControls = Omit<
  ModelTraceExplorerViewState,
  'rootNode' | 'nodeMap' | 'topLevelNodes' | 'selectedNode' | 'spanEvidenceMatch' | 'spanEvidenceSelection'
>;
export const ModelTraceExplorerViewControlsContext = createContext<ModelTraceExplorerViewControls>(DEFAULT_VIEW_STATE);
export const useModelTraceExplorerViewControls = () => useContext(ModelTraceExplorerViewControlsContext);

export const useModelTraceExplorerViewState = (): ModelTraceExplorerViewState => {
  return useContext(ModelTraceExplorerViewStateContext);
};

export const ModelTraceExplorerViewStateProvider = ({
  modelTrace,
  selectedSpanIdOnRender,
  selectedSpanRequestOnRender,
  // assessments pane is disabled if
  // the trace doesn't exist in the backend
  // (i.e. if the traceinfo fetch fails)
  assessmentsPaneEnabled,
  initialAssessmentsPaneCollapsed,
  isTraceInitialLoading = false,
  isSpanContentLoading,
  children,
  readOnly = false,
  hideAssessments = false,
  // Seeds the initial tree-vs-timeline toggle; the AI Gateway opts into timeline (true).
  // All other callers omit this prop and keep the default tree view (false).
  initialShowTimelineTreeGantt = false,
  refreshTrace,
  isRefreshingTrace = false,
  comparisonModelTrace,
  comparisonRole,
}: {
  modelTrace: ModelTrace;
  selectedSpanIdOnRender?: string;
  selectedSpanRequestOnRender?: SelectedSpanRequest;
  children: React.ReactNode;
  assessmentsPaneEnabled: boolean;
  initialAssessmentsPaneCollapsed?: boolean | 'force-open';
  isTraceInitialLoading?: boolean;
  isSpanContentLoading?: (spanId: string) => boolean;
  readOnly?: boolean;
  hideAssessments?: boolean;
  initialShowTimelineTreeGantt?: boolean;
  refreshTrace?: () => Promise<void>;
  isRefreshingTrace?: boolean;
  comparisonModelTrace?: ModelTrace;
  comparisonRole?: ModelTraceComparisonRole;
}): JSX.Element => {
  const modelTopLevelNodes = useMemo(() => parseModelTraceToTreeWithMultipleRoots(modelTrace), [modelTrace]);
  const comparisonTopLevelNodes = useMemo(
    () => (comparisonModelTrace ? parseModelTraceToTreeWithMultipleRoots(comparisonModelTrace) : []),
    [comparisonModelTrace],
  );
  // A comparison merges the baseline and candidate span trees into one tree of paired spans.
  const comparisonForest = useMemo(() => {
    if (!comparisonRole || !comparisonModelTrace) {
      return undefined;
    }
    const baselineNodes = comparisonRole === 'baseline' ? modelTopLevelNodes : comparisonTopLevelNodes;
    const candidateNodes = comparisonRole === 'candidate' ? modelTopLevelNodes : comparisonTopLevelNodes;
    return buildModelTraceComparisonForest(baselineNodes, candidateNodes);
  }, [comparisonModelTrace, comparisonRole, comparisonTopLevelNodes, modelTopLevelNodes]);
  const topLevelNodes = comparisonForest?.topLevelNodes ?? modelTopLevelNodes;
  const rootNode = topLevelNodes.length === 1 ? topLevelNodes[0] : null;
  const comparisonNodeMap = comparisonForest?.comparisonNodeMap ?? EMPTY_COMPARISON_NODE_MAP;
  const comparisonNodeRoleMap = comparisonForest?.comparisonNodeRoleMap ?? EMPTY_COMPARISON_NODE_ROLE_MAP;

  const nodeMap = useMemo(() => getTimelineTreeNodesMap(topLevelNodes), [topLevelNodes]);
  const selectedSpanOnRender =
    (selectedSpanIdOnRender && Object.hasOwn(nodeMap, selectedSpanIdOnRender)
      ? nodeMap[selectedSpanIdOnRender]
      : undefined) ??
    (comparisonForest && selectedSpanIdOnRender
      ? (comparisonForest.sourceNodeToDisplayNodeMap[`baseline:${selectedSpanIdOnRender}`] ??
        comparisonForest.sourceNodeToDisplayNodeMap[`candidate:${selectedSpanIdOnRender}`])
      : undefined);
  const defaultSelectedNode = selectedSpanOnRender ?? rootNode ?? undefined;
  const selectedSpanIdOnRenderDisplayId = selectedSpanOnRender ? String(selectedSpanOnRender.key) : undefined;
  const hasAssessments = (defaultSelectedNode?.assessments?.length ?? 0) > 0;

  const {
    assessmentsPaneExpanded: preferredAssessmentsPaneExpanded,
    setAssessmentsPaneExpanded: persistAssessmentsPaneExpanded,
  } = useModelTraceExplorerPreferences();

  // Stores the pane size rations. Uses mutable ref instead of useState to avoid unnecessary rerenders,
  // as the pane size ratios are used only during the initial render.
  const paneSizeRatiosRef = useRef<PaneSizeRatios>(getDefaultPaneSizeRatios());

  // The getter function to get the current pane size ratios
  const getPaneSizeRatios = useCallback(() => paneSizeRatiosRef.current, []);

  const updatePaneSizeRatios = useCallback((sizes: Partial<PaneSizeRatios>) => {
    paneSizeRatiosRef.current = {
      ...paneSizeRatiosRef.current,
      ...sizes,
    };
  }, []);

  const [activeView, setActiveView] = useState<ModelTraceExplorerView>('detail');

  const [selectedNode, setSelectedNode] = useState<ModelTraceSpanNode | undefined>(defaultSelectedNode);
  const selectedComparisonNode = selectedNode ? comparisonNodeMap[String(selectedNode.key)] : undefined;
  const selectedNodeComparisonRole = selectedNode ? comparisonNodeRoleMap[String(selectedNode.key)] : undefined;
  const spanEvidenceSelection = useMemo(
    () =>
      selectedSpanRequestOnRender && selectedSpanOnRender && selectedNode?.key === selectedSpanOnRender.key
        ? { request: selectedSpanRequestOnRender, span: selectedSpanOnRender }
        : undefined,
    [selectedSpanRequestOnRender, selectedSpanOnRender, selectedNode?.key],
  );
  const spanEvidenceMatch = useMemo(() => {
    if (!selectedNode || selectedNode.key !== selectedSpanOnRender?.key) return undefined;
    for (const excerpt of selectedSpanRequestOnRender?.highlights ?? []) {
      const searchFilter = excerpt.trim().toLowerCase();
      if (!searchFilter) continue;
      // Match the serialized span and keep the raw text for the drawer highlight.
      const escapedSearchFilter = JSON.stringify(searchFilter).slice(1, -1);
      const match = getMatchesFromSpan(selectedNode, escapedSearchFilter).find(
        ({ section, isKeyMatch }) =>
          (section === 'inputs' || section === 'outputs' || section === 'attributes' || section === 'events') &&
          !isKeyMatch,
      );
      if (match) return { searchFilter, match };
    }
    return undefined;
  }, [selectedNode, selectedSpanOnRender?.key, selectedSpanRequestOnRender]);
  const evidenceSection = spanEvidenceMatch?.match.section;
  const evidenceTab =
    evidenceSection === 'events' || evidenceSection === 'attributes'
      ? evidenceSection
      : spanEvidenceMatch
        ? 'content'
        : undefined;
  const defaultActiveTab = getDefaultActiveTab(selectedNode);
  const [activeTab, setActiveTab] = useState<ModelTraceExplorerTab>(evidenceTab ?? defaultActiveTab);
  const previousSelectionRef = useRef({ node: selectedNode, evidenceTab, request: selectedSpanRequestOnRender });
  const selectedSpanContentLoading = isSpanContentLoading?.(String(selectedNode?.key ?? ''));
  const pendingDefaultTabRef = useRef(selectedSpanContentLoading);
  const explicitTabNodeRef = useRef<ModelTraceSpanNode>();
  const setSelectedNodeAndTab = useCallback((node: ModelTraceSpanNode, tab: ModelTraceExplorerTab) => {
    explicitTabNodeRef.current = previousSelectionRef.current.node === node ? undefined : node;
    setSelectedNode(node);
    setActiveTab(tab);
  }, []);
  const [showGraph, setShowGraph] = useState(false);
  const [showTimelineTreeGantt, setShowTimelineTreeGantt] = useState(initialShowTimelineTreeGantt);
  const adoptedSpanIdRef = useRef(selectedSpanOnRender ? selectedSpanIdOnRender : undefined);
  const appliedSpanRequestRef = useRef(selectedSpanOnRender ? selectedSpanRequestOnRender : undefined);

  useEffect(() => {
    // Spend the deep link after landing so later refreshes preserve the user's selection.
    const isNewSpanRequest = appliedSpanRequestRef.current !== selectedSpanRequestOnRender;
    if (selectedSpanOnRender && (adoptedSpanIdRef.current !== selectedSpanIdOnRender || isNewSpanRequest)) {
      appliedSpanRequestRef.current = selectedSpanRequestOnRender;
      if (selectedNode?.key !== selectedSpanOnRender.key) {
        setSelectedNode(selectedSpanOnRender);
        return;
      }
      adoptedSpanIdRef.current = selectedSpanIdOnRender;
    }
    if (!selectedNode) {
      if (rootNode) setSelectedNode(rootNode);
      return;
    }
    setSelectedNode(nodeMap[String(selectedNode.key)] ?? rootNode ?? topLevelNodes[0]);
  }, [
    nodeMap,
    rootNode,
    selectedNode,
    selectedSpanIdOnRender,
    selectedSpanOnRender,
    selectedSpanRequestOnRender,
    topLevelNodes,
  ]);
  const [assessmentsPaneExpanded, setAssessmentsPaneExpandedInternal] = useState(() => {
    if (preferredAssessmentsPaneExpanded !== undefined) {
      return preferredAssessmentsPaneExpanded;
    }
    return (
      (initialAssessmentsPaneCollapsed === false && hasAssessments) || initialAssessmentsPaneCollapsed === 'force-open'
    );
  });

  const setAssessmentsPaneExpanded = useCallback(
    (expanded: boolean) => {
      setAssessmentsPaneExpandedInternal(expanded);
      persistAssessmentsPaneExpanded(expanded);
    },
    [persistAssessmentsPaneExpanded],
  );

  const pendingHighlightRef = useRef<string | null>(null);
  const highlightListenersRef = useRef<Map<string, Set<() => void>>>(new Map());

  const subscribeToHighlightEvent = useCallback((assessmentId: string, callback: () => void) => {
    let listeners = highlightListenersRef.current.get(assessmentId);
    if (!listeners) {
      listeners = new Set();
      highlightListenersRef.current.set(assessmentId, listeners);
    }
    listeners.add(callback);

    if (pendingHighlightRef.current === assessmentId) {
      callback();
      pendingHighlightRef.current = null;
    }

    return () => {
      listeners.delete(callback);
    };
  }, []);

  const highlightAssessment = useCallback((assessmentId: string) => {
    const listeners = highlightListenersRef.current.get(assessmentId);
    if (listeners && listeners.size > 0) {
      listeners.forEach((cb) => cb());
    } else {
      pendingHighlightRef.current = assessmentId;
    }
  }, []);

  useEffect(() => {
    if (selectedSpanContentLoading) {
      pendingDefaultTabRef.current = true;
      return;
    }
    const selectInitialTab = pendingDefaultTabRef.current;
    if (selectInitialTab && selectedNode && nodeMap[String(selectedNode.key)] !== selectedNode) return;
    pendingDefaultTabRef.current = false;
    const previous = previousSelectionRef.current;
    previousSelectionRef.current = { node: selectedNode, evidenceTab, request: selectedSpanRequestOnRender };
    const explicitTabNode = explicitTabNodeRef.current;
    explicitTabNodeRef.current = undefined;
    const defaultTab = getDefaultActiveTab(selectedNode);
    const hasLinks = (selectedNode?.links?.length ?? 0) > 0;
    const sameSpan =
      !selectInitialTab &&
      selectedNode &&
      selectedNode.key === previous.node?.key &&
      selectedNode.traceId === previous.node.traceId;
    const explicitTab = selectedNode !== undefined && selectedNode === explicitTabNode;
    if (
      evidenceTab &&
      !explicitTab &&
      (!sameSpan || evidenceTab !== previous.evidenceTab || selectedSpanRequestOnRender !== previous.request)
    ) {
      setActiveTab(evidenceTab);
      return;
    }

    setActiveTab((tab) => {
      if (tab === 'links' && hasLinks) return tab;
      if (!sameSpan && !explicitTab) return defaultTab;

      const spans = [selectedNode, selectedComparisonNode];
      if (tab === 'content' && spans.some(hasSpanContent)) return tab;
      if (
        tab === 'events' &&
        spans.some((span) => span && ((span.events?.length ?? 0) > 0 || getSpanExceptionCount(span)))
      ) {
        return tab;
      }
      return tab === 'attributes' ? tab : defaultTab;
    });
  }, [
    selectedNode,
    selectedComparisonNode,
    evidenceTab,
    selectedSpanRequestOnRender,
    selectedSpanContentLoading,
    nodeMap,
  ]);

  const viewControls = useMemo(
    () => ({
      activeView,
      setActiveView,
      activeTab,
      setActiveTab,
      setSelectedNode,
      setSelectedNodeAndTab,
      showGraph,
      setShowGraph,
      showTimelineTreeGantt,
      setShowTimelineTreeGantt,
      assessmentsPaneExpanded: !readOnly && assessmentsPaneExpanded,
      setAssessmentsPaneExpanded,
      assessmentsPaneEnabled,
      isTraceInitialLoading,
      updatePaneSizeRatios,
      getPaneSizeRatios,
      readOnly,
      hideAssessments,
      subscribeToHighlightEvent,
      highlightAssessment,
      refreshTrace,
      isRefreshingTrace,
      comparisonRole,
      comparisonNodeMap,
      comparisonNodeRoleMap,
      selectedComparisonNode,
      selectedNodeComparisonRole,
      selectedSpanIdOnRenderDisplayId,
    }),
    [
      activeView,
      setActiveView,
      activeTab,
      setSelectedNodeAndTab,
      showGraph,
      showTimelineTreeGantt,
      setShowTimelineTreeGantt,
      assessmentsPaneExpanded,
      setAssessmentsPaneExpanded,
      assessmentsPaneEnabled,
      isTraceInitialLoading,
      updatePaneSizeRatios,
      getPaneSizeRatios,
      readOnly,
      hideAssessments,
      refreshTrace,
      isRefreshingTrace,
      comparisonRole,
      comparisonNodeMap,
      comparisonNodeRoleMap,
      selectedComparisonNode,
      selectedNodeComparisonRole,
      selectedSpanIdOnRenderDisplayId,
      subscribeToHighlightEvent,
      highlightAssessment,
    ],
  );

  const value = useMemo(
    () => ({
      ...viewControls,
      rootNode,
      nodeMap,
      selectedNode,
      topLevelNodes,
      spanEvidenceMatch,
      spanEvidenceSelection,
    }),
    [viewControls, rootNode, nodeMap, selectedNode, topLevelNodes, spanEvidenceMatch, spanEvidenceSelection],
  );
  const spanRowState = useMemo(
    () => ({ setActiveTab, setAssessmentsPaneExpanded, comparisonNodeMap, comparisonNodeRoleMap }),
    [setActiveTab, setAssessmentsPaneExpanded, comparisonNodeMap, comparisonNodeRoleMap],
  );
  return (
    <ModelTraceExplorerViewStateContext.Provider value={value}>
      <ModelTraceExplorerViewControlsContext.Provider value={viewControls}>
        <ModelTraceExplorerSpanRowStateContext.Provider value={spanRowState}>
          {children}
        </ModelTraceExplorerSpanRowStateContext.Provider>
      </ModelTraceExplorerViewControlsContext.Provider>
    </ModelTraceExplorerViewStateContext.Provider>
  );
};
