import { isNil } from 'lodash';
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';

import type { ModelTrace, ModelTraceExplorerTab, ModelTraceSpanNode } from './ModelTrace.types';
import {
  getDefaultActiveTab,
  parseModelTraceToTreeWithMultipleRoots,
  searchTreeBySpanId,
} from './ModelTraceExplorer.utils';
import { getTimelineTreeNodesMap } from './timeline-tree/TimelineTree.utils';
import { useModelTraceExplorerPreferences } from './ModelTraceExplorerPreferencesContext';

const isTabAvailable = (node: ModelTraceSpanNode | undefined, tab: ModelTraceExplorerTab) => {
  if (tab === 'chat') return Boolean(node?.chatMessages);
  if (tab === 'content') return !isNil(node?.inputs) || !isNil(node?.outputs);
  return true;
};

type PaneSizeRatios = {
  summarySidebar: number;
  detailsSidebar: number;
  detailsPane: number;
  graphPane: number;
};

// Default ratios of pane sizes in the model trace explorer.
const getDefaultPaneSizeRatios = (): PaneSizeRatios => ({
  // Summary sidebar
  summarySidebar: 0.75,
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
  activeView: 'summary' | 'detail';
  setActiveView: (view: 'summary' | 'detail') => void;
  selectedNode: ModelTraceSpanNode | undefined;
  setSelectedNode: (node: ModelTraceSpanNode | undefined) => void;
  // Sets the selected node and active tab together, skipping the
  // default-tab-on-node-change reset so the explicit tab sticks.
  setSelectedNodeAndTab: (node: ModelTraceSpanNode | undefined, tab: ModelTraceExplorerTab) => void;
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
  // NB: There can be multiple top-level spans in the trace when it is in-progress. They are not
  // root spans, but used as a tentative roots until the trace is complete.
  topLevelNodes: ModelTraceSpanNode[];
  subscribeToHighlightEvent: (assessmentId: string, callback: () => void) => () => void;
  highlightAssessment: (assessmentId: string) => void;
};

export const ModelTraceExplorerViewStateContext = createContext<ModelTraceExplorerViewState>({
  rootNode: null,
  nodeMap: {},
  activeView: 'summary',
  setActiveView: () => {},
  selectedNode: undefined,
  setSelectedNode: () => {},
  setSelectedNodeAndTab: () => {},
  activeTab: 'content',
  setActiveTab: () => {},
  showGraph: true,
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
  topLevelNodes: [],
  subscribeToHighlightEvent: () => () => {},
  highlightAssessment: () => {},
});

export const useModelTraceExplorerViewState = () => {
  return useContext(ModelTraceExplorerViewStateContext);
};

export const ModelTraceExplorerViewStateProvider = ({
  modelTrace,
  initialActiveView,
  selectedSpanIdOnRender,
  // assessments pane is disabled if
  // the trace doesn't exist in the backend
  // (i.e. if the traceinfo fetch fails)
  assessmentsPaneEnabled,
  initialAssessmentsPaneCollapsed,
  isTraceInitialLoading = false,
  children,
  readOnly = false,
}: {
  modelTrace: ModelTrace;
  initialActiveView?: 'summary' | 'detail';
  selectedSpanIdOnRender?: string;
  children: React.ReactNode;
  assessmentsPaneEnabled: boolean;
  initialAssessmentsPaneCollapsed?: boolean | 'force-open';
  isTraceInitialLoading?: boolean;
  readOnly?: boolean;
}) => {
  const topLevelNodes = useMemo(() => parseModelTraceToTreeWithMultipleRoots(modelTrace), [modelTrace]);
  const rootNode = topLevelNodes.length === 1 ? topLevelNodes[0] : null;

  const nodeMap = useMemo(() => (rootNode ? getTimelineTreeNodesMap([rootNode]) : {}), [rootNode]);
  const selectedSpanOnRender = searchTreeBySpanId(rootNode, selectedSpanIdOnRender);
  const defaultSelectedNode = selectedSpanOnRender ?? rootNode ?? undefined;
  const hasAssessments = (defaultSelectedNode?.assessments?.length ?? 0) > 0;
  const hasInputsOrOutputs = !isNil(rootNode?.inputs) || !isNil(rootNode?.outputs);

  const preferences = useModelTraceExplorerPreferences();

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

  const [activeView, setActiveViewInternal] = useState<'summary' | 'detail'>(() => {
    if (preferences.activeView !== undefined) {
      return preferences.activeView;
    }
    // Default to detail view when rootNode is null
    if (!rootNode) {
      return 'detail';
    }
    return initialActiveView ?? (hasInputsOrOutputs ? 'summary' : 'detail');
  });

  const setActiveView = useCallback(
    (view: 'summary' | 'detail') => {
      setActiveViewInternal(view);
      preferences.setActiveView(view);
    },
    [preferences],
  );

  const [selectedNode, setSelectedNode] = useState<ModelTraceSpanNode | undefined>(defaultSelectedNode);
  const defaultActiveTab = getDefaultActiveTab(selectedNode);
  const [activeTab, setActiveTab] = useState<ModelTraceExplorerTab>(defaultActiveTab);

  // Tracks the node whose tab was explicitly selected (e.g. by search navigation).
  // Associating the bypass with a node prevents a stale bypass when React skips a
  // selectedNode update because that node is already selected.
  const explicitTabNodeRef = useRef<{ node: ModelTraceSpanNode | undefined } | null>(null);
  const previousSelectedNodeRef = useRef(selectedNode);

  const setSelectedNodeAndTab = useCallback((node: ModelTraceSpanNode | undefined, tab: ModelTraceExplorerTab) => {
    explicitTabNodeRef.current = { node };
    setSelectedNode(node);
    setActiveTab(isTabAvailable(node, tab) ? tab : getDefaultActiveTab(node));
  }, []);
  const [showGraph, setShowGraph] = useState(Boolean(rootNode));
  const [showTimelineTreeGantt, setShowTimelineTreeGantt] = useState(false);
  const [assessmentsPaneExpanded, setAssessmentsPaneExpandedInternal] = useState(() => {
    if (preferences.assessmentsPaneExpanded !== undefined) {
      return preferences.assessmentsPaneExpanded;
    }
    return (!initialAssessmentsPaneCollapsed && hasAssessments) || initialAssessmentsPaneCollapsed === 'force-open';
  });

  const setAssessmentsPaneExpanded = useCallback(
    (expanded: boolean) => {
      setAssessmentsPaneExpandedInternal(expanded);
      preferences.setAssessmentsPaneExpanded(expanded);
    },
    [preferences],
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
    const previous = previousSelectedNodeRef.current;
    previousSelectedNodeRef.current = selectedNode;
    const explicitTabNode = explicitTabNodeRef.current;
    explicitTabNodeRef.current = null;
    if (explicitTabNode?.node === selectedNode) return;

    const defaultTab = getDefaultActiveTab(selectedNode);
    if (selectedNode && previous?.key === selectedNode.key && previous.traceId === selectedNode.traceId) {
      setActiveTab((tab) => (isTabAvailable(selectedNode, tab) ? tab : defaultTab));
    } else {
      setActiveTab(defaultTab);
    }
  }, [selectedNode]);

  // Switch to detail view if currently on summary and rootNode becomes null
  useEffect(() => {
    if (!rootNode && activeView === 'summary') {
      setActiveView('detail');
    }
  }, [rootNode, activeView, setActiveView]);

  const value = useMemo(
    () => ({
      rootNode,
      nodeMap,
      activeView,
      setActiveView,
      activeTab,
      setActiveTab,
      selectedNode,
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
      topLevelNodes,
      subscribeToHighlightEvent,
      highlightAssessment,
    }),
    [
      activeView,
      setActiveView,
      nodeMap,
      activeTab,
      rootNode,
      selectedNode,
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
      topLevelNodes,
      subscribeToHighlightEvent,
      highlightAssessment,
    ],
  );

  return (
    <ModelTraceExplorerViewStateContext.Provider value={value}>{children}</ModelTraceExplorerViewStateContext.Provider>
  );
};
