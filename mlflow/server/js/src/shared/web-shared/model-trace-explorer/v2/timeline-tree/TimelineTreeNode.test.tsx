import { describe, it, expect, jest } from '@jest/globals';
import { screen } from '@testing-library/react';
import { render } from '@databricks/web-shared/test-utils/render';
import userEvent from '@testing-library/user-event';
import { useState } from 'react';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';

import { TimelineTreeNode } from './TimelineTreeNode';
import type { ModelTraceSpanNode } from '../ModelTrace.types';
import { ModelTraceExplorerPreferencesProvider } from '../ModelTraceExplorerPreferencesContext';
import {
  ModelTraceExplorerSpanRowStateContext,
  useModelTraceExplorerViewState,
} from '../ModelTraceExplorerViewStateContext';
import { MOCK_TRACE } from '../../ModelTraceExplorer.test-utils';
import { parseModelTraceToTree } from '../ModelTraceExplorer.utils';
import { QueryClient, QueryClientProvider } from '../../../query-client/queryClient';
import { BrowserRouter } from '../../RoutingUtils';

const TEST_NODE = parseModelTraceToTree(MOCK_TRACE);
if (!TEST_NODE) {
  throw new Error('Expected MOCK_TRACE to contain one root span');
}

const ViewStateOverride = ({ children }: { children: React.ReactNode }) => {
  const viewState = useModelTraceExplorerViewState();
  const [activeTab, setActiveTab] = useState(viewState.activeTab);

  return (
    <ModelTraceExplorerSpanRowStateContext.Provider value={{ ...viewState, setActiveTab }}>
      {children}
      <span data-testid="active-tab">{activeTab}</span>
    </ModelTraceExplorerSpanRowStateContext.Provider>
  );
};

const TestWrapper = ({
  node = TEST_NODE,
  initialSelectedKey = node.key,
  onSelect,
}: {
  node?: ModelTraceSpanNode;
  initialSelectedKey?: string | number;
  onSelect?: (node: ModelTraceSpanNode) => void;
}) => {
  const [selectedKey, setSelectedKey] = useState<string | number>(initialSelectedKey);
  const [expandedKeys, setExpandedKeys] = useState<Set<string | number>>(new Set([]));
  const [queryClient] = useState(() => new QueryClient());

  const timelineTreeNode = (
    <TimelineTreeNode
      node={node}
      selectedKey={selectedKey}
      expandedKeys={expandedKeys}
      setExpandedKeys={setExpandedKeys}
      traceStartTime={0}
      traceEndTime={0}
      onSelect={(selectedNode) => {
        setSelectedKey(selectedNode.key);
        onSelect?.(selectedNode);
      }}
      linesToRender={[]}
    />
  );

  return (
    <BrowserRouter>
      <QueryClientProvider client={queryClient}>
        <IntlProvider locale="en">
          <DesignSystemProvider>
            <ModelTraceExplorerPreferencesProvider>
              <ViewStateOverride>{timelineTreeNode}</ViewStateOverride>
            </ModelTraceExplorerPreferencesProvider>
          </DesignSystemProvider>
        </IntlProvider>
      </QueryClientProvider>
    </BrowserRouter>
  );
};

describe('TimelineTreeNode', () => {
  it('should expand when the expand button is clicked', async () => {
    render(<TestWrapper />);

    // Timeline hierarchy rows and expand controls currently expose only test IDs.
    expect(screen.getByTestId(`timeline-tree-node-${TEST_NODE.key}`)).toBeInTheDocument();
    expect(screen.getAllByTestId(/timeline-tree-node/)).toHaveLength(1);

    const parentExpandButton = screen.getByTestId(`toggle-span-expanded-${TEST_NODE.key}`);
    await userEvent.click(parentExpandButton);
    expect(screen.getAllByTestId(/timeline-tree-node/)).toHaveLength(2);

    const childExpandButton = screen.getByTestId(`toggle-span-expanded-${TEST_NODE.children?.[0]?.key}`);
    await userEvent.click(childExpandButton);
    expect(screen.getAllByTestId(/timeline-tree-node/)).toHaveLength(3);

    await userEvent.click(parentExpandButton);
    expect(screen.getAllByTestId(/timeline-tree-node/)).toHaveLength(1);
  });

  it('shows a neutral link count indicator that opens the links tab', async () => {
    const onSelect = jest.fn();
    const nodeWithLinks: ModelTraceSpanNode = {
      ...TEST_NODE,
      links: [{ trace_id: 'tr-linked', span_id: 'linked-span' }],
    };
    render(<TestWrapper node={nodeWithLinks} initialSelectedKey="another-span" onSelect={onSelect} />);

    expect(screen.getByTestId('active-tab')).toHaveTextContent('content');
    expect(screen.getByTestId(`span-link-tag-${nodeWithLinks.key}`)).toHaveTextContent('1');

    await userEvent.click(screen.getByTestId(`span-link-tag-${nodeWithLinks.key}`));

    expect(screen.getByTestId('active-tab')).toHaveTextContent('links');
    expect(onSelect).toHaveBeenCalledWith(nodeWithLinks);
  });
});
