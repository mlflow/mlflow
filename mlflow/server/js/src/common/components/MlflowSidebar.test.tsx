import { describe, jest, test, expect } from '@jest/globals';
import { act, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MlflowSidebar } from './MlflowSidebar';
import { MemoryRouter, Outlet, Route, Routes, useNavigate } from '../utils/RoutingUtils';
import type { NavigateFunction } from '../utils/RoutingUtils';
import { QueryClient, QueryClientProvider } from '../utils/reactQueryHooks';
import { renderWithDesignSystem } from '../utils/TestUtils.react18';

jest.mock('../../account/hooks', () => ({
  useCurrentUserIsAdmin: jest.fn(() => false),
  useCurrentUserQuery: jest.fn(() => ({ data: undefined, isError: true, isLoading: false })),
  useIsBasicAuth: jest.fn(() => false),
}));

jest.mock('./MlflowSidebarExperimentItems', () => ({
  MlflowSidebarExperimentItems: ({ experimentId }: { experimentId?: string }) => (
    <li>{`Experiment items for ${experimentId}`}</li>
  ),
}));

const createSidebarClient = (features: { tracking_mcp?: boolean } = {}) => {
  const client = new QueryClient();
  client.setQueryData(['serverInfo'], { features_enabled: { gateway: false, ...features } });
  return client;
};

const renderSidebarAt = (path: string, features: { tracking_mcp?: boolean } = {}, showSidebar = true) =>
  renderWithDesignSystem(
    <QueryClientProvider client={createSidebarClient(features)}>
      <MemoryRouter initialEntries={[path]}>
        <MlflowSidebar showSidebar={showSidebar} setShowSidebar={() => {}} />
      </MemoryRouter>
    </QueryClientProvider>,
  );

const renderSidebarAfterVisitingExperiment = (previousPath: string) => {
  let navigate: NavigateFunction | undefined;
  const NavigateCapture = () => {
    navigate = useNavigate();
    return null;
  };
  const Layout = () => (
    <>
      <MlflowSidebar showSidebar setShowSidebar={() => {}} />
      <NavigateCapture />
      <Outlet />
    </>
  );

  renderWithDesignSystem(
    <QueryClientProvider client={createSidebarClient()}>
      <MemoryRouter initialEntries={[previousPath, '/experiments/123/traces']} initialIndex={1}>
        <Routes>
          <Route element={<Layout />}>
            <Route path="/experiments/:experimentId/*" element={null} />
            <Route path="*" element={null} />
          </Route>
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );

  return { goBack: () => act(() => navigate?.(-1)) };
};

describe('MlflowSidebar', () => {
  test.each([{}, { tracking_mcp: false }])('hides MCP setup unless the server advertises it', (features) => {
    renderSidebarAt('/experiments', features);
    expect(screen.queryByRole('button', { name: 'Connect via MCP' })).not.toBeInTheDocument();
  });

  test.each([
    { path: '/experiments', expanded: true },
    { path: '/settings/general', expanded: false },
  ])('opens and dismisses MCP setup on $path (expanded: $expanded)', async ({ path, expanded }) => {
    renderSidebarAt(path, { tracking_mcp: true }, expanded);
    const setup = screen.getByRole('button', { name: 'Connect via MCP' });
    if (expanded) {
      const docs = screen.getByRole('link', { name: 'Docs' });
      expect(setup.compareDocumentPosition(docs) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    }

    await userEvent.click(setup);
    expect(await screen.findByRole('dialog', { name: 'Connect via MCP' })).toBeVisible();
    await userEvent.keyboard('{Escape}');
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });

  test('collapses the AI Registry section to a single link outside the registry pages', () => {
    renderSidebarAt('/experiments');

    expect(screen.getByRole('link', { name: 'AI Registry' })).toBeInTheDocument();
    expect(screen.queryByRole('link', { name: 'Prompts' })).not.toBeInTheDocument();
    expect(screen.queryByRole('link', { name: /MCP/ })).not.toBeInTheDocument();
    expect(screen.queryByRole('link', { name: /Skills/ })).not.toBeInTheDocument();
  });

  test.each(['/prompts', '/mcp-registry', '/skills'])('expands the AI Registry section on %s', (path) => {
    renderSidebarAt(path);

    expect(screen.getByRole('link', { name: 'Prompts' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /MCP/ })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Skills/ })).toBeInTheDocument();
  });

  test.each(['/experiments', '/prompts', '/mcp-registry/com.example%2Fweather', '/skills'])(
    'shows the top-level menu after navigating back from an experiment to %s',
    (previousPath) => {
      const { goBack } = renderSidebarAfterVisitingExperiment(previousPath);

      expect(screen.getByText('Experiment items for 123')).toBeInTheDocument();
      expect(screen.queryByText('Home')).not.toBeInTheDocument();

      goBack();

      expect(screen.queryByText('Experiment items for 123')).not.toBeInTheDocument();
      expect(screen.getByText('Home')).toBeInTheDocument();
    },
  );
});
