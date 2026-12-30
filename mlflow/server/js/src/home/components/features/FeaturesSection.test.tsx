import { afterEach, describe, expect, it, jest } from '@jest/globals';
import userEvent from '@testing-library/user-event';
import { renderWithDesignSystem, screen, within } from '../../../common/utils/TestUtils.react18';
import { QueryClient, QueryClientProvider } from '../../../common/utils/reactQueryHooks';
import { MemoryRouter } from '../../../common/utils/RoutingUtils';
import { copyToClipboard } from '../../../common/utils/copyToClipboard';
import { setActiveWorkspace } from '../../../workspaces/utils/WorkspaceUtils';
import { FeaturesSection } from './FeaturesSection';

jest.mock('./LaunchDemoCard', () => ({ LaunchDemoCard: () => null }));
jest.mock('../../../common/utils/copyToClipboard');

function renderFeatures(features: { tracking_mcp?: boolean }, basicAuth = false) {
  const client = new QueryClient({ defaultOptions: { queries: { staleTime: Infinity } } });
  client.setQueryData(['serverInfo'], { features_enabled: features });
  client.setQueryData(['account_current_user'], { is_basic_auth: basicAuth });
  return renderWithDesignSystem(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <FeaturesSection />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe('tracking MCP discovery', () => {
  afterEach(() => {
    document.querySelector('base')?.remove();
    setActiveWorkspace(null);
    jest.clearAllMocks();
  });

  it.each([{}, { tracking_mcp: false }])('does not advertise a missing or disabled endpoint', (features) => {
    renderFeatures(features);
    expect(screen.queryByText('Connect via MCP')).not.toBeInTheDocument();
  });

  it('includes Basic authorization alongside optional workspace headers without copying credentials', async () => {
    setActiveWorkspace('team-a');
    jest.mocked(copyToClipboard).mockResolvedValue(true);
    renderFeatures({ tracking_mcp: true }, true);
    await userEvent.click(screen.getByRole('link', { name: /Connect via MCP/ }));
    const drawer = within(screen.getByRole('dialog', { name: 'Connect via MCP' }));
    for (const name of ['Codex', 'Claude Code', 'MCP JSON']) {
      await userEvent.click(drawer.getByRole('button', { name }));
      const buttons = drawer.getAllByRole('button', { name: /^Copy / });
      expect(buttons).toHaveLength(2);
      for (const [index, button] of buttons.entries()) {
        await userEvent.click(button);
        const [text] = jest.mocked(copyToClipboard).mock.lastCall!;
        if (name === 'Codex') {
          expect(text).toContain('env_http_headers = { Authorization = "MLFLOW_MCP_AUTHORIZATION" }');
        } else if (name === 'Claude Code') {
          expect(text).toContain(`--header 'Authorization: \${MLFLOW_MCP_AUTHORIZATION}'`);
        } else {
          expect(JSON.parse(text).mlflow.headers.Authorization).toBe('Basic <base64(username:password)>');
        }
        expect(text.includes('X-MLFLOW-WORKSPACE')).toBe(index === 1);
      }
    }
  });

  it.each([null, 'team-a'])('offers complete setup alternatives for active workspace %s', async (workspace) => {
    const base = document.createElement('base');
    base.href = 'https://mlflow.example.org/testing/';
    document.head.appendChild(base);
    setActiveWorkspace(workspace);
    jest.mocked(copyToClipboard).mockResolvedValue(true);
    renderFeatures({ tracking_mcp: true });

    await userEvent.click(screen.getByRole('link', { name: /Connect via MCP/ }));
    const drawer = within(screen.getByRole('dialog', { name: 'Connect via MCP' }));
    const url = 'https://mlflow.example.org/testing/mcp';
    await userEvent.click(drawer.getByRole('button', { name: 'Claude Code' }));
    const commands = drawer.getAllByRole('button', { name: 'Copy command' });
    expect(commands).toHaveLength(workspace ? 2 : 1);
    await userEvent.click(commands[0]);
    expect(copyToClipboard).toHaveBeenLastCalledWith(`claude mcp add --transport http mlflow ${url}`);
    if (workspace) {
      await userEvent.click(commands[1]);
      expect(copyToClipboard).toHaveBeenLastCalledWith(
        `claude mcp add --transport http mlflow ${url} --header 'X-MLFLOW-WORKSPACE: ${workspace}'`,
      );
    }

    await userEvent.click(drawer.getByRole('button', { name: 'Codex' }));
    await userEvent.click(drawer.getByRole('button', { name: 'Copy command' }));
    expect(copyToClipboard).toHaveBeenLastCalledWith(`codex mcp add mlflow --url ${url}`);
    if (workspace) {
      await userEvent.click(drawer.getByRole('button', { name: 'Copy configuration' }));
      expect(copyToClipboard).toHaveBeenLastCalledWith(
        `[mcp_servers.mlflow]\nurl = "${url}"\nhttp_headers = { "X-MLFLOW-WORKSPACE" = "${workspace}" }`,
      );
    } else {
      expect(drawer.queryByRole('button', { name: 'Copy configuration' })).not.toBeInTheDocument();
    }

    await userEvent.click(drawer.getByRole('button', { name: 'MCP JSON' }));
    const configs = drawer.getAllByRole('button', { name: 'Copy configuration' });
    expect(configs).toHaveLength(workspace ? 2 : 1);
    for (const [index, button] of configs.entries()) {
      await userEvent.click(button);
      const [snippet] = jest.mocked(copyToClipboard).mock.lastCall!;
      expect(JSON.parse(snippet)).toEqual({
        mlflow: { type: 'http', url, ...(index === 1 && { headers: { 'X-MLFLOW-WORKSPACE': workspace } }) },
      });
    }
  });
});
