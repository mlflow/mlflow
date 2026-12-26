import { beforeEach, describe, expect, it, jest } from '@jest/globals';
import { QueryClient, QueryClientProvider } from '@databricks/web-shared/query-client';
import userEvent, { PointerEventsCheckLevel } from '@testing-library/user-event';
import React from 'react';
import { renderWithDesignSystem, screen, waitFor } from '../../common/utils/TestUtils.react18';
import { fetchEndpoint } from '../../common/utils/FetchUtils';
import { RolePermissionsSection } from './RolePermissionsSection';

jest.mock('../../common/utils/FetchUtils', () => ({
  ...jest.requireActual<typeof import('../../common/utils/FetchUtils')>('../../common/utils/FetchUtils'),
  fetchEndpoint: jest.fn(),
}));

jest.mock('../../experiment-tracking/hooks/useServerInfo', () => ({
  useWorkspacesEnabled: () => ({ workspacesEnabled: false, loading: false }),
}));

const mockedFetchEndpoint = jest.mocked(fetchEndpoint);
const mcpServersUrl = 'ajax-api/3.0/mlflow/mcp-servers?max_results=1000';

beforeEach(() => {
  mockedFetchEndpoint.mockReset();
  mockedFetchEndpoint.mockImplementation(async ({ relativeUrl }) => {
    if (relativeUrl === mcpServersUrl) {
      return { mcp_servers: [{ name: 'synthetic-mcp-server' }] };
    }
    return { experiments: [] };
  });
});

describe('RolePermissionsSection — specific MCP server permissions', () => {
  it.each([undefined, 'team-a'])('fetches and stages a server in workspace %s', async (workspace) => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false, cacheTime: 0 } } });
    const onChange = jest.fn();
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    const view = renderWithDesignSystem(
      <QueryClientProvider client={client}>
        <RolePermissionsSection value={[]} onChange={onChange} workspace={workspace} />
      </QueryClientProvider>,
    );

    await waitFor(() => expect(mockedFetchEndpoint).toHaveBeenCalledTimes(1));
    expect(mockedFetchEndpoint.mock.calls[0][0].relativeUrl).toContain('experiments/search');

    await user.click(document.getElementById('admin-role-permission-form-resource-type')!);
    await user.click(await screen.findByRole('option', { name: 'MCP server', exact: true }));
    await user.click(screen.getByRole('radio', { name: 'Specific mcp server' }));
    const addButton = screen.getByRole('button', { name: 'Add', exact: true });
    expect(addButton).toBeDisabled();
    await user.click(screen.getByRole('combobox', { name: /MCP server, no option selected/ }));
    await user.click(await screen.findByText('synthetic-mcp-server'));

    expect(mockedFetchEndpoint).toHaveBeenCalledWith({
      relativeUrl: mcpServersUrl,
      error: expect.any(Function),
      ...(workspace === undefined ? {} : { headerOptions: { 'X-MLFLOW-WORKSPACE': workspace } }),
    });
    expect(addButton).toBeEnabled();
    await user.click(addButton);
    expect(onChange).toHaveBeenCalledWith([
      { resourceType: 'mcp_server', resourcePattern: 'synthetic-mcp-server', permission: 'READ' },
    ]);

    view.unmount();
    client.clear();
  });
});
