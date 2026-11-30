import { describe, expect, it, jest } from '@jest/globals';
import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { DesignSystemProvider } from '@databricks/design-system';
import type { ComponentProps } from 'react';
import { IntlProvider } from 'react-intl';
import { MemoryRouter } from '../../../common/utils/RoutingUtils';
import { QueryClient, QueryClientProvider } from '../../../common/utils/reactQueryHooks';
import { createMockAgentPlugin } from '../../test-utils';
import { AgentPluginStatus } from '../../types';
import { AgentPluginListTable } from '../AgentPluginListTable';

const renderTable = (props: Partial<ComponentProps<typeof AgentPluginListTable>> = {}) =>
  render(
    <IntlProvider locale="en">
      <DesignSystemProvider>
        <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
          <MemoryRouter>
            <AgentPluginListTable
              agentPlugins={[]}
              hasNextPage={false}
              hasPreviousPage={false}
              onNextPage={jest.fn()}
              onPreviousPage={jest.fn()}
              {...props}
            />
          </MemoryRouter>
        </QueryClientProvider>
      </DesignSystemProvider>
    </IntlProvider>,
  );

describe('AgentPluginListTable', () => {
  it('renders parent metadata and preserves the latest SemVer string', () => {
    renderTable({
      agentPlugins: [
        createMockAgentPlugin({
          name: 'pr-workflow',
          organization: 'acme',
          description: 'Pull request tools',
          latest_version: '2.0.0-beta.1+build.7',
        }),
      ],
    });

    const row = screen.getByRole('row', { name: /pr-workflow/ });
    expect(within(row).getByRole('link', { name: 'pr-workflow' })).toHaveAttribute(
      'href',
      '/agent-plugins/@acme/pr-workflow',
    );
    expect(within(row).getByText('@acme')).toBeInTheDocument();
    expect(within(row).getByText('Pull request tools')).toBeInTheDocument();
    expect(within(row).getByText(/2\.0\.0-beta\.1\+build\.7/)).toBeInTheDocument();
    expect(within(row).getByText('Active')).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: 'Last modified' })).toBeInTheDocument();
  });

  it('distinguishes identical names across organizations and the default organization', () => {
    renderTable({
      agentPlugins: ['acme', 'platform', ''].map((organization) =>
        createMockAgentPlugin({ name: 'pr-workflow', organization }),
      ),
    });

    expect(screen.getAllByRole('link', { name: 'pr-workflow' }).map((link) => link.getAttribute('href'))).toEqual([
      '/agent-plugins/@acme/pr-workflow',
      '/agent-plugins/@platform/pr-workflow',
      '/agent-plugins/pr-workflow',
    ]);
  });

  it('shows the lifecycle status supplied by each parent entity', () => {
    renderTable({
      agentPlugins: [
        createMockAgentPlugin({ name: 'draft-plugin', status: AgentPluginStatus.DRAFT }),
        createMockAgentPlugin({ name: 'deprecated-plugin', status: AgentPluginStatus.DEPRECATED }),
      ],
    });

    expect(within(screen.getByRole('row', { name: /draft-plugin/ })).getByText('Draft')).toBeInTheDocument();
    expect(within(screen.getByRole('row', { name: /deprecated-plugin/ })).getByText('Deprecated')).toBeInTheDocument();
  });

  it('handles a parent with no resolvable version without offering Use', () => {
    renderTable({ agentPlugins: [createMockAgentPlugin({ latest_version: null, status: null })] });

    const row = screen.getByRole('row', { name: /pr-workflow/ });
    expect(within(row).getAllByText('—')).toHaveLength(2);
    expect(within(row).queryByRole('button', { name: 'Use' })).not.toBeInTheDocument();
  });

  it('offers to create an agent plugin when the catalog is empty', async () => {
    const onCreateAgentPlugin = jest.fn();
    renderTable({ onCreateAgentPlugin });

    await userEvent.click(screen.getByRole('button', { name: /create agent plugin/i }));

    expect(onCreateAgentPlugin).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole('button', { name: 'Create skill' })).not.toBeInTheDocument();
  });

  it('shows an agent-plugin search empty state rather than first-plugin creation', () => {
    renderTable({ isFiltered: true, onCreateAgentPlugin: jest.fn() });

    expect(screen.getByText(/no agent plugins found/i)).toBeInTheDocument();
    expect(screen.getByText('Try clearing your filters or searching for a different term.')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /create agent plugin/i })).not.toBeInTheDocument();
  });

  it('keeps Previous usable on an empty later page', async () => {
    const onPreviousPage = jest.fn();
    renderTable({ hasPreviousPage: true, onPreviousPage });

    await userEvent.click(screen.getByText('Previous'));

    expect(onPreviousPage).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole('button', { name: /create agent plugin/i })).not.toBeInTheDocument();
  });

  it('offers plugin pull instructions through Use, including for a read-only caller', async () => {
    renderTable({ agentPlugins: [createMockAgentPlugin({ allowed_actions: [] })] });

    await userEvent.click(screen.getByRole('button', { name: 'Use' }));

    expect(document.body.textContent).toContain('mlflow agent-plugins pull');
    expect(document.body.textContent).toContain('agent-plugins:/@acme/pr-workflow');
    expect(document.body.textContent).not.toContain('skills:/@acme/pr-workflow');
  });
});
