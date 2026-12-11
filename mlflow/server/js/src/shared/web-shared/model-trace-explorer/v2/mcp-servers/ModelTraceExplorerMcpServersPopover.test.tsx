import { describe, expect, it } from '@jest/globals';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { render } from '@databricks/web-shared/test-utils/render';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';

import { BrowserRouter } from '../../RoutingUtils';
import { ModelTraceExplorerMcpServersPopover } from './ModelTraceExplorerMcpServersPopover';

const renderPopover = (serverNames: string[]) =>
  render(
    <BrowserRouter>
      <IntlProvider locale="en">
        <DesignSystemProvider>
          <ModelTraceExplorerMcpServersPopover serverNames={serverNames} />
        </DesignSystemProvider>
      </IntlProvider>
    </BrowserRouter>,
  );

const serverNamesOfLength = (length: number) =>
  Array.from({ length }, (_, index) => `com.example/server-${String(index).padStart(2, '0')}`);

describe('ModelTraceExplorerMcpServersPopover', () => {
  it.each([
    { count: 2, label: '2 linked MCP servers' },
    { count: 1, label: '1 linked MCP server' },
  ])('counts servers in the button label: $label', ({ count, label }) => {
    renderPopover(serverNamesOfLength(count));

    expect(screen.getByRole('button', { name: `${label} in trace metadata` })).toHaveTextContent(label);
  });

  it.each([
    { count: 53, footer: 'and 3 more MCP servers' },
    { count: 51, footer: 'and 1 more MCP server' },
    { count: 50, footer: null },
  ])('lists the first 50 of $count servers and counts the rest', async ({ count, footer }) => {
    renderPopover(serverNamesOfLength(count));

    await userEvent.click(screen.getByRole('button', { name: `${count} linked MCP servers in trace metadata` }));

    const rows = screen.getAllByRole('listitem');
    expect(rows).toHaveLength(50);
    expect(rows[49]).toHaveTextContent('com.example/server-49');
    if (footer) {
      expect(screen.getByText(footer)).toBeInTheDocument();
    } else {
      expect(screen.queryByText(/more MCP server/)).not.toBeInTheDocument();
    }
  });
});
