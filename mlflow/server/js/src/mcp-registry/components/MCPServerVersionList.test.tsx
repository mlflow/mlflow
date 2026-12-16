import { describe, it, expect, jest } from '@jest/globals';
import { MCPServerDetailViewMode, MCPStatus } from '../types';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { IntlProvider } from 'react-intl';
import { DesignSystemProvider } from '@databricks/design-system';
import { MCPServerVersionList } from './MCPServerVersionList';
import { createMockMCPServerVersion } from '../test-utils';

const renderWithProviders = (element: React.ReactElement) =>
  render(
    <IntlProvider locale="en">
      <DesignSystemProvider>{element}</DesignSystemProvider>
    </IntlProvider>,
  );

const renderVersionList = (
  props: Partial<Omit<React.ComponentProps<typeof MCPServerVersionList>, 'mode' | 'tracesSelection'>> = {},
) =>
  renderWithProviders(
    <MCPServerVersionList
      versions={[]}
      onSelectVersion={jest.fn()}
      serverDisplayName="Test Server"
      aliasesByVersion={{}}
      {...props}
    />,
  );

describe('MCPServerVersionList', () => {
  it('renders empty state when no versions exist', () => {
    renderVersionList({ versions: [] });
    expect(screen.getByText('No versions')).toBeInTheDocument();
  });

  it('renders version numbers', () => {
    const versions = [
      createMockMCPServerVersion({ version: '2.0.0' }),
      createMockMCPServerVersion({ version: '1.0.0' }),
    ];
    renderVersionList({ versions });
    expect(screen.getByText('2.0.0')).toBeInTheDocument();
    expect(screen.getByText('1.0.0')).toBeInTheDocument();
  });

  it('renders status tags', () => {
    const versions = [
      createMockMCPServerVersion({ version: '1.0.0', status: MCPStatus.ACTIVE }),
      createMockMCPServerVersion({ version: '0.9.0', status: MCPStatus.DRAFT }),
    ];
    renderVersionList({ versions });
    expect(screen.getByText('active')).toBeInTheDocument();
    expect(screen.getByText('draft')).toBeInTheDocument();
  });

  it('calls onSelectVersion when a row is clicked', async () => {
    const onSelectVersion = jest.fn();
    const versions = [createMockMCPServerVersion({ version: '1.0.0' })];
    renderVersionList({ versions, onSelectVersion });
    await userEvent.click(screen.getByText('1.0.0'));
    expect(onSelectVersion).toHaveBeenCalledWith('1.0.0');
  });

  it('highlights the selected version row', () => {
    const versions = [
      createMockMCPServerVersion({ version: '2.0.0' }),
      createMockMCPServerVersion({ version: '1.0.0' }),
    ];
    renderVersionList({ versions, selectedVersion: '1.0.0' });
    const selectedRow = screen.getByRole('row', { selected: true });
    expect(selectedRow).toBeInTheDocument();
  });

  it('renders version title when different from server name', () => {
    const versions = [
      createMockMCPServerVersion({
        version: '1.0.0',
        server_json: {
          name: 'io.github.test/server',
          version: '1.0.0',
          title: 'Custom Name',
        },
      }),
    ];
    renderVersionList({ versions, serverDisplayName: 'Server Name' });
    expect(screen.getByText('Custom Name')).toBeInTheDocument();
  });

  it('shows truncation warning when hasMoreVersions is true', () => {
    const versions = Array.from({ length: 100 }, (_, i) => createMockMCPServerVersion({ version: `${i + 1}.0.0` }));
    renderVersionList({ versions, hasMoreVersions: true });
    expect(screen.getByText('Only the most recent 100 versions are shown.')).toBeInTheDocument();
  });

  it('does not show truncation warning when hasMoreVersions is false', () => {
    const versions = [createMockMCPServerVersion({ version: '1.0.0' })];
    renderVersionList({ versions, hasMoreVersions: false });
    expect(screen.queryByText('Only the most recent 100 versions are shown.')).not.toBeInTheDocument();
  });

  describe('traces mode', () => {
    const versions = ['3.0.0', '2.0.0', '1.0.0'].map((version) => createMockMCPServerVersion({ version }));
    const allVersions = versions.map(({ version }) => version);

    const renderTracesList = (
      tickedVersions: string[],
      {
        showAllTraces = false,
        mode = MCPServerDetailViewMode.TRACES,
      }: { showAllTraces?: boolean; mode?: MCPServerDetailViewMode } = {},
    ) => {
      const handlers = {
        onSelectVersion: jest.fn(),
        onToggleVersion: jest.fn(),
        onShowAllTracesChange: jest.fn(),
      };
      // Every mode gets the traces selection, as on the page.
      renderWithProviders(
        <MCPServerVersionList
          versions={versions}
          mode={mode}
          selectedVersion="2.0.0"
          onSelectVersion={handlers.onSelectVersion}
          tracesSelection={{
            tickedVersions,
            onToggleVersion: handlers.onToggleVersion,
            showAllTraces,
            onShowAllTracesChange: handlers.onShowAllTracesChange,
          }}
          serverDisplayName="Test Server"
          aliasesByVersion={{}}
        />,
      );
      return handlers;
    };

    const allTraces = () => screen.getByRole('button', { name: 'All traces' });
    const versionCheckbox = (version: string) => screen.getByRole('checkbox', { name: `Select version ${version}` });

    it.each([MCPServerDetailViewMode.PREVIEW, MCPServerDetailViewMode.COMPARE])(
      'renders no checkboxes and no All traces button in %s mode',
      (mode) => {
        renderTracesList(['1.0.0'], { mode });
        expect(screen.queryAllByRole('checkbox')).toHaveLength(0);
        expect(screen.queryByRole('button', { name: 'All traces' })).not.toBeInTheDocument();
      },
    );

    it('renders a ticked checkbox per version and a pressed All traces button while all traces is on', () => {
      renderTracesList(allVersions, { showAllTraces: true });

      expect(screen.getAllByRole('checkbox')).toHaveLength(3);
      expect(allTraces()).toHaveAttribute('aria-pressed', 'true');
      versions.forEach(({ version }) => expect(versionCheckbox(version)).toBeChecked());
      expect(screen.getAllByRole('row', { selected: true })).toHaveLength(3);
    });

    it('unpresses All traces when only some versions are ticked', () => {
      renderTracesList(['1.0.0', '3.0.0']);

      expect(allTraces()).toHaveAttribute('aria-pressed', 'false');
      expect(versionCheckbox('1.0.0')).toBeChecked();
      expect(versionCheckbox('2.0.0')).not.toBeChecked();
      expect(versionCheckbox('3.0.0')).toBeChecked();
      // The version picked for Preview, 2.0.0, is not shown as selected here.
      expect(screen.getAllByRole('row', { selected: true })).toHaveLength(2);
    });

    it('toggles a version once when its checkbox or the cell around it is clicked', async () => {
      const { onToggleVersion, onSelectVersion } = renderTracesList([]);

      await userEvent.click(versionCheckbox('2.0.0'));

      expect(onToggleVersion).toHaveBeenCalledTimes(1);
      expect(onToggleVersion).toHaveBeenCalledWith('2.0.0');

      onToggleVersion.mockClear();
      await userEvent.click(versionCheckbox('3.0.0').closest('[role="cell"]') as HTMLElement);

      expect(onToggleVersion).toHaveBeenCalledTimes(1);
      expect(onToggleVersion).toHaveBeenCalledWith('3.0.0');
      expect(onSelectVersion).not.toHaveBeenCalled();
    });

    it('toggles a version once when its row is clicked, leaving the previewed version alone', async () => {
      const { onToggleVersion, onSelectVersion } = renderTracesList([]);

      await userEvent.click(screen.getByText('1.0.0'));

      expect(onToggleVersion).toHaveBeenCalledTimes(1);
      expect(onToggleVersion).toHaveBeenCalledWith('1.0.0');
      expect(onSelectVersion).not.toHaveBeenCalled();
    });

    it.each([
      { state: 'on', ticked: ['1.0.0'], showAllTraces: false, next: true },
      { state: 'off', ticked: allVersions, showAllTraces: true, next: false },
    ])('turns all traces $state from the All traces button', async ({ ticked, showAllTraces, next }) => {
      const { onShowAllTracesChange, onToggleVersion } = renderTracesList(ticked, { showAllTraces });

      await userEvent.click(allTraces());

      expect(onShowAllTracesChange).toHaveBeenCalledTimes(1);
      expect(onShowAllTracesChange).toHaveBeenCalledWith(next);
      expect(onToggleVersion).not.toHaveBeenCalled();
    });
  });
});
