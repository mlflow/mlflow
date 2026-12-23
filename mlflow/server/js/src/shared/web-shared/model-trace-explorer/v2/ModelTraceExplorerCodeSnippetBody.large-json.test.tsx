import { afterEach, beforeEach, describe, expect, it, jest } from '@jest/globals';
import { fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';
import { render } from '@databricks/web-shared/test-utils/render';

import { ModelTraceExplorerCodeSnippetBody } from './ModelTraceExplorerCodeSnippetBody';
import { ModelTraceExplorerJsonRowsViewer } from './ModelTraceExplorerJsonRowsViewer';

const payload = Object.fromEntries(Array.from({ length: 5000 }, (_, index) => [`field-${index}`, `value-${index}`]));

const Providers = ({ children }: { children: React.ReactNode }) => (
  <IntlProvider locale="en">
    <DesignSystemProvider>{children}</DesignSystemProvider>
  </IntlProvider>
);

describe('large JSON row interaction', () => {
  beforeEach(() => {
    jest.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      const height = this.hasAttribute('data-index') ? 24 : 480;
      return { x: 0, y: 0, top: 0, left: 0, right: 800, bottom: height, width: 800, height, toJSON: () => ({}) };
    });
  });
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('keeps the viewport and focused toggle mounted on collapse', async () => {
    const user = userEvent.setup();
    const value = { document: Object.fromEntries(Array.from({ length: 200 }, (_, index) => [`key-${index}`, index])) };
    render(<ModelTraceExplorerJsonRowsViewer value={value} expandDepth={1} />, { wrapper: Providers });
    const viewport = screen.getByRole('region', { name: 'JSON' });
    const toggle = screen.getByRole('button', { name: 'document' });
    toggle.focus();
    await user.keyboard('{Enter}');
    expect(screen.getByRole('region', { name: 'JSON' })).toBe(viewport);
    expect(screen.getByRole('button', { name: 'document' })).toBe(toggle);
    expect(toggle).toHaveFocus();
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    await user.keyboard('{Enter}');
    expect(toggle).toHaveFocus();
    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByText('"key-0"')).toBeInTheDocument();
  });

  it('keeps keyboard focus on a virtual string toggle across expansion and collapse', async () => {
    const user = userEvent.setup();
    const value = { document: 'a'.repeat(4000) + 'document tail', sibling: 'b'.repeat(1300) + 'sibling tail' };
    render(<ModelTraceExplorerJsonRowsViewer value={value} expandDepth={1} />, { wrapper: Providers });

    const toggle = screen.getByRole('button', { name: 'Expand document' });
    toggle.focus();
    await user.keyboard('{Enter}');
    expect(toggle).toHaveFocus();
    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByText(/document tail/)).toBeInTheDocument();
    expect(screen.queryByText(/sibling tail/)).not.toBeInTheDocument();
    await user.keyboard('{Enter}');
    expect(toggle).toHaveFocus();
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByText(/document tail/)).not.toBeInTheDocument();
  });

  it('returns keyboard focus to the same field after using the text toggles', async () => {
    const user = userEvent.setup();
    const value = { document: '🐈'.repeat(2001) + 'document tail' };
    render(<ModelTraceExplorerJsonRowsViewer value={value} expandDepth={1} />, { wrapper: Providers });

    const chevron = screen.getByRole('button', { name: 'Expand document' });
    screen.getByRole('button', { name: 'See more' }).focus();
    await user.keyboard('{Enter}');
    expect(chevron).toHaveFocus();
    expect(chevron).toHaveAttribute('aria-expanded', 'true');

    screen.getByRole('button', { name: 'See less' }).focus();
    await user.keyboard('{Enter}');
    expect(chevron).toHaveFocus();
    expect(chevron).toHaveAttribute('aria-expanded', 'false');
  });

  it('virtualizes expanded rows and reaches the final value through the real scroll listener', async () => {
    const user = userEvent.setup();
    render(<ModelTraceExplorerCodeSnippetBody data={JSON.stringify(payload)} />, { wrapper: Providers });
    await user.click(screen.getByRole('button', { name: 'See more' }));
    const viewport = screen.getByRole('region', { name: 'JSON' });
    expect(screen.getByText('"field-0"')).toBeInTheDocument();
    expect(screen.queryByText('"field-4999"')).not.toBeInTheDocument();
    fireEvent.scroll(viewport, { target: { scrollTop: 5000 * 24 } });
    await waitFor(() => expect(screen.getByText('"field-4999"')).toBeInTheDocument());
    expect(screen.queryByText('"field-100"')).not.toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'See less' }));
    expect(screen.getByText('"field-0"')).toBeInTheDocument();
    expect(screen.queryByRole('region', { name: 'JSON' })).not.toBeInTheDocument();
  });
});
