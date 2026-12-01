import { afterEach, describe, expect, it, jest } from '@jest/globals';
import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';
import { render, screen } from '@databricks/web-shared/test-utils/render';
import { fireEvent, waitFor } from '@testing-library/react';

import { ModelTraceExplorerCodeSnippetBody } from './ModelTraceExplorerCodeSnippetBody';
import { ModelTraceExplorerLargeText } from './ModelTraceExplorerLargeText';
import { CodeSnippetRenderMode } from './ModelTrace.types';
import { formatJsonStringAsYaml } from './ModelTraceExplorerYaml.utils';
import { MOCK_TRACE } from '../ModelTraceExplorer.test-utils';
import { parseModelTraceToTreeWithMultipleRoots } from './ModelTraceExplorer.utils';

const mockCopy = jest.fn();
jest.mock('use-clipboard-copy', () => ({ useClipboard: () => ({ copy: mockCopy }) }));
HTMLElement.prototype.scrollIntoView = jest.fn();
HTMLElement.prototype.scrollTo = jest.fn();

const Providers = ({ children }: { children: React.ReactNode }) => (
  <IntlProvider locale="en">
    <DesignSystemProvider>{children}</DesignSystemProvider>
  </IntlProvider>
);

describe('trace snippet preview', () => {
  afterEach(() => {
    jest.restoreAllMocks();
    mockCopy.mockReset();
  });

  it('reveals a cold search hit after measured rows grow the scrollable content', async () => {
    jest.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(function (this: Element) {
      return { x: 0, y: 0, top: 0, left: 0, width: 1000, height: 400, right: 1000, bottom: 400, toJSON: () => ({}) };
    });
    jest.spyOn(Element.prototype, 'scrollHeight', 'get').mockImplementation(function (this: HTMLElement) {
      return Number.parseFloat((this.firstElementChild as HTMLElement)?.style.height) || 0;
    });
    jest.spyOn(HTMLElement.prototype, 'scrollTo').mockImplementation(function (
      this: HTMLElement,
      options: ScrollToOptions | number,
    ) {
      if (this.getAttribute('role') !== 'region' || typeof options === 'number') return;
      const height = Number.parseFloat((this.firstElementChild as HTMLElement).style.height);
      const top = Math.max(0, Math.min(options.top ?? 0, height - 400));
      if (top !== this.scrollTop) {
        this.scrollTop = top;
        setTimeout(() => this.dispatchEvent(new Event('scroll')), 0);
      }
    });
    render(
      <ModelTraceExplorerLargeText
        text={'filler '.repeat(20000) + 'unique-END'}
        searchFilter="unique-END"
        activeMatchIndex={0}
      />,
      { wrapper: Providers },
    );
    await waitFor(() => {
      const reveals = jest.mocked(HTMLElement.prototype.scrollIntoView).mock.instances;
      expect(reveals[reveals.length - 1]).toHaveTextContent('unique-END');
    });
  });

  it.each([CodeSnippetRenderMode.JSON, CodeSnippetRenderMode.YAML])(
    'bounds large %s search hits and preserves full Copy',
    async (renderMode) => {
      jest.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(function (this: Element) {
        const height = this.hasAttribute('data-index') ? 20 : 400;
        return { x: 0, y: 0, top: 0, left: 0, width: 1000, height, right: 1000, bottom: height, toJSON: () => ({}) };
      });
      const data = JSON.stringify('Search-hit café 日本語 🙂 Search-hit\n' + 'filler\n'.repeat(20000));
      const snippet = (matchIndex: number) => (
        <ModelTraceExplorerCodeSnippetBody
          data={data}
          renderMode={renderMode}
          searchFilter="search-hit"
          activeMatch={{
            span: parseModelTraceToTreeWithMultipleRoots(MOCK_TRACE)[0],
            section: 'outputs',
            key: '',
            isKeyMatch: false,
            matchIndex,
          }}
          containsActiveMatch
        />
      );
      const revealCountBefore = jest.mocked(HTMLElement.prototype.scrollIntoView).mock.calls.length;
      const { container, rerender } = render(snippet(0), { wrapper: Providers });
      await waitFor(() =>
        expect(jest.mocked(HTMLElement.prototype.scrollIntoView).mock.calls.length).toBeGreaterThan(revealCountBefore),
      );
      expect(screen.getByRole('region', { name: 'Trace text' })).toHaveTextContent('Search-hit');
      expect(container.querySelectorAll('*').length).toBeLessThan(300);
      const reveals = jest.mocked(HTMLElement.prototype.scrollIntoView).mock.instances;
      const firstReveal = reveals[reveals.length - 1];
      expect(firstReveal).toHaveTextContent('Search-hit');
      const initialReveals = jest.mocked(HTMLElement.prototype.scrollIntoView).mock.calls.length;
      rerender(snippet(1));
      await waitFor(() =>
        expect(jest.mocked(HTMLElement.prototype.scrollIntoView).mock.calls.length).toBeGreaterThan(initialReveals),
      );
      const nextReveal = reveals[reveals.length - 1];
      expect(nextReveal).toHaveTextContent('Search-hit');
      expect(nextReveal).not.toBe(firstReveal);
      fireEvent.click(screen.getByRole('button', { name: 'Copy' }));
      expect(mockCopy).toHaveBeenCalledWith(
        renderMode === CodeSnippetRenderMode.YAML ? formatJsonStringAsYaml(data) : data,
      );
    },
  );

  it.each([CodeSnippetRenderMode.MARKDOWN, CodeSnippetRenderMode.YAML, CodeSnippetRenderMode.TEXT])(
    'bounds expanded %s text and keeps its full Copy value',
    (renderMode) => {
      jest.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(function (this: Element) {
        const height = this.hasAttribute('data-index') ? 20 : 400;
        return { x: 0, y: 0, top: 0, left: 0, width: 1000, height, right: 1000, bottom: height, toJSON: () => ({}) };
      });
      const text = '**synthetic snippet** café 日本語 🙂\n'.repeat(8000);
      const data = JSON.stringify(text);
      const { container } = render(<ModelTraceExplorerCodeSnippetBody data={data} renderMode={renderMode} />, {
        wrapper: Providers,
      });
      expect(screen.queryByRole('region', { name: 'Trace text' })).not.toBeInTheDocument();
      fireEvent.click(screen.getByText('See more'));
      expect(screen.getByRole('region', { name: 'Trace text' })).toHaveTextContent('synthetic snippet');
      expect(container.querySelectorAll('*').length).toBeLessThan(200);
      expect(screen.getByText(/Browser find and text selection cover only part of the value/)).toBeInTheDocument();
      fireEvent.click(screen.getByRole('button', { name: 'Copy' }));
      expect(mockCopy).toHaveBeenCalledWith(
        renderMode === CodeSnippetRenderMode.YAML
          ? formatJsonStringAsYaml(data)
          : renderMode === CodeSnippetRenderMode.MARKDOWN
            ? text
            : data,
      );
    },
  );
});
