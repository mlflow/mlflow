import { beforeEach, describe, expect, it, jest } from '@jest/globals';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';

import { CodeSnippetRenderMode } from './ModelTrace.types';
import type { SearchMatch } from './ModelTrace.types';
import { ModelTraceExplorerCodeSnippetBody } from './ModelTraceExplorerCodeSnippetBody';

const Wrapper = ({ children }: { children: React.ReactNode }) => (
  <IntlProvider locale="en">
    <DesignSystemProvider>{children}</DesignSystemProvider>
  </IntlProvider>
);

describe('collapsed YAML serialization', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    HTMLElement.prototype.scrollIntoView = jest.fn();
    Object.defineProperty(global.navigator, 'clipboard', {
      value: { writeText: jest.fn(async () => {}) },
      writable: true,
    });
  });

  it('copies the full Unicode YAML before expanding its partial preview', async () => {
    const records = Array.from({ length: 500 }, (_, index) => ({ index, message: `record ${index}: café 日本語 🙂` }));
    const fullYaml = jest
      .requireActual<typeof import('js-yaml')>('js-yaml')
      .dump(records, {
        noRefs: true,
        lineWidth: 120,
        sortKeys: false,
      })
      .trimEnd();
    render(
      <ModelTraceExplorerCodeSnippetBody data={JSON.stringify(records)} renderMode={CodeSnippetRenderMode.YAML} />,
      { wrapper: Wrapper },
    );
    expect(screen.queryByText(/record 499/)).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: 'Copy' }));
    expect(global.navigator.clipboard.writeText).toHaveBeenCalledWith(fullYaml);
    expect(screen.queryByText(/record 499/)).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: 'See more' }));
    expect(screen.getByText(/record 499/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: 'See less' }));
    expect(screen.queryByText(/record 499/)).not.toBeInTheDocument();
  });

  const records = Array.from({ length: 500 }, (_, index) => ({
    index,
    message: `record${index} content café 日本語 🙂`,
  }));
  const activeMatch: SearchMatch = {
    span: { key: 'span' } as SearchMatch['span'],
    section: 'inputs',
    key: 'data',
    isKeyMatch: false,
    matchIndex: 0,
  };

  it.each([true, false])('keeps a tail search match visible when the snippet is active=%s', (containsActiveMatch) => {
    render(
      <ModelTraceExplorerCodeSnippetBody
        data={JSON.stringify(records)}
        renderMode={CodeSnippetRenderMode.YAML}
        searchFilter="record499"
        activeMatch={activeMatch}
        containsActiveMatch={containsActiveMatch}
      />,
      { wrapper: Wrapper },
    );
    expect(screen.getByText('record499')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'See more' })).not.toBeInTheDocument();
    expect(HTMLElement.prototype.scrollIntoView).toHaveBeenCalledTimes(containsActiveMatch ? 1 : 0);
  });

  it.each(['', 'missingpayload'])('honors initialExpanded with search %j', (searchFilter) => {
    render(
      <ModelTraceExplorerCodeSnippetBody
        data={JSON.stringify(records)}
        renderMode={CodeSnippetRenderMode.YAML}
        initialExpanded
        searchFilter={searchFilter}
        activeMatch={activeMatch}
      />,
      { wrapper: Wrapper },
    );
    expect(screen.getByText(/record499/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'See less' })).toBeInTheDocument();
  });
});
