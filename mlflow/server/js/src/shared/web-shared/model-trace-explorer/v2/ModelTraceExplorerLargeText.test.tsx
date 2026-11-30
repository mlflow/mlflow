import { describe, expect, it, jest } from '@jest/globals';
import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';
import { render, screen } from '@databricks/web-shared/test-utils/render';
import { fireEvent } from '@testing-library/react';

import { ModelTraceExplorerLargeText } from './ModelTraceExplorerLargeText';

const mockCopy = jest.fn();
const mockVirtualizer = {
  scrollToIndex: jest.fn(),
  measureElement: jest.fn(),
  getTotalSize: () => 2000,
  getVirtualItems: () => [0, 1].map((index) => ({ index, key: index, start: index * 20 })),
};
jest.mock('@tanstack/react-virtual', () => ({ useVirtualizer: () => mockVirtualizer }));
jest.mock('use-clipboard-copy', () => ({ useClipboard: () => ({ copy: mockCopy }) }));

const Providers = ({ children }: { children: React.ReactNode }) => (
  <IntlProvider locale="en">
    <DesignSystemProvider>{children}</DesignSystemProvider>
  </IntlProvider>
);

describe('large trace search rendering', () => {
  it('bounds dense highlight DOM while preserving text and full Copy', () => {
    const text = 'x'.repeat(100001) + ' café 日本語 🌳';
    const { container } = render(
      <ModelTraceExplorerLargeText text={text} copyText={text} searchFilter="x" />,
      { wrapper: Providers },
    );
    expect(container.querySelectorAll('[data-index] span').length).toBeLessThanOrEqual(42);
    expect(container.querySelector('[data-index="0"]')?.textContent).toBe(text.slice(0, 2000));
    expect(container.querySelector('[data-index="1"]')?.textContent).toBe(text.slice(2000, 4000));
    fireEvent.click(screen.getByRole('button', { name: 'Copy' }));
    expect(mockCopy).toHaveBeenCalledWith(text);
  });
});
