import { describe, expect, it } from '@jest/globals';
import { render } from '@testing-library/react';

import { findTraceSearchRanges } from './ModelTraceExplorerSearchHighlights';

describe('findTraceSearchRanges', () => {
  it('matches across formatting and syntax tokens without replacing the rendered markup', () => {
    const { container } = render(
      <div data-trace-search-section="outputs">
        <p>
          Answer with <strong>Inventory</strong> totals.
        </p>
        <pre>
          <span className="token">SELECT</span>
          {' inventory FROM stock'}
        </pre>
      </div>,
    );
    const field = container.firstElementChild!;
    const markdownMatches = [...findTraceSearchRanges(field, 'inventory totals')];
    expect(markdownMatches.map(String)).toEqual(['Inventory totals']);
    expect(markdownMatches[0].startContainer.parentElement).toBe(field.querySelector('strong'));
    expect([...findTraceSearchRanges(field, 'SELECT inventory')].map(String)).toEqual(['SELECT inventory']);
  });

  it('skips controls, hidden text, and nested payloads when scanning a field', () => {
    const { container } = render(
      <div data-trace-search-section="inputs">
        <button type="button">inventory</button>
        <span hidden>inventory</span>
        <div data-trace-search-skip>inventory</div>
        <div>inventory</div>
        <div data-trace-search-section="inputs" data-trace-search-key="other">
          inventory
        </div>
      </div>,
    );
    const field = container.firstElementChild!;
    expect([...findTraceSearchRanges(field, 'inventory')].map(String)).toEqual(['inventory']);
    expect([...findTraceSearchRanges(field, '')]).toHaveLength(0);
  });
});
