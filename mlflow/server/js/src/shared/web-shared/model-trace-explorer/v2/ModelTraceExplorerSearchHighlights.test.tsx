import { describe, expect, it } from '@jest/globals';
import { render } from '@testing-library/react';

import { findTraceSearchRanges, virtualTraceSearchRegions } from './ModelTraceExplorerSearchHighlights';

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

  it('counts virtual matches in field order without scanning their mounted rows', () => {
    const { container } = render(
      <div data-trace-search-section="outputs">
        <p>invoice before</p>
        <div data-trace-search-skip>invoice in a mounted row</div>
        <p>invoice after</p>
      </div>,
    );
    const field = container.firstElementChild!;
    const region = field.querySelector('[data-trace-search-skip]')!;
    virtualTraceSearchRegions.set(region, { count: 20, select: () => {} });

    const matches: Array<string | number> = [];
    for (const range of findTraceSearchRanges(field, 'invoice', ({ count }) => {
      matches.push(count);
    })) {
      matches.push(range.startContainer.textContent ?? '');
    }

    expect(matches).toEqual(['invoice before', 20, 'invoice after']);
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
