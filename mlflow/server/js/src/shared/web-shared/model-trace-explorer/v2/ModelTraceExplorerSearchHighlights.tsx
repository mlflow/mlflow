import { debounce, escapeRegExp, uniqueId } from 'lodash';
import { createContext, useContext, useEffect, useMemo, useState } from 'react';

import { useDesignSystemTheme } from '@databricks/design-system';

import type { SearchMatch } from './ModelTrace.types';
import { ACTIVE_HIGHLIGHT_COLOR, INACTIVE_HIGHLIGHT_COLOR } from '../constants';

export const TraceSearchContext = createContext<{ query: string; activeMatch: SearchMatch | null } | null>(null);

/** Reveal a matching preview when the query or selected match changes. */
export function useRevealTraceSearchMatch(content: unknown, setExpanded: (expanded: boolean) => void) {
  const search = useContext(TraceSearchContext);
  useEffect(() => {
    if (!search?.query || content == null) return;
    const text = typeof content === 'string' ? content : JSON.stringify(content);
    if (text?.toLowerCase().includes(search.query)) setExpanded(true);
  }, [content, search, setExpanded]);
}

const FIELD_SELECTOR = '[data-trace-search-section]';
const SKIP_SELECTOR =
  'button, [role="button"]:not([data-trace-search-payload]), [hidden], [data-trace-search-skip], .react-syntax-highlighter-line-number';
const BLOCK_SELECTOR = 'p, pre, div, li, td, th, dt, dd, h1, h2, h3, h4, h5, h6';
// shortcut: limit ordinary highlights in large panes while still locating the active match.
const MAX_HIGHLIGHTS = 2000;

type TextPart = { node: Text; end: number };

function* matchTextParts(parts: TextPart[], text: string, pattern: RegExp) {
  let index = 0;
  for (const match of text.matchAll(pattern)) {
    const start = match.index;
    const end = start + match[0].length;
    while (parts[index].end <= start) index++;
    const startPart = parts[index];
    const startOffset = start - (parts[index - 1]?.end ?? 0);
    while (parts[index].end < end) index++;
    const range = startPart.node.ownerDocument.createRange();
    range.setStart(startPart.node, startOffset);
    range.setEnd(parts[index].node, end - (parts[index - 1]?.end ?? 0));
    yield range;
  }
}

export function* findTraceSearchRanges(root: Element, query: string) {
  if (!query) return;
  const pattern = new RegExp(escapeRegExp(query), 'gi');
  const walker = root.ownerDocument.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  let parts: TextPart[] = [];
  let text = '';
  let previousBlock: Element | null = null;
  for (let node = walker.nextNode() as Text | null; node; node = walker.nextNode() as Text | null) {
    const parent = node.parentElement;
    if (!node.data || !parent) continue;
    const skip = parent.closest(FIELD_SELECTOR) !== root || parent.closest(SKIP_SELECTOR);
    const block = parent.closest(BLOCK_SELECTOR);
    if (skip || block !== previousBlock) {
      yield* matchTextParts(parts, text, pattern);
      parts = [];
      text = '';
    }
    if (!skip) {
      text += node.data;
      parts.push({ node, end: text.length });
    }
    previousBlock = block;
  }
  yield* matchTextParts(parts, text, pattern);
}

export function useTraceSearchHighlights(query: string, activeMatch: SearchMatch | null) {
  const { theme } = useDesignSystemTheme();
  const [root, setRoot] = useState<HTMLDivElement | null>(null);
  const [name] = useState(() => uniqueId('mlflow-trace-match-'));
  const activeName = `${name}-active`;

  /* eslint-disable compat/compat -- Unsupported browsers keep the existing snippet highlights and search navigation. */
  useEffect(() => {
    if (!root || !query || typeof CSS === 'undefined' || !CSS.highlights || typeof Highlight === 'undefined') return;

    let revealed = false;
    const paint = () => {
      const matches = new Highlight();
      let activeRange: Range | undefined;
      let lastVisibleActiveFieldRange: Range | undefined;
      let remaining = MAX_HIGHLIGHTS;
      for (const field of root.querySelectorAll(FIELD_SELECTOR)) {
        const isActiveField =
          activeMatch &&
          field.getAttribute('data-trace-search-section') === activeMatch.section &&
          field.getAttribute('data-trace-search-key') === activeMatch.key &&
          !field.querySelector('[data-trace-search-virtual-active]');
        if (!remaining && !isActiveField) continue;
        let occurrence = 0;
        for (const range of findTraceSearchRanges(field, query)) {
          const isTitle =
            occurrence === 0 &&
            range.startContainer.textContent === field.getAttribute('data-trace-search-field-title');
          const isActive =
            isActiveField &&
            (isTitle ? activeMatch.isKeyMatch : !activeMatch.isKeyMatch && occurrence === activeMatch.matchIndex);
          if (isActive && !activeRange) {
            activeRange = range;
          } else if (remaining > 0) {
            matches.add(range);
            remaining--;
          }
          if (!isTitle) {
            occurrence++;
            if (isActiveField && !activeMatch.isKeyMatch) lastVisibleActiveFieldRange = range;
          }
          if (!remaining && (!isActiveField || activeRange)) break;
        }
      }
      // Formatted views can omit repeated or hidden fields from the serialized span.
      activeRange ??= lastVisibleActiveFieldRange;
      if (activeRange) matches.delete(activeRange);
      CSS.highlights.set(name, matches);
      CSS.highlights.set(activeName, activeRange ? new Highlight(activeRange) : new Highlight());
      if (activeRange && !revealed) {
        revealed = true;
        activeRange.startContainer.parentElement?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
      }
    };
    paint();
    const repaint = debounce(paint, 50, { maxWait: 250 });
    const observer = new MutationObserver(repaint);
    observer.observe(root, {
      childList: true,
      subtree: true,
      characterData: true,
      attributes: true,
      attributeFilter: ['open', 'hidden'],
    });
    return () => {
      observer.disconnect();
      repaint.cancel();
      CSS.highlights.delete(name);
      CSS.highlights.delete(activeName);
    };
  }, [activeMatch, activeName, name, query, root]);
  /* eslint-enable compat/compat */

  return {
    setRoot,
    styles: useMemo(
      () => ({
        [`& ::highlight(${name})`]: {
          backgroundColor: theme.colors[INACTIVE_HIGHLIGHT_COLOR],
          color: theme.colors.grey800,
        },
        [`& ::highlight(${activeName})`]: {
          backgroundColor: theme.colors[ACTIVE_HIGHLIGHT_COLOR],
          color: theme.colors.grey800,
        },
      }),
      [activeName, name, theme.colors],
    ),
  };
}
