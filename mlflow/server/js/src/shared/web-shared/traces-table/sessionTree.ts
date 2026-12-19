export interface TraceSessionTreePath {
  /** Ordered session path. Only values with configured level names become group nodes. */
  path: string[];
  /** Display names for the corresponding path tiers, supplied by the consumer. */
  levelNames: string[];
}

/** Resolves the grouping path for an item, if any. */
export type SessionTreePathGetter<T> = (item: T) => TraceSessionTreePath | undefined;

/** One node in the grouping tree. `depth` is 1-based. */
export interface SessionTreeNode<T> {
  /** Stable key — the JSON of this node's path prefix. */
  key: string;
  /** This tier's value (`path[depth-1]`). */
  label: string;
  levelName: string;
  depth: number;
  childNodes: SessionTreeNode<T>[];
  /** Items whose paths end at this node's grouping depth. */
  items: T[];
  /** Every item in this node's subtree, for per-node rollups. */
  descendantItems: T[];
}

export const buildSessionTree = <T>(items: T[], getPath: SessionTreePathGetter<T>) => {
  const entries: ({ node: SessionTreeNode<T> } | { item: T })[] = [];
  const nodesByKey = new Map<string, SessionTreeNode<T>>();

  for (const item of items) {
    const resolved = getPath(item);
    if (!resolved || resolved.path.length === 0 || resolved.levelNames.length === 0) {
      entries.push({ item });
      continue;
    }
    const { path } = resolved;
    let parent: SessionTreeNode<T> | undefined;
    const depthLimit = Math.min(path.length, resolved.levelNames.length);
    for (let depth = 1; depth <= depthLimit; depth++) {
      const key = JSON.stringify(path.slice(0, depth));
      let node = nodesByKey.get(key);
      if (!node) {
        node = {
          key,
          label: path[depth - 1],
          levelName: resolved.levelNames[depth - 1],
          depth,
          childNodes: [],
          items: [],
          descendantItems: [],
        };
        nodesByKey.set(key, node);
        if (parent) {
          parent.childNodes.push(node);
        } else {
          entries.push({ node });
        }
      }
      node.descendantItems.push(item);
      if (depth === depthLimit) {
        node.items.push(item);
      }
      parent = node;
    }
  }

  return entries;
};
