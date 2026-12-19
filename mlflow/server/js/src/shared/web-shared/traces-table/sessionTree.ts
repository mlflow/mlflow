export interface TraceSessionTreePath {
  /** Ordered node-tier keys to nest the item under — one entry per grouping tier. Empty → ungrouped. */
  path: string[];
  /** Display names for the corresponding path tiers, supplied by the consumer. */
  levelNames: string[];
}

/** Resolves an item's grouping path, or `undefined`/empty to keep it out of the tree (`standalone`). */
export type SessionTreePathGetter<T> = (item: T) => TraceSessionTreePath | undefined;

/** One node in the grouping tree. `depth` is 1-based; leaf items hang off the deepest-tier nodes. */
export interface SessionTreeNode<T> {
  /** Stable key — the JSON of this node's path prefix. */
  key: string;
  /** This tier's value (`path[depth-1]`). */
  label: string;
  levelName: string;
  depth: number;
  childNodes: SessionTreeNode<T>[];
  /** Every item in this node's subtree, for per-node rollups. */
  descendantItems: T[];
}

export interface SessionTree<T> {
  /** Top-level (depth-1) nodes, in first-seen order. */
  roots: SessionTreeNode<T>[];
  /** Items with no/empty path — ungrouped standalone rows, in input order. */
  standalone: T[];
}

export const buildSessionTree = <T>(items: T[], getPath: SessionTreePathGetter<T>): SessionTree<T> => {
  const roots: SessionTreeNode<T>[] = [];
  const standalone: T[] = [];
  const nodesByKey = new Map<string, SessionTreeNode<T>>();

  for (const item of items) {
    const resolved = getPath(item);
    if (!resolved || resolved.path.length === 0) {
      standalone.push(item);
      continue;
    }
    const { path } = resolved;
    let siblings = roots;
    for (let depth = 1; depth <= path.length; depth++) {
      const key = JSON.stringify(path.slice(0, depth));
      let node = nodesByKey.get(key);
      if (!node) {
        node = {
          key,
          label: path[depth - 1],
          levelName: resolved.levelNames[depth - 1],
          depth,
          childNodes: [],
          descendantItems: [],
        };
        nodesByKey.set(key, node);
        siblings.push(node);
      }
      node.descendantItems.push(item);
      siblings = node.childNodes;
    }
  }

  return { roots, standalone };
};
