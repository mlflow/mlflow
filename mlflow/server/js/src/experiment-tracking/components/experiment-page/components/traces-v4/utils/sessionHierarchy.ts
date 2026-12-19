export const parseSessionHierarchyLevels = (tagValue: string | null | undefined): string[] | undefined => {
  if (!tagValue) {
    return undefined;
  }
  try {
    const { version, levels } = JSON.parse(tagValue);
    if (!Number.isInteger(version) || !Array.isArray(levels) || levels.length === 0) {
      return undefined;
    }
    const names = levels.map((level) => level?.name);
    if (!names.every((name) => typeof name === 'string' && name.length > 0) || new Set(names).size !== names.length) {
      return undefined;
    }
    return names;
  } catch {
    return undefined;
  }
};

export const parseSessionPath = (sessionId: string, minimumDepth: number): string[] | undefined => {
  try {
    const path = JSON.parse(sessionId);
    if (Array.isArray(path) && path.length >= minimumDepth && path.every((value) => typeof value === 'string')) {
      return path;
    }
  } catch {
    // Plain session IDs and malformed paths are grouped by their full value.
  }
  return undefined;
};
