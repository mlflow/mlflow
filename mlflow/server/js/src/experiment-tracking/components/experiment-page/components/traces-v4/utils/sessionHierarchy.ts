import { escapeRegExp } from 'lodash';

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

export const parseSessionPath = (sessionId: string, minimumDepth = 1): string[] | undefined => {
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

export interface SessionHierarchyGroup {
  path: string[];
}

const jsonStringPattern = (value: string): string =>
  `"${Array.from(value, (character) => {
    // A raw apostrophe would close the trace-filter literal.
    const literal = character === "'" ? String.raw`\x27` : escapeRegExp(JSON.stringify(character).slice(1, -1));
    const unicode = character
      .split('')
      .map((unit) => {
        const hex = unit.charCodeAt(0).toString(16).padStart(4, '0');
        return String.raw`\\u${hex.replace(/[a-f]/g, (letter) => `[${letter}${letter.toUpperCase()}]`)}`;
      })
      .join('');
    const slash = character === '/' ? `|${escapeRegExp('\\/')}` : '';
    return `(?:${literal}|${unicode}${slash})`;
  }).join('')}"`;

export const sessionHierarchyPattern = ({ path }: SessionHierarchyGroup): string => {
  const values = path.map(jsonStringPattern).join(String.raw`\s*,\s*`);
  return String.raw`^\s*\[\s*${values}(?:\s*,\s*"(?:[^"\\]|\\.)*")*\s*\]\s*$`;
};
