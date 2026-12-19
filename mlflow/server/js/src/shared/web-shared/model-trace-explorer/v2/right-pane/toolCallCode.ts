import type { CodeSnippetLanguage } from '../../../snippet/CodeSnippet';

const fenceLanguages = new Map<string, CodeSnippetLanguage>([
  ['bash', 'bash'],
  ['sh', 'bash'],
  ['go', 'go'],
  ['java', 'java'],
  ['javascript', 'javascript'],
  ['js', 'javascript'],
  ['json', 'json'],
  ['python', 'python'],
  ['py', 'python'],
  ['sql', 'sql'],
  ['toml', 'toml'],
  ['yaml', 'yaml'],
  ['yml', 'yaml'],
]);

const codePatterns: [CodeSnippetLanguage, RegExp][] = [
  ['sql', /^SELECT\s+[^\s;][^;]*\sFROM\s+\S|^select\s+\*\s+from\b/],
  ['sql', /^select\s(?=[^;]*;$)[^;]*\sfrom\s+[^\s;]/],
  ['sql', /^(?:insert into\s|update \S+ set\s|delete from\s|with \w+ as\s*\()/],
  ['python', /^(?:async )?def \w+\([^\r\n]*\)[^)\r\n]*:[ \t]*(?:\r?\n|$)|^from [\w.]+ import \w/],
  ['javascript', /^(?:export )?(?:async )?function\s+\w+\s*\([^\n]*\)\s*\{|^(?:const|let) \w+\s*=\s*(?=\S)[^\n]*=>/],
  ['go', /^func\s+\w+\s*\([^\r\n]*\)[^)\r\n]*\{/],
  ['java', /^(?:public |private |protected )?(?:final )?class \w+\b[^\n]*\{/],
  ['bash', /^#!.*\b(?:bash|sh)\b/],
];

export const getToolCallCode = (value: string): { code: string; language: CodeSnippetLanguage } | undefined => {
  // shortcut: large payloads stay plain to bound syntax highlighting work until the renderer can tokenize previews independently.
  if (value.length > 32_000) {
    return undefined;
  }
  const trimmed = value.trim();
  const fence = /^```([\w-]+)[ \t]*\r?\n([\s\S]*?)\r?\n```$/.exec(trimmed);
  if (trimmed.startsWith('```')) {
    const language = fence && fenceLanguages.get(fence[1].toLowerCase());
    return fence && language && !/^```/m.test(fence[2]) ? { code: fence[2], language } : undefined;
  }
  if (/^[ \t]*(?:```|~~~)/m.test(trimmed)) {
    return undefined;
  }
  const match = codePatterns.find(([, pattern]) => pattern.test(trimmed));
  return match && { code: value, language: match[0] };
};
