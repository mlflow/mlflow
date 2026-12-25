import { describe, expect, it } from '@jest/globals';
import { readdirSync, readFileSync } from 'fs';
import path from 'path';

// The vendored design-system CSS defines no `--db-*` custom properties, so in OSS a
// `var(--db-*)` without a fallback only resolves if `DesignTokenCompatibilityStyles` in
// `app.tsx` (or the styled element itself) defines it. Otherwise the declaration is dropped.
const SRC_DIR = __dirname;
const THIS_FILE = path.basename(__filename);
// The notebook trace renderer (`oss-notebook-renderer`) is a separate webpack entry built from
// `shared/web-shared` that never mounts `app.tsx`, so tokens there need a fallback.
const WEB_SHARED_DIR = path.join(SRC_DIR, 'shared', 'web-shared');

const findDefinedTokens = (source: string) =>
  Array.from(source.matchAll(/(--db-[\w-]+)['"]?\s*:/g), (match) => match[1]);

const findUndefinedTokenUses = (source: string, defined: Set<string>) =>
  Array.from(source.matchAll(/var\(\s*(--db-[\w-]+)\s*\)/g), (match) => match[1]).filter(
    (token) => !defined.has(token),
  );

const sourceFiles = readdirSync(SRC_DIR, { recursive: true, encoding: 'utf8' })
  .filter((file) => /\.(tsx?|jsx?|css)$/.test(file) && path.basename(file) !== THIS_FILE)
  .map((file) => ({ file, source: readFileSync(path.join(SRC_DIR, file), 'utf8') }));

describe('--db-* design token compatibility', () => {
  it('flags only fallback-less uses of tokens that are not defined', () => {
    const defined = new Set(['--db-space-1']);
    expect(
      findUndefinedTokenUses(
        "padding: 'var(--db-space-1)', margin: 'var(--db-space-8)', gap: 'var(--db-size-8, 8px)', color: `var( --db-text-base )`",
        defined,
      ),
    ).toEqual(['--db-space-8', '--db-text-base']);
    expect(
      findDefinedTokens(`{ '--db-space-1': '4px', "--db-btn-height-small": h } :root { --db-local: 4px; }`),
    ).toEqual(['--db-space-1', '--db-btn-height-small', '--db-local']);
  });

  it('reads the shim tokens from app.tsx', () => {
    const shimTokens = findDefinedTokens(readFileSync(path.join(SRC_DIR, 'app.tsx'), 'utf8'));
    expect(shimTokens).toContain('--db-space-1');
  });

  it('defines every --db-* token used without a fallback', () => {
    // shortcut: a token set on one element counts as defined everywhere; scope it per file if that hides a miss.
    const defined = new Set(sourceFiles.flatMap(({ source }) => findDefinedTokens(source)));
    const violations = sourceFiles.flatMap(({ file, source }) =>
      findUndefinedTokenUses(source, defined).map((token) => `${file}: ${token}`),
    );
    expect(violations).toEqual([]);
  });

  it('uses no fallback-less --db-* tokens in shared/web-shared, which the notebook trace renderer bundles', () => {
    const violations = sourceFiles
      .filter(({ file }) => path.join(SRC_DIR, file).startsWith(WEB_SHARED_DIR + path.sep))
      .flatMap(({ file, source }) => findUndefinedTokenUses(source, new Set()).map((token) => `${file}: ${token}`));
    expect(violations).toEqual([]);
  });
});
