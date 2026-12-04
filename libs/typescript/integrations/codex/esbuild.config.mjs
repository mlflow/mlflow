import { build } from 'esbuild';
import { chmodSync } from 'node:fs';

await build({
  entryPoints: ['dist/cli.js'],
  bundle: true,
  platform: 'node',
  format: 'esm',
  outfile: 'bundle/cli.js',
  // Keep the S3 client out of the hook bundle: synchronous exports load it from
  // node_modules. Without node_modules, a synchronous export relies on span
  // ingestion, as background trace logging always does.
  external: ['node:*', '@aws-sdk/client-s3'],
  banner: {
    // Create a require function for CJS dependencies that use bare node specifiers
    js: [
      '#!/usr/bin/env node',
      'import { createRequire as __createRequire } from "node:module";',
      'const require = __createRequire(import.meta.url);',
    ].join('\n'),
  },
});

chmodSync('bundle/cli.js', 0o755);
