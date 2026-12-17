import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import os from 'node:os';
import { promisify } from 'node:util';
import { fileURLToPath } from 'node:url';
import { isBuiltin } from 'node:module';
import { execFile } from 'node:child_process';
import { cp, glob, mkdtemp, readFile, writeFile, rm } from 'node:fs/promises';
import ts from 'typescript';
import manifest from '../package.json' with { type: 'json' };
import { walkDeclarations } from './light-entries.mjs';

const run = promisify(execFile);
test('runtime declarations resolve outside the workspace', async () => {
  const declarations = await walkDeclarations('./runtime');
  assert.deepEqual(declarations.missing, []);
  assert.deepEqual(
    declarations.external.filter((name) => name.startsWith('@/')),
    []
  );
});
const root = path.resolve(fileURLToPath(import.meta.url), '../..');
test('every package the built code loads is declared', async () => {
  const declared = new Set([
    manifest.name,
    ...Object.keys(manifest.dependencies),
    ...Object.keys(manifest.optionalDependencies ?? {}),
    ...Object.keys(manifest.peerDependencies ?? {}),
  ]);
  const undeclared = new Set();
  let files = 0;
  for await (const file of glob('dist/{cjs,esm}/**/*.{cjs,mjs}', {
    cwd: root,
  })) {
    files += 1;
    const source = await readFile(path.join(root, file), 'utf8');
    for (const { fileName } of ts.preProcessFile(source, true, true)
      .importedFiles) {
      if (fileName.startsWith('.') || isBuiltin(fileName)) {
        continue;
      }
      const [scope, name] = fileName.split('/');
      const dependency = scope.startsWith('@') ? `${scope}/${name}` : scope;
      if (!declared.has(dependency)) {
        undeclared.add(dependency);
      }
    }
  }
  assert.ok(files > 0, 'Build the package before running this test');
  assert.deepEqual([...undeclared], []);
});
test(
  'packed runtime works in an independent consumer with no LibreChat checkout',
  { timeout: 300000 },
  async (t) => {
    const directory = await mkdtemp(
      path.join(os.tmpdir(), 'agents-runtime-package-')
    );
    try {
      const { stdout } = await run(
        'npm',
        ['pack', '--ignore-scripts', '--json', '--pack-destination', directory],
        { cwd: root }
      );
      const [{ filename }] = JSON.parse(stdout);
      await writeFile(
        path.join(directory, 'package.json'),
        JSON.stringify({
          private: true,
          type: 'module',
          dependencies: {
            '@librechat/agents': `file:./${filename}`,
            '@langchain/core': manifest.dependencies['@langchain/core'],
            '@langchain/langgraph':
              manifest.dependencies['@langchain/langgraph'],
            zod: manifest.dependencies.zod,
          },
        })
      );
      await cp(path.join(root, 'test/runtime'), directory, { recursive: true });
      await run(
        'npm',
        [
          'install',
          '--ignore-scripts',
          '--omit=dev',
          '--no-audit',
          '--no-fund',
        ],
        { cwd: directory, timeout: 240000 }
      );
      for (const [module, resolution] of [
        ['ESNext', 'Bundler'],
        ['NodeNext', 'NodeNext'],
      ]) {
        await t.test(`packed ESM declarations resolve with ${resolution}`, () =>
          run(
            process.execPath,
            [
              path.join(root, 'node_modules/typescript/bin/tsc'),
              '--noEmit',
              '--strict',
              '--skipLibCheck',
              '--module',
              module,
              '--moduleResolution',
              resolution,
              '--target',
              'ES2022',
              'consumer-exports.mts',
              'consumer-types.mts',
            ],
            { cwd: directory, timeout: 30000 }
          )
        );
      }
      await run(
        process.execPath,
        [
          path.join(root, 'node_modules/typescript/bin/tsc'),
          '--noEmit',
          '--strict',
          '--skipLibCheck',
          '--module',
          'CommonJS',
          '--moduleResolution',
          'node',
          '--target',
          'ES2022',
          'consumer-types.cts',
        ],
        { cwd: directory, timeout: 30000 }
      );
      const { stdout: output } = await run(process.execPath, ['consumer.mjs'], {
        cwd: directory,
        timeout: 30000,
      });
      console.log(output.trim());
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  }
);
