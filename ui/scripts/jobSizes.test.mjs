import assert from 'node:assert/strict';
import test from 'node:test';
import os from 'node:os';
import path from 'node:path';
import fs from 'node:fs/promises';
import fsSync from 'node:fs';
import ts from 'typescript';
import { scanFolderSize, getFolderSizes, getFolderSizesForResponse, clearFolderSizeForFile } from '../dist/src/server/folderSizes.js';
import { sortRows, nextTableSort, formatJobBytes, formatJobAge } from '../dist/src/utils/tableSort.js';

async function fixture(t) {
  const root = await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(), 'aitk-size-')));
  t.after(() => fs.rm(root, { recursive: true, force: true }));
  const job = path.join(root, 'run-storage-key');
  await fs.mkdir(path.join(job, 'samples'), { recursive: true });
  await fs.writeFile(path.join(job, 'weights'), Buffer.alloc(2048));
  await fs.writeFile(path.join(job, 'samples', 'a.png'), Buffer.alloc(100));
  return { root, job };
}

async function waitSize(folder, active = false) {
  for (let i = 0; i < 200; i++) {
    const value = getFolderSizes([{ folder, active }]).get(folder);
    if (value !== undefined) return value;
    await new Promise(resolve => setTimeout(resolve, 10));
  }
  throw new Error('Size did not settle');
}

test('folder sizes include ordinary nested files and not symlink targets', async t => {
  const { root, job } = await fixture(t);
  const outside = path.join(root, 'outside');
  await fs.mkdir(outside);
  await fs.writeFile(path.join(outside, 'large'), Buffer.alloc(8192));
  await fs.symlink(outside, path.join(job, 'escape'), 'junction');
  await fs.symlink(outside, path.join(root, 'escaped-root'), 'junction');
  assert.equal(await scanFolderSize(job), 2148);
  assert.equal((await getFolderSizesForResponse([{ folder: job, active: false }], 2000)).get(job), 2148);
  assert.equal(await scanFolderSize(path.join(root, 'escaped-root')), null);
  assert.equal(await scanFolderSize(path.join(root, 'absent')), null);
  assert.equal(await scanFolderSize(path.join(job, 'weights')), null);
});

test('cache preserves unrelated pages, invalidates descendants and handles missing folders', async t => {
  const { root, job } = await fixture(t);
  const other = path.join(root, 'other');
  await fs.mkdir(other);
  assert.equal(await waitSize(job), 2148);
  assert.equal(await waitSize(other), 0);
  assert.equal(getFolderSizes([{ folder: job, active: false }]).get(job), 2148);
  await fs.unlink(path.join(job, 'weights'));
  clearFolderSizeForFile(path.join(job, 'weights'));
  assert.equal(getFolderSizes([{ folder: job, active: false }]).has(job), false);
  assert.equal(await waitSize(job), 100);
  assert.equal(getFolderSizes([{ folder: other, active: false }]).get(other), 0);
  assert.equal(await waitSize(path.join(root, 'missing')), null);
});

test('sort keeps absent sizes last in either direction, preserves input and handles numeric name order', () => {
  const rows = [null, 0, 10, undefined, 5, NaN].map((size, id) => ({ size, id }));
  assert.deepEqual(sortRows(rows, row => row.size, 'desc').map(row => row.id), [2,4,1,0,3,5]);
  assert.deepEqual(sortRows(rows, row => row.size, 'asc').map(row => row.id), [1,4,2,0,3,5]);
  assert.deepEqual(rows.map(row => row.id), [0,1,2,3,4,5]);
  assert.deepEqual(sortRows(['run10','run2'], row => row, 'asc'), ['run2','run10']);
  assert.deepEqual(nextTableSort(null, 'size', 'desc'), { key: 'size', direction: 'desc' });
  assert.deepEqual(nextTableSort({ key: 'size', direction: 'desc' }, 'size', 'desc'), { key: 'size', direction: 'asc' });
  assert.equal(nextTableSort({ key: 'size', direction: 'asc' }, 'size', 'desc'), null);
  assert.equal(formatJobBytes(1024 ** 3), '1.0 GiB');
  assert.equal(formatJobBytes(0), '0 B');
  assert.equal(formatJobAge(new Date(2026, 11, 1), new Date(2026, 11, 31)), '30d');
});

function loadRoute(dependencies) {
  const code = ts.transpileModule(fsSync.readFileSync(new URL('../src/app/api/jobs/sizes/route.ts', import.meta.url), 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, esModuleInterop: true },
  }).outputText;
  const mod = { exports: {} };
  new Function('require', 'module', 'exports', code)(name => {
    assert.ok(Object.hasOwn(dependencies, name), name);
    return dependencies[name];
  }, mod, mod.exports);
  return mod.exports.GET;
}

test('sizes route authenticates, bounds ID queries, uses job storage paths, and excludes legacy records', async t => {
  const { root, job } = await fixture(t);
  const calls = [];
  let auth = false;
  const GET = loadRoute({
    path, 'fs/promises': fs,
    '@/utils/authSession': { isRequestAuthenticated: async () => auth },
    '@/utils/obsoleteWorkspaceGuard': { isLegacyScopedRecord: row => !!row.legacy },
    '@/server/db': { db: { jobs: { list: async options => {
      calls.push(options);
      return [{id:'local', status:'running'}, {id:'legacy', legacy:true}, {id:'unsafe'}];
    } } } },
    '@/server/jobFolder': { getSafeJobFolder: async row => {
      if (row.id === 'unsafe') throw new Error('outside root');
      assert.equal(row.id, 'local');
      return job;
    } },
    '@/server/folderSizes': { getFolderSizesForResponse: async folders => {
      assert.deepEqual(folders, [{ id:'local', folder: job, active:true }]);
      return new Map([[job, 2148]]);
    } },
  });
  const request = query => new Request('http://localhost/api/jobs/sizes?' + query);
  assert.equal((await GET(request('id=local'))).status, 401);
  auth = true;
  assert.equal((await GET(request(''))).status, 400);
  assert.equal((await GET(request(Array.from({length:51}, (_, i) => 'id='+i).join('&')))).status, 400);
  assert.equal(calls.length, 0);
  const response = await GET(request('id=local&id=legacy&id=unsafe&id=remote&id=local'));
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), { sizes: { local: 2148, unsafe: null } });
  assert.deepEqual(calls, [{ ids: ['local','legacy','unsafe','remote'], worker_id: 'local' }]);
  assert.equal(response.headers.get('cache-control'), 'no-store');
});
