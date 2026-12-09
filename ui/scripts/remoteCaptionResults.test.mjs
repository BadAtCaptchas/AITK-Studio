import assert from 'node:assert/strict';
import nodeFs from 'node:fs';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { mergePlainCaptionDataset } = require('../dist/src/server/remoteCaptionMerge.js');
const {
  hasMatchingTargetMediaFile,
  resolveDatasetDirectoryInsideRoot,
} = require('../dist/src/server/remoteCaptionSecurity.js');

test('plain remote caption merge copies caption files only and ignores .layers directories', async t => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'aitk-plain-caption-'));
  t.after(() => fs.rm(root, { recursive: true, force: true }));
  const source = path.join(root, 'source');
  const target = path.join(root, 'target');
  await fs.mkdir(path.join(source, 'nested'), { recursive: true });
  await fs.mkdir(path.join(source, '.layers', 'doc1'), { recursive: true });
  await fs.mkdir(path.join(target, 'nested'), { recursive: true });
  await fs.mkdir(path.join(target, '.layers', 'doc1'), { recursive: true });
  await fs.writeFile(path.join(source, 'a.jpg'), 'remote image');
  await fs.writeFile(path.join(source, 'a.txt'), 'new caption');
  await fs.writeFile(path.join(source, 'nested', 'b.jpg'), 'remote nested image');
  await fs.writeFile(path.join(source, 'nested', 'b.txt'), 'nested caption');
  await fs.writeFile(path.join(source, '.layers', 'doc1', '0.txt'), 'must not copy');
  await fs.writeFile(path.join(target, 'a.jpg'), 'local image');
  await fs.writeFile(path.join(target, 'a.txt'), 'existing caption');
  await fs.writeFile(path.join(target, 'nested', 'b.jpg'), 'local nested image');
  await fs.writeFile(path.join(target, '.layers', 'doc1', '0.png'), 'layer');

  const first = await mergePlainCaptionDataset(source, target, { captionExtension: 'txt', recaption: false });
  assert.deepEqual(first, { copied: 1, skipped: 1 });
  assert.equal(await fs.readFile(path.join(target, 'a.txt'), 'utf8'), 'existing caption');
  assert.equal(await fs.readFile(path.join(target, 'nested', 'b.txt'), 'utf8'), 'nested caption');
  assert.equal(await fs.readFile(path.join(target, 'a.jpg'), 'utf8'), 'local image');
  await assert.rejects(() => fs.stat(path.join(target, '.layers', 'doc1', '0.txt')));

  const second = await mergePlainCaptionDataset(source, target, { captionExtension: 'txt', recaption: true });
  assert.equal(second.copied, 2);
  assert.equal(await fs.readFile(path.join(target, 'a.txt'), 'utf8'), 'new caption');
});

test('plain remote caption merge rejects non-caption extensions', async t => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'aitk-plain-caption-ext-'));
  t.after(() => fs.rm(root, { recursive: true, force: true }));
  const source = path.join(root, 'source');
  const target = path.join(root, 'target');
  await fs.mkdir(source, { recursive: true });
  await fs.mkdir(target, { recursive: true });
  await fs.writeFile(path.join(source, 'a.py'), 'print("remote")');
  await fs.writeFile(path.join(target, 'a.jpg'), 'local image');

  await assert.rejects(
    () => mergePlainCaptionDataset(source, target, { captionExtension: 'py', recaption: true }),
    /supported text caption extension/,
  );
});

test('plain remote caption merge only copies sidecars for known target media', async t => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'aitk-plain-caption-sidecar-'));
  t.after(() => fs.rm(root, { recursive: true, force: true }));
  const source = path.join(root, 'source');
  const target = path.join(root, 'target');
  await fs.mkdir(source, { recursive: true });
  await fs.mkdir(target, { recursive: true });
  await fs.writeFile(path.join(source, 'known.txt'), 'caption');
  await fs.writeFile(path.join(source, 'upper.txt'), 'uppercase extension caption');
  await fs.writeFile(path.join(source, 'orphan.txt'), 'orphan caption');
  await fs.writeFile(path.join(target, 'known.jpg'), 'local image');
  await fs.writeFile(path.join(target, 'upper.JPG'), 'local uppercase image');

  const result = await mergePlainCaptionDataset(source, target, { captionExtension: 'txt', recaption: true });
  assert.deepEqual(result, { copied: 2, skipped: 0 });
  assert.equal(await fs.readFile(path.join(target, 'known.txt'), 'utf8'), 'caption');
  assert.equal(await fs.readFile(path.join(target, 'upper.txt'), 'utf8'), 'uppercase extension caption');
  await assert.rejects(() => fs.stat(path.join(target, 'orphan.txt')));
});

test('target media extension matching is case-insensitive', () => {
  const targetRoot = path.join(os.tmpdir(), 'aitk-caption-case-sensitive-target');
  const originalStatSync = nodeFs.statSync;
  const originalReaddirSync = nodeFs.readdirSync;

  nodeFs.statSync = pathname => {
    if (path.resolve(String(pathname)) === path.join(targetRoot, 'IMG.JPG')) {
      return { isFile: () => true };
    }
    throw Object.assign(new Error('ENOENT'), { code: 'ENOENT' });
  };
  nodeFs.readdirSync = pathname => {
    if (path.resolve(String(pathname)) === targetRoot) {
      return [{ name: 'IMG.JPG' }];
    }
    throw Object.assign(new Error('ENOENT'), { code: 'ENOENT' });
  };

  try {
    assert.equal(hasMatchingTargetMediaFile(targetRoot, 'IMG.txt', '.txt'), true);
  } finally {
    nodeFs.statSync = originalStatSync;
    nodeFs.readdirSync = originalReaddirSync;
  }
});

test('remote caption dataset paths must stay inside the datasets root after realpath', async t => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'aitk-caption-root-'));
  t.after(() => fs.rm(root, { recursive: true, force: true }));
  const datasetsRoot = path.join(root, 'datasets');
  const dataset = path.join(datasetsRoot, 'cats');
  const outside = path.join(root, 'outside');
  await fs.mkdir(dataset, { recursive: true });
  await fs.mkdir(outside, { recursive: true });
  assert.equal(await resolveDatasetDirectoryInsideRoot(dataset, datasetsRoot), await fs.realpath(dataset));
  await assert.rejects(
    () => resolveDatasetDirectoryInsideRoot(outside, datasetsRoot),
    /inside the configured datasets folder/,
  );
  try {
    await fs.symlink(outside, path.join(datasetsRoot, 'outside-link'), process.platform === 'win32' ? 'junction' : 'dir');
  } catch (error) {
    if (['EPERM', 'EACCES'].includes(error.code)) {
      t.diagnostic('Symlink creation unavailable in this environment; direct escape checks passed.');
      return;
    }
    throw error;
  }
  await assert.rejects(
    () => resolveDatasetDirectoryInsideRoot(path.join(datasetsRoot, 'outside-link'), datasetsRoot),
    /inside the configured datasets folder/,
  );
});
