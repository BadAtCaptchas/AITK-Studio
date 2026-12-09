import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import fsSync from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const {
  combineDatasets,
  datasetCombineRequestHasObsoleteEncryption,
} = require('../dist/src/server/datasetCombine.js');
const { OBSOLETE_ENCRYPTED_DATASET_MANIFEST } = require('../dist/src/server/plainDatasets.js');

async function makeRoot() {
  return fs.mkdtemp(path.join(os.tmpdir(), 'aitk-combine-test-'));
}

async function writePlainDataset(root, name, files) {
  const folder = path.join(root, name);
  await fs.mkdir(folder, { recursive: true });
  for (const file of files) {
    const filePath = path.join(folder, ...file.path.split('/'));
    await fs.mkdir(path.dirname(filePath), { recursive: true });
    await fs.writeFile(filePath, file.data ?? `media:${file.path}`);
    if (file.caption !== undefined) {
      const parsed = path.parse(filePath);
      const ext = file.captionExt ?? '.txt';
      await fs.writeFile(path.join(parsed.dir, `${parsed.name}${ext}`), file.caption);
    }
  }
  return folder;
}

test('datasetCombineRequestHasObsoleteEncryption detects retired encrypted fields before remote forwarding', () => {
  assert.equal(datasetCombineRequestHasObsoleteEncryption(null), false);
  assert.equal(datasetCombineRequestHasObsoleteEncryption({ sourceDatasets: ['plain'], outputName: 'combined' }), false);
  assert.equal(
    datasetCombineRequestHasObsoleteEncryption({
      sourceDatasets: ['locked'],
      outputName: 'combined',
      encryptedDatasetKeys: [{ datasetName: 'locked', keyB64: 'source-key' }],
    }),
    true,
  );
  assert.equal(
    datasetCombineRequestHasObsoleteEncryption({
      sourceDatasets: ['plain'],
      outputName: 'combined',
      outputEncrypted: true,
    }),
    true,
  );
});

test('combineDatasets combines plain datasets, preserves sidecar extensions (.json, .caption, .txt), and renames duplicate stems', async t => {
  const root = await makeRoot();
  t.after(() => fs.rm(root, { recursive: true, force: true }));

  await writePlainDataset(root, 'alpha', [
    { path: 'image.png', data: 'alpha-image', caption: '{"general":"ideogram"}', captionExt: '.json' },
    { path: 'same.jpg', data: 'alpha-same', caption: 'same alpha', captionExt: '.caption' },
  ]);
  await writePlainDataset(root, 'beta', [
    { path: 'nested/image.png', data: 'beta-image', caption: 'beta caption', captionExt: '.txt' },
    { path: 'same.png', data: 'beta-same', caption: '{"general":"beta"}', captionExt: '.json' },
  ]);
  await fs.mkdir(path.join(root, 'combined'));

  const result = await combineDatasets(root, {
    sourceDatasets: ['alpha', 'beta'],
    outputName: 'combined',
  });

  assert.equal(result.dataset.name, 'combined_2');
  const output = path.join(root, result.dataset.name);
  assert.deepEqual((await fs.readdir(output)).sort(), [
    'image.json',
    'image.png',
    'image_2.png',
    'image_2.txt',
    'same.caption',
    'same.jpg',
    'same_2.json',
    'same_2.png',
  ]);
  assert.equal(await fs.readFile(path.join(output, 'image.json'), 'utf8'), '{"general":"ideogram"}');
  assert.equal(await fs.readFile(path.join(output, 'image_2.txt'), 'utf8'), 'beta caption');
  assert.equal(await fs.readFile(path.join(output, 'same.caption'), 'utf8'), 'same alpha');
  assert.equal(await fs.readFile(path.join(output, 'same_2.json'), 'utf8'), '{"general":"beta"}');
});

test('obsolete encrypted requests or folders are rejected with ENCRYPTED_DATASETS_REMOVED without publishing partial output', async t => {
  const root = await makeRoot();
  t.after(() => fs.rm(root, { recursive: true, force: true }));

  await writePlainDataset(root, 'plain', [{ path: 'x.png', caption: 'ok' }]);
  const locked = await writePlainDataset(root, 'locked', [{ path: 'x.png' }]);
  await fs.writeFile(path.join(locked, OBSOLETE_ENCRYPTED_DATASET_MANIFEST), '{}');

  for (const request of [
    { sourceDatasets: ['plain', 'locked'], outputName: 'combined' },
    { sourceDatasets: ['plain'], outputName: 'combined', outputEncrypted: true },
    { sourceDatasets: ['plain'], outputName: 'combined', encryptedDatasetKeys: [{ datasetName: 'locked', keyB64: 'key' }] },
  ]) {
    await assert.rejects(
      combineDatasets(root, request),
      error => error.code === 'ENCRYPTED_DATASETS_REMOVED' && error.status === 410,
    );
  }
  assert.equal(fsSync.existsSync(path.join(root, 'combined')), false);
});
