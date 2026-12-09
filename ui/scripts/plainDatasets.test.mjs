import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const {
  ENCRYPTED_DATASETS_REMOVED_CODE,
  OBSOLETE_ENCRYPTED_DATASET_MANIFEST,
  cleanDatasetName,
  computeDatasetContentDigest,
  findObsoleteEncryptedDatasetRoot,
  hasObsoleteEncryptedDatasetsInJobConfig,
  isObsoleteEncryptedDatasetFolder,
  listDatasetSummaries,
  resolveDatasetFolder,
  summarizePlainDatasetCaptions,
} = require('../dist/src/server/plainDatasets.js');

test('cleanDatasetName sanitizes names and resolveDatasetFolder rejects traversal and dot-directories', () => {
  assert.equal(cleanDatasetName('Portraits V1!'), 'portraits_v1');
  assert.equal(cleanDatasetName('...'), '');
  for (const invalid of ['', '.', '..', '../outside', 'nested/name', 'nested\\name', '.hidden']) {
    assert.throws(() => resolveDatasetFolder(os.tmpdir(), invalid));
  }
});

test('listDatasetSummaries summarizes plain datasets and excludes obsolete encrypted folders', async t => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'aitk-plain-datasets-'));
  t.after(() => fs.rm(root, { recursive: true, force: true }));

  const plain = path.join(root, 'portraits');
  await fs.mkdir(plain, { recursive: true });
  await fs.writeFile(path.join(plain, 'one.png'), 'img-1');
  await fs.writeFile(path.join(plain, 'one.json'), '{"general":"portrait"}');
  await fs.writeFile(path.join(plain, 'two.jpg'), 'img-2');

  const obsolete = path.join(root, 'legacy_locked');
  await fs.mkdir(obsolete, { recursive: true });
  await fs.writeFile(path.join(obsolete, OBSOLETE_ENCRYPTED_DATASET_MANIFEST), '{}');

  assert.equal(isObsoleteEncryptedDatasetFolder(obsolete), true);
  assert.equal(findObsoleteEncryptedDatasetRoot(path.join(obsolete, 'objects', 'a.bin')), path.resolve(obsolete));
  assert.equal(ENCRYPTED_DATASETS_REMOVED_CODE, 'ENCRYPTED_DATASETS_REMOVED');

  const summaries = await listDatasetSummaries(root);
  assert.equal(summaries.length, 1);
  assert.equal(summaries[0].name, 'portraits');
  assert.equal(summaries[0].itemCount, 2);
  assert.equal(summaries[0].captionedItemCount, 1);
  assert.equal(summaries[0].missingCaptionCount, 1);
  assert.equal(typeof summaries[0].contentDigest, 'string');
  assert.equal(summaries[0].contentDigest.length, 64);

  const captionSummary = summarizePlainDatasetCaptions(plain);
  assert.equal(captionSummary.itemCount, 2);
  assert.equal(captionSummary.captionedItemCount, 1);
  assert.equal(captionSummary.missingCaptionCount, 1);
});

test('computeDatasetContentDigest changes when captions or media bytes change without mtime reliance', async t => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'aitk-plain-digest-'));
  t.after(() => fs.rm(root, { recursive: true, force: true }));

  const alpha = path.join(root, 'alpha');
  const beta = path.join(root, 'beta');
  await fs.mkdir(alpha, { recursive: true });
  await fs.mkdir(beta, { recursive: true });
  await fs.writeFile(path.join(alpha, 'img.png'), 'same-image-bytes');
  await fs.writeFile(path.join(alpha, 'img.txt'), 'first caption');
  await fs.writeFile(path.join(beta, 'img.png'), 'same-image-bytes');
  await fs.writeFile(path.join(beta, 'img.txt'), 'first caption');

  const future = new Date(Date.now() + 120_000);
  await fs.utimes(path.join(beta, 'img.png'), future, future);
  await fs.utimes(path.join(beta, 'img.txt'), future, future);

  const digestAlpha = computeDatasetContentDigest(alpha);
  const digestBeta = computeDatasetContentDigest(beta);
  assert.equal(digestAlpha, digestBeta, 'ZIP extraction mtimes must not invalidate matching dataset snapshots');

  await fs.writeFile(path.join(beta, 'img.txt'), 'updated caption');
  const digestChanged = computeDatasetContentDigest(beta);
  assert.notEqual(digestAlpha, digestChanged);
});

test('hasObsoleteEncryptedDatasetsInJobConfig detects encrypted flags and obsolete folders', async t => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'aitk-plain-job-check-'));
  t.after(() => fs.rm(root, { recursive: true, force: true }));

  const plain = path.join(root, 'plain');
  const obsolete = path.join(root, 'obsolete');
  await fs.mkdir(plain, { recursive: true });
  await fs.mkdir(obsolete, { recursive: true });
  await fs.writeFile(path.join(obsolete, OBSOLETE_ENCRYPTED_DATASET_MANIFEST), '{}');

  assert.equal(
    await hasObsoleteEncryptedDatasetsInJobConfig({
      config: { process: [{ datasets: [{ folder_path: plain }] }] },
    }),
    false,
  );
  assert.equal(
    await hasObsoleteEncryptedDatasetsInJobConfig({
      config: { process: [{ datasets: [{ folder_path: plain, encrypted: true }] }] },
    }),
    true,
  );
  assert.equal(
    await hasObsoleteEncryptedDatasetsInJobConfig({
      config: { process: [{ datasets: [{ folder_path: obsolete }] }] },
    }),
    true,
  );
});
