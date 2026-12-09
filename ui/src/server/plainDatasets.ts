import { createHash } from 'crypto';
import fs from 'fs';
import fsp from 'fs/promises';
import path from 'path';
import { TOOLKIT_ROOT } from '../paths';
import type { DatasetSummary } from '../types';
import { parseRemoteDatasetRef } from '../utils/remoteDatasetRefs';
import { isFailedCaption } from '../utils/captionQuality';
import { isRecord } from './commandInput';
import { DATASET_CAPTION_SIDECAR_EXTENSIONS, readCaptionSidecar } from './captionFiles';
import { DATASET_MEDIA_EXTENSIONS } from './datasetImages';
import { isDatasetRootCaptionEntry } from './datasetRootCaption';

export const OBSOLETE_ENCRYPTED_DATASET_MANIFEST = '.aitk_encrypted_dataset.json';
export const ENCRYPTED_DATASETS_REMOVED_CODE = 'ENCRYPTED_DATASETS_REMOVED';
export const ENCRYPTED_DATASETS_REMOVED_MESSAGE = 'Encrypted datasets have been removed.';
export const DATASET_METADATA_FILE = '.aitk_dataset_metadata.json';

const DATASET_CONFIG_FIELDS = [
  'folder_path',
  'dataset_path',
  'control_path',
  'control_path_1',
  'control_path_2',
  'control_path_3',
  'mask_path',
  'unconditional_path',
  'inpaint_path',
  'clip_image_path',
] as const;

const MEDIA_EXTENSION_SET = new Set<string>(DATASET_MEDIA_EXTENSIONS);
const CAPTION_EXTENSION_SET = new Set<string>(DATASET_CAPTION_SIDECAR_EXTENSIONS);
const SKIPPED_DIGEST_DIRS = new Set(['_controls', '_latent_cache', '_clip_vision_cache', '_t_e_cache']);
const SAMPLE_HASH_BYTES = 4096;
const MAX_FULL_TEXT_HASH_BYTES = 4 * 1024 * 1024;
const DETECTED_CAPTION_MIN_MEDIA_COVERAGE = 0.5;
const DETECTED_CAPTION_MIN_CAPTION_SHARE = 0.8;

export type DatasetCaptionSummary = {
  itemCount: number;
  captionedItemCount: number;
  missingCaptionCount: number;
  detectedCaptionExt: string | null;
  captionExtensionCounts: Record<string, number>;
};

export type DatasetMetadata = {
  version: 1;
  importSourcePath?: string;
  importedAt?: string;
  updatedAt?: string;
};

function isPathInside(parent: string, child: string): boolean {
  const relative = path.relative(path.resolve(parent), path.resolve(child));
  return relative === '' || (!!relative && !relative.startsWith('..') && !path.isAbsolute(relative));
}

function safeIsFile(filePath: string): boolean {
  try {
    return fs.statSync(filePath).isFile();
  } catch {
    return false;
  }
}

function normalizeCaptionExtension(extension: string): string {
  return extension.replace(/^\.+/, '').toLowerCase();
}

function captionSidecars(mediaPath: string, datasetFolder: string): string[] {
  const parsed = path.parse(mediaPath);
  return DATASET_CAPTION_SIDECAR_EXTENSIONS.filter(captionExt => {
    const captionFileName = `${parsed.name}${captionExt}`;
    if (isDatasetRootCaptionEntry(datasetFolder, parsed.dir, captionFileName)) return false;
    return safeIsFile(path.join(parsed.dir, captionFileName));
  });
}

function detectDominantCaptionExt(
  summary: Pick<DatasetCaptionSummary, 'itemCount' | 'captionedItemCount' | 'captionExtensionCounts'>,
): string | null {
  let bestExtension = '';
  let bestCount = 0;

  for (const extension of DATASET_CAPTION_SIDECAR_EXTENSIONS) {
    const count = summary.captionExtensionCounts[extension] || 0;
    if (count > bestCount) {
      bestExtension = extension;
      bestCount = count;
    }
  }

  if (summary.itemCount === 0 || summary.captionedItemCount === 0 || bestCount === 0) return null;
  if (bestCount / summary.itemCount < DETECTED_CAPTION_MIN_MEDIA_COVERAGE) return null;
  if (bestCount / summary.captionedItemCount < DETECTED_CAPTION_MIN_CAPTION_SHARE) return null;

  return normalizeCaptionExtension(bestExtension);
}

export function summarizePlainDatasetCaptions(datasetFolder: string): DatasetCaptionSummary {
  const summary: DatasetCaptionSummary = {
    itemCount: 0,
    captionedItemCount: 0,
    missingCaptionCount: 0,
    detectedCaptionExt: null,
    captionExtensionCounts: {},
  };
  const stack = [datasetFolder];

  while (stack.length > 0) {
    const current = stack.pop()!;
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(current, { withFileTypes: true });
    } catch {
      continue;
    }

    for (const entry of entries) {
      if (entry.name.startsWith('.')) continue;
      const entryPath = path.join(current, entry.name);
      if (entry.isDirectory()) {
        if (entry.name !== '_controls') stack.push(entryPath);
        continue;
      }
      if (!entry.isFile() || !MEDIA_EXTENSION_SET.has(path.extname(entry.name).toLowerCase())) continue;

      summary.itemCount += 1;
      const sidecars = captionSidecars(entryPath, datasetFolder);
      const hasUsableCaption = sidecars.length > 0 && !isFailedCaption(readCaptionSidecar(entryPath));
      if (hasUsableCaption) {
        summary.captionedItemCount += 1;
        for (const extension of sidecars) {
          summary.captionExtensionCounts[extension] = (summary.captionExtensionCounts[extension] || 0) + 1;
        }
      } else {
        summary.missingCaptionCount += 1;
      }
    }
  }

  summary.detectedCaptionExt = detectDominantCaptionExt(summary);
  return summary;
}

function updateHashWithFileSample(hash: ReturnType<typeof createHash>, filePath: string, size: number, fullRead: boolean): void {
  if (size <= 0) return;
  let fd: number | null = null;
  try {
    fd = fs.openSync(filePath, 'r');
    if (fullRead && size <= MAX_FULL_TEXT_HASH_BYTES) {
      const buffer = Buffer.allocUnsafe(size);
      const bytesRead = fs.readSync(fd, buffer, 0, size, 0);
      hash.update(buffer.subarray(0, bytesRead));
      return;
    }
    if (size <= SAMPLE_HASH_BYTES * 2) {
      const buffer = Buffer.allocUnsafe(size);
      const bytesRead = fs.readSync(fd, buffer, 0, size, 0);
      hash.update(buffer.subarray(0, bytesRead));
      return;
    }
    const head = Buffer.allocUnsafe(SAMPLE_HASH_BYTES);
    const tail = Buffer.allocUnsafe(SAMPLE_HASH_BYTES);
    const headRead = fs.readSync(fd, head, 0, SAMPLE_HASH_BYTES, 0);
    const tailRead = fs.readSync(fd, tail, 0, SAMPLE_HASH_BYTES, size - SAMPLE_HASH_BYTES);
    hash.update(head.subarray(0, headRead));
    hash.update(tail.subarray(0, tailRead));
  } catch {
    // Ignore transient unreadable files during summary digest scan.
  } finally {
    if (fd !== null) {
      try {
        fs.closeSync(fd);
      } catch {
        // Ignore close errors.
      }
    }
  }
}

export function computeDatasetContentDigest(datasetFolder: string): string {
  const root = path.resolve(datasetFolder);
  const collected: Array<{ relPosix: string; absPath: string; size: number; fullText: boolean }> = [];
  const stack = [root];

  while (stack.length > 0) {
    const current = stack.pop()!;
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(current, { withFileTypes: true });
    } catch {
      continue;
    }

    for (const entry of entries) {
      const isLayersDir = current === root && entry.isDirectory() && entry.name === '.layers';
      if (entry.name.startsWith('.') && !isLayersDir) continue;
      const entryPath = path.join(current, entry.name);
      if (entry.isDirectory()) {
        if (!SKIPPED_DIGEST_DIRS.has(entry.name)) {
          stack.push(entryPath);
        }
        continue;
      }
      if (!entry.isFile()) continue;

      const ext = path.extname(entry.name).toLowerCase();
      const relPosix = path.relative(root, entryPath).split(path.sep).join('/');
      const isLayerManifest = relPosix.startsWith('.layers/') && entry.name === 'manifest.json';
      const isCaptionOrRoot = CAPTION_EXTENSION_SET.has(ext) || isDatasetRootCaptionEntry(root, current, entry.name);
      const isMedia = MEDIA_EXTENSION_SET.has(ext);
      if (!isMedia && !isCaptionOrRoot && !isLayerManifest) continue;

      let stat: fs.Stats;
      try {
        stat = fs.statSync(entryPath);
      } catch {
        continue;
      }
      collected.push({
        relPosix,
        absPath: entryPath,
        size: stat.size,
        fullText: isCaptionOrRoot || isLayerManifest,
      });
    }
  }

  collected.sort((a, b) => (a.relPosix < b.relPosix ? -1 : a.relPosix > b.relPosix ? 1 : 0));
  const hash = createHash('sha256');
  hash.update('aitk-dataset-digest:v1\0');
  for (const item of collected) {
    hash.update(`${item.relPosix}\0${item.size}\0`);
    updateHashWithFileSample(hash, item.absPath, item.size, item.fullText);
    hash.update('\0');
  }
  return hash.digest('hex');
}

export function cleanDatasetName(name: string): string {
  return name
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
}

export function obsoleteEncryptedManifestPath(datasetFolder: string): string {
  return path.join(datasetFolder, OBSOLETE_ENCRYPTED_DATASET_MANIFEST);
}

export function isObsoleteEncryptedDatasetFolder(datasetFolder: string): boolean {
  return fs.existsSync(obsoleteEncryptedManifestPath(datasetFolder));
}

export function findObsoleteEncryptedDatasetRoot(filePath: string, datasetsRoot?: string): string | null {
  const root = datasetsRoot ? path.resolve(datasetsRoot) : null;
  let current = path.resolve(filePath);
  if (root && !isPathInside(root, current)) return null;
  if (fs.existsSync(current) && safeIsFile(current)) {
    current = path.dirname(current);
  }

  while (!root || isPathInside(root, current)) {
    if (isObsoleteEncryptedDatasetFolder(current)) return current;
    const next = path.dirname(current);
    if (next === current) break;
    current = next;
  }
  return null;
}

export function datasetMetadataPath(datasetFolder: string): string {
  return path.join(datasetFolder, DATASET_METADATA_FILE);
}

function normalizeMetadataPath(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  if (!trimmed || trimmed.length > 2048) return null;
  return trimmed;
}

function readDatasetMetadataSync(datasetFolder: string): DatasetMetadata | null {
  const metadataPath = datasetMetadataPath(datasetFolder);
  if (!fs.existsSync(metadataPath)) return null;
  try {
    const parsed: unknown = JSON.parse(fs.readFileSync(metadataPath, 'utf-8'));
    if (!isRecord(parsed) || parsed.version !== 1) return null;
    const importSourcePath = normalizeMetadataPath(parsed.importSourcePath);
    return {
      version: 1,
      ...(importSourcePath ? { importSourcePath } : {}),
      ...(typeof parsed.importedAt === 'string' ? { importedAt: parsed.importedAt } : {}),
      ...(typeof parsed.updatedAt === 'string' ? { updatedAt: parsed.updatedAt } : {}),
    };
  } catch {
    return null;
  }
}

export async function writeDatasetImportMetadata(
  datasetFolder: string,
  importSourcePath: unknown,
): Promise<DatasetMetadata | null> {
  const normalizedSourcePath = normalizeMetadataPath(importSourcePath);
  if (!normalizedSourcePath) return null;
  const metadataPath = datasetMetadataPath(datasetFolder);
  const existing = readDatasetMetadataSync(datasetFolder);
  const now = new Date().toISOString();
  const metadata: DatasetMetadata = {
    version: 1,
    importSourcePath: normalizedSourcePath,
    importedAt: existing?.importedAt || now,
    updatedAt: now,
  };
  await fsp.writeFile(metadataPath, JSON.stringify(metadata, null, 2), 'utf-8');
  return metadata;
}

export function resolveConfigPath(value: string): string {
  return path.isAbsolute(value) ? path.resolve(value) : path.resolve(TOOLKIT_ROOT, value);
}

export function resolveDatasetFolder(datasetsRoot: string, datasetName: string): string {
  if (typeof datasetName !== 'string' || !datasetName.trim() || /[\\/]/.test(datasetName) || datasetName.startsWith('.')) {
    throw new Error('Invalid dataset name');
  }
  const root = path.resolve(datasetsRoot);
  const folder = path.resolve(root, datasetName);
  if (!isPathInside(root, folder) || folder === root) {
    throw new Error('Invalid dataset name');
  }
  return folder;
}

export async function listDatasetSummaries(
  datasetsRoot: string,
  options: { createIfMissing?: boolean } = {},
): Promise<DatasetSummary[]> {
  if (!fs.existsSync(datasetsRoot)) {
    if (options.createIfMissing === false) return [];
    await fsp.mkdir(datasetsRoot, { recursive: true });
  }
  const entries = await fsp.readdir(datasetsRoot, { withFileTypes: true });
  return entries
    .filter(entry => entry.isDirectory() && !entry.name.startsWith('.'))
    .flatMap(entry => {
      const datasetFolder = path.join(datasetsRoot, entry.name);
      if (isObsoleteEncryptedDatasetFolder(datasetFolder)) {
        return [];
      }
      const metadata = readDatasetMetadataSync(datasetFolder);
      const captionSummary = summarizePlainDatasetCaptions(datasetFolder);
      const contentDigest = computeDatasetContentDigest(datasetFolder);
      return [
        {
          name: entry.name,
          itemCount: captionSummary.itemCount,
          captionedItemCount: captionSummary.captionedItemCount,
          missingCaptionCount: captionSummary.missingCaptionCount,
          detectedCaptionExt: captionSummary.detectedCaptionExt,
          contentDigest,
          source: 'local' as const,
          worker_id: 'local',
          worker_name: 'Local',
          ref: `aitk-dataset://local/${encodeURIComponent(entry.name)}`,
          path: datasetFolder,
          importSourcePath: metadata?.importSourcePath || null,
        } satisfies DatasetSummary,
      ];
    })
    .sort((a, b) => a.name.localeCompare(b.name));
}

function collectConfigPathValues(jobConfig: unknown): string[] {
  const values: string[] = [];
  if (!isRecord(jobConfig) || !isRecord(jobConfig.config) || !Array.isArray(jobConfig.config.process)) {
    return values;
  }

  for (const processConfig of jobConfig.config.process) {
    if (!isRecord(processConfig)) continue;
    const datasets = Array.isArray(processConfig.datasets) ? processConfig.datasets : [];
    for (const dataset of datasets) {
      if (!isRecord(dataset)) continue;
      for (const field of DATASET_CONFIG_FIELDS) {
        const value = dataset[field];
        if (typeof value === 'string' && value.trim()) {
          values.push(value);
        } else if (Array.isArray(value)) {
          for (const item of value) {
            if (typeof item === 'string' && item.trim()) values.push(item);
          }
        }
      }
    }

    if (isRecord(processConfig.caption) && typeof processConfig.caption.path_to_caption === 'string') {
      const captionPath = processConfig.caption.path_to_caption.trim();
      if (captionPath) values.push(captionPath);
    }
  }

  return values;
}

export async function hasObsoleteEncryptedDatasetsInJobConfig(jobConfig: unknown): Promise<boolean> {
  if (isRecord(jobConfig) && isRecord(jobConfig.config) && Array.isArray(jobConfig.config.process)) {
    for (const processConfig of jobConfig.config.process) {
      if (!isRecord(processConfig) || !Array.isArray(processConfig.datasets)) continue;
      for (const dataset of processConfig.datasets) {
        if (isRecord(dataset) && dataset.encrypted === true) return true;
      }
    }
  }

  for (const value of collectConfigPathValues(jobConfig)) {
    if (parseRemoteDatasetRef(value) || /^[a-z][a-z0-9+.-]*:\/\//i.test(value)) continue;
    const resolved = resolveConfigPath(value);
    const canonical = await fsp.realpath(resolved).catch(() => resolved);
    if (findObsoleteEncryptedDatasetRoot(canonical)) {
      return true;
    }
  }

  return false;
}
