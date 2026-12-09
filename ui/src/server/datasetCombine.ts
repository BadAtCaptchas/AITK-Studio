import crypto from 'crypto';
import fs from 'fs';
import fsp from 'fs/promises';
import path from 'path';
import type { LayeredImageManifest } from '../domain/layeredImages';
import type { DatasetSummary } from '../types';
import { DATASET_CAPTION_SIDECAR_EXTENSIONS, findExistingCaptionSidecarAsync } from './captionFiles';
import { DATASET_MEDIA_EXTENSIONS } from './datasetImages';
import { invalidateDatasetListingForPath } from './datasetListing';
import { isDatasetRootCaptionEntry } from './datasetRootCaption';
import { copyLayeredImage, listLayeredImages } from './layeredImages';
import { pendingLayeredImagePathsAsync } from './layeredPublication';
import {
  cleanDatasetName,
  computeDatasetContentDigest,
  ENCRYPTED_DATASETS_REMOVED_CODE,
  ENCRYPTED_DATASETS_REMOVED_MESSAGE,
  isObsoleteEncryptedDatasetFolder,
  resolveDatasetFolder,
  summarizePlainDatasetCaptions,
} from './plainDatasets';
import { publishDatasetDirectory } from './publishDatasetDirectory';

const MEDIA_EXTENSIONS = new Set<string>(DATASET_MEDIA_EXTENSIONS);
const VALID_SIDECAR_EXTENSIONS = new Set<string>(DATASET_CAPTION_SIDECAR_EXTENSIONS);
const SKIPPED_DIR_NAMES = new Set(['_controls', '_latent_cache', '_clip_vision_cache', '_t_e_cache']);

export type DatasetCombineRequest = {
  sourceDatasets: string[];
  outputName: string;
  outputEncrypted?: unknown;
  encryptedDatasetKeys?: unknown;
  outputEncryptedManifest?: unknown;
  outputKeyB64?: unknown;
};

export type DatasetCombineResult = {
  dataset: DatasetSummary;
  sourceCount: number;
  itemCount: number;
  renamed: boolean;
};

type SourceContext = { name: string; folder: string };

type PlainMediaSource = {
  type: 'plain';
  mediaPath: string;
  mediaName: string;
  captionPath?: string;
  datasetFolder: string;
  layered?: LayeredImageManifest;
};

type AllocatedName = {
  mediaName: string;
  captionName: string;
};

export class DatasetCombineError extends Error {
  status: number;
  code?: string;

  constructor(message: string, status = 400, code?: string) {
    super(message);
    this.name = 'DatasetCombineError';
    this.status = status;
    if (code) this.code = code;
  }
}

function isPathInside(parent: string, child: string): boolean {
  const relative = path.relative(path.resolve(parent), path.resolve(child));
  return relative === '' || (!!relative && !relative.startsWith('..') && !path.isAbsolute(relative));
}

function randomId(bytes = 16): string {
  return crypto.randomBytes(bytes).toString('base64url');
}

function sanitizeFileName(fileName: string, fallbackExt = '.bin'): string {
  const parsed = path.parse(path.basename(fileName || ''));
  const ext = parsed.ext && /^\.[a-zA-Z0-9_-]+$/.test(parsed.ext) ? parsed.ext.toLowerCase() : fallbackExt;
  const stem = (parsed.name || 'item')
    .replace(/[<>:"/\\|?*\x00-\x1f]/g, '_')
    .replace(/\s+/g, '_')
    .replace(/^\.+/, '')
    .slice(0, 100);
  return `${stem || 'item'}${ext}`;
}

function normalizeCaptionSidecarExt(captionPath?: string): string {
  if (!captionPath) return '.txt';
  const ext = path.extname(captionPath).toLowerCase();
  return VALID_SIDECAR_EXTENSIONS.has(ext) ? ext : '.txt';
}

class UniqueNameAllocator {
  private usedStems = new Set<string>();

  allocate(fileName: string, fallbackExt = '.bin', captionExt = '.txt'): AllocatedName {
    const safeName = sanitizeFileName(fileName, fallbackExt);
    const parsed = path.parse(safeName);
    const baseStem = parsed.name || 'item';
    const ext = parsed.ext || fallbackExt;
    const normalizedCaptionExt = VALID_SIDECAR_EXTENSIONS.has(captionExt) ? captionExt : '.txt';
    let candidateStem = baseStem;
    let suffix = 2;

    while (this.usedStems.has(candidateStem.toLowerCase())) {
      candidateStem = `${baseStem}_${suffix}`;
      suffix += 1;
    }

    this.usedStems.add(candidateStem.toLowerCase());
    return {
      mediaName: `${candidateStem}${ext}`,
      captionName: `${candidateStem}${normalizedCaptionExt}`,
    };
  }
}

function normalizeSourceNames(sourceDatasets: unknown): string[] {
  if (!Array.isArray(sourceDatasets)) {
    throw new DatasetCombineError('sourceDatasets must be an array');
  }

  const names = sourceDatasets
    .map(value => (typeof value === 'string' ? value.trim() : ''))
    .filter(Boolean);
  const unique = Array.from(new Set(names));
  if (unique.length < 2) {
    throw new DatasetCombineError('Select at least two datasets to combine');
  }
  return unique;
}

export function datasetCombineRequestHasObsoleteEncryption(request: unknown): boolean {
  if (!request || typeof request !== 'object' || Array.isArray(request)) return false;
  const candidate = request as DatasetCombineRequest;
  return Boolean(
    candidate.outputEncrypted ||
      candidate.outputEncryptedManifest ||
      candidate.outputKeyB64 ||
      (Array.isArray(candidate.encryptedDatasetKeys) && candidate.encryptedDatasetKeys.length > 0),
  );
}

async function resolveSources(datasetsRoot: string, sourceNames: string[]): Promise<SourceContext[]> {
  const sources: SourceContext[] = [];
  for (const name of sourceNames) {
    let folder: string;
    try {
      folder = resolveDatasetFolder(datasetsRoot, name);
    } catch {
      throw new DatasetCombineError(`Invalid dataset name: ${name}`, 400);
    }
    if (!fs.existsSync(folder) || !fs.statSync(folder).isDirectory()) {
      throw new DatasetCombineError(`Dataset not found: ${name}`, 404);
    }
    if (isObsoleteEncryptedDatasetFolder(folder)) {
      throw new DatasetCombineError(
        `${ENCRYPTED_DATASETS_REMOVED_CODE}: ${ENCRYPTED_DATASETS_REMOVED_MESSAGE}`,
        410,
        ENCRYPTED_DATASETS_REMOVED_CODE,
      );
    }
    sources.push({ name, folder });
  }
  return sources;
}

async function listPlainMediaSources(datasetFolder: string): Promise<PlainMediaSource[]> {
  const root = path.resolve(datasetFolder);
  const pendingBefore = await pendingLayeredImagePathsAsync(root);
  const results: PlainMediaSource[] = [];
  const groups = new Map((await listLayeredImages(root)).map(group => [path.resolve(root, group.composite), group]));

  async function walk(current: string): Promise<void> {
    const entries = await fsp.readdir(current, { withFileTypes: true });
    entries.sort((a, b) => a.name.localeCompare(b.name));

    for (const entry of entries) {
      if (entry.name.startsWith('.')) continue;
      const absolutePath = path.resolve(current, entry.name);
      if (entry.isDirectory()) {
        if (SKIPPED_DIR_NAMES.has(entry.name)) continue;
        await walk(absolutePath);
        continue;
      }
      if (!entry.isFile()) continue;
      if (pendingBefore.has(absolutePath)) continue;
      const ext = path.extname(entry.name).toLowerCase();
      if (!MEDIA_EXTENSIONS.has(ext)) continue;

      const existingSidecar = await findExistingCaptionSidecarAsync(absolutePath);
      const captionPath =
        existingSidecar &&
        isPathInside(root, existingSidecar) &&
        !isDatasetRootCaptionEntry(root, path.dirname(existingSidecar), path.basename(existingSidecar))
          ? existingSidecar
          : undefined;

      results.push({
        type: 'plain',
        mediaPath: absolutePath,
        mediaName: entry.name,
        datasetFolder: root,
        layered: groups.get(absolutePath),
        captionPath,
      });
    }
  }

  await walk(root);
  const pendingAfter = await pendingLayeredImagePathsAsync(root);
  return pendingAfter.size > 0 ? results.filter(item => !pendingAfter.has(item.mediaPath)) : results;
}

async function collectMediaSources(sources: SourceContext[]): Promise<PlainMediaSource[]> {
  const items: PlainMediaSource[] = [];
  for (const source of sources) {
    items.push(...(await listPlainMediaSources(source.folder)));
  }
  return items;
}

async function writePlainOutput(outputFolder: string, mediaSources: PlainMediaSource[]): Promise<number> {
  const allocator = new UniqueNameAllocator();
  let itemCount = 0;

  for (const source of mediaSources) {
    const captionExt = normalizeCaptionSidecarExt(source.captionPath);
    const names = allocator.allocate(
      source.mediaName,
      path.extname(source.mediaName).toLowerCase() || '.bin',
      captionExt,
    );
    if (source.layered) {
      await copyLayeredImage(source.datasetFolder, source.layered, outputFolder, names.mediaName);
      itemCount += 1;
      continue;
    }
    const targetMediaPath = path.join(outputFolder, names.mediaName);
    const targetCaptionPath = path.join(outputFolder, names.captionName);

    await fsp.copyFile(source.mediaPath, targetMediaPath, fs.constants.COPYFILE_EXCL);
    const caption = source.captionPath ? await fsp.readFile(source.captionPath) : null;
    if (caption !== null) {
      await fsp.writeFile(targetCaptionPath, caption, { flag: 'wx' });
    }
    itemCount += 1;
  }

  return itemCount;
}

function nextDatasetPath(datasetsRoot: string, requestedName: string) {
  const outputName = cleanDatasetName(requestedName || '');
  if (!outputName) {
    throw new DatasetCombineError('Output dataset name is required');
  }

  const root = path.resolve(datasetsRoot);
  let candidateName = outputName;
  let candidatePath = resolveDatasetFolder(root, candidateName);
  let suffix = 2;
  while (fs.existsSync(candidatePath)) {
    candidateName = `${outputName}_${suffix}`;
    candidatePath = resolveDatasetFolder(root, candidateName);
    suffix += 1;
  }
  return { requestedName: outputName, finalName: candidateName, finalPath: candidatePath };
}

export async function combineDatasets(
  datasetsRoot: string,
  request: DatasetCombineRequest,
): Promise<DatasetCombineResult> {
  if (datasetCombineRequestHasObsoleteEncryption(request)) {
    throw new DatasetCombineError(
      `${ENCRYPTED_DATASETS_REMOVED_CODE}: ${ENCRYPTED_DATASETS_REMOVED_MESSAGE}`,
      410,
      ENCRYPTED_DATASETS_REMOVED_CODE,
    );
  }

  const root = path.resolve(datasetsRoot);
  await fsp.mkdir(root, { recursive: true });

  const sourceNames = normalizeSourceNames(request.sourceDatasets);
  const sources = await resolveSources(root, sourceNames);
  const mediaSources = await collectMediaSources(sources);
  if (mediaSources.length === 0) {
    throw new DatasetCombineError('No supported media files were found in the selected datasets', 404);
  }

  const { requestedName, finalName, finalPath } = nextDatasetPath(root, request.outputName);
  const tempPath = path.join(root, `.aitk-dataset-combine-${Date.now()}-${randomId(8)}`);

  try {
    await fsp.mkdir(tempPath, { recursive: false });
    const itemCount = await writePlainOutput(tempPath, mediaSources);

    if (fs.existsSync(finalPath)) {
      throw new DatasetCombineError('Output dataset already exists', 409);
    }
    await publishDatasetDirectory(tempPath, finalPath);
    invalidateDatasetListingForPath(finalPath);
    const captionSummary = summarizePlainDatasetCaptions(finalPath);

    return {
      dataset: {
        name: finalName,
        itemCount,
        captionedItemCount: captionSummary.captionedItemCount,
        missingCaptionCount: captionSummary.missingCaptionCount,
        detectedCaptionExt: captionSummary.detectedCaptionExt,
        contentDigest: computeDatasetContentDigest(finalPath),
        source: 'local',
        worker_id: 'local',
        worker_name: 'Local',
        ref: `aitk-dataset://local/${encodeURIComponent(finalName)}`,
        path: finalPath,
      },
      sourceCount: sources.length,
      itemCount,
      renamed: requestedName !== finalName,
    };
  } catch (error) {
    await fsp.rm(tempPath, { recursive: true, force: true }).catch(() => undefined);
    throw error;
  }
}

export function isDatasetCombineError(error: unknown): error is DatasetCombineError {
  return error instanceof DatasetCombineError;
}
