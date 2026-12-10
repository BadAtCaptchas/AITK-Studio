import fs from 'fs';
import fsp from 'fs/promises';
import path from 'path';
import { isLayeredImageAssetPath } from '../domain/layeredImages';
import {
  captionMatchesKeywords,
  parseCaptionKeywordQuery,
  removeCaptionKeywords,
  type CaptionKeywordMatchMode,
} from '../utils/captionKeywordSearch';
import { parseRemoteDatasetAssetRef } from '../utils/remoteDatasetRefs';
import {
  DATASET_CAPTION_SIDECAR_EXTENSIONS,
  DATASET_TEXT_CAPTION_EXTENSIONS,
  captionSidecarPath,
  deleteCaptionSidecarsAsync,
  findExistingCaptionSidecarAsync,
  readCaptionSidecarAsync,
} from './captionFiles';
import { DATASET_MEDIA_EXTENSIONS } from './datasetImages';
import { invalidateDatasetListingForPath } from './datasetListing';
import { DatasetMutationPathError, resolveDatasetMutationPath } from './datasetMutationPaths';
import {
  copyLayeredImage,
  deleteLayeredImage,
  deleteLayeredImageForPath,
  findLayeredImageForPath,
} from './layeredImages';
import {
  ENCRYPTED_DATASETS_REMOVED_MESSAGE,
  cleanDatasetName,
  isObsoleteEncryptedDatasetFolder,
  resolveDatasetFolder,
} from './plainDatasets';

export type DatasetCaptionBulkAction = 'delete' | 'move' | 'remove_words';

export type DatasetCaptionBulkRequest = {
  datasetName: string;
  action: DatasetCaptionBulkAction;
  imgPaths: string[];
  query: string;
  matchMode?: CaptionKeywordMatchMode;
  destinationName?: string;
};

export type DatasetCaptionBulkResult = {
  action: DatasetCaptionBulkAction;
  found: number;
  affected: number;
  deleted?: number;
  moved?: number;
  updated?: number;
  removedWords?: number;
  destinationName?: string;
  updatedCaptions?: Record<string, string>;
  removedPaths?: string[];
};

export class DatasetCaptionBulkError extends Error {
  status: number;

  constructor(message: string, status = 400) {
    super(message);
    this.name = 'DatasetCaptionBulkError';
    this.status = status;
  }
}

const MEDIA_EXTENSIONS = new Set<string>([
  ...DATASET_MEDIA_EXTENSIONS,
  ...DATASET_TEXT_CAPTION_EXTENSIONS,
]);

type ResolvedMedia = {
  requestedPath: string;
  canonicalPath: string;
  caption: string;
};

function normalizeMatchMode(value: unknown): CaptionKeywordMatchMode {
  return value === 'partial' ? 'partial' : 'whole-word';
}

function ensureAction(value: unknown): DatasetCaptionBulkAction {
  if (value === 'delete' || value === 'move' || value === 'remove_words') return value;
  throw new DatasetCaptionBulkError('Invalid bulk caption action');
}

function ensureImgPaths(value: unknown): string[] {
  if (!Array.isArray(value)) throw new DatasetCaptionBulkError('imgPaths must be an array');
  const paths = value.filter((item): item is string => typeof item === 'string' && item.trim().length > 0);
  if (paths.length === 0) throw new DatasetCaptionBulkError('No images were selected');
  return Array.from(new Set(paths));
}

async function assertSafeExistingSidecars(canonicalDatasetFolder: string, canonicalMediaPath: string): Promise<string[]> {
  if (DATASET_TEXT_CAPTION_EXTENSIONS.includes(path.extname(canonicalMediaPath).toLowerCase())) return [];
  const sidecars: string[] = [];
  for (const extension of DATASET_CAPTION_SIDECAR_EXTENSIONS) {
    const candidate = captionSidecarPath(canonicalMediaPath, extension);
    const lstat = await fsp.lstat(candidate).catch(error => {
      if (error && typeof error === 'object' && 'code' in error && error.code === 'ENOENT') return null;
      throw error;
    });
    if (!lstat) continue;
    if (lstat.isSymbolicLink()) {
      throw new DatasetCaptionBulkError('Invalid caption sidecar path');
    }
    const resolved = await resolveDatasetMutationPath(canonicalDatasetFolder, candidate);
    if (lstat.isFile()) {
      sidecars.push(resolved.canonicalPath);
    }
  }
  return sidecars;
}

async function resolveMediaPaths(
  datasetsRoot: string,
  datasetFolder: string,
  imgPaths: string[],
): Promise<Array<{ requestedPath: string; canonicalPath: string }>> {
  let canonicalDatasetFolder: string;
  try {
    canonicalDatasetFolder = (await resolveDatasetMutationPath(datasetsRoot, datasetFolder)).canonicalPath;
  } catch {
    throw new DatasetCaptionBulkError('Invalid dataset path');
  }

  const results: Array<{ requestedPath: string; canonicalPath: string }> = [];
  for (const imgPath of imgPaths) {
    const resolvedInput = path.resolve(imgPath);
    if (isLayeredImageAssetPath(path.relative(path.resolve(datasetFolder), resolvedInput))) {
      throw new DatasetCaptionBulkError('Select the layered document composite instead of an individual layer');
    }
    let mutationTarget: { canonicalRoot: string; canonicalPath: string; entryPath: string };
    try {
      mutationTarget = await resolveDatasetMutationPath(canonicalDatasetFolder, resolvedInput);
    } catch (error) {
      if (error instanceof DatasetMutationPathError) {
        throw new DatasetCaptionBulkError('Invalid image path');
      }
      if (error && typeof error === 'object' && 'code' in error && error.code === 'ENOENT') {
        throw new DatasetCaptionBulkError('Dataset item does not exist', 404);
      }
      throw error;
    }

    const entryStat = await fsp.lstat(mutationTarget.entryPath).catch(() => null);
    if (!entryStat || entryStat.isSymbolicLink() || !entryStat.isFile()) {
      throw new DatasetCaptionBulkError(entryStat?.isSymbolicLink() ? 'Invalid image path' : 'Dataset item does not exist', entryStat?.isSymbolicLink() ? 400 : 404);
    }
    if (isLayeredImageAssetPath(path.relative(canonicalDatasetFolder, mutationTarget.canonicalPath))) {
      throw new DatasetCaptionBulkError('Select the layered document composite instead of an individual layer');
    }
    const ext = path.extname(mutationTarget.canonicalPath).toLowerCase();
    if (!MEDIA_EXTENSIONS.has(ext)) {
      throw new DatasetCaptionBulkError('Unsupported dataset item path');
    }
    await assertSafeExistingSidecars(canonicalDatasetFolder, mutationTarget.canonicalPath);
    results.push({ requestedPath: resolvedInput, canonicalPath: mutationTarget.canonicalPath });
  }
  return results;
}

function uniqueDatasetDestination(datasetsRoot: string, requestedName: string) {
  const baseName = cleanDatasetName(requestedName || '');
  if (!baseName) throw new DatasetCaptionBulkError('Destination dataset name is required');
  let finalName = baseName;
  let finalPath = resolveDatasetFolder(datasetsRoot, finalName);
  let counter = 2;
  while (fs.existsSync(finalPath)) {
    finalName = `${baseName}_${counter}`;
    finalPath = resolveDatasetFolder(datasetsRoot, finalName);
    counter += 1;
  }
  return { finalName, finalPath };
}

function uniqueDestinationMediaPath(destinationFolder: string, mediaPath: string, usedStems: Set<string>) {
  const parsed = path.parse(path.basename(mediaPath));
  const safeStem =
    (parsed.name || 'item')
      .replace(/[<>:"/\\|?*\x00-\x1f]/g, '_')
      .replace(/\s+/g, '_')
      .replace(/^\.+/, '')
      .slice(0, 100) || 'item';
  const ext = parsed.ext.toLowerCase() || '.bin';
  let stem = safeStem;
  let counter = 2;
  while (usedStems.has(stem.toLowerCase()) || fs.existsSync(path.join(destinationFolder, `${stem}${ext}`))) {
    stem = `${safeStem}_${counter}`;
    counter += 1;
  }
  usedStems.add(stem.toLowerCase());
  return path.join(destinationFolder, `${stem}${ext}`);
}

function defaultMoveName(datasetName: string) {
  return `${datasetName}_matches`;
}

async function matchedMedia(
  mediaItems: Array<{ requestedPath: string; canonicalPath: string }>,
  terms: string[],
  matchMode: CaptionKeywordMatchMode,
): Promise<ResolvedMedia[]> {
  const matched: ResolvedMedia[] = [];
  for (const item of mediaItems) {
    const caption = await readCaptionSidecarAsync(item.canonicalPath);
    if (captionMatchesKeywords(caption, terms, matchMode)) {
      matched.push({ requestedPath: item.requestedPath, canonicalPath: item.canonicalPath, caption });
    }
  }
  return matched;
}

async function performDelete(matched: ResolvedMedia[], datasetsRoot: string) {
  let deleted = 0;
  const removedPaths: string[] = [];
  for (const item of matched) {
    if (!(await deleteLayeredImageForPath(item.canonicalPath, datasetsRoot))) {
      await fsp.unlink(item.canonicalPath);
    }
    if (!DATASET_TEXT_CAPTION_EXTENSIONS.includes(path.extname(item.canonicalPath).toLowerCase())) {
      await deleteCaptionSidecarsAsync(item.canonicalPath);
    }
    invalidateDatasetListingForPath(item.canonicalPath);
    deleted += 1;
    removedPaths.push(item.requestedPath);
  }
  return { deleted, removedPaths };
}

async function performMove(
  datasetsRoot: string,
  canonicalDatasetFolder: string,
  request: DatasetCaptionBulkRequest,
  matched: ResolvedMedia[],
) {
  const destination = uniqueDatasetDestination(
    datasetsRoot,
    request.destinationName?.trim() || defaultMoveName(request.datasetName),
  );
  const resolvedDest = await resolveDatasetMutationPath(datasetsRoot, destination.finalPath, { allowMissingLeaf: true });
  await fsp.mkdir(resolvedDest.entryPath, { recursive: false });

  const usedStems = new Set<string>();
  let moved = 0;
  const removedPaths: string[] = [];
  for (const item of matched) {
    const targetMediaPath = uniqueDestinationMediaPath(resolvedDest.entryPath, item.canonicalPath, usedStems);
    const layered = await findLayeredImageForPath(item.canonicalPath, datasetsRoot);
    if (layered) {
      await copyLayeredImage(layered.root, layered.manifest, resolvedDest.entryPath, path.basename(targetMediaPath));
      await deleteLayeredImage(layered.root, layered.manifest);
      invalidateDatasetListingForPath(item.canonicalPath);
      moved += 1;
      removedPaths.push(item.requestedPath);
      continue;
    }
    const sidecars = await assertSafeExistingSidecars(canonicalDatasetFolder, item.canonicalPath);
    await fsp.rename(item.canonicalPath, targetMediaPath);
    for (const sidecar of sidecars) {
      const ext = path.extname(sidecar).toLowerCase();
      await fsp.rename(sidecar, captionSidecarPath(targetMediaPath, ext));
    }
    invalidateDatasetListingForPath(item.canonicalPath);
    moved += 1;
    removedPaths.push(item.requestedPath);
  }
  invalidateDatasetListingForPath(resolvedDest.entryPath);

  return { moved, removedPaths, destinationName: destination.finalName };
}

async function performRemoveWords(
  canonicalDatasetFolder: string,
  matched: ResolvedMedia[],
  terms: string[],
  matchMode: CaptionKeywordMatchMode,
) {
  let updated = 0;
  let removedWords = 0;
  const updatedCaptions: Record<string, string> = {};

  for (const item of matched) {
    const isTextFile = DATASET_TEXT_CAPTION_EXTENSIONS.includes(path.extname(item.canonicalPath).toLowerCase());
    const captionPath = isTextFile ? item.canonicalPath : await findExistingCaptionSidecarAsync(item.canonicalPath);
    if (!captionPath) continue;
    const safeCaption = await resolveDatasetMutationPath(canonicalDatasetFolder, captionPath);
    const result = removeCaptionKeywords(item.caption, terms, matchMode);
    if (!result.changed) continue;
    await fsp.writeFile(safeCaption.canonicalPath, result.caption, 'utf-8');
    invalidateDatasetListingForPath(safeCaption.canonicalPath);
    updated += 1;
    removedWords += result.removedCount;
    updatedCaptions[item.requestedPath] = result.caption;
  }

  return { updated, removedWords, updatedCaptions };
}

export async function performPlainDatasetCaptionBulkAction(
  datasetsRoot: string,
  rawRequest: DatasetCaptionBulkRequest,
): Promise<DatasetCaptionBulkResult> {
  const request = {
    ...rawRequest,
    action: ensureAction(rawRequest.action),
    imgPaths: ensureImgPaths(rawRequest.imgPaths),
    matchMode: normalizeMatchMode(rawRequest.matchMode),
  };
  const terms = parseCaptionKeywordQuery(request.query || '');
  if (terms.length === 0) throw new DatasetCaptionBulkError('Enter at least one keyword');

  const datasetFolder = resolveDatasetFolder(datasetsRoot, request.datasetName);
  if (!fs.existsSync(datasetFolder) || !fs.statSync(datasetFolder).isDirectory()) {
    throw new DatasetCaptionBulkError('Dataset not found', 404);
  }
  const resolvedDatasetRoot = await resolveDatasetMutationPath(datasetsRoot, datasetFolder);
  const canonicalDatasetsRoot = resolvedDatasetRoot.canonicalRoot;
  const canonicalDatasetFolder = resolvedDatasetRoot.canonicalPath;
  if (isObsoleteEncryptedDatasetFolder(canonicalDatasetFolder)) {
    throw new DatasetCaptionBulkError(ENCRYPTED_DATASETS_REMOVED_MESSAGE, 410);
  }

  const mediaItems = await resolveMediaPaths(canonicalDatasetsRoot, datasetFolder, request.imgPaths);
  const matched = await matchedMedia(mediaItems, terms, request.matchMode);

  if (request.action === 'delete') {
    const deleted = await performDelete(matched, canonicalDatasetsRoot);
    return {
      action: request.action,
      found: matched.length,
      affected: deleted.deleted,
      deleted: deleted.deleted,
      removedPaths: deleted.removedPaths,
    };
  }

  if (request.action === 'move') {
    const moved = await performMove(canonicalDatasetsRoot, canonicalDatasetFolder, request, matched);
    return {
      action: request.action,
      found: matched.length,
      affected: moved.moved,
      moved: moved.moved,
      destinationName: moved.destinationName,
      removedPaths: moved.removedPaths,
    };
  }

  const updated = await performRemoveWords(canonicalDatasetFolder, matched, terms, request.matchMode);
  return {
    action: request.action,
    found: matched.length,
    affected: updated.updated,
    updated: updated.updated,
    removedWords: updated.removedWords,
    updatedCaptions: updated.updatedCaptions,
  };
}

export function decodeRemoteCaptionBulkPaths(imgPaths: string[], workerID: string) {
  const refByRemotePath: Record<string, string> = {};
  const remotePaths = imgPaths.map(imgPath => {
    const remoteAsset = parseRemoteDatasetAssetRef(imgPath);
    if (!remoteAsset) return imgPath;
    if (remoteAsset.workerID !== workerID) {
      throw new DatasetCaptionBulkError('Remote image path belongs to a different worker');
    }
    refByRemotePath[remoteAsset.path] = imgPath;
    return remoteAsset.path;
  });
  return { remotePaths, refByRemotePath };
}

export function mapRemoteCaptionBulkResult(
  result: DatasetCaptionBulkResult,
  refByRemotePath: Record<string, string>,
): DatasetCaptionBulkResult {
  const updatedCaptions = result.updatedCaptions
    ? Object.fromEntries(
        Object.entries(result.updatedCaptions).map(([remotePath, caption]) => [
          refByRemotePath[remotePath] || remotePath,
          caption,
        ]),
      )
    : undefined;
  const removedPaths = result.removedPaths?.map(remotePath => refByRemotePath[remotePath] || remotePath);
  return {
    ...result,
    ...(updatedCaptions ? { updatedCaptions } : {}),
    ...(removedPaths ? { removedPaths } : {}),
  };
}

export function isDatasetCaptionBulkError(error: unknown): error is DatasetCaptionBulkError {
  return error instanceof DatasetCaptionBulkError;
}
