import fsp from 'fs/promises';
import path from 'path';
import { isLayeredImageAssetPath } from '../domain/layeredImages';
import {
  DATASET_CAPTION_SIDECAR_EXTENSIONS,
  DATASET_TEXT_CAPTION_EXTENSIONS,
  captionSidecarPath,
} from './captionFiles';
import { DATASET_MEDIA_EXTENSIONS } from './datasetImages';
import { clearFolderSizeForFile } from './folderSizes';
import { invalidateDatasetListingForPath } from './datasetListing';
import {
  DatasetMutationPathError,
  isNonSymlinkDescendantOfRootSync,
  resolveDatasetMutationPath,
} from './datasetMutationPaths';
import { deleteLayeredImageForPath } from './layeredImages';
import { ENCRYPTED_DATASETS_REMOVED_MESSAGE, findObsoleteEncryptedDatasetRoot } from './plainDatasets';
import { deleteSampleLayers } from './sampleLayers';
import { deleteSampleMetadata } from './sampleMetadata';

export type ImageDeleteItemResult = {
  imgPath: string;
  deleted: boolean;
  skipped?: boolean;
  error?: string;
};

export type ImageDeleteBulkResult = {
  success: boolean;
  requested: number;
  deleted: number;
  skipped: number;
  failed: number;
  removedPaths: string[];
  results: ImageDeleteItemResult[];
};

export class ImageDeleteError extends Error {
  status: number;

  constructor(message: string, status = 400) {
    super(message);
    this.name = 'ImageDeleteError';
    this.status = status;
  }
}

const MEDIA_EXTENSIONS = new Set<string>([
  ...DATASET_MEDIA_EXTENSIONS,
  '.tiff',
  ...DATASET_TEXT_CAPTION_EXTENSIONS,
]);

function isPathInside(parent: string, child: string) {
  const relative = path.relative(path.resolve(parent), path.resolve(child));
  return relative !== '' && !relative.startsWith('..') && !path.isAbsolute(relative);
}

function isMissing(error: unknown): boolean {
  return !!error && typeof error === 'object' && 'code' in error && error.code === 'ENOENT';
}

function ensureImagePaths(value: unknown): string[] {
  if (!Array.isArray(value)) throw new ImageDeleteError('imgPaths must be an array');
  const paths = value.filter((item): item is string => typeof item === 'string' && item.trim().length > 0);
  if (paths.length === 0) throw new ImageDeleteError('No images were selected');
  return Array.from(new Set(paths));
}

async function deleteSafeCaptionSidecars(canonicalRoot: string, canonicalMediaPath: string) {
  for (const extension of DATASET_CAPTION_SIDECAR_EXTENSIONS) {
    const candidate = captionSidecarPath(canonicalMediaPath, extension);
    const lstat = await fsp.lstat(candidate).catch(error => {
      if (isMissing(error)) return null;
      throw error;
    });
    if (!lstat) continue;
    if (lstat.isSymbolicLink()) {
      throw new ImageDeleteError('Invalid caption sidecar path');
    }
    const resolved = await resolveDatasetMutationPath(canonicalRoot, candidate);
    await fsp.rm(resolved.canonicalPath, { force: true });
  }
}

function validateLexicalDeleteTarget(
  imgPath: string,
  datasetsRoot: string,
  trainingRoot: string,
): {
  imgPath: string;
  normalized: string;
  activeRoot: string;
  scope: 'dataset' | 'training';
} {
  const normalized = path.resolve(imgPath);
  if (isLayeredImageAssetPath(normalized)) {
    throw new ImageDeleteError('Delete the composite to remove a layered document');
  }

  const resolvedDatasetsRoot = path.resolve(datasetsRoot);
  const resolvedTrainingRoot = path.resolve(trainingRoot);
  const inDatasetsLexical =
    isPathInside(resolvedDatasetsRoot, normalized) || isNonSymlinkDescendantOfRootSync(resolvedDatasetsRoot, normalized);
  const inTrainingLexical =
    !inDatasetsLexical &&
    (isPathInside(resolvedTrainingRoot, normalized) || isNonSymlinkDescendantOfRootSync(resolvedTrainingRoot, normalized));

  if (!inDatasetsLexical && !inTrainingLexical) {
    throw new ImageDeleteError('Invalid image path');
  }

  const extension = path.extname(normalized).toLowerCase();
  if (!MEDIA_EXTENSIONS.has(extension)) {
    throw new ImageDeleteError('Unsupported media path');
  }

  if (inDatasetsLexical && findObsoleteEncryptedDatasetRoot(normalized, resolvedDatasetsRoot)) {
    throw new ImageDeleteError(ENCRYPTED_DATASETS_REMOVED_MESSAGE, 410);
  }

  const activeRoot = inDatasetsLexical ? resolvedDatasetsRoot : resolvedTrainingRoot;
  const scope: 'dataset' | 'training' = inDatasetsLexical ? 'dataset' : 'training';
  return { imgPath, normalized, activeRoot, scope };
}

async function resolveCanonicalDeleteTarget(item: {
  imgPath: string;
  normalized: string;
  activeRoot: string;
  scope: 'dataset' | 'training';
}): Promise<{
  canonicalRoot: string;
  canonicalPath: string | null;
}> {
  try {
    const target = await resolveDatasetMutationPath(item.activeRoot, item.normalized, { allowMissingLeaf: true });
    if (item.scope === 'dataset') {
      if (isLayeredImageAssetPath(path.relative(target.canonicalRoot, target.canonicalPath))) {
        throw new ImageDeleteError('Delete the composite to remove a layered document');
      }
      if (findObsoleteEncryptedDatasetRoot(target.canonicalPath, target.canonicalRoot)) {
        throw new ImageDeleteError(ENCRYPTED_DATASETS_REMOVED_MESSAGE, 410);
      }
    }
    const entryStat = await fsp.lstat(target.entryPath).catch(error => {
      if (isMissing(error)) return null;
      throw error;
    });
    if (!entryStat) {
      return { canonicalRoot: target.canonicalRoot, canonicalPath: null };
    }
    if (entryStat.isSymbolicLink() || !entryStat.isFile()) {
      throw new ImageDeleteError('Invalid image path');
    }
    return { canonicalRoot: target.canonicalRoot, canonicalPath: target.canonicalPath };
  } catch (error) {
    if (error instanceof ImageDeleteError) throw error;
    if (error instanceof DatasetMutationPathError) throw new ImageDeleteError('Invalid image path');
    if (isMissing(error)) {
      const canonicalRoot = await fsp.realpath(item.activeRoot).catch(() => item.activeRoot);
      return { canonicalRoot, canonicalPath: null };
    }
    throw error;
  }
}

export async function deletePlainImagePaths(
  rawImgPaths: unknown,
  datasetsRoot: string,
  trainingRoot: string,
): Promise<ImageDeleteBulkResult> {
  const imgPaths = ensureImagePaths(rawImgPaths);
  const validated = imgPaths.map(imgPath => validateLexicalDeleteTarget(imgPath, datasetsRoot, trainingRoot));
  const results: ImageDeleteItemResult[] = [];
  const removedPaths: string[] = [];

  for (const item of validated) {
    try {
      const resolved = await resolveCanonicalDeleteTarget(item);
      if (!resolved.canonicalPath) {
        results.push({ imgPath: item.imgPath, deleted: false, skipped: true });
        continue;
      }
      const deletedGroup =
        item.scope === 'dataset' ? await deleteLayeredImageForPath(resolved.canonicalPath, resolved.canonicalRoot) : false;
      if (!deletedGroup) {
        await deleteSampleLayers(resolved.canonicalPath);
        await deleteSampleMetadata(resolved.canonicalPath);
        await fsp.unlink(resolved.canonicalPath);
        if (item.scope === 'training') clearFolderSizeForFile(resolved.canonicalPath);
      }
      const extension = path.extname(resolved.canonicalPath).toLowerCase();
      if (!DATASET_TEXT_CAPTION_EXTENSIONS.includes(extension)) {
        await deleteSafeCaptionSidecars(resolved.canonicalRoot, resolved.canonicalPath);
      }
      if (item.scope === 'dataset') {
        invalidateDatasetListingForPath(resolved.canonicalPath);
      }
      removedPaths.push(item.imgPath);
      results.push({ imgPath: item.imgPath, deleted: true });
    } catch (error) {
      results.push({
        imgPath: item.imgPath,
        deleted: false,
        error: error instanceof Error ? error.message : 'Failed to delete image',
      });
    }
  }

  const deleted = results.filter(result => result.deleted).length;
  const skipped = results.filter(result => result.skipped).length;
  const failed = results.filter(result => result.error).length;

  return {
    success: failed === 0,
    requested: validated.length,
    deleted,
    skipped,
    failed,
    removedPaths,
    results,
  };
}

export function isImageDeleteError(error: unknown): error is ImageDeleteError {
  return error instanceof ImageDeleteError;
}
