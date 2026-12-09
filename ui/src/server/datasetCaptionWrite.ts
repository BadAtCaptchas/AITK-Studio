import fsp from 'fs/promises';
import path from 'path';
import { isLayeredImageAssetPath } from '../domain/layeredImages';
import { resolveCaptionWritePathAsync, supersededCaptionSidecarPaths } from './captionFiles';
import { invalidateDatasetListingForPath } from './datasetListing';
import { DatasetMutationPathError, resolveDatasetMutationPath } from './datasetMutationPaths';
import {
  ENCRYPTED_DATASETS_REMOVED_CODE,
  ENCRYPTED_DATASETS_REMOVED_MESSAGE,
  findObsoleteEncryptedDatasetRoot,
} from './plainDatasets';

export class DatasetCaptionWriteError extends Error {
  constructor(
    message: string,
    readonly status = 400,
  ) {
    super(message);
    this.name = 'DatasetCaptionWriteError';
  }
}

function assertPlainCaptionPath(target: string, root: string): void {
  if (isLayeredImageAssetPath(path.relative(root, target))) {
    throw new DatasetCaptionWriteError('Edit layer captions in Layered documents');
  }
  if (findObsoleteEncryptedDatasetRoot(target, root)) {
    throw new DatasetCaptionWriteError(
      `${ENCRYPTED_DATASETS_REMOVED_CODE}: ${ENCRYPTED_DATASETS_REMOVED_MESSAGE}`,
      410,
    );
  }
}

export async function writePlainDatasetCaption(
  datasetsRoot: string,
  imgPath: string,
  caption: string,
): Promise<{ success: true; captioned_at: string }> {
  try {
    const resolvedImagePath = path.resolve(imgPath);
    assertPlainCaptionPath(resolvedImagePath, path.resolve(datasetsRoot));
    const image = await resolveDatasetMutationPath(datasetsRoot, resolvedImagePath);
    assertPlainCaptionPath(image.canonicalPath, image.canonicalRoot);
    if (!(await fsp.stat(image.canonicalPath)).isFile()) {
      throw new DatasetCaptionWriteError('Image does not exist', 404);
    }

    // Validate all candidate sibling sidecars first so external/dangling sidecar symlinks cannot be bypassed on format switches.
    const requestedCaption = await resolveCaptionWritePathAsync(image.entryPath, caption);
    const superseded = supersededCaptionSidecarPaths(image.entryPath, requestedCaption);
    const supersededTargets: string[] = [];
    for (const candidate of superseded) {
      const entry = await fsp.lstat(candidate).catch(error => {
        if (error && typeof error === 'object' && 'code' in error && error.code === 'ENOENT') return null;
        throw error;
      });
      if (!entry) continue;
      const resolvedSibling = await resolveDatasetMutationPath(image.canonicalRoot, candidate);
      assertPlainCaptionPath(resolvedSibling.entryPath, resolvedSibling.canonicalRoot);
      assertPlainCaptionPath(resolvedSibling.canonicalPath, resolvedSibling.canonicalRoot);
      supersededTargets.push(resolvedSibling.canonicalPath);
    }

    const target = await resolveDatasetMutationPath(image.canonicalRoot, requestedCaption, { allowMissingLeaf: true });
    assertPlainCaptionPath(target.entryPath, target.canonicalRoot);
    assertPlainCaptionPath(target.canonicalPath, target.canonicalRoot);

    const tempPath = `${target.canonicalPath}.${process.pid}.${Date.now()}.tmp`;
    await fsp.writeFile(tempPath, caption, 'utf-8');
    await fsp.rename(tempPath, target.canonicalPath);
    for (const oldSidecar of supersededTargets) {
      if (path.resolve(oldSidecar) !== path.resolve(target.canonicalPath)) {
        await fsp.rm(oldSidecar, { force: true });
      }
    }
    invalidateDatasetListingForPath(target.canonicalPath);
    return { success: true, captioned_at: (await fsp.stat(target.canonicalPath)).mtime.toISOString() };
  } catch (error) {
    if (error instanceof DatasetMutationPathError) throw new DatasetCaptionWriteError('Invalid image or caption path');
    if (error && typeof error === 'object' && 'code' in error && error.code === 'ENOENT') {
      throw new DatasetCaptionWriteError('Image does not exist', 404);
    }
    throw error;
  }
}
