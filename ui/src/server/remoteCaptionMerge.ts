import fs from 'fs';
import fsp from 'fs/promises';
import path from 'path';
import { invalidateDatasetListingForPath } from './datasetListing';
import { resolveDatasetMutationPath } from './datasetMutationPaths';
import {
  hasMatchingTargetMediaFile,
  isPathInside,
  normalizeRemoteCaptionExtension,
} from './remoteCaptionSecurity';

const DATASET_EXCLUDED_DIR_NAMES = new Set(['.layers', '_latent_cache', '_clip_vision_cache', '_t_e_cache']);

function shouldIncludeDatasetPath(relativePath: string) {
  const normalized = relativePath.replace(/\\/g, '/');
  if (!normalized) return true;
  return !normalized
    .split('/')
    .some(segment => segment.startsWith('.') || DATASET_EXCLUDED_DIR_NAMES.has(segment));
}

async function listFilesRecursive(root: string) {
  const files: string[] = [];

  async function walk(current: string) {
    const entries = await fsp.readdir(current, { withFileTypes: true });
    for (const entry of entries) {
      if (entry.isSymbolicLink()) continue;
      const absolutePath = path.join(current, entry.name);
      const relativePath = path.relative(root, absolutePath);
      if (!shouldIncludeDatasetPath(relativePath)) continue;
      if (entry.isDirectory()) {
        await walk(absolutePath);
      } else if (entry.isFile()) {
        files.push(relativePath);
      }
    }
  }

  if (fs.existsSync(root)) {
    await walk(root);
  }
  return files;
}

export async function mergePlainCaptionDataset(
  sourceDatasetPath: string,
  targetDatasetPath: string,
  options: { captionExtension: string; recaption: boolean },
) {
  const sourceRoot = await fsp.realpath(path.resolve(sourceDatasetPath));
  const targetRoot = await fsp.realpath(path.resolve(targetDatasetPath));
  const suffix = normalizeRemoteCaptionExtension(options.captionExtension);
  const files = await listFilesRecursive(sourceRoot);
  let copied = 0;
  let skipped = 0;

  for (const relativePath of files) {
    if (!hasMatchingTargetMediaFile(targetRoot, relativePath, suffix)) continue;
    const sourcePath = path.resolve(sourceRoot, relativePath);
    if (!isPathInside(sourceRoot, sourcePath)) continue;
    const sourceStat = await fsp.lstat(sourcePath).catch(() => null);
    if (!sourceStat || sourceStat.isSymbolicLink() || !sourceStat.isFile()) continue;

    const targetPath = path.resolve(targetRoot, ...relativePath.replace(/\\/g, '/').split('/'));
    if (!isPathInside(targetRoot, targetPath)) continue;

    // Ensure parent directories exist and do not traverse symlinks/junctions outside targetRoot.
    const parentDir = path.dirname(targetPath);
    await fsp.mkdir(parentDir, { recursive: true });
    const canonicalParent = await fsp.realpath(parentDir);
    if (canonicalParent !== targetRoot && !isPathInside(targetRoot, canonicalParent)) {
      throw new Error('Caption destination escapes dataset folder');
    }

    const safeTarget = await resolveDatasetMutationPath(targetRoot, targetPath, { allowMissingLeaf: true });
    const existingStat = await fsp.lstat(safeTarget.entryPath).catch(() => null);
    if (existingStat?.isSymbolicLink()) {
      throw new Error('Caption destination cannot overwrite a symbolic link');
    }
    if (!options.recaption && existingStat) {
      skipped += 1;
      continue;
    }
    await fsp.copyFile(sourcePath, safeTarget.canonicalPath);
    copied += 1;
  }

  if (copied > 0) {
    invalidateDatasetListingForPath(targetRoot);
  }

  return { copied, skipped };
}
