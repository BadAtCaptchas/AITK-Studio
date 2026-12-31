import fs from 'fs';
import path from 'path';
import { isLayeredImageAssetPath } from '@/domain/layeredImages';
import { DATASET_CAPTION_SIDECAR_EXTENSIONS } from '@/server/captionFiles';
import { readJsonCommand, withCommandBoundary } from '@/server/commandInput';
import { clearFolderSizeForFile } from '@/server/folderSizes';
import { invalidateDatasetListingForPath } from '@/server/datasetListing';
import { isDatasetRootCaptionEntry } from '@/server/datasetRootCaption';
import { DOWNLOAD_CONTENT_TYPES } from '@/server/fileServing';
import { isPathWithinRoot } from '@/server/pathContainment';
import { findObsoleteEncryptedDatasetRoot } from '@/server/plainDatasets';
import { getDatasetsRoot, getTrainingFolder } from '@/server/settings';
import { assertGlobalPayload } from '@/utils/obsoleteWorkspaceGuard';

const ALLOWED_DELETE_EXTENSIONS = new Set<string>([
  ...Object.keys(DOWNLOAD_CONTENT_TYPES),
  ...DATASET_CAPTION_SIDECAR_EXTENSIONS,
]);

function decodePath(value: string) {
  try {
    return decodeURIComponent(value);
  } catch {
    return value;
  }
}

async function realpathIfExists(value: string) {
  try {
    return await fs.promises.realpath(value);
  } catch {
    return null;
  }
}

function hasProtectedDotSegment(relativePath: string): boolean {
  return relativePath
    .split(/[\\/]+/)
    .filter(Boolean)
    .some(segment => segment.startsWith('.'));
}

async function postCommand(request: Request) {
  try {
    const body = assertGlobalPayload(await readJsonCommand(request));
    const { filePath } = body;

    if (!filePath || typeof filePath !== 'string') {
      return new Response('filePath is required', { status: 400 });
    }

    if (/^[a-z][a-z0-9+.-]*:\/\//i.test(filePath)) {
      return new Response('Remote files cannot be deleted from this endpoint', { status: 400 });
    }

    const decodedFilePath = decodePath(filePath);
    const lstat = await fs.promises.lstat(decodedFilePath).catch(() => null);
    if (!lstat) {
      return new Response('File not found', { status: 404 });
    }
    if (lstat.isSymbolicLink()) {
      return new Response('Symbolic links cannot be deleted from this endpoint', { status: 403 });
    }

    const resolvedFilePath = await realpathIfExists(decodedFilePath);
    if (!resolvedFilePath) {
      return new Response('File not found', { status: 404 });
    }

    const [datasetRoot, trainingRoot] = await Promise.all([getDatasetsRoot(), getTrainingFolder()]);
    const [canonicalDatasetRoot, canonicalTrainingRoot] = await Promise.all([
      datasetRoot ? realpathIfExists(datasetRoot) : Promise.resolve(null),
      trainingRoot ? realpathIfExists(trainingRoot) : Promise.resolve(null),
    ]);

    const insideDataset = Boolean(
      canonicalDatasetRoot &&
        resolvedFilePath !== canonicalDatasetRoot &&
        isPathWithinRoot(canonicalDatasetRoot, resolvedFilePath),
    );
    const insideTraining = Boolean(
      canonicalTrainingRoot &&
        resolvedFilePath !== canonicalTrainingRoot &&
        isPathWithinRoot(canonicalTrainingRoot, resolvedFilePath),
    );

    if (!insideDataset && !insideTraining) {
      return new Response('Access denied', { status: 403 });
    }

    if (insideDataset && canonicalDatasetRoot) {
      if (findObsoleteEncryptedDatasetRoot(resolvedFilePath, canonicalDatasetRoot)) {
        return new Response('Encrypted datasets have been removed', { status: 410 });
      }
      const relativeToDatasets = path.relative(canonicalDatasetRoot, resolvedFilePath);
      if (hasProtectedDotSegment(relativeToDatasets) || isLayeredImageAssetPath(relativeToDatasets)) {
        return new Response('Protected dataset metadata cannot be deleted directly', { status: 403 });
      }
      const datasetSegments = relativeToDatasets.split(/[\\/]+/).filter(Boolean);
      if (datasetSegments.length >= 2) {
        const datasetFolder = path.join(canonicalDatasetRoot, datasetSegments[0]);
        if (
          isDatasetRootCaptionEntry(
            datasetFolder,
            path.dirname(resolvedFilePath),
            path.basename(resolvedFilePath),
          )
        ) {
          return new Response('Protected dataset metadata cannot be deleted directly', { status: 403 });
        }
      }
    }

    if (insideTraining && canonicalTrainingRoot) {
      const relativeToTraining = path.relative(canonicalTrainingRoot, resolvedFilePath);
      if (hasProtectedDotSegment(relativeToTraining)) {
        return new Response('Protected training metadata cannot be deleted directly', { status: 403 });
      }
    }

    const extension = path.extname(resolvedFilePath).toLowerCase();
    if (!ALLOWED_DELETE_EXTENSIONS.has(extension)) {
      return new Response('File type not allowed', { status: 403 });
    }

    const stat = await fs.promises.stat(resolvedFilePath);
    if (!stat.isFile()) {
      return new Response('Not a file', { status: 400 });
    }

    await fs.promises.unlink(resolvedFilePath);
    if (insideTraining) clearFolderSizeForFile(resolvedFilePath);
    if (insideDataset) {
      invalidateDatasetListingForPath(resolvedFilePath);
    }

    return Response.json({ success: true });
  } catch (error) {
    console.error('Error deleting file:', error);
    return new Response('Internal Server Error', { status: 500 });
  }
}

export const POST = withCommandBoundary(postCommand);
