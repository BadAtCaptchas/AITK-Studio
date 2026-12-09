import { randomUUID } from 'crypto';
import fs from 'fs';
import { mkdir, writeFile } from 'fs/promises';
import { basename, dirname, extname, isAbsolute, join, relative, resolve, sep } from 'path';
import { invalidateDatasetListingForPath } from '@/server/datasetListing';
import { resolveDatasetScope } from '@/server/datasetScope';
import { publishDatasetUpload } from '@/server/datasetUploadReservation';
import { normalizeStoragePathSetting } from '@/server/pathContainment';
import {
  ENCRYPTED_DATASETS_REMOVED_CODE,
  ENCRYPTED_DATASETS_REMOVED_MESSAGE,
  isObsoleteEncryptedDatasetFolder,
  writeDatasetImportMetadata,
} from '@/server/plainDatasets';
import { getRemoteWorker, isLocalWorker, remoteJson } from '@/server/remoteClient';
import {
  cleanupStagedUpload,
  decodedUploadHeader,
  InvalidUploadError,
  moveStagedUploadNoReplace,
  streamRequestToStagingFile,
} from '@/server/streamedUpload';
import { planDatasetUploads } from '@/utils/datasetUploadPlan';
import { assertGlobalPayload } from '@/utils/obsoleteWorkspaceGuard';

const MAX_STREAMED_FILE_BYTES = 2 * 1024 * 1024 * 1024;
const MAX_MULTIPART_REQUEST_BYTES = 256 * 1024 * 1024;
const MAX_MULTIPART_FILE_BYTES = 128 * 1024 * 1024;
const MAX_MULTIPART_FILES = 256;

function cleanPathSegment(segment: string, fallback: string) {
  const cleaned = segment
    .trim()
    .replace(/[<>:"/\\|?*\x00-\x1f]/g, '_')
    .replace(/\s+/g, '_')
    .replace(/^\.+/, '')
    .slice(0, 120);
  return cleaned || fallback;
}

function cleanUploadFileName(fileName: string) {
  const base = basename(fileName || 'file');
  const ext = extname(base);
  const stem = ext ? base.slice(0, -ext.length) : base;
  return `${cleanPathSegment(stem, 'file')}${ext.replace(/[^a-zA-Z0-9._-]/g, '_')}`;
}

function cleanRelativeUploadPath(relativePath: string, fallbackName: string) {
  const normalized = relativePath.replace(/\\/g, '/');
  const rawParts = normalized.split('/').filter(Boolean);
  const fallbackFileName = cleanUploadFileName(fallbackName);

  if (rawParts.length === 0 || normalized.startsWith('/') || rawParts.some(part => part === '..')) {
    return fallbackFileName;
  }

  const parts = rawParts.map((part, index) =>
    index === rawParts.length - 1 ? cleanUploadFileName(part) : cleanPathSegment(part, `folder_${index + 1}`),
  );
  return join(...parts);
}

async function writeDatasetImportMetadataBestEffort(uploadDir: string, sourceFolderPath: string) {
  try {
    await writeDatasetImportMetadata(uploadDir, sourceFolderPath);
  } catch (error) {
    console.warn('Could not write dataset import metadata:', error);
  }
}

function resolveDatasetUploadDir(datasetsRoot: string, datasetName: string) {
  const resolvedDatasetsRoot = resolve(datasetsRoot);
  const uploadDir = resolve(resolvedDatasetsRoot, datasetName);
  const uploadDirRelative = relative(resolvedDatasetsRoot, uploadDir);
  if (
    uploadDirRelative === '' ||
    uploadDirRelative === '.' ||
    uploadDirRelative.startsWith('..') ||
    uploadDirRelative.includes(`..${sep}`) ||
    isAbsolute(uploadDirRelative)
  ) {
    throw new InvalidUploadError('Invalid dataset name');
  }
  return uploadDir;
}

function assertMultipartRequestLength(request: Request) {
  const rawContentLength = request.headers.get('content-length');
  if (!rawContentLength) {
    const error = new Error('Content-Length is required for multipart dataset uploads');
    Object.assign(error, { status: 411 });
    throw error;
  }
  const contentLength = Number(rawContentLength);
  if (!Number.isSafeInteger(contentLength) || contentLength < 0) {
    const error = new Error('Invalid Content-Length header');
    Object.assign(error, { status: 400 });
    throw error;
  }
  if (contentLength > MAX_MULTIPART_REQUEST_BYTES) {
    const error = new Error('Multipart dataset upload is too large; upload files individually');
    Object.assign(error, { status: 413 });
    throw error;
  }
}

function assertMultipartUploadBounds(files: FormDataEntryValue[]) {
  if (files.length > MAX_MULTIPART_FILES) {
    const error = new Error(`Dataset upload may contain at most ${MAX_MULTIPART_FILES} files`);
    Object.assign(error, { status: 413 });
    throw error;
  }
  let totalBytes = 0;
  for (const entry of files) {
    if (!(entry instanceof File)) {
      const error = new Error('Dataset upload contains an invalid file');
      Object.assign(error, { status: 400 });
      throw error;
    }
    if (entry.size > MAX_MULTIPART_FILE_BYTES) {
      const error = new Error('Multipart dataset file is too large; upload it individually');
      Object.assign(error, { status: 413 });
      throw error;
    }
    totalBytes += entry.size;
    if (totalBytes > MAX_MULTIPART_REQUEST_BYTES) {
      const error = new Error('Multipart dataset upload is too large; upload files individually');
      Object.assign(error, { status: 413 });
      throw error;
    }
  }
}

function assertedRelativeUploadPath(uploadDir: string, targetPath: string) {
  const targetRelative = relative(uploadDir, targetPath);
  if (
    targetRelative === '' ||
    targetRelative.startsWith('..') ||
    targetRelative.includes(`..${sep}`) ||
    isAbsolute(targetRelative)
  ) {
    throw new InvalidUploadError('Invalid upload path');
  }
  return targetRelative;
}

function forwardedStreamHeaders(request: Request) {
  const headers = new Headers();
  for (const name of [
    'content-type',
    'content-length',
    'x-aitk-dataset-name',
    'x-aitk-file-name',
    'x-aitk-upload-group',
    'x-aitk-relative-path',
    'x-aitk-source-folder',
    'x-aitk-fail-if-dataset-exists',
  ]) {
    const value = request.headers.get(name);
    if (value !== null) headers.set(name, value);
  }
  return headers;
}

async function streamPlainDatasetFile(request: Request) {
  const datasetName = decodedUploadHeader(request, 'x-aitk-dataset-name', 256).trim();
  const workerID = decodedUploadHeader(request, 'x-aitk-worker-id', 256).trim() || 'local';

  const groupID = decodedUploadHeader(request, 'x-aitk-upload-group', 64) || randomUUID();
  if (!/^[a-f0-9-]{36}$/i.test(groupID)) throw new InvalidUploadError('Invalid upload group');
  const originalFilename = decodedUploadHeader(request, 'x-aitk-file-name', 512);
  const requestedRelativePath = decodedUploadHeader(request, 'x-aitk-relative-path', 2_048);
  const sourceFolderPath = decodedUploadHeader(request, 'x-aitk-source-folder', 4_096);
  const encryptedObjectPath = decodedUploadHeader(request, 'x-aitk-encrypted-object-path', 2_048);
  if (encryptedObjectPath) {
    return Response.json(
      { error: ENCRYPTED_DATASETS_REMOVED_MESSAGE, code: ENCRYPTED_DATASETS_REMOVED_CODE },
      { status: 410 },
    );
  }
  const failIfDatasetExists = request.headers.get('x-aitk-fail-if-dataset-exists') === '1';

  if (!datasetName) return Response.json({ error: 'Dataset name is required' }, { status: 400 });
  if (!originalFilename) return Response.json({ error: 'Upload filename is required' }, { status: 400 });

  if (!isLocalWorker(workerID)) {
    const worker = await getRemoteWorker(workerID);
    const result = await remoteJson(worker, '/api/datasets/upload', {
      method: 'POST',
      headers: forwardedStreamHeaders(request),
      body: request.body,
      duplex: 'half',
    } as RequestInit & { duplex: 'half' });
    return Response.json(result);
  }

  const { datasetsRoot } = await resolveDatasetScope();
  const uploadDir = resolveDatasetUploadDir(datasetsRoot, datasetName);
  if (
    failIfDatasetExists &&
    fs.existsSync(uploadDir) &&
    fs.statSync(uploadDir).isDirectory() &&
    fs.readdirSync(uploadDir).length > 0
  ) {
    return Response.json({ error: 'Dataset already exists' }, { status: 409 });
  }
  if (isObsoleteEncryptedDatasetFolder(uploadDir)) {
    return Response.json(
      { error: ENCRYPTED_DATASETS_REMOVED_MESSAGE, code: ENCRYPTED_DATASETS_REMOVED_CODE },
      { status: 410 },
    );
  }

  const relativeFilePath = requestedRelativePath
    ? cleanRelativeUploadPath(requestedRelativePath, originalFilename)
    : cleanUploadFileName(originalFilename);
  const targetPath = resolve(uploadDir, relativeFilePath);
  assertedRelativeUploadPath(uploadDir, targetPath);
  if (!(await normalizeStoragePathSetting(targetPath, datasetsRoot))) {
    throw new InvalidUploadError('Upload path escapes datasets root');
  }

  // Stage in a hidden root directory so failed or aborted uploads never leave
  // empty phantom dataset folders inside datasetsRoot.
  const stagingRoot = join(resolve(datasetsRoot), '.aitk-upload-staging');
  let stagingPath: string | null = null;
  try {
    const staged = await streamRequestToStagingFile(request, stagingRoot, {
      maxBytes: MAX_STREAMED_FILE_BYTES,
      prefix: 'dataset-upload',
    });
    const pendingUploadPath = staged.stagingPath;
    stagingPath = pendingUploadPath;
    await mkdir(dirname(targetPath), { recursive: true });
    await publishDatasetUpload(uploadDir, targetPath, groupID, async () => {
      await moveStagedUploadNoReplace(pendingUploadPath, targetPath);
      stagingPath = null;
    });
    const targetRelative = assertedRelativeUploadPath(uploadDir, targetPath);
    await writeDatasetImportMetadataBestEffort(uploadDir, sourceFolderPath);
    invalidateDatasetListingForPath(uploadDir);
    return Response.json({ message: 'File uploaded successfully', files: [targetRelative], uploadGroup: groupID });
  } finally {
    await cleanupStagedUpload(stagingPath);
  }
}

export async function POST(request: Request) {
  try {
    const contentType = (request.headers.get('content-type') || '').split(';', 1)[0].trim().toLowerCase();
    if (contentType === 'application/octet-stream') {
      return await streamPlainDatasetFile(request);
    }
    if (contentType !== 'multipart/form-data') {
      return Response.json({ error: 'Unsupported dataset upload content type' }, { status: 415 });
    }
    assertMultipartRequestLength(request);
    const formData = assertGlobalPayload(await request.formData());
    const workerValue = formData.get('worker_id');
    const workerID = typeof workerValue === 'string' && workerValue ? workerValue : 'local';

    const encrypted = formData.get('encrypted') === '1';
    if (encrypted) {
      return Response.json(
        { error: ENCRYPTED_DATASETS_REMOVED_MESSAGE, code: ENCRYPTED_DATASETS_REMOVED_CODE },
        { status: 410 },
      );
    }

    const files = formData.getAll('files');
    assertMultipartUploadBounds(files);
    const datasetNameValue = formData.get('datasetName');
    const datasetName = typeof datasetNameValue === 'string' ? datasetNameValue.trim() : '';
    if (files.length === 0) {
      return Response.json({ error: 'No files provided' }, { status: 400 });
    }
    if (!datasetName) {
      return Response.json({ error: 'Dataset name is required' }, { status: 400 });
    }
    const { datasetsRoot } = await resolveDatasetScope();
    if (!datasetsRoot) {
      return Response.json({ error: 'Datasets path not found' }, { status: 500 });
    }
    if (!isLocalWorker(workerID)) {
      const worker = await getRemoteWorker(workerID);
      const remoteFormData = new FormData();
      formData.forEach((value, key) => {
        if (key !== 'worker_id') remoteFormData.append(key, value);
      });
      return Response.json(
        await remoteJson(worker, '/api/datasets/upload', {
          method: 'POST',
          body: remoteFormData,
        }),
      );
    }

    const preserveRelativePaths = formData.get('preserveRelativePaths') === '1';
    const failIfDatasetExists = formData.get('failIfDatasetExists') === '1';
    const rawSourceFolderPath = formData.get('sourceFolderPath');
    const sourceFolderPath = typeof rawSourceFolderPath === 'string' ? rawSourceFolderPath : '';
    const relativePathsText = formData.get('relativePaths');
    let relativePaths: string[] = [];
    if (typeof relativePathsText === 'string' && relativePathsText.trim()) {
      const parsed = JSON.parse(relativePathsText);
      if (!Array.isArray(parsed)) {
        return Response.json({ error: 'relativePaths must be an array' }, { status: 400 });
      }
      relativePaths = parsed.map(value => (typeof value === 'string' ? value : ''));
    }

    const uploadDir = resolveDatasetUploadDir(datasetsRoot, datasetName);

    if (
      failIfDatasetExists &&
      fs.existsSync(uploadDir) &&
      fs.statSync(uploadDir).isDirectory() &&
      fs.readdirSync(uploadDir).length > 0
    ) {
      return Response.json({ error: 'Dataset already exists' }, { status: 409 });
    }

    if (isObsoleteEncryptedDatasetFolder(uploadDir)) {
      return Response.json(
        { error: ENCRYPTED_DATASETS_REMOVED_MESSAGE, code: ENCRYPTED_DATASETS_REMOVED_CODE },
        { status: 410 },
      );
    }

    await mkdir(uploadDir, { recursive: true });

    const savedFiles: string[] = [];

    const groups = planDatasetUploads(
      files.map((entry, i) => (preserveRelativePaths && relativePaths[i] ? relativePaths[i] : (entry as File).name)),
      randomUUID,
    );
    for (const group of groups) {
      for (const i of group.indexes) {
        const file = files[i] as File;
        const bytes = await file.arrayBuffer();
        const buffer = Buffer.from(bytes);

        const requestedPath =
          preserveRelativePaths && relativePaths[i]
            ? cleanRelativeUploadPath(relativePaths[i], file.name)
            : cleanUploadFileName(file.name);
        const filePath = resolve(uploadDir, requestedPath);
        const filePathRelative = assertedRelativeUploadPath(uploadDir, filePath);
        if (!(await normalizeStoragePathSetting(filePath, datasetsRoot))) {
          throw new InvalidUploadError('Upload path escapes datasets root');
        }
        await mkdir(dirname(filePath), { recursive: true });
        await publishDatasetUpload(uploadDir, filePath, group.id, () => writeFile(filePath, buffer, { flag: 'wx' }));
        savedFiles.push(filePathRelative);
      }
    }

    await writeDatasetImportMetadataBestEffort(uploadDir, sourceFolderPath);
    invalidateDatasetListingForPath(uploadDir);

    return Response.json({
      message: 'Files uploaded successfully',
      files: savedFiles,
    });
  } catch (error: unknown) {
    console.error('Upload error:', error);
    const status =
      error && typeof error === 'object' && 'status' in error && typeof error.status === 'number' ? error.status : 500;
    return Response.json({ error: error instanceof Error ? error.message : 'Error uploading files' }, { status });
  }
}

export const config = {
  api: {
    bodyParser: false,
    responseLimit: '50mb',
  },
};
