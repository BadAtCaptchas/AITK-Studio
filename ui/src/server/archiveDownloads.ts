import fs from 'fs';
import fsp from 'fs/promises';
import path from 'path';
import archiver from 'archiver';
import { jobStorageKey } from '../utils/jobIdentity';
import { DATASET_CAPTION_SIDECAR_EXTENSIONS } from './captionFiles';
import { isPathInside, resolveDatasetScope } from './datasetScope';
import { db } from './db';
import { listLayeredImages } from './layeredImages';
import {
  ENCRYPTED_DATASETS_REMOVED_CODE,
  ENCRYPTED_DATASETS_REMOVED_MESSAGE,
  isObsoleteEncryptedDatasetFolder,
  resolveDatasetFolder,
} from './plainDatasets';
import { makeRemoteAssetRef } from './remoteAssets';
import { getRemoteWorker, isLocalWorker, remoteJson } from './remoteClient';
import { getJobTrainingRoot } from './trainingPaths';

const CAPTION_EXTENSIONS = new Set<string>(DATASET_CAPTION_SIDECAR_EXTENSIONS);

export class ArchiveDownloadError extends Error {
  status: number;

  constructor(message: string, status = 400) {
    super(message);
    this.name = 'ArchiveDownloadError';
    this.status = status;
  }
}

export type ArchiveRequest = {
  zipTarget: 'samples' | 'dataset' | 'dataset_captions';
  jobID?: string;
  jobName?: string;
  datasetName?: string;
};

export type ArchiveResult = { zipPath: string; fileName: string; downloadUrl?: string };

function safeName(value: unknown): value is string {
  return (
    typeof value === 'string' && value.length > 0 && value === path.basename(value) && value !== '.' && value !== '..'
  );
}

async function collectFiles(root: string, captionsOnly: boolean): Promise<string[]> {
  const output: string[] = [];
  for (const entry of await fsp.readdir(root, { withFileTypes: true })) {
    if (entry.name.startsWith('.') && (captionsOnly || entry.name.toLowerCase() !== '.layers')) continue;
    const candidate = path.join(root, entry.name);
    if (entry.isDirectory()) {
      output.push(...(await collectFiles(candidate, captionsOnly)));
    } else if (entry.isFile() && (!captionsOnly || CAPTION_EXTENSIONS.has(path.extname(entry.name).toLowerCase()))) {
      output.push(candidate);
    }
  }
  return output;
}

let tempArchiveCounter = 0;

async function writeArchive(outputPath: string, entries: Array<{ source: string; name: string }>): Promise<void> {
  await fsp.mkdir(path.dirname(outputPath), { recursive: true });
  const nonce = `${(++tempArchiveCounter).toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
  const tempPath = `${outputPath}.${process.pid}.${Date.now()}.${nonce}.tmp`;
  try {
    await new Promise<void>((resolve, reject) => {
      const output = fs.createWriteStream(tempPath);
      const archive = archiver('zip', { zlib: { level: 9 } });
      output.once('close', resolve);
      output.once('error', reject);
      archive.once('error', reject);
      archive.pipe(output);
      for (const entry of entries) archive.file(entry.source, { name: entry.name });
      void archive.finalize().catch(reject);
    });
    await fsp.rename(tempPath, outputPath);
  } catch (error) {
    await fsp.rm(tempPath, { force: true }).catch(() => undefined);
    throw error;
  }
}

async function datasetArchive(request: ArchiveRequest): Promise<ArchiveResult> {
  if (!safeName(request.datasetName)) throw new ArchiveDownloadError('Invalid datasetName', 400);
  const scope = await resolveDatasetScope();
  const canonicalRoot = await fsp.realpath(scope.datasetsRoot);
  const canonicalFolder = await fsp
    .realpath(resolveDatasetFolder(scope.datasetsRoot, request.datasetName))
    .catch(() => null);
  if (!canonicalFolder || !isPathInside(canonicalRoot, canonicalFolder)) {
    throw new ArchiveDownloadError('Dataset not found', 404);
  }
  if (isObsoleteEncryptedDatasetFolder(canonicalFolder)) {
    throw new ArchiveDownloadError(`${ENCRYPTED_DATASETS_REMOVED_CODE}: ${ENCRYPTED_DATASETS_REMOVED_MESSAGE}`, 410);
  }

  const captionsOnly = request.zipTarget === 'dataset_captions';
  await listLayeredImages(canonicalFolder);
  const files = await collectFiles(canonicalFolder, captionsOnly);
  if (files.length === 0) {
    throw new ArchiveDownloadError(captionsOnly ? 'No captions found' : 'Dataset is empty', 404);
  }
  const fileName = `${request.datasetName}_${captionsOnly ? 'captions' : 'dataset'}.zip`;
  const outputPath = path.join(canonicalRoot, '.zips', fileName);
  await writeArchive(
    outputPath,
    files.map(source => ({ source, name: path.join(request.datasetName!, path.relative(canonicalFolder, source)) })),
  );

  return { zipPath: outputPath, fileName };
}

async function resolveSampleJob(request: ArchiveRequest) {
  if (request.jobID) return db.jobs.findById(request.jobID);
  if (!safeName(request.jobName)) return null;
  const match = await db.jobs.findByName(request.jobName);
  const matches = match ? [match] : [];
  return matches.length === 1 ? matches[0] : null;
}

async function sampleArchive(request: ArchiveRequest): Promise<ArchiveResult> {
  const job = await resolveSampleJob(request);
  if (!job) throw new ArchiveDownloadError('Job not found or ambiguous', 404);
  if (!isLocalWorker(job.worker_id)) {
    if (!job.remote_job_id) throw new ArchiveDownloadError('Remote job is unavailable', 404);
    const worker = await getRemoteWorker(job.worker_id);
    const result = await remoteJson<ArchiveResult>(worker, '/api/zip', {
      method: 'POST',
      body: JSON.stringify({ zipTarget: 'samples', jobID: job.remote_job_id, jobName: job.name }),
    });
    return {
      zipPath: makeRemoteAssetRef(job.id, 'file', result.zipPath),
      fileName: result.fileName,
    };
  }

  const trainingRoot = await fsp.realpath(await getJobTrainingRoot(job));
  const requestedJobRoot = path.resolve(trainingRoot, jobStorageKey(job));
  if (!isPathInside(trainingRoot, requestedJobRoot)) throw new ArchiveDownloadError('Invalid job output path', 400);
  const jobRoot = await fsp.realpath(requestedJobRoot);
  if (!isPathInside(trainingRoot, jobRoot)) throw new ArchiveDownloadError('Invalid job output path', 400);
  const samplesRoot = await fsp.realpath(path.join(jobRoot, 'samples')).catch(() => null);
  if (!samplesRoot || !isPathInside(jobRoot, samplesRoot)) {
    throw new ArchiveDownloadError('Samples folder not found', 404);
  }
  const files = await collectFiles(samplesRoot, false);
  if (files.length === 0) throw new ArchiveDownloadError('Samples folder is empty', 404);
  const outputPath = path.join(jobRoot, 'samples.zip');
  await writeArchive(
    outputPath,
    files.map(source => ({ source, name: path.join('samples', path.relative(samplesRoot, source)) })),
  );

  return { zipPath: outputPath, fileName: 'samples.zip' };
}

export async function createRequestedArchive(request: ArchiveRequest): Promise<ArchiveResult> {
  return request.zipTarget === 'samples' ? sampleArchive(request) : datasetArchive(request);
}
