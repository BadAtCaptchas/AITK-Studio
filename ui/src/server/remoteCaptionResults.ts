import { randomUUID } from 'crypto';
import fs from 'fs';
import fsp from 'fs/promises';
import path from 'path';
import { Readable, Transform } from 'stream';
import { pipeline } from 'stream/promises';
import type { Job } from '../types';
import { MAX_IMPORT_BYTES } from './archiveImports';
import { invalidateDatasetListingForPath } from './datasetListing';
import { extractZipSafely, getExtractedDatasetPath, readDatasetExportManifest } from './datasetTransfer';
import { db, type JobUpdateInput } from './db';
import { claimJobMaintenance } from './jobAttempts';
import { decodeJobCursor, encodeJobCursor } from './jobsApiList';
import { assertPlainDatasetPath } from './plainDatasetCommand';
import { ENCRYPTED_DATASETS_REMOVED_CODE, ENCRYPTED_DATASETS_REMOVED_MESSAGE } from './plainDatasets';
import { LeaseBusyError, withProcessLease } from './processLease';
import { publishDatasetDirectory } from './publishDatasetDirectory';
import {
  getJobRemoteCaptionState,
  getRemoteCaptionState,
  patchRemoteCaptionState,
  type RemoteCaptionState,
} from './remoteCaptionJobs';
import { mergePlainCaptionDataset } from './remoteCaptionMerge';
import { resolveDatasetDirectoryInsideRoot } from './remoteCaptionSecurity';
import {
  getRemoteBackgroundPollEligibility,
  getRemoteWorker,
  isLocalWorker,
  noteRemoteBackgroundPollFailure,
  noteRemoteBackgroundPollSuccess,
  remoteFetch,
  remoteJson,
  syncRemoteJob,
} from './remoteClient';
import { getDatasetsRoot } from './settings';
import { safeNameSegment } from './trainingJobTransfer';

declare global {
  var __aitkRemoteCaptionResultSyncs: Set<string> | undefined;
}

function activeSyncs() {
  if (!globalThis.__aitkRemoteCaptionResultSyncs) {
    globalThis.__aitkRemoteCaptionResultSyncs = new Set();
  }
  return globalThis.__aitkRemoteCaptionResultSyncs;
}

function nowIso() {
  return new Date().toISOString();
}

export async function writeBoundedResponseBodyToFile(
  response: Response,
  targetPath: string,
  maxBytes = MAX_IMPORT_BYTES,
): Promise<void> {
  if (!response.body) throw new Error('Remote worker returned an empty dataset archive');
  const declaredLength = Number(response.headers.get('content-length') || '');
  if (Number.isFinite(declaredLength) && declaredLength > maxBytes) {
    throw new Error(`Remote dataset archive exceeds the maximum size limit (${maxBytes} bytes)`);
  }

  await fsp.mkdir(path.dirname(targetPath), { recursive: true });
  let totalBytes = 0;
  const byteLimiter = new Transform({
    transform(chunk: Buffer, _encoding, callback) {
      totalBytes += chunk.length;
      if (totalBytes > maxBytes) {
        callback(new Error(`Remote dataset archive exceeds the maximum size limit (${maxBytes} bytes)`));
        return;
      }
      callback(null, chunk);
    },
  });

  try {
    await pipeline(Readable.fromWeb(response.body as any), byteLimiter, fs.createWriteStream(targetPath));
  } catch (error) {
    await fsp.rm(targetPath, { force: true }).catch(() => undefined);
    throw error;
  }
}

async function updateRemoteCaptionState(
  job: Job,
  patch: Partial<RemoteCaptionState>,
  extraJobPatch: JobUpdateInput = {},
) {
  const jobConfig = JSON.parse(job.job_config);
  const nextConfig = patchRemoteCaptionState(jobConfig, patch);
  const updated = await db.jobs.updateIf(
    job.id,
    { attempt_id: job.attempt_id ?? null, status: job.status, updated_at: new Date(job.updated_at) },
    {
      ...extraJobPatch,
      job_config: JSON.stringify(nextConfig),
      remote_sync_at: new Date(),
    },
  );
  if (!updated) throw new Error('Caption result ownership changed');
  return updated;
}

async function importDatasetFallback(datasetsRoot: string, sourceDatasetPath: string, preferredName: string) {
  await assertPlainDatasetPath(sourceDatasetPath, path.dirname(sourceDatasetPath));
  await fsp.mkdir(datasetsRoot, { recursive: true });
  const baseName = safeNameSegment(preferredName, 'dataset');
  for (let suffix = 1; suffix < 10_000; suffix += 1) {
    const candidateName = suffix === 1 ? baseName : `${baseName}_${suffix}`;
    const targetPath = path.join(datasetsRoot, candidateName);
    if (fs.existsSync(targetPath)) continue;
    try {
      await publishDatasetDirectory(sourceDatasetPath, targetPath);
      invalidateDatasetListingForPath(targetPath);
      return targetPath;
    } catch (error: unknown) {
      const code = error && typeof error === 'object' && 'code' in error ? String(error.code) : '';
      if (code === 'EEXIST' || fs.existsSync(targetPath)) continue;
      throw error;
    }
  }
  throw new Error('Could not allocate an available fallback dataset folder name');
}

async function mergeRemoteCaptionDataset(
  _job: Job,
  state: RemoteCaptionState,
  sourceDatasetPath: string,
  manifestName: string,
) {
  if (state.encrypted) {
    throw new Error(`${ENCRYPTED_DATASETS_REMOVED_CODE}: ${ENCRYPTED_DATASETS_REMOVED_MESSAGE}`);
  }
  const originalDatasetPath = path.resolve(state.originalDatasetPath);
  const datasetsRoot = await getDatasetsRoot();
  const originalExists = fs.existsSync(originalDatasetPath) && fs.statSync(originalDatasetPath).isDirectory();
  let realOriginalDatasetPath = originalDatasetPath;

  if (originalExists) {
    realOriginalDatasetPath = await resolveDatasetDirectoryInsideRoot(originalDatasetPath, datasetsRoot);
  }

  if (!originalExists) {
    const importedFallbackPath = await importDatasetFallback(
      datasetsRoot,
      sourceDatasetPath,
      manifestName || state.originalDatasetName,
    );
    return {
      jobPatch: { job_ref: importedFallbackPath },
      statePatch: { importedFallbackPath },
      mergeStats: { copied: 0, skipped: 0, fallback: true },
    };
  }

  const mergeStats = await mergePlainCaptionDataset(sourceDatasetPath, realOriginalDatasetPath, {
    captionExtension: state.captionExtension,
    recaption: state.recaption,
  });
  invalidateDatasetListingForPath(realOriginalDatasetPath);
  return { jobPatch: {}, statePatch: {}, mergeStats };
}

async function cleanupRemoteDataset(job: Job, state: RemoteCaptionState) {
  if (!state.remoteDatasetName || isLocalWorker(job.worker_id)) return null;
  try {
    const worker = await getRemoteWorker(job.worker_id);
    await remoteJson(worker, '/api/datasets/delete', {
      method: 'POST',
      body: JSON.stringify({ name: state.remoteDatasetName }),
    });
    return null;
  } catch (error) {
    return error instanceof Error ? error.message : 'Failed to delete remote staging dataset';
  }
}

async function syncOwnedRemoteCaptionResult(
  job: Job,
  options: { force?: boolean; retryFailed?: boolean; background?: boolean } = {},
) {
  if (isLocalWorker(job.worker_id) || !job.remote_job_id) return job;
  const state = getJobRemoteCaptionState(job);
  if (!state) return job;
  if (state.downloadStatus === 'merged' && !options.force) return job;
  if (state.downloadStatus === 'failed' && !options.force && !options.retryFailed) return job;
  if (job.status !== 'editing') return job;
  if (!state.remoteDatasetName) return job;

  const background = options.background !== false;
  const worker = await getRemoteWorker(job.worker_id);
  const pollFeature = `remote caption result sync ${job.id}`;
  if (background) {
    const eligibility = await getRemoteBackgroundPollEligibility(worker, pollFeature);
    if (!eligibility.allowed) return job;
  }

  const syncs = activeSyncs();
  if (syncs.has(job.id)) return job;
  syncs.add(job.id);

  const datasetsRoot = await getDatasetsRoot();
  let workRoot: string | null = null;
  let workingJob = job;
  let markedDownloading = false;

  try {
    const downloadStartedAt = nowIso();
    workingJob = await updateRemoteCaptionState(workingJob, {
      downloadStatus: 'downloading',
      completedAt: state.completedAt || nowIso(),
      downloadStartedAt,
      lastError: null,
    });
    markedDownloading = true;

    await fsp.mkdir(datasetsRoot, { recursive: true });
    workRoot = await fsp.mkdtemp(path.join(datasetsRoot, `.aitk-remote-caption-result-${job.id}-`));
    const zipPath = path.join(workRoot, 'dataset.zip');
    const extractRoot = path.join(workRoot, 'extract');

    let remoteResponse: Response;
    try {
      remoteResponse = await remoteFetch(worker, '/api/datasets/export', {
        method: 'POST',
        body: JSON.stringify({ datasetName: state.remoteDatasetName }),
        headers: { 'Content-Type': 'application/json' },
      });
      if (background) noteRemoteBackgroundPollSuccess(worker, pollFeature);
    } catch (error) {
      if (background && noteRemoteBackgroundPollFailure(worker, error, pollFeature)) {
        if (markedDownloading) {
          return updateRemoteCaptionState(
            workingJob,
            {
              downloadStatus: state.downloadStatus,
              downloadStartedAt: state.downloadStartedAt,
              lastError: state.lastError ?? null,
            },
            {
              info: job.info,
              remote_error: job.remote_error,
            },
          );
        }
        return job;
      }
      throw error;
    }
    await writeBoundedResponseBodyToFile(remoteResponse, zipPath);
    await extractZipSafely(zipPath, extractRoot);

    const manifest = await readDatasetExportManifest(extractRoot);
    const datasetSource = getExtractedDatasetPath(extractRoot, manifest.dataset.archivePath);
    if (!fs.existsSync(datasetSource) || !fs.statSync(datasetSource).isDirectory()) {
      throw new Error('Remote caption dataset payload missing from archive');
    }

    const currentState = getRemoteCaptionState(JSON.parse(workingJob.job_config)) || state;
    const merged = await mergeRemoteCaptionDataset(workingJob, currentState, datasetSource, manifest.dataset.name);
    const cleanupError = await cleanupRemoteDataset(workingJob, currentState);
    const mergedAt = nowIso();
    const importedFallbackPath =
      'importedFallbackPath' in merged.statePatch ? merged.statePatch.importedFallbackPath : '';
    const usedFallback = 'fallback' in merged.mergeStats && merged.mergeStats.fallback === true;
    return await updateRemoteCaptionState(
      workingJob,
      {
        ...merged.statePatch,
        downloadStatus: 'merged',
        downloadedAt: mergedAt,
        mergedAt,
        downloadStartedAt: undefined,
        cleanupError,
        lastError: null,
      },
      {
        ...merged.jobPatch,
        remote_error: cleanupError,
        info: usedFallback
          ? `Remote captions imported as ${path.basename(importedFallbackPath || '')}`
          : `Remote captions merged (${merged.mergeStats.copied} copied, ${merged.mergeStats.skipped} skipped)`,
      },
    );
  } catch (error) {
    const message = error instanceof Error ? error.message : 'Remote caption result download failed';
    const latest = await db.jobs.findById(workingJob.id).catch(() => null);
    const latestState = latest ? getJobRemoteCaptionState(latest) : null;
    if (latest && latestState?.downloadStatus === 'merged') {
      return latest;
    }
    return updateRemoteCaptionState(
      workingJob,
      {
        downloadStatus: 'failed',
        downloadStartedAt: undefined,
        lastError: message,
      },
      {
        info: `Remote caption sync failed: ${message}`,
        remote_error: message,
      },
    );
  } finally {
    syncs.delete(job.id);
    if (workRoot) {
      await fsp.rm(workRoot, { recursive: true, force: true }).catch(() => undefined);
    }
  }
}

export async function syncRemoteCaptionResultForJob(
  job: Job,
  options: { force?: boolean; retryFailed?: boolean; background?: boolean } = {},
): Promise<Job> {
  if (!['completed', 'editing'].includes(job.status) || isLocalWorker(job.worker_id) || !job.remote_job_id) return job;
  const state = getJobRemoteCaptionState(job);
  if (
    !state ||
    (job.status === 'completed' &&
      ((state.downloadStatus === 'merged' && !options.force) ||
        (state.downloadStatus === 'failed' && !options.force && !options.retryFailed)))
  ) {
    return job;
  }
  try {
    return await withProcessLease('caption-result:' + job.id, async () => {
      let fresh = await db.jobs.findById(job.id);
      const recoveryKey = 'caption-result-owner:' + job.id;
      const recovery = await db.runtime.get(recoveryKey);
      // Acquiring this lease proves any previous merger is dead. Restore only
      // the exact maintenance attempt recorded before its claim.
      if (fresh?.status === 'editing' && recovery?.value === fresh.attempt_id) {
        fresh = await db.jobs.updateIf(
          fresh.id,
          { attempt_id: fresh.attempt_id ?? null, status: 'editing' },
          { status: 'completed' },
        );
      }
      if (!fresh || fresh.status !== 'completed') return fresh || job;
      const attemptID = randomUUID();
      if (!(await db.runtime.compareAndSwap(recoveryKey, recovery?.version ?? null, attemptID))) return fresh;
      const claimed = await claimJobMaintenance(fresh, 'editing', attemptID);
      if (!claimed) return fresh;
      let result = claimed;
      try {
        result = await syncOwnedRemoteCaptionResult(claimed, options);
      } finally {
        const restored = await db.jobs.updateIf(
          claimed.id,
          { attempt_id: claimed.attempt_id ?? null, status: 'editing' },
          { status: 'completed' },
        );
        if (restored) {
          result = restored;
          const owner = await db.runtime.get(recoveryKey);
          if (owner && owner.value === claimed.attempt_id) await db.runtime.delete(recoveryKey, owner.version);
        }
      }
      return result;
    });
  } catch (error) {
    if (error instanceof LeaseBusyError) return job;
    throw error;
  }
}

export async function syncRemoteCaptionResults() {
  const prior = await db.runtime.get('caption-sync:cursor');
  const before = decodeJobCursor(typeof prior?.value === 'string' ? prior.value : null);
  const jobs = await db.jobs.list({ job_type: 'caption', limit: 25, before });
  const results: Job[] = [];
  for (const job of jobs) {
    if (isLocalWorker(job.worker_id) || !job.remote_job_id || !getJobRemoteCaptionState(job)) continue;
    const synced = await syncRemoteJob(job);
    results.push(await syncRemoteCaptionResultForJob(synced));
  }
  await db.runtime.compareAndSwap(
    'caption-sync:cursor',
    prior?.version ?? null,
    jobs.length === 25 ? encodeJobCursor(jobs[jobs.length - 1]) : '',
  );
  return results;
}
