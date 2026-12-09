import fsp from 'fs/promises';
import { startJobNow } from '../../cron/actions/startJob';
import { configContractErrors } from '../domain/configContract';
import type { Job, RemoteStartProgress } from '../types';
import { db } from './db';
import { continuationProcesses, validateContinuationSources } from './loraContinuation';
import { beginOperationCommit, checkpointOperation, getOperation } from './operations';
import {
  ENCRYPTED_DATASETS_REMOVED_CODE,
  ENCRYPTED_DATASETS_REMOVED_MESSAGE,
  hasObsoleteEncryptedDatasetsInJobConfig,
} from './plainDatasets';
import { LeaseBusyError } from './processLease';
import { assertPythonRuntimeReady } from './pythonPath';
import { withLocalQueueTransition } from './queueCoordination';
import { dispatchRemoteCaptionJob, isRemoteCaptionDispatchError } from './remoteCaptionDispatch';
import {
  getRemoteWorker,
  isLocalWorker,
  remoteJson,
  syncRemoteJob,
  uploadBundleToWorker,
} from './remoteClient';
import { syncRemoteDatasetsForJobConfig } from './remoteDatasetSync';
import { isAnyRemoteOllamaCaptionJob } from './secureRemoteCaptionJobs';
import { createRemoteTrainingJobBundle } from './trainingJobBundle';

type RemoteStartProgressCallback = (
  progress: Partial<
    Pick<
      RemoteStartProgress,
      | 'status'
      | 'message'
      | 'percent'
      | 'datasetName'
      | 'bytesProcessed'
      | 'bytesTotal'
      | 'warnings'
      | 'error'
      | 'remoteJobID'
    >
  >,
) => void;

export type PreparedJobStart = {
  jobID: string;
  job: Job;
  jobConfig: any;
};

export type JobStartErrorPayload = {
  error: string;
  code?: string;
};

export class JobStartError extends Error {
  status: number;
  payload: JobStartErrorPayload;

  constructor(payload: JobStartErrorPayload, status: number) {
    super(payload.error);
    this.name = 'JobStartError';
    this.status = status;
    this.payload = payload;
  }
}

function failStart(payload: JobStartErrorPayload, status: number): never {
  throw new JobStartError(payload, status);
}

export function isValidJobId(jobID: string) {
  return /^[a-zA-Z0-9_-]+$/.test(jobID);
}

export async function prepareJobStart(
  jobID: string,
  options: { allowQueued?: boolean; operationID?: string } = {},
): Promise<PreparedJobStart> {
  if (!isValidJobId(jobID)) {
    failStart({ error: 'Invalid job ID' }, 400);
  }

  const job = await db.jobs.findById(jobID);
  if (!job) {
    failStart({ error: 'Job not found' }, 404);
  }
  if (
    !(options.operationID && job.attempt_id === options.operationID) &&
    !['stopped', 'error', 'completed', ...(options.allowQueued ? ['queued'] : [])].includes(job.status)
  ) {
    failStart({ error: 'Job already has an active or queued attempt', code: 'JOB_ACTIVE' }, 409);
  }
  if (isLocalWorker(job.worker_id)) {
    try {
      await assertPythonRuntimeReady();
    } catch (error) {
      failStart(
        { error: error instanceof Error ? error.message : 'Python runtime unavailable', code: 'PYTHON_NOT_READY' },
        409,
      );
    }
  }
  let jobConfig: any;
  try {
    jobConfig = JSON.parse(job.job_config);
  } catch {
    failStart({ error: 'Invalid job config' }, 400);
  }

  const contractErrors = configContractErrors(jobConfig, {
    deviceBackend: isLocalWorker(job.worker_id) ? (process.platform === 'darwin' ? 'mps' : 'cuda') : undefined,
  });
  if (contractErrors.length) failStart({ error: contractErrors[0], code: 'INVALID_CONFIG' }, 400);

  if (await hasObsoleteEncryptedDatasetsInJobConfig(jobConfig)) {
    failStart({ error: ENCRYPTED_DATASETS_REMOVED_MESSAGE, code: ENCRYPTED_DATASETS_REMOVED_CODE }, 410);
  }
  if (continuationProcesses(jobConfig).length) {
    try {
      if (!isLocalWorker(job.worker_id)) {
        const { fetchWorkerHealth } = await import('./remoteClient');
        const health = await fetchWorkerHealth(await getRemoteWorker(job.worker_id));
        if (health.loraContinuationVersion !== 1) {
          throw new Error('Update the selected worker: LoRA continuation is not supported by its current version.');
        }
      }
      if (!job.remote_job_id) {
        const { getJobTrainingRoot } = await import('./trainingPaths');
        const { jobStorageKey } = await import('../utils/jobIdentity');
        const { default: path } = await import('path');
        await validateContinuationSources(
          jobConfig,
          path.join(await getJobTrainingRoot(job), jobStorageKey(job)),
          job.worker_id || 'local',
        );
      }
    } catch (error) {
      failStart(
        { error: error instanceof Error ? error.message : 'Continuation preflight failed', code: 'INVALID_CONFIG' },
        400,
      );
    }
  }
  if (isLocalWorker(job.worker_id)) await assertPythonRuntimeReady(jobConfig.config?.process?.[0]?.model?.arch);

  return {
    jobID,
    job,
    jobConfig,
  };
}

async function queueLocalJob(prepared: PreparedJobStart, options: { startQueue?: boolean; info?: string } = {}) {
  const { job, jobID } = prepared;
  return withLocalQueueTransition(job.gpu_ids, async () => {
    const newQueuePosition = (await db.jobs.maxQueuePosition()) + 1000;
    const queued = await db.jobs.updateIf(
      jobID,
      {
        attempt_id: job.attempt_id ?? null,
        status: job.status,
        updated_at: new Date(job.updated_at),
      },
      {
        queue_position: newQueuePosition,
        status: 'queued',
        stop: false,
        return_to_queue: false,
        info: options.info || 'Job queued',
      },
    );
    if (!queued) failStart({ error: 'Job changed while starting. Refresh and retry.', code: 'JOB_CHANGED' }, 409);

    try {
      const queue = await db.queues.findByGpuIds(job.gpu_ids);
      if (!queue) {
        await db.queues.create({
          gpu_ids: job.gpu_ids,
          is_running: options.startQueue === true,
        });
      } else if (options.startQueue === true && !queue.is_running) {
        await db.queues.update(queue.id, { is_running: true });
      }
    } catch (error) {
      await db.jobs.updateIf(
        jobID,
        { attempt_id: queued.attempt_id ?? null, status: 'queued', updated_at: new Date(queued.updated_at) },
        { status: job.status, info: 'Queue preparation failed; retry the start command' },
      );
      throw error;
    }

    return (await db.jobs.findById(jobID)) || job;
  }).catch((error: unknown) => {
    if (error instanceof LeaseBusyError) failStart({ error: 'Queue is busy. Retry shortly.', code: 'QUEUE_BUSY' }, 409);
    throw error;
  });
}

function scaleUploadPercent(loaded: number, total: number, start: number, end: number) {
  if (total <= 0) return start;
  return start + (end - start) * Math.min(1, loaded / total);
}

export async function assertPreparedJobCanStart(prepared: PreparedJobStart) {
  if (await hasObsoleteEncryptedDatasetsInJobConfig(prepared.jobConfig)) {
    failStart({ error: ENCRYPTED_DATASETS_REMOVED_MESSAGE, code: ENCRYPTED_DATASETS_REMOVED_CODE }, 410);
  }
}

export async function startPreparedJob(
  prepared: PreparedJobStart,
  options: {
    startQueue?: boolean;
    queueInfo?: string;
    onRemoteStartProgress?: RemoteStartProgressCallback;
    operationID?: string;
  } = {},
): Promise<Job> {
  const { job, jobID, jobConfig } = prepared;
  await assertPreparedJobCanStart(prepared);

  if (!isLocalWorker(job.worker_id)) {
    try {
      const worker = await getRemoteWorker(job.worker_id);
      const onProgress = options.onRemoteStartProgress;
      onProgress?.({
        status: 'preparing',
        message: `Preparing ${worker.name}`,
        percent: 2,
        datasetName: null,
        bytesProcessed: 0,
        bytesTotal: 0,
      });

      if (job.job_type === 'caption') {
        return dispatchRemoteCaptionJob({
          job,
          jobConfig,
          operationID: options.operationID,
          worker,
        });
      }

      let remoteJobId = job.remote_job_id;
      let remoteJobConfig = jobConfig;
      let remoteWarnings: string[] = [];

      if (!remoteJobId) {
        const datasetSync = await syncRemoteDatasetsForJobConfig(jobConfig, worker, {
          operationID: options.operationID,
          onProgress: progress =>
            onProgress?.({
              status: progress.status,
              message: progress.message,
              percent: progress.percent,
              datasetName: progress.datasetName,
              bytesProcessed: progress.bytesProcessed ?? 0,
              bytesTotal: progress.bytesTotal ?? 0,
            }),
        });
        remoteJobConfig = datasetSync.jobConfig;
        remoteWarnings = datasetSync.warnings;

        onProgress?.({
          status: 'zipping-job',
          message: 'Preparing remote job bundle',
          percent: 70,
          datasetName: null,
          bytesProcessed: 0,
          bytesTotal: 0,
          warnings: remoteWarnings,
        });
        const priorOperation = options.operationID ? await getOperation(options.operationID) : null;
        const cachedPath = priorOperation?.checkpoint.bundleZipPath;
        const cacheExists =
          typeof cachedPath === 'string' &&
          (await fsp
            .stat(cachedPath)
            .then(stat => stat.isFile())
            .catch(() => false));
        const bundle =
          cacheExists && typeof cachedPath === 'string'
            ? { zipPath: cachedPath, warnings: [] as string[] }
            : await createRemoteTrainingJobBundle(jobID, {
                includeDatasets: false,
                checkpointMode: 'all',
                targetWorker: worker,
                targetJobConfig: remoteJobConfig,
              });
        if (options.operationID) {
          await checkpointOperation(options.operationID, 'bundle-ready', { bundleZipPath: bundle.zipPath });
        }

        try {
          const bundleStat = await fsp.stat(bundle.zipPath);
          onProgress?.({
            status: 'uploading-job',
            message: 'Uploading remote job bundle',
            percent: 75,
            datasetName: null,
            bytesProcessed: 0,
            bytesTotal: bundleStat.size,
            warnings: remoteWarnings,
          });
          const imported = await uploadBundleToWorker(
            worker,
            bundle.zipPath,
            job.gpu_ids,
            progress => {
              const uploadComplete = progress.total > 0 && progress.loaded >= progress.total;
              onProgress?.({
                status: uploadComplete ? 'importing-job' : 'uploading-job',
                message: uploadComplete ? 'Importing remote job on worker' : 'Uploading remote job bundle',
                percent: scaleUploadPercent(progress.loaded, progress.total, 75, 88),
                datasetName: null,
                bytesProcessed: uploadComplete ? 0 : progress.loaded,
                bytesTotal: uploadComplete ? 0 : progress.total,
                warnings: remoteWarnings,
              });
            },
            options.operationID ? `job-${options.operationID}` : undefined,
          );
          remoteJobId = imported.job.id;
          if (options.operationID) {
            await checkpointOperation(options.operationID, 'remote-job-identified', { remoteJobID: remoteJobId });
          }
          const localJobConfig = {
            ...jobConfig,
            config: {
              ...(jobConfig?.config || {}),
              name: imported.job.name,
            },
          };
          await db.jobs.updateIf(
            jobID,
            { attempt_id: job.attempt_id ?? null },
            {
              name: imported.job.name,
              gpu_ids: imported.job.gpu_ids,
              job_config: JSON.stringify(localJobConfig),
              remote_job_id: imported.job.id,
              remote_error: [...remoteWarnings, ...bundle.warnings, ...(imported.warnings || [])].join('\n') || null,
              remote_sync_at: new Date(),
            },
          );
          remoteWarnings = [...remoteWarnings, ...bundle.warnings, ...(imported.warnings || [])];
          onProgress?.({
            status: 'uploading-job',
            message: 'Remote job uploaded',
            percent: 89,
            bytesProcessed: bundleStat.size,
            bytesTotal: bundleStat.size,
            warnings: remoteWarnings,
            remoteJobID: imported.job.id,
          });
        } finally {
          if (!options.operationID) await fsp.rm(bundle.zipPath, { force: true }).catch(() => undefined);
        }
      }

      onProgress?.({
        status: 'starting',
        message: 'Starting remote job',
        percent: 92,
        datasetName: null,
        bytesProcessed: 0,
        bytesTotal: 0,
        warnings: remoteWarnings,
        remoteJobID: remoteJobId,
      });
      const remoteStartInit: RequestInit = {
        method: 'POST',
        body: JSON.stringify({
          idempotencyKey: options.operationID,
        }),
      };
      if (options.operationID) {
        await beginOperationCommit(options.operationID, 'starting-remote-job');
        await checkpointOperation(options.operationID, 'start-requested', { remoteJobID: remoteJobId });
      }
      await remoteJson(worker, `/api/jobs/${encodeURIComponent(remoteJobId)}/start`, remoteStartInit);
      onProgress?.({
        status: 'starting',
        message: 'Starting remote queue',
        percent: 96,
        warnings: remoteWarnings,
        remoteJobID: remoteJobId,
      });
      await remoteJson(worker, `/api/queue/${encodeURIComponent(job.gpu_ids)}/start`, { method: 'POST' });
      await db.queues
        .findByGpuIds(job.gpu_ids, job.worker_id)
        .then(queue =>
          queue
            ? db.queues.update(queue.id, { is_running: true })
            : db.queues.create({ worker_id: job.worker_id, gpu_ids: job.gpu_ids, is_running: true }),
        );
      const synced = await syncRemoteJob({
        ...(await db.jobs.findById(jobID))!,
        remote_job_id: remoteJobId,
      });
      onProgress?.({
        status: 'completed',
        message: 'Remote job started',
        percent: 100,
        warnings: remoteWarnings,
        remoteJobID: remoteJobId,
      });
      return synced;
    } catch (error) {
      if (error instanceof JobStartError) throw error;
      const message = error instanceof Error ? error.message : 'Failed to start remote job';
      options.onRemoteStartProgress?.({
        status: 'failed',
        message: 'Remote start failed',
        percent: 100,
        error: message,
      });
      await db.jobs
        .updateIf(jobID, { attempt_id: job.attempt_id ?? null }, { remote_error: message, remote_sync_at: new Date() })
        .catch(() => undefined);
      failStart({ error: message }, isRemoteCaptionDispatchError(error) ? error.status : 502);
    }
  }

  if (isAnyRemoteOllamaCaptionJob(jobConfig)) {
    const started = await startJobNow(jobID);
    if (!started) failStart({ error: 'Job or selected devices are already active', code: 'JOB_ACTIVE' }, 409);
    return (await db.jobs.findById(jobID)) || job;
  }

  return queueLocalJob(prepared, { startQueue: options.startQueue, info: options.queueInfo });
}

export async function startJobFromRequest(jobID: string) {
  const prepared = await prepareJobStart(jobID);
  return startPreparedJob(prepared, { startQueue: prepared.job.job_type === 'train' });
}
