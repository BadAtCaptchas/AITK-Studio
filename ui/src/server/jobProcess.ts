import os from 'os';
import { db } from './db';
import type { Job } from '../types';
import { cleanupAttemptHfTokenFiles } from './hfTokenEnv';
import { getProcessBirth, processBirthMatches } from './processBirth';

const ACTIVE_LOCAL_STATUSES = new Set(['starting', 'running', 'stopping']);
const LOCAL_JOB_PID_START_GRACE_MS = 2 * 60 * 1000;
const BOOT_CLOCK_SKEW_SEC = 5;

function isLocalWorkerId(workerId: string | null | undefined) {
  return !workerId || workerId === 'local';
}

export function isProcessRunning(pid: number | null | undefined) {
  if (typeof pid !== 'number' || !Number.isInteger(pid) || pid <= 0) {
    return false;
  }

  try {
    process.kill(pid, 0);
    return true;
  } catch (error: unknown) {
    return Boolean(error && typeof error === 'object' && 'code' in error && error.code === 'EPERM');
  }
}

export async function isAttemptProcessAlive(
  pid: number | null | undefined,
  startedAt?: number | null,
): Promise<boolean> {
  if (!isProcessRunning(pid) || typeof pid !== 'number') {
    return false;
  }
  // Legacy processes without recorded birth time retain conservative PID liveness.
  if (startedAt == null || !Number.isFinite(startedAt) || startedAt <= 0) {
    return true;
  }
  // Any process recorded strictly before the current OS boot cannot still be running,
  // even if its PID was reused by a privileged OS service returning EPERM.
  const bootTimeSec = Date.now() / 1000 - os.uptime();
  if (startedAt < bootTimeSec - BOOT_CLOCK_SKEW_SEC) {
    return false;
  }
  try {
    const actualBirth = await getProcessBirth(pid);
    if (actualBirth === null) return false;
    return processBirthMatches(actualBirth, startedAt);
  } catch {
    return true;
  }
}

function jobUpdatedAtMs(job: Job) {
  const value = job.updated_at instanceof Date ? job.updated_at.getTime() : Date.parse(String(job.updated_at));
  return Number.isFinite(value) ? value : Date.now();
}

export async function reconcileLocalJobProcess(job: Job | null): Promise<Job | null> {
  if (!job || !isLocalWorkerId(job.worker_id) || (!ACTIVE_LOCAL_STATUSES.has(job.status) && job.pid == null)) {
    return job;
  }

  if (job.pid == null) {
    if (Date.now() - jobUpdatedAtMs(job) > LOCAL_JOB_PID_START_GRACE_MS) {
      await cleanupAttemptHfTokenFiles(job.attempt_id);
      return db.jobs.updateIf(
        job.id,
        { attempt_id: job.attempt_id ?? null, status: job.status, updated_at: new Date(job.updated_at) },
        {
          status: job.stop || job.status === 'stopping' ? 'stopped' : job.return_to_queue ? 'queued' : 'error',
          return_to_queue: false,
          pid: null,
          info: 'Job was active but had no recorded process after restart. Start it again if needed.',
        },
      );
    }
    return job;
  }

  if (await isAttemptProcessAlive(job.pid, job.process_started_at)) {
    return job;
  }

  return finishObservedJobProcess(
    job,
    'error',
    `Job process ${job.pid} exited before reporting completion. Check the job log for launch errors.`,
  );
}

/** Call only after observing this process exit or proving its recorded identity is absent. */
export async function finishObservedJobProcess(
  job: Job,
  outcome: 'completed' | 'error',
  info: string,
): Promise<Job | null> {
  await cleanupAttemptHfTokenFiles(job.attempt_id);
  const current = await db.jobs.findById(job.id);
  if (!current || current.attempt_id !== job.attempt_id) return null;
  const isStillActive = ACTIVE_LOCAL_STATUSES.has(current.status);
  const status = !isStillActive
    ? current.status
    : current.stop || current.status === 'stopping'
      ? 'stopped'
      : current.return_to_queue
        ? 'queued'
        : outcome;
  const updated = await db.jobs.updateIf(
    job.id,
    { attempt_id: job.attempt_id ?? null, status: current.status, updated_at: new Date(current.updated_at) },
    {
      status,
      pid: null,
      process_started_at: null,
      ...(status === 'queued' || status === 'stopped' ? { return_to_queue: false, stop: false } : {}),
      info:
        !isStillActive
          ? current.info
          : status === 'queued'
            ? 'Returned to queue'
            : status === 'stopped'
              ? 'Job stopped'
              : info,
    },
  );
  if (updated && job.attempt_id) {
    const key = `attempt:${job.attempt_id}`,
      row = await db.runtime.get(key);
    if (row && row.value && typeof row.value === 'object') {
      await db.runtime.compareAndSwap(key, row.version, {
        ...row.value,
        status,
        endedAt: new Date().toISOString(),
      });
    }
  }
  return updated;
}
