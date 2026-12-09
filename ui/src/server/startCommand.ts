import { db } from './db';
import { LeaseBusyError, withProcessLease } from './processLease';
import { JobStartError } from './jobStart';
import { isRecord } from './commandInput';
import type { Job } from '../types';

/** A lost response to the same start command must never launch a second run. */
export async function idempotentStart(jobID: string, key: string | undefined, start: () => Promise<Job>): Promise<Job> {
  if (!key) return start();
  const recordKey = `start-command:${jobID}:${key}`;
  return withProcessLease(
    recordKey,
    async () => {
      const row = await db.runtime.get(recordKey);
      const job = await db.jobs.findById(jobID);
      if (!job) throw new JobStartError({ error: 'Job not found' }, 404);
      if (row && isRecord(row.value)) {
        const isActiveStatus = ['queued', 'starting', 'remote-starting', 'running', 'stopping'].includes(job.status);
        const hasAttemptRecord =
          job.attempt_id != null &&
          job.attempt_id !== row.value.beforeAttempt &&
          Boolean(await db.runtime.get(`attempt:${job.attempt_id}`));
        if (row.value.accepted === true || isActiveStatus || hasAttemptRecord) {
          await db.runtime.compareAndSwap(recordKey, row.version, { ...row.value, accepted: true });
          return job;
        }
      } else {
        if (
          !(await db.runtime.compareAndSwap(recordKey, null, {
            jobID,
            beforeAttempt: job.attempt_id ?? null,
            createdAt: new Date().toISOString(),
            accepted: false,
          }))
        )
          throw new JobStartError({ error: 'Start command is busy; retry', code: 'START_BUSY' }, 409);
      }
      try {
        const result = await start();
        const current = await db.runtime.get(recordKey);
        if (current)
          await db.runtime.compareAndSwap(recordKey, current.version, {
            jobID,
            accepted: true,
            completedAt: new Date().toISOString(),
          });
        return result;
      } catch (error) {
        const current = await db.runtime.get(recordKey);
        if (current && isRecord(current.value) && current.value.accepted !== true) {
          await db.runtime.delete(recordKey, current.version).catch(() => undefined);
        }
        throw error;
      }
    },
    { waitMs: 5_000 },
  ).catch((error: unknown) => {
    if (error instanceof LeaseBusyError) {
      throw new JobStartError({ error: 'Start command is still in progress. Retry shortly.', code: 'START_BUSY' }, 409);
    }
    throw error;
  });
}
