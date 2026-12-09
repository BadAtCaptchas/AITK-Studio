import { createHash, randomUUID } from 'crypto';
import { isRecord } from './commandInput';
import { db } from './db';
import { ENCRYPTED_DATASETS_REMOVED_MESSAGE } from './plainDatasets';
import { withProcessLease } from './processLease';

export type OperationInput =
  | { kind: 'remote-start'; jobID: string; configHash: string }
  | {
      kind: 'dataset-import' | 'job-import';
      uploadID: string;
      root: string;
      chunked: boolean;
      chunksTotal: number;
      expectedBytes: number | null;
      preferredName: string | null;
      gpuIds: string | null;
    };
export type OperationState = 'queued' | 'running' | 'retrying' | 'completed' | 'failed' | 'canceled';
export type Operation = {
  version: 1;
  id: string;
  input: OperationInput;
  resource: string;
  state: OperationState;
  phase: string;
  createdAt: string;
  updatedAt: string;
  attempts: number;
  nextAttemptAt: number;
  cancelRequested: boolean;
  checkpoint: Record<string, unknown>;
  progress: Record<string, unknown>;
  result: unknown;
  error: string | null;
};
const terminal = new Set<OperationState>(['completed', 'failed', 'canceled']);

function decode(value: unknown): Operation | null {
  if (
    !isRecord(value) ||
    value.version !== 1 ||
    typeof value.id !== 'string' ||
    !isRecord(value.input) ||
    !isRecord(value.checkpoint) ||
    !isRecord(value.progress) ||
    typeof value.state !== 'string'
  ) {
    throw new Error('Invalid persisted operation');
  }
  const kind = String(value.input.kind);
  if (kind === 'dataset-decrypt') {
    return null;
  }
  if (!['remote-start', 'dataset-import', 'job-import'].includes(kind)) {
    throw new Error('Invalid persisted operation');
  }
  if (value.state === 'needs-keys') {
    return {
      ...(value as unknown as Operation),
      state: 'failed',
      error: ENCRYPTED_DATASETS_REMOVED_MESSAGE,
    };
  }
  return value as Operation;
}

export function operationID(kind: OperationInput['kind'], key: string): string {
  return createHash('sha256')
    .update(JSON.stringify(['aitk-operation-v1', kind, key]))
    .digest('hex');
}

export async function getOperation(id: string): Promise<Operation | null> {
  if (!/^[a-f0-9]{64}$/.test(id)) return null;
  const row = await db.runtime.get(`operation:${id}`);
  return row ? decode(row.value) : null;
}

export async function updateOperation(
  id: string,
  patch: Partial<
    Pick<
      Operation,
      | 'state'
      | 'phase'
      | 'attempts'
      | 'nextAttemptAt'
      | 'cancelRequested'
      | 'checkpoint'
      | 'progress'
      | 'result'
      | 'error'
    >
  >,
): Promise<Operation> {
  for (let retry = 0; retry < 20; retry++) {
    const row = await db.runtime.get(`operation:${id}`);
    if (!row) throw new Error('Operation no longer exists');
    const current = decode(row.value);
    if (!current) throw new Error('Operation is obsolete');
    if (terminal.has(current.state)) return current;
    if (patch.cancelRequested && current.checkpoint.commitStarted === true)
      throw Object.assign(
        new Error(
          'Publication or remote start has begun. Wait for completion, then use the job stop or delete command.',
        ),
        { status: 409 },
      );
    if (current.cancelRequested && (patch.phase || patch.checkpoint))
      throw Object.assign(new Error('Operation canceled'), { code: 'OPERATION_CANCELED' });
    const next: Operation = {
      ...current,
      ...patch,
      checkpoint: { ...current.checkpoint, ...patch.checkpoint },
      progress: { ...current.progress, ...patch.progress },
      updatedAt: new Date().toISOString(),
    };
    if (await db.runtime.compareAndSwap(row.key, row.version, next)) return next;
  }
  throw new Error('Operation update is busy');
}

export async function activeOperationForResource(resource: string): Promise<Operation | null> {
  const row = await db.runtime.get(`operation-resource:${resource}`);
  if (!row || typeof row.value !== 'string') return null;
  const operation = await getOperation(row.value);
  return operation && !terminal.has(operation.state) ? operation : null;
}

/** The request only accepts work. The supervised worker owns execution and recovery. */
export async function enqueueOperation(input: OperationInput, key: string = randomUUID()): Promise<Operation> {
  const resource =
    input.kind === 'remote-start' ? `job:${input.jobID}` : `${input.kind}:${input.root}:${input.uploadID}`;
  return withProcessLease(`operation-resource:${resource}`, async () => {
    const id = operationID(input.kind, key);
    const prior = await getOperation(id);
    if (prior) {
      if (prior.resource !== resource || JSON.stringify(prior.input) !== JSON.stringify(input))
        throw Object.assign(new Error('Idempotency key was already used with different input'), { status: 409 });
      if (terminal.has(prior.state)) return prior;
    }
    const existing = await activeOperationForResource(resource);
    if (existing) {
      if (prior && prior.id !== existing.id)
        throw Object.assign(new Error('Another operation already owns this resource'), { status: 409 });
      if (JSON.stringify(existing.input) !== JSON.stringify(input))
        throw Object.assign(new Error('An operation with different input already owns this resource'), { status: 409 });
      await db.runtime.compareAndSwap(`operation-pending:${existing.id}`, null, existing.id);
      return existing;
    }
    const now = new Date().toISOString();
    const operation: Operation = prior ?? {
      version: 1,
      id,
      input,
      resource,
      state: 'queued',
      phase: 'prepared',
      createdAt: now,
      updatedAt: now,
      attempts: 0,
      nextAttemptAt: 0,
      cancelRequested: false,
      checkpoint: {},
      progress: {},
      result: null,
      error: null,
    };
    // A different resource has a different lease but can use the same command
    // key. Never link this resource to a record whose creation we did not win.
    if (!prior && !(await db.runtime.compareAndSwap(`operation:${id}`, null, operation)))
      throw Object.assign(new Error('Idempotency key was claimed concurrently. Retry the original request.'), {
        status: 409,
      });
    const owner = await db.runtime.get(`operation-resource:${resource}`);
    if (!(await db.runtime.compareAndSwap(`operation-resource:${resource}`, owner?.version ?? null, id)))
      throw new Error('Operation resource changed');
    // Separate pending index keeps historical operations out of the worker's bounded scan.
    await db.runtime.compareAndSwap(`operation-pending:${id}`, null, id);
    return operation;
  });
}

export async function runPendingOperations(
  execute: (operation: Operation) => Promise<unknown>,
  cleanup?: (operation: Operation) => Promise<void>,
  shouldContinue: () => boolean = () => true,
): Promise<void> {
  // Repair acceptance interrupted between linking the resource and writing the pending index.
  const repair = await db.runtime.get('operation-repair-cursor');
  const after = typeof repair?.value === 'string' ? repair.value : '';
  const resources = await db.runtime.list('operation-resource:', 32, after);
  for (const resource of resources) {
    if (typeof resource.value !== 'string') continue;
    const operation = await getOperation(resource.value);
    if (operation && !terminal.has(operation.state))
      await db.runtime.compareAndSwap(`operation-pending:${operation.id}`, null, operation.id);
  }
  await db.runtime.compareAndSwap(
    'operation-repair-cursor',
    repair?.version ?? null,
    resources.length === 32 ? resources.at(-1)!.key : '',
  );
  const pendingCursor = await db.runtime.get('operation-pending-cursor');
  const pending = await db.runtime.list(
    'operation-pending:',
    32,
    typeof pendingCursor?.value === 'string' ? pendingCursor.value : '',
  );
  await db.runtime.compareAndSwap(
    'operation-pending-cursor',
    pendingCursor?.version ?? null,
    pending.length === 32 ? pending.at(-1)!.key : '',
  );
  const visited = new Set<string>();
  const running = new Set<Promise<void>>();
  const activeKeys = new Set<string>();
  const runOne = async (row: (typeof pending)[number]) => {
    if (typeof row.value !== 'string') return;
    const operation = await getOperation(row.value);
    if (!operation) {
      await db.runtime.delete(row.key, row.version);
      return;
    }
    if (terminal.has(operation.state)) {
      await cleanup?.(operation);
      await db.runtime.delete(row.key, row.version);
      return;
    }
    if (operation.nextAttemptAt > Date.now() && !operation.cancelRequested) return;
    try {
      await withProcessLease(`operation:${operation.id}`, async lease => {
        const current = await getOperation(operation.id);
        if (!current || terminal.has(current.state)) return;
        if (current.cancelRequested) {
          const canceledOp = await updateOperation(current.id, {
            state: 'canceled',
            error: 'Canceled before the next operation phase',
          });
          await cleanup?.(canceledOp);
          await db.runtime.delete(row.key, row.version);
          return;
        }
        await updateOperation(current.id, { state: 'running', attempts: current.attempts + 1, error: null });
        try {
          const result = await execute(current);
          await lease.assertOwned();
          const completedOp = await updateOperation(current.id, {
            state: 'completed',
            phase: 'confirmed',
            result,
            error: null,
          });
          await cleanup?.(completedOp);
          await db.runtime.delete(row.key, row.version);
        } catch (error) {
          const message = error instanceof Error ? error.message : 'Operation failed';
          const canceled = isRecord(error) && error.code === 'OPERATION_CANCELED';
          const state: OperationState = canceled ? 'canceled' : current.attempts < 4 ? 'retrying' : 'failed';
          const updatedOp = await updateOperation(current.id, {
            state,
            error: message,
            nextAttemptAt: Date.now() + Math.min(60_000, 1000 * 2 ** current.attempts),
          });
          if (terminal.has(state)) {
            await cleanup?.(updatedOp);
            await db.runtime.delete(row.key, row.version);
          }
        }
      });
    } catch (error) {
      if (!isRecord(error) || error.status !== 409)
        console.error(
          `Operation ${operation.id} ownership check failed`,
          error instanceof Error ? error.message : 'unknown error',
        );
    }
  };
  // Refill a shared pool as slots free up. A large import cannot strand the work
  // assigned to its old lane, and new requests are admitted while it is running.
  let afterPending = pending.at(-1)?.key || '';
  let wrapped = false;
  let nextSweep = Date.now() + 1000;
  while (pending.length || running.size) {
    if (!shouldContinue()) pending.length = 0;
    if (Date.now() >= nextSweep) {
      visited.clear();
      nextSweep = Date.now() + 1000;
    }
    while (running.size < 2 && pending.length) {
      const row = pending.shift()!;
      if (visited.has(row.key) || activeKeys.has(row.key)) continue;
      visited.add(row.key);
      activeKeys.add(row.key);
      const work = runOne(row)
        .catch(error => {
          console.error('Operation processing failed', error instanceof Error ? error.message : 'Unknown error');
        })
        .finally(() => {
          running.delete(work);
          activeKeys.delete(row.key);
        });
      running.add(work);
    }
    if (running.size < 2 && shouldContinue()) {
      const rows = await db.runtime.list('operation-pending:', 32, afterPending);
      afterPending = rows.length === 32 ? rows.at(-1)!.key : '';
      pending.push(...rows.filter(row => !visited.has(row.key) && !activeKeys.has(row.key)));
      if (pending.length) continue;
      if (!afterPending && !wrapped) {
        wrapped = true;
        continue;
      }
      if (afterPending) continue;
    }
    if (!running.size) break;
    let timer: ReturnType<typeof setTimeout> | undefined;
    await Promise.race([
      ...running,
      new Promise<void>(resolve => {
        timer = setTimeout(resolve, Math.max(1, nextSweep - Date.now()));
      }),
    ]);
    if (timer) clearTimeout(timer);
    wrapped = false;
  }
}

export async function checkpointOperation(
  id: string,
  phase: string,
  checkpoint: Record<string, unknown> = {},
): Promise<Operation> {
  const operation = await getOperation(id);
  if (!operation || operation.cancelRequested)
    throw Object.assign(new Error('Operation canceled'), { code: 'OPERATION_CANCELED' });
  return updateOperation(id, { phase, checkpoint });
}

/** CAS makes cancellation and the first irreversible side effect mutually exclusive. */
export async function beginOperationCommit(id: string, phase: string): Promise<void> {
  const operation = await updateOperation(id, { phase, checkpoint: { commitStarted: true } });
  if (operation.cancelRequested || operation.state === 'canceled')
    throw Object.assign(new Error('Operation canceled'), { code: 'OPERATION_CANCELED' });
}

export function publicOperation(operation: Operation) {
  return {
    id: operation.id,
    kind: operation.input.kind,
    state: operation.state,
    phase: operation.phase,
    createdAt: operation.createdAt,
    updatedAt: operation.updatedAt,
    attempts: operation.attempts,
    canCancel: !terminal.has(operation.state) && operation.checkpoint.commitStarted !== true,
    progress: operation.progress,
    result: operation.result,
    error: operation.error,
  };
}
