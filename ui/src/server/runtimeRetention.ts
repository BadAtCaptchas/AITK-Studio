import { db } from './db';
import { isRecord } from './commandInput';

const TERMINAL_RETENTION_MS = 7 * 24 * 60 * 60 * 1000;
const TERMINAL_STATES = new Set(['completed', 'failed', 'canceled', 'stopped', 'error']);

function recordTimestampMs(value: Record<string, unknown>): number | null {
  for (const field of ['endedAt', 'completedAt', 'updatedAt', 'createdAt']) {
    const raw = value[field];
    if (typeof raw === 'string') {
      const parsed = Date.parse(raw);
      if (Number.isFinite(parsed)) return parsed;
    }
  }
  return null;
}

/** Bounded rotating cleanup; CAS prevents deleting a concurrently refreshed record. */
export async function cleanupAuthRecords(): Promise<void> {
  const prefixes = ['session:', 'login-limit:', 'attempt:', 'operation:', 'start-command:', 'operation-resource:'] as const;
  for (const prefix of prefixes) {
    const key = 'retention-cursor:' + prefix;
    const cursor = await db.runtime.get(key);
    const rows = await db.runtime.list(prefix, 500, typeof cursor?.value === 'string' ? cursor.value : '');
    const now = Date.now();
    for (const row of rows) {
      const value = row.value;
      if (prefix === 'operation-resource:') {
        if (typeof value === 'string') {
          const op = await db.runtime.get(`operation:${value}`);
          if (!op || (isRecord(op.value) && typeof op.value.state === 'string' && TERMINAL_STATES.has(op.value.state))) {
            const ts = op && isRecord(op.value) ? recordTimestampMs(op.value) : 0;
            if (!op || (ts !== null && now - ts >= TERMINAL_RETENTION_MS)) {
              await db.runtime.delete(row.key, row.version);
            }
          }
        }
        continue;
      }
      if (!isRecord(value)) continue; // Revocation-generation records are retained.
      let expired = false;
      if (prefix === 'session:') {
        expired =
          typeof value.expiresAt === 'number' &&
          typeof value.idleExpiresAt === 'number' &&
          Math.min(value.expiresAt, value.idleExpiresAt) <= now;
      } else if (prefix === 'login-limit:') {
        expired = typeof value.bucket === 'number' && value.bucket < Math.floor(now / 60_000) - 1;
      } else if (prefix === 'attempt:') {
        const status = typeof value.status === 'string' ? value.status : '';
        const ts = recordTimestampMs(value);
        expired = TERMINAL_STATES.has(status) && ts !== null && now - ts >= TERMINAL_RETENTION_MS;
      } else if (prefix === 'operation:') {
        const state = typeof value.state === 'string' ? value.state : '';
        const ts = recordTimestampMs(value);
        expired = TERMINAL_STATES.has(state) && ts !== null && now - ts >= TERMINAL_RETENTION_MS;
      } else if (prefix === 'start-command:') {
        const ts = recordTimestampMs(value);
        expired = ts !== null && now - ts >= TERMINAL_RETENTION_MS;
      }
      if (expired) await db.runtime.delete(row.key, row.version);
    }
    await db.runtime.compareAndSwap(key, cursor?.version ?? null, rows.length === 500 ? rows.at(-1)!.key : '');
  }
}
