import fs from 'fs/promises';
import path from 'path';
import { isPathWithinRoot } from './pathContainment';

const ACTIVE_TTL = 60_000;
const IDLE_TTL = 300_000;
const MAX_CACHE = 512;
const MAX_PENDING = 64;
const MAX_CONCURRENT = 2;
const MAX_ENTRIES = 250_000;
type Entry = { size?: number | null; scannedAt: number; active: boolean; generation: number; scan?: Promise<void> };
const entries = new Map<string, Entry>();
let running = 0;
const queue: (() => void)[] = [];

function missing(error: unknown) {
  return typeof error === 'object' && error !== null && 'code' in error && error.code === 'ENOENT';
}

/** Canonical local job folder, no root or descendant symlinks followed. */
export async function scanFolderSize(folder: string): Promise<number | null> {
  try {
    const root = path.resolve(folder);
    const stat = await fs.lstat(root);
    if (!stat.isDirectory() || stat.isSymbolicLink() || path.relative(await fs.realpath(root), root) !== '') return null;
    let total = 0;
    let visited = 0;
    const pending = [root];
    while (pending.length) {
      const dir = pending.pop()!;
      if (path.relative(await fs.realpath(dir), dir) !== '' || !isPathWithinRoot(root, dir)) return null;
      const handle = await fs.opendir(dir);
      for await (const item of handle) {
        if (++visited > MAX_ENTRIES) return null; // Never report a partial sum as the full size.
        if (item.isSymbolicLink()) continue;
        const child = path.join(dir, item.name);
        try {
          const childStat = await fs.lstat(child);
          if (childStat.isSymbolicLink()) continue;
          if (path.relative(await fs.realpath(child), child) !== '') return null;
          if (childStat.isDirectory()) pending.push(child);
          else if (childStat.isFile()) total += childStat.size;
        } catch (error) {
          if (!missing(error)) return null;
        }
      }
    }
    return Number.isSafeInteger(total) ? total : null;
  } catch {
    return null;
  }
}

function schedule(folder: string, entry: Entry) {
  const generation = entry.generation;
  entry.scan = new Promise<void>(resolve => {
    const run = () => {
      running++;
      void scanFolderSize(folder).then(size => {
        if (entry.generation === generation) {
          entry.size = size;
          entry.scannedAt = Date.now();
        }
      }).finally(() => {
        entry.scan = undefined;
        running--;
        queue.shift()?.();
        resolve();
      });
    };
    if (running < MAX_CONCURRENT) run();
    else queue.push(run);
  });
}

export function clearFolderSizeForFile(filePath: string) {
  const target = path.resolve(filePath);
  for (const [folder, entry] of entries) {
    if (isPathWithinRoot(folder, target)) {
      entry.generation++;
      entry.scannedAt = 0;
      entry.size = undefined;
    }
  }
}

/** Return known sizes immediately and schedule bounded, deduplicated background refreshes. */
export function getFolderSizes(folders: { folder: string; active: boolean }[]): Map<string, number | null> {
  const results = new Map<string, number | null>();
  for (const { folder, active } of folders) {
    let entry = entries.get(folder);
    if (!entry) {
      if (entries.size >= MAX_CACHE) {
        const evict = [...entries].find(([, value]) => !value.scan);
        if (!evict) continue;
        entries.delete(evict[0]);
      }
      entry = { scannedAt: 0, active, generation: 0 };
    }
    // LRU touch; don't purge unrelated pages or duplicate in-flight scans.
    entries.delete(folder);
    entries.set(folder, entry);
    if (entry.active !== active) {
      entry.active = active;
      entry.scannedAt = 0;
      entry.generation++;
    }
    if (!entry.scan && running + queue.length < MAX_PENDING &&
        Date.now() - entry.scannedAt >= (active ? ACTIVE_TTL : IDLE_TTL)) schedule(folder, entry);
    if (entry.size !== undefined) results.set(folder, entry.size);
  }
  return results;
}

/** Give quick scans a chance to complete without blocking on large folders. */
export async function getFolderSizesForResponse(folders: { folder: string; active: boolean }[], maxWaitMs = 250) {
  getFolderSizes(folders);
  const scans = folders.flatMap(({ folder }) => {
    const scan = entries.get(folder)?.scan;
    return scan ? [scan] : [];
  });
  if (scans.length) {
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      await Promise.race([
        Promise.allSettled(scans),
        new Promise<void>(resolve => { timer = setTimeout(resolve, maxWaitMs); }),
      ]);
    } finally {
      if (timer) clearTimeout(timer);
    }
  }
  const results = new Map<string, number | null>();
  for (const { folder } of folders) {
    const size = entries.get(folder)?.size;
    if (size !== undefined) results.set(folder, size);
  }
  return results;
}
