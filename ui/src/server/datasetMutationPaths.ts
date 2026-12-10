import fs from 'fs';
import fsp from 'fs/promises';
import path from 'path';
import { isPathWithinRoot } from './pathContainment';

export class DatasetMutationPathError extends Error {
  constructor() {
    super('Invalid dataset path');
    this.name = 'DatasetMutationPathError';
  }
}

function isMissing(error: unknown): boolean {
  return !!error && typeof error === 'object' && 'code' in error && error.code === 'ENOENT';
}

/**
 * Check whether `target` sits underneath `lexicalRoot` without traversing any
 * external symlink or junction, tolerating Windows 8.3 short-path spellings
 * (e.g. `RUNNER~1` vs `runneradmin`) on existing non-symlink ancestors.
 */
export async function isNonSymlinkDescendantOfRoot(
  lexicalRoot: string,
  canonicalRoot: string,
  target: string,
): Promise<boolean> {
  const root = path.resolve(lexicalRoot);
  const resolved = path.resolve(root, target);
  if (resolved === root) return false;
  if (isPathWithinRoot(root, resolved)) return true;

  let current = path.dirname(resolved);
  while (true) {
    const stat = await fsp.lstat(current).catch(() => null);
    if (stat) {
      if (stat.isSymbolicLink()) return false;
      const realCurrent = await fsp.realpath(current).catch(() => null);
      if (realCurrent && path.relative(canonicalRoot, realCurrent) === '') {
        return true;
      }
    }
    const parent = path.dirname(current);
    if (parent === current) return false;
    current = parent;
  }
}

export function isNonSymlinkDescendantOfRootSync(lexicalRoot: string, target: string): boolean {
  const root = path.resolve(lexicalRoot);
  const resolved = path.resolve(root, target);
  if (resolved === root) return false;
  if (isPathWithinRoot(root, resolved)) return true;

  let canonicalRoot: string;
  try {
    canonicalRoot = fs.realpathSync.native(root);
  } catch {
    return false;
  }

  let current = path.dirname(resolved);
  while (true) {
    let stat: fs.Stats | null = null;
    try {
      stat = fs.lstatSync(current);
    } catch {
      stat = null;
    }
    if (stat) {
      if (stat.isSymbolicLink()) return false;
      let realCurrent: string | null = null;
      try {
        realCurrent = fs.realpathSync.native(current);
      } catch {
        realCurrent = null;
      }
      if (realCurrent && path.relative(canonicalRoot, realCurrent) === '') {
        return true;
      }
    }
    const parent = path.dirname(current);
    if (parent === current) return false;
    current = parent;
  }
}

/** Resolve aliases before mutation; only a new final filename may be missing. */
export async function resolveDatasetMutationPath(
  datasetsRoot: string,
  target: string,
  options: { allowMissingLeaf?: boolean } = {},
): Promise<{ canonicalRoot: string; canonicalPath: string; entryPath: string }> {
  const root = path.resolve(datasetsRoot);
  const resolved = path.resolve(root, target);
  if (resolved === root) throw new DatasetMutationPathError();

  const canonicalRoot = await fsp.realpath(root);
  if (!isPathWithinRoot(root, resolved) && !(await isNonSymlinkDescendantOfRoot(root, canonicalRoot, resolved))) {
    throw new DatasetMutationPathError();
  }
  const canonicalParent = await fsp.realpath(path.dirname(resolved));
  if (!isPathWithinRoot(canonicalRoot, canonicalParent)) throw new DatasetMutationPathError();
  // Retain the final directory entry so deleting an in-root alias removes the
  // alias itself, while removing junction aliases from all of its ancestors.
  const entryPath = path.join(canonicalParent, path.basename(resolved));
  let canonicalPath: string;
  try {
    canonicalPath = await fsp.realpath(entryPath);
  } catch (error) {
    if (!options.allowMissingLeaf || !isMissing(error)) throw error;
    const entry = await fsp.lstat(entryPath).catch(error => {
      if (isMissing(error)) return null;
      throw error;
    });
    if (entry) throw new DatasetMutationPathError(); // A dangling link is not a new file.
    canonicalPath = entryPath;
  }
  if (canonicalPath === canonicalRoot || !isPathWithinRoot(canonicalRoot, canonicalPath)) {
    throw new DatasetMutationPathError();
  }
  return { canonicalRoot, canonicalPath, entryPath };
}
