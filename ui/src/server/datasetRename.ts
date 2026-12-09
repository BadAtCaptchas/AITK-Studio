import { randomUUID } from 'crypto';
import fs from 'fs';
import fsp from 'fs/promises';
import path from 'path';
import type { DatasetSummary } from '../types';
import { invalidateDatasetListingForPath } from './datasetListing';
import {
  cleanDatasetName,
  ENCRYPTED_DATASETS_REMOVED_CODE,
  ENCRYPTED_DATASETS_REMOVED_MESSAGE,
  isObsoleteEncryptedDatasetFolder,
  listDatasetSummaries,
  resolveDatasetFolder,
} from './plainDatasets';
import { publishDatasetDirectory } from './publishDatasetDirectory';

export class DatasetRenameError extends Error {
  status: number;

  constructor(message: string, status = 400) {
    super(message);
    this.name = 'DatasetRenameError';
    this.status = status;
  }
}

export type DatasetRenameResult = {
  success: true;
  oldName: string;
  name: string;
  path: string;
  dataset: DatasetSummary;
};

async function sameExistingDirectory(left: string, right: string): Promise<boolean> {
  const [leftReal, rightReal] = await Promise.all([
    fsp.realpath(left).catch(() => null),
    fsp.realpath(right).catch(() => null),
  ]);
  if (!leftReal || !rightReal) return false;
  if (leftReal === rightReal) return true;
  const [leftStat, rightStat] = await Promise.all([
    fsp.stat(leftReal).catch(() => null),
    fsp.stat(rightReal).catch(() => null),
  ]);
  if (leftStat && rightStat && leftStat.ino > 0 && leftStat.dev === rightStat.dev && leftStat.ino === rightStat.ino) {
    return true;
  }
  if (process.platform === 'win32') {
    return path.resolve(leftReal).toLowerCase() === path.resolve(rightReal).toLowerCase();
  }
  return false;
}

async function resolveCanonicalDirectoryBasename(datasetsRoot: string, targetFolder: string, fallback: string): Promise<string> {
  const entries = await fsp.readdir(path.resolve(datasetsRoot), { withFileTypes: true }).catch(() => []);
  const exact = entries.find(entry => entry.isDirectory() && entry.name === fallback);
  if (exact) return exact.name;

  for (const entry of entries) {
    if (!entry.isDirectory()) continue;
    const candidatePath = path.join(datasetsRoot, entry.name);
    if (await sameExistingDirectory(candidatePath, targetFolder)) {
      return entry.name;
    }
  }
  return fallback;
}

async function datasetSummary(datasetsRoot: string, datasetName: string, datasetPath: string): Promise<DatasetSummary> {
  const dataset = (await listDatasetSummaries(datasetsRoot)).find(item => item.name === datasetName);
  return (
    dataset || {
      name: datasetName,
      source: 'local',
      worker_id: 'local',
      worker_name: 'Local',
      ref: `aitk-dataset://local/${encodeURIComponent(datasetName)}`,
      path: datasetPath,
    }
  );
}

export async function renameDatasetFolder(
  datasetsRoot: string,
  rawOldName: unknown,
  rawNewName: unknown,
): Promise<DatasetRenameResult> {
  const oldNameInput = typeof rawOldName === 'string' ? rawOldName.trim() : '';
  const newName = cleanDatasetName(typeof rawNewName === 'string' ? rawNewName : '');

  if (!oldNameInput) {
    throw new DatasetRenameError('Dataset name is required');
  }
  if (!newName) {
    throw new DatasetRenameError('New dataset name is required');
  }

  let requestedOldPath: string;
  let newPath: string;
  try {
    requestedOldPath = resolveDatasetFolder(datasetsRoot, oldNameInput);
    newPath = resolveDatasetFolder(datasetsRoot, newName);
  } catch {
    throw new DatasetRenameError('Invalid dataset name');
  }

  const oldStat = await fsp.stat(requestedOldPath).catch(() => null);
  if (!oldStat?.isDirectory()) {
    throw new DatasetRenameError('Dataset not found', 404);
  }
  if (isObsoleteEncryptedDatasetFolder(requestedOldPath)) {
    throw new DatasetRenameError(`${ENCRYPTED_DATASETS_REMOVED_CODE}: ${ENCRYPTED_DATASETS_REMOVED_MESSAGE}`, 410);
  }

  const actualOldName = await resolveCanonicalDirectoryBasename(
    datasetsRoot,
    requestedOldPath,
    path.basename(requestedOldPath),
  );
  const oldPath = resolveDatasetFolder(datasetsRoot, actualOldName);

  const targetStat = await fsp.stat(newPath).catch(() => null);
  const isCaseOnlyRename = targetStat ? await sameExistingDirectory(oldPath, newPath) : false;
  if (targetStat && !isCaseOnlyRename) {
    throw new DatasetRenameError('A dataset with that name already exists', 409);
  }

  if (actualOldName !== newName) {
    if (isCaseOnlyRename) {
      const stagingPath = path.join(path.resolve(datasetsRoot), `.aitk-rename-${randomUUID()}`);
      await fsp.rename(oldPath, stagingPath);
      try {
        await publishDatasetDirectory(stagingPath, newPath);
      } catch (error) {
        await fsp.rename(stagingPath, oldPath).catch(() => undefined);
        throw error;
      }
    } else {
      try {
        await publishDatasetDirectory(oldPath, newPath);
      } catch (error: unknown) {
        const code = error && typeof error === 'object' && 'code' in error ? String(error.code) : '';
        if (code === 'EEXIST') {
          throw new DatasetRenameError('A dataset with that name already exists', 409);
        }
        throw error;
      }
    }
    invalidateDatasetListingForPath(oldPath);
    invalidateDatasetListingForPath(newPath);
  }

  const finalPath = fs.existsSync(newPath) ? newPath : oldPath;
  const finalName = fs.existsSync(newPath) ? newName : actualOldName;
  return {
    success: true,
    oldName: actualOldName,
    name: finalName,
    path: finalPath,
    dataset: await datasetSummary(datasetsRoot, finalName, finalPath),
  };
}
