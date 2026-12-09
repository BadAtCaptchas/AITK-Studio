import fs from 'fs/promises';
import path from 'path';
import { CommandInputError, isRecord, readJsonCommand, withCommandBoundary } from './commandInput';
import { resolveDatasetScope } from './datasetScope';
import {
  ENCRYPTED_DATASETS_REMOVED_CODE,
  ENCRYPTED_DATASETS_REMOVED_MESSAGE,
  findObsoleteEncryptedDatasetRoot,
} from './plainDatasets';

export function encryptedDatasetsRemoved(): never {
  throw new CommandInputError(ENCRYPTED_DATASETS_REMOVED_MESSAGE, 410, ENCRYPTED_DATASETS_REMOVED_CODE);
}

export async function assertPlainDatasetPath(target: string, root: string): Promise<void> {
  if (/^[a-z][a-z0-9+.-]*:\/\//i.test(target)) return;
  const resolved = path.resolve(root, target);
  if (findObsoleteEncryptedDatasetRoot(resolved, root)) encryptedDatasetsRemoved();
  const [canonical, canonicalRoot] = await Promise.all([
    fs.realpath(resolved).catch(() => null),
    fs.realpath(root).catch(() => null),
  ]);
  if (canonical && canonicalRoot && findObsoleteEncryptedDatasetRoot(canonical, canonicalRoot)) {
    encryptedDatasetsRemoved();
  }
}

const topLevelOnlyPathFields = new Set(['name', 'path']);
const explicitDatasetPathFields = new Set([
  'datasetName',
  'datasetPath',
  'folderPath',
  'folder_path',
  'dataset_path',
  'imgPath',
  'imgPaths',
  'imagePath',
  'sourceDataset',
  'sourceDatasets',
]);

const retiredFields = new Set([
  'encrypted',
  'encryptedManifest',
  'outputEncrypted',
  'outputEncryptedManifest',
  'encryptedDatasetKeyB64',
  'encryptedDatasetKeys',
  'durableEncryptedDatasetKeys',
  'outputKeyB64',
]);

function isNonJsonStreamContentType(contentType: string): boolean {
  return /^(multipart\/form-data|application\/octet-stream)(?:\s*;|$)/i.test(contentType);
}

export function withPlainDatasetCommand<R extends Request, A extends unknown[]>(
  handler: (request: R, ...args: A) => Promise<Response>,
) {
  return withCommandBoundary(async (request: R, ...args: A) => {
    const contentType = request.headers.get('content-type') || '';
    const body: Record<string, unknown> = ['GET', 'HEAD', 'OPTIONS'].includes(request.method)
      ? Object.fromEntries(new URL(request.url).searchParams)
      : isNonJsonStreamContentType(contentType)
        ? {}
        : await readJsonCommand(request, {
            allowEmpty: request.method === 'DELETE' || request.body === null || !contentType,
          });
    const workerId = typeof body.worker_id === 'string' ? body.worker_id.trim() : '';
    const isRemoteTarget = Boolean(workerId && workerId !== 'local');
    const { datasetsRoot } = isRemoteTarget ? { datasetsRoot: '' } : await resolveDatasetScope();

    async function inspect(value: unknown, key = '', depth = 0): Promise<void> {
      if (retiredFields.has(key) && value && (!Array.isArray(value) || value.length > 0)) {
        encryptedDatasetsRemoved();
      }
      if (
        !isRemoteTarget &&
        typeof value === 'string' &&
        (explicitDatasetPathFields.has(key) || (depth <= 1 && topLevelOnlyPathFields.has(key)))
      ) {
        await assertPlainDatasetPath(value, datasetsRoot);
      } else if (Array.isArray(value)) {
        for (const entry of value) await inspect(entry, key, depth + 1);
      } else if (isRecord(value)) {
        for (const [name, entry] of Object.entries(value)) {
          if (name === 'layers') {
            // Layer items contain display names (`layers[].name`) and internal `.layers/...` paths, not dataset names.
            continue;
          }
          await inspect(entry, name, depth + 1);
        }
      }
    }

    await inspect(body);
    return handler(request, ...args);
  });
}
