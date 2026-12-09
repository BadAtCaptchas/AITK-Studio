import { withPlainDatasetCommand } from '@/server/plainDatasetCommand';
import { readJsonCommand } from '@/server/commandInput';
import { assertGlobalPayload } from '@/utils/obsoleteWorkspaceGuard';
import fs from 'fs';
import { auditDatasetRefusalCaptions } from '@/server/datasetRefusalCaptionAudit';
import {
  ENCRYPTED_DATASETS_REMOVED_CODE,
  ENCRYPTED_DATASETS_REMOVED_MESSAGE,
  isObsoleteEncryptedDatasetFolder,
  resolveDatasetFolder,
} from '@/server/plainDatasets';
import { getRemoteWorker, isLocalWorker, remoteJson } from '@/server/remoteClient';
import { makeSignedRemoteDatasetAssetRef } from '@/server/remoteDatasetAssetAccess';
import { DatasetScopeError, resolveDatasetScope } from '@/server/datasetScope';
import { parseRemoteDatasetAssetRef } from '@/utils/remoteDatasetRefs';

type AuditResponse = Awaited<ReturnType<typeof auditDatasetRefusalCaptions>>;

function remoteRefMap(itemPaths: unknown, workerID: string) {
  const refByRemotePath: Record<string, string> = {};
  if (!Array.isArray(itemPaths)) return refByRemotePath;
  for (const value of itemPaths) {
    if (typeof value !== 'string') continue;
    const parsed = parseRemoteDatasetAssetRef(value);
    if (parsed?.workerID === workerID) {
      refByRemotePath[parsed.path] = value;
    }
  }
  return refByRemotePath;
}

function mapRemoteAuditResponse(data: AuditResponse, workerID: string, refByRemotePath: Record<string, string>) {
  const refusals: Record<string, string> = {};
  Object.entries(data.refusals || {}).forEach(([remotePath, caption]) => {
    refusals[refByRemotePath[remotePath] || makeSignedRemoteDatasetAssetRef(workerID, 'img', remotePath)] = caption;
  });
  return { ...data, refusals };
}

async function postCommand(request: Request) {
  const body = assertGlobalPayload(await readJsonCommand(request));
  const datasetName = body?.datasetName;
  if (typeof datasetName !== 'string' || !datasetName)
    return Response.json({ error: 'datasetName is required' }, { status: 400 });
  const workerID = typeof body?.worker_id === 'string' ? body.worker_id : 'local';

  try {
  } catch (error: any) {
    return Response.json({ error: error.message }, { status: error.status || 400 });
  }

  if (!isLocalWorker(workerID)) {
    try {
      const worker = await getRemoteWorker(workerID);
      const refByRemotePath = remoteRefMap(body?.itemPaths, workerID);
      const data = await remoteJson<AuditResponse>(worker, '/api/datasets/refusal-caption-audit', {
        method: 'POST',
        body: JSON.stringify({ datasetName }),
      });
      return Response.json(mapRemoteAuditResponse(data, workerID, refByRemotePath));
    } catch (error: any) {
      return Response.json(
        { error: error?.message || 'Failed to audit remote captions.' },
        { status: error?.status || 500 },
      );
    }
  }

  let datasetFolder: string;
  try {
    const scope = await resolveDatasetScope();
    datasetFolder = resolveDatasetFolder(scope.datasetsRoot, datasetName);
  } catch (error: any) {
    if (error instanceof DatasetScopeError) {
      return Response.json({ error: error.message }, { status: error.status });
    }
    return Response.json({ error: error?.message || 'Invalid dataset name' }, { status: 400 });
  }

  try {
    if (!fs.existsSync(datasetFolder)) {
      return Response.json({ error: `Folder '${datasetName}' not found` }, { status: 404 });
    }
    if (isObsoleteEncryptedDatasetFolder(datasetFolder)) {
      return Response.json(
        { error: ENCRYPTED_DATASETS_REMOVED_MESSAGE, code: ENCRYPTED_DATASETS_REMOVED_CODE },
        { status: 410 },
      );
    }

    return Response.json(await auditDatasetRefusalCaptions(datasetFolder));
  } catch (error) {
    console.error('Error auditing dataset refusal captions:', error);
    return Response.json({ error: 'Failed to audit captions' }, { status: 500 });
  }
}

export const POST = withPlainDatasetCommand(postCommand);
