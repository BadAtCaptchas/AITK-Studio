import { readJsonCommand } from '@/server/commandInput';
import {
  combineDatasets,
  isDatasetCombineError,
  type DatasetCombineRequest,
} from '@/server/datasetCombine';
import { DatasetScopeError, resolveDatasetScope } from '@/server/datasetScope';
import { withPlainDatasetCommand } from '@/server/plainDatasetCommand';
import { ENCRYPTED_DATASETS_REMOVED_CODE, ENCRYPTED_DATASETS_REMOVED_MESSAGE } from '@/server/plainDatasets';
import { getRemoteWorker, isLocalWorker, remoteJson } from '@/server/remoteClient';
import type { DatasetSummary } from '@/types';
import { assertGlobalPayload } from '@/utils/obsoleteWorkspaceGuard';
import { makeRemoteDatasetRef } from '@/utils/remoteDatasetRefs';

function decorateRemoteDataset(worker: { id: string; name: string }, dataset: DatasetSummary): DatasetSummary {
  return {
    ...dataset,
    source: 'remote',
    worker_id: worker.id,
    worker_name: worker.name,
    ref: makeRemoteDatasetRef(worker.id, dataset.name),
    path: undefined,
  };
}

async function postCommand(request: Request) {
  try {
    const body = assertGlobalPayload(await readJsonCommand(request)) as DatasetCombineRequest & { worker_id?: string };
    if (
      body.outputEncrypted ||
      body.outputEncryptedManifest ||
      body.outputKeyB64 ||
      (Array.isArray(body.encryptedDatasetKeys) && body.encryptedDatasetKeys.length > 0)
    ) {
      return Response.json(
        { error: ENCRYPTED_DATASETS_REMOVED_MESSAGE, code: ENCRYPTED_DATASETS_REMOVED_CODE },
        { status: 410 },
      );
    }

    const workerID = typeof body?.worker_id === 'string' ? body.worker_id : 'local';

    if (!isLocalWorker(workerID)) {
      const worker = await getRemoteWorker(workerID);
      const remoteBody = { ...body, worker_id: 'local' };
      const remoteResult = await remoteJson<any>(worker, '/api/datasets/combine', {
        method: 'POST',
        body: JSON.stringify(remoteBody),
      });
      return Response.json({
        ...remoteResult,
        dataset: remoteResult?.dataset ? decorateRemoteDataset(worker, remoteResult.dataset) : remoteResult?.dataset,
      });
    }

    const { datasetsRoot } = await resolveDatasetScope();
    const result = await combineDatasets(datasetsRoot, body);
    return Response.json(result);
  } catch (error) {
    console.error('Dataset combine error:', error);
    if (isDatasetCombineError(error)) {
      return Response.json({ error: error.message }, { status: error.status });
    }
    if (error instanceof DatasetScopeError) {
      return Response.json({ error: error.message }, { status: error.status });
    }
    return Response.json(
      { error: error instanceof Error ? error.message : 'Failed to combine datasets' },
      { status: 500 },
    );
  }
}

export const POST = withPlainDatasetCommand(postCommand);
