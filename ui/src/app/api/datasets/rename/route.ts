import { readJsonCommand } from '@/server/commandInput';
import { DatasetRenameError, renameDatasetFolder } from '@/server/datasetRename';
import { resolveDatasetScope } from '@/server/datasetScope';
import { renameDatasetWatchersForDataset } from '@/server/datasetWatchers';
import { withPlainDatasetCommand } from '@/server/plainDatasetCommand';
import { getRemoteWorker, isLocalWorker, remoteJson } from '@/server/remoteClient';
import { renameSecureCaptionSystemPrompt } from '@/server/secureCaptionSettings';
import { assertGlobalPayload } from '@/utils/obsoleteWorkspaceGuard';
import { makeRemoteDatasetRef } from '@/utils/remoteDatasetRefs';

async function postCommand(request: Request) {
  try {
    const body = assertGlobalPayload(await readJsonCommand(request));
    const workerID = typeof body?.worker_id === 'string' ? body.worker_id : 'local';
    const oldName = body?.oldName ?? body?.name;
    const newName = body?.newName;

    if (!isLocalWorker(workerID)) {
      const worker = await getRemoteWorker(workerID);
      const remoteResult = await remoteJson<any>(worker, '/api/datasets/rename', {
        method: 'POST',
        body: JSON.stringify({ name: oldName, newName }),
      });
      const { path: _remotePath, dataset, ...safeRemoteResult } = remoteResult || {};
      return Response.json({
        ...safeRemoteResult,
        worker_id: worker.id,
        worker_name: worker.name,
        dataset: dataset
          ? {
              ...dataset,
              source: 'remote',
              worker_id: worker.id,
              worker_name: worker.name,
              ref: makeRemoteDatasetRef(worker.id, dataset.name),
              path: undefined,
            }
          : dataset,
      });
    }

    const scope = await resolveDatasetScope();
    const datasetsRoot = scope.datasetsRoot;
    const result = await renameDatasetFolder(datasetsRoot, oldName, newName);
    await Promise.all([
      renameSecureCaptionSystemPrompt(result.oldName, result.name),
      renameDatasetWatchersForDataset(result.oldName, result.name),
    ]);
    return Response.json(result);
  } catch (error: any) {
    const status =
      error instanceof DatasetRenameError ? error.status : typeof error?.status === 'number' ? error.status : 500;
    return Response.json({ error: error?.message || 'Failed to rename dataset' }, { status });
  }
}

export const POST = withPlainDatasetCommand(postCommand);
