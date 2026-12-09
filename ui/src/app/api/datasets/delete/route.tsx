import { DatasetDeleteError, deleteDatasetFolder } from '@/server/datasetDelete';
import { resolveDatasetScope } from '@/server/datasetScope';
import { deleteDatasetWatchersForDataset } from '@/server/datasetWatchers';
import { getRemoteWorker, isLocalWorker, remoteJson } from '@/server/remoteClient';
import { deleteSecureCaptionSystemPrompt } from '@/server/secureCaptionSettings';
import { assertGlobalPayload } from '@/utils/obsoleteWorkspaceGuard';

export async function POST(request: Request) {
  try {
    const body = assertGlobalPayload(await request.json());
    const { name } = body;
    const workerID = typeof body?.worker_id === 'string' ? body.worker_id : 'local';

    if (!isLocalWorker(workerID)) {
      const worker = await getRemoteWorker(workerID);
      return Response.json(
        await remoteJson(worker, '/api/datasets/delete', {
          method: 'POST',
          body: JSON.stringify({ name }),
        }),
      );
    }

    const { datasetsRoot: datasetsPath } = await resolveDatasetScope();
    const result = await deleteDatasetFolder(datasetsPath, name);
    await Promise.all([
      deleteDatasetWatchersForDataset(result.deletedName),
      deleteSecureCaptionSystemPrompt(result.deletedName),
    ]);
    return Response.json({ success: result.success });
  } catch (error: any) {
    const status =
      error instanceof DatasetDeleteError ? error.status : typeof error?.status === 'number' ? error.status : 500;
    return Response.json({ error: error?.message || 'Failed to delete dataset' }, { status });
  }
}
