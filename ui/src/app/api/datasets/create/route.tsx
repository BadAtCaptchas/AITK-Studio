import fs from 'fs';
import { invalidateDatasetListingForPath } from '@/server/datasetListing';
import { resolveDatasetScope } from '@/server/datasetScope';
import {
  cleanDatasetName,
  ENCRYPTED_DATASETS_REMOVED_CODE,
  ENCRYPTED_DATASETS_REMOVED_MESSAGE,
  resolveDatasetFolder,
} from '@/server/plainDatasets';
import { getRemoteWorker, isLocalWorker, remoteJson } from '@/server/remoteClient';
import { assertGlobalPayload } from '@/utils/obsoleteWorkspaceGuard';

export async function POST(request: Request) {
  try {
    const body = assertGlobalPayload(await request.json());
    if (body.encrypted || body.encryptedManifest) {
      return Response.json(
        { error: ENCRYPTED_DATASETS_REMOVED_MESSAGE, code: ENCRYPTED_DATASETS_REMOVED_CODE },
        { status: 410 },
      );
    }
    const workerID = typeof body?.worker_id === 'string' ? body.worker_id : 'local';

    if (!isLocalWorker(workerID)) {
      const worker = await getRemoteWorker(workerID);
      const { worker_id: _workerId, ...remoteBody } = body;
      const remoteResult = await remoteJson<any>(worker, '/api/datasets/create', {
        method: 'POST',
        body: JSON.stringify(remoteBody),
      });
      return Response.json({
        ...remoteResult,
        worker_id: worker.id,
        worker_name: worker.name,
      });
    }

    let { name } = body;
    const { datasetsRoot } = await resolveDatasetScope();
    name = cleanDatasetName(name || '');
    if (!name) {
      return Response.json({ error: 'Dataset name is required' }, { status: 400 });
    }

    const datasetPath = resolveDatasetFolder(datasetsRoot, name);

    if (!fs.existsSync(datasetPath)) {
      fs.mkdirSync(datasetPath);
    } else if (fs.readdirSync(datasetPath).length > 0) {
      return Response.json({ error: 'Dataset already exists' }, { status: 409 });
    }

    invalidateDatasetListingForPath(datasetPath);
    return Response.json({ success: true, name });
  } catch (error: any) {
    return Response.json(
      { error: error?.message || 'Failed to create dataset' },
      { status: typeof error?.status === 'number' ? error.status : 500 },
    );
  }
}
