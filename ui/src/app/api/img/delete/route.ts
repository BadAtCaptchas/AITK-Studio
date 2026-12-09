import { readJsonCommand, withCommandBoundary } from '@/server/commandInput';
import { deletePlainImagePaths, isImageDeleteError } from '@/server/imageDelete';
import { getRemoteWorker, remoteJson } from '@/server/remoteClient';
import { getDatasetsRoot, getTrainingFolder } from '@/server/settings';
import { isRequestAuthenticated } from '@/utils/authSession';
import { assertGlobalPayload } from '@/utils/obsoleteWorkspaceGuard';
import { parseRemoteDatasetAssetRef } from '@/utils/remoteDatasetRefs';

async function postCommand(request: Request) {
  try {
    const tokenToUse = process.env.AI_TOOLKIT_AUTH || null;
    if (!(await isRequestAuthenticated(request, tokenToUse))) {
      return Response.json({ error: 'Unauthorized' }, { status: 401 });
    }

    const body = assertGlobalPayload(await readJsonCommand(request));
    const { imgPath } = body;
    if (typeof imgPath !== 'string' || !imgPath.trim()) {
      return Response.json({ error: 'Invalid image path' }, { status: 400 });
    }

    const remoteAsset = parseRemoteDatasetAssetRef(imgPath);
    if (remoteAsset) {
      const worker = await getRemoteWorker(remoteAsset.workerID);
      return Response.json(
        await remoteJson(worker, '/api/img/delete', {
          method: 'POST',
          body: JSON.stringify({ imgPath: remoteAsset.path }),
        }),
      );
    }

    const [datasetsPath, trainingPath] = await Promise.all([getDatasetsRoot(), getTrainingFolder()]);
    const result = await deletePlainImagePaths([imgPath], datasetsPath, trainingPath);
    if (!result.success) {
      const firstError = result.results.find(entry => entry.error)?.error || 'Failed to delete image';
      return Response.json({ error: firstError }, { status: 500 });
    }

    return Response.json({ success: true });
  } catch (error) {
    if (isImageDeleteError(error)) {
      return Response.json({ error: error.message }, { status: error.status });
    }
    return Response.json({ error: 'Failed to delete image' }, { status: 500 });
  }
}

export const POST = withCommandBoundary(postCommand);
