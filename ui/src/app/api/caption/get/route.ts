import { readJsonCommand, withCommandBoundary } from '@/server/commandInput';
import { assertGlobalPayload } from '@/utils/obsoleteWorkspaceGuard';
import path from 'path';
import {
  ENCRYPTED_DATASETS_REMOVED_MESSAGE,
  findObsoleteEncryptedDatasetRoot,
} from '@/server/plainDatasets';
import { getRemoteWorker, remoteFetch } from '@/server/remoteClient';
import { readCaptionSidecarAsync } from '@/server/captionFiles';
import { parseRemoteDatasetAssetRef } from '@/utils/remoteDatasetRefs';
import { DatasetScopeError, resolveDatasetScope } from '@/server/datasetScope';
import { sanitizeCaptionText } from '@/utils/captionQuality';

async function postCommand(request: Request) {
  let body;
  try {
    body = assertGlobalPayload(await readJsonCommand(request));
  } catch {
    // Client aborted the request before body was fully sent
    return new Response(null, { status: 499 });
  }

  if (request.signal.aborted) {
    return new Response(null, { status: 499 });
  }

  const { imgPath } = body;
  if (typeof imgPath !== 'string' || !imgPath) return Response.json({ error: 'imgPath is required' }, { status: 400 });
  try {
    const remoteAsset = parseRemoteDatasetAssetRef(imgPath);
    if (remoteAsset) {
      const worker = await getRemoteWorker(remoteAsset.workerID);
      const remoteResponse = await remoteFetch(worker, '/api/caption/get', {
        method: 'POST',
        body: JSON.stringify({ imgPath: remoteAsset.path }),
        headers: { 'Content-Type': 'application/json' },
      });
      if (remoteResponse.ok) {
        return new Response(sanitizeCaptionText(await remoteResponse.text()), {
          status: remoteResponse.status,
          headers: {
            'Content-Type': remoteResponse.headers.get('content-type') || 'text/plain; charset=utf-8',
            'Cache-Control': 'no-store',
          },
        });
      }
      return new Response(remoteResponse.body, {
        status: remoteResponse.status,
        headers: {
          'Content-Type': remoteResponse.headers.get('content-type') || 'text/plain; charset=utf-8',
          'Cache-Control': 'no-store',
        },
      });
    }

    // Decode the path
    const filepath = imgPath;

    // Get allowed directories
    const { datasetsRoot: allowedDir } = await resolveDatasetScope();

    const resolvedFilePath = path.resolve(filepath);
    const allowedRoot = path.resolve(allowedDir);
    const relativeFilePath = path.relative(allowedRoot, resolvedFilePath);
    const isAllowed =
      relativeFilePath !== '' && !relativeFilePath.startsWith('..') && !path.isAbsolute(relativeFilePath);

    if (!isAllowed) {
      console.warn(`Access denied: ${filepath} not in ${allowedDir}`);
      return new Response('Access denied', { status: 403 });
    }

    if (findObsoleteEncryptedDatasetRoot(resolvedFilePath, allowedRoot)) {
      return new Response(ENCRYPTED_DATASETS_REMOVED_MESSAGE, { status: 410 });
    }

    return new Response(await readCaptionSidecarAsync(resolvedFilePath));
  } catch (error) {
    console.error('Error getting caption:', error);
    if (error instanceof DatasetScopeError) {
      return new Response(error.message, { status: error.status });
    }
    return new Response('Error getting caption', { status: 500 });
  }
}

export const POST = withCommandBoundary(postCommand);
