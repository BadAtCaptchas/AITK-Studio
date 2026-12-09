import { readJsonCommand } from '@/server/commandInput';
import { DatasetScopeError } from '@/server/datasetScope';
import { generateOllamaBoxPatches, generateRemoteOllamaBoxPatches } from '@/server/ollamaVision';
import {
  generateOpenRouterBoxPatches,
  normalizeAutoBoxMode,
  normalizeLockedElementIndexes,
} from '@/server/openRouterBoxes';
import { positiveNumberFromValue, prepareVisionImageData } from '@/server/openRouterImageData';
import { withPlainDatasetCommand } from '@/server/plainDatasetCommand';
import { ENCRYPTED_DATASETS_REMOVED_CODE, ENCRYPTED_DATASETS_REMOVED_MESSAGE } from '@/server/plainDatasets';
import { getOpenRouterApiKey } from '@/server/settings';
import { assertGlobalPayload } from '@/utils/obsoleteWorkspaceGuard';

type StudioBoxProvider = 'openrouter' | 'ollama' | 'remote_ollama';

function normalizeProvider(value: unknown): StudioBoxProvider {
  return value === 'ollama' || value === 'remote_ollama' ? value : 'openrouter';
}

async function postCommand(request: Request) {
  try {
    const contentType = request.headers.get('content-type') || '';
    if (contentType.includes('multipart/form-data')) {
      return Response.json(
        { error: ENCRYPTED_DATASETS_REMOVED_MESSAGE, code: ENCRYPTED_DATASETS_REMOVED_CODE },
        { status: 410 },
      );
    }

    const body = assertGlobalPayload(await readJsonCommand(request));
    const caption = typeof body?.caption === 'string' ? body.caption : '';
    const model = typeof body?.model === 'string' ? body.model : '';
    const provider = normalizeProvider(body?.provider);
    const remoteWorkerId = typeof body?.remoteWorkerId === 'string' ? body.remoteWorkerId : '';
    const refine = body?.refine === true;
    const mode = normalizeAutoBoxMode(body?.mode);
    const lockedElementIndexes = normalizeLockedElementIndexes(body?.lockedElementIndexes);
    const clientWidth = positiveNumberFromValue(body?.imageWidth);
    const clientHeight = positiveNumberFromValue(body?.imageHeight);
    const prepared = await prepareVisionImageData(body?.imgPath, 'Auto Boxes', {
      fallbackWidth: clientWidth,
      fallbackHeight: clientHeight,
    });
    const imageWidth = prepared.width || clientWidth;
    const imageHeight = prepared.height || clientHeight;
    if (!imageWidth || !imageHeight) {
      throw new Error('Image width and height are required for Auto Boxes.');
    }

    const imageSize = { width: imageWidth, height: imageHeight };
    if (provider === 'ollama') {
      return Response.json(
        await generateOllamaBoxPatches({
          imageDataUrl: prepared.dataUrl,
          caption,
          model,
          refine,
          mode,
          lockedElementIndexes,
          imageSize,
        }),
      );
    }
    if (provider === 'remote_ollama') {
      return Response.json(
        await generateRemoteOllamaBoxPatches({
          imageDataUrl: prepared.dataUrl,
          caption,
          model,
          refine,
          mode,
          lockedElementIndexes,
          imageSize,
          remoteWorkerId,
        }),
      );
    }

    return Response.json(
      await generateOpenRouterBoxPatches({
        apiKey: await getOpenRouterApiKey(),
        imageDataUrl: prepared.dataUrl,
        caption,
        model,
        refine,
        mode,
        lockedElementIndexes,
        imageSize,
      }),
    );
  } catch (error: unknown) {
    const status =
      error instanceof DatasetScopeError
        ? error.status
        : error && typeof error === 'object' && 'status' in error && typeof error.status === 'number'
          ? error.status
          : 400;
    return Response.json({ error: error instanceof Error ? error.message : 'Failed to create boxes.' }, { status });
  }
}

export const POST = withPlainDatasetCommand(postCommand);
