import { readJsonCommand } from '@/server/commandInput';
import { DatasetScopeError } from '@/server/datasetScope';
import { generateOllamaLayerCaption, generateRemoteOllamaLayerCaption } from '@/server/ollamaVision';
import {
  cropVisionRegionDataUrl,
  nonNegativeIntegerFromValue,
  positiveNumberFromValue,
  prepareVisionImageData,
} from '@/server/openRouterImageData';
import { generateOpenRouterLayerCaption, selectedLayerInfo } from '@/server/openRouterLayerCaption';
import { withPlainDatasetCommand } from '@/server/plainDatasetCommand';
import { ENCRYPTED_DATASETS_REMOVED_CODE, ENCRYPTED_DATASETS_REMOVED_MESSAGE } from '@/server/plainDatasets';
import { getOpenRouterApiKey } from '@/server/settings';
import { assertGlobalPayload } from '@/utils/obsoleteWorkspaceGuard';

type StudioBoxProvider = 'openrouter' | 'ollama' | 'remote_ollama';

function normalizeProvider(value: unknown): StudioBoxProvider {
  return value === 'ollama' || value === 'remote_ollama' ? value : 'openrouter';
}

function requiredElementIndex(value: unknown) {
  const elementIndex = nonNegativeIntegerFromValue(value);
  if (elementIndex == null) throw new Error('elementIndex is required.');
  return elementIndex;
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
    const elementIndex = requiredElementIndex(body?.elementIndex);
    const clientWidth = positiveNumberFromValue(body?.imageWidth);
    const clientHeight = positiveNumberFromValue(body?.imageHeight);
    const prepared = await prepareVisionImageData(body?.imgPath, 'Caption Layer', {
      fallbackWidth: clientWidth,
      fallbackHeight: clientHeight,
    });
    const imageWidth = prepared.width || clientWidth;
    const imageHeight = prepared.height || clientHeight;
    if (!imageWidth || !imageHeight) {
      throw new Error('Image width and height are required for Caption Layer.');
    }

    const selected = selectedLayerInfo(caption, elementIndex);
    const cropped = selected.bbox ? await cropVisionRegionDataUrl(prepared.bytes, selected.bbox) : null;

    const imageSize = { width: imageWidth, height: imageHeight };
    if (provider === 'ollama') {
      return Response.json(
        await generateOllamaLayerCaption({
          imageDataUrl: prepared.dataUrl,
          cropImageDataUrl: cropped?.dataUrl,
          cropBoxPx: cropped?.cropBoxPx,
          caption,
          elementIndex,
          model,
          imageSize,
        }),
      );
    }
    if (provider === 'remote_ollama') {
      return Response.json(
        await generateRemoteOllamaLayerCaption({
          imageDataUrl: prepared.dataUrl,
          cropImageDataUrl: cropped?.dataUrl,
          cropBoxPx: cropped?.cropBoxPx,
          caption,
          elementIndex,
          model,
          imageSize,
          remoteWorkerId,
        }),
      );
    }

    return Response.json(
      await generateOpenRouterLayerCaption({
        apiKey: await getOpenRouterApiKey(),
        imageDataUrl: prepared.dataUrl,
        cropImageDataUrl: cropped?.dataUrl,
        cropBoxPx: cropped?.cropBoxPx,
        caption,
        elementIndex,
        model,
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
    return Response.json(
      { error: error instanceof Error ? error.message : 'Failed to caption selected layer.' },
      { status },
    );
  }
}

export const POST = withPlainDatasetCommand(postCommand);
