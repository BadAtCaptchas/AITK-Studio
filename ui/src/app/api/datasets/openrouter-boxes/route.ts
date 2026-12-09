import { readJsonCommand } from '@/server/commandInput';
import { DatasetScopeError } from '@/server/datasetScope';
import { generateOpenRouterBoxPatches } from '@/server/openRouterBoxes';
import { plainOpenRouterImageDataUrl, positiveNumberFromValue } from '@/server/openRouterImageData';
import { withPlainDatasetCommand } from '@/server/plainDatasetCommand';
import { ENCRYPTED_DATASETS_REMOVED_CODE, ENCRYPTED_DATASETS_REMOVED_MESSAGE } from '@/server/plainDatasets';
import { getOpenRouterApiKey } from '@/server/settings';
import { assertGlobalPayload } from '@/utils/obsoleteWorkspaceGuard';

async function postCommand(request: Request) {
  try {
    const contentType = request.headers.get('content-type') || '';
    if (contentType.includes('multipart/form-data')) {
      return Response.json(
        { error: ENCRYPTED_DATASETS_REMOVED_MESSAGE, code: ENCRYPTED_DATASETS_REMOVED_CODE },
        { status: 410 },
      );
    }

    const apiKey = await getOpenRouterApiKey();
    const body = assertGlobalPayload(await readJsonCommand(request));
    const caption = typeof body?.caption === 'string' ? body.caption : '';
    const model = typeof body?.model === 'string' ? body.model : '';
    const refine = body?.refine === true;
    const imageWidth = positiveNumberFromValue(body?.imageWidth);
    const imageHeight = positiveNumberFromValue(body?.imageHeight);
    if (!imageWidth || !imageHeight) {
      throw new Error('Image width and height are required for Auto Boxes.');
    }
    const imageDataUrl = await plainOpenRouterImageDataUrl(body?.imgPath, 'Auto Boxes');

    const result = await generateOpenRouterBoxPatches({
      apiKey,
      imageDataUrl,
      caption,
      model,
      refine,
      imageSize: { width: imageWidth, height: imageHeight },
    });

    return Response.json(result);
  } catch (error: unknown) {
    const status =
      error instanceof DatasetScopeError
        ? error.status
        : error && typeof error === 'object' && 'status' in error && typeof error.status === 'number'
          ? error.status
          : 400;
    return Response.json(
      { error: error instanceof Error ? error.message : 'Failed to create boxes with OpenRouter.' },
      { status },
    );
  }
}

export const POST = withPlainDatasetCommand(postCommand);
