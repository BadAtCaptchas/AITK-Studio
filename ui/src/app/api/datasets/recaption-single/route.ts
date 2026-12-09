import { readJsonCommand } from '@/server/commandInput';
import { readDatasetRootCaption } from '@/server/datasetRootCaption';
import { DatasetScopeError, resolveDatasetScope } from '@/server/datasetScope';
import { generateSingleImageRecaption } from '@/server/datasetSingleRecaption';
import { positiveNumberFromValue, prepareVisionImageData } from '@/server/openRouterImageData';
import { withPlainDatasetCommand } from '@/server/plainDatasetCommand';
import {
  ENCRYPTED_DATASETS_REMOVED_CODE,
  ENCRYPTED_DATASETS_REMOVED_MESSAGE,
  resolveDatasetFolder,
} from '@/server/plainDatasets';
import { getOpenRouterApiKey } from '@/server/settings';
import { assertGlobalPayload } from '@/utils/obsoleteWorkspaceGuard';
import { parseRemoteDatasetAssetRef } from '@/utils/remoteDatasetRefs';

async function rootPromptForDataset(datasetName: string) {
  if (!datasetName.trim()) return '';
  try {
    const { datasetsRoot } = await resolveDatasetScope();
    const datasetFolder = resolveDatasetFolder(datasetsRoot, datasetName);
    const rootCaption = await readDatasetRootCaption(datasetFolder);
    return rootCaption.found ? rootCaption.systemPrompt : '';
  } catch {
    return '';
  }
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
    const provider = typeof body?.provider === 'string' ? body.provider : '';
    const model = typeof body?.model === 'string' ? body.model : '';
    const prompt = typeof body?.prompt === 'string' ? body.prompt : '';
    let systemPrompt = typeof body?.systemPrompt === 'string' ? body.systemPrompt : '';
    const outputFormat = typeof body?.outputFormat === 'string' ? body.outputFormat : '';
    const existingCaption = typeof body?.existingCaption === 'string' ? body.existingCaption : '';
    const datasetName = typeof body?.datasetName === 'string' ? body.datasetName : '';
    const imgPath = body?.imgPath;
    const remoteWorkerId = typeof body?.remoteWorkerId === 'string' ? body.remoteWorkerId : '';
    const maxNewTokens = positiveNumberFromValue(body?.maxNewTokens);
    const prepared = await prepareVisionImageData(imgPath, 'Recaption');

    if (
      !systemPrompt.trim() &&
      datasetName &&
      !parseRemoteDatasetAssetRef(typeof imgPath === 'string' ? imgPath : null)
    ) {
      systemPrompt = await rootPromptForDataset(datasetName);
    }

    return Response.json(
      await generateSingleImageRecaption({
        provider,
        model,
        prompt,
        systemPrompt,
        outputFormat,
        existingCaption,
        remoteWorkerId,
        maxNewTokens,
        imageDataUrl: prepared.dataUrl,
        imageSize: { width: prepared.width, height: prepared.height },
        openRouterApiKey: await getOpenRouterApiKey(),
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
      { error: error instanceof Error ? error.message : 'Failed to recaption image.' },
      { status },
    );
  }
}

export const POST = withPlainDatasetCommand(postCommand);
