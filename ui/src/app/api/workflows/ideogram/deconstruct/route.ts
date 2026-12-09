import { readJsonCommand, withCommandBoundary } from '@/server/commandInput';
import { generateOllamaBoxPatches, generateRemoteOllamaBoxPatches } from '@/server/ollamaVision';
import { generateOpenRouterBoxPatches } from '@/server/openRouterBoxes';
import { normalizeVisionImageBuffer } from '@/server/openRouterImageData';
import { getOpenRouterApiKey } from '@/server/settings';
import {
  appendGeneratedIdeogramElements,
  applyGeneratedBoxPatches,
  cloneIdeogramData,
  parseIdeogramCaption,
  serializeIdeogramCaption,
  type ImageSize,
} from '@/utils/ideogramCaption';
import { closestIdeogramAspectRatio, ideogramDataToState } from '@/utils/ideogramWorkflow';
import { assertGlobalPayload } from '@/utils/obsoleteWorkspaceGuard';

const MAX_DECONSTRUCT_IMAGE_BYTES = 25 * 1024 * 1024;
const DATA_URL_RE = /^data:(image\/[a-z0-9.+-]+);base64,([a-z0-9+/=\s]+)$/i;

function decodeImageDataUrl(value: unknown): { mimeType: string; bytes: Buffer } {
  if (typeof value !== 'string' || !value.trim()) {
    throw new Error('imageDataUrl is required.');
  }
  const match = value.trim().match(DATA_URL_RE);
  if (!match) {
    throw new Error('imageDataUrl must be a base64 image data URL.');
  }
  const mimeType = match[1].toLowerCase();
  const bytes = Buffer.from(match[2], 'base64');
  if (bytes.byteLength === 0) {
    throw new Error('Decoded image is empty.');
  }
  if (bytes.byteLength > MAX_DECONSTRUCT_IMAGE_BYTES) {
    throw new Error('Imported image exceeds the 25 MB limit for vision deconstruction.');
  }
  return { mimeType, bytes };
}

async function postCommand(request: Request) {
  try {
    const body = assertGlobalPayload(await readJsonCommand(request));
    const provider =
      body?.provider === 'ollama' || body?.provider === 'remote_ollama' ? body.provider : 'openrouter';
    const model = typeof body?.model === 'string' ? body.model.trim() : '';
    const remoteWorkerId = typeof body?.remoteWorkerId === 'string' ? body.remoteWorkerId.trim() : '';

    const { mimeType, bytes } = decodeImageDataUrl(body?.imageDataUrl);
    const prepared = await normalizeVisionImageBuffer(bytes, mimeType);
    if (!prepared.width || !prepared.height) {
      throw new Error('Could not resolve imported image dimensions.');
    }
    const imageSize: ImageSize = { width: prepared.width, height: prepared.height };

    let bootstrappedCaption = '';
    let boxes: Array<{ elementIndex: number; bbox: [number, number, number, number]; color_palette?: string[] }> = [];
    let generatedElements: Array<{
      type: 'obj' | 'text';
      bbox: [number, number, number, number];
      desc: string;
      text?: string;
      color_palette?: string[];
    }> = [];
    let resolvedModel = model;

    if (provider === 'ollama') {
      const result = await generateOllamaBoxPatches({
        imageDataUrl: prepared.dataUrl,
        caption: '',
        model,
        mode: 'bootstrap_ideogram',
        imageSize,
      });
      bootstrappedCaption = result.bootstrappedCaption || '';
      boxes = result.boxes;
      generatedElements = result.generatedElements;
      resolvedModel = result.model;
    } else if (provider === 'remote_ollama') {
      if (!remoteWorkerId) {
        return Response.json({ error: 'Select an enabled Remote Ollama endpoint first.' }, { status: 400 });
      }
      const result = await generateRemoteOllamaBoxPatches({
        imageDataUrl: prepared.dataUrl,
        caption: '',
        model,
        mode: 'bootstrap_ideogram',
        imageSize,
        remoteWorkerId,
      });
      bootstrappedCaption = result.bootstrappedCaption || '';
      boxes = result.boxes;
      generatedElements = result.generatedElements;
      resolvedModel = result.model;
    } else {
      const apiKey = await getOpenRouterApiKey();
      const result = await generateOpenRouterBoxPatches({
        apiKey,
        imageDataUrl: prepared.dataUrl,
        caption: '',
        model,
        mode: 'bootstrap_ideogram',
        imageSize,
      });
      bootstrappedCaption = result.bootstrappedCaption || '';
      boxes = result.boxes;
      generatedElements = result.generatedElements;
      resolvedModel = result.model;
    }

    const parsed = parseIdeogramCaption(bootstrappedCaption, imageSize);
    if (parsed.kind !== 'ideogram') {
      throw new Error('Vision model did not return a valid Ideogram 4 JSON deconstruction.');
    }
    const mergedData = cloneIdeogramData(parsed.data);
    if (boxes.length > 0) {
      applyGeneratedBoxPatches(mergedData, boxes);
    }
    if (generatedElements.length > 0) {
      appendGeneratedIdeogramElements(mergedData, generatedElements);
    }
    const normalizedJson = serializeIdeogramCaption(mergedData, imageSize);
    const reparsed = parseIdeogramCaption(normalizedJson, imageSize);
    const aspectRatio = closestIdeogramAspectRatio(imageSize.width, imageSize.height);
    const nextState = {
      ...ideogramDataToState(reparsed.kind === 'ideogram' ? reparsed.data : mergedData),
      aspectRatio,
    };

    return Response.json({
      caption: normalizedJson,
      state: nextState,
      model: resolvedModel,
      provider,
      aspectRatio,
      imageSize,
    });
  } catch (error: unknown) {
    return Response.json(
      { error: error instanceof Error ? error.message : 'Failed to deconstruct image.' },
      { status: 400 },
    );
  }
}

export const POST = withCommandBoundary(postCommand);
