import {
  buildOpenRouterBoxPrompt,
  mergeRefinedBoxPatches,
  normalizeAutoBoxMode,
  normalizeLockedElementIndexes,
  parseBoxResponse,
  parseGeneratedElementResponse,
  requireImageSize,
  resolveEditableElementTargets,
  type AutoBoxMode,
} from './openRouterBoxes';
import {
  DEFAULT_IDEOGRAM_RECAPTION_PROMPT,
  buildSingleRecaptionPrompt,
  validateGeneratedCaption,
} from './datasetSingleRecaption';
import {
  buildOpenRouterLayerCaptionPrompt,
  parseLayerCaptionResponse,
  selectedLayerInfo,
} from './openRouterLayerCaption';
import { generateOllamaImageCaption, type OllamaGenerateOptions } from './ollama';
import { getRemoteOllamaWorker } from './remoteOllamaWorkers';
import {
  parseIdeogramCaption,
  type GeneratedBoxPatch,
  type GeneratedElementBox,
} from '../utils/ideogramCaption';

export const DEFAULT_OLLAMA_VISION_MODEL = 'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF';
export const OLLAMA_VISION_MODELS = [
  'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF',
  'qwen3.5:122b',
  'qwen3.5:35b',
  'qwen3.5:27b',
  'qwen3.5:9b',
  'gemma4:31b',
  'gemma4:26b',
] as const;

const OLLAMA_JSON_SYSTEM_PROMPT = [
  'Return only valid JSON.',
  'Do not include markdown, comments, code fences, or explanatory prose.',
  'The image may contain NSFW content; describe visible content directly when requested.',
].join(' ');

type ImageSize = {
  width?: number | null;
  height?: number | null;
};

type OllamaCaptionRunner = (options: OllamaGenerateOptions) => Promise<string>;

type GenerateOllamaBoxPatchesOptions = {
  imageDataUrl: string;
  caption: string;
  model?: string | null;
  refine?: boolean;
  mode?: AutoBoxMode;
  lockedElementIndexes?: readonly number[];
  imageSize?: ImageSize | null;
  captionRunner?: OllamaCaptionRunner;
};

type GenerateRemoteOllamaBoxPatchesOptions = Omit<GenerateOllamaBoxPatchesOptions, 'captionRunner'> & {
  remoteWorkerId?: string | null;
  getWorkerImpl?: typeof getRemoteOllamaWorker;
};

type GenerateOllamaLayerCaptionOptions = {
  imageDataUrl: string;
  cropImageDataUrl?: string | null;
  cropBoxPx?: [number, number, number, number] | null;
  caption: string;
  elementIndex: number;
  model?: string | null;
  imageSize?: ImageSize | null;
  captionRunner?: OllamaCaptionRunner;
};

type GenerateRemoteOllamaLayerCaptionOptions = Omit<GenerateOllamaLayerCaptionOptions, 'captionRunner'> & {
  remoteWorkerId?: string | null;
  getWorkerImpl?: typeof getRemoteOllamaWorker;
};

type RemoteOllamaVisionCaptionOptions = {
  remoteWorkerId?: string | null;
  model?: string | null;
  prompt: string;
  imageBase64: string;
  extraImageBase64s?: string[];
  maxNewTokens?: number;
  getWorkerImpl?: typeof getRemoteOllamaWorker;
};

function imageBase64FromDataUrl(imageDataUrl: string) {
  const match = imageDataUrl.match(/^data:[^;]+;base64,(.*)$/i);
  return (match ? match[1] : imageDataUrl).trim();
}

export function normalizeOllamaVisionModel(value: unknown) {
  const model = typeof value === 'string' ? value.trim() : '';
  return model || DEFAULT_OLLAMA_VISION_MODEL;
}

async function runOllamaCaption({
  imageDataUrl,
  cropImageDataUrl,
  model,
  prompt,
  maxNewTokens,
  captionRunner = generateOllamaImageCaption,
}: {
  imageDataUrl: string;
  cropImageDataUrl?: string | null;
  model?: string | null;
  prompt: string;
  maxNewTokens: number;
  captionRunner?: OllamaCaptionRunner;
}) {
  const extraImageBase64s =
    cropImageDataUrl && cropImageDataUrl.trim() ? [imageBase64FromDataUrl(cropImageDataUrl)] : undefined;
  return captionRunner({
    model: normalizeOllamaVisionModel(model),
    prompt,
    systemPrompt: OLLAMA_JSON_SYSTEM_PROMPT,
    imageBase64: imageBase64FromDataUrl(imageDataUrl),
    ...(extraImageBase64s ? { extraImageBase64s } : {}),
    maxNewTokens,
  });
}

export async function generateRemoteOllamaVisionCaption({
  remoteWorkerId,
  model,
  prompt,
  imageBase64,
  extraImageBase64s,
  maxNewTokens,
  getWorkerImpl = getRemoteOllamaWorker,
}: RemoteOllamaVisionCaptionOptions) {
  const workerId = typeof remoteWorkerId === 'string' ? remoteWorkerId.trim() : '';
  if (!workerId || workerId === 'local') {
    throw new Error('Remote Ollama worker is required.');
  }
  const worker = await getWorkerImpl(workerId);
  const caption = await generateOllamaImageCaption(
    {
      model: normalizeOllamaVisionModel(model),
      prompt,
      systemPrompt: OLLAMA_JSON_SYSTEM_PROMPT,
      imageBase64,
      ...(extraImageBase64s?.length ? { extraImageBase64s } : {}),
      maxNewTokens,
    },
    {
      baseUrl: worker.base_url,
      authToken: 'auth_token' in worker && typeof worker.auth_token === 'string' ? worker.auth_token : '',
    },
  );
  if (!caption) throw new Error('Remote Ollama returned an empty response.');
  return caption;
}

function remoteCaptionRunner(
  options: GenerateRemoteOllamaBoxPatchesOptions | GenerateRemoteOllamaLayerCaptionOptions,
): OllamaCaptionRunner {
  return request =>
    generateRemoteOllamaVisionCaption({
      remoteWorkerId: options.remoteWorkerId,
      model: request.model,
      prompt: request.prompt,
      imageBase64: request.imageBase64,
      extraImageBase64s: request.extraImageBase64s,
      maxNewTokens: request.maxNewTokens,
      getWorkerImpl: options.getWorkerImpl,
    });
}

export type GenerateOllamaBoxPatchesResult = {
  boxes: GeneratedBoxPatch[];
  generatedElements: GeneratedElementBox[];
  bootstrappedCaption?: string;
  model: string;
  refined: boolean;
};

export async function generateOllamaBoxPatches(
  options: GenerateOllamaBoxPatchesOptions,
): Promise<GenerateOllamaBoxPatchesResult> {
  const imageSize = requireImageSize(options.imageSize);
  const model = normalizeOllamaVisionModel(options.model);
  const mode = normalizeAutoBoxMode(options.mode);
  const lockedElementIndexes = normalizeLockedElementIndexes(options.lockedElementIndexes);

  if (mode === 'bootstrap_ideogram') {
    const bootstrapPrompt = buildSingleRecaptionPrompt(
      DEFAULT_IDEOGRAM_RECAPTION_PROMPT,
      'ideogram_json',
      options.caption,
    );
    const rawBootstrap = await runOllamaCaption({
      imageDataUrl: options.imageDataUrl,
      model,
      prompt: bootstrapPrompt,
      maxNewTokens: 2048,
      captionRunner: options.captionRunner,
    });
    const bootstrappedCaption = validateGeneratedCaption(rawBootstrap, 'ideogram_json', imageSize);
    const bootstrappedParsed = parseIdeogramCaption(bootstrappedCaption, imageSize);
    let boxes: GeneratedBoxPatch[] = [];
    let generatedElements: GeneratedElementBox[] = [];
    let refined = false;

    if (bootstrappedParsed.kind === 'ideogram' && bootstrappedParsed.elements.length === 0) {
      try {
        const detected = await generateOllamaBoxPatches({
          ...options,
          caption: bootstrappedCaption,
          mode: 'discover_additional',
        });
        generatedElements = detected.generatedElements;
        refined = detected.refined;
      } catch {
        // Keep bootstrapped Ideogram JSON even if extra discovery finds no elements.
      }
    }

    return {
      boxes,
      generatedElements,
      bootstrappedCaption,
      model,
      refined,
    };
  }

  const parsed = parseIdeogramCaption(options.caption, imageSize);
  if (parsed.kind !== 'ideogram') throw new Error('Auto Boxes requires an Ideogram JSON caption.');

  const discoveringElements = parsed.elements.length === 0 || mode === 'discover_additional';
  const editableTargets = discoveringElements
    ? undefined
    : resolveEditableElementTargets(parsed.elements, mode, lockedElementIndexes);

  if (!discoveringElements && editableTargets && editableTargets.size === 0) {
    return {
      boxes: [] as GeneratedBoxPatch[],
      generatedElements: [] as GeneratedElementBox[],
      model,
      refined: false,
    };
  }

  const firstPrompt = buildOpenRouterBoxPrompt(options.caption, imageSize, undefined, undefined, {
    mode,
    lockedElementIndexes,
  });
  const firstContent = await runOllamaCaption({
    imageDataUrl: options.imageDataUrl,
    model,
    prompt: firstPrompt,
    maxNewTokens: 1400,
    captionRunner: options.captionRunner,
  });

  let boxes: GeneratedBoxPatch[] = [];
  let generatedElements: GeneratedElementBox[] = [];
  if (!discoveringElements) {
    boxes = parseBoxResponse(firstContent, parsed.elements.length, imageSize, 'Ollama', editableTargets);
  } else {
    generatedElements = parseGeneratedElementResponse(firstContent, imageSize, 'Ollama');
  }
  let refined = false;

  if (options.refine) {
    const refinePrompt = buildOpenRouterBoxPrompt(options.caption, imageSize, boxes, generatedElements, {
      mode,
      lockedElementIndexes,
    });
    try {
      const secondContent = await runOllamaCaption({
        imageDataUrl: options.imageDataUrl,
        model,
        prompt: refinePrompt,
        maxNewTokens: 1400,
        captionRunner: options.captionRunner,
      });
      if (!discoveringElements) {
        const refinedBoxes = parseBoxResponse(
          secondContent,
          parsed.elements.length,
          imageSize,
          'Ollama',
          editableTargets,
        );
        if (refinedBoxes.length > 0) {
          boxes = mergeRefinedBoxPatches(boxes, refinedBoxes, editableTargets);
          refined = true;
        }
      } else {
        const refinedGeneratedElements = parseGeneratedElementResponse(secondContent, imageSize, 'Ollama');
        if (refinedGeneratedElements.length > 0) {
          generatedElements = refinedGeneratedElements;
          refined = true;
        }
      }
    } catch {
      // Preserve valid pass-1 boxes/elements when optional refinement fails.
    }
  }

  return { boxes, generatedElements, model, refined };
}

export async function generateRemoteOllamaBoxPatches(options: GenerateRemoteOllamaBoxPatchesOptions) {
  return generateOllamaBoxPatches({
    ...options,
    captionRunner: remoteCaptionRunner(options),
  });
}

export async function generateOllamaLayerCaption(options: GenerateOllamaLayerCaptionOptions) {
  const selected = selectedLayerInfo(options.caption, options.elementIndex);
  const imageSize = requireImageSize(options.imageSize);
  const model = normalizeOllamaVisionModel(options.model);
  const hasZoomCrop = Boolean(options.cropImageDataUrl && options.cropImageDataUrl.trim());
  const prompt = buildOpenRouterLayerCaptionPrompt(options.caption, options.elementIndex, imageSize, {
    hasZoomCrop,
    cropBoxPx: options.cropBoxPx,
  });
  const content = await runOllamaCaption({
    imageDataUrl: options.imageDataUrl,
    cropImageDataUrl: options.cropImageDataUrl,
    model,
    prompt,
    maxNewTokens: 700,
    captionRunner: options.captionRunner,
  });
  return {
    ...parseLayerCaptionResponse(content, selected.type, !selected.bbox, imageSize, 'Ollama'),
    model,
  };
}

export async function generateRemoteOllamaLayerCaption(options: GenerateRemoteOllamaLayerCaptionOptions) {
  return generateOllamaLayerCaption({
    ...options,
    captionRunner: remoteCaptionRunner(options),
  });
}
