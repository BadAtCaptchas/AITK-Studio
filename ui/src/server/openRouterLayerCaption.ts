import { arrayToBox, boxToArray, normalizeIdeogramColorPalette, parseIdeogramCaption } from '../utils/ideogramCaption';
import {
  cleanString,
  extractMessageText,
  imageSizeLine,
  isRecord,
  normalizeOpenRouterBoxModel,
  normalizedBboxToPixelArray,
  pixelBboxToNormalizedArray,
  parseJsonObject,
  requireImageSize,
  type OpenRouterUsage,
} from './openRouterBoxes';
import { assertUrlAllowedByOfflineMode, guardedFetch } from './networkPolicy';
import { openRouterProviderRouting } from './openRouterProviderRouting';

type ImageSize = {
  width?: number | null;
  height?: number | null;
};

type GenerateOpenRouterLayerCaptionOptions = {
  apiKey: string;
  imageDataUrl: string;
  cropImageDataUrl?: string | null;
  cropBoxPx?: [number, number, number, number] | null;
  caption: string;
  elementIndex: number;
  model?: string | null;
  imageSize?: ImageSize | null;
  fetchImpl?: typeof fetch;
};

type LayerType = 'obj' | 'text';

export type SelectedLayerInfo = {
  type: LayerType;
  description: string;
  visibleText: string;
  bbox: [number, number, number, number] | null;
  targetClue: string;
};

type OpenRouterLayerCaptionCallResult = {
  content: string;
  usage?: OpenRouterUsage;
};

export const OPENROUTER_LAYER_CAPTION_RESPONSE_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  properties: {
    desc: {
      type: 'string',
      description: 'Concise visual description of only the selected layer target (~15-60 words).',
    },
    text: {
      type: 'string',
      description: 'Readable visible text for text layers, or an empty string for object layers.',
    },
    bbox_px: {
      type: 'array',
      description: 'Bounding box for the selected layer target as [ymin, xmin, ymax, xmax] in image pixels.',
      items: { type: 'integer', minimum: 0 },
      minItems: 4,
      maxItems: 4,
    },
    color_palette: {
      type: 'array',
      description: 'Dominant visible colors for only the selected layer target as #RRGGBB hex strings.',
      items: { type: 'string' },
      maxItems: 5,
    },
  },
  required: ['desc', 'text', 'bbox_px', 'color_palette'],
};

export function selectedLayerInfo(caption: string, elementIndex: number): SelectedLayerInfo {
  const parsed = parseIdeogramCaption(caption);
  if (parsed.kind !== 'ideogram') throw new Error('Layer captioning requires an Ideogram JSON caption.');
  if (!Number.isInteger(elementIndex) || elementIndex < 0 || elementIndex >= parsed.elements.length) {
    throw new Error('Selected layer was not found in the caption.');
  }

  const element = parsed.elements[elementIndex];
  if (!isRecord(element)) throw new Error('Selected layer is not a valid caption element.');

  const type: LayerType = element.type === 'text' ? 'text' : 'obj';
  const description = cleanString(element.desc);
  const visibleText = cleanString(element.text);
  const bbox = arrayToBox(element.bbox);
  const targetClue = type === 'text' ? visibleText || description : description || visibleText;
  if (!bbox && !targetClue) {
    throw new Error('Add a layer label or draw a box first.');
  }

  return {
    type,
    description,
    visibleText,
    bbox: bbox ? boxToArray(bbox) : null,
    targetClue,
  };
}

export function buildOpenRouterLayerCaptionPrompt(
  caption: string,
  elementIndex: number,
  imageSize?: ImageSize | null,
  options: { hasZoomCrop?: boolean; cropBoxPx?: [number, number, number, number] | null } = {},
) {
  const requiredImageSize = requireImageSize(imageSize);
  const parsed = parseIdeogramCaption(caption);
  if (parsed.kind !== 'ideogram') throw new Error('Layer captioning requires an Ideogram JSON caption.');
  const selected = selectedLayerInfo(caption, elementIndex);
  const targetBboxPx = selected.bbox ? normalizedBboxToPixelArray(selected.bbox, requiredImageSize) : null;
  const sceneContext = {
    highLevelDescription: cleanString(parsed.data.high_level_description),
    background: cleanString(parsed.data.compositional_deconstruction?.background),
  };
  const selectedElement = {
    elementIndex,
    type: selected.type,
    description: selected.description,
    ...(selected.type === 'text' ? { visibleText: selected.visibleText } : {}),
    ...(targetBboxPx ? { bbox_px: targetBboxPx } : { targetClue: selected.targetClue }),
  };
  const targetLine = targetBboxPx
    ? `Target bbox_px: ${JSON.stringify(targetBboxPx)} as [ymin, xmin, ymax, xmax] pixels in the submitted ${requiredImageSize.width} x ${requiredImageSize.height} image. Describe only the content inside that region and return this target bbox_px.`
    : `No bbox exists for the selected layer. Identify the visible subject that best matches this selected-layer clue, then return a tight bbox around only that target: ${JSON.stringify(selected.targetClue)}.`;
  const zoomLine = options.hasZoomCrop
    ? `A second zoomed-in crop image of the target region${options.cropBoxPx ? ` (full-image pixels ${JSON.stringify(options.cropBoxPx)})` : ''} is attached for fine detail and exact small-text OCR. Always report bbox_px in Image 1 (full-image) pixel coordinates.`
    : '';

  return [
    'Caption only one selected Ideogram JSON caption layer in this image.',
    imageSizeLine(requiredImageSize),
    targetLine,
    ...(zoomLine ? [zoomLine] : []),
    '',
    'Rules:',
    '- Do not caption the whole image.',
    '- Return bbox_px as [ymin, xmin, ymax, xmax] integers in image pixels.',
    `- Pixel coordinates must be relative to the submitted ${requiredImageSize.width} x ${requiredImageSize.height} image.`,
    '- Fit bbox tightly around only the selected target; if it is cropped or occluded, box only the visible part.',
    '- If a target bbox_px was provided, keep bbox_px focused on that same selected region.',
    '- Return desc as a concise visual description of only the selected layer target (concrete visual attributes, typography/material/pose, ~15-60 words, no uncertain hedging).',
    '- For text layers, return text as the exact readable glyph text if visible; use an empty string if uncertain.',
    '- For object layers, return text as an empty string.',
    '- Return color_palette as up to 5 dominant visible colors for only the selected target, ordered by prominence, using #RRGGBB hex strings.',
    '- For text layers, include visible glyph, fill, stroke, shadow, or sign/background colors that belong to the selected text target.',
    '- Use color_palette: [] only when no reliable color can be identified.',
    '- Do not include markdown, quotes around the whole answer, or explanatory prose outside JSON.',
    '',
    'Scene context:',
    JSON.stringify(sceneContext, null, 2),
    '',
    'Selected layer:',
    JSON.stringify(selectedElement, null, 2),
    '',
    'Return only JSON that matches the schema.',
  ].join('\n');
}

async function sendOpenRouterLayerRequest(
  url: string,
  apiKey: string,
  payload: Record<string, unknown>,
  fetchImpl: typeof fetch,
) {
  const init: RequestInit = {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${apiKey}`,
      'Content-Type': 'application/json',
      'X-Title': 'AI Toolkit Dataset Studio',
    },
    body: JSON.stringify(payload),
  };
  return fetchImpl === fetch
    ? guardedFetch(url, init, 'OpenRouter layer caption')
    : (async () => {
        await assertUrlAllowedByOfflineMode(url, 'OpenRouter layer caption');
        return fetchImpl(url, init);
      })();
}

async function callOpenRouterLayerCaption({
  apiKey,
  imageDataUrl,
  cropImageDataUrl,
  model,
  prompt,
  fetchImpl,
}: {
  apiKey: string;
  imageDataUrl: string;
  cropImageDataUrl?: string | null;
  model: string;
  prompt: string;
  fetchImpl: typeof fetch;
}): Promise<OpenRouterLayerCaptionCallResult> {
  const url = 'https://openrouter.ai/api/v1/chat/completions';
  const contentItems: Array<Record<string, unknown>> = [
    { type: 'text', text: prompt },
    { type: 'image_url', image_url: { url: imageDataUrl } },
  ];
  if (cropImageDataUrl && cropImageDataUrl.trim()) {
    contentItems.push({ type: 'image_url', image_url: { url: cropImageDataUrl.trim() } });
  }
  const strictPayload: Record<string, unknown> = {
    model,
    stream: false,
    temperature: 0,
    max_tokens: 700,
    provider: openRouterProviderRouting(model, { requireParameters: true }),
    response_format: {
      type: 'json_schema',
      json_schema: {
        name: 'dataset_layer_caption',
        strict: true,
        schema: OPENROUTER_LAYER_CAPTION_RESPONSE_SCHEMA,
      },
    },
    messages: [
      {
        role: 'user',
        content: contentItems,
      },
    ],
  };

  let response = await sendOpenRouterLayerRequest(url, apiKey, strictPayload, fetchImpl);
  if (!response.ok && response.status === 400) {
    const fallbackPayload: Record<string, unknown> = {
      ...strictPayload,
      response_format: { type: 'json_object' },
    };
    const fallbackProvider = openRouterProviderRouting(model, { requireParameters: false });
    if (fallbackProvider) fallbackPayload.provider = fallbackProvider;
    else delete fallbackPayload.provider;
    response = await sendOpenRouterLayerRequest(url, apiKey, fallbackPayload, fetchImpl);
  }

  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const message =
      (isRecord(data?.error) && cleanString(data.error.message)) ||
      cleanString(data?.error) ||
      `OpenRouter request failed with status ${response.status}`;
    throw new Error(message);
  }

  const content = extractMessageText(data);
  if (!content) throw new Error('OpenRouter returned an empty layer caption response.');
  return { content, usage: isRecord(data?.usage) ? data.usage : undefined };
}

function usableCaptionBox(value: unknown, imageSize: ReturnType<typeof requireImageSize>) {
  const normalized = pixelBboxToNormalizedArray(value, imageSize);
  const box = arrayToBox(normalized);
  if (!box || box.x2 - box.x1 < 2 || box.y2 - box.y1 < 2) return null;
  return boxToArray(box);
}

function rawPixelBbox(raw: Record<string, any>) {
  return raw.bbox_px || raw.bboxPx || raw.bbox;
}

function rawColorPalette(raw: Record<string, any>) {
  return raw.color_palette || raw.colorPalette || raw.palette || raw.colors;
}

export function parseLayerCaptionResponse(
  content: string,
  type: LayerType,
  requiresBbox: boolean,
  imageSize: ReturnType<typeof requireImageSize>,
  providerName = 'OpenRouter',
) {
  const parsed = parseJsonObject(content, providerName);
  if (!isRecord(parsed)) throw new Error(`${providerName} did not return a JSON object.`);
  const text = cleanString(parsed.text || parsed.visibleText).slice(0, 240);
  const desc = (
    cleanString(parsed.desc || parsed.description || parsed.caption) ||
    (type === 'text' && text ? `Visible text: ${text}` : '')
  ).slice(0, 600);
  if (!desc) throw new Error(`${providerName} did not return a usable layer caption.`);
  const bbox = usableCaptionBox(rawPixelBbox(parsed), imageSize);
  if (requiresBbox && !bbox) throw new Error(`${providerName} did not return a usable layer box.`);
  const colorPalette = normalizeIdeogramColorPalette(rawColorPalette(parsed), 5);
  return {
    desc,
    ...(type === 'text' && text ? { text } : {}),
    ...(bbox ? { bbox } : {}),
    color_palette: colorPalette,
  };
}

export async function generateOpenRouterLayerCaption(options: GenerateOpenRouterLayerCaptionOptions) {
  const apiKey = options.apiKey.trim();
  if (!apiKey) throw new Error('OpenRouter API key is missing. Add it in Settings.');

  const selected = selectedLayerInfo(options.caption, options.elementIndex);
  const imageSize = requireImageSize(options.imageSize);
  const model = normalizeOpenRouterBoxModel(options.model);
  const hasZoomCrop = Boolean(options.cropImageDataUrl && options.cropImageDataUrl.trim());
  const prompt = buildOpenRouterLayerCaptionPrompt(options.caption, options.elementIndex, imageSize, {
    hasZoomCrop,
    cropBoxPx: options.cropBoxPx,
  });
  const fetchImpl = options.fetchImpl || fetch;
  const result = await callOpenRouterLayerCaption({
    apiKey,
    imageDataUrl: options.imageDataUrl,
    cropImageDataUrl: options.cropImageDataUrl,
    model,
    prompt,
    fetchImpl,
  });
  return {
    ...parseLayerCaptionResponse(result.content, selected.type, !selected.bbox, imageSize),
    model,
    usage: result.usage,
  };
}
