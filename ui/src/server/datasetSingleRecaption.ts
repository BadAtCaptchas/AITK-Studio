import { assertUsableCaption, sanitizeCaptionText } from '../utils/captionQuality';
import {
  parseIdeogramCaption,
  serializeIdeogramCaption,
  type ImageSize,
} from '../utils/ideogramCaption';
import { generateOllamaImageCaption } from './ollama';
import { assertUrlAllowedByOfflineMode, guardedFetch } from './networkPolicy';
import { DEFAULT_OPENROUTER_GROK_MODEL, openRouterProviderRouting } from './openRouterProviderRouting';
import { endpointForRemoteOllamaWorker, getRemoteOllamaWorker } from './remoteOllamaWorkers';

export type RecaptionProvider = 'openrouter' | 'ollama' | 'remote_ollama';
export type RecaptionOutputFormat = 'text' | 'ideogram_json';

export type SingleRecaptionRequest = {
  provider?: string | null;
  model?: string | null;
  prompt?: string | null;
  systemPrompt?: string | null;
  outputFormat?: string | null;
  existingCaption?: string | null;
  imageDataUrl: string;
  imageSize?: { width?: number | null; height?: number | null } | null;
  openRouterApiKey?: string | null;
  remoteWorkerId?: string | null;
  maxNewTokens?: number | null;
  fetchImpl?: typeof fetch;
};

const DEFAULT_OPENROUTER_MODEL = DEFAULT_OPENROUTER_GROK_MODEL;
const DEFAULT_OLLAMA_MODEL = 'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF';
const RETIRED_OPENROUTER_MODELS = new Set([
  'x-ai/grok-4-fast',
  'x-ai/grok-4.1-fast',
  'x-ai/grok-4.3',
  'x-ai/grok-2-vision-1212',
]);

const DEFAULT_TEXT_RECAPTION_PROMPT =
  'Caption this image as if you were going to generate it with an image model. Be direct, detailed, and do not include preamble.';

export const DEFAULT_IDEOGRAM_RECAPTION_PROMPT = [
  'Create an Ideogram 4 training caption for this image as a JSON object.',
  'Return only valid JSON. Do not wrap it in markdown.',
  '',
  'high_level_description should be a concise but detailed one-paragraph description (~50 words).',
  'NSFW content is allowed. If present, describe visible nudity, sexual content, fetish content, anatomy, fluids, clothing state, and explicit poses directly and clinically instead of censoring or omitting them.',
  'compositional_deconstruction.background must describe ONLY the ambient shell (sky, walls, floor, distant backdrop) without double-counting foreground elements.',
  'For each important visible foreground object or readable text region, include an entry in compositional_deconstruction.elements (keep coherent single subjects as one element; never box sky, floor, or bare walls as "obj").',
  '',
  'Use this exact JSON contract:',
  '- Top-level key order: high_level_description, style_description, compositional_deconstruction.',
  '- Canonical style_description.medium values: photograph, illustration, 3d_render, painting, graphic_design.',
  '- For photo captions, style_description key order must be: aesthetics, lighting, photo, medium, color_palette (set art_style to null).',
  '- For non-photo captions, style_description key order must be: aesthetics, lighting, medium, art_style, color_palette (set photo to null).',
  '- compositional_deconstruction key order must be: background, elements.',
  '- Object element key order: type ("obj"), bbox, desc, color_palette (set text to null).',
  '- Text element key order: type ("text"), bbox, text, desc, color_palette.',
  '- Bounding boxes must be [ymin, xmin, ymax, xmax] integers normalized to 0-1000, not pixels.',
  '- Colors must be uppercase #RRGGBB hex strings (up to 16 in style_description, up to 5 per element).',
  '',
  'Preserve and refine this existing caption when present:',
  '{existing_caption}',
].join('\n');

export const STRICT_IDEOGRAM_JSON_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  properties: {
    high_level_description: { type: 'string' },
    style_description: {
      type: 'object',
      additionalProperties: false,
      properties: {
        aesthetics: { type: 'string' },
        lighting: { type: 'string' },
        photo: { type: ['string', 'null'] },
        medium: { type: 'string' },
        art_style: { type: ['string', 'null'] },
        color_palette: {
          type: 'array',
          items: { type: 'string' },
          maxItems: 16,
        },
      },
      required: ['aesthetics', 'lighting', 'photo', 'medium', 'art_style', 'color_palette'],
    },
    compositional_deconstruction: {
      type: 'object',
      additionalProperties: false,
      properties: {
        background: { type: 'string' },
        elements: {
          type: 'array',
          items: {
            type: 'object',
            additionalProperties: false,
            properties: {
              type: { type: 'string', enum: ['obj', 'text'] },
              bbox: {
                type: 'array',
                items: { type: 'integer', minimum: 0, maximum: 1000 },
                minItems: 4,
                maxItems: 4,
              },
              text: { type: ['string', 'null'] },
              desc: { type: 'string' },
              color_palette: {
                type: 'array',
                items: { type: 'string' },
                maxItems: 5,
              },
            },
            required: ['type', 'bbox', 'text', 'desc', 'color_palette'],
          },
        },
      },
      required: ['background', 'elements'],
    },
  },
  required: ['high_level_description', 'style_description', 'compositional_deconstruction'],
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

export function normalizeRecaptionProvider(value: unknown): RecaptionProvider {
  return value === 'ollama' || value === 'remote_ollama' ? value : 'openrouter';
}

export function normalizeRecaptionOutputFormat(value: unknown): RecaptionOutputFormat {
  return value === 'ideogram_json' || value === 'json' ? 'ideogram_json' : 'text';
}

function isLocalOnlyModelId(value: string): boolean {
  if (!value.includes('/')) return true;
  if (/^(?:hf\.co|huggingface\.co)\//i.test(value)) return true;
  if (/-gguf(?::|$)/i.test(value)) return true;
  return value === DEFAULT_OLLAMA_MODEL;
}

function normalizeOpenRouterRecaptionModel(value: string | null | undefined): string {
  const trimmed = (value || '').trim();
  if (!trimmed || RETIRED_OPENROUTER_MODELS.has(trimmed) || isLocalOnlyModelId(trimmed)) {
    return DEFAULT_OPENROUTER_MODEL;
  }
  return trimmed;
}

function normalizeMaxNewTokens(value: unknown, outputFormat: RecaptionOutputFormat) {
  const parsed = Number(value);
  if (Number.isFinite(parsed) && parsed > 0) {
    const rounded = Math.round(parsed);
    return outputFormat === 'ideogram_json' ? Math.max(1024, rounded) : rounded;
  }
  return outputFormat === 'ideogram_json' ? 2048 : 256;
}

function imageBase64FromDataUrl(imageDataUrl: string) {
  const match = imageDataUrl.match(/^data:[^;]+;base64,(.*)$/i);
  return (match ? match[1] : imageDataUrl).trim();
}

function defaultPromptForOutput(outputFormat: RecaptionOutputFormat) {
  return outputFormat === 'ideogram_json' ? DEFAULT_IDEOGRAM_RECAPTION_PROMPT : DEFAULT_TEXT_RECAPTION_PROMPT;
}

function stripEmptyExistingCaptionPlaceholder(promptText: string): string {
  if (!promptText.includes('{existing_caption}')) return promptText;
  const cleaned = promptText
    .replace(/(?:\r?\n)*Preserve and refine this existing caption when present:\s*\{existing_caption\}/gi, '')
    .replace(/(?:\r?\n)*[^\r\n]*\{existing_caption\}[^\r\n]*/g, '')
    .trim();
  return cleaned;
}

export function buildSingleRecaptionPrompt(
  prompt: string | null | undefined,
  outputFormat: RecaptionOutputFormat,
  existingCaption?: string | null,
) {
  const basePrompt = (prompt || defaultPromptForOutput(outputFormat)).trim();
  const existing = (existingCaption || '').trim();
  if (!existing) {
    return stripEmptyExistingCaptionPlaceholder(basePrompt);
  }
  if (basePrompt.includes('{existing_caption}')) {
    return basePrompt.split('{existing_caption}').join(existing);
  }
  return `${basePrompt}\n\nExisting caption to replace or improve:\n${existing}`;
}

function extractOpenRouterContent(content: unknown): string {
  if (typeof content === 'string') return content.trim();
  if (isRecord(content)) {
    if (typeof content.text === 'string' && content.text.trim()) return content.text.trim();
    if (typeof content.value === 'string' && content.value.trim()) return content.value.trim();
    if (content.value != null) return JSON.stringify(content.value);
    if (content.content != null) return extractOpenRouterContent(content.content);
  }
  if (Array.isArray(content)) {
    return content.map(extractOpenRouterContent).filter(Boolean).join('\n').trim();
  }
  return '';
}

function extractOpenRouterMessageText(data: unknown) {
  const choices = isRecord(data) && Array.isArray(data.choices) ? data.choices : [];
  const first = choices[0];
  const message = isRecord(first) ? first.message : null;
  return isRecord(message) ? extractOpenRouterContent(message.content) : '';
}

function stripJsonCodeFences(raw: string): string {
  let text = raw.trim();
  if (text.startsWith('```')) {
    text = text.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '').trim();
  }
  if (!text.startsWith('{')) {
    const start = text.indexOf('{');
    const end = text.lastIndexOf('}');
    if (start >= 0 && end > start) {
      text = text.slice(start, end + 1);
    }
  }
  return text;
}

function resolveOptionalImageSize(
  imageSize?: { width?: number | null; height?: number | null } | null,
): ImageSize | undefined {
  const w = Number(imageSize?.width);
  const h = Number(imageSize?.height);
  if (Number.isFinite(w) && w > 0 && Number.isFinite(h) && h > 0) {
    return { width: Math.round(w), height: Math.round(h) };
  }
  return undefined;
}

export function validateGeneratedCaption(
  caption: string,
  outputFormat: RecaptionOutputFormat,
  imageSize?: { width?: number | null; height?: number | null } | null,
) {
  const trimmed = sanitizeCaptionText(caption).trim();
  assertUsableCaption(trimmed);
  if (outputFormat === 'ideogram_json') {
    const candidate = stripJsonCodeFences(trimmed);
    const resolvedSize = resolveOptionalImageSize(imageSize);
    const parsed = parseIdeogramCaption(candidate, resolvedSize);
    if (parsed.kind !== 'ideogram') {
      throw new Error(parsed.kind === 'json' ? parsed.error : 'Captioner did not return valid Ideogram JSON.');
    }
    return serializeIdeogramCaption(parsed.data, resolvedSize);
  }
  return trimmed;
}

async function postOpenRouterCompletion(
  url: string,
  apiKey: string,
  body: Record<string, unknown>,
  fetchImpl: typeof fetch,
) {
  const init: RequestInit = {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${apiKey}`,
      'Content-Type': 'application/json',
      'X-Title': 'AI Toolkit Dataset Studio',
    },
    body: JSON.stringify(body),
  };
  return fetchImpl === fetch
    ? guardedFetch(url, init, 'OpenRouter single-image recaption')
    : (async () => {
        await assertUrlAllowedByOfflineMode(url, 'OpenRouter single-image recaption');
        return fetchImpl(url, init);
      })();
}

async function generateOpenRouterRecaption({
  apiKey,
  imageDataUrl,
  model,
  prompt,
  systemPrompt,
  outputFormat,
  maxNewTokens,
  fetchImpl,
}: {
  apiKey: string;
  imageDataUrl: string;
  model: string;
  prompt: string;
  systemPrompt: string;
  outputFormat: RecaptionOutputFormat;
  maxNewTokens: number;
  fetchImpl: typeof fetch;
}) {
  if (!apiKey) throw new Error('OpenRouter API key is missing. Save it in settings or set OPENROUTER_API_KEY.');
  const messages: Array<Record<string, unknown>> = [];
  if (systemPrompt.trim()) messages.push({ role: 'system', content: systemPrompt.trim() });
  messages.push({
    role: 'user',
    content: [
      { type: 'text', text: prompt },
      { type: 'image_url', image_url: { url: imageDataUrl } },
    ],
  });
  const body: Record<string, unknown> = {
    model,
    stream: false,
    temperature: outputFormat === 'ideogram_json' ? 0 : 0.2,
    max_tokens: maxNewTokens,
    messages,
  };
  const provider = openRouterProviderRouting(model, {
    requireParameters: outputFormat === 'ideogram_json',
  });
  if (provider) body.provider = provider;
  if (outputFormat === 'ideogram_json') {
    body.response_format = {
      type: 'json_schema',
      json_schema: {
        name: 'single_image_ideogram_caption',
        strict: true,
        schema: STRICT_IDEOGRAM_JSON_SCHEMA,
      },
    };
  }

  const url = 'https://openrouter.ai/api/v1/chat/completions';
  let response = await postOpenRouterCompletion(url, apiKey, body, fetchImpl);
  if (!response.ok && response.status === 400 && outputFormat === 'ideogram_json') {
    const fallbackBody: Record<string, unknown> = {
      ...body,
      response_format: { type: 'json_object' },
    };
    const fallbackProvider = openRouterProviderRouting(model, { requireParameters: false });
    if (fallbackProvider) fallbackBody.provider = fallbackProvider;
    else delete fallbackBody.provider;
    response = await postOpenRouterCompletion(url, apiKey, fallbackBody, fetchImpl);
  }

  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const message =
      (isRecord(data?.error) && typeof data.error.message === 'string' && data.error.message) ||
      (typeof data?.error === 'string' && data.error) ||
      `OpenRouter request failed with status ${response.status}`;
    throw new Error(message);
  }
  return extractOpenRouterMessageText(data);
}

export async function generateSingleImageRecaption(request: SingleRecaptionRequest) {
  const provider = normalizeRecaptionProvider(request.provider);
  const outputFormat = normalizeRecaptionOutputFormat(request.outputFormat);
  const model =
    provider === 'openrouter'
      ? normalizeOpenRouterRecaptionModel(request.model)
      : (request.model || '').trim() || DEFAULT_OLLAMA_MODEL;
  const prompt = buildSingleRecaptionPrompt(request.prompt, outputFormat, request.existingCaption);
  const maxNewTokens = normalizeMaxNewTokens(request.maxNewTokens, outputFormat);
  let rawCaption = '';

  if (provider === 'openrouter') {
    rawCaption = await generateOpenRouterRecaption({
      apiKey: request.openRouterApiKey?.trim() || '',
      imageDataUrl: request.imageDataUrl,
      model,
      prompt,
      systemPrompt: request.systemPrompt || '',
      outputFormat,
      maxNewTokens,
      fetchImpl: request.fetchImpl || fetch,
    });
  } else {
    const endpoint =
      provider === 'remote_ollama'
        ? endpointForRemoteOllamaWorker(await getRemoteOllamaWorker((request.remoteWorkerId || '').trim()))
        : undefined;
    rawCaption = await generateOllamaImageCaption(
      {
        model,
        prompt,
        systemPrompt: request.systemPrompt || (outputFormat === 'ideogram_json' ? 'Return only valid JSON.' : ''),
        imageBase64: imageBase64FromDataUrl(request.imageDataUrl),
        ...(outputFormat === 'ideogram_json' ? { format: 'json' as const } : {}),
        maxNewTokens,
      },
      endpoint,
    );
  }

  return {
    caption: validateGeneratedCaption(rawCaption, outputFormat, request.imageSize),
    provider,
    model,
    outputFormat,
  };
}
