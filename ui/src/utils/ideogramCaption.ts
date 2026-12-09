export type IdeogramElementType = 'obj' | 'text';

export type NormalizedBox = {
  y1: number;
  x1: number;
  y2: number;
  x2: number;
};

export type IdeogramBox = NormalizedBox & {
  elementIndex: number;
  type: IdeogramElementType;
  label: string;
  color: string;
};

export type GeneratedBoxPatch = {
  elementIndex: number;
  bbox: [number, number, number, number];
  color_palette?: string[];
};

export type GeneratedElementBox = {
  type: IdeogramElementType;
  bbox: [number, number, number, number];
  desc: string;
  text?: string;
  color_palette?: string[];
};

export type ImageSize = {
  width: number;
  height: number;
};

export const IDEOGRAM_MEDIUM_OPTIONS = [
  'photograph',
  'illustration',
  '3d_render',
  'painting',
  'graphic_design',
] as const;

export type IdeogramMedium = (typeof IDEOGRAM_MEDIUM_OPTIONS)[number];

export type IdeogramStyleDescriptionPatch = {
  medium?: string;
  aesthetics?: string;
  lighting?: string;
  photo?: string;
  art_style?: string;
  color_palette?: string[];
};

export type IdeogramCaptionParse =
  | {
      kind: 'ideogram';
      data: Record<string, any>;
      elements: any[];
      boxes: IdeogramBox[];
    }
  | {
      kind: 'json';
      data: unknown;
      error: string;
    }
  | {
      kind: 'plain';
      error?: string;
    };

const TOP_LEVEL_ORDER = ['high_level_description', 'style_description', 'compositional_deconstruction'];
const STYLE_PHOTO_ORDER = ['aesthetics', 'lighting', 'photo', 'medium', 'color_palette'];
const STYLE_ART_ORDER = ['aesthetics', 'lighting', 'medium', 'art_style', 'color_palette'];
const COMPOSITION_ORDER = ['background', 'elements'];
const ELEMENT_OBJ_ORDER = ['type', 'bbox', 'desc', 'color_palette'];
const ELEMENT_TEXT_ORDER = ['type', 'bbox', 'text', 'desc', 'color_palette'];
const DEFAULT_COLORS = ['#22D3EE', '#F59E0B', '#A3E635', '#FB7185', '#818CF8', '#34D399'];
const MEDIUM_OPTIONS: readonly string[] = IDEOGRAM_MEDIUM_OPTIONS;
const MEDIUM_ALIASES: Record<string, string> = {
  photograph: 'photograph',
  photo: 'photograph',
  illustration: 'illustration',
  '3d render': '3d_render',
  '3d_render': '3d_render',
  '3d-render': '3d_render',
  '3drender': '3d_render',
  render: '3d_render',
  '3d': '3d_render',
  painting: 'painting',
  'graphic design': 'graphic_design',
  graphic_design: 'graphic_design',
  'graphic-design': 'graphic_design',
  graphic: 'graphic_design',
};

function isRecord(value: unknown): value is Record<string, any> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function orderRecord(source: Record<string, any>, preferredOrder: string[]) {
  const next: Record<string, any> = {};
  preferredOrder.forEach(key => {
    if (Object.prototype.hasOwnProperty.call(source, key)) next[key] = source[key];
  });
  Object.keys(source).forEach(key => {
    if (!Object.prototype.hasOwnProperty.call(next, key)) next[key] = source[key];
  });
  return next;
}

export function canonicalizeIdeogramMedium(value: unknown) {
  if (typeof value !== 'string') return value;
  const trimmed = value.trim();
  const key = trimmed.replace(/\.+$/, '').trim().toLowerCase();
  return MEDIUM_ALIASES[key] ?? trimmed;
}

export function resolveCanonicalIdeogramMedium(value: unknown): IdeogramMedium | null {
  if (typeof value !== 'string') return null;
  const canon = canonicalizeIdeogramMedium(value);
  if (typeof canon !== 'string' || !canon) return null;
  if ((IDEOGRAM_MEDIUM_OPTIONS as readonly string[]).includes(canon)) {
    return canon as IdeogramMedium;
  }
  const lower = canon.toLowerCase();
  if (/\b(photo|photograph|camera|dslr|snapshot)\b/.test(lower)) return 'photograph';
  if (/\b(3d|cgi|render|octane|blender|unreal)\b/.test(lower)) return '3d_render';
  if (/\b(paint|painting|watercolor|oil|acrylic|gouache)\b/.test(lower)) return 'painting';
  if (/\b(graphic|poster|logo|vector|typography|layout|infographic)\b/.test(lower)) return 'graphic_design';
  if (/\b(illustrat|anime|comic|sketch|drawing|cartoon|manga)\b/.test(lower)) return 'illustration';
  return null;
}

function canonMedium(value: unknown) {
  return canonicalizeIdeogramMedium(value);
}

function styleHasPhotoCues(value: Record<string, any>) {
  const cueText = ['medium', 'photo', 'art_style', 'aesthetics', 'lighting']
    .map(key => (typeof value[key] === 'string' ? value[key].toLowerCase() : ''))
    .join(' ');
  return /\b(photo|photograph|photographic|camera|lens|depth of field|bokeh|aperture|shutter|exposure|focal length|35mm|50mm|85mm|dslr|mirrorless)\b/.test(cueText);
}

function inferStyleValue(value: Record<string, any>, styleKey: 'photo' | 'art_style') {
  for (const key of [styleKey, 'medium', 'aesthetics']) {
    if (typeof value[key] === 'string' && value[key].trim()) return value[key].trim();
  }
  return styleKey === 'photo' ? 'photograph' : 'artwork';
}

function normalizeStyleDescription(value: unknown) {
  if (!isRecord(value)) return value;
  const next = { ...value };
  const medium = canonMedium(next.medium);
  if (typeof medium === 'string' && medium) next.medium = medium;

  const hasPhoto = Object.prototype.hasOwnProperty.call(next, 'photo') && next.photo != null;
  const hasArtStyle = Object.prototype.hasOwnProperty.call(next, 'art_style') && next.art_style != null;
  let photoBranch: boolean;
  if (typeof medium === 'string' && MEDIUM_OPTIONS.includes(medium)) {
    photoBranch = medium === 'photograph';
  } else if (hasArtStyle && !hasPhoto) {
    photoBranch = false;
  } else if (hasPhoto && !hasArtStyle) {
    photoBranch = true;
  } else {
    photoBranch = styleHasPhotoCues(next);
  }

  const styleKey = photoBranch ? 'photo' : 'art_style';
  const renderValue =
    (photoBranch ? next.photo : next.art_style) ||
    (photoBranch ? next.art_style : next.photo) ||
    inferStyleValue(next, styleKey);
  delete next.photo;
  delete next.art_style;
  next[styleKey] = renderValue;

  const palette = normalizeIdeogramColorPalette(next.color_palette, 16);
  if (palette.length > 0) next.color_palette = palette;
  else delete next.color_palette;

  return orderRecord(next, photoBranch ? STYLE_PHOTO_ORDER : STYLE_ART_ORDER);
}

function normalizeElement(value: unknown, imageSize?: ImageSize) {
  if (!isRecord(value)) return value;
  const next = { ...value };
  const rawBoxTuple =
    next.bbox ?? next.bbox_px ?? next.bboxPx;
  if (Array.isArray(rawBoxTuple)) {
    const source = Array.isArray(next.bbox)
      ? 'bbox'
      : Array.isArray(next.bbox_px)
        ? 'bbox_px'
        : 'bboxPx';
    const parsedBox = arrayToBox(rawBoxTuple, imageSize, source);
    if (parsedBox) {
      next.bbox = boxToArray(parsedBox);
    } else if (!Array.isArray(next.bbox)) {
      delete next.bbox;
    }
  } else if (next.bbox == null) {
    delete next.bbox;
  }
  delete next.bbox_px;
  delete next.bboxPx;

  if (typeof next.label === 'string') {
    if (next.type === 'text') {
      if (typeof next.text !== 'string' || !next.text.trim()) next.text = next.label;
    } else if (typeof next.desc !== 'string' || !next.desc.trim()) {
      next.desc = next.label;
    }
    delete next.label;
  }
  if (next.type === 'text') {
    if (!Object.prototype.hasOwnProperty.call(next, 'text') || next.text == null) {
      next.text = '';
    }
  } else if (next.text == null || next.text === '') {
    delete next.text;
  }
  if (next.desc == null) {
    next.desc = '';
  }
  const palette = normalizeIdeogramColorPalette(next.color_palette, 5);
  if (palette.length > 0) next.color_palette = palette;
  else delete next.color_palette;
  const order = next.type === 'text' ? ELEMENT_TEXT_ORDER : ELEMENT_OBJ_ORDER;
  return orderRecord(next, order);
}

function normalizeComposition(value: unknown, imageSize?: ImageSize) {
  if (!isRecord(value)) return value;
  const next = { ...value };
  if (Array.isArray(next.elements)) {
    next.elements = next.elements.map(element => normalizeElement(element, imageSize));
  }
  return orderRecord(next, COMPOSITION_ORDER);
}

export function normalizeIdeogramCaption(data: Record<string, any>, imageSize?: ImageSize) {
  const next = { ...data };
  delete next.aspect_ratio;
  if (Object.prototype.hasOwnProperty.call(next, 'style_description')) {
    next.style_description = normalizeStyleDescription(next.style_description);
  }
  if (Object.prototype.hasOwnProperty.call(next, 'compositional_deconstruction')) {
    next.compositional_deconstruction = normalizeComposition(next.compositional_deconstruction, imageSize);
  }
  return orderRecord(next, TOP_LEVEL_ORDER);
}

export function clampNorm(value: number) {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(1000, Math.round(value)));
}

export function normalizeBox(box: NormalizedBox): NormalizedBox {
  return {
    y1: clampNorm(Math.min(box.y1, box.y2)),
    x1: clampNorm(Math.min(box.x1, box.x2)),
    y2: clampNorm(Math.max(box.y1, box.y2)),
    x2: clampNorm(Math.max(box.x1, box.x2)),
  };
}

type BoxSource = 'bbox' | 'bbox_px' | 'bboxPx';

function valuesAreFractional(values: number[], rawItems: readonly unknown[]) {
  if (!values.every(value => value >= 0 && value <= 1)) return false;
  return values.some(
    (value, index) =>
      !Number.isInteger(value) ||
      (typeof rawItems[index] === 'string' && String(rawItems[index]).trim().includes('.')),
  );
}

function asNormalizedNumber(value: unknown): number | null {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string') {
    const parsed = Number(value.trim());
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

export function arrayToBox(value: unknown, imageSize?: ImageSize, source: BoxSource = 'bbox'): NormalizedBox | null {
  if (!Array.isArray(value) || value.length !== 4) return null;
  const values = value.map(item => asNormalizedNumber(item));
  if (values.some(item => item == null)) return null;
  const numericValues = values as number[];
  const isFractional = valuesAreFractional(numericValues, value);
  const bboxExceedsNormalizedRange = numericValues.some(value => value > 1000);
  const hasImageSize = imageSize && imageSize.width > 0 && imageSize.height > 0;
  const shouldScaleFromImage = (source !== 'bbox' || bboxExceedsNormalizedRange) && hasImageSize;

  const scaled = numericValues.map((value, index) => {
    if (isFractional) return value * 1000;
    if (!shouldScaleFromImage) return value;
    const divisor = index % 2 === 0 ? imageSize?.height : imageSize?.width;
    if (!hasImageSize || !Number.isFinite(divisor) || divisor <= 0) return value;
    return (value / divisor) * 1000;
  });

  return normalizeBox({
    y1: scaled[0],
    x1: scaled[1],
    y2: scaled[2],
    x2: scaled[3],
  });
}

export function boxToArray(box: NormalizedBox): [number, number, number, number] {
  const normalized = normalizeBox(box);
  return [normalized.y1, normalized.x1, normalized.y2, normalized.x2];
}

function hasUsableSpan(box: NormalizedBox, minSpan: number) {
  return box.x2 - box.x1 >= minSpan && box.y2 - box.y1 >= minSpan;
}

function cleanGeneratedText(value: unknown) {
  return typeof value === 'string' ? value.trim().slice(0, 240) : '';
}

export function normalizeIdeogramColorPalette(value: unknown, maxColors = 5) {
  if (!Array.isArray(value)) return [];
  const seen = new Set<string>();
  const colors: string[] = [];
  value.forEach(item => {
    const raw = typeof item === 'string' ? item.trim() : '';
    const color = /^#[0-9a-fA-F]{3}$/.test(raw)
      ? `#${raw.slice(1).split('').map(ch => ch + ch).join('').toUpperCase()}`
      : /^#[0-9a-fA-F]{6}$/.test(raw)
        ? `#${raw.slice(1).toUpperCase()}`
        : '';
    if (!/^#[0-9A-F]{6}$/.test(color) || seen.has(color)) return;
    seen.add(color);
    colors.push(color);
  });
  return colors.slice(0, maxColors);
}

export function normalizeGeneratedBoxPatches(
  value: unknown,
  elementCount: number,
  minSpan = 1,
): GeneratedBoxPatch[] {
  const rawBoxes = isRecord(value) && Array.isArray(value.boxes) ? value.boxes : Array.isArray(value) ? value : [];
  const byElementIndex = new Map<number, GeneratedBoxPatch>();

  rawBoxes.forEach(rawBox => {
    if (!isRecord(rawBox)) return;
    const elementIndex = Number(rawBox.elementIndex);
    if (!Number.isInteger(elementIndex) || elementIndex < 0 || elementIndex >= elementCount) return;

    const box = arrayToBox(rawBox.bbox);
    if (!box || !hasUsableSpan(box, minSpan)) return;
    const colorPalette = normalizeIdeogramColorPalette(rawBox.color_palette || rawBox.colorPalette || rawBox.palette || rawBox.colors);
    byElementIndex.set(elementIndex, {
      elementIndex,
      bbox: boxToArray(box),
      ...(colorPalette.length > 0 ? { color_palette: colorPalette } : {}),
    });
  });

  return Array.from(byElementIndex.values()).sort((left, right) => left.elementIndex - right.elementIndex);
}

export function normalizeGeneratedElementBoxes(
  value: unknown,
  minSpan = 1,
  maxElements = 20,
): GeneratedElementBox[] {
  const rawElements: unknown[] =
    isRecord(value) && Array.isArray(value.generatedElements)
      ? value.generatedElements
      : isRecord(value) && Array.isArray(value.elements)
        ? value.elements
        : Array.isArray(value)
          ? value
          : [];

  return rawElements
    .flatMap<GeneratedElementBox>(rawElement => {
      if (!isRecord(rawElement)) return [];
      const box = arrayToBox(rawElement.bbox);
      if (!box || !hasUsableSpan(box, minSpan)) return [];
      const type: IdeogramElementType = rawElement.type === 'text' ? 'text' : 'obj';
      const desc = cleanGeneratedText(rawElement.desc || rawElement.description || rawElement.label);
      const text = cleanGeneratedText(rawElement.text || rawElement.visibleText);
      const colorPalette = normalizeIdeogramColorPalette(
        rawElement.color_palette || rawElement.colorPalette || rawElement.palette || rawElement.colors,
      );
      if (type === 'text') {
        return [
          {
            type,
            bbox: boxToArray(box),
            text,
            desc: desc || text,
            ...(colorPalette.length > 0 ? { color_palette: colorPalette } : {}),
          },
        ];
      }
      return [
        {
          type,
          bbox: boxToArray(box),
          desc: desc || text || 'Visible object',
          ...(colorPalette.length > 0 ? { color_palette: colorPalette } : {}),
        },
      ];
    })
    .slice(0, maxElements);
}

export function boxToRect(box: NormalizedBox) {
  const normalized = normalizeBox(box);
  return {
    x: normalized.x1,
    y: normalized.y1,
    w: Math.max(0, normalized.x2 - normalized.x1),
    h: Math.max(0, normalized.y2 - normalized.y1),
  };
}

export function rectToBox(rect: { x: number; y: number; w: number; h: number }) {
  return normalizeBox({
    y1: rect.y,
    x1: rect.x,
    y2: rect.y + Math.max(0, rect.h),
    x2: rect.x + Math.max(0, rect.w),
  });
}

export function parseIdeogramCaption(text: string, imageSize?: ImageSize): IdeogramCaptionParse {
  const trimmed = text.trim();
  if (!trimmed.startsWith('{')) return { kind: 'plain' };

  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch (error) {
    return { kind: 'plain', error: error instanceof Error ? error.message : 'Invalid JSON' };
  }

  if (!isRecord(parsed)) return { kind: 'json', data: parsed, error: 'Caption JSON must be an object.' };
  const composition = parsed.compositional_deconstruction;
  if (!isRecord(composition) || !Array.isArray(composition.elements)) {
    return {
      kind: 'json',
      data: parsed,
      error: 'Caption JSON must include compositional_deconstruction.elements.',
    };
  }

  return {
    kind: 'ideogram',
    data: parsed,
    elements: composition.elements,
    boxes: extractIdeogramBoxes(parsed, imageSize),
  };
}

export function extractIdeogramBoxes(data: unknown, imageSize?: ImageSize): IdeogramBox[] {
  if (!isRecord(data)) return [];
  const composition = data.compositional_deconstruction;
  if (!isRecord(composition) || !Array.isArray(composition.elements)) return [];

  const boxes: IdeogramBox[] = [];
  composition.elements.forEach((rawElement, elementIndex) => {
    if (!isRecord(rawElement)) return;
    const box = arrayToBox(rawElement.bbox, imageSize) ||
      arrayToBox(rawElement.bbox_px, imageSize, 'bbox_px') ||
      arrayToBox(rawElement.bboxPx, imageSize, 'bboxPx');
    if (!box) return;
    const type: IdeogramElementType = rawElement.type === 'text' ? 'text' : 'obj';
    const labelSource = type === 'text'
      ? rawElement.text || rawElement.label || rawElement.desc
      : rawElement.label || rawElement.desc;
    const palette = normalizeIdeogramColorPalette(rawElement.color_palette);
    boxes.push({
      ...box,
      elementIndex,
      type,
      label: labelSource == null ? '' : String(labelSource),
      color: palette[0] ?? DEFAULT_COLORS[0],
    });
  });
  return boxes;
}

export function serializeIdeogramCaption(data: Record<string, any>, imageSize?: ImageSize) {
  return JSON.stringify(normalizeIdeogramCaption(data, imageSize), null, 2);
}

export function cloneIdeogramData(data: Record<string, any>) {
  return JSON.parse(JSON.stringify(data)) as Record<string, any>;
}

export function getIdeogramElements(data: Record<string, any>): any[] {
  const elements = data.compositional_deconstruction?.elements;
  if (!Array.isArray(elements)) {
    data.compositional_deconstruction = {
      ...(isRecord(data.compositional_deconstruction) ? data.compositional_deconstruction : {}),
      elements: [],
    };
  }
  return data.compositional_deconstruction.elements;
}

export function addIdeogramElement(data: Record<string, any>, type: IdeogramElementType, box: NormalizedBox) {
  const elements = getIdeogramElements(data);
  const element =
    type === 'text'
      ? { type: 'text', bbox: boxToArray(box), text: '', desc: '' }
      : { type: 'obj', bbox: boxToArray(box), desc: '' };
  elements.push(element);
  return elements.length - 1;
}

export function addIdeogramLayer(data: Record<string, any>, type: IdeogramElementType) {
  const elements = getIdeogramElements(data);
  const element = type === 'text' ? { type: 'text', text: '', desc: '' } : { type: 'obj', desc: '' };
  elements.push(element);
  return elements.length - 1;
}

export function deleteIdeogramElement(data: Record<string, any>, elementIndex: number) {
  const elements = getIdeogramElements(data);
  if (!elements[elementIndex]) return;
  elements.splice(elementIndex, 1);
}

export function duplicateIdeogramElement(data: Record<string, any>, sourceIndex: number) {
  const elements = getIdeogramElements(data);
  const source = elements[sourceIndex];
  if (!isRecord(source)) return null;

  const duplicate = JSON.parse(JSON.stringify(source));
  const duplicateIndex = sourceIndex + 1;
  elements.splice(duplicateIndex, 0, duplicate);
  return duplicateIndex;
}

export function moveIdeogramElement(data: Record<string, any>, fromIndex: number, toIndex: number) {
  const elements = getIdeogramElements(data);
  if (
    !Number.isInteger(fromIndex) ||
    !Number.isInteger(toIndex) ||
    fromIndex < 0 ||
    toIndex < 0 ||
    fromIndex >= elements.length ||
    toIndex >= elements.length ||
    fromIndex === toIndex
  ) {
    return false;
  }

  const [element] = elements.splice(fromIndex, 1);
  elements.splice(toIndex, 0, element);
  return true;
}

export function updateIdeogramElementBox(data: Record<string, any>, elementIndex: number, box: NormalizedBox) {
  const element = getIdeogramElements(data)[elementIndex];
  if (!isRecord(element)) return;
  element.bbox = boxToArray(box);
}

export function applyGeneratedBoxPatches(data: Record<string, any>, patches: GeneratedBoxPatch[]) {
  const elements = getIdeogramElements(data);
  const normalizedPatches = normalizeGeneratedBoxPatches({ boxes: patches }, elements.length);
  normalizedPatches.forEach(patch => {
    const box = arrayToBox(patch.bbox);
    if (box) updateIdeogramElementBox(data, patch.elementIndex, box);
    if (patch.color_palette?.length) updateIdeogramElementPalette(data, patch.elementIndex, patch.color_palette);
  });
  return normalizedPatches.length;
}

export function appendGeneratedIdeogramElements(data: Record<string, any>, generatedElements: GeneratedElementBox[]) {
  const elements = getIdeogramElements(data);
  const startIndex = elements.length;
  const normalizedElements = normalizeGeneratedElementBoxes({ generatedElements }, 2);
  normalizedElements.forEach(element => {
    if (element.type === 'text') {
      elements.push({
        type: 'text',
        bbox: element.bbox,
        text: element.text || '',
        desc: element.desc || element.text || '',
        ...(element.color_palette?.length ? { color_palette: element.color_palette } : {}),
      });
    } else {
      elements.push({
        type: 'obj',
        bbox: element.bbox,
        desc: element.desc || 'Visible object',
        ...(element.color_palette?.length ? { color_palette: element.color_palette } : {}),
      });
    }
  });
  return {
    count: normalizedElements.length,
    firstElementIndex: normalizedElements.length > 0 ? startIndex : null,
  };
}

export function updateIdeogramElementField(
  data: Record<string, any>,
  elementIndex: number,
  field: 'desc' | 'text',
  value: string,
) {
  const element = getIdeogramElements(data)[elementIndex];
  if (!isRecord(element)) return;
  element[field] = value;
  if (
    Object.prototype.hasOwnProperty.call(element, 'label') &&
    ((element.type === 'text' && field === 'text') || (element.type !== 'text' && field === 'desc'))
  ) {
    delete element.label;
  }
}

export function updateIdeogramElementType(data: Record<string, any>, elementIndex: number, type: IdeogramElementType) {
  const elements = getIdeogramElements(data);
  const current = elements[elementIndex];
  if (!isRecord(current)) return;
  const next =
    type === 'text'
      ? {
          type: 'text',
          ...(Array.isArray(current.bbox) ? { bbox: current.bbox } : {}),
          text:
            typeof current.text === 'string'
              ? current.text
              : typeof current.label === 'string'
                ? current.label
                : '',
          desc: typeof current.desc === 'string' ? current.desc : '',
          ...(Array.isArray(current.color_palette) ? { color_palette: current.color_palette } : {}),
        }
      : {
          type: 'obj',
          ...(Array.isArray(current.bbox) ? { bbox: current.bbox } : {}),
          desc: typeof current.desc === 'string' ? current.desc : typeof current.text === 'string' ? current.text : '',
          ...(Array.isArray(current.color_palette) ? { color_palette: current.color_palette } : {}),
        };
  elements[elementIndex] = next;
}

export function updateIdeogramElementPalette(data: Record<string, any>, elementIndex: number, colors: string[]) {
  const element = getIdeogramElements(data)[elementIndex];
  if (!isRecord(element)) return;
  const cleanColors = normalizeIdeogramColorPalette(colors);
  if (cleanColors.length === 0) {
    delete element.color_palette;
  } else {
    element.color_palette = cleanColors;
  }
}

export function updateIdeogramImagePalette(data: Record<string, unknown>, colors: string[]) {
  const cleanColors = normalizeIdeogramColorPalette(colors, 16);
  const currentStyle = isRecord(data.style_description) ? data.style_description : {};

  if (cleanColors.length === 0) {
    if (!Object.prototype.hasOwnProperty.call(currentStyle, 'color_palette')) return;
    const nextStyle = { ...currentStyle };
    delete nextStyle.color_palette;
    data.style_description = nextStyle;
    return;
  }

  data.style_description = {
    ...currentStyle,
    color_palette: cleanColors,
  };
}

export function mergeIdeogramPaletteColors(data: Record<string, unknown>, keepColor: string, removeColor: string) {
  const keep = normalizeIdeogramColorPalette([keepColor], 1)[0];
  const remove = normalizeIdeogramColorPalette([removeColor], 1)[0];
  if (!keep || !remove || keep === remove) return;

  const style = isRecord(data.style_description) ? data.style_description : null;
  if (style) {
    const imagePalette = normalizeIdeogramColorPalette(style.color_palette, 16).map(color =>
      color === remove ? keep : color,
    );
    updateIdeogramImagePalette(data, imagePalette);
  }

  const composition = isRecord(data.compositional_deconstruction) ? data.compositional_deconstruction : null;
  const elements = composition && Array.isArray(composition.elements) ? composition.elements : [];
  elements.forEach(element => {
    if (!isRecord(element)) return;
    const palette = normalizeIdeogramColorPalette(element.color_palette).map(color =>
      color === remove ? keep : color,
    );
    const cleanPalette = normalizeIdeogramColorPalette(palette);
    if (cleanPalette.length > 0) element.color_palette = cleanPalette;
    else delete element.color_palette;
  });
}

export function updateIdeogramHighLevelDescription(data: Record<string, any>, value: string) {
  data.high_level_description = value;
}

export function updateIdeogramBackground(data: Record<string, any>, value: string) {
  const currentComposition = isRecord(data.compositional_deconstruction) ? data.compositional_deconstruction : {};
  data.compositional_deconstruction = {
    ...currentComposition,
    background: value,
    elements: Array.isArray(currentComposition.elements) ? currentComposition.elements : [],
  };
}

export function updateIdeogramStyleDescription(data: Record<string, any>, patch: IdeogramStyleDescriptionPatch) {
  const current = isRecord(data.style_description) ? { ...data.style_description } : {};
  if (patch.aesthetics !== undefined) current.aesthetics = patch.aesthetics;
  if (patch.lighting !== undefined) current.lighting = patch.lighting;

  if (patch.medium !== undefined) {
    const canon = canonicalizeIdeogramMedium(patch.medium);
    current.medium = typeof canon === 'string' && canon ? canon : 'photograph';
  }

  const effectiveMedium = canonicalizeIdeogramMedium(current.medium);
  const isPhoto = typeof effectiveMedium === 'string' ? effectiveMedium === 'photograph' : !('art_style' in current);

  if (patch.photo !== undefined) {
    current.photo = patch.photo;
  }
  if (patch.art_style !== undefined) {
    current.art_style = patch.art_style;
  }

  if (isPhoto) {
    const carry = current.photo || current.art_style || 'photograph';
    delete current.art_style;
    current.photo = carry;
  } else {
    const carry = current.art_style || current.photo || 'illustration';
    delete current.photo;
    current.art_style = carry;
  }

  if (patch.color_palette !== undefined) {
    const clean = normalizeIdeogramColorPalette(patch.color_palette, 16);
    if (clean.length > 0) current.color_palette = clean;
    else delete current.color_palette;
  }

  data.style_description = normalizeStyleDescription(current);
}

export function createBlankIdeogramCaption(seedDescription = '', palette: string[] = []): Record<string, any> {
  const cleanPalette = normalizeIdeogramColorPalette(palette, 16);
  return normalizeIdeogramCaption({
    high_level_description: seedDescription.trim(),
    style_description: {
      aesthetics: '',
      lighting: '',
      photo: 'photograph',
      medium: 'photograph',
      ...(cleanPalette.length > 0 ? { color_palette: cleanPalette } : {}),
    },
    compositional_deconstruction: {
      background: '',
      elements: [],
    },
  });
}
