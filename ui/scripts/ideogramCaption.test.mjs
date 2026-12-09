import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import fs from 'node:fs';
import test from 'node:test';

const require = createRequire(import.meta.url);
const {
  addIdeogramLayer,
  addIdeogramElement,
  appendGeneratedIdeogramElements,
  applyGeneratedBoxPatches,
  boxToArray,
  deleteIdeogramElement,
  duplicateIdeogramElement,
  moveIdeogramElement,
  mergeIdeogramPaletteColors,
  normalizeGeneratedElementBoxes,
  normalizeGeneratedBoxPatches,
  normalizeIdeogramColorPalette,
  parseIdeogramCaption,
  rectToBox,
  serializeIdeogramCaption,
  updateIdeogramElementBox,
  updateIdeogramElementField,
  updateIdeogramElementPalette,
  updateIdeogramElementType,
  updateIdeogramImagePalette,
} = require('../dist/src/utils/ideogramCaption.js');

function sampleCaption() {
  return {
    high_level_description: 'A city street with a taxi.',
    style_description: {
      aesthetics: 'realistic',
      lighting: 'daylight',
      photo: 'street photo',
      medium: 'photograph',
      color_palette: ['#111111'],
    },
    compositional_deconstruction: {
      background: 'Urban street.',
      elements: [
        {
          type: 'obj',
          bbox: [120, 200, 620, 800],
          desc: 'Yellow taxi.',
          color_palette: ['#22D3EE'],
        },
      ],
    },
  };
}

test('parseIdeogramCaption distinguishes plain, invalid JSON, and Ideogram JSON', () => {
  assert.equal(parseIdeogramCaption('plain prompt').kind, 'plain');
  assert.equal(parseIdeogramCaption('{"caption":"plain json"}').kind, 'json');
  const parsed = parseIdeogramCaption(JSON.stringify(sampleCaption()));
  assert.equal(parsed.kind, 'ideogram');
  assert.equal(parsed.boxes.length, 1);
  assert.equal(parsed.boxes[0].label, 'Yellow taxi.');
});

test('parseIdeogramCaption normalizes fractional 0..1 boxes to 0..1000 space', () => {
  const parsed = parseIdeogramCaption(
    JSON.stringify({
      compositional_deconstruction: {
        elements: [
          {
            type: 'obj',
            bbox: [0.1, 0.2, 0.3, 0.4],
            desc: 'Fractional box',
          },
        ],
      },
    }),
  );

  assert.equal(parsed.kind, 'ideogram');
  assert.deepEqual(parsed.boxes[0], {
    y1: 100,
    x1: 200,
    y2: 300,
    x2: 400,
    elementIndex: 0,
    type: 'obj',
    label: 'Fractional box',
    color: '#22D3EE',
  });
});

test('parseIdeogramCaption converts bbox_px and bboxPx using image dimensions when provided', () => {
  const parsed = parseIdeogramCaption(
    JSON.stringify({
      compositional_deconstruction: {
        elements: [
          {
            type: 'obj',
            bbox_px: [50, 100, 250, 400],
            desc: 'Legacy pixels',
          },
          {
            type: 'text',
            bboxPx: [50, 100, 250, 400],
            text: 'Alias pixels',
          },
        ],
      },
    }),
    { width: 500, height: 400 },
  );

  assert.equal(parsed.kind, 'ideogram');
  assert.deepEqual(parsed.boxes.map(box => [box.y1, box.x1, box.y2, box.x2]), [
    [125, 200, 625, 800],
    [125, 200, 625, 800],
  ]);
});

test('parseIdeogramCaption tolerates numeric strings for all supported box keys', () => {
  const parsed = parseIdeogramCaption(
    JSON.stringify({
      compositional_deconstruction: {
        elements: [
          {
            type: 'obj',
            bbox: ['0.1', '0.2', '0.3', '0.4'],
            desc: 'String fractional box',
          },
          {
            type: 'obj',
            bbox_px: ['10', '20', '110', '220'],
            desc: 'String pixels',
          },
        ],
      },
    }),
    { width: 400, height: 200 },
  );

  assert.equal(parsed.kind, 'ideogram');
  assert.equal(parsed.boxes.length, 2);
  assert.deepEqual(parsed.boxes[0], {
    y1: 100,
    x1: 200,
    y2: 300,
    x2: 400,
    elementIndex: 0,
    type: 'obj',
    label: 'String fractional box',
    color: '#22D3EE',
  });
  assert.deepEqual(parsed.boxes[1], {
    y1: 50,
    x1: 50,
    y2: 550,
    x2: 550,
    elementIndex: 1,
    type: 'obj',
    label: 'String pixels',
    color: '#22D3EE',
  });
});

test('parseIdeogramCaption normalizes legacy bbox values that exceed 0..1000 when image dimensions are provided', () => {
  const parsed = parseIdeogramCaption(
    JSON.stringify({
      compositional_deconstruction: {
        elements: [
          {
            type: 'obj',
            bbox: [250, 500, 1250, 1500],
            desc: 'Out of range',
          },
        ],
      },
    }),
    { width: 2000, height: 1000 },
  );

  assert.equal(parsed.kind, 'ideogram');
  assert.deepEqual(parsed.boxes.map(box => [box.y1, box.x1, box.y2, box.x2]), [[250, 250, 1000, 750]]);
});

test('parseIdeogramCaption ignores malformed bbox data instead of throwing', () => {
  const parsed = parseIdeogramCaption(
    JSON.stringify({
      compositional_deconstruction: {
        elements: [
          {
            type: 'obj',
            bbox: ['bad', 2, 3, 4],
            desc: 'Bad box',
          },
          {
            type: 'obj',
            bbox: [10, 20, 30],
            desc: 'Bad length',
          },
          {
            type: 'obj',
            bbox_px: [0.1, 0.2, 0.3, 0.4],
            desc: 'Fractional pixels',
          },
        ],
      },
    }),
    { width: 100, height: 100 },
  );

  assert.equal(parsed.kind, 'ideogram');
  assert.equal(parsed.boxes.length, 1);
  assert.deepEqual(parsed.boxes[0], {
    y1: 100,
    x1: 200,
    y2: 300,
    x2: 400,
    elementIndex: 2,
    type: 'obj',
    label: 'Fractional pixels',
    color: '#22D3EE',
  });
});

test('box helpers clamp and preserve ymin/xmin/ymax/xmax contract', () => {
  assert.deepEqual(boxToArray({ y1: 900.2, x1: -12, y2: 1200, x2: 100.6 }), [900, 0, 1000, 101]);
  assert.deepEqual(rectToBox({ x: 40, y: 60, w: 200, h: 120 }), { y1: 60, x1: 40, y2: 180, x2: 240 });
});

test('caption mutation helpers add, edit, delete, and serialize in schema order', () => {
  const caption = sampleCaption();
  const textIndex = addIdeogramElement(caption, 'text', { y1: 20, x1: 30, y2: 100, x2: 220 });
  updateIdeogramElementField(caption, textIndex, 'text', 'W 34 ST');
  updateIdeogramElementField(caption, textIndex, 'desc', 'Street sign text.');
  updateIdeogramElementPalette(caption, textIndex, ['#00ffcc', 'invalid']);
  caption.compositional_deconstruction.elements[0].label = 'Legacy taxi name';
  updateIdeogramElementField(caption, 0, 'desc', 'Updated taxi description.');
  updateIdeogramElementType(caption, 0, 'text');
  updateIdeogramElementBox(caption, 0, { y1: 10, x1: 20, y2: 300, x2: 400 });
  deleteIdeogramElement(caption, textIndex);

  const parsed = JSON.parse(serializeIdeogramCaption(caption));
  assert.deepEqual(Object.keys(parsed), [
    'high_level_description',
    'style_description',
    'compositional_deconstruction',
  ]);
  assert.deepEqual(Object.keys(parsed.compositional_deconstruction.elements[0]), [
    'type',
    'bbox',
    'text',
    'desc',
    'color_palette',
  ]);
  assert.deepEqual(parsed.compositional_deconstruction.elements[0].bbox, [10, 20, 300, 400]);
  assert.equal(parsed.compositional_deconstruction.elements[0].desc, 'Updated taxi description.');
  assert.equal('label' in parsed.compositional_deconstruction.elements[0], false);
});

test('serializeIdeogramCaption migrates old style branch and cleans palettes', () => {
  const caption = {
    high_level_description: 'A graphic poster with a robot.',
    style_description: {
      aesthetics: 'playful',
      lighting: 'flat poster lighting',
      photo: 'bold vector poster',
      medium: 'Graphic Design.',
      color_palette: ['#abc', '#AABBCC', 'bad', '#123456'],
    },
    compositional_deconstruction: {
      background: 'Yellow background.',
      elements: [
        {
          type: 'obj',
          bbox: [10, 20, 300, 400],
          label: 'Legacy robot name',
          color_palette: ['#0f0', '#00FF00', 'bad', '#112233'],
          desc: 'Green robot.',
        },
        {
          type: 'text',
          bbox: [500, 120, 650, 900],
          label: 'TITLE',
          desc: 'White title text.',
          color_palette: ['#fff'],
        },
        {
          type: 'obj',
          bbox: [20, 40, 160, 220],
          label: 'Legacy object name',
        },
      ],
    },
  };

  const parsed = JSON.parse(serializeIdeogramCaption(caption));

  assert.deepEqual(Object.keys(parsed.style_description), [
    'aesthetics',
    'lighting',
    'medium',
    'art_style',
    'color_palette',
  ]);
  assert.equal(parsed.style_description.medium, 'graphic_design');
  assert.equal(parsed.style_description.art_style, 'bold vector poster');
  assert.deepEqual(parsed.style_description.color_palette, ['#AABBCC', '#123456']);
  assert.deepEqual(Object.keys(parsed.compositional_deconstruction.elements[0]), [
    'type',
    'bbox',
    'desc',
    'color_palette',
  ]);
  assert.deepEqual(parsed.compositional_deconstruction.elements[0].color_palette, ['#00FF00', '#112233']);
  assert.equal('label' in parsed.compositional_deconstruction.elements[0], false);
  assert.deepEqual(Object.keys(parsed.compositional_deconstruction.elements[1]), [
    'type',
    'bbox',
    'text',
    'desc',
    'color_palette',
  ]);
  assert.equal(parsed.compositional_deconstruction.elements[1].text, 'TITLE');
  assert.equal('label' in parsed.compositional_deconstruction.elements[1], false);
  assert.deepEqual(parsed.compositional_deconstruction.elements[1].color_palette, ['#FFFFFF']);
  assert.equal(parsed.compositional_deconstruction.elements[2].desc, 'Legacy object name');
  assert.equal('label' in parsed.compositional_deconstruction.elements[2], false);
  assert.deepEqual(normalizeIdeogramColorPalette(['#123', '#112233', '#badbad'], 2), ['#112233', '#BADBAD']);
});

test('image palette mutations preserve style fields and allow sixteen canonical colors', () => {
  const caption = sampleCaption();
  const colors = Array.from({ length: 18 }, (_, index) => `#${index.toString(16).padStart(6, '0')}`);

  updateIdeogramImagePalette(caption, [...colors, '#000000', 'invalid']);
  const updated = JSON.parse(serializeIdeogramCaption(caption));

  assert.equal(updated.style_description.aesthetics, 'realistic');
  assert.equal(updated.style_description.lighting, 'daylight');
  assert.equal(updated.style_description.medium, 'photograph');
  assert.equal(updated.style_description.photo, 'street photo');
  assert.equal(updated.style_description.color_palette.length, 16);
  assert.deepEqual(updated.style_description.color_palette.slice(0, 3), ['#000000', '#000001', '#000002']);

  updateIdeogramImagePalette(caption, []);
  const cleared = JSON.parse(serializeIdeogramCaption(caption));
  assert.equal('color_palette' in cleared.style_description, false);
});

test('palette merge updates image and element palettes in one canonical document mutation', () => {
  const caption = sampleCaption();
  caption.style_description.color_palette = ['#E8E2D6', '#C8BDAF', '#D4AF37'];
  caption.compositional_deconstruction.elements[0].color_palette = ['#C8BDAF', '#D4AF37'];
  caption.compositional_deconstruction.elements.push({
    type: 'text',
    bbox: [20, 30, 90, 220],
    text: 'TITLE',
    desc: 'Poster title.',
    color_palette: ['#E8E2D6', '#C8BDAF'],
    custom_metadata: { source: 'fixture' },
  });

  mergeIdeogramPaletteColors(caption, '#E8E2D6', '#C8BDAF');
  const merged = JSON.parse(serializeIdeogramCaption(caption));

  assert.deepEqual(merged.style_description.color_palette, ['#E8E2D6', '#D4AF37']);
  assert.deepEqual(merged.compositional_deconstruction.elements[0].color_palette, ['#E8E2D6', '#D4AF37']);
  assert.deepEqual(merged.compositional_deconstruction.elements[1].color_palette, ['#E8E2D6']);
  assert.deepEqual(merged.compositional_deconstruction.elements[1].custom_metadata, { source: 'fixture' });
  assert.equal(merged.compositional_deconstruction.elements[1].text, 'TITLE');
  assert.deepEqual(merged.compositional_deconstruction.elements[1].bbox, [20, 30, 90, 220]);
});

test('duplicateIdeogramElement inserts a deep-cloned layer above the source', () => {
  const caption = sampleCaption();
  caption.compositional_deconstruction.elements.push({
    type: 'text',
    bbox: [20, 30, 90, 220],
    text: 'TAXI',
    desc: 'Roof sign.',
    color_palette: ['#F59E0B'],
  });

  const duplicateIndex = duplicateIdeogramElement(caption, 0);
  assert.equal(duplicateIndex, 1);
  assert.equal(caption.compositional_deconstruction.elements.length, 3);
  assert.deepEqual(caption.compositional_deconstruction.elements[1], caption.compositional_deconstruction.elements[0]);
  assert.deepEqual(caption.compositional_deconstruction.elements[2].bbox, [20, 30, 90, 220]);

  caption.compositional_deconstruction.elements[1].color_palette[0] = '#FFFFFF';
  caption.compositional_deconstruction.elements[1].desc = 'Copied taxi.';
  assert.equal(caption.compositional_deconstruction.elements[0].color_palette[0], '#22D3EE');
  assert.equal(caption.compositional_deconstruction.elements[0].desc, 'Yellow taxi.');

  assert.equal(duplicateIdeogramElement(caption, -1), null);
  assert.equal(duplicateIdeogramElement(caption, 99), null);
  assert.equal(caption.compositional_deconstruction.elements.length, 3);

  const parsed = JSON.parse(serializeIdeogramCaption(caption));
  assert.deepEqual(Object.keys(parsed.compositional_deconstruction.elements[1]), [
    'type',
    'bbox',
    'desc',
    'color_palette',
  ]);
  assert.equal(parsed.compositional_deconstruction.elements[1].desc, 'Copied taxi.');
});

test('layer structure helpers append boxless layers and preserve element data while reordering', () => {
  const caption = sampleCaption();
  caption.compositional_deconstruction.elements.push(
    { type: 'obj', desc: 'Wall', bbox: [0, 0, 1000, 1000], color_palette: ['#FF0000'], custom: { keep: true } },
    { type: 'text', text: 'SALE', desc: 'Poster', bbox: [20, 30, 90, 220], color_palette: ['#00FF00'] },
    { type: 'obj', desc: 'Window light', bbox: [100, 500, 700, 900], color_palette: ['#AA00FF'] },
  );
  const originalMovedElement = structuredClone(caption.compositional_deconstruction.elements[1]);

  const addedIndex = addIdeogramLayer(caption, 'text');
  assert.equal(addedIndex, 4);
  assert.deepEqual(caption.compositional_deconstruction.elements[4], { type: 'text', text: '', desc: '' });

  assert.equal(moveIdeogramElement(caption, 1, 3), true);
  assert.deepEqual(caption.compositional_deconstruction.elements[3], originalMovedElement);
  assert.equal(caption.compositional_deconstruction.elements[1].text, 'SALE');
  assert.equal(caption.compositional_deconstruction.elements[2].desc, 'Window light');

  assert.equal(moveIdeogramElement(caption, 3, 1), true);
  assert.deepEqual(caption.compositional_deconstruction.elements[1], originalMovedElement);
  assert.equal(moveIdeogramElement(caption, -1, 2), false);
  assert.equal(moveIdeogramElement(caption, 2, 99), false);
  assert.equal(moveIdeogramElement(caption, 2, 2), false);
});

test('generated box patches clamp, filter, dedupe, and preserve bbox-only edits', () => {
  const caption = sampleCaption();
  caption.compositional_deconstruction.elements.push({
    type: 'text',
    text: 'TAXI',
    desc: 'Roof text.',
    bbox: [1, 1, 2, 2],
  });

  const patches = normalizeGeneratedBoxPatches(
    {
      boxes: [
        { elementIndex: 0, bbox: [100.4, -20, 650, 1200] },
        { elementIndex: 1, bbox: [200, 200, 200, 260] },
        { elementIndex: 99, bbox: [0, 0, 100, 100] },
        { elementIndex: 0, bbox: [120, 220, 640, 820] },
      ],
    },
    caption.compositional_deconstruction.elements.length,
    2,
  );

  assert.deepEqual(patches, [{ elementIndex: 0, bbox: [120, 220, 640, 820] }]);
  assert.equal(applyGeneratedBoxPatches(caption, patches), 1);

  const parsed = JSON.parse(serializeIdeogramCaption(caption));
  assert.deepEqual(parsed.compositional_deconstruction.elements[0].bbox, [120, 220, 640, 820]);
  assert.equal(parsed.compositional_deconstruction.elements[0].desc, 'Yellow taxi.');
  assert.deepEqual(Object.keys(parsed.compositional_deconstruction.elements[0]), [
    'type',
    'bbox',
    'desc',
    'color_palette',
  ]);
});

test('generated element boxes can append layers for empty captions', () => {
  const caption = sampleCaption();
  caption.compositional_deconstruction.elements = [];

  const generatedElements = normalizeGeneratedElementBoxes(
    {
      generatedElements: [
        { type: 'obj', bbox: [100.4, -20, 650, 1200], desc: 'Yellow taxi.' },
        { type: 'text', bbox: [20, 30, 90, 220], text: 'TAXI', desc: 'Roof sign.' },
        { type: 'obj', bbox: [200, 200, 200, 260], desc: 'flat bad box' },
      ],
    },
    2,
  );

  assert.deepEqual(generatedElements, [
    { type: 'obj', bbox: [100, 0, 650, 1000], desc: 'Yellow taxi.' },
    { type: 'text', bbox: [20, 30, 90, 220], text: 'TAXI', desc: 'Roof sign.' },
  ]);
  const result = appendGeneratedIdeogramElements(caption, generatedElements);
  assert.deepEqual(result, { count: 2, firstElementIndex: 0 });

  const parsed = JSON.parse(serializeIdeogramCaption(caption));
  assert.deepEqual(Object.keys(parsed.compositional_deconstruction.elements[0]), ['type', 'bbox', 'desc']);
  assert.deepEqual(Object.keys(parsed.compositional_deconstruction.elements[1]), ['type', 'bbox', 'text', 'desc']);
  assert.equal(parsed.compositional_deconstruction.elements[0].desc, 'Yellow taxi.');
  assert.equal(parsed.compositional_deconstruction.elements[1].text, 'TAXI');
});

test('Ideogram JSON prompts explicitly allow NSFW captions', () => {
  const uiPromptSource = fs.readFileSync(new URL('../src/helpers/captionOptions.ts', import.meta.url), 'utf8');
  const backendPromptSource = fs.readFileSync(
    new URL('../../extensions_built_in/captioner/BaseCaptioner.py', import.meta.url),
    'utf8',
  );

  assert.match(uiPromptSource, /NSFW content is allowed/);
  assert.match(uiPromptSource, /censoring or omitting/);
  assert.match(backendPromptSource, /NSFW content is allowed/);
  assert.match(backendPromptSource, /censoring or omitting/);
});

test('IDEO-09: integer [0, 0, 1, 1] stays 1-unit box while serializeIdeogramCaption strips aspect_ratio and bbox_px', () => {
  const parsed = parseIdeogramCaption(
    JSON.stringify({
      aspect_ratio: '16:9',
      high_level_description: 'Tiny integer corner box.',
      style_description: {
        aesthetics: 'clean',
        lighting: 'soft',
        photo: 'photo',
        medium: 'photograph',
      },
      compositional_deconstruction: {
        background: 'White wall.',
        elements: [
          {
            type: 'obj',
            bbox: [0, 0, 1, 1],
            desc: 'Integer 1-unit box',
          },
          {
            type: 'obj',
            bbox_px: [50, 100, 250, 400],
            text: null,
            desc: 'Legacy pixel box',
          },
        ],
      },
    }),
    { width: 500, height: 500 },
  );

  assert.equal(parsed.kind, 'ideogram');
  assert.deepEqual([parsed.boxes[0].y1, parsed.boxes[0].x1, parsed.boxes[0].y2, parsed.boxes[0].x2], [0, 0, 1, 1]);

  const serialized = JSON.parse(serializeIdeogramCaption(parsed.data, { width: 500, height: 500 }));
  assert.equal('aspect_ratio' in serialized, false);
  assert.deepEqual(serialized.compositional_deconstruction.elements[0].bbox, [0, 0, 1, 1]);
  assert.deepEqual(serialized.compositional_deconstruction.elements[1].bbox, [100, 200, 500, 800]);
  assert.equal('bbox_px' in serialized.compositional_deconstruction.elements[1], false);
  assert.equal('text' in serialized.compositional_deconstruction.elements[1], false);
});
