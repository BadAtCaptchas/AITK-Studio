import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { afterEach, test } from 'node:test';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const {
  nextAutoBoxModelForProvider,
  nextRecaptionModelForProvider,
  persistedRecaptionQueueEntry,
  purgeLegacyPersistedRecaptionQueues,
  readPersistedRecaptionQueue,
  readRecaptionSettingsPreset,
  recaptionQueueStorageKey,
} = require('../dist/src/components/dataset-image-studio/recaption.js');

function installLocalStorage(entries = {}) {
  const store = new Map(Object.entries(entries));
  const localStorage = {
    get length() {
      return store.size;
    },
    key(index) {
      return Array.from(store.keys())[index] ?? null;
    },
    getItem(key) {
      return store.has(key) ? store.get(key) : null;
    },
    setItem(key, value) {
      store.set(String(key), String(value));
    },
    removeItem(key) {
      store.delete(String(key));
    },
  };

  Object.defineProperty(globalThis, 'window', {
    configurable: true,
    value: { localStorage },
  });

  return store;
}

const settings = {
  provider: 'openrouter',
  model: 'x-ai/grok-4.7',
  outputFormat: 'text',
  prompt: 'Caption the image.',
  systemPrompt: '',
  remoteWorkerId: '',
  maxNewTokens: 256,
};

afterEach(() => {
  delete globalThis.window;
});

test('persisted recaption queue entries omit plaintext captions', () => {
  const persisted = persistedRecaptionQueueEntry(
    {
      id: 'entry-1',
      item: { kind: 'plain', path: 'datasets/private/image.png' },
      key: 'datasets/private/image.png',
      name: 'image.png',
      existingCaption: 'SECRET_DECRYPTED_CAPTION',
      settings,
    },
    'queued',
  );
  const serialized = JSON.stringify(persisted);

  assert.equal(Object.hasOwn(persisted, 'existingCaption'), false);
  assert.equal(serialized.includes('SECRET_DECRYPTED_CAPTION'), false);
  assert.equal(serialized.includes('existingCaption'), false);
});

test('v2 queue snapshots restore metadata and settings only', () => {
  const storageKey = recaptionQueueStorageKey({
    datasetName: 'plain',
    datasetPath: 'E:/datasets/plain',
    workerID: 'local',
  });
  installLocalStorage({
    [storageKey]: JSON.stringify({
      version: 2,
      active: {
        id: 'entry-1',
        key: 'datasets/plain/image.png',
        name: 'image.png',
        existingCaption: 'SECRET_DECRYPTED_CAPTION',
        settings,
        status: 'running',
        updatedAt: '2026-07-06T00:00:00.000Z',
      },
      queue: [
        {
          id: 'entry-2',
          key: 'datasets/plain/next.png',
          name: 'next.png',
          existingCaption: 'ANOTHER_SECRET',
          settings,
          status: 'queued',
          updatedAt: '2026-07-06T00:01:00.000Z',
        },
      ],
      updatedAt: '2026-07-06T00:02:00.000Z',
    }),
  });

  const restored = readPersistedRecaptionQueue(storageKey);

  assert.equal(restored.version, 2);
  assert.equal(restored.active.key, 'datasets/plain/image.png');
  assert.equal(Object.hasOwn(restored.active, 'existingCaption'), false);
  assert.equal(restored.queue[0].key, 'datasets/plain/next.png');
  assert.equal(Object.hasOwn(restored.queue[0], 'existingCaption'), false);
  assert.equal(restored.queue[0].settings.model, settings.model);
});

test('legacy v1 queue snapshots are purged without touching v2 queues', () => {
  const store = installLocalStorage({
    'aitk.datasetEditor.recaptionQueue.v1:local:secret': '{"existingCaption":"SECRET"}',
    'aitk.datasetEditor.recaptionQueue.v2:local:plain': '{"version":2}',
    'aitk.datasetEditor.recaptionSettings.v1:local:plain': '{"model":"x-ai/grok-4.7"}',
  });

  purgeLegacyPersistedRecaptionQueues();

  assert.equal(store.has('aitk.datasetEditor.recaptionQueue.v1:local:secret'), false);
  assert.equal(store.has('aitk.datasetEditor.recaptionQueue.v2:local:plain'), true);
  assert.equal(store.has('aitk.datasetEditor.recaptionSettings.v1:local:plain'), true);
});

test('DatasetImageStudio persists recaption state directly without retired encrypted dataset gating', () => {
  const source = fs.readFileSync(
    path.join(process.cwd(), 'src/components/dataset-image-studio/DatasetImageStudio.tsx'),
    'utf8',
  );

  assert.doesNotMatch(source, /hasEncryptedItems/);
  assert.match(source, /readPersistedRecaptionQueue\(recaptionQueueStorageKeyValue\)/);
  assert.match(source, /window\.localStorage\.setItem\(storageKey, JSON\.stringify\(snapshot\)\)/);
  assert.match(source, /window\.localStorage\.setItem\(recaptionStorageKey, JSON\.stringify\(settings\)\)/);
  // IDEO-04: unmount auto-save skips explicitly discarded drafts
  assert.match(source, /if \(discardOnUnmountRef\.current\) return;/);
});

test('Grok 4.7 upgrade & provider model switching normalize retired Grok and cross-provider models', () => {
  installLocalStorage({
    'aitk.datasetEditor.recaptionSettings.v1:local:legacy': JSON.stringify({
      provider: 'openrouter',
      model: 'x-ai/grok-4.3',
      outputFormat: 'ideogram_json',
    }),
  });
  const upgraded = readRecaptionSettingsPreset('aitk.datasetEditor.recaptionSettings.v1:local:legacy');
  assert.equal(upgraded.model, 'x-ai/grok-4.7');

  assert.equal(nextAutoBoxModelForProvider('openrouter', 'gemma4:31b'), 'x-ai/grok-4.7');
  assert.equal(
    nextAutoBoxModelForProvider('openrouter', 'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF'),
    'x-ai/grok-4.7',
  );
  assert.equal(nextAutoBoxModelForProvider('openrouter', 'x-ai/grok-4.3'), 'x-ai/grok-4.7');
  assert.equal(nextAutoBoxModelForProvider('openrouter', 'google/gemini-2.5-pro'), 'google/gemini-2.5-pro');
  assert.equal(
    nextAutoBoxModelForProvider('ollama', 'google/gemini-2.5-pro'),
    'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF',
  );
  assert.equal(
    nextAutoBoxModelForProvider('ollama', 'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF'),
    'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF',
  );
  assert.equal(
    nextRecaptionModelForProvider('ollama', 'openai/gpt-4.1', []),
    'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF',
  );
  assert.equal(
    nextRecaptionModelForProvider('ollama', 'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF', []),
    'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF',
  );
});

test('IDEO-02, IDEO-03, IDEO-11: single recaption strips empty {existing_caption}, normalizes Ideogram JSON, and sharp transcodes/crops vision buffers', async () => {
  const sharp = require('sharp');
  const {
    STRICT_IDEOGRAM_JSON_SCHEMA,
    buildSingleRecaptionPrompt,
    validateGeneratedCaption,
  } = require('../dist/src/server/datasetSingleRecaption.js');
  const {
    cropVisionRegionDataUrl,
    normalizeVisionImageBuffer,
  } = require('../dist/src/server/openRouterImageData.js');

  // Strict schema compliance
  assert.deepEqual(
    Object.keys(STRICT_IDEOGRAM_JSON_SCHEMA.properties.style_description.properties).sort(),
    [...STRICT_IDEOGRAM_JSON_SCHEMA.properties.style_description.required].sort(),
  );
  assert.deepEqual(
    Object.keys(STRICT_IDEOGRAM_JSON_SCHEMA.properties.compositional_deconstruction.properties.elements.items.properties).sort(),
    [...STRICT_IDEOGRAM_JSON_SCHEMA.properties.compositional_deconstruction.properties.elements.items.required].sort(),
  );

  // Empty existing caption strips {existing_caption}
  const emptyPrompt = buildSingleRecaptionPrompt(null, 'ideogram_json', '');
  assert.equal(emptyPrompt.includes('{existing_caption}'), false);
  const populatedPrompt = buildSingleRecaptionPrompt(null, 'ideogram_json', 'A yellow cab.');
  assert.equal(populatedPrompt.includes('A yellow cab.'), true);

  // Normalization cleans raw VLM JSON into CaptionVerifier-compliant Ideogram JSON
  const normalizedCaption = validateGeneratedCaption(
    '```json\n' +
      JSON.stringify({
        aspect_ratio: '16:9',
        style_description: {
          medium: 'Graphic Design',
          photo: null,
          art_style: 'flat vector poster',
          aesthetics: 'clean',
          lighting: 'even',
          color_palette: ['#aabbcc'],
        },
        high_level_description: 'A vector poster of a yellow cab.',
        compositional_deconstruction: {
          elements: [
            {
              desc: 'Yellow cab',
              type: 'obj',
              text: null,
              bbox: [100, 200, 600, 800],
              color_palette: ['#facc15'],
            },
          ],
          background: 'Cream backdrop.',
        },
      }) +
      '\n```',
    'ideogram_json',
  );
  const reparsed = JSON.parse(normalizedCaption);
  assert.equal('aspect_ratio' in reparsed, false);
  assert.deepEqual(Object.keys(reparsed), [
    'high_level_description',
    'style_description',
    'compositional_deconstruction',
  ]);
  assert.deepEqual(Object.keys(reparsed.style_description), [
    'aesthetics',
    'lighting',
    'medium',
    'art_style',
    'color_palette',
  ]);
  assert.deepEqual(reparsed.style_description.color_palette, ['#AABBCC']);
  assert.equal('text' in reparsed.compositional_deconstruction.elements[0], false);

  // Sharp transcodes oversized images and crops target regions
  const largePng = await sharp({
    create: {
      width: 2000,
      height: 1000,
      channels: 3,
      background: { r: 240, g: 200, b: 20 },
    },
  })
    .png()
    .toBuffer();

  const prepared = await normalizeVisionImageBuffer(largePng, 'image/png', { maxDimension: 1000 });
  assert.equal(prepared.transcoded, true);
  assert.equal(prepared.width, 1000);
  assert.equal(prepared.height, 500);
  assert.match(prepared.dataUrl, /^data:image\/jpeg;base64,/);

  const cropped = await cropVisionRegionDataUrl(prepared.bytes, [200, 200, 600, 600]);
  assert.ok(cropped);
  assert.match(cropped.dataUrl, /^data:image\/jpeg;base64,/);
  assert.ok(cropped.width > 0 && cropped.height > 0);
});
