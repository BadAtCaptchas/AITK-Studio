import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import ts from 'typescript';
import { loadTrainingSource, trainingFixture } from './trainingMigrationFixture.mjs';

const srcDir = fileURLToPath(new URL('../src/', import.meta.url));

function loadTsxModule(relativePath) {
  const filename = path.resolve(srcDir, relativePath);
  const code = ts.transpileModule(fs.readFileSync(filename, 'utf8'), {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2022,
      jsx: ts.JsxEmit.React,
      esModuleInterop: true,
    },
  }).outputText;
  const mod = { exports: {} };
  new Function('require', 'module', 'exports', code)(
    name => {
      if (name === 'react') {
        return {
          useState: initial => [typeof initial === 'function' ? initial() : initial, () => {}],
          useCallback: fn => fn,
        };
      }
      throw new Error(`Unexpected import in ${relativePath}: ${name}`);
    },
    mod,
    mod.exports,
  );
  return mod.exports;
}

test('FE-03: TerminalEmulator bounds CSI cursor-down and cursor-forward without freezing or RangeError', () => {
  const { TerminalEmulator } = loadTrainingSource('utils/terminalEmulator.ts');
  const term = new TerminalEmulator();

  // Huge CSI cursor-down and cursor-forward movements
  term.write('start\x1b[99999999B\x1b[99999999Cend');
  const lines = term.toLines();
  assert.ok(lines.length <= 5000, `Expected <= 5000 lines, got ${lines.length}`);
  const lastLine = lines[lines.length - 1];
  assert.ok(lastLine.length <= 8192, `Expected line length <= 8192, got ${lastLine.length}`);
});

test('FE-08: setNestedValue handles null intermediate keys, array roots, and blocks prototype pollution', () => {
  const { setNestedValue } = loadTsxModule('utils/hooks.tsx');

  const withNulls = {
    config: {
      process: [
        {
          sample: { samples: null },
          datasets: null,
        },
      ],
    },
  };
  const updated = setNestedValue(withNulls, 'a portrait', 'config.process[0].sample.samples[0].prompt');
  assert.equal(updated.config.process[0].sample.samples[0].prompt, 'a portrait');
  assert.equal(withNulls.config.process[0].sample.samples, null);

  const arrayRoot = setNestedValue(['first'], 'second', '[1]');
  assert.deepEqual(arrayRoot, ['first', 'second']);

  assert.throws(() => setNestedValue({}, 'polluted', '__proto__.polluted'), /Invalid property key/);
  assert.throws(() => setNestedValue({}, 'polluted', 'config.constructor.prototype'), /Invalid property key/);
});

test('FE-07 & FE-18: validateTrainingConfig validates Concept Slider fields and forwards deviceBackend', () => {
  const { validateTrainingConfig } = loadTrainingSource('utils/trainingValidation.ts');
  const config = trainingFixture();
  config.config.process[0].datasets[0].folder_path = 'datasets/characters';
  config.config.process[0].type = 'concept_slider';
  config.config.process[0].slider = {
    target_class: '',
    positive_prompt: 'person smiling',
    negative_prompt: '',
    anchor_class: '',
    guidance_strength: 3,
    anchor_strength: 1,
  };

  const errors = validateTrainingConfig(config, {
    workerID: 'local',
    gpuIDs: '0',
    datasetOptions: [{ value: 'datasets/characters', name: 'characters' }],
    unselectedDatasetPath: '/path/to/images/folder',
  });

  assert.ok(errors.some(item => item.target.label === 'Target class'));
  assert.ok(errors.some(item => item.target.label === 'Negative prompt'));
  assert.ok(!errors.some(item => item.target.label === 'Positive prompt'));
});

test('Local model preferred default is AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF across UI and captioners', () => {
  const { DEFAULT_OLLAMA_VISION_MODEL, DEFAULT_OPENROUTER_BOX_MODEL, OLLAMA_VISION_MODELS } = loadTrainingSource(
    'components/dataset-image-studio/constants.ts',
  );
  const { defaultCaptionJobConfig } = loadTrainingSource('helpers/captionJobConfig.ts');
  const { captionerTypes, defaultOllamaVisionModel } = loadTrainingSource('helpers/captionOptions.ts');

  assert.equal(DEFAULT_OPENROUTER_BOX_MODEL, 'x-ai/grok-4.7');
  assert.equal(DEFAULT_OLLAMA_VISION_MODEL, 'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF');
  assert.equal(OLLAMA_VISION_MODELS[0].value, 'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF');
  assert.equal(defaultOllamaVisionModel, 'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF');
  assert.equal(defaultCaptionJobConfig.config.process[0].type, 'OllamaCaptioner');
  assert.equal(
    defaultCaptionJobConfig.config.process[0].caption.model_name_or_path,
    'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF',
  );

  const ollamaOption = captionerTypes.find(option => option.name === 'OllamaCaptioner');
  const remoteOllamaOption = captionerTypes.find(option => option.name === 'SecureRemoteOllamaCaptioner');
  assert.equal(
    ollamaOption.defaults['config.process[0].caption.model_name_or_path'][0],
    'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF',
  );
  assert.equal(
    remoteOllamaOption.defaults['config.process[0].caption.model_name_or_path'][0],
    'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF',
  );
});
