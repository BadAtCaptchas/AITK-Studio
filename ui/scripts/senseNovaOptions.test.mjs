import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { createRequire } from 'node:module';
import ts from 'typescript';

const require = createRequire(import.meta.url);
const cache = new Map();
function loadSource(filename) {
  filename = path.resolve(filename);
  if (cache.has(filename)) return cache.get(filename);
  if (filename.endsWith('.json')) return JSON.parse(fs.readFileSync(filename, 'utf8'));
  const loadedModule = { exports: {} };
  cache.set(filename, loadedModule.exports);
  const source = ts.transpileModule(fs.readFileSync(filename, 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, esModuleInterop: true },
  }).outputText;
  new Function('require', 'module', 'exports', source)(
    specifier => {
      if (!specifier.startsWith('.') && !specifier.startsWith('@/')) return require(specifier);
      const target = specifier.startsWith('@/')
        ? path.resolve('src', specifier.slice(2))
        : path.resolve(path.dirname(filename), specifier);
      return loadSource(/\.(json|ts)$/.test(target) ? target : target + '.ts');
    },
    loadedModule,
    loadedModule.exports,
  );
  cache.set(filename, loadedModule.exports);
  return loadedModule.exports;
}
const { modelArchs, getTransformerQuantizationOptions } = loadSource('src/domain/modelOptions.ts');

test('SenseNova exposes generation and multi-reference editing without unloading its prefix', () => {
  const model = modelArchs.find(item => item.name === 'sensenova_u16');
  assert.ok(model);
  assert.equal(model.defaults['config.process[0].model.name_or_path'][0], 'Comfy-Org/SenseNova-U1');
  assert.equal(model.defaults['config.process[0].sample.sample_steps'][0], 50);
  assert.equal(model.defaults['config.process[0].sample.guidance_scale'][0], 4);
  assert.equal(model.defaults['config.process[0].train.unload_text_encoder'][0], false);
  assert.equal(model.defaults['config.process[0].train.timestep_type'][0], 'sigmoid');
  assert.ok(model.disableSections.includes('train.unload_text_encoder'));
  assert.ok(model.additionalSections.includes('datasets.multi_control_paths'));
  assert.ok(model.additionalSections.includes('sample.multi_ctrl_imgs'));
  assert.equal(model.hasMultiLinePrompts, true);
});
