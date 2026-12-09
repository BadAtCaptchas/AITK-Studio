import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { analyzeTrainingAdvisor } from '../dist/src/server/trainingAdvisor.js';

function makeDataset(files) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'aitk-advisor-'));
  for (const [relativePath, content] of Object.entries(files)) {
    const filePath = path.join(root, relativePath);
    fs.mkdirSync(path.dirname(filePath), { recursive: true });
    fs.writeFileSync(filePath, content);
  }
  return root;
}

function baseConfig(datasetPath) {
  return {
    job: 'extension',
    config: {
      name: 'advisor_test',
      process: [
        {
          type: 'diffusion_trainer',
          training_folder: 'output',
          device: 'cuda',
          performance_log_every: 10,
          network: {
            type: 'lora',
            linear: 32,
            linear_alpha: 32,
            conv: 16,
            conv_alpha: 16,
            lokr_full_rank: false,
            lokr_factor: -1,
            lokr_use_tucker: false,
            lokr_use_scalar: false,
            lokr_decompose_both: false,
            lokr_rank_dropout_scale: false,
            lokr_weight_decompose: false,
            lokr_wd_on_output: true,
            lokr_full_matrix: false,
            lokr_bypass_mode: false,
            lokr_rs_lora: false,
            lokr_unbalanced_factorization: false,
            lokr_legacy_factorization: true,
            network_kwargs: { ignore_if_contains: [] },
          },
          save: {
            dtype: 'bf16',
            save_every: 100,
            max_step_saves_to_keep: 4,
            save_format: 'diffusers',
            push_to_hub: false,
          },
          datasets: [
            {
              folder_path: datasetPath,
              mask_path: null,
              mask_min_value: 0.1,
              default_caption: '',
              caption_ext: 'txt',
              caption_dropout_rate: 0.05,
              cache_latents_to_disk: false,
              is_reg: false,
              network_weight: 1,
              resolution: [512],
              controls: [],
              shrink_video_to_frames: true,
              num_frames: 1,
              flip_x: false,
              flip_y: false,
              num_repeats: 1,
            },
          ],
          train: {
            batch_size: 1,
            bypass_guidance_embedding: true,
            steps: 300,
            gradient_accumulation: 1,
            train_unet: true,
            train_text_encoder: false,
            gradient_checkpointing: true,
            noise_scheduler: 'flowmatch',
            optimizer: 'adamw8bit',
            timestep_type: 'sigmoid',
            content_or_style: 'balanced',
            optimizer_params: { weight_decay: 0.0001 },
            unload_text_encoder: false,
            cache_text_embeddings: false,
            lr: 0.0001,
            skip_first_sample: false,
            force_first_sample: false,
            disable_sampling: false,
            dtype: 'bf16',
            diff_output_preservation: false,
            diff_output_preservation_multiplier: 1,
            diff_output_preservation_class: 'person',
            switch_boundary_every: 1,
            loss_type: 'mse',
          },
          logging: {
            log_every: 1,
            use_ui_logger: true,
            monitor_every: 1,
          },
          model: {
            name_or_path: 'ostris/Flex.1-alpha',
            quantize: true,
            qtype: 'qfloat8',
            quantize_te: true,
            qtype_te: 'qfloat8',
            arch: 'flex1',
            low_vram: false,
            model_kwargs: {},
          },
          sample: {
            sampler: 'flowmatch',
            sample_every: 100,
            width: 512,
            height: 512,
            samples: [{ prompt: 'test subject' }],
            neg: '',
            seed: 1,
            walk_seed: true,
            guidance_scale: 4,
            sample_steps: 20,
            num_frames: 1,
            fps: 1,
          },
        },
      ],
    },
    meta: { name: '[name]', version: '1.0' },
  };
}

function findingIds(result) {
  return new Set(result.findings.map(finding => finding.id));
}

test('preflight uses dataset browser formats, rejects obsolete encrypted markers, and treats remote contents as unchecked', () => {
  const dataset = makeDataset({ 'one.webm': 'video', 'one.txt': 'caption', 'two.m4a': 'audio', 'two.txt': 'caption', 'three.aac': 'audio', 'three.txt': 'caption' });
  try {
    assert.equal(analyzeTrainingAdvisor(baseConfig(dataset)).datasetStats.mediaFiles, 3);
    fs.writeFileSync(path.join(dataset, '.aitk_encrypted_dataset.json'), '{}');
    const locked = analyzeTrainingAdvisor(baseConfig(dataset));
    assert.equal(findingIds(locked).has('dataset.0.obsolete_encrypted'), true);
    assert.equal(findingIds(locked).has('dataset.0.empty'), false);
    const remote = analyzeTrainingAdvisor(baseConfig('aitk-dataset://remote/worker/data'));
    assert.equal(remote.datasetStats.uncheckedDatasets, 1);
    assert.equal(findingIds(remote).has('dataset.0.inaccessible'), false);
  } finally { fs.rmSync(dataset, { recursive: true, force: true }); }
});

test('preflight reports text encoder training with cached embeddings', () => {
  const dataset = makeDataset({
    'one.jpg': 'image',
    'one.txt': 'caption',
  });
  const config = baseConfig(dataset);
  const process = config.config.process[0];
  process.model.low_vram = true;
  process.train.train_text_encoder = true;
  process.train.cache_text_embeddings = true;

  const result = analyzeTrainingAdvisor(config, { scanFileLimit: 20 });
  const ids = findingIds(result);

  assert.ok(ids.has('train.text_encoder.cache_conflict'));
});

test('preflight reports official FLUX guidance bypass mismatch', () => {
  const dataset = makeDataset({
    'one.jpg': 'image',
    'one.txt': 'caption',
  });
  const config = baseConfig(dataset);
  const process = config.config.process[0];
  process.model.arch = 'flux';
  process.model.name_or_path = 'black-forest-labs/FLUX.1-dev';
  process.train.bypass_guidance_embedding = true;

  const result = analyzeTrainingAdvisor(config, { scanFileLimit: 20 });
  const ids = findingIds(result);

  assert.ok(ids.has('train.bypass_guidance_embedding.flux'));
});

test('preflight reports Flex guidance bypass mismatch', () => {
  const dataset = makeDataset({
    'one.jpg': 'image',
    'one.txt': 'caption',
  });
  const config = baseConfig(dataset);
  config.config.process[0].train.bypass_guidance_embedding = false;

  const result = analyzeTrainingAdvisor(config, { scanFileLimit: 20 });
  const ids = findingIds(result);

  assert.ok(ids.has('train.bypass_guidance_embedding.flex'));
});

test('preflight reports Ideogram guidance bypass mismatch', () => {
  const dataset = makeDataset({
    'one.jpg': 'image',
    'one.txt': 'caption',
  });
  const config = baseConfig(dataset);
  const process = config.config.process[0];
  process.model.arch = 'ideogram4';
  process.model.name_or_path = 'ideogram-ai/ideogram-4-nf4';
  process.train.bypass_guidance_embedding = true;

  const result = analyzeTrainingAdvisor(config, { scanFileLimit: 20 });
  const ids = findingIds(result);

  assert.ok(ids.has('train.bypass_guidance_embedding.ideogram'));
});

test('preflight warns for Ideogram no-unconditional experimental mode', () => {
  const dataset = makeDataset({
    'one.jpg': 'image',
    'one.txt': 'caption',
  });
  const config = baseConfig(dataset);
  const process = config.config.process[0];
  process.model.arch = 'ideogram4';
  process.model.name_or_path = 'ideogram-ai/ideogram-4-nf4';
  process.model.model_kwargs.skip_unconditional_transformer_for_training = true;
  process.train.bypass_guidance_embedding = false;

  const result = analyzeTrainingAdvisor(config, { scanFileLimit: 20 });
  const ids = findingIds(result);

  assert.ok(ids.has('model.ideogram.skip_unconditional_transformer'));
});

test('preflight keeps no-unconditional warning scoped to Ideogram', () => {
  const dataset = makeDataset({
    'one.jpg': 'image',
    'one.txt': 'caption',
  });
  const config = baseConfig(dataset);
  const process = config.config.process[0];
  process.model.arch = 'flux';
  process.model.name_or_path = 'black-forest-labs/FLUX.1-dev';
  process.model.model_kwargs.skip_unconditional_transformer_for_training = true;
  process.train.bypass_guidance_embedding = false;

  const result = analyzeTrainingAdvisor(config, { scanFileLimit: 20 });
  const ids = findingIds(result);

  assert.ok(!ids.has('model.ideogram.skip_unconditional_transformer'));
});

test('preflight reports Klein guidance bypass mismatch', () => {
  const dataset = makeDataset({
    'one.jpg': 'image',
    'one.txt': 'caption',
  });
  const config = baseConfig(dataset);
  const process = config.config.process[0];
  process.model.arch = 'flux2_klein_9b';
  process.model.name_or_path = 'black-forest-labs/FLUX.2-klein-base-9B';
  process.train.bypass_guidance_embedding = true;

  const result = analyzeTrainingAdvisor(config, { scanFileLimit: 20 });
  const ids = findingIds(result);

  assert.ok(ids.has('train.bypass_guidance_embedding.klein'));
});

test('preflight accepts matching Flux and Flex guidance bypass settings', () => {
  const dataset = makeDataset({
    'one.jpg': 'image',
    'one.txt': 'caption',
  });
  const fluxConfig = baseConfig(dataset);
  const fluxProcess = fluxConfig.config.process[0];
  fluxProcess.model.arch = 'flux_kontext';
  fluxProcess.model.name_or_path = 'black-forest-labs/FLUX.1-Kontext-dev';
  fluxProcess.train.bypass_guidance_embedding = false;

  const fluxIds = findingIds(analyzeTrainingAdvisor(fluxConfig, { scanFileLimit: 20 }));
  assert.ok(!fluxIds.has('train.bypass_guidance_embedding.flux'));

  const flexConfig = baseConfig(dataset);
  const flexIds = findingIds(analyzeTrainingAdvisor(flexConfig, { scanFileLimit: 20 }));
  assert.ok(!flexIds.has('train.bypass_guidance_embedding.flex'));

  const ideogramConfig = baseConfig(dataset);
  const ideogramProcess = ideogramConfig.config.process[0];
  ideogramProcess.model.arch = 'ideogram4:fp8';
  ideogramProcess.model.name_or_path = 'ideogram-ai/ideogram-4-fp8';
  ideogramProcess.train.bypass_guidance_embedding = false;
  const ideogramIds = findingIds(analyzeTrainingAdvisor(ideogramConfig, { scanFileLimit: 20 }));
  assert.ok(!ideogramIds.has('train.bypass_guidance_embedding.ideogram'));

  const kleinConfig = baseConfig(dataset);
  const kleinProcess = kleinConfig.config.process[0];
  kleinProcess.model.arch = 'asymflux2_klein_9b';
  kleinProcess.model.name_or_path = 'Lakonik/AsymFLUX.2-klein-9B';
  kleinProcess.train.bypass_guidance_embedding = false;
  const kleinIds = findingIds(analyzeTrainingAdvisor(kleinConfig, { scanFileLimit: 20 }));
  assert.ok(!kleinIds.has('train.bypass_guidance_embedding.klein'));
});

test('preflight reports missing and empty captions', () => {
  const dataset = makeDataset({
    'one.jpg': 'image',
    'one.txt': '',
    'two.png': 'image',
  });

  const result = analyzeTrainingAdvisor(baseConfig(dataset), { scanFileLimit: 20 });
  const ids = findingIds(result);

  assert.ok(ids.has('dataset.0.captions.empty'));
  assert.ok(ids.has('dataset.0.captions.some_missing'));
  assert.equal(result.datasetStats?.mediaFiles, 2);
  assert.equal(result.datasetStats?.emptyCaptions, 1);
});

test('preflight reports dominant alternate caption extension', () => {
  const files = {};
  for (let index = 0; index < 10; index += 1) {
    files[`image_${index}.jpg`] = 'image';
    files[`image_${index}.sdxl`] = 'sdxl caption';
  }
  const dataset = makeDataset(files);

  const result = analyzeTrainingAdvisor(baseConfig(dataset), { scanFileLimit: 20 });
  const ids = findingIds(result);

  assert.ok(ids.has('dataset.0.caption_ext_mismatch'));
  assert.equal(result.datasetStats?.captionExtensionMismatches, 10);
});

test('preflight ignores mixed sidecar captions when configured extension has reasonable coverage', () => {
  const files = {};
  for (let index = 0; index < 10; index += 1) {
    files[`image_${index}.jpg`] = 'image';
    files[`image_${index}.json`] = 'json caption';
    files[`image_${index}.sdxl`] = 'sdxl caption';
  }
  for (let index = 0; index < 6; index += 1) {
    files[`image_${index}.txt`] = 'txt caption';
  }
  const dataset = makeDataset(files);

  const result = analyzeTrainingAdvisor(baseConfig(dataset), { scanFileLimit: 20 });
  const ids = findingIds(result);

  assert.ok(!ids.has('dataset.0.caption_ext_mismatch'));
  assert.equal(result.datasetStats?.mediaFiles, 10);
  assert.equal(result.datasetStats?.captionFiles, 6);
});

test('preflight reports placeholder and inaccessible datasets', () => {
  const placeholderResult = analyzeTrainingAdvisor(baseConfig('/path/to/images/folder'));
  const inaccessibleResult = analyzeTrainingAdvisor(baseConfig(path.join(os.tmpdir(), 'missing-advisor-dataset')));

  assert.ok(findingIds(placeholderResult).has('dataset.0.placeholder'));
  assert.ok(findingIds(inaccessibleResult).has('dataset.0.inaccessible'));
});

test('preflight reports phase step mismatches and risky learning rates', () => {
  const dataset = makeDataset({ 'one.jpg': 'image', 'one.txt': 'caption' });
  const config = baseConfig(dataset);
  const processConfig = config.config.process[0];
  processConfig.train.lr = 0.002;
  processConfig.train.phases = [
    { name: 'Warmup', steps: 100, lr: 0.0001 },
    { name: 'Detail', steps: 100, lr: 0.00005 },
  ];

  const result = analyzeTrainingAdvisor(config);
  const ids = findingIds(result);

  assert.ok(ids.has('train.lr.critical'));
  assert.ok(ids.has('phases.invalid.0'));
  assert.ok(result.findings.some(finding => /sum of manual phase steps/.test(finding.message)));
});

test('preflight skips generic learning rate warning for Prodigy optimizers', () => {
  const dataset = makeDataset({ 'one.jpg': 'image', 'one.txt': 'caption' });
  const config = baseConfig(dataset);
  const processConfig = config.config.process[0];
  processConfig.train.optimizer = 'prodigyopt';
  processConfig.train.lr = 1;

  const result = analyzeTrainingAdvisor(config);
  const ids = findingIds(result);

  assert.ok(!ids.has('train.lr.warning'));
  assert.ok(!ids.has('train.lr.critical'));
});

test('preflight keeps generic learning rate warning for non-Prodigy optimizers', () => {
  const dataset = makeDataset({ 'one.jpg': 'image', 'one.txt': 'caption' });
  const config = baseConfig(dataset);
  const processConfig = config.config.process[0];
  processConfig.train.optimizer = 'adamw8bit';
  processConfig.train.lr = 0.002;

  const result = analyzeTrainingAdvisor(config);
  const ids = findingIds(result);

  assert.ok(ids.has('train.lr.critical'));
});

test('preflight rejects removed automatic phases with migration guidance', () => {
  const dataset = makeDataset({ 'one.jpg': 'image', 'one.txt': 'caption' });
  const config = baseConfig(dataset);
  const processConfig = config.config.process[0];
  processConfig.train.auto_train = true;
  processConfig.train.phases = [
    { name: 'Shape', lr: 0.00002, auto_advance: { type: 'loss_plateau' } },
    { name: 'Detail', lr: 0.000005, auto_advance: { type: 'loss_plateau' } },
  ];

  const result = analyzeTrainingAdvisor(config);
  const ids = findingIds(result);

  assert.ok(ids.has('phases.invalid.0'));
  assert.ok(result.findings.some(finding => /no longer supported/.test(finding.message)));
});

test('preflight reports invalid SEGA distillation configuration', () => {
  const dataset = makeDataset({ 'one.png': 'fake', 'one.txt': 'caption' });
  const config = baseConfig(dataset);
  const processConfig = config.config.process[0];
  processConfig.train.sega_distill = true;
  processConfig.train.diff_output_preservation = true;
  processConfig.train.do_prior_divergence = true;
  processConfig.train.inverted_mask_prior = true;
  processConfig.model.arch = 'flex1';
  processConfig.network.type = 'lokr';

  const result = analyzeTrainingAdvisor(config, { scanFileLimit: 20 });
  const ids = findingIds(result);

  assert.ok(ids.has('train.sega_distill.unsupported_arch'));
  assert.ok(ids.has('train.sega_distill.non_lora'));
  assert.ok(ids.has('train.sega_distill.conflicts'));
  assert.ok(ids.has('train.sega_distill.teacher_cost'));
});

test('preflight accepts compatible SEGA distillation configuration with teacher cost note', () => {
  const dataset = makeDataset({ 'one.png': 'fake', 'one.txt': 'caption' });
  const config = baseConfig(dataset);
  const processConfig = config.config.process[0];
  processConfig.train.sega_distill = true;
  processConfig.model.arch = 'zimage:turbo';
  processConfig.network.type = 'lora';

  const result = analyzeTrainingAdvisor(config, { scanFileLimit: 20 });
  const ids = findingIds(result);

  assert.ok(!ids.has('train.sega_distill.unsupported_arch'));
  assert.ok(!ids.has('train.sega_distill.non_lora'));
  assert.ok(!ids.has('train.sega_distill.conflicts'));
  assert.ok(ids.has('train.sega_distill.teacher_cost'));
});

test('preflight accepts mixed-case LoRA network type for SEGA distillation', () => {
  const dataset = makeDataset({ 'one.png': 'fake', 'one.txt': 'caption' });
  const config = baseConfig(dataset);
  const processConfig = config.config.process[0];
  processConfig.train.sega_distill = true;
  processConfig.model.arch = 'flux2';
  processConfig.network.type = 'LoRA';

  const result = analyzeTrainingAdvisor(config, { scanFileLimit: 20 });
  const ids = findingIds(result);

  assert.ok(!ids.has('train.sega_distill.non_lora'));
  assert.ok(ids.has('train.sega_distill.teacher_cost'));
});

test('preflight labels Klein SEGA distillation as experimental parity behavior', () => {
  const dataset = makeDataset({ 'one.png': 'fake', 'one.txt': 'caption' });
  const config = baseConfig(dataset);
  const processConfig = config.config.process[0];
  processConfig.train.sega_distill = true;
  processConfig.train.bypass_guidance_embedding = false;
  processConfig.model.arch = 'flux2_klein_9b';
  processConfig.model.name_or_path = 'black-forest-labs/FLUX.2-klein-base-9B';
  processConfig.network.type = 'lora';

  const result = analyzeTrainingAdvisor(config, { scanFileLimit: 20 });
  const ids = findingIds(result);

  assert.ok(!ids.has('train.sega_distill.unsupported_arch'));
  assert.ok(!ids.has('train.sega_distill.non_lora'));
  assert.ok(ids.has('train.sega_distill.experimental_klein'));
  assert.ok(ids.has('train.sega_distill.teacher_cost'));
});

test('preflight rejects removed automatic training even without advancement settings', () => {
  const dataset = makeDataset({ 'one.jpg': 'image', 'one.txt': 'caption' });
  const config = baseConfig(dataset);
  const processConfig = config.config.process[0];
  processConfig.train.auto_train = true;
  processConfig.train.phases = [{ name: 'Shape', lr: 0.00002 }];

  const result = analyzeTrainingAdvisor(config);
  const ids = findingIds(result);

  assert.ok(ids.has('phases.invalid.0'));
});

test('live advisor reports OOM, memory pressure, and plateau signals', () => {
  const dataset = makeDataset({ 'one.jpg': 'image', 'one.txt': 'caption' });
  const config = baseConfig(dataset);
  config.config.process[0].sample.sample_every = 1000;
  config.config.process[0].save.save_every = 1000;
  const lossPoints = Array.from({ length: 140 }, (_, step) => ({
    step,
    wall_time: step,
    value: 1 - Math.min(step, 20) * 0.001,
  }));

  const result = analyzeTrainingAdvisor(config, {
    scanDatasets: false,
    job: { id: 'job1', step: 180, status: 'running', speed_string: '' },
    metrics: {
      series: {
        'loss/loss': { key: 'loss/loss', points: lossPoints, latest: lossPoints[lossPoints.length - 1] },
        'train/oom_skipped': { key: 'train/oom_skipped', points: [{ step: 20, value: 1 }], latest: { step: 20, value: 1 } },
        'train/gpu_mem_used_pct': {
          key: 'train/gpu_mem_used_pct',
          points: [{ step: 180, value: 96 }],
          latest: { step: 180, value: 96 },
        },
      },
    },
  });
  const ids = findingIds(result);

  assert.ok(ids.has('live.oom_skips'));
  assert.ok(ids.has('live.gpu_memory.high'));
  assert.ok(ids.has('live.loss.plateau'));
});

test('clean preflight has no findings', () => {
  const dataset = makeDataset({ 'one.jpg': 'image', 'one.txt': 'caption' });
  const result = analyzeTrainingAdvisor(baseConfig(dataset));

  assert.equal(result.findings.length, 0);
  assert.equal(result.summary.text, 'No training quality issues found');
});
