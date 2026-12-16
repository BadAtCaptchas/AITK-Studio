import type { ReactNode } from 'react';
import { ConfigDoc, GroupedSelectOption, SelectOption, JobConfig } from '@/types';
import { defaultSliderConfig } from './trainingDefaults';
import {
  defaultAudioSampleConfig,
  defaultSampleConfig,
  defaultYue2SampleConfig,
  defaultQwen25OmniSampleConfig,
} from '@/helpers/defaultSamples';

import contract from './modelCapabilities.json';

type Control = 'depth' | 'line' | 'pose' | 'inpaint';

type DisableableSections =
  | 'model.quantize'
  | 'model.quantize_te'
  | 'train.timestep_type'
  | 'network.conv'
  | 'trigger_word'
  | 'train.diff_output_preservation'
  | 'train.blank_prompt_preservation'
  | 'train.train_text_encoder'
  | 'train.unload_text_encoder'
  | 'slider';

type AdditionalSections =
  | 'sample.duration'
  | 'model.model_kwargs.instruction'
  | 'datasets.control_path'
  | 'datasets.multi_control_paths'
  | 'datasets.do_i2v'
  | 'datasets.do_audio'
  | 'datasets.audio_normalize'
  | 'datasets.audio_preserve_pitch'
  | 'datasets.auto_frame_count'
  | 'datasets.include_images_in_video_dataset'
  | 'sample.ctrl_img'
  | 'sample.multi_ctrl_imgs'
  | 'train.audio_loss_multiplier'
  | 'train.ltx_strategy'
  | 'datasets.num_frames'
  | 'model.multistage'
  | 'model.layer_offloading'
  | 'model.low_vram'
  | 'model.qie.match_target_res'
  | 'model.assistant_lora_path'
  | 'model.model_kwargs.kv_cache'
  | 'model.ideogram_skip_unconditional_transformer';

type ModelGroup = 'image' | 'instruction' | 'video' | 'experimental' | 'audio' | 'llm';

export type SampleTag = {
  title: string;
  type: 'text' | 'multiline' | 'number';
  full?: boolean;
};

export interface SampleTags {
  [key: string]: SampleTag;
}

export interface ModelNotes {
  summary: string;
  paragraphs?: string[];
  codeBlock?: string;
  link?: {
    href: string;
    label: string;
  };
}

export interface ModelArch {
  name: string;
  label: string;
  group: ModelGroup;
  gateUrl?: string;
  controls?: Control[];
  isVideoModel?: boolean;
  hasMultiLinePrompts?: boolean;
  defaults?: { [key: string]: any };
  disableSections?: DisableableSections[];
  additionalSections?: AdditionalSections[];
  accuracyRecoveryAdapters?: { [key: string]: string };
  sampleTags?: SampleTags;
  modelNotes?: ModelNotes;
  extensionNotes?: ReactNode;
  customSections?: (config: JobConfig, setJobConfig: (value: unknown, key: string) => void) => ReactNode;
  allowedNetworkTypes?: string[];
  customModelSelectOptions?: Array<{
    label: string;
    options: SelectOption[];
    getValue: (config: JobConfig) => string;
    onChange: (value: string, config: JobConfig, setJobConfig: (value: unknown, key: string) => void) => void;
    doc?: ConfigDoc;
  }>;
}

const defaultNameOrPath = '';
const defaultLinearRank = 32;

const mossImageEditNotes: ModelNotes = {
  summary: 'Using MOSS-Image edit LoRAs in ComfyUI requires companion custom nodes.',
  link: {
    href: 'https://github.com/ostris/ComfyUI-MOSS-Image-Ostris-Edit',
    label: 'ComfyUI-MOSS-Image-Ostris-Edit',
  },
};

const modelPresentation: ModelArch[] = [
  {
    name: "sensenova_u16",
    label: "SenseNova-U1.6-8B-MoT",
    group: "image",
    defaults: {
      // default updates when [selected, unselected] in the UI
      // the Comfy-Org repack (local copies in the comfy models folder win);
      // a single-file .safetensors (fine-tune) loads as named
      "config.process[0].model.name_or_path": [
        "Comfy-Org/SenseNova-U1",
        defaultNameOrPath,
      ],
      // convrot8 attaches the repack's int8 convrot file as-is (both halves)
      "config.process[0].model.quantize": [true, false],
      "config.process[0].model.qtype": ["convrot8", "qfloat8"],
      "config.process[0].model.quantize_te": [true, false],
      "config.process[0].model.qtype_te": ["convrot8", "qfloat8"],
      "config.process[0].model.low_vram": [true, false],
      "config.process[0].sample.sampler": ["flowmatch", "flowmatch"],
      "config.process[0].train.noise_scheduler": ["flowmatch", "flowmatch"],
      "config.process[0].sample.width": [1024, 1024],
      "config.process[0].sample.height": [1024, 1024],
      // vendor defaults: CFG 4, 50 steps, shift 3
      "config.process[0].sample.guidance_scale": [4, 4],
      "config.process[0].sample.sample_steps": [50, 25],
      // sigmoid = the vendor's training sampler (logit-normal 0 / 1, no shift);
      // the model already weights its loss like the vendor (1 / sigma^2), so
      // "weighted" would multiply its own loss weights on top
      "config.process[0].train.timestep_type": ["sigmoid", "sigmoid"],
      // prompts cache as token ids; the prefix weights stay loaded either way
      "config.process[0].train.unload_text_encoder": [false, false],
    },
    disableSections: ["network.conv", "train.unload_text_encoder"],
    // one model: it edits when the dataset has control paths, and is plain
    // text to image when it does not
    additionalSections: [
      "datasets.multi_control_paths",
      "sample.multi_ctrl_imgs",
      "model.layer_offloading",
      "model.low_vram",
    ],
    hasMultiLinePrompts: true,
  },
  {
    name: 'flux3',
    label: 'FLUX.3 Image Klein (base)',
    group: 'image',
    gateUrl: 'https://huggingface.co/black-forest-labs/flux-3-image-klein-base',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['black-forest-labs/flux-3-image-klein-base', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.qtype': ['convrot8', 'qfloat8'],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.qtype_te': ['convrot8', 'qfloat8'],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.width': [1024, 1024],
      'config.process[0].sample.height': [1024, 1024],
      'config.process[0].sample.guidance_scale': [3.5, 4],
      'config.process[0].sample.sample_steps': [28, 25],
      'config.process[0].train.timestep_type': ['shift', 'sigmoid'],
      'config.process[0].model.model_kwargs': [
        {
          match_target_res: true,
        },
        {},
      ],
    },
    disableSections: ['network.conv'],
    additionalSections: [
      'datasets.multi_control_paths',
      'sample.multi_ctrl_imgs',
      'model.layer_offloading',
      'model.low_vram',
      'model.qie.match_target_res',
    ],
  },
  {
    name: "fibo2",
    label: "Fibo 2.0 Dev",
    group: "image",
    defaults: {
      // default updates when [selected, unselected] in the UI
      // the Comfy-Org repack (vendor repo is gated); a comfy-layout
      // .safetensors path (fine-tune) loads as named
      "config.process[0].model.name_or_path": [
        "Comfy-Org/Fibo-2.0",
        defaultNameOrPath,
      ],
      // convrot8 attaches the repack's int8 convrot DiT / Qwen3-VL-4B as-is
      "config.process[0].model.quantize": [true, false],
      "config.process[0].model.qtype": ["convrot8", "qfloat8"],
      "config.process[0].model.quantize_te": [true, false],
      "config.process[0].model.qtype_te": ["convrot8", "qfloat8"],
      "config.process[0].model.low_vram": [true, false],
      "config.process[0].sample.sampler": ["flowmatch", "flowmatch"],
      "config.process[0].train.noise_scheduler": ["flowmatch", "flowmatch"],
      "config.process[0].sample.width": [1024, 1024],
      "config.process[0].sample.height": [1024, 1024],
      // vendor defaults: CFG 5 against the null caption, 30 steps
      "config.process[0].sample.guidance_scale": [5, 4],
      "config.process[0].sample.sample_steps": [30, 25],
      "config.process[0].train.timestep_type": ["weighted", "sigmoid"],
      "config.process[0].train.unload_text_encoder": [false, false],
      "config.process[0].train.train_text_encoder": [false, false],
      "config.process[0].model.model_kwargs": [
        {
          match_target_res: true,
        },
        {},
      ],
    },
    disableSections: ["network.conv", "train.unload_text_encoder", "train.train_text_encoder"],
    // one model: it edits when the dataset has control paths, and is plain
    // text to image when it does not
    additionalSections: [
      "datasets.multi_control_paths",
      "sample.multi_ctrl_imgs",
      "model.qie.match_target_res",
      "model.layer_offloading",
      "model.low_vram",
    ],
    hasMultiLinePrompts: true,
  },
  {
    name: 'moss_image',
    label: 'MOSS-Image SFT',
    group: 'image',
    defaults: {
      // default updates when [selected, unselected] in the UI
      // the vendor repo: its transformer is merged once into the comfy models
      // folder; a .safetensors path (fine-tune / int8 convrot repack) loads as named
      'config.process[0].model.name_or_path': ['OpenMOSS-Team/MOSS-Image-SFT', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.qtype': ['convrot8', 'qfloat8'],
      // Qwen3.5-9B text encoder
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.qtype_te': ['convrot8', 'qfloat8'],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.width': [1024, 1024],
      'config.process[0].sample.height': [1024, 1024],
      // vendor defaults: CFG 3 with block 22 skipped on the negative branch
      'config.process[0].sample.guidance_scale': [3, 4],
      'config.process[0].sample.sample_steps': [30, 25],
      'config.process[0].train.timestep_type': ['shift', 'sigmoid'],
      // sampling: the CFG negative branch skips these DiT blocks (zero-based)
      'config.process[0].model.model_kwargs': [
        {
          uncond_skip_layers: [22],
        },
        {},
      ],
      // keep the LoRA off the block the negative branch skips, so CFG's
      // skipped-block contrast stays the base model's
      'config.process[0].network.network_kwargs.ignore_if_contains': [['layers.22.'], []],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.layer_offloading', 'model.low_vram'],
  },
  {
    name: 'moss_image:base',
    label: 'MOSS-Image Base',
    group: 'image',
    defaults: {
      // default updates when [selected, unselected] in the UI
      // the vendor repo: Comfy-Org/MOSS-Image base files on disk win, else the
      // repack's bf16 (identical weights) is downloaded
      'config.process[0].model.name_or_path': ['OpenMOSS-Team/MOSS-Image-Base', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.qtype': ['convrot8', 'qfloat8'],
      // Qwen3.5-9B text encoder
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.qtype_te': ['convrot8', 'qfloat8'],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.width': [1024, 1024],
      'config.process[0].sample.height': [1024, 1024],
      // vendor defaults: CFG 3 with block 22 skipped on the negative branch
      'config.process[0].sample.guidance_scale': [3, 4],
      'config.process[0].sample.sample_steps': [30, 25],
      'config.process[0].train.timestep_type': ['shift', 'sigmoid'],
      // sampling: the CFG negative branch skips these DiT blocks (zero-based)
      'config.process[0].model.model_kwargs': [
        {
          uncond_skip_layers: [22],
        },
        {},
      ],
      // keep the LoRA off the block the negative branch skips, so CFG's
      // skipped-block contrast stays the base model's
      'config.process[0].network.network_kwargs.ignore_if_contains': [['layers.22.'], []],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.layer_offloading', 'model.low_vram'],
  },
  ...([false, true] as const).map((turbo): ModelArch => ({
    name: turbo ? 'moss_image:kromoss_turbo' : 'moss_image:kromoss',
    label: turbo ? 'Kromoss Turbo (8 steps)' : 'Kromoss',
    group: 'image',
    allowedNetworkTypes: ['lora', 'lokr'],
    defaults: {
      'config.process[0].model.name_or_path': ['lodestones/Kromoss', defaultNameOrPath],
      'config.process[0].model.dtype': ['bf16', undefined],
      'config.process[0].model.vae_path': ['lodestones/Kromoss/vae/flux2-vae_small.safetensors', undefined],
      'config.process[0].model.vae_dtype': ['fp32', undefined],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.qtype': ['convrot8', 'qfloat8'],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.qtype_te': ['convrot8', 'qfloat8'],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].model.layer_offloading': [true, false],
      'config.process[0].model.layer_offloading_backend': ['legacy', 'legacy'],
      'config.process[0].model.layer_offloading_transformer_percent': [1.0, 1.0],
      'config.process[0].model.layer_offloading_text_encoder_percent': [1.0, 1.0],
      'config.process[0].model.base_lora_path': [undefined, undefined],
      'config.process[0].model.assistant_lora_path': [undefined, undefined],
      'config.process[0].model.inference_lora_path': [undefined, undefined],
      'config.process[0].model.model_kwargs': [
        {
          sample_shift: 5,
          uncond_skip_layers: turbo ? [] : [22],
          ...(turbo ? { distillation_lora_path: 'lodestones/Kromoss/8-steps-dmd-lora.safetensors' } : {}),
        },
        {},
      ],
      'config.process[0].network.type': ['lora', 'lora'],
      'config.process[0].network.linear': [16, defaultLinearRank],
      'config.process[0].network.linear_alpha': [16, defaultLinearRank],
      'config.process[0].network.lokr_full_rank': [false, false],
      'config.process[0].network.lokr_factor': [-1, -1],
      'config.process[0].network.conv': [undefined, 16],
      'config.process[0].network.conv_alpha': [undefined, 16],
      'config.process[0].network.transformer_only': [true, true],
      'config.process[0].network.network_kwargs.ignore_if_contains': [turbo ? [] : ['layers.22.'], []],
      'config.process[0].train.batch_size': [1, 1],
      'config.process[0].train.train_unet': [true, true],
      'config.process[0].train.train_text_encoder': [false, false],
      'config.process[0].train.dtype': ['bf16', 'bf16'],
      'config.process[0].train.gradient_checkpointing': [true, true],
      'config.process[0].train.cache_text_embeddings': [true, false],
      'config.process[0].train.unload_text_encoder': [true, false],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['shift', 'sigmoid'],
      'config.process[0].train.optimizer': ['adamw8bit', 'adamw8bit'],
      'config.process[0].train.lr': [turbo ? 1e-5 : 1e-4, 1e-4],
      'config.process[0].datasets[x].resolution': [[1024], [512, 768, 1024]],
      'config.process[0].datasets[x].cache_latents_to_disk': [true, false],
      'config.process[0].datasets[x].cache_text_embeddings': [true, false],
      'config.process[0].datasets[x].caption_dropout_rate': [0, 0.05],
      'config.process[0].datasets[x].shuffle_tokens': [false, false],
      'config.process[0].datasets[x].token_dropout_rate': [0, 0],
      'config.process[0].datasets[x].random_triggers': [[], []],
      'config.process[0].datasets[x].random_crop': [false, false],
      'config.process[0].datasets[x].random_scale': [false, false],
      'config.process[0].datasets[x].flip_x': [false, false],
      'config.process[0].datasets[x].flip_y': [false, false],
      'config.process[0].datasets[x].augments': [[], []],
      'config.process[0].datasets[x].augmentations': [[], undefined],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.format': ['png', 'jpg'],
      'config.process[0].sample.width': [1024, 1024],
      'config.process[0].sample.height': [1024, 1024],
      'config.process[0].sample.sample_steps': [turbo ? 8 : 50, 25],
      'config.process[0].sample.guidance_scale': [turbo ? 1 : 3, 4],
      'config.process[0].sample.neg': ['', ''],
      'config.process[0].sample.keep_low_vram_for_samples': [true, false],
    },
    disableSections: ['network.conv', 'train.train_text_encoder'],
    additionalSections: ['model.low_vram', 'model.layer_offloading'],
    modelNotes: {
      summary: turbo ? 'Experimental Kromoss Turbo LoRA and LoKr training.' : 'Kromoss LoRA and LoKr training.',
      paragraphs: [
        '1024px starting profile for a 16 GB GPU: ConvRot W8A8, full layer offloading, cached latents and text embeddings. The Qwen3.5 encoder stays frozen; the publisher\'s small FLUX.2 VAE runs in FP32.',
        turbo
          ? 'Direct Turbo training is experimental: mechanical training checks do not establish that distilled image quality is preserved. The distillation adapter stays unmerged in FP32 at strength 1 during training and generation. Load exported training adapters with the same Kromoss base and distillation adapter.'
          : 'Previews use 50 steps, CFG 3 and shift 5. The negative branch skips block 22, which is excluded from adapter training.',
        'LoKr exports keep fused QKV projections and require a compatible fused MOSS loader.',
      ],
      link: { href: 'https://huggingface.co/lodestones/Kromoss', label: 'Kromoss model card and checkpoints' },
    },
  })),
  {
    name: 'moss_image:edit',
    label: 'MOSS-Image SFT [Edit Training]',
    group: 'experimental',
    modelNotes: mossImageEditNotes,
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['OpenMOSS-Team/MOSS-Image-SFT', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.qtype': ['convrot8', 'qfloat8'],
      // Qwen3.5-9B text encoder + vision tower (references ride in the prompt)
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.qtype_te': ['convrot8', 'qfloat8'],
      'config.process[0].model.low_vram': [true, false],
      // prompt embeds depend on the control images, so the TE stays loaded
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.width': [1024, 1024],
      'config.process[0].sample.height': [1024, 1024],
      'config.process[0].sample.guidance_scale': [3, 4],
      'config.process[0].sample.sample_steps': [30, 25],
      'config.process[0].train.timestep_type': ['shift', 'sigmoid'],
      // edit: references as clean t=0 latents + in the prompt; kv_cache:
      // references attend only to themselves, so sampling computes their K/V
      // once (must be trained that way)
      'config.process[0].model.model_kwargs': [
        {
          edit: true,
          kv_cache: true,
          match_target_res: true,
          uncond_skip_layers: [22],
        },
        {},
      ],
      'config.process[0].network.network_kwargs.ignore_if_contains': [['layers.22.'], []],
    },
    disableSections: ['network.conv', 'train.unload_text_encoder'],
    additionalSections: [
      'datasets.multi_control_paths',
      'sample.multi_ctrl_imgs',
      'model.low_vram',
      'model.layer_offloading',
      'model.qie.match_target_res',
      'model.model_kwargs.kv_cache',
    ],
  },
  {
    name: 'moss_image:base_edit',
    label: 'MOSS-Image Base [Edit Training]',
    group: 'experimental',
    modelNotes: mossImageEditNotes,
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['OpenMOSS-Team/MOSS-Image-Base', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.qtype': ['convrot8', 'qfloat8'],
      // Qwen3.5-9B text encoder + vision tower (references ride in the prompt)
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.qtype_te': ['convrot8', 'qfloat8'],
      'config.process[0].model.low_vram': [true, false],
      // prompt embeds depend on the control images, so the TE stays loaded
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.width': [1024, 1024],
      'config.process[0].sample.height': [1024, 1024],
      'config.process[0].sample.guidance_scale': [3, 4],
      'config.process[0].sample.sample_steps': [30, 25],
      'config.process[0].train.timestep_type': ['shift', 'sigmoid'],
      // edit: references as clean t=0 latents + in the prompt; kv_cache:
      // references attend only to themselves, so sampling computes their K/V
      // once (must be trained that way)
      'config.process[0].model.model_kwargs': [
        {
          edit: true,
          kv_cache: true,
          match_target_res: true,
          uncond_skip_layers: [22],
        },
        {},
      ],
      'config.process[0].network.network_kwargs.ignore_if_contains': [['layers.22.'], []],
    },
    disableSections: ['network.conv', 'train.unload_text_encoder'],
    additionalSections: [
      'datasets.multi_control_paths',
      'sample.multi_ctrl_imgs',
      'model.low_vram',
      'model.layer_offloading',
      'model.qie.match_target_res',
      'model.model_kwargs.kv_cache',
    ],
  },
  {
    name: 'ming_image',
    label: 'Ming Image Design (Comfy / Training Adapter)',
    group: 'image',
    defaults: {
      'config.process[0].model.name_or_path': ['Comfy-Org/Ming-Image', ''],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.qtype': ['convrot8', 'qfloat8'],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.qtype_te': ['convrot8', 'qfloat8'],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].model.assistant_lora_path': [
        'ostris/ming_image_training_adapter/ming_image_01_design_training_adapter_v1.safetensors',
        undefined,
      ],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['shift', 'sigmoid'],
      'config.process[0].train.cache_text_embeddings': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.guidance_scale': [1, 4],
      'config.process[0].sample.sample_steps': [12, 25],
      'config.process[0].sample.format': ['png', 'jpg'],
      'config.process[0].model.model_kwargs': [{ rgba: false }, {}],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram', 'model.layer_offloading', 'model.assistant_lora_path', 'sample.ctrl_img'],
    customModelSelectOptions: [
      {
        label: 'Output channels',
        options: [
          { value: 'rgb', label: 'RGB' },
          { value: 'rgba', label: 'RGBA / transparency' },
        ],
        getValue: (config: JobConfig) => (config.config.process[0].model.model_kwargs?.rgba ? 'rgba' : 'rgb'),
        onChange: (value: string, config: JobConfig, setJobConfig: (value: unknown, key: string) => void) => {
          setJobConfig(
            { ...config.config.process[0].model.model_kwargs, rgba: value === 'rgba' },
            'config.process[0].model.model_kwargs',
          );
          if (value === 'rgba') setJobConfig('png', 'config.process[0].sample.format');
        },
      },
    ],
    modelNotes: {
      summary: 'Comfy checkpoint support with a training adapter',
      paragraphs: [
        'Loads Comfy-Org/Ming-Image, the vendor checkpoint, or explicit local checkpoints. The training adapter is active during training and disabled for samples. Supports quantized text encoding and a dynamic resolution-dependent schedule.',
        'Supports text-to-image and one reference image. Enable RGBA to preserve transparency and use PNG samples. For transparent output, use a transparency trigger such as RGBA, 4-channel, transparent background and sample at 2048 by 2048.',
        'Existing native Ming Design and Design-Layer presets remain separate; use Design-Layer for layered datasets.',
      ],
    },
  },
  {
    name: 'minimax_h3_vsa_v2',
    label: 'FastH3 8-Step V2',
    group: 'video',
    isVideoModel: true,
    allowedNetworkTypes: ['lora'],
    defaults: {
      'config.process[0].model.name_or_path': ['FastVideo/FastVideo-FastH3-Comfy', ''],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.qtype': ['convrot8', 'qfloat8'],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.qtype_te': ['nvfp4', 'qfloat8'],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].model.layer_offloading': [false, false],
      'config.process[0].model.base_lora_path': [undefined, undefined],
      'config.process[0].model.inference_lora_path': [undefined, undefined],
      'config.process[0].model.assistant_lora_path': [
        'ostris/minimax_h3_training_adapter/fastvideo_fasth3_8step_v2_training_adapter_v1.safetensors',
        undefined,
      ],
      'config.process[0].train.train_text_encoder': [false, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].train.cache_text_embeddings': [true, false],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['shift', 'sigmoid'],
      'config.process[0].train.do_guidance_loss': [false, undefined],
      'config.process[0].train.guidance_loss_target': [undefined, undefined],
      'config.process[0].train.audio_loss_multiplier': [1, undefined],
      'config.process[0].network.type': ['lora', 'lora'],
      'config.process[0].network.linear': [16, 32],
      'config.process[0].network.linear_alpha': [16, 32],
      'config.process[0].network.network_kwargs.ignore_if_contains': [['adaln_proj'], []],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.guidance_scale': [1, 4],
      'config.process[0].sample.sample_steps': [8, 25],
      'config.process[0].sample.num_frames': [107, 1],
      'config.process[0].sample.fps': [24, 1],
      'config.process[0].sample.width': [768, 1024],
      'config.process[0].sample.height': [768, 1024],
      'config.process[0].datasets[x].do_i2v': [false, undefined],
      'config.process[0].datasets[x].do_audio': [true, undefined],
      'config.process[0].datasets[x].cache_latents_to_disk': [true, false],
      'config.process[0].datasets[x].fps': [24, undefined],
      'config.process[0].datasets[x].num_frames': [39, undefined],
      'config.process[0].datasets[x].auto_frame_count': [true, undefined],
    },
    disableSections: [
      'network.conv',
      'model.quantize',
      'model.quantize_te',
      'train.train_text_encoder',
      'train.unload_text_encoder',
    ],
    additionalSections: [
      'datasets.num_frames',
      'model.low_vram',
      'datasets.do_audio',
      'datasets.audio_normalize',
      'datasets.audio_preserve_pitch',
      'train.audio_loss_multiplier',
      'datasets.auto_frame_count',
      'model.assistant_lora_path',
    ],
    customModelSelectOptions: [
      {
        label: 'Distillation handling',
        options: [
          { value: 'ta', label: 'Training adapter (default)' },
          { value: 'none', label: 'None' },
        ],
        getValue: (config: JobConfig) => (config.config.process[0].model.assistant_lora_path?.trim() ? 'ta' : 'none'),
        onChange: (value: string, config: JobConfig, setJobConfig: (value: unknown, key: string) => void) => {
          setJobConfig(
            value === 'ta'
              ? 'ostris/minimax_h3_training_adapter/fastvideo_fasth3_8step_v2_training_adapter_v1.safetensors'
              : undefined,
            'config.process[0].model.assistant_lora_path',
          );
        },
      },
    ],
    modelNotes: {
      summary: 'Eight-step MiniMax H3 video and audio generation',
      paragraphs: [
        'FastH3 V2 uses 80% sparse attention and a video flow shift of 10. Sample with eight steps and guidance 1. Text-to-video and audio only; reference conditioning is unsupported.',
        'Missing files download into the configured Models folder. Base MiniMax text encoder and VAE files can be reused. Existing minimax_h3_vsa configurations retain the original four-step model.',
      ],
    },
  },
  ...([false, true] as const).map(
    (layered): ModelArch => ({
      name: layered ? 'ming_image_design_layer' : 'ming_image_design',
      label: layered ? 'Ming Image Design-Layer (experimental)' : 'Ming Image Design (experimental)',
      group: 'experimental',
      allowedNetworkTypes: ['lora'],
      defaults: {
        'config.process[0].model.name_or_path': [
          layered ? 'inclusionAI/Ming-Image-0.1-Design-Layer' : 'inclusionAI/Ming-Image-0.1-Design',
          defaultNameOrPath,
        ],
        'config.process[0].model.quantize': [true, false],
        'config.process[0].model.qtype': ['ming_fp8', 'qfloat8'],
        'config.process[0].model.quantize_te': [false, false],
        'config.process[0].model.low_vram': [true, false],
        'config.process[0].model.layer_offloading': [true, false],
        'config.process[0].model.layer_offloading_backend': ['block', 'block'],
        'config.process[0].model.layer_offloading_transformer_percent': [1, 0],
        'config.process[0].model.layer_offloading_text_encoder_percent': [1, 0],
        'config.process[0].train.dtype': ['bf16', 'bf16'],
        'config.process[0].train.train_text_encoder': [false, false],
        'config.process[0].train.train_unet': [true, true],
        'config.process[0].train.cache_text_embeddings': [true, false],
        'config.process[0].train.unload_text_encoder': [true, false],
        'config.process[0].train.gradient_checkpointing': [true, true],
        'config.process[0].train.batch_size': [1, 1],
        'config.process[0].train.standardize_images': [false, false],
        'config.process[0].train.img_multiplier': [1, 1],
        'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
        'config.process[0].train.timestep_type': ['linear', 'sigmoid'],
        'config.process[0].network.type': ['lora', 'lora'],
        'config.process[0].network.transformer_only': [true, false],
        'config.process[0].network.linear': [16, 32],
        'config.process[0].network.linear_alpha': [16, 32],
        'config.process[0].network.conv': [undefined, 16],
        'config.process[0].network.conv_alpha': [undefined, 16],
        'config.process[0].sample.format': ['png', 'jpg'],
        'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
        'config.process[0].sample.sample_steps': [12, 25],
        'config.process[0].sample.guidance_scale': [layered ? 2 : 1, 4],
        'config.process[0].sample.width': [layered ? 512 : 1024, 1024],
        'config.process[0].sample.height': [layered ? 512 : 1024, 1024],
        'config.process[0].sample.num_layers': [layered ? 2 : undefined, undefined],
        'config.process[0].sample.neg': ['', ''],
        'config.process[0].datasets[x].type': [layered ? 'layered_image' : 'image', 'image'],
        'config.process[0].datasets[x].standardize_images': [false, false],
        'config.process[0].datasets[x].do_i2v': [false, false],
        'config.process[0].datasets[x].resolution': [[layered ? 512 : 1024], [512, 768, 1024]],
        'config.process[0].datasets[x].cache_text_embeddings': [true, false],
        'config.process[0].datasets[x].cache_latents_to_disk': [true, true],
        'config.process[0].datasets[x].caption_dropout_rate': [0, 0.05],
        'config.process[0].datasets[x].token_dropout_rate': [0, 0],
        'config.process[0].datasets[x].random_triggers': [[], []],
        'config.process[0].datasets[x].shuffle_tokens': [false, false],
        'config.process[0].datasets[x].random_crop': [false, false],
        'config.process[0].datasets[x].random_scale': [false, false],
        'config.process[0].datasets[x].flip_x': [false, false],
        'config.process[0].datasets[x].flip_y': [false, false],
      },
      disableSections: [
        'network.conv',
        'train.train_text_encoder',
        'model.quantize_te',
        'train.diff_output_preservation',
        'train.blank_prompt_preservation',
        'slider',
      ],
      additionalSections: ['model.low_vram', 'model.layer_offloading', 'sample.ctrl_img'],
      modelNotes: {
        summary: 'Experimental native RGBA LoRA training',
        paragraphs: [
          layered
            ? 'Import PSD/ORA documents or use prepared layered manifests. Each example includes a composite and ordered RGBA targets. Samples require one reference image and a layer count.'
            : 'Train on RGB or RGBA images with captions. Alpha is preserved in training and PNG samples.',
          'The 16 GB starting profile uses CPU-staged frozen conditioning, cached embeddings, FP8 transformer weights and block offloading. High system RAM is required. Resolution and layer counts beyond measured validation may need more VRAM. Nonempty negative prompts are unsupported.',
        ],
        link: { href: 'https://github.com/vllm-project/vllm-omni/pull/8021', label: 'Pinned inference reference' },
      },
    }),
  ),
  {
    name: 'yue2',
    label: 'YuE2',
    group: 'audio',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': [
        'Comfy-Org/YuE2/checkpoints/yue2_3b_int8_convrot.safetensors',
        defaultNameOrPath,
      ],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [false, false],
      'config.process[0].model.low_vram': [false, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['sigmoid', 'sigmoid'],
      // the int8 repack ships convrot8 layers; requesting convrot8 keeps them as-is (no requantization)
      'config.process[0].model.qtype': ['convrot8', 'qfloat8'],
      'config.process[0].sample': [defaultYue2SampleConfig, defaultSampleConfig],
      'config.process[0].datasets[x].cache_latents_to_disk': [true, true],
      // audio has no resolution; every bucket would duplicate the whole dataset
      'config.process[0].datasets[x].resolution': [[512], [512, 768, 1024]],
      // blank captions break lyric following; the AR must always see the prefix
      'config.process[0].datasets[x].caption_dropout_rate': [0, 0.05],
      'config.process[0].model.model_kwargs': [
        {
          cot: 'full',
          abc_dropout: 0.5,
          sample_ar_repetition_penalty: 1.2,
          ar_kl_weight: 0.2,
        },
        {},
      ],
    },
    hasMultiLinePrompts: true,
    disableSections: ['network.conv', 'model.quantize_te'],
    additionalSections: ['model.low_vram', 'sample.duration'],
    modelNotes: {
      summary: 'Experimental: YuE2 audio training',
      paragraphs: [
        'Trains AR composition and NAR audio rendering together. Use a large, varied dataset: small collections quickly overfit the AR expert. Keep caption dropout at zero and latent caching enabled.',
        'Uses the community real-audio tokenizer. Training captions contain style tags, then [Lyrics] and the lyrics. Vocal separation training is unavailable.',
      ],
    },
  },
  {
    name: 'qwen25_omni',
    label: 'Qwen2.5-Omni',
    group: 'llm',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': [
        'ai-toolkit/Qwen2.5-Omni-7B/qwen2_5_omni_7b_convrot8.safetensors',
        defaultNameOrPath,
      ],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [false, false],
      'config.process[0].model.low_vram': [false, false],
      // the single-file thinker ships convrot8 layers; requesting convrot8 keeps them as-is
      'config.process[0].model.qtype': ['convrot8', 'qfloat8'],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.batch_size': [1, 1],
      'config.process[0].sample': [defaultQwen25OmniSampleConfig, defaultSampleConfig],
      // media is encoded on the GPU per step; the cache is optional and large (~54 MB per 300 s of audio)
      'config.process[0].datasets[x].cache_latents_to_disk': [false, true],
      'config.process[0].datasets[x].resolution': [[512], [512, 768, 1024]],
      // the caption is the training target; a blank one trains nothing
      'config.process[0].datasets[x].caption_dropout_rate': [0, 0.05],
      'config.process[0].model.model_kwargs': [{ instruction: 'Describe this in detail.' }, {}],
    },
    disableSections: [
      'network.conv',
      'trigger_word',
      'train.diff_output_preservation',
      'train.blank_prompt_preservation',
      'train.unload_text_encoder',
      'slider',
    ],
    additionalSections: ['model.model_kwargs.instruction', 'sample.ctrl_img', 'datasets.num_frames'],
    modelNotes: {
      summary: 'Qwen2.5-Omni media-to-text training',
      paragraphs: [
        'Train the text stack from audio, image, or video files paired with text captions. Batch size must be 1. Video uses frames without its audio track.',
        'Use the same instruction when training and captioning. Sampling accepts a media file and writes generated text.',
      ],
    },
  },
  {
    name: 'anima',
    label: 'Anima',
    group: 'image',
    defaults: {
      'config.process[0].model.name_or_path': ['circlestone-labs/Anima-Base-v1.0-Diffusers', defaultNameOrPath],
      'config.process[0].model.quantize': [false, false],
      'config.process[0].model.quantize_te': [false, false],
      'config.process[0].model.qtype': ['', 'qfloat8'],
      'config.process[0].model.qtype_te': ['', 'qfloat8'],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].sample.neg': [
        'worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia, signature, artist name',
        '',
      ],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram', 'model.layer_offloading'],
  },
  {
    name: 'flux',
    label: 'FLUX.1',
    group: 'image',
    gateUrl: 'https://huggingface.co/black-forest-labs/FLUX.1-dev',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['black-forest-labs/FLUX.1-dev', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].train.bypass_guidance_embedding': [false, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
    },
    disableSections: ['network.conv'],
  },
  {
    name: 'flux_kontext',
    label: 'FLUX.1-Kontext-dev',
    group: 'instruction',
    gateUrl: 'https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['black-forest-labs/FLUX.1-Kontext-dev', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].train.bypass_guidance_embedding': [false, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
    },
    disableSections: ['network.conv'],
    additionalSections: ['datasets.control_path', 'sample.ctrl_img', 'model.layer_offloading'],
  },
  {
    name: 'flex1',
    label: 'Flex.1',
    group: 'image',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['ostris/Flex.1-alpha', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].train.bypass_guidance_embedding': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
    },
    disableSections: ['network.conv'],
  },
  {
    name: 'flex2',
    label: 'Flex.2',
    group: 'image',
    controls: ['depth', 'line', 'pose', 'inpaint'],
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['ostris/Flex.2-preview', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.model_kwargs': [
        {
          invert_inpaint_mask_chance: 0.2,
          inpaint_dropout: 0.5,
          control_dropout: 0.5,
          inpaint_random_chance: 0.2,
          do_random_inpainting: true,
          random_blur_mask: true,
          random_dialate_mask: true,
        },
        {},
      ],
      'config.process[0].train.bypass_guidance_embedding': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
    },
    disableSections: ['network.conv'],
  },
  {
    name: 'chroma',
    label: 'Chroma',
    group: 'image',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['lodestones/Chroma1-Base', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
    },
    disableSections: ['network.conv'],
  },
  {
    name: 'zeta_chroma',
    label: 'Zeta Chroma',
    group: 'experimental',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': [
        'lodestones/Zeta-Chroma/zeta-chroma-base-x0-pixel-dino-distance.safetensors',
        defaultNameOrPath,
      ],
      'config.process[0].model.extras_name_or_path': ['Tongyi-MAI/Z-Image-Turbo', undefined],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
    },
    disableSections: ['network.conv'],
  },
  {
    name: 'wan21:1b',
    label: 'Wan 2.1 (1.3B)',
    group: 'video',
    isVideoModel: true,
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['Wan-AI/Wan2.1-T2V-1.3B-Diffusers', defaultNameOrPath],
      'config.process[0].model.quantize': [false, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.num_frames': [41, 1],
      'config.process[0].sample.fps': [16, 1],
    },
    disableSections: ['network.conv'],
    additionalSections: ['datasets.num_frames', 'model.low_vram'],
  },
  {
    name: 'wan21_i2v:14b480p',
    label: 'Wan 2.1 I2V (14B-480P)',
    group: 'video',
    isVideoModel: true,
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['Wan-AI/Wan2.1-I2V-14B-480P-Diffusers', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.num_frames': [41, 1],
      'config.process[0].sample.fps': [16, 1],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
    },
    disableSections: ['network.conv'],
    additionalSections: ['sample.ctrl_img', 'datasets.num_frames', 'model.low_vram'],
  },
  {
    name: 'wan21_i2v:14b',
    label: 'Wan 2.1 I2V (14B-720P)',
    group: 'video',
    isVideoModel: true,
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['Wan-AI/Wan2.1-I2V-14B-720P-Diffusers', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.num_frames': [41, 1],
      'config.process[0].sample.fps': [16, 1],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
    },
    disableSections: ['network.conv'],
    additionalSections: ['sample.ctrl_img', 'datasets.num_frames', 'model.low_vram'],
  },
  {
    name: 'wan21:14b',
    label: 'Wan 2.1 (14B)',
    group: 'video',
    isVideoModel: true,
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['Wan-AI/Wan2.1-T2V-14B-Diffusers', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.num_frames': [41, 1],
      'config.process[0].sample.fps': [16, 1],
    },
    disableSections: ['network.conv'],
    additionalSections: ['datasets.num_frames', 'model.low_vram'],
  },
  {
    name: 'wan22_14b:t2v',
    label: 'Wan 2.2 (14B)',
    group: 'video',
    isVideoModel: true,
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['ai-toolkit/Wan2.2-T2V-A14B-Diffusers-bf16', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.num_frames': [41, 1],
      'config.process[0].sample.fps': [16, 1],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.timestep_type': ['linear', 'sigmoid'],
      'config.process[0].model.model_kwargs': [
        {
          train_high_noise: true,
          train_low_noise: true,
        },
        {},
      ],
    },
    disableSections: ['network.conv'],
    additionalSections: ['datasets.num_frames', 'model.low_vram', 'model.multistage', 'model.layer_offloading'],
    accuracyRecoveryAdapters: {
      // '3 bit with ARA': 'uint3|ostris/accuracy_recovery_adapters/wan22_14b_t2i_torchao_uint3.safetensors',
      '4 bit with ARA': 'uint4|ostris/accuracy_recovery_adapters/wan22_14b_t2i_torchao_uint4.safetensors',
    },
  },
  {
    name: 'wan22_14b_i2v',
    label: 'Wan 2.2 I2V (14B)',
    group: 'video',
    isVideoModel: true,
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['ai-toolkit/Wan2.2-I2V-A14B-Diffusers-bf16', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.num_frames': [41, 1],
      'config.process[0].sample.fps': [16, 1],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.timestep_type': ['linear', 'sigmoid'],
      'config.process[0].model.model_kwargs': [
        {
          train_high_noise: true,
          train_low_noise: true,
        },
        {},
      ],
    },
    disableSections: ['network.conv'],
    additionalSections: [
      'sample.ctrl_img',
      'datasets.num_frames',
      'model.low_vram',
      'model.multistage',
      'model.layer_offloading',
    ],
    accuracyRecoveryAdapters: {
      '4 bit with ARA': 'uint4|ostris/accuracy_recovery_adapters/wan22_14b_i2v_torchao_uint4.safetensors',
    },
  },
  {
    name: 'wan22_5b',
    label: 'Wan 2.2 TI2V (5B)',
    group: 'video',
    isVideoModel: true,
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['Wan-AI/Wan2.2-TI2V-5B-Diffusers', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.num_frames': [121, 1],
      'config.process[0].sample.fps': [24, 1],
      'config.process[0].sample.width': [768, 1024],
      'config.process[0].sample.height': [768, 1024],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].datasets[x].do_i2v': [true, undefined],
    },
    disableSections: ['network.conv'],
    additionalSections: ['sample.ctrl_img', 'datasets.num_frames', 'model.low_vram', 'datasets.do_i2v'],
  },
  {
    name: 'lumina2',
    label: 'Lumina2',
    group: 'image',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['Alpha-VLLM/Lumina-Image-2.0', defaultNameOrPath],
      'config.process[0].model.quantize': [false, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
    },
    disableSections: ['network.conv'],
  },
  {
    name: 'glm_image',
    label: 'GLM-Image',
    group: 'image',
    defaults: {
      'config.process[0].model.name_or_path': ['zai-org/GLM-Image', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
      'config.process[0].sample.width': [1024, 1024],
      'config.process[0].sample.height': [1024, 1024],
      'config.process[0].sample.guidance_scale': [1.5, 4],
      'config.process[0].sample.sample_steps': [50, 30],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram', 'model.layer_offloading'],
  },
  {
    name: 'boogu_image',
    label: 'Boogu-Image Base',
    group: 'image',
    defaults: {
      'config.process[0].model.name_or_path': ['Boogu/Boogu-Image-0.1-Base', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
      'config.process[0].model.qtype_te': ['qfloat8', 'qfloat8'],
      'config.process[0].network.type': ['lora', 'lora'],
      'config.process[0].network.linear': [32, defaultLinearRank],
      'config.process[0].network.linear_alpha': [32, defaultLinearRank],
      'config.process[0].network.transformer_only': [true, true],
      'config.process[0].train.cache_text_embeddings': [true, false],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].datasets[x].cache_latents_to_disk': [true, false],
      'config.process[0].datasets[x].resolution': [[1024], [512, 768, 1024]],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.width': [1024, 1024],
      'config.process[0].sample.height': [1024, 1024],
      'config.process[0].sample.guidance_scale': [4, 4],
      'config.process[0].sample.sample_steps': [50, 30],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram', 'model.layer_offloading'],
  },
  {
    name: 'boogu_image_edit',
    label: 'Boogu-Image Edit',
    group: 'instruction',
    defaults: {
      'config.process[0].model.name_or_path': ['Boogu/Boogu-Image-0.1-Edit', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
      'config.process[0].model.qtype_te': ['qfloat8', 'qfloat8'],
      'config.process[0].network.type': ['lora', 'lora'],
      'config.process[0].network.linear': [32, defaultLinearRank],
      'config.process[0].network.linear_alpha': [32, defaultLinearRank],
      'config.process[0].network.transformer_only': [true, true],
      'config.process[0].train.cache_text_embeddings': [true, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].datasets[x].cache_latents_to_disk': [true, false],
      'config.process[0].datasets[x].resolution': [[1024], [512, 768, 1024]],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.width': [1024, 1024],
      'config.process[0].sample.height': [1024, 1024],
      'config.process[0].sample.guidance_scale': [5, 4],
      'config.process[0].sample.sample_steps': [50, 30],
    },
    disableSections: ['network.conv', 'train.unload_text_encoder'],
    additionalSections: [
      'datasets.control_path',
      'datasets.multi_control_paths',
      'sample.ctrl_img',
      'sample.multi_ctrl_imgs',
      'model.low_vram',
      'model.layer_offloading',
    ],
  },
  {
    name: 'boogu_image_turbo',
    label: 'Boogu-Image Turbo (experimental)',
    group: 'experimental',
    defaults: {
      'config.process[0].model.name_or_path': ['Boogu/Boogu-Image-0.1-Turbo', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
      'config.process[0].model.qtype_te': ['qfloat8', 'qfloat8'],
      'config.process[0].network.type': ['lora', 'lora'],
      'config.process[0].network.linear': [16, defaultLinearRank],
      'config.process[0].network.linear_alpha': [16, defaultLinearRank],
      'config.process[0].network.transformer_only': [true, true],
      'config.process[0].train.cache_text_embeddings': [true, false],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].train.lr': [0.00002, 0.0001],
      'config.process[0].datasets[x].cache_latents_to_disk': [true, false],
      'config.process[0].datasets[x].resolution': [[1024], [512, 768, 1024]],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.width': [1024, 1024],
      'config.process[0].sample.height': [1024, 1024],
      'config.process[0].sample.guidance_scale': [0, 4],
      'config.process[0].sample.sample_steps': [4, 30],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram', 'model.layer_offloading'],
  },
  {
    name: 'i1',
    label: 'i1-3B',
    group: 'image',
    defaults: {
      'config.process[0].model.name_or_path': ['zlab-princeton/i1-3B', defaultNameOrPath],
      'config.process[0].model.dtype': ['bf16', 'bf16'],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
      'config.process[0].model.qtype_te': ['qfloat8', 'qfloat8'],
      'config.process[0].network.linear': [32, defaultLinearRank],
      'config.process[0].network.linear_alpha': [32, defaultLinearRank],
      'config.process[0].network.transformer_only': [true, true],
      'config.process[0].train.dtype': ['bf16', 'bf16'],
      'config.process[0].train.cache_text_embeddings': [true, false],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['i1_lognorm', 'sigmoid'],
      'config.process[0].datasets[x].cache_latents_to_disk': [true, false],
      'config.process[0].datasets[x].resolution': [[1024], [512, 768, 1024]],
      'config.process[0].datasets[x].square_crop': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.width': [1024, 1024],
      'config.process[0].sample.height': [1024, 1024],
      'config.process[0].sample.guidance_scale': [12, 4],
      'config.process[0].sample.guidance_rescale': [1.0, 0.0],
      'config.process[0].sample.sample_steps': [50, 30],
      'config.process[0].model.model_kwargs': [
        {
          checkpoint_filename: '1024_resolution_checkpoint_torch.pt',
          text_encoder_name_or_path: 'google/t5gemma-2b-2b-ul2-it',
          vae_name_or_path: 'black-forest-labs/FLUX.2-dev',
          inference_timestep_shift: 0.3,
          cfg_rescale: 1.0,
          rewrite_prompt: false,
          rewriter_model: 'Qwen/Qwen3-4B-Instruct-2507',
          rewrite_batch_size: 1,
        },
        {},
      ],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram', 'model.layer_offloading'],
  },
  {
    name: 'qwen_image',
    label: 'Qwen-Image',
    group: 'image',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['Qwen/Qwen-Image', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram', 'model.layer_offloading'],
    accuracyRecoveryAdapters: {
      '3 bit with ARA': 'uint3|ostris/accuracy_recovery_adapters/qwen_image_torchao_uint3.safetensors',
    },
  },
  {
    name: 'qwen_image:2512',
    label: 'Qwen-Image-2512',
    group: 'image',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['Qwen/Qwen-Image-2512', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram', 'model.layer_offloading'],
    // Training an ARA now, the other one will not work
    accuracyRecoveryAdapters: {
      '3 bit with ARA': 'uint3|ostris/accuracy_recovery_adapters/qwen_image_2512_torchao_uint3.safetensors',
      '4 bit with ARA': 'uint4|ostris/accuracy_recovery_adapters/qwen_image_2512_torchao_uint4.safetensors',
    },
  },
  {
    name: 'qwen_image_edit',
    label: 'Qwen-Image-Edit',
    group: 'instruction',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['Qwen/Qwen-Image-Edit', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
    },
    disableSections: ['network.conv'],
    additionalSections: ['datasets.control_path', 'sample.ctrl_img', 'model.low_vram', 'model.layer_offloading'],
    accuracyRecoveryAdapters: {
      '3 bit with ARA': 'uint3|ostris/accuracy_recovery_adapters/qwen_image_edit_torchao_uint3.safetensors',
    },
  },
  {
    name: 'qwen_image_edit_plus',
    label: 'Qwen-Image-Edit-2509',
    group: 'instruction',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['Qwen/Qwen-Image-Edit-2509', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
      'config.process[0].model.model_kwargs': [
        {
          match_target_res: false,
        },
        {},
      ],
    },
    disableSections: ['network.conv', 'train.unload_text_encoder'],
    additionalSections: [
      'datasets.multi_control_paths',
      'sample.multi_ctrl_imgs',
      'model.low_vram',
      'model.layer_offloading',
      'model.qie.match_target_res',
    ],
    accuracyRecoveryAdapters: {
      '3 bit with ARA': 'uint3|ostris/accuracy_recovery_adapters/qwen_image_edit_2509_torchao_uint3.safetensors',
    },
  },
  {
    name: 'qwen_image_edit_plus:2511',
    label: 'Qwen-Image-Edit-2511',
    group: 'instruction',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['Qwen/Qwen-Image-Edit-2511', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
      'config.process[0].model.model_kwargs': [
        {
          match_target_res: false,
        },
        {},
      ],
    },
    disableSections: ['network.conv', 'train.unload_text_encoder'],
    additionalSections: [
      'datasets.multi_control_paths',
      'sample.multi_ctrl_imgs',
      'model.low_vram',
      'model.layer_offloading',
      'model.qie.match_target_res',
    ],
    accuracyRecoveryAdapters: {
      '3 bit with ARA': 'uint3|ostris/accuracy_recovery_adapters/qwen_image_edit_2511_torchao_uint3.safetensors',
    },
  },
  ...([false, true] as const).map(
    (turbo): ModelArch => ({
      name: turbo ? 'qwen_image_2:turbo' : 'qwen_image_2',
      label: turbo ? 'Qwen-Image-2.1 Turbo (w/ Training Adapter)' : 'Qwen-Image-2.1',
      group: 'image',
      defaults: {
        'config.process[0].model.name_or_path': [
          turbo
            ? 'Comfy-Org/Qwen-Image-2.1/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors'
            : 'Qwen/Qwen-Image-2.1',
          defaultNameOrPath,
        ],
        'config.process[0].model.model_kwargs': [
          { use_comfy_weights: false, match_target_res: true, ...(turbo ? { turbo: true } : {}) },
          {},
        ],
        'config.process[0].model.quantize': [true, false],
        'config.process[0].model.quantize_te': [true, false],
        'config.process[0].model.low_vram': [true, false],
        'config.process[0].train.unload_text_encoder': [false, false],
        'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
        'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
        'config.process[0].train.timestep_type': ['shift', 'sigmoid'],
        'config.process[0].model.qtype': ['convrot8', 'qfloat8'],
        'config.process[0].model.qtype_te': ['convrot8', 'qfloat8'],
        'config.process[0].sample.guidance_scale': [1, 4],
        ...(turbo
          ? {
              'config.process[0].sample.sample_steps': [8, 25],
              'config.process[0].model.assistant_lora_path': [
                'ostris/qwen_image_2_turbo_training_adapter/qwen_image_2_turbo_training_adapter_v1.safetensors',
                undefined,
              ],
            }
          : {}),
      },
      disableSections: ['network.conv', 'train.unload_text_encoder'],
      additionalSections: [
        'datasets.multi_control_paths',
        'sample.multi_ctrl_imgs',
        'model.low_vram',
        'model.layer_offloading',
      ],
      customModelSelectOptions: [
        {
          label: 'Reference image resolution',
          options: [
            { value: 'match', label: 'Match target pixel area (default)' },
            { value: 'cap', label: 'Cap only; keep smaller references' },
          ],
          getValue: (config: JobConfig) =>
            config.config.process[0].model.model_kwargs?.match_target_res === false ? 'cap' : 'match',
          onChange: (value: string, config: JobConfig, setJobConfig: (value: unknown, key: string) => void) => {
            setJobConfig(
              { ...config.config.process[0].model.model_kwargs, match_target_res: value === 'match' },
              'config.process[0].model.model_kwargs',
            );
          },
        },
      ],
      modelNotes: {
        summary: turbo ? 'Qwen Image 2.1 Turbo: eight-step generation' : 'Qwen Image 2.1: text-to-image and editing',
        paragraphs: [
          ...(turbo
            ? [
                'Turbo uses its fixed eight-step schedule at guidance 1. The training adapter is active during training and disabled for previews; generation does not load it. The Turbo preset explicitly selects the ConvRot checkpoint.',
              ]
            : []),
          'One model supports both tasks. Add dataset control paths or sample reference images for editing; omit them for text-to-image. The base preset uses official Qwen weights; Turbo uses its explicit ConvRot checkpoint. Both presets use ConvRot int8 for the transformer and text encoder. Automatic Comfy substitution is disabled; set model_kwargs.use_comfy_weights to true to opt in. Existing saved configurations and explicit Comfy sources remain supported.',
          'Use guidance 1.0 and dimensions divisible by 32. Existing saved jobs keep their explicit guidance; set it to 1.0 to use this recommendation. Keep the text encoder loaded when using references. RGBA output, 2K quality presets, prefix caching, and optional official prompt expansion are available in the Qwen controls. Up to 10 ordered references are supported; training preserves source alpha.',
        ],
      },
    }),
  ),
  {
    name: 'hidream',
    label: 'HiDream',
    group: 'image',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['HiDream-ai/HiDream-I1-Full', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.lr': [0.0002, 0.0001],
      'config.process[0].train.timestep_type': ['shift', 'sigmoid'],
      'config.process[0].train.moe_aux_loss_alpha': [0.01, undefined],
      'config.process[0].network.network_kwargs.ignore_if_contains': [['ff_i.gate'], []],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram'],
    accuracyRecoveryAdapters: {
      '3 bit with ARA': 'uint3|ostris/accuracy_recovery_adapters/hidream_i1_full_torchao_uint3.safetensors',
    },
  },
  {
    name: 'hidream_e1',
    label: 'HiDream E1',
    group: 'instruction',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['HiDream-ai/HiDream-E1-1', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.lr': [0.0001, 0.0001],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].train.moe_aux_loss_alpha': [0.01, undefined],
      'config.process[0].network.network_kwargs.ignore_if_contains': [['ff_i.gate'], []],
    },
    disableSections: ['network.conv'],
    additionalSections: ['datasets.control_path', 'sample.ctrl_img', 'model.low_vram'],
  },
  {
    name: 'sdxl',
    label: 'SDXL',
    group: 'image',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['stabilityai/stable-diffusion-xl-base-1.0', defaultNameOrPath],
      'config.process[0].model.quantize': [false, false],
      'config.process[0].model.quantize_te': [false, false],
      'config.process[0].sample.sampler': ['ddpm', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['ddpm', 'flowmatch'],
      'config.process[0].sample.guidance_scale': [6, 4],
    },
    disableSections: ['model.quantize', 'train.timestep_type'],
  },
  {
    name: 'sd15',
    label: 'SD 1.5',
    group: 'image',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['stable-diffusion-v1-5/stable-diffusion-v1-5', defaultNameOrPath],
      'config.process[0].sample.sampler': ['ddpm', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['ddpm', 'flowmatch'],
      'config.process[0].sample.width': [512, 1024],
      'config.process[0].sample.height': [512, 1024],
      'config.process[0].sample.guidance_scale': [6, 4],
    },
    disableSections: ['model.quantize', 'train.timestep_type'],
  },
  {
    name: 'omnigen2',
    label: 'OmniGen2',
    group: 'image',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['OmniGen2/OmniGen2', defaultNameOrPath],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].model.quantize': [false, false],
      'config.process[0].model.quantize_te': [true, false],
    },
    disableSections: ['network.conv'],
    additionalSections: ['datasets.control_path', 'sample.ctrl_img'],
  },
  {
    name: 'flux2',
    label: 'FLUX.2',
    group: 'image',
    gateUrl: 'https://huggingface.co/black-forest-labs/FLUX.2-dev',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['black-forest-labs/FLUX.2-dev', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
      'config.process[0].model.model_kwargs': [
        {
          match_target_res: false,
        },
        {},
      ],
    },
    disableSections: ['network.conv'],
    additionalSections: [
      'datasets.multi_control_paths',
      'sample.multi_ctrl_imgs',
      'model.low_vram',
      'model.layer_offloading',
      'model.qie.match_target_res',
    ],
  },
  {
    name: 'zimage:turbo',
    label: 'Z-Image Turbo (w/ Training Adapter)',
    group: 'image',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['Tongyi-MAI/Z-Image-Turbo', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
      'config.process[0].model.assistant_lora_path': [
        'ostris/zimage_turbo_training_adapter/zimage_turbo_training_adapter_v2.safetensors',
        undefined,
      ],
      'config.process[0].network.type': ['lora', 'lora'],
      'config.process[0].network.linear': [32, 32],
      'config.process[0].network.linear_alpha': [32, 32],
      'config.process[0].network.conv': [undefined, 16],
      'config.process[0].network.conv_alpha': [undefined, 16],
      'config.process[0].network.network_kwargs.only_if_contains': [[], []],
      'config.process[0].sample.guidance_scale': [1, 4],
      'config.process[0].sample.sample_steps': [9, 25],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram', 'model.layer_offloading', 'model.assistant_lora_path'],
  },
  {
    name: 'zimage',
    label: 'Z-Image',
    group: 'image',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['Tongyi-MAI/Z-Image', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
      'config.process[0].sample.sample_steps': [30, 25],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram', 'model.layer_offloading'],
  },
  {
    name: 'zimage:juggernaut_z',
    label: 'Juggernaut Z',
    group: 'image',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': [
        'RunDiffusion/Juggernaut-Z-Image/Juggernaut_Z_V1_by_RunDiffusion.safetensors',
        defaultNameOrPath,
      ],
      'config.process[0].model.extras_name_or_path': ['Tongyi-MAI/Z-Image', undefined],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
      'config.process[0].sample.guidance_scale': [6, 4],
      'config.process[0].sample.sample_steps': [35, 25],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram', 'model.layer_offloading'],
  },
  {
    name: 'zimage:deturbo',
    label: 'Z-Image De-Turbo (De-Distilled)',
    group: 'image',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['ostris/Z-Image-De-Turbo', defaultNameOrPath],
      'config.process[0].model.extras_name_or_path': ['Tongyi-MAI/Z-Image-Turbo', undefined],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
      'config.process[0].sample.guidance_scale': [3, 4],
      'config.process[0].sample.sample_steps': [25, 25],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram', 'model.layer_offloading'],
  },
  {
    name: 'zimage_l2p',
    label: 'Z-Image L2P (pixel space)',
    group: 'image',
    defaults: {
      'config.process[0].model.name_or_path': ['zhen-nan/L2P/model-1k-merge.safetensors', defaultNameOrPath],
      'config.process[0].model.extras_name_or_path': ['Tongyi-MAI/Z-Image-Turbo', undefined],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].train.timestep_type': ['linear', 'sigmoid'],
      'config.process[0].network.conv': [undefined, 16],
      'config.process[0].network.conv_alpha': [undefined, 16],
      'config.process[0].network.network_kwargs.only_if_contains': [[], []],
      'config.process[0].network.network_kwargs.ignore_if_contains': [[], []],
      'config.process[0].model.low_vram': [true, false],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram', 'model.layer_offloading'],
  },
  {
    name: 'iris3b',
    label: 'Iris-3B (pixel space)',
    group: 'image',
    defaults: {
      'config.process[0].model.name_or_path': ['speridlabs/iris-3b', defaultNameOrPath],
      'config.process[0].model.model_kwargs': [{}, {}],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.qtype': ['convrot8', 'qfloat8'],
      'config.process[0].model.qtype_te': ['convrot8', 'qfloat8'],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.timestep_type': ['shift', 'sigmoid'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.guidance_scale': [3, 4],
      'config.process[0].sample.sample_steps': [30, 25],
      'config.process[0].network.conv': [undefined, 16],
      'config.process[0].network.conv_alpha': [undefined, 16],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram', 'model.layer_offloading'],
    modelNotes: {
      summary: 'Iris-3B: pixel-space text-to-image',
      paragraphs: [
        'Uses a frozen Qwen3-VL text encoder and no VAE. Use dimensions divisible by 16, shifted training timesteps, and guidance 3 with 30 preview steps. Depth and upscaler conditioning are not supported.',
      ],
    },
  },
  {
    name: 'prx_pixel',
    label: 'PRXPixel (pixel space)',
    group: 'image',
    defaults: {
      'config.process[0].model.name_or_path': ['Photoroom/prxpixel-t2i', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.bypass_guidance_embedding': [false, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['linear', 'sigmoid'],
      'config.process[0].network.conv': [undefined, 16],
      'config.process[0].network.conv_alpha': [undefined, 16],
      'config.process[0].sample.width': [1024, 1024],
      'config.process[0].sample.height': [1024, 1024],
      'config.process[0].sample.sample_steps': [28, 20],
      'config.process[0].sample.guidance_scale': [5, 7],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram', 'model.layer_offloading'],
  },
  {
    name: 'minimax_h3',
    label: 'MiniMax-H3',
    group: 'experimental',
    isVideoModel: true,
    defaults: {
      'config.process[0].model.name_or_path': ['Comfy-Org/MiniMax-H3', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.qtype': ['convrot8', 'qfloat8'],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.qtype_te': ['nvfp4', 'qfloat8'],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].model.layer_offloading': [false, false],
      'config.process[0].model.base_lora_path': [undefined, undefined],
      'config.process[0].model.inference_lora_path': [undefined, undefined],
      'config.process[0].model.model_kwargs.partition': ['fl2va_pruned', undefined],
      'config.process[0].model.model_kwargs.max_text_length': [512, undefined],
      'config.process[0].network.type': ['lora', 'lora'],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.train_text_encoder': [false, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].train.cache_text_embeddings': [true, false],
      'config.process[0].train.do_guidance_loss': [false, undefined],
      'config.process[0].train.guidance_loss_target': [undefined, undefined],
      'config.process[0].network.linear': [16, defaultLinearRank],
      'config.process[0].network.linear_alpha': [16, defaultLinearRank],
      'config.process[0].network.network_kwargs.ignore_if_contains': [['adaln_proj'], []],
      'config.process[0].sample.num_frames': [107, 1],
      'config.process[0].sample.fps': [24, 1],
      'config.process[0].sample.width': [768, 1024],
      'config.process[0].sample.height': [768, 1024],
      'config.process[0].sample.guidance_scale': [1, 4],
      'config.process[0].sample.sample_steps': [28, 25],
      'config.process[0].train.audio_loss_multiplier': [1.0, undefined],
      'config.process[0].train.timestep_type': ['shift', 'sigmoid'],
      'config.process[0].datasets[x].do_i2v': [false, undefined],
      'config.process[0].datasets[x].do_audio': [true, undefined],
      'config.process[0].datasets[x].cache_latents_to_disk': [true, false],
      'config.process[0].datasets[x].fps': [24, undefined],
      'config.process[0].datasets[x].num_frames': [39, undefined],
      'config.process[0].datasets[x].auto_frame_count': [true, undefined],
      'config.process[0].datasets[x].include_images_in_video_dataset': [true, false],
      'config.process[0].model.assistant_lora_path': [
        'ostris/minimax_h3_training_adapter/minimax_h3_training_adapter_v3.safetensors',
        undefined,
      ],
    },
    disableSections: [
      'network.conv',
      'model.quantize',
      'model.quantize_te',
      'train.train_text_encoder',
      'train.unload_text_encoder',
    ],
    additionalSections: [
      'sample.ctrl_img',
      'datasets.num_frames',
      'model.low_vram',
      'datasets.do_audio',
      'datasets.audio_normalize',
      'datasets.audio_preserve_pitch',
      'datasets.do_i2v',
      'train.audio_loss_multiplier',
      'datasets.auto_frame_count',
      'datasets.include_images_in_video_dataset',
      'model.assistant_lora_path',
    ],
    modelNotes: {
      summary:
        'Production MiniMax H3 support. First load downloads about 43 GB of shared weights into the configured Models folder.',
      link: { href: '/settings', label: 'Open Models folder settings' },
      codeBlock: `<MODELS_PATH>/
â”œâ”€â”€ diffusion_models/
â”‚   â””â”€â”€ minimax_h3_fl2va_pruned_int8_convrot.safetensors
â”œâ”€â”€ text_encoders/
â”‚   â””â”€â”€ qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
â””â”€â”€ vae/
    â”œâ”€â”€ minimax_h3_video_vae_fp16.safetensors
    â””â”€â”€ minimax_h3_audio_vae_fp32.safetensors`,
      paragraphs: [
        'The supported checkpoints are pre-quantized: ConvRot int8 for the DiT and NVFP4 for the text encoder. Those quantization fields are fixed for the experimental preset.',
        'The preset supports text-to-video, first-frame image-to-video, single-image training, and joint audio. Keep guidance at 1 and use 24 fps; video frame counts snap to the 17n+5 grid.',
        'Layer offloading, dense attention fallback, pruned and non-pruned checkpoints, and matching pre-quantized ConvRot/NVFP4 weights are supported.',
        'Use the separate MiniMax-H3 Ref2VA preset for reference-image and reference-video conditioning.',
      ],
    },
    customModelSelectOptions: [
      {
        label: 'Distillation handling',
        options: [
          { value: 'cg', label: 'Contrastive guidance' },
          { value: 'ta', label: 'Training adapter (default)' },
          { value: 'both', label: 'Both' },
          { value: 'none', label: 'Neither' },
        ],
        getValue: (config: JobConfig) => {
          const process = config.config.process[0];
          const adapter = !!process.model.assistant_lora_path?.trim();
          const guidance = !!process.train.do_guidance_loss;
          return adapter && guidance ? 'both' : adapter ? 'ta' : guidance ? 'cg' : 'none';
        },
        onChange: (value: string, config: JobConfig, setJobConfig: (value: unknown, key: string) => void) => {
          const adapter = 'ostris/minimax_h3_training_adapter/minimax_h3_training_adapter_v3.safetensors';
          const guidance = value === 'cg' || value === 'both';
          setJobConfig(guidance || undefined, 'config.process[0].train.do_guidance_loss');
          setJobConfig(
            guidance ? config.config.process[0].train.guidance_loss_target || 3.5 : undefined,
            'config.process[0].train.guidance_loss_target',
          );
          setJobConfig(
            value === 'ta' || value === 'both' ? adapter : undefined,
            'config.process[0].model.assistant_lora_path',
          );
        },
        doc: {
          title: 'MiniMax H3 distillation handling',
          description:
            'Choose contrastive guidance, the v3 training adapter, both, or neither. Saved explicit values remain authoritative.',
        },
      },
    ],
    allowedNetworkTypes: ['lora'],
  },
  {
    name: 'minimax_h3_ref2va',
    label: 'MiniMax-H3 Ref2VA',
    group: 'video',
    isVideoModel: true,
    defaults: {
      'config.process[0].model.name_or_path': ['Comfy-Org/MiniMax-H3', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.qtype': ['convrot8', 'qfloat8'],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.qtype_te': ['nvfp4', 'qfloat8'],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.cache_text_embeddings': [true, false],
      'config.process[0].train.do_guidance_loss': [false, undefined],
      'config.process[0].train.guidance_loss_target': [undefined, undefined],
      'config.process[0].model.assistant_lora_path': [
        'ostris/minimax_h3_training_adapter/minimax_h3_ref2va_training_adapter_v2.safetensors',
        undefined,
      ],
      'config.process[0].network.linear': [16, defaultLinearRank],
      'config.process[0].network.linear_alpha': [16, defaultLinearRank],
      'config.process[0].network.network_kwargs.ignore_if_contains': [['adaln_proj'], []],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.num_frames': [107, 1],
      'config.process[0].sample.fps': [24, 1],
      'config.process[0].sample.width': [768, 1024],
      'config.process[0].sample.height': [768, 1024],
      'config.process[0].sample.guidance_scale': [1, 4],
      'config.process[0].sample.sample_steps': [28, 25],
      'config.process[0].train.audio_loss_multiplier': [1.0, undefined],
      'config.process[0].train.timestep_type': ['shift', 'sigmoid'],
      'config.process[0].datasets[x].do_audio': [true, undefined],
      'config.process[0].datasets[x].cache_latents_to_disk': [true, false],
      'config.process[0].datasets[x].fps': [24, undefined],
      'config.process[0].datasets[x].num_frames': [39, undefined],
      'config.process[0].datasets[x].auto_frame_count': [true, undefined],
    },
    disableSections: ['network.conv'],
    additionalSections: [
      'sample.multi_ctrl_imgs',
      'datasets.multi_control_paths',
      'datasets.num_frames',
      'model.layer_offloading',
      'model.low_vram',
      'datasets.do_audio',
      'datasets.audio_normalize',
      'datasets.audio_preserve_pitch',
      'train.audio_loss_multiplier',
      'datasets.auto_frame_count',
      'model.assistant_lora_path',
    ],
    customModelSelectOptions: [
      {
        label: 'Distillation handling',
        options: [
          { value: 'cg', label: 'Contrastive guidance' },
          { value: 'ta', label: 'Training adapter (default)' },
          { value: 'both', label: 'Both' },
          { value: 'dopsd', label: 'D-OPSD self-distillation' },
          { value: 'none', label: 'Neither' },
        ],
        getValue: (config: JobConfig) => {
          const process = config.config.process[0];
          if (process.model.model_kwargs?.dopsd) return 'dopsd';
          const adapter = !!process.model.assistant_lora_path?.trim();
          const guidance = !!process.train.do_guidance_loss;
          return adapter && guidance ? 'both' : adapter ? 'ta' : guidance ? 'cg' : 'none';
        },
        onChange: (value: string, config: JobConfig, setJobConfig: (value: unknown, key: string) => void) => {
          const process = config.config.process[0];
          const kwargs = { ...(process.model.model_kwargs || {}) };
          if (value === 'dopsd') {
            kwargs.dopsd = true;
            kwargs.dopsd_bleed_strength = 1;
          } else {
            delete kwargs.dopsd;
            delete kwargs.dopsd_bleed_strength;
          }
          const guidance = value === 'cg' || value === 'both';
          setJobConfig(kwargs, 'config.process[0].model.model_kwargs');
          setJobConfig(guidance || undefined, 'config.process[0].train.do_guidance_loss');
          setJobConfig(
            guidance ? process.train.guidance_loss_target || 3.5 : undefined,
            'config.process[0].train.guidance_loss_target',
          );
          setJobConfig(
            value === 'ta' || value === 'both'
              ? 'ostris/minimax_h3_training_adapter/minimax_h3_ref2va_training_adapter_v2.safetensors'
              : undefined,
            'config.process[0].model.assistant_lora_path',
          );
        },
      },
      {
        label: 'Image reference presentation',
        options: [
          { value: 'picture', label: 'Picture (default)' },
          { value: 'video', label: 'Static video clip' },
        ],
        getValue: (config: JobConfig) =>
          config.config.process[0].model.model_kwargs?.image_refs_as_video ? 'video' : 'picture',
        onChange: (value: string, config: JobConfig, setJobConfig: (value: unknown, key: string) => void) => {
          const kwargs = { ...(config.config.process[0].model.model_kwargs || {}) };
          if (value === 'video') kwargs.image_refs_as_video = true;
          else {
            delete kwargs.image_refs_as_video;
            delete kwargs.image_ref_video_frames;
          }
          setJobConfig(kwargs, 'config.process[0].model.model_kwargs');
        },
      },
    ],
    modelNotes: {
      summary:
        'Reference-to-video H3 with image/video controls, shared Qwen3-VL conditioning, audio, and the 17n+5 frame grid.',
      paragraphs: [
        'Still images can be presented natively as pictures or through the video-reference path as static clips. D-OPSD is mutually exclusive with preservation modes.',
      ],
    },
    allowedNetworkTypes: ['lora'],
  },
  {
    name: 'p_h3_image',
    label: 'PrunaAI P-H3-Image',
    group: 'image',
    isVideoModel: false,
    defaults: {
      'config.process[0].model.layer_offloading': [false, false],
      'config.process[0].sample.num_frames': [1, 1],
      'config.process[0].datasets[x].num_frames': [1, 1],
      'config.process[0].datasets[x].do_audio': [false, undefined],
      'config.process[0].train.train_text_encoder': [false, false],
      'config.process[0].network.type': ['lora', 'lora'],
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': [
        'PrunaAI/P-H3-Image-Comfy',
        defaultNameOrPath,
      ],
      // the comfy files are pre-quantized int8 ConvRot (DiT, text encoder, VAE);
      // ConvRot8 keeps packed files intact; disable quantization for BF16.
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.qtype': ['convrot8', 'qfloat8'],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.qtype_te': ['convrot8', 'qfloat8'],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.cache_text_embeddings': [true, false],
      'config.process[0].model.assistant_lora_path': [
        'ostris/minimax_h3_training_adapter/p_h3_image_training_adapter_v1.safetensors',
        undefined,
      ],
      'config.process[0].network.linear': [16, defaultLinearRank],
      'config.process[0].network.linear_alpha': [16, defaultLinearRank],
      'config.process[0].network.network_kwargs.ignore_if_contains': [
        ['adaln_proj'],
        [],
      ],
      'config.process[0].sample.width': [2048, 1024],
      'config.process[0].sample.height': [2048, 1024],
      'config.process[0].sample.guidance_scale': [1, 4],
      'config.process[0].sample.sample_steps': [8, 25],
      'config.process[0].train.timestep_type': ['shift', 'sigmoid'],
      'config.process[0].datasets[x].cache_latents_to_disk': [true, false],
    },
    disableSections: ['network.conv'],
    additionalSections: [
      'datasets.multi_control_paths',
      'sample.multi_ctrl_imgs',
      'model.low_vram',
      'model.assistant_lora_path',
    ],
    allowedNetworkTypes: ['lora'],
    modelNotes: { summary: 'Eight-step image generation and editing with up to eight references. ConvRot8 or BF16 checkpoints; use low VRAM whole-component offloading. Audio, video and layer offloading are unsupported.' },
  },
  {
    name: 'minimax_h3_image',
    label: 'MiniMax-H3-Image',
    group: 'image',
    isVideoModel: false,
    defaults: {
      'config.process[0].model.layer_offloading': [false, false],
      'config.process[0].sample.num_frames': [1, 1],
      'config.process[0].datasets[x].num_frames': [1, 1],
      'config.process[0].datasets[x].do_audio': [false, undefined],
      'config.process[0].datasets[x].auto_frame_count': [false, undefined],
      'config.process[0].datasets[x].do_i2v': [false, undefined],
      'config.process[0].model.base_lora_path': [undefined, undefined],
      'config.process[0].model.inference_lora_path': [undefined, undefined],
      'config.process[0].train.train_text_encoder': [false, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].network.type': ['lora', 'lora'],
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': [
        'Comfy-Org/MiniMax-H3-Image',
        defaultNameOrPath,
      ],
      // Keep the shipped ConvRot8 transformer and NVFP4 text encoder intact.
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.qtype': ['convrot8', 'qfloat8'],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.qtype_te': ['nvfp4', 'qfloat8'],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.cache_text_embeddings': [true, false],
      'config.process[0].model.assistant_lora_path': [
        'ostris/minimax_h3_training_adapter/minimax_h3_image_training_adapter_v1.safetensors',
        undefined,
      ],
      'config.process[0].network.linear': [16, defaultLinearRank],
      'config.process[0].network.linear_alpha': [16, defaultLinearRank],
      'config.process[0].network.network_kwargs.ignore_if_contains': [
        ['adaln_proj'],
        [],
      ],
      'config.process[0].sample.width': [2048, 1024],
      'config.process[0].sample.height': [2048, 1024],
      'config.process[0].sample.guidance_scale': [1, 4],
      'config.process[0].sample.sample_steps': [6, 25],
      'config.process[0].train.timestep_type': ['shift', 'sigmoid'],
      'config.process[0].datasets[x].cache_latents_to_disk': [true, false],
    },
    disableSections: ['network.conv', 'model.quantize', 'model.quantize_te', 'train.timestep_type', 'train.train_text_encoder', 'train.unload_text_encoder'],
    additionalSections: [
      'datasets.multi_control_paths',
      'sample.multi_ctrl_imgs',
      'model.low_vram',
      'model.assistant_lora_path',
    ],
    allowedNetworkTypes: ['lora'],
    modelNotes: { summary: 'Six-step image generation and reference editing with guidance 1. Only the shipped ConvRot8 transformer and NVFP4 text encoder are supported. Training uses the six sampling timesteps and a live training adapter. Start at 2048×2048; lower resolutions may show artifacts. Reference images retain their own aspect ratio and a 1024–2048 short edge. Use low VRAM whole-component offloading. Audio, video and layer offloading are unsupported.' },
  },
  {
    name: 'minimax_h3_omni',
    label: 'FastH3 Omni',
    group: 'video',
    isVideoModel: true,
    defaults: {
      'config.process[0].model.layer_offloading': [false, false],
      'config.process[0].model.base_lora_path': [undefined, undefined],
      'config.process[0].model.inference_lora_path': [undefined, undefined],
      'config.process[0].datasets[x].do_i2v': [false, undefined],
      'config.process[0].train.train_text_encoder': [false, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].network.type': ['lora', 'lora'],
      'config.process[0].model.name_or_path': ['FastVideo/FastH3-Omni-Comfy', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.qtype': ['convrot8', 'qfloat8'],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.qtype_te': ['nvfp4', 'qfloat8'],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.cache_text_embeddings': [true, false],
      'config.process[0].train.do_guidance_loss': [false, undefined],
      'config.process[0].train.guidance_loss_target': [undefined, undefined],
      'config.process[0].model.assistant_lora_path': [
        'ostris/minimax_h3_training_adapter/fastvideo_fasth3_omni_training_adapter_v1.safetensors',
        undefined,
      ],
      'config.process[0].network.linear': [16, defaultLinearRank],
      'config.process[0].network.linear_alpha': [16, defaultLinearRank],
      'config.process[0].network.network_kwargs.ignore_if_contains': [['adaln_proj'], []],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.num_frames': [107, 1],
      'config.process[0].sample.fps': [24, 1],
      'config.process[0].sample.width': [768, 1024],
      'config.process[0].sample.height': [768, 1024],
      'config.process[0].sample.guidance_scale': [1, 4],
      'config.process[0].sample.sample_steps': [8, 25],
      'config.process[0].train.audio_loss_multiplier': [1.0, undefined],
      'config.process[0].train.timestep_type': ['shift', 'sigmoid'],
      'config.process[0].datasets[x].do_audio': [true, undefined],
      'config.process[0].datasets[x].cache_latents_to_disk': [true, false],
      'config.process[0].datasets[x].fps': [24, undefined],
      'config.process[0].datasets[x].num_frames': [39, undefined],
      'config.process[0].datasets[x].auto_frame_count': [true, undefined],
    },
    disableSections: ['network.conv', 'model.quantize', 'model.quantize_te', 'train.train_text_encoder', 'train.unload_text_encoder'],
    additionalSections: [
      'sample.multi_ctrl_imgs',
      'datasets.multi_control_paths',
      'datasets.num_frames',
      'model.low_vram',
      'datasets.do_audio',
      'datasets.audio_normalize',
      'datasets.audio_preserve_pitch',
      'train.audio_loss_multiplier',
      'datasets.auto_frame_count',
      'model.assistant_lora_path',
    ],
    customModelSelectOptions: [
      {
        label: 'Distillation handling',
        options: [
          { value: 'ta', label: 'Training adapter (default)' },
          { value: 'dopsd', label: 'D-OPSD self-distillation' },
          { value: 'none', label: 'Neither' },
        ],
        getValue: (config: JobConfig) => {
          const process = config.config.process[0];
          if (process.model.model_kwargs?.dopsd) return 'dopsd';
          const adapter = !!process.model.assistant_lora_path?.trim();
          const guidance = !!process.train.do_guidance_loss;
          return adapter && guidance ? 'both' : adapter ? 'ta' : guidance ? 'cg' : 'none';
        },
        onChange: (value: string, config: JobConfig, setJobConfig: (value: unknown, key: string) => void) => {
          const process = config.config.process[0];
          const kwargs = { ...(process.model.model_kwargs || {}) };
          if (value === 'dopsd') {
            kwargs.dopsd = true;
            kwargs.dopsd_bleed_strength = 1;
          } else {
            delete kwargs.dopsd;
            delete kwargs.dopsd_bleed_strength;
          }
          const guidance = value === 'cg' || value === 'both';
          setJobConfig(kwargs, 'config.process[0].model.model_kwargs');
          setJobConfig(guidance || undefined, 'config.process[0].train.do_guidance_loss');
          setJobConfig(
            guidance ? process.train.guidance_loss_target || 3.5 : undefined,
            'config.process[0].train.guidance_loss_target',
          );
          setJobConfig(
            value === 'ta' || value === 'both'
              ? 'ostris/minimax_h3_training_adapter/fastvideo_fasth3_omni_training_adapter_v1.safetensors'
              : undefined,
            'config.process[0].model.assistant_lora_path',
          );
        },
      },
      {
        label: 'Image reference presentation',
        options: [
          { value: 'picture', label: 'Picture (default)' },
          { value: 'video', label: 'Static video clip' },
        ],
        getValue: (config: JobConfig) =>
          config.config.process[0].model.model_kwargs?.image_refs_as_video ? 'video' : 'picture',
        onChange: (value: string, config: JobConfig, setJobConfig: (value: unknown, key: string) => void) => {
          const kwargs = { ...(config.config.process[0].model.model_kwargs || {}) };
          if (value === 'video') kwargs.image_refs_as_video = true;
          else {
            delete kwargs.image_refs_as_video;
            delete kwargs.image_ref_video_frames;
          }
          setJobConfig(kwargs, 'config.process[0].model.model_kwargs');
        },
      },
    ],
    modelNotes: {
      summary:
        'Reference-to-video H3 with image/video controls, shared Qwen3-VL conditioning, audio, and the 17n+5 frame grid.',
      paragraphs: [
        'Eight-step reference-conditioned video and audio with guidance 1 and dense attention by default. Reuse the H3 encoders and VAEs; the Omni DiT and training adapter are distinct.',
        'Still images can be presented natively as pictures or through the video-reference path as static clips. D-OPSD is mutually exclusive with preservation modes.',
      ],
    },
    allowedNetworkTypes: ['lora'],
  },
  {
    name: 'ltx2',
    label: 'LTX-2',
    group: 'video',
    isVideoModel: true,
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['Lightricks/LTX-2', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.num_frames': [121, 1],
      'config.process[0].sample.fps': [24, 1],
      'config.process[0].sample.width': [768, 1024],
      'config.process[0].sample.height': [768, 1024],
      'config.process[0].train.audio_loss_multiplier': [1.0, undefined],
      'config.process[0].train.timestep_type': ['shifted_logit_normal', 'sigmoid'],
      'config.process[0].datasets[x].do_i2v': [false, undefined],
      'config.process[0].datasets[x].do_audio': [true, undefined],
      'config.process[0].datasets[x].fps': [24, undefined],
      'config.process[0].datasets[x].auto_frame_count': [false, undefined],
    },
    disableSections: ['network.conv'],
    additionalSections: [
      'sample.ctrl_img',
      'datasets.num_frames',
      'model.layer_offloading',
      'model.low_vram',
      'datasets.do_audio',
      'datasets.audio_normalize',
      'datasets.audio_preserve_pitch',
      'datasets.do_i2v',
      'train.audio_loss_multiplier',
      'train.ltx_strategy',
      'datasets.auto_frame_count',
    ],
  },
  {
    name: 'ltx2.3',
    label: 'LTX-2.3',
    group: 'video',
    isVideoModel: true,
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['Lightricks/LTX-2.3/ltx-2.3-22b-dev.safetensors', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.num_frames': [121, 1],
      'config.process[0].sample.fps': [24, 1],
      'config.process[0].sample.width': [768, 1024],
      'config.process[0].sample.height': [768, 1024],
      'config.process[0].train.audio_loss_multiplier': [1.0, undefined],
      'config.process[0].train.timestep_type': ['shifted_logit_normal', 'sigmoid'],
      'config.process[0].datasets[x].cache_latents_to_disk': [true, false],
      'config.process[0].datasets[x].do_i2v': [false, undefined],
      'config.process[0].datasets[x].do_audio': [true, undefined],
      'config.process[0].datasets[x].fps': [24, undefined],
      'config.process[0].datasets[x].auto_frame_count': [false, undefined],
    },
    disableSections: ['network.conv'],
    additionalSections: [
      'sample.ctrl_img',
      'datasets.num_frames',
      'model.layer_offloading',
      'model.low_vram',
      'datasets.do_audio',
      'datasets.audio_normalize',
      'datasets.audio_preserve_pitch',
      'datasets.do_i2v',
      'train.audio_loss_multiplier',
      'train.ltx_strategy',
      'datasets.auto_frame_count',
    ],
  },
  {
    name: 'ltx2.5',
    label: 'LTX-2.5',
    gateUrl: 'https://huggingface.co/Lightricks/LTX-2.5',
    group: 'video',
    isVideoModel: true,
    defaults: {
      'config.process[0].model.name_or_path': ['Lightricks/LTX-2.5', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.qtype': ['convrot8', 'qfloat8'],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.qtype_te': ['convrot8', 'qfloat8'],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.num_frames': [121, 1],
      'config.process[0].sample.fps': [24, 1],
      'config.process[0].sample.width': [768, 1024],
      'config.process[0].sample.height': [768, 1024],
      'config.process[0].train.audio_loss_multiplier': [1.0, undefined],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].datasets[x].cache_latents_to_disk': [true, false],
      'config.process[0].datasets[x].do_i2v': [false, undefined],
      'config.process[0].datasets[x].do_audio': [true, undefined],
      'config.process[0].datasets[x].fps': [24, undefined],
      'config.process[0].datasets[x].auto_frame_count': [false, undefined],
    },
    disableSections: ['network.conv'],
    additionalSections: [
      'sample.ctrl_img',
      'datasets.num_frames',
      'model.layer_offloading',
      'model.low_vram',
      'datasets.do_audio',
      'datasets.audio_normalize',
      'datasets.audio_preserve_pitch',
      'datasets.do_i2v',
      'train.audio_loss_multiplier',
      'datasets.auto_frame_count',
    ],
  },
  {
    name: 'flux2_klein_4b',
    label: 'FLUX.2-klein-base-4B',
    group: 'image',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['black-forest-labs/FLUX.2-klein-base-4B', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].train.bypass_guidance_embedding': [false, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
      'config.process[0].network.network_kwargs.only_if_contains': [
        ['img_attn.qkv', 'img_attn.proj', 'transformer.single_blocks.'],
        [],
      ],
      'config.process[0].model.model_kwargs': [
        {
          match_target_res: false,
        },
        {},
      ],
    },
    disableSections: ['network.conv'],
    additionalSections: [
      'datasets.multi_control_paths',
      'sample.multi_ctrl_imgs',
      'model.low_vram',
      'model.layer_offloading',
      'model.qie.match_target_res',
    ],
  },
  {
    name: 'ernie_image',
    label: 'ERNIE-Image',
    group: 'image',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['baidu/ERNIE-Image', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram', 'model.layer_offloading'],
  },
  {
    name: 'ideogram4.6',
    label: 'Ideogram 4.6',
    group: 'image',
    gateUrl: 'https://huggingface.co/ideogram-ai/Ideogram-4.6-dev',
    defaults: {
      'config.process[0].model.name_or_path': ['ideogram-ai/Ideogram-4.6-dev', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.qtype': ['convrot8', 'qfloat8'],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.qtype_te': ['convrot8', 'qfloat8'],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].model.assistant_lora_path': [
        'ostris/ideogram_4_training_adapter/ideogram46_training_adapter_v1.safetensors',
        undefined,
      ],
      'config.process[0].train.train_text_encoder': [false, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['linear', 'sigmoid'],
      'config.process[0].network.conv': [undefined, 16],
      'config.process[0].network.conv_alpha': [undefined, 16],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.guidance_scale': [1, 4],
      'config.process[0].sample.sample_steps': [12, 25],
    },
    additionalSections: [
      'datasets.multi_control_paths', 'sample.multi_ctrl_imgs',
      'model.low_vram', 'model.layer_offloading', 'model.assistant_lora_path',
    ],
    disableSections: ['network.conv', 'train.unload_text_encoder'],
    hasMultiLinePrompts: true,
  },
  {
    name: 'ideogram4',
    label: 'Ideogram 4 NF4',
    group: 'image',
    defaults: {
      'config.process[0].model.name_or_path': ['ideogram-ai/ideogram-4-nf4', defaultNameOrPath],
      'config.process[0].model.extras_name_or_path': ['ideogram-ai/ideogram-4-nf4', undefined],
      'config.process[0].model.dtype': ['bf16', 'bf16'],
      'config.process[0].model.quantize': [false, false],
      'config.process[0].model.quantize_te': [false, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.train_text_encoder': [false, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].train.bypass_guidance_embedding': [false, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.sample_steps': [20, 20],
      'config.process[0].sample.guidance_scale': [7, 7],
      'config.process[0].sample.width': [1024, 1024],
      'config.process[0].sample.height': [1024, 1024],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].datasets[x].caption_dropout_rate': [0, 0.05],
      'config.process[0].datasets[x].shuffle_tokens': [false, undefined],
      'config.process[0].model.model_kwargs': [
        {
          quantization: 'nf4',
          require_json_captions: false,
          caption_strict: false,
        },
        {},
      ],
    },
    disableSections: ['network.conv', 'model.quantize', 'model.quantize_te', 'train.unload_text_encoder'],
    additionalSections: ['model.low_vram', 'model.layer_offloading', 'model.ideogram_skip_unconditional_transformer'],
  },
  {
    name: 'ideogram4:fp8',
    label: 'Ideogram 4 FP8',
    group: 'image',
    gateUrl: 'https://huggingface.co/ideogram-ai/ideogram-4-fp8',
    defaults: {
      'config.process[0].model.name_or_path': ['ideogram-ai/ideogram-4-fp8', defaultNameOrPath],
      'config.process[0].model.extras_name_or_path': ['ideogram-ai/ideogram-4-fp8', undefined],
      'config.process[0].model.dtype': ['bf16', 'bf16'],
      'config.process[0].model.quantize': [false, false],
      'config.process[0].model.quantize_te': [false, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.train_text_encoder': [false, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].train.bypass_guidance_embedding': [false, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.sample_steps': [20, 20],
      'config.process[0].sample.guidance_scale': [7, 7],
      'config.process[0].sample.width': [1024, 1024],
      'config.process[0].sample.height': [1024, 1024],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].datasets[x].caption_dropout_rate': [0, 0.05],
      'config.process[0].datasets[x].shuffle_tokens': [false, undefined],
      'config.process[0].model.model_kwargs': [
        {
          quantization: 'fp8',
          dequantize_fp8_transformer: true,
          require_json_captions: false,
          caption_strict: false,
        },
        {},
      ],
    },
    disableSections: ['network.conv', 'model.quantize', 'model.quantize_te', 'train.unload_text_encoder'],
    additionalSections: ['model.low_vram', 'model.layer_offloading', 'model.ideogram_skip_unconditional_transformer'],
  },
  {
    name: 'ideogram4:nvfp4',
    label: 'Ideogram 4 Comfy NVFP4',
    group: 'image',
    defaults: {
      'config.process[0].model.name_or_path': ['Comfy-Org/Ideogram-4', defaultNameOrPath],
      'config.process[0].model.extras_name_or_path': ['ideogram-ai/ideogram-4-fp8', undefined],
      'config.process[0].model.dtype': ['bf16', 'bf16'],
      'config.process[0].model.quantize': [false, false],
      'config.process[0].model.quantize_te': [false, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.train_text_encoder': [false, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].train.bypass_guidance_embedding': [false, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.sample_steps': [20, 20],
      'config.process[0].sample.guidance_scale': [7, 7],
      'config.process[0].sample.width': [1024, 1024],
      'config.process[0].sample.height': [1024, 1024],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].datasets[x].caption_dropout_rate': [0, 0.05],
      'config.process[0].datasets[x].shuffle_tokens': [false, undefined],
      'config.process[0].model.model_kwargs': [
        {
          quantization: 'nvfp4',
          require_json_captions: false,
          caption_strict: false,
        },
        {},
      ],
    },
    disableSections: ['network.conv', 'model.quantize', 'model.quantize_te', 'train.unload_text_encoder'],
    additionalSections: ['model.low_vram', 'model.layer_offloading', 'model.ideogram_skip_unconditional_transformer'],
  },
  ...(['base', 'teacher', 'turbo_opd'] as const).map((variant): ModelArch => {
    const turbo = variant === 'turbo_opd';
    const checkpoint = {
      base: 'kroma-v0.3-base.safetensors',
      teacher: 'kroma-sensei-booru-e6-teacher-velocity-v0.3.safetensors',
      turbo_opd: 'kroma-v0.3.1-turbo-opd.safetensors',
    }[variant];
    const trainingAdapter = 'ostris/krea2_turbo_training_adapter/krea2_turbo_training_adapter_v1.safetensors';
    return {
      name: `krea2:kroma_${variant}`,
      label: turbo
        ? 'Kroma Turbo OPD (experimental)'
        : variant === 'teacher'
          ? 'Kroma Teacher (recommended)'
          : 'Kroma Base',
      group: turbo ? 'experimental' : 'image',
      allowedNetworkTypes: ['lora'],
      defaults: {
        'config.process[0].model.name_or_path': ['lodestones/Kroma', defaultNameOrPath],
        'config.process[0].model.model_kwargs': [
          { checkpoint_filename: checkpoint, ...(turbo ? { schedule_mu: 1.15 } : {}) },
          {},
        ],
        'config.process[0].model.assistant_lora_path': [undefined, undefined],
        'config.process[0].model.quantize': [true, false],
        'config.process[0].model.quantize_te': [true, false],
        'config.process[0].model.qtype': ['float8', 'qfloat8'],
        'config.process[0].model.qtype_te': ['float8', 'qfloat8'],
        'config.process[0].model.low_vram': [true, false],
        'config.process[0].model.layer_offloading': [true, false],
        'config.process[0].model.layer_offloading_backend': ['legacy', 'legacy'],
        'config.process[0].model.layer_offloading_transformer_percent': [1.0, 1.0],
        'config.process[0].model.layer_offloading_text_encoder_percent': [1.0, 1.0],
        'config.process[0].network.type': ['lora', 'lora'],
        'config.process[0].network.linear': [16, 32],
        'config.process[0].network.linear_alpha': [16, 32],
        'config.process[0].network.conv': [undefined, 16],
        'config.process[0].network.conv_alpha': [undefined, 16],
        // Target denoiser linears, including text fusion when the exclusion is disabled.
        'config.process[0].network.transformer_only': [false, true],
        'config.process[0].network.network_kwargs.ignore_if_contains': [['txtfusion.', 'txtmlp'], []],
        'config.process[0].train.batch_size': [1, 1],
        'config.process[0].train.train_unet': [true, true],
        'config.process[0].train.train_text_encoder': [false, false],
        'config.process[0].train.dtype': ['bf16', 'bf16'],
        'config.process[0].train.gradient_checkpointing': [true, true],
        'config.process[0].train.cache_text_embeddings': [true, false],
        'config.process[0].train.unload_text_encoder': [true, false],
        'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
        'config.process[0].train.timestep_type': ['linear', 'sigmoid'],
        'config.process[0].train.optimizer': ['adamw8bit', 'adamw8bit'],
        'config.process[0].train.lr': [turbo ? 1e-5 : 1e-4, 1e-4],
        'config.process[0].datasets[x].resolution': [[512], [512, 768, 1024]],
        'config.process[0].datasets[x].cache_latents_to_disk': [true, false],
        'config.process[0].datasets[x].cache_text_embeddings': [true, false],
        'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
        'config.process[0].sample.width': [512, 1024],
        'config.process[0].sample.height': [512, 1024],
        'config.process[0].sample.sample_steps': [turbo ? 10 : 25, 25],
        'config.process[0].sample.guidance_scale': [turbo ? 0 : 4, 4],
        'config.process[0].sample.neg': ['', ''],
        'config.process[0].sample.keep_low_vram_for_samples': [true, false],
      },
      disableSections: ['network.conv', 'train.train_text_encoder'],
      additionalSections: [
        'model.low_vram',
        'model.layer_offloading',
        ...(turbo ? ['model.assistant_lora_path' as const] : []),
      ],
      ...(turbo
        ? {
            customModelSelectOptions: [
              {
                label: 'Experimental Turbo training adapter',
                options: [
                  { value: 'none', label: 'None (default)' },
                  { value: 'adapter', label: 'Krea 2 adapter (quality unverified)' },
                ],
                getValue: (config: JobConfig) =>
                  config.config.process[0].model.assistant_lora_path?.trim() ? 'adapter' : 'none',
                onChange: (value: string, _config: JobConfig, setJobConfig: (value: unknown, key: string) => void) => {
                  setJobConfig(
                    value === 'adapter' ? trainingAdapter : undefined,
                    'config.process[0].model.assistant_lora_path',
                  );
                },
              },
            ],
          }
        : {}),
      modelNotes: {
        summary: turbo
          ? 'Experimental direct LoRA training on Kroma Turbo OPD.'
          : 'Kroma LoRA training using the Krea 2 architecture.',
        paragraphs: [
          '512px profile with Float8, caching and legacy offloading. Short synthetic-data runs passed on a 16 GB RTX 5080 with 192 GB system RAM; host RAM peaked around 38–73 GiB. Real datasets and longer prompts may need more memory. Teacher has a smaller download (25.7 GB versus 51.3 GB base).',
          'The publisher recommends training on base or teacher, then loading the LoRA on Turbo OPD. Text encoder and VAE remain frozen.',
          turbo
            ? 'Direct Turbo training may degrade step distillation. The optional Krea 2 adapter’s distillation protection on Kroma is unverified. It is removed during previews and excluded from LoRA exports.'
            : 'Preview defaults are 25 steps and Krea guidance 4; the schedule varies with resolution.',
          'Krea guidance 0 equals ComfyUI CFG 1; Krea 0.5 equals ComfyUI CFG 1.5. Turbo previews use 10 steps, guidance 0 and fixed mu 1.15.',
        ],
        link: { href: 'https://huggingface.co/lodestones/Kroma', label: 'Kroma model card and checkpoints' },
      },
    };
  }),
  {
    name: 'krea2',
    label: 'Krea 2 (raw)',
    group: 'image',
    gateUrl: 'https://huggingface.co/krea/Krea-2-Raw',
    defaults: {
      'config.process[0].model.name_or_path': ['krea/Krea-2-Raw', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].train.timestep_type': ['linear', 'sigmoid'],
      'config.process[0].network.conv': [undefined, 16],
      'config.process[0].network.conv_alpha': [undefined, 16],
      'config.process[0].model.low_vram': [true, false],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram', 'model.layer_offloading'],
  },
  {
    name: 'krea2:turbo',
    label: 'Krea 2 Turbo (w/ Training Adapter)',
    group: 'image',
    gateUrl: 'https://huggingface.co/krea/Krea-2-Turbo',
    defaults: {
      'config.process[0].model.name_or_path': ['krea/Krea-2-Turbo', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].train.timestep_type': ['linear', 'sigmoid'],
      'config.process[0].network.conv': [undefined, 16],
      'config.process[0].network.conv_alpha': [undefined, 16],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].model.assistant_lora_path': [
        'ostris/krea2_turbo_training_adapter/krea2_turbo_training_adapter_v1.safetensors',
        undefined,
      ],
      'config.process[0].sample.guidance_scale': [1, 4],
      'config.process[0].sample.sample_steps': [9, 25],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram', 'model.layer_offloading', 'model.assistant_lora_path'],
  },
  {
    name: 'krea2:o_edit',
    label: 'Krea 2 (raw) [Edit Training]',
    group: 'experimental',
    gateUrl: 'https://huggingface.co/krea/Krea-2-Raw',
    defaults: {
      'config.process[0].model.name_or_path': ['krea/Krea-2-Raw', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].train.timestep_type': ['linear', 'sigmoid'],
      'config.process[0].network.conv': [undefined, 16],
      'config.process[0].network.conv_alpha': [undefined, 16],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].model.model_kwargs': [
        {
          edit: true,
          match_target_res: true,
          kv_cache: true,
        },
        {},
      ],
    },
    disableSections: ['network.conv', 'train.unload_text_encoder'],
    additionalSections: [
      'datasets.multi_control_paths',
      'sample.multi_ctrl_imgs',
      'model.low_vram',
      'model.layer_offloading',
      'model.qie.match_target_res',
      'model.model_kwargs.kv_cache',
    ],
  },
  {
    name: 'krea2:o_edit_turbo',
    label: 'Krea 2 Turbo (w/ Training Adapter) [Edit Training]',
    group: 'experimental',
    gateUrl: 'https://huggingface.co/krea/Krea-2-Turbo',
    defaults: {
      'config.process[0].model.name_or_path': ['krea/Krea-2-Turbo', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].train.timestep_type': ['linear', 'sigmoid'],
      'config.process[0].network.conv': [undefined, 16],
      'config.process[0].network.conv_alpha': [undefined, 16],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].model.assistant_lora_path': [
        'ostris/krea2_turbo_training_adapter/krea2_turbo_training_adapter_v1.safetensors',
        undefined,
      ],
      'config.process[0].sample.guidance_scale': [1, 4],
      'config.process[0].sample.sample_steps': [9, 25],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].model.model_kwargs': [
        {
          edit: true,
          match_target_res: true,
          kv_cache: true,
        },
        {},
      ],
    },
    disableSections: ['network.conv', 'train.unload_text_encoder'],
    additionalSections: [
      'datasets.multi_control_paths',
      'sample.multi_ctrl_imgs',
      'model.low_vram',
      'model.layer_offloading',
      'model.assistant_lora_path',
      'model.qie.match_target_res',
      'model.model_kwargs.kv_cache',
    ],
  },
  {
    name: 'mageflow',
    label: 'Mage-Flow',
    group: 'image',
    defaults: {
      'config.process[0].model.name_or_path': ['microsoft/Mage-Flow-Base', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].train.timestep_type': ['linear', 'sigmoid'],
      'config.process[0].network.conv': [undefined, 16],
      'config.process[0].network.conv_alpha': [undefined, 16],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].sample.guidance_scale': [4, 4],
      'config.process[0].sample.sample_steps': [25, 25],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram', 'model.layer_offloading'],
  },
  {
    name: 'mageflow_edit',
    label: 'Mage-Flow Edit',
    group: 'instruction',
    defaults: {
      'config.process[0].model.name_or_path': ['microsoft/Mage-Flow-Edit-Base', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].train.timestep_type': ['linear', 'sigmoid'],
      'config.process[0].network.conv': [undefined, 16],
      'config.process[0].network.conv_alpha': [undefined, 16],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].sample.guidance_scale': [4, 4],
      'config.process[0].sample.sample_steps': [25, 25],
      'config.process[0].train.unload_text_encoder': [false, false],
    },
    disableSections: ['network.conv', 'train.unload_text_encoder'],
    additionalSections: [
      'datasets.multi_control_paths',
      'sample.multi_ctrl_imgs',
      'model.low_vram',
      'model.layer_offloading',
    ],
  },
  {
    name: 'flux2_klein_9b',
    label: 'FLUX.2-klein-base-9B',
    group: 'image',
    gateUrl: 'https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['black-forest-labs/FLUX.2-klein-base-9B', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].train.bypass_guidance_embedding': [false, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
      'config.process[0].network.network_kwargs.only_if_contains': [
        ['img_attn.qkv', 'img_attn.proj', 'transformer.single_blocks.'],
        [],
      ],
      'config.process[0].model.model_kwargs': [
        {
          match_target_res: false,
        },
        {},
      ],
    },
    disableSections: ['network.conv'],
    additionalSections: [
      'datasets.multi_control_paths',
      'sample.multi_ctrl_imgs',
      'model.low_vram',
      'model.layer_offloading',
      'model.qie.match_target_res',
    ],
  },
  {
    name: 'asymflux2_klein_9b',
    label: 'AsymFLUX.2-klein-9B',
    group: 'image',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': ['Lakonik/AsymFLUX.2-klein-9B', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].train.bypass_guidance_embedding': [false, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.guidance_scale': [4, 4],
      'config.process[0].sample.sample_steps': [25, 25],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['shift', 'sigmoid'],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
      'config.process[0].model.model_kwargs': [
        {
          base_model_name_or_path: 'black-forest-labs/FLUX.2-klein-base-9B',
          oklab_mean: [0.56, 0.0, 0.01],
          oklab_std: 0.16,
          asymflow_shift: 17.0,
          asymflow_max_shift: 34.0,
          asymflow_base_scheduler: 'UniPCMultistep',
        },
        {},
      ],
    },
    disableSections: ['network.conv'],
    additionalSections: [
      'datasets.multi_control_paths',
      'sample.multi_ctrl_imgs',
      'model.low_vram',
      'model.layer_offloading',
    ],
  },
  {
    name: 'ace_step_15_xl',
    label: 'ACE-Step 1.5 XL',
    group: 'audio',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': [
        'ostris/ace_step_1.5_ComfyUI_files/ace_step_1.5_xl_base_aio.safetensors',
        defaultNameOrPath,
      ],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['linear', 'sigmoid'],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
      'config.process[0].sample': [defaultAudioSampleConfig, defaultSampleConfig],
    },
    sampleTags: {
      CAPTION: {
        title: 'Audio Prompt',
        type: 'text',
        full: true,
      },
      LYRICS: {
        title: 'Lyrics',
        type: 'multiline',
        full: true,
      },
      BPM: {
        title: 'BPM',
        type: 'number',
      },
      KEYSCALE: {
        title: 'Key Scale',
        type: 'text',
      },
      TIMESIGNATURE: {
        title: 'Time Signature',
        type: 'text',
      },
      DURATION: {
        title: 'Duration (sec)',
        type: 'number',
      },
      LANGUAGE: {
        title: 'Language',
        type: 'text',
      },
    },
    disableSections: ['network.conv'],
    additionalSections: ['sample.multi_ctrl_imgs', 'model.low_vram', 'model.layer_offloading'],
  },
  {
    name: 'ace_step_15',
    label: 'ACE-Step 1.5',
    group: 'audio',
    defaults: {
      // default updates when [selected, unselected] in the UI
      'config.process[0].model.name_or_path': [
        'ostris/ace_step_1.5_ComfyUI_files/ace_step_1.5_base_aio.safetensors',
        defaultNameOrPath,
      ],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.timestep_type': ['linear', 'sigmoid'],
      'config.process[0].model.qtype': ['qfloat8', 'qfloat8'],
      'config.process[0].sample': [defaultAudioSampleConfig, defaultSampleConfig],
    },
    sampleTags: {
      CAPTION: {
        title: 'Audio Prompt',
        type: 'text',
        full: true,
      },
      LYRICS: {
        title: 'Lyrics',
        type: 'multiline',
        full: true,
      },
      BPM: {
        title: 'BPM',
        type: 'number',
      },
      KEYSCALE: {
        title: 'Key Scale',
        type: 'text',
      },
      TIMESIGNATURE: {
        title: 'Time Signature',
        type: 'text',
      },
      DURATION: {
        title: 'Duration (sec)',
        type: 'number',
      },
      LANGUAGE: {
        title: 'Language',
        type: 'text',
      },
    },
    disableSections: ['network.conv'],
    additionalSections: ['sample.multi_ctrl_imgs', 'model.low_vram', 'model.layer_offloading'],
  },
  {
    name: 'nucleus_image',
    label: 'Nucleus-Image',
    group: 'image',
    defaults: {
      'config.process[0].model.name_or_path': ['NucleusAI/Nucleus-Image', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [true, false],
      'config.process[0].train.timestep_type': ['linear', 'sigmoid'],
      'config.process[0].network.network_kwargs.ignore_if_contains': [['img_mlp.experts', 'img_mlp.gate'], []],
      'config.process[0].network.linear': [128, defaultLinearRank],
      'config.process[0].network.linear_alpha': [128, defaultLinearRank],
    },
    disableSections: ['network.conv'],
    additionalSections: ['model.low_vram'],
  },
  {
    name: 'ostris_mgit',
    label: 'Ostris MGIT (Preview)',
    group: 'image',
    modelNotes: {
      summary: 'Experimental model. The model card reports about 18 GB VRAM at 1024 × 1024; 16 GB fit is unverified.',
      paragraphs: ['MGIT trains on raw images. Leave latent caching off. The optional SigLIP loss adds memory use.'],
      link: { href: 'https://huggingface.co/ostris/ostris_mgit_preview', label: 'Model card' },
    },
    defaults: {
      'config.process[0].model.name_or_path': ['ostris/ostris_mgit_preview', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.qtype': ['float8', 'qfloat8'],
      'config.process[0].model.quantize_te': [false, false],
      'config.process[0].model.low_vram': [true, false],
      'config.process[0].sample.sampler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].sample.width': [1024, 1024],
      'config.process[0].sample.height': [1024, 1024],
      'config.process[0].sample.guidance_scale': [3.5, 4],
      'config.process[0].sample.sample_steps': [30, 25],
      'config.process[0].train.train_text_encoder': [false, false],
      'config.process[0].train.unload_text_encoder': [false, false],
      'config.process[0].datasets[x].cache_latents': [false, false],
      'config.process[0].datasets[x].cache_latents_to_disk': [false, false],
      'config.process[0].model.model_kwargs': [
        {
          max_text_tokens: 256,
          timestep_shift: 1,
          first_timestep_chance: 0.1,
          code_siglip_loss_weight: 1,
          siglip_loss_cutoff: 0.2,
          sample_temperature: 1,
          sample_temperature_end: 0.2,
          use_as_control_chance: 0,
        },
        {},
      ],
    },
  },
  {
    name: 'hidream_o1',
    label: 'HiDream-O1',
    group: 'image',
    defaults: {
      'config.process[0].model.name_or_path': ['HiDream-ai/HiDream-O1-Image', defaultNameOrPath],
      'config.process[0].model.quantize': [true, false],
      'config.process[0].model.quantize_te': [false, false],
      'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
      'config.process[0].train.dtype': ['bf16', 'bf16'],
      'config.process[0].train.batch_size': [2, 1],
      'config.process[0].train.gradient_accumulation': [1, 1],
      'config.process[0].train.steps': [8000, 3000],
      'config.process[0].train.optimizer': ['adamw8bit', 'adamw8bit'],
      'config.process[0].train.lr': [0.00003, 0.0001],
      'config.process[0].train.optimizer_params.weight_decay': [0.0001, 0.0001],
      'config.process[0].train.timestep_type': ['weighted', 'sigmoid'],
      'config.process[0].train.content_or_style': ['balanced', 'balanced'],
      'config.process[0].train.loss_type': ['mse', 'mse'],
      'config.process[0].network.conv': [undefined, 16],
      'config.process[0].network.conv_alpha': [undefined, 16],
      'config.process[0].train.t0_loss_target': [true, undefined],
      'config.process[0].train.max_loss': [1.0, undefined],
      'config.process[0].logging.monitor_every': [1, 10],
      'config.process[0].logging.monitor_tensor_stats': [true, true],
      'config.process[0].network.network_kwargs.ignore_if_contains': [['lm_head', 'patch_embed', 'visual'], []],
      'config.process[0].network.transformer_only': [false, undefined],
      'config.process[0].sample.width': [2048, 1024],
      'config.process[0].sample.height': [2048, 1024],
      'config.process[0].model.model_kwargs': [
        {
          noise_scale_inference: 8.0,
          noise_scale: 8.0,
        },
        {},
      ],
    },
    disableSections: ['network.conv', 'model.quantize_te', 'train.unload_text_encoder'],
    additionalSections: ['model.low_vram', 'model.layer_offloading'],
  },
].sort((a, b) => {
  // Sort by label, case-insensitive
  return a.label.localeCompare(b.label, undefined, { sensitivity: 'base' });
}) as any;

export const modelArchs: ModelArch[] = modelPresentation.map(presentation => {
  const capability = contract.choices.find(choice => choice.name === presentation.name);
  if (!capability) throw new Error('Missing model capability: ' + presentation.name);
  return {
    ...presentation,
    label: capability.label,
    group: capability.group as ModelGroup,
    isVideoModel: capability.isVideoModel,
    allowedNetworkTypes: capability.allowedNetworkTypes.length ? capability.allowedNetworkTypes : undefined,
    disableSections: capability.disableSections as DisableableSections[],
    additionalSections: capability.additionalSections as AdditionalSections[],
    controls: capability.controls as Control[],
  };
});

export const groupModelOptions = (archs: ModelArch[]): GroupedSelectOption[] =>
  archs.reduce((acc, arch) => {
    const group = acc.find(g => g.label === arch.group);
    if (group) {
      group.options.push({ value: arch.name, label: arch.label });
    } else {
      acc.push({
        label: arch.group,
        options: [{ value: arch.name, label: arch.label }],
      });
    }
    return acc;
  }, [] as GroupedSelectOption[]);

export const groupedModelOptions = groupModelOptions(modelArchs);

export const quantizationOptions: SelectOption[] = [
  { value: '', label: '- NONE -' },
  { value: 'qfloat8', label: 'float8 (default)' },
  { value: 'orbit4', label: 'AITK Orbit 4-bit' },
  { value: 'convrot8', label: 'ConvRot W8A8 (experimental, Ampere+)' },
  { value: 'convrot4', label: 'ConvRot NVFP4 W4A4 (experimental, Blackwell)' },
  { value: 'convrotint7', label: 'ConvRot 7-bit weights' },
  { value: 'convrotint6', label: 'ConvRot 6-bit weights' },
  { value: 'convrotint5', label: 'ConvRot 5-bit weights' },
  { value: 'convrotint4', label: 'ConvRot 4-bit weights' },
  { value: 'convrotint3', label: 'ConvRot 3-bit weights' },
  { value: 'convrotint2', label: 'ConvRot 2-bit weights' },
  { value: 'convrotbitnet', label: 'ConvRot BitNet 1.58-bit weights' },
  { value: 'nvfp4', label: 'NVFP4 pre-quantized (experimental)' },
  { value: 'uint7', label: '7 bit' },
  { value: 'uint6', label: '6 bit' },
  { value: 'uint5', label: '5 bit' },
  { value: 'uint4', label: '4 bit' },
  { value: 'uint3', label: '3 bit' },
  { value: 'uint2', label: '2 bit' },
];

export const defaultQtype = 'qfloat8';

export function getTransformerQuantizationOptions(arch: string): SelectOption[] {
  return arch === 'ming_image_design' || arch === 'ming_image_design_layer'
    ? [quantizationOptions[0], { value: 'ming_fp8', label: 'Ming FP8 storage' }]
    : quantizationOptions;
}

interface JobTypeOption extends SelectOption {
  disableSections?: DisableableSections[];
  processSections?: string[];
  onActivate?: (config: JobConfig) => JobConfig;
  onDeactivate?: (config: JobConfig) => JobConfig;
}

export const jobTypeOptions: JobTypeOption[] = [
  {
    value: 'diffusion_trainer',
    label: 'LoRA Trainer',
    disableSections: ['slider'],
  },
  {
    value: 'concept_slider',
    label: 'Concept Slider',
    disableSections: ['trigger_word', 'train.diff_output_preservation'],
    onActivate: (config: JobConfig) => {
      // add default slider config
      config.config.process[0].slider = { ...defaultSliderConfig };
      return config;
    },
    onDeactivate: (config: JobConfig) => {
      // remove slider config
      delete config.config.process[0].slider;
      return config;
    },
  },
];
