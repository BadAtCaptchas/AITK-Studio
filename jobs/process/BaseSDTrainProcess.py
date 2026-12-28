import copy
import glob
import inspect
import json
import math
import random
import shutil
from collections import OrderedDict
import os
import re
import traceback
import uuid
from typing import Union, List, Optional

import numpy as np
import yaml
from PIL import Image, ImageOps
from torchvision import transforms
from diffusers import T2IAdapter, ControlNetModel
from diffusers.training_utils import compute_density_for_timestep_sampling
from safetensors.torch import save_file, load_file
# from lycoris.config import PRESET
from torch.utils.data import DataLoader
import torch
import torch.backends.cuda
from huggingface_hub import HfApi, get_token, interpreter_login
from toolkit.memory_management import MemoryManager
from toolkit.memory_management.cuda_telemetry import (
    CudaPhaseTelemetry,
    record_cuda_phase,
)

from toolkit.basic import value_map
from toolkit.base_lora import fuse_base_lora_into_model
from toolkit.base_lora_metadata import add_base_lora_metadata, add_distillation_lora_metadata
from toolkit.lora_continuation import (prepare_continuation, validate_targets, load_strict,
                                       inspect_lora, build_source_teacher)
from toolkit.buckets import get_bucket_for_image_size
from toolkit.checkpoint_cleanup import (
    check_save_permissions,
    load_checkpoint_names,
    remove_old_save,
    save_checkpoint_names,
)
from toolkit.checkpoint_transaction import (
    GENERATIONS, InvalidCheckpointError, begin_checkpoint, commit_checkpoint,
    committed_generations, generation_for_path, publish_exports, prune_generations,
    sweep_stale_checkpoint_staging, validate_legacy_checkpoint, is_managed_export,
)
from toolkit.clip_vision_adapter import ClipVisionAdapter
from toolkit.custom_adapter import CustomAdapter
from toolkit.data_loader import get_dataloader_from_datasets, trigger_dataloader_setup_epoch
from toolkit.data_transfer_object.data_loader import FileItemDTO, DataLoaderBatchDTO
from toolkit.ema import ExponentialMovingAverage
from toolkit.embedding import Embedding
from toolkit.image_utils import show_tensors, show_latents, reduce_contrast
from toolkit.ip_adapter import IPAdapter
from toolkit.lora_special import LoRASpecialNetwork
from toolkit.lorm import convert_diffusers_unet_to_lorm, count_parameters, print_lorm_extract_details, \
    lorm_ignore_if_contains, lorm_parameter_threshold, LORM_TARGET_REPLACE_MODULE
from toolkit.lycoris_special import LycorisSpecialNetwork
from toolkit.models.decorator import Decorator
from toolkit.network_mixins import Network
from toolkit.optimizer import get_optimizer
from toolkit.optimizer_checkpoint import (
    OptimizerCheckpointValidationError,
    atomic_save_optimizer_checkpoint,
    load_optimizer_checkpoint_for_resume,
)
from toolkit.paths import CONFIG_ROOT, ENCRYPTED_DATASETS_REMOVED_MESSAGE, is_obsolete_encrypted_dataset_path
from toolkit.progress_bar import ToolkitProgressBar
from toolkit.prompt_utils import concat_prompt_embeds
from toolkit.reference_adapter import ReferenceAdapter
from toolkit.sampler import get_sampler
from toolkit.saving import save_t2i_from_diffusers, load_t2i_model, save_ip_adapter_from_diffusers, \
    load_ip_adapter_model, load_custom_adapter_model

from toolkit.scheduler import get_lr_scheduler
from toolkit.sd_device_states_presets import get_train_sd_device_state_preset
from toolkit.stable_diffusion_model import StableDiffusion, BlankNetwork

from jobs.process import BaseTrainProcess
from toolkit.metadata import get_meta_for_safetensors, load_metadata_from_safetensors, add_base_model_info_to_meta, \
    parse_metadata_from_safetensors
from toolkit.train_tools import get_torch_dtype, LearnableSNRGamma, apply_learnable_snr_gos, apply_snr_weight
import gc

from tqdm import tqdm

from toolkit.config_modules import SaveConfig, LoggingConfig, SampleConfig, NetworkConfig, TrainConfig, ModelConfig, \
    GenerateImageConfig, EmbeddingConfig, DatasetConfig, preprocess_dataset_raw_config, AdapterConfig, GuidanceConfig, validate_configs, \
    DecoratorConfig, WatermarkConfig, apply_orbit4_low_vram_training_defaults
from toolkit.logging_aitk import create_logger
from toolkit.training_phases import TrainingPhaseManager
from toolkit.training_resume import (
    ResumableDataIterator, capture_training_resume, loader_resume_reason, restore_preservation_schedule,
    preserve_rng, restore_training_resume, training_signature,
)
from diffusers import FluxTransformer2DModel
from toolkit.accelerator import get_accelerator, unwrap_model
from toolkit.print import print_acc
from accelerate import Accelerator
import transformers
import diffusers
import hashlib

from toolkit.util.blended_blur_noise import get_blended_blur_noise
from toolkit.util.get_model import get_model_class
from toolkit.basic import flush


def validate_plain_training_datasets(dataset_configs):
    """Reject obsolete encrypted dataset markers before choosing device/cache policies."""
    for dataset in dataset_configs:
        source = dataset.dataset_path or dataset.folder_path
        if getattr(dataset, 'encrypted', False) or (source and is_obsolete_encrypted_dataset_path(source)):
            raise ValueError(ENCRYPTED_DATASETS_REMOVED_MESSAGE)


class BaseSDTrainProcess(BaseTrainProcess):

    MAX_CONSECUTIVE_TRAINING_OOMS = 3

    def __init__(self, process_id: int, job, config: OrderedDict, custom_pipeline=None):
        super().__init__(process_id, job, config)
        self.accelerator: Accelerator = get_accelerator()
        if self.accelerator.is_local_main_process:
            transformers.utils.logging.set_verbosity_warning()
            diffusers.utils.logging.set_verbosity_error()
        else:
            transformers.utils.logging.set_verbosity_error()
            diffusers.utils.logging.set_verbosity_error()

        self.sd: StableDiffusion
        self.embedding: Union[Embedding, None] = None

        self.custom_pipeline = custom_pipeline
        self.step_num = 0
        self.start_step = 0
        self._resume_checkpoint_path = None
        self._resume_checkpoint_step = None
        self.epoch_num = 0
        self.last_save_step = 0
        # start at 1 so we can do a sample at the start
        self.grad_accumulation_step = 1
        # if true, then we do not do an optimizer step. We are accumulating gradients
        self.is_grad_accumulation_step = False
        self.device = str(self.accelerator.device)
        self.device_torch = self.accelerator.device
        network_config = self.get_conf('network', None)
        if network_config is not None:
            self.network_config = NetworkConfig(**network_config)
        else:
            self.network_config = None
        raw_train_config = copy.deepcopy(self.get_conf('train', {}))
        model_config = copy.deepcopy(self.get_conf('model', {}))
        raw_datasets = copy.deepcopy(self.get_conf('datasets', None))
        orbit4_low_vram_profile = apply_orbit4_low_vram_training_defaults(
            model_config,
            raw_train_config,
            raw_datasets,
        )
        if model_config.get('arch') == 'hidream_o1':
            raw_train_config.setdefault('noise_scheduler', 'flowmatch')
            raw_train_config.setdefault('dtype', 'bf16')
            raw_train_config.setdefault('batch_size', 2)
            raw_train_config.setdefault('gradient_accumulation', 1)
            raw_train_config.setdefault('steps', 8000)
            raw_train_config.setdefault('optimizer', 'adamw8bit')
            raw_train_config.setdefault('lr', 0.00003)
            raw_train_config.setdefault('timestep_type', 'sigmoid')
            raw_train_config.setdefault('content_or_style', 'balanced')
            raw_train_config.setdefault('loss_type', 'mse')
            raw_train_config.setdefault('max_grad_norm', 1.0)
            raw_train_config.setdefault('max_loss', 1.0)
            raw_train_config.setdefault('standardize_images', False)
            raw_train_config.setdefault('standardize_latents', False)
            raw_train_config.setdefault('latent_multiplier', 1.0)
            optimizer_params = raw_train_config.get('optimizer_params')
            if optimizer_params is None:
                optimizer_params = {}
                raw_train_config['optimizer_params'] = optimizer_params
            if isinstance(optimizer_params, dict):
                optimizer_params.setdefault('weight_decay', 0.0001)
            if 't0_loss_target' not in raw_train_config:
                raw_train_config['t0_loss_target'] = True
        if model_config.get('arch') == 'iris3b':
            raw_train_config.setdefault('noise_scheduler', 'flowmatch')
            raw_train_config.setdefault('timestep_type', 'shift')
        if model_config.get('arch') == 'i1':
            raw_train_config.setdefault('noise_scheduler', 'flowmatch')
            raw_train_config.setdefault('dtype', 'bf16')
            raw_train_config.setdefault('batch_size', 1)
            raw_train_config.setdefault('gradient_accumulation', 1)
            raw_train_config.setdefault('steps', 3000)
            raw_train_config.setdefault('optimizer', 'adamw8bit')
            raw_train_config.setdefault('lr', 0.0001)
            raw_train_config.setdefault('timestep_type', 'i1_lognorm')
            raw_train_config.setdefault('content_or_style', 'balanced')
            raw_train_config.setdefault('loss_type', 'mse')
            raw_train_config.setdefault('cache_text_embeddings', True)
            raw_train_config.setdefault('standardize_images', False)
            raw_train_config.setdefault('standardize_latents', False)
            raw_train_config.setdefault('latent_multiplier', 1.0)
        self.train_config = TrainConfig(**raw_train_config)
        self.modules_being_trained: List[torch.nn.Module] = []

        # update modelconfig dtype to match train
        model_config['dtype'] = self.train_config.dtype
        self.model_config = ModelConfig(**model_config)
        self.cuda_phase_telemetry = CudaPhaseTelemetry(
            self.device_torch,
            enabled=orbit4_low_vram_profile,
        )

        self.save_config = SaveConfig(**self.get_conf('save', {}))
        self.watermark_config = WatermarkConfig(**self.get_conf('watermark', {}))
        self.sample_config = SampleConfig(**self.get_conf('sample', {}))
        first_sample_config = self.get_conf('first_sample', None)
        if first_sample_config is not None:
            self.has_first_sample_requested = True
            self.first_sample_config = SampleConfig(**first_sample_config)
        else:
            self.has_first_sample_requested = False
            self.first_sample_config = self.sample_config
        self.logging_config = LoggingConfig(**self.get_conf('logging', {}))
        self.logger = create_logger(self.logging_config, config, self.save_root)
        self.optimizer: torch.optim.Optimizer = None
        self.lr_scheduler = None
        self.data_loader: Union[DataLoader, None] = None
        self.data_loader_reg: Union[DataLoader, None] = None
        self.trigger_word = self.get_conf('trigger_word', None)
        if self.trigger_word is not None and not isinstance(self.trigger_word, str):
            raise ValueError('trigger_word must be a string or null')
        if isinstance(self.trigger_word, str) and not self.trigger_word.strip():
            self.trigger_word = None

        self.guidance_config: Union[GuidanceConfig, None] = None
        guidance_config_raw = self.get_conf('guidance', None)
        if guidance_config_raw is not None:
            self.guidance_config = GuidanceConfig(**guidance_config_raw)

        # store is all are cached. Allows us to not load vae if we don't need to
        self.is_latents_cached = True
        if model_config.get('arch') == 'i1' and raw_datasets is not None:
            for raw_dataset in raw_datasets:
                raw_dataset['resolution'] = [1024]
                raw_dataset['square_crop'] = True
        if raw_datasets is not None and len(raw_datasets) > 0:
            raw_datasets = preprocess_dataset_raw_config(raw_datasets)
        self.datasets = None
        self.datasets_reg = None
        self.datasets_preservation = None
        self.data_loader_preservation = None
        self.source_teacher = None
        self._preservation_batch_index = 0
        self._continuation_inspected = None
        self.dataset_configs: List[DatasetConfig] = []
        self.params = []

        # add dataset text embedding cache to their config
        if self.train_config.cache_text_embeddings:
            for raw_dataset in raw_datasets or []:
                raw_dataset.setdefault('cache_text_embeddings', True)

        if raw_datasets is not None and len(raw_datasets) > 0:
            for raw_dataset in raw_datasets:
                dataset = DatasetConfig(**raw_dataset)
                # handle trigger word per dataset
                if dataset.role != 'source_preservation' and dataset.trigger_word is None and self.trigger_word is not None:
                    dataset.trigger_word = self.trigger_word
                is_caching = dataset.cache_latents or dataset.cache_latents_to_disk
                if not is_caching:
                    self.is_latents_cached = False
                if dataset.role == 'source_preservation':
                    if self.datasets_preservation is None:
                        self.datasets_preservation = []
                    self.datasets_preservation.append(dataset)
                elif dataset.is_reg:
                    if self.datasets_reg is None:
                        self.datasets_reg = []
                    self.datasets_reg.append(dataset)
                else:
                    if self.datasets is None:
                        self.datasets = []
                    self.datasets.append(dataset)
                self.dataset_configs.append(dataset)

        validate_plain_training_datasets(self.dataset_configs)
        self.is_latents_cached = all(
            dataset.cache_latents or dataset.cache_latents_to_disk for dataset in self.dataset_configs
        )
        self.is_caching_text_embeddings = any(
            dataset.cache_text_embeddings for dataset in self.dataset_configs
        )

        self.embed_config = None
        embedding_raw = self.get_conf('embedding', None)
        if embedding_raw is not None:
            self.embed_config = EmbeddingConfig(**embedding_raw)

        self.decorator_config: DecoratorConfig = None
        decorator_raw = self.get_conf('decorator', None)
        if decorator_raw is not None:
            if not self.model_config.is_flux:
                raise ValueError("Decorators are only supported for Flux models currently")
            self.decorator_config = DecoratorConfig(**decorator_raw)

        # t2i adapter
        self.adapter_config = None
        adapter_raw = self.get_conf('adapter', None)
        if adapter_raw is not None:
            self.adapter_config = AdapterConfig(**adapter_raw)
            # sdxl adapters end in _xl. Only full_adapter_xl for now
            if self.model_config.is_xl and not self.adapter_config.adapter_type.endswith('_xl'):
                self.adapter_config.adapter_type += '_xl'

        # to hold network if there is one
        self.network: Union[Network, None] = None
        self.adapter: Union[T2IAdapter, IPAdapter, ClipVisionAdapter, ReferenceAdapter, CustomAdapter, ControlNetModel, None] = None
        self.embedding: Union[Embedding, None] = None
        self.decorator: Union[Decorator, None] = None

        is_training_adapter = self.adapter_config is not None and self.adapter_config.train

        self.do_lorm = self.get_conf('do_lorm', False)
        self.lorm_extract_mode = self.get_conf('lorm_extract_mode', 'ratio')
        self.lorm_extract_mode_param = self.get_conf('lorm_extract_mode_param', 0.25)
        # 'ratio', 0.25)

        # get the device state preset based on what we are training
        self.train_device_state_preset = get_train_sd_device_state_preset(
            device=self.device_torch,
            train_unet=self.train_config.train_unet,
            train_text_encoder=self.train_config.train_text_encoder,
            cached_latents=self.is_latents_cached,
            train_lora=self.network_config is not None,
            train_adapter=is_training_adapter,
            train_embedding=self.embed_config is not None,
            train_decorator=self.decorator_config is not None,
            train_refiner=self.train_config.train_refiner,
            unload_text_encoder=self.train_config.unload_text_encoder or self.is_caching_text_embeddings,
            require_grads=False  # we ensure them later
        )

        self.get_params_device_state_preset = get_train_sd_device_state_preset(
            device=self.device_torch,
            train_unet=self.train_config.train_unet,
            train_text_encoder=self.train_config.train_text_encoder,
            cached_latents=self.is_latents_cached,
            train_lora=self.network_config is not None,
            train_adapter=is_training_adapter,
            train_embedding=self.embed_config is not None,
            train_decorator=self.decorator_config is not None,
            train_refiner=self.train_config.train_refiner,
            unload_text_encoder=self.train_config.unload_text_encoder or self.is_caching_text_embeddings,
            require_grads=True  # We check for grads when getting params
        )

        # fine_tuning here is for training actual SD network, not LoRA, embeddings, etc. it is (Dreambooth, etc)
        self.is_fine_tuning = True
        if self.network_config is not None or is_training_adapter or self.embed_config is not None or self.decorator_config is not None:
            self.is_fine_tuning = False

        self.named_lora = False
        if self.embed_config is not None or is_training_adapter:
            self.named_lora = True
        self.snr_gos: Union[LearnableSNRGamma, None] = None
        self.ema: ExponentialMovingAverage = None
        self._pending_ema_resume_state = None

        validate_configs(self.train_config, self.model_config, self.save_config, self.dataset_configs, self.network_config)
        self.phase_manager = TrainingPhaseManager(self.train_config)
        self.phase_manager.apply(self.train_config, self.step_num)

        do_profiler = self.get_conf('torch_profiler', False)
        self.torch_profiler = None if not do_profiler else torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
        )

        self.current_boundary_index = 0
        self.steps_this_boundary = 0
        self.num_consecutive_oom = 0
        self.additional_logs = OrderedDict()
        # Cached latents, prompt embeddings, and fixed noise used by validation.
        # This is populated before the VAE or text encoder can be unloaded.
        self._validation_cache = None
        self.authenlora = None

    def cuda_memory_phase(self, phase: str):
        """Public phase scope for model loaders, caches, exporters, and samplers."""

        return self.cuda_phase_telemetry.phase(phase)

    def get_cuda_memory_report(self):
        """Return allocated/reserved CUDA byte counters grouped by phase."""

        return self.cuda_phase_telemetry.report()

    def post_process_generate_image_config_list(self, generate_image_config_list: List[GenerateImageConfig]):
        # override in subclass
        return generate_image_config_list

    def _generate_sample_images(
            self,
            gen_img_config_list: List[GenerateImageConfig],
            sampler=None,
            keep_low_vram_for_samples=False,
            sample_config=None,
            step=None,
    ):
        if getattr(sample_config, 'backend', 'native') == 'comfy':
            comfy_config = sample_config.comfy
            try:
                from toolkit.comfy import generate_images_with_comfy
                generate_images_with_comfy(
                    gen_img_config_list,
                    sampler=sampler,
                    comfy_config=comfy_config,
                    model_config=None,
                    process_config=self.raw_process_config,
                    training_process=self,
                    step=step,
                    device=self.device,
                    progress_hook=self.sample_step_hook,
                )
                return
            except Exception as e:
                if comfy_config.on_error == 'skip':
                    print_acc(f"ComfyUI sample generation failed; skipping samples: {e}")
                    return
                if comfy_config.on_error == 'native':
                    print_acc(f"ComfyUI sample generation failed; falling back to native samples: {e}")
                else:
                    raise

        sd_model_config = getattr(self.sd, "model_config", None)
        sample_uses_low_vram = any([
            bool(getattr(self.sd, "low_vram", False)),
            bool(getattr(self.model_config, "low_vram", False)),
            bool(getattr(sd_model_config, "low_vram", False)),
        ])
        if sample_uses_low_vram or keep_low_vram_for_samples:
            self.sd.generate_images(gen_img_config_list, sampler=sampler)
            return

        restore_attrs = []
        seen_attrs = set()

        def set_temporarily(obj, attr, value):
            if obj is None or not hasattr(obj, attr):
                return
            key = (id(obj), attr)
            if key in seen_attrs:
                return
            seen_attrs.add(key)
            restore_attrs.append((obj, attr, getattr(obj, attr)))
            setattr(obj, attr, value)

        def uses_legacy_layer_offloading(config):
            return (
                bool(getattr(config, "layer_offloading", False))
                and getattr(config, "layer_offloading_backend", "block") == "legacy"
            )

        # Low-VRAM sampling returns above. Only legacy layer offloading is
        # temporarily disabled here; it is independent of the Low VRAM setting.
        if uses_legacy_layer_offloading(self.model_config):
            set_temporarily(self.model_config, "layer_offloading", False)
        if uses_legacy_layer_offloading(sd_model_config):
            set_temporarily(sd_model_config, "layer_offloading", False)

        if restore_attrs:
            print_acc("Temporarily disabling legacy layer offloading for sample generation (Low VRAM is off)")

        try:
            self.sd.generate_images(gen_img_config_list, sampler=sampler)
        finally:
            for obj, attr, value in reversed(restore_attrs):
                setattr(obj, attr, value)

    @record_cuda_phase("sampling")
    @preserve_rng
    def sample(self, step=None, is_first=False):
        if not self.accelerator.is_main_process:
            return
        flush()
        sample_folder = os.path.join(self.save_root, 'samples')
        gen_img_config_list = []

        sample_config = self.first_sample_config if is_first else self.sample_config
        sample_iteration_id = uuid.uuid4().hex
        start_seed = sample_config.seed
        current_seed = start_seed

        test_image_paths = []
        if self.adapter_config is not None and self.adapter_config.test_img_path is not None:
            test_image_path_list = self.adapter_config.test_img_path
            # divide up images so they are evenly distributed across prompts
            for i in range(len(sample_config.prompts)):
                test_image_paths.append(test_image_path_list[i % len(test_image_path_list)])

        for i in range(len(sample_config.prompts)):
            if sample_config.walk_seed:
                current_seed = start_seed + i

            step_num = ''
            if step is not None:
                # zero-pad 9 digits
                step_num = f"_{str(step).zfill(9)}"

            filename = f"[time]_{step_num}_[count].{sample_config.ext}"

            output_path = os.path.join(sample_folder, filename)

            prompt = sample_config.prompts[i]

            # add embedding if there is one
            # note: diffusers will automatically expand the trigger to the number of added tokens
            # ie test123 will become test123 test123_1 test123_2 etc. Do not add this yourself here
            if self.embedding is not None:
                prompt = self.embedding.inject_embedding_to_prompt(
                    prompt, expand_token=True, add_if_not_present=False
                )
            if self.adapter is not None and isinstance(self.adapter, ClipVisionAdapter):
                prompt = self.adapter.inject_trigger_into_prompt(
                    prompt, expand_token=True, add_if_not_present=False
                )
            if self.trigger_word is not None:
                prompt = self.sd.inject_trigger_into_prompt(
                    prompt, self.trigger_word, add_if_not_present=False
                )

            extra_args = {}
            if self.adapter_config is not None and self.adapter_config.test_img_path is not None:
                extra_args['adapter_image_path'] = test_image_paths[i]

            sample_item = sample_config.samples[i]
            if sample_item.seed is not None:
                current_seed = sample_item.seed

            gen_img_config_list.append(GenerateImageConfig(
                sample_step=step,
                sample_prompt_index=i,
                sample_sampler=sample_config.sampler,
                sample_iteration_id=sample_iteration_id,
                prompt=prompt,  # it will autoparse the prompt
                width=sample_item.width,
                height=sample_item.height,
                negative_prompt=sample_item.neg,
                seed=current_seed,
                guidance_scale=sample_item.guidance_scale,
                guidance_rescale=sample_config.guidance_rescale,
                num_inference_steps=sample_item.sample_steps,
                sigmas=sample_item.sigmas,
                network_multiplier=sample_item.network_multiplier,
                output_path=output_path,
                output_ext=sample_config.ext,
                adapter_conditioning_scale=sample_config.adapter_conditioning_scale,
                refiner_start_at=sample_config.refiner_start_at,
                extra_values=sample_config.extra_values,
                logger=self.logger,
                num_frames=sample_item.num_frames,
                num_layers=sample_item.num_layers,
                fps=sample_item.fps,
                duration=sample_item.duration,
                ctrl_img=sample_item.ctrl_img,
                ctrl_idx=sample_item.ctrl_idx,
                ctrl_img_1=sample_item.ctrl_img_1,
                ctrl_img_2=sample_item.ctrl_img_2,
                ctrl_img_3=sample_item.ctrl_img_3,
                ctrl_imgs=sample_item.ctrl_imgs,
                do_cfg_norm=sample_config.do_cfg_norm,
                **extra_args
            ))

        # post process
        gen_img_config_list = self.post_process_generate_image_config_list(gen_img_config_list)

        # if we have an ema, set it to validation mode
        if self.ema is not None:
            self.ema.eval()

        # let adapter know we are sampling
        if self.adapter is not None and isinstance(self.adapter, CustomAdapter):
            self.adapter.is_sampling = True

        previous_prompt_cache = self.sd.sample_prompts_cache
        caches = getattr(self, '_sample_prompts_by_config', {})
        if id(sample_config) in caches:
            self.sd.sample_prompts_cache = caches[id(sample_config)]
        try:
            # send to be generated
            self._generate_sample_images(
                gen_img_config_list,
                sampler=sample_config.sampler,
                keep_low_vram_for_samples=sample_config.keep_low_vram_for_samples,
                sample_config=sample_config,
                step=step,
            )
        finally:
            self.sd.sample_prompts_cache = previous_prompt_cache
            if self.adapter is not None and isinstance(self.adapter, CustomAdapter):
                self.adapter.is_sampling = False

            if self.ema is not None:
                self.ema.train()

    def effective_training_trigger_words(self):
        """Return automatic triggers that actually apply to the configured datasets."""
        datasets = getattr(self, 'dataset_configs', None)
        if not datasets:
            trigger = getattr(self, 'trigger_word', None)
            return [trigger] if trigger else []
        return list(dict.fromkeys(
            dataset.trigger_word for dataset in datasets
            if dataset.role == 'training' and dataset.trigger_word
            and (not dataset.is_reg or dataset.has_own_trigger_word)
        ))

    def update_training_metadata(self):
        o_dict = OrderedDict({
            "training_info": self.get_training_info()
        })
        o_dict['ss_base_model_version'] = self.sd.get_base_model_version()
        add_base_lora_metadata(o_dict, self.model_config)
        add_distillation_lora_metadata(o_dict, self.model_config)
        if getattr(self, '_continuation_provenance', None):
            o_dict['aitk_continuation'] = self._continuation_provenance
            o_dict['aitk_continuation_training_base'] = self.network_config.continuation['training_base']
            o_dict['aitk_continuation_scale'] = '1'

        # o_dict = add_base_model_info_to_meta(
        #     o_dict,
        #     is_v2=self.model_config.is_v2,
        #     is_xl=self.model_config.is_xl,
        # )
        o_dict['ss_output_name'] = self.job.name

        authenlora = getattr(self, "authenlora", None)
        if authenlora is not None:
            authenlora = getattr(authenlora, "module", authenlora)
            o_dict['aitk_watermark'] = authenlora.get_public_metadata()

        trigger_words = self.effective_training_trigger_words()
        if trigger_words:
            # Keep the legacy format for consumers such as AUTOMATIC1111.
            o_dict['ss_tag_frequency'] = {f"1_{word}": {word: 1} for word in trigger_words}

        self.add_meta(o_dict)

    def get_training_info(self):
        info = OrderedDict({
            'step': self.step_num,
            'epoch': self.epoch_num,
        })
        if hasattr(self, 'phase_manager'):
            info.update(self.phase_manager.training_info(self.step_num))
        resume = getattr(self, '_checkpoint_resume_summary', None)
        if resume is not None:
            info['resume'] = resume
        return info

    def checkpoint_names(self, name=None):
        name = self.job.name if name is None else name
        prefixes = getattr(self, '_checkpoint_prefixes', [self.job.name, self.name])
        if name == self.job.name or name.startswith(self.job.name + '_'):
            suffix = name[len(self.job.name):]
            return list(dict.fromkeys(prefix + suffix for prefix in prefixes))
        return [name]

    def check_checkpoint_access(self):
        self._checkpoint_prefixes = load_checkpoint_names(self.save_root, self.job.name, self.name)
        prefixes = self.checkpoint_names()
        prefixes += ['CRITIC_' + prefix for prefix in self.checkpoint_names()]
        if self.embed_config is not None:
            prefixes.append(self.embed_config.trigger)
        check_save_permissions(self.save_root, prefixes)
        if self.accelerator.is_main_process:
            sweep_stale_checkpoint_staging(self.save_root, print_acc)
        if self.accelerator.is_main_process and self.name != self.job.name:
            save_checkpoint_names(self.save_root, self._checkpoint_prefixes)

    def clean_up_saves(self):
        if not self.accelerator.is_main_process:
            return
        # remove old saves
        # get latest saved step
        latest_item = None
        if os.path.exists(self.save_root):
            # pattern is {job_name}_{zero_filled_step} for both files and directories
            items = list(dict.fromkeys(
                item
                for name in self.checkpoint_names()
                for item in glob.glob(os.path.join(self.save_root, f"{glob.escape(name)}_*"))
            ))
            # Separate files and directories (exclude AuthenLoRA sidecar files from primary step retention count)
            authenlora_sidecar_suffixes = ('_authenlora_mapper.safetensors', '_authenlora_baked.safetensors')
            safetensors_files = [
                f for f in items
                if f.endswith('.safetensors') and not f.endswith(authenlora_sidecar_suffixes)
            ]
            pt_files = [f for f in items if f.endswith('.pt')]
            directories = [d for d in items if os.path.isdir(d) and not d.endswith('.safetensors')]
            embed_files = []
            # do embedding files
            if self.embed_config is not None:
                embed_pattern = f"{self.embed_config.trigger}_*"
                embed_items = glob.glob(os.path.join(self.save_root, embed_pattern))
                # will end in safetensors or pt
                embed_files = [f for f in embed_items if f.endswith('.safetensors') or f.endswith('.pt')]

            # check for critic files
            critic_items = list(dict.fromkeys(
                item
                for name in self.checkpoint_names()
                for item in glob.glob(os.path.join(self.save_root, f"CRITIC_{glob.escape(name)}_*"))
            ))

            # Sort the lists by creation time if they are not empty
            if safetensors_files:
                safetensors_files.sort(key=os.path.getctime)
            if pt_files:
                pt_files.sort(key=os.path.getctime)
            if directories:
                directories.sort(key=os.path.getctime)
            if embed_files:
                embed_files.sort(key=os.path.getctime)
            if critic_items:
                critic_items.sort(key=os.path.getctime)

            # Combine and sort the lists
            combined_items = safetensors_files + directories + pt_files
            combined_items.sort(key=os.path.getctime)

            num_saves_to_keep = self.save_config.max_step_saves_to_keep

            if hasattr(self.sd, 'max_step_saves_to_keep_multiplier'):
                num_saves_to_keep *= self.sd.max_step_saves_to_keep_multiplier

            # Use slicing with a check to avoid 'NoneType' error
            safetensors_to_remove = safetensors_files[
                                    :-num_saves_to_keep] if safetensors_files else []
            pt_files_to_remove = pt_files[:-num_saves_to_keep] if pt_files else []
            directories_to_remove = directories[:-num_saves_to_keep] if directories else []
            embeddings_to_remove = embed_files[:-num_saves_to_keep] if embed_files else []
            critic_to_remove = critic_items[:-num_saves_to_keep] if critic_items else []

            items_to_remove = safetensors_to_remove + pt_files_to_remove + directories_to_remove + embeddings_to_remove + critic_to_remove

            # remove all but the latest max_step_saves_to_keep
            # items_to_remove = combined_items[:-num_saves_to_keep]

            # remove duplicates
            items_to_remove = list(dict.fromkeys(items_to_remove))

            for item in items_to_remove:
                print_acc(f"Removing old save: {item}")
                if not remove_old_save(item, print_acc):
                    # Keep its metadata too, and retry retention at the next save.
                    continue
                # Remove associated YAML and AuthenLoRA sidecar files sharing the checkpoint stem
                stem, ext = os.path.splitext(item)
                sidecars = [stem + ".yaml"]
                if ext == ".safetensors":
                    sidecars.extend([
                        stem + "_authenlora_mapper.safetensors",
                        stem + "_authenlora_baked.safetensors",
                        stem + "_authenlora.private.json",
                    ])
                for sidecar in sidecars:
                    if os.path.exists(sidecar):
                        remove_old_save(sidecar, print_acc)
            if combined_items:
                latest_item = combined_items[-1]
        return latest_item

    def post_save_hook(self, save_path):
        # override in subclass
        pass

    def done_hook(self):
        pass

    def end_step_hook(self):
        pass

    def _can_retry_training_oom(self, error):
        if not isinstance(error, torch.cuda.OutOfMemoryError) and "CUDA out of memory" not in str(error):
            return False
        if getattr(self, "_chunked_optimizer_update_started", False):
            raise RuntimeError(
                "Out of memory after entering the chunked Adafactor optimizer step. "
                "The update may be partial; restart from the last saved checkpoint."
            ) from error
        return True

    def _record_training_oom(self, boundary_index, boundary_steps):
        """Reset uncommitted accumulation state and record an OOM retry."""
        # The failed attempt may have produced partial gradients.  They are
        # discarded by the caller, so the legacy cross-step accumulation cycle
        # must restart rather than pretending that work was committed.
        self.grad_accumulation_step = 1
        self.is_grad_accumulation_step = True
        self._accumulated_microbatches = 0
        self.current_boundary_index = boundary_index
        self.steps_this_boundary = boundary_steps
        self.num_consecutive_oom += 1
        return self.num_consecutive_oom >= self.MAX_CONSECUTIVE_TRAINING_OOMS

    @staticmethod
    def _cleanup_training_batches(batch_list):
        seen = set()
        for batch in batch_list:
            if not isinstance(batch, DataLoaderBatchDTO) or id(batch) in seen:
                continue
            seen.add(id(batch))
            batch.cleanup()

    def _training_iterator(self, loader, key, state=None):
        if loader is None:
            self._training_data_iterators[key] = None
            return None
        reason = loader_resume_reason(loader)
        if reason:
            self._resume_approximate_reasons.append(reason)
            self._training_data_iterators[key] = None
            return iter(loader)
        iterator = ResumableDataIterator(loader, state)
        self._training_data_iterators[key] = iterator
        return iterator

    def _restore_training_iterators(self, loader, regularization_loader):
        self._training_data_iterators = {}
        self._resume_approximate_reasons = []
        pending = getattr(self, '_pending_training_resume_state', None)
        reason = None
        if isinstance(pending, dict) and pending.get('mode') == 'exact':
            if getattr(self.train_config, 'start_step', None) is not None:
                reason = 'Explicit start_step overrides saved training continuation'
            elif pending.get('signature') != training_signature(self):
                reason = 'Training configuration changed since the checkpoint'
            elif any(loader_resume_reason(value) for value in (loader, regularization_loader, getattr(self, 'data_loader_preservation', None))):
                reason = 'Current data-loader mode does not support exact continuation'
            if reason:
                pending = None
        else:
            reasons = pending.get('reasons', []) if isinstance(pending, dict) else []
            reason = '; '.join(reasons) or 'Legacy checkpoint has no RNG/data-order/accumulation snapshot'
            pending = None
        states = pending.get('loaders', {}) if pending is not None else {}
        try:
            iterator = self._training_iterator(loader, 'train', states.get('train'))
            reg_iterator = self._training_iterator(regularization_loader, 'regularization', states.get('regularization'))
            self._preservation_iterator = self._training_iterator(getattr(self, 'data_loader_preservation', None), 'source_preservation', states.get('source_preservation'))
        except ValueError as error:
            if pending is None:
                raise
            reason = str(error)
            pending = None
            iterator = self._training_iterator(loader, 'train')
            reg_iterator = self._training_iterator(regularization_loader, 'regularization')
            self._preservation_iterator = self._training_iterator(getattr(self, 'data_loader_preservation', None), 'source_preservation')
        if pending is not None:
            restore_training_resume(self, pending)
            print_acc(f"Restored RNG, data order and accumulated gradients; continuing at step {self.step_num}")
        elif getattr(self, '_resume_checkpoint_path', None):
            restore_preservation_schedule(self, getattr(self, '_pending_training_resume_state', None))
            print_acc(f"Approximate training resume: {reason}")
        self._pending_training_resume_state = None
        return iterator, reg_iterator

    @record_cuda_phase("saving")
    def save(self, step=None):
        """Commit the complete model/state set before updating visible progress."""
        if not self.accelerator.is_main_process:
            return
        original_root = self.save_root
        staging = begin_checkpoint(original_root)
        previous_multiplier = self.network.multiplier if self.network is not None else None
        try:
            self.save_root = staging
            primary = self._write_checkpoint_files(step)
            generation = commit_checkpoint(staging, primary, self.step_num)
        finally:
            self.save_root = original_root
            if self.network is not None:
                self.network.multiplier = previous_multiplier
            if self.ema is not None:
                self.ema.train()
            if os.path.isdir(staging):
                # Only remove the new, contained staging directory owned by this save.
                expected_parent = os.path.realpath(os.path.join(original_root, GENERATIONS))
                if os.path.dirname(os.path.realpath(staging)) == expected_parent:
                    shutil.rmtree(staging, ignore_errors=True)

        self.last_save_step = self.step_num
        publish_exports(generation, original_root, print_acc)
        print_acc(f"Committed checkpoint at step {generation.step}: {generation.primary}")
        self.clean_up_saves()
        prune_generations(original_root, getattr(self.save_config, 'max_step_saves_to_keep', 4), print_acc, current_generation=generation)
        exported_primary = os.path.join(original_root, os.path.relpath(generation.primary, generation.directory))
        if os.path.exists(exported_primary):
            self.post_save_hook(exported_primary)
        else:
            print_acc(f"Skipping post_save_hook because exported checkpoint is unavailable: {exported_primary}")
        flush()

    def _write_checkpoint_files(self, step=None):
        """Write one private generation; the caller owns commit and cleanup."""
        flush()
        trainer_resume_state = capture_training_resume(self) if self.optimizer is not None else None
        self._checkpoint_resume_summary = ({key: trainer_resume_state[key] for key in ('mode', 'reasons') if key in trainer_resume_state}
                                           if trainer_resume_state is not None else {'mode': 'approximate', 'reasons': ['No optimizer state']})
        # Portable LoKr exports can fold trainable scalars/rank scaling into
        # factors. Capture the actual optimizer parameters before EMA swapping.
        adapter_resume_state = None
        if self.optimizer is not None and self.network is not None:
            adapter_resume_state = self.network.get_optimizer_resume_state()
        ema_resume_state = self.get_ema_resume_state()
        if self.ema is not None:
            # always save params as ema
            self.ema.eval()

        primary_save_path = None
        if not os.path.exists(self.save_root):
            os.makedirs(self.save_root, exist_ok=True)

        step_num = ''
        if step is not None:
            # zeropad 9 digits
            step_num = f"_{str(step).zfill(9)}"

        self.update_training_metadata()
        filename = f'{self.job.name}{step_num}.safetensors'
        file_path = os.path.join(self.save_root, filename)

        save_meta = copy.deepcopy(self.meta)
        save_meta['aitk_checkpoint_generation'] = os.path.basename(self.save_root)
        # get extra meta
        if self.adapter is not None and isinstance(self.adapter, CustomAdapter):
            additional_save_meta = self.adapter.get_additional_save_metadata()
            if additional_save_meta is not None:
                for key, value in additional_save_meta.items():
                    save_meta[key] = value

        # prepare meta
        save_meta = get_meta_for_safetensors(save_meta, self.job.name)
        if not self.is_fine_tuning and not self.train_config.merge_network_on_save:
            if self.network is not None:
                lora_name = self.job.name
                if self.named_lora:
                    # add _lora to name
                    lora_name += '_LoRA'

                filename = f'{lora_name}{step_num}.safetensors'
                file_path = os.path.join(self.save_root, filename)
                prev_multiplier = self.network.multiplier
                self.network.multiplier = 1.0

                # if we are doing embedding training as well, add that
                embedding_dict = self.embedding.state_dict() if self.embedding else None
                exported_paths = self.network.save_weights(
                    file_path,
                    dtype=get_torch_dtype(self.save_config.dtype),
                    metadata=save_meta,
                    extra_state_dict=embedding_dict
                )
                primary_save_path = exported_paths[0] if isinstance(exported_paths, (list, tuple)) and exported_paths else file_path
                self.network.multiplier = prev_multiplier
                # if we have an embedding as well, pair it with the network

            # even if added to lora, still save the trigger version
            if self.embedding is not None:
                emb_filename = f'{self.embed_config.trigger}{step_num}.safetensors'
                emb_file_path = os.path.join(self.save_root, emb_filename)
                # for combo, above will get it
                # set current step
                self.embedding.step = self.step_num
                # change filename to pt if that is set
                if self.embed_config.save_format == "pt":
                    # replace extension
                    emb_file_path = os.path.splitext(emb_file_path)[0] + ".pt"
                self.embedding.save(emb_file_path)
                if primary_save_path is None:
                    primary_save_path = emb_file_path

            if self.decorator is not None:
                dec_filename = f'{self.job.name}{step_num}.safetensors'
                dec_file_path = os.path.join(self.save_root, dec_filename)
                decorator_state_dict = self.decorator.state_dict()
                for key, value in decorator_state_dict.items():
                    if isinstance(value, torch.Tensor):
                        decorator_state_dict[key] = value.clone().to('cpu', dtype=get_torch_dtype(self.save_config.dtype))
                save_file(
                    decorator_state_dict,
                    dec_file_path,
                    metadata=save_meta,
                )
                primary_save_path = dec_file_path

            if self.adapter is not None and self.adapter_config.train:
                adapter_name = self.job.name
                if self.network_config is not None or self.embedding is not None:
                    # add _lora to name
                    if self.adapter_config.type == 't2i':
                        adapter_name += '_t2i'
                    elif self.adapter_config.type == 'control_net':
                        adapter_name += '_cn'
                    elif self.adapter_config.type == 'clip':
                        adapter_name += '_clip'
                    elif self.adapter_config.type.startswith('ip'):
                        adapter_name += '_ip'
                    else:
                        adapter_name += '_adapter'

                filename = f'{adapter_name}{step_num}.safetensors'
                file_path = os.path.join(self.save_root, filename)
                # save adapter
                state_dict = self.adapter.state_dict()
                if self.adapter_config.type == 't2i':
                    save_t2i_from_diffusers(
                        state_dict,
                        output_file=file_path,
                        meta=save_meta,
                        dtype=get_torch_dtype(self.save_config.dtype)
                    )
                elif self.adapter_config.type == 'control_net':
                    # save in diffusers format
                    name_or_path = file_path.replace('.safetensors', '')
                    # move it to the new dtype and cpu
                    orig_device = self.adapter.device
                    orig_dtype = self.adapter.dtype
                    self.adapter = self.adapter.to(torch.device('cpu'), dtype=get_torch_dtype(self.save_config.dtype))
                    try:
                        self.adapter.save_pretrained(
                            name_or_path,
                            dtype=get_torch_dtype(self.save_config.dtype),
                            safe_serialization=True
                        )
                        meta_path = os.path.join(name_or_path, 'aitk_meta.yaml')
                        with open(meta_path, 'w') as f:
                            yaml.dump(parse_metadata_from_safetensors(save_meta), f)
                    finally:
                        self.adapter = self.adapter.to(orig_device, dtype=orig_dtype)
                    file_path = name_or_path
                else:
                    direct_save = False
                    if self.adapter_config.train_only_image_encoder:
                        direct_save = True
                    elif isinstance(self.adapter, CustomAdapter):
                        direct_save = self.adapter.do_direct_save
                    save_ip_adapter_from_diffusers(
                        state_dict,
                        output_file=file_path,
                        meta=save_meta,
                        dtype=get_torch_dtype(self.save_config.dtype),
                        direct_save=direct_save
                    )
                primary_save_path = file_path
        else:
            if self.network is not None and self.train_config.merge_network_on_save:
                # merge the network weights into a full model and save that.
                # torchao quantized weights can be force merged here
                # (dequantize -> merge -> re-quantize), while quanto and layer
                # offloading still cannot merge safely.
                from toolkit.util.quantize import get_torchao_config
                can_force_quantized_merge = (
                    self.model_config.quantize
                    and not self.model_config.layer_offloading
                    and get_torchao_config(self.model_config.qtype) is not None
                )
                if not self.network.can_merge_in and not can_force_quantized_merge:
                    raise ValueError("Network cannot merge in weights. Cannot save full model.")

                print_acc("Merging network weights into full model for saving...")

                original_can_merge_in = self.network.can_merge_in
                if can_force_quantized_merge:
                    self.network.can_merge_in = True
                try:
                    self.network.merge_in(merge_weight=self.train_config.merge_network_on_save_strength)
                    if can_force_quantized_merge and not self.network.is_merged_in:
                        raise ValueError("Network could not merge into quantized model for saving.")
                    # reset weights to zero
                    self.network.reset_weights()
                    self.network.is_merged_in = False
                finally:
                    self.network.can_merge_in = original_can_merge_in

                print_acc("Done merging network weights. Saving model...")

            if self.save_config.save_format == "diffusers":
                # saving as a folder path
                file_path = file_path.replace('.safetensors', '')
                # convert it back to normal object
                save_meta = parse_metadata_from_safetensors(save_meta)

            if self.sd.refiner_unet and self.train_config.train_refiner:
                # save refiner
                refiner_name = self.job.name + '_refiner'
                filename = f'{refiner_name}{step_num}.safetensors'
                file_path = os.path.join(self.save_root, filename)
                self.sd.save_refiner(
                    file_path,
                    save_meta,
                    get_torch_dtype(self.save_config.dtype)
                )
                if primary_save_path is None:
                    primary_save_path = file_path
            if self.train_config.train_unet or self.train_config.train_text_encoder:
                self.sd.save(
                    file_path,
                    save_meta,
                    get_torch_dtype(self.save_config.dtype)
                )
                primary_save_path = file_path

        # save learnable params as json if we have thim
        if self.snr_gos:
            json_data = {
                'offset_1': self.snr_gos.offset_1.item(),
                'offset_2': self.snr_gos.offset_2.item(),
                'scale': self.snr_gos.scale.item(),
                'gamma': self.snr_gos.gamma.item(),
            }
            path_to_save = file_path = os.path.join(self.save_root, 'learnable_snr.json')
            with open(path_to_save, 'w') as f:
                json.dump(json_data, f, indent=4)

        checkpoint_save_path = primary_save_path or file_path
        if not os.path.exists(checkpoint_save_path):
            # Multi-stage full-model exporters also produce sibling files.
            split_paths = sorted(glob.glob(os.path.splitext(checkpoint_save_path)[0] + '_*_noise.safetensors'))
            if not split_paths:
                raise InvalidCheckpointError(f"Exporter did not create checkpoint: {checkpoint_save_path}")
            checkpoint_save_path = split_paths[0]
        model_checkpoint_paths = sorted(
            os.path.join(root, name)
            for root, _, names in os.walk(self.save_root)
            for name in names
            if name != 'optimizer.pt'
        )

        # save optimizer
        if self.optimizer is not None:
            optimizer_path = os.path.join(self.save_root, 'optimizer.pt')
            try:
                try:
                    state_dict = unwrap_model(self.optimizer).state_dict()
                except Exception:
                    state_dict = self.optimizer.state_dict()
                atomic_save_optimizer_checkpoint(
                    optimizer_path,
                    state_dict,
                    step=self.step_num,
                    checkpoint_path=checkpoint_save_path,
                    adapter_resume_state=adapter_resume_state,
                    ema_resume_state=ema_resume_state,
                    checkpoint_paths=model_checkpoint_paths,
                    trainer_resume_state=trainer_resume_state,
                )
            except Exception as error:
                raise RuntimeError("Checkpoint was not committed because optimizer state could not be saved") from error
        return checkpoint_save_path

    # Called before the model is loaded
    def hook_before_model_load(self):
        # override in subclass
        pass

    def hook_after_model_load(self):
        # override in subclass
        pass

    def hook_add_extra_train_params(self, params):
        # override in subclass
        return params

    def hook_before_train_loop(self):
        if self.accelerator.is_main_process:
            self.logger.start()
        self.prepare_accelerator()
        self.setup_ema()

    def sample_step_hook(self, img_num, total_imgs):
        pass

    def prepare_accelerator(self):
        # set some config
        self.accelerator.even_batches=False

        # # prepare all the models stuff for accelerator (hopefully we dont miss any)
        if self.sd.vae is not None:
            self.sd.vae = self.accelerator.prepare(self.sd.vae)
        if self.sd.unet is not None:
            self.sd.unet = self.accelerator.prepare(self.sd.unet)
            # todo always tdo it?
            self.modules_being_trained.append(self.sd.unet)
        if self.sd.text_encoder is not None and self.train_config.train_text_encoder:
            if isinstance(self.sd.text_encoder, list):
                self.sd.text_encoder = [self.accelerator.prepare(model) for model in self.sd.text_encoder]
                self.modules_being_trained.extend(self.sd.text_encoder)
            else:
                self.sd.text_encoder = self.accelerator.prepare(self.sd.text_encoder)
                self.modules_being_trained.append(self.sd.text_encoder)
        if self.sd.refiner_unet is not None and self.train_config.train_refiner:
            self.sd.refiner_unet = self.accelerator.prepare(self.sd.refiner_unet)
            self.modules_being_trained.append(self.sd.refiner_unet)
        # todo, do we need to do the network or will "unet" get it?
        if self.sd.network is not None:
            self.sd.network = self.accelerator.prepare(self.sd.network)
            self.modules_being_trained.append(self.sd.network)
        if getattr(self, "authenlora", None) is not None:
            self.authenlora = self.accelerator.prepare_model(self.authenlora)
            self.modules_being_trained.append(self.authenlora)
        if self.adapter is not None and self.adapter_config.train:
            # todo adapters may not be a module. need to check
            self.adapter = self.accelerator.prepare(self.adapter)
            self.modules_being_trained.append(self.adapter)

        # prepare other things
        self.optimizer = self.accelerator.prepare(self.optimizer)
        if self.lr_scheduler is not None:
            self.lr_scheduler = self.accelerator.prepare(self.lr_scheduler)
        # self.data_loader = self.accelerator.prepare(self.data_loader)
        # if self.data_loader_reg is not None:
        #     self.data_loader_reg = self.accelerator.prepare(self.data_loader_reg)


    def ensure_params_requires_grad(self, force=False):
        if self.train_config.do_paramiter_swapping and not force:
            # the optimizer will handle this if we are not forcing
            return
        for group in self.params:
            for param in group['params']:
                if isinstance(param, torch.nn.Parameter):  # Ensure it's a proper parameter
                    param.requires_grad_(True)

    def setup_ema(self):
        if self.train_config.ema_config.use_ema and self.ema is None:
            params = self._ema_parameters()
            self.ema = ExponentialMovingAverage(
                params,
                decay=self.train_config.ema_config.ema_decay,
                use_feedback=self.train_config.ema_config.use_feedback,
                feedback_rate=self.train_config.ema_config.feedback_rate,
                param_multiplier=self.train_config.ema_config.param_multiplier,
            )
            pending = getattr(self, '_pending_ema_resume_state', None)
            if pending is not None:
                self.ema.load_state_dict(pending['ema'])
        self._pending_ema_resume_state = None

    def _ema_parameters(self):
        return list({id(param): param for group in self.optimizer.param_groups for param in group['params']}.values())

    def get_ema_resume_state(self):
        if self.ema is None:
            return None
        state = self.ema.state_dict()
        return {
            'format_version': 1,
            # Optimizer moments belong to these live parameters, whereas the
            # portable model checkpoint contains the smoothed EMA parameters.
            'parameters': [param.detach().cpu().clone() for param in self._ema_parameters()],
            'ema': {
                'decay': state['decay'],
                'num_updates': state['num_updates'],
                'shadow_params': [param.detach().cpu().clone() for param in state['shadow_params']],
                'collected_params': None,
            },
        }

    def _validate_ema_resume_state(self, state):
        if state is None:
            return
        if not isinstance(state, dict) or state.get('format_version') != 1:
            raise OptimizerCheckpointValidationError('Unsupported EMA resume state')
        params = self._ema_parameters()
        live = state.get('parameters')
        ema = state.get('ema')
        if not isinstance(ema, dict) or not isinstance(live, list) or len(live) != len(params):
            raise OptimizerCheckpointValidationError('EMA resume parameter count does not match')
        shadows = ema.get('shadow_params')
        if not isinstance(shadows, list) or len(shadows) != len(params):
            raise OptimizerCheckpointValidationError('EMA shadow parameter count does not match')
        decay = ema.get('decay')
        updates = ema.get('num_updates')
        if (
            isinstance(decay, bool) or not isinstance(decay, (int, float))
            or not math.isfinite(decay) or not 0 <= decay <= 1
            or (updates is not None and (type(updates) is not int or updates < 0))
            or ema.get('collected_params') is not None
        ):
            raise OptimizerCheckpointValidationError('Invalid EMA resume metadata')
        for expected, parameter, shadow in zip(params, live, shadows):
            if any(
                not torch.is_tensor(value) or value.shape != expected.shape
                or value.dtype != expected.dtype or not torch.isfinite(value).all()
                for value in (parameter, shadow)
            ):
                raise OptimizerCheckpointValidationError('EMA resume parameter shape, dtype or values do not match')

    def before_dataset_load(self):
        pass

    def get_params(self):
        # you can extend this in subclass to get params
        # otherwise params will be gathered through normal means
        return None

    def _collect_runtime_monitor_metrics(self, learning_rate: float = 0.0, step_seconds: Optional[float] = None, did_oom: bool = False):
        metrics = OrderedDict()
        logging_config = getattr(self, 'logging_config', None)
        monitor_every = getattr(logging_config, 'monitor_every', None)
        if monitor_every is not None:
            if monitor_every <= 0 or (self.step_num != self.start_step and self.step_num % monitor_every != 0):
                return metrics

        def add(key, value):
            try:
                if torch.is_tensor(value):
                    value = value.detach().float().item()
                value = float(value)
                if math.isfinite(value):
                    metrics[key] = value
            except Exception:
                pass

        add('train/epoch', self.epoch_num)
        add('train/gradient_accumulation', self.train_config.gradient_accumulation)
        add('train/gradient_accumulation_steps', self.train_config.gradient_accumulation_steps)
        add('train/is_optimizer_step', 0.0 if self.is_grad_accumulation_step else 1.0)
        add('train/learning_rate', learning_rate)
        add('train/oom_skipped', 1.0 if did_oom else 0.0)
        if step_seconds is not None and step_seconds > 0:
            add('train/step_seconds', step_seconds)
            add('train/steps_per_sec', 1.0 / step_seconds)

        if getattr(logging_config, 'monitor_gpu_stats', True) and torch.cuda.is_available():
            try:
                device = self.device_torch
                if not isinstance(device, torch.device):
                    device = torch.device(device)
                if device.type == 'cuda':
                    add('train/gpu_mem_allocated_gb', torch.cuda.memory_allocated(device) / (1024 ** 3))
                    add('train/gpu_mem_reserved_gb', torch.cuda.memory_reserved(device) / (1024 ** 3))
                    peak_allocated = max(
                        torch.cuda.max_memory_allocated(device),
                        self.cuda_phase_telemetry.overall_peak_allocated_bytes,
                    )
                    add('train/gpu_mem_max_allocated_gb', peak_allocated / (1024 ** 3))
                    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
                    add('train/gpu_mem_free_gb', free_bytes / (1024 ** 3))
                    add('train/gpu_mem_total_gb', total_bytes / (1024 ** 3))
                    add('train/gpu_mem_used_pct', (1.0 - (free_bytes / total_bytes)) * 100.0 if total_bytes else 0.0)
            except Exception:
                pass

            for key, value in self.cuda_phase_telemetry.metrics().items():
                add(key, value)

        return metrics

    def hook_train_loop(self, batch) -> dict[str, float]:
        """Run a training step and return named loss values for logging."""
        raise NotImplementedError("Training processes must implement hook_train_loop and return a loss dictionary")

    def hook_after_sd_init_before_load(self):
        pass

    @staticmethod
    def is_loadable_save_path(path):
        basename = os.path.basename(path).lower()
        if basename.endswith(".aitk.zip"):
            return False
        if basename.endswith(".tmp"):
            return False
        if basename in {"optimizer.pt", "samples.zip"}:
            return False

        if os.path.isdir(path):
            return True

        return basename.endswith(".safetensors")

    def get_latest_save_path(self, name=None, post='', include_pretrained_lora=True):
        if name == None:
            name = self.job.name
        checkpoint_names = self.checkpoint_names(name)

        allow_pt = (
            getattr(self, 'embed_config', None) is not None
            and name is not None
            and name == self.embed_config.trigger
        )

        def matches(path):
            basename = os.path.basename(path)
            prefixes = [prefix for prefix in checkpoint_names
                        if os.path.normcase(basename).startswith(os.path.normcase(prefix))]
            is_loadable = self.is_loadable_save_path(path) or (
                allow_pt
                and basename.lower().endswith('.pt')
                and basename.lower() != 'optimizer.pt'
            )
            if not prefixes or not is_loadable:
                return False
            suffix = basename[len(max(prefixes, key=len)):]
            return (not any(marker in suffix for marker in ('_LoRA', '_refiner', '_t2i', '_cn', '_authenlora_mapper', '_authenlora_baked'))
                    and (not post or os.path.splitext(basename)[0].endswith(post)))

        candidates = []
        generations, had_committed = committed_generations(self.save_root, print_acc, verify_hashes=False)
        for generation in generations:
            top_level = {os.path.join(generation.directory, os.path.relpath(path, generation.directory).split(os.sep)[0])
                         for path in generation.model_files}
            for path in top_level:
                if matches(path):
                    candidates.append((generation.step, 1, generation.created_ns, path))
        had_invalid = had_committed and not generations
        if os.path.isdir(self.save_root):
            required_stages = tuple(stage for stage in ('high', 'low')
                                    if getattr(getattr(self, 'sd', None), f'train_{stage}_noise', False))
            for entry in os.scandir(self.save_root):
                if not matches(entry.path):
                    continue
                try:
                    if had_committed and is_managed_export(entry.path):
                        continue
                    checkpoint_step = validate_legacy_checkpoint(entry.path, required_stages)
                    candidates.append((checkpoint_step, 0, entry.stat().st_mtime_ns, entry.path))
                except (InvalidCheckpointError, OSError) as error:
                    had_invalid = True
                    print_acc(f"Skipping invalid checkpoint {entry.path}: {error}")
        for _, managed, _, candidate in sorted(candidates, reverse=True):
            try:
                if managed:
                    # Hash only the newest candidate first, rather than streaming
                    # every retained full model before any training can resume.
                    generation_for_path(candidate)
                return candidate
            except InvalidCheckpointError as error:
                had_invalid = True
                print_acc(f"Skipping invalid checkpoint {candidate}: {error}")
        if had_invalid:
            raise InvalidCheckpointError("No valid checkpoint remains; refusing to silently restart training from step zero")

        if include_pretrained_lora and self.network_config is not None and self.network_config.pretrained_lora_path is not None:
            # set pretrained lora path as load path if we do not have a checkpoint to resume from
            pretrained_path = self.network_config.pretrained_lora_path
            if os.path.splitext(str(pretrained_path))[1] != ".safetensors":
                raise InvalidCheckpointError(f"Pretrained lora path from config must be a .safetensors file: {pretrained_path}")
            elif os.path.exists(pretrained_path):
                validate_legacy_checkpoint(pretrained_path)
                print_acc(f"Using pretrained lora path from config: {pretrained_path}")
                return pretrained_path
            else:
                raise InvalidCheckpointError(f"Pretrained lora path from config does not exist: {pretrained_path}")
        return None

    def load_training_state_from_metadata(self, path):
        if path is not None and self.network_config is not None and path == self.network_config.pretrained_lora_path:
            # dont load metadata from pretrained lora
            return
        meta = None
        # if path is folder, then it is diffusers
        if os.path.isdir(path):
            meta_path = os.path.join(path, 'aitk_meta.yaml')
            # load it
            if os.path.exists(meta_path):
                with open(meta_path, 'r') as f:
                    meta = yaml.load(f, Loader=yaml.FullLoader)
        else:
            meta = load_metadata_from_safetensors(path)
        # Keep the model checkpoint's own step even when start_step overrides
        # the runtime counter. Optimizer state is valid only for the model
        # weights it was saved alongside.
        if meta is not None and 'training_info' in meta and 'step' in meta['training_info']:
            checkpoint_step = meta['training_info']['step']
            if type(checkpoint_step) is not int or checkpoint_step < 0:
                print_acc(f"Ignoring invalid checkpoint step metadata in {path}")
                return
            self._resume_checkpoint_path = path
            self._resume_checkpoint_step = checkpoint_step

            if self.train_config.start_step is not None:
                return

            self.step_num = checkpoint_step
            if 'epoch' in meta['training_info']:
                self.epoch_num = meta['training_info']['epoch']
            if hasattr(self, 'phase_manager'):
                self.phase_manager.restore_from_training_info(meta['training_info'])
                self.phase_manager.apply(self.train_config, self.step_num)
            self.start_step = self.step_num
            print_acc(f"Found step {self.step_num} in metadata, starting from there")

    def load_weights(self, path):
        if self.network is not None:
            # Explicit inputs must fail before mutating adapter weights.
            if generation_for_path(path) is None:
                required_stages = tuple(stage for stage in ('high', 'low')
                                        if getattr(getattr(self, 'sd', None), f'train_{stage}_noise', False))
                validate_legacy_checkpoint(path, required_stages)
            if getattr(self, '_continuation_inspected', None) is not None:
                is_source = os.path.realpath(path) == os.path.realpath(self.network_config.pretrained_lora_path)
                inspected = self._continuation_inspected if is_source else inspect_lora(path)
                load_strict(self.network, inspected)
                extra_weights = None
            else:
                extra_weights = self.network.load_weights(path)
            self.load_training_state_from_metadata(path)
            return extra_weights
        else:
            print_acc("load_weights not implemented for non-network models")
            return None

    def apply_snr(self, seperated_loss, timesteps):
        if self.train_config.learnable_snr_gos:
            # add snr_gamma
            seperated_loss = apply_learnable_snr_gos(seperated_loss, timesteps, self.snr_gos)
        elif self.train_config.snr_gamma is not None and self.train_config.snr_gamma > 0.000001:
            # add snr_gamma
            seperated_loss = apply_snr_weight(seperated_loss, timesteps, self.sd.noise_scheduler, self.train_config.snr_gamma, fixed=True)
        elif self.train_config.min_snr_gamma is not None and self.train_config.min_snr_gamma > 0.000001:
            # add min_snr_gamma
            seperated_loss = apply_snr_weight(seperated_loss, timesteps, self.sd.noise_scheduler, self.train_config.min_snr_gamma)

        return seperated_loss

    def load_lorm(self):
        latest_save_path = self.get_latest_save_path()
        if latest_save_path is not None:
            # hacky way to reload weights for now
            # todo, do this
            state_dict = load_file(latest_save_path, device=self.device)
            self.sd.unet.load_state_dict(state_dict)

            meta = load_metadata_from_safetensors(latest_save_path)
            # if 'training_info' in Orderdict keys
            if 'training_info' in meta and 'step' in meta['training_info']:
                checkpoint_step = meta['training_info']['step']
                if type(checkpoint_step) is not int or checkpoint_step < 0:
                    raise ValueError(f"Invalid checkpoint step metadata in {latest_save_path}")
                self._resume_checkpoint_path = latest_save_path
                self._resume_checkpoint_step = checkpoint_step
                self.step_num = checkpoint_step
                if 'epoch' in meta['training_info']:
                    self.epoch_num = meta['training_info']['epoch']
                if hasattr(self, 'phase_manager'):
                    self.phase_manager.restore_from_training_info(meta['training_info'])
                    self.phase_manager.apply(self.train_config, self.step_num)
                self.start_step = self.step_num
                print_acc(f"Found step {self.step_num} in metadata, starting from there")

    # def get_sigmas(self, timesteps, n_dim=4, dtype=torch.float32):
    #     self.sd.noise_scheduler.set_timesteps(1000, device=self.device_torch)
    #     sigmas = self.sd.noise_scheduler.sigmas.to(device=self.device_torch, dtype=dtype)
    #     schedule_timesteps = self.sd.noise_scheduler.timesteps.to(self.device_torch, )
    #     timesteps = timesteps.to(self.device_torch, )
    #
    #     # step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]
    #     step_indices = [t for t in timesteps]
    #
    #     sigma = sigmas[step_indices].flatten()
    #     while len(sigma.shape) < n_dim:
    #         sigma = sigma.unsqueeze(-1)
    #     return sigma

    def load_additional_training_modules(self, params):
        # override in subclass
        return params

    def get_sigmas(self, timesteps, n_dim=4, dtype=torch.float32):
        sigmas = self.sd.noise_scheduler.sigmas.to(device=self.device, dtype=dtype)
        schedule_timesteps = self.sd.noise_scheduler.timesteps.to(self.device)
        timesteps = timesteps.to(self.device)

        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    def get_optimal_noise(self, latents, dtype=torch.float32):
        batch_num = latents.shape[0]
        chunks = torch.chunk(latents, batch_num, dim=0)
        noise_chunks = []
        for chunk in chunks:
            lowest_loss = 999999999999
            best_noise = None
            for _ in range(self.train_config.optimal_noise_pairing_samples):
                noise = torch.randn_like(chunk, device=chunk.device, dtype=dtype)
                loss = torch.nn.functional.mse_loss(chunk, noise)
                if loss < lowest_loss:
                    lowest_loss = loss
                    best_noise = noise
            noise_chunks.append(best_noise)
        noise = torch.cat(noise_chunks, dim=0)
        return noise

    def get_consistent_noise(self, latents, batch: 'DataLoaderBatchDTO', dtype=torch.float32):
        batch_num = latents.shape[0]
        chunks = torch.chunk(latents, batch_num, dim=0)
        noise_chunks = []
        for idx, chunk in enumerate(chunks):
            # get seed from path
            file_item = batch.file_items[idx]
            img_path = file_item.path
            # add augmentors
            if file_item.flip_x:
                img_path += '_fx'
            if file_item.flip_y:
                img_path += '_fy'
            seed = int(hashlib.md5(img_path.encode()).hexdigest(), 16) & 0xffffffff
            generator = torch.Generator("cpu").manual_seed(seed)
            noise_chunk = torch.randn(chunk.shape, generator=generator).to(chunk.device, dtype=dtype)
            noise_chunks.append(noise_chunk)
        noise = torch.cat(noise_chunks, dim=0).to(dtype=dtype)
        return noise


    def get_noise(
        self,
        latents,
        batch_size,
        dtype=torch.float32,
        batch: 'DataLoaderBatchDTO' = None,
        timestep=None,
    ):
        if self.train_config.optimal_noise_pairing_samples > 1:
            noise = self.get_optimal_noise(latents, dtype=dtype)
        elif self.train_config.force_consistent_noise:
            if batch is None:
                raise ValueError("Batch must be provided for consistent noise")
            noise = self.get_consistent_noise(latents, batch, dtype=dtype)
        else:
            if hasattr(self.sd, 'get_latent_noise_from_latents'):
                noise = self.sd.get_latent_noise_from_latents(
                    latents,
                    noise_offset=self.train_config.noise_offset
                ).to(self.device_torch, dtype=dtype)
            else:
                # get noise
                noise = self.sd.get_latent_noise(
                    height=latents.shape[2],
                    width=latents.shape[3],
                    num_channels=latents.shape[1],
                    batch_size=batch_size,
                    noise_offset=self.train_config.noise_offset,
                ).to(self.device_torch, dtype=dtype)

        if self.train_config.blended_blur_noise:
            noise = get_blended_blur_noise(
                latents, noise, timestep
            )

        return noise

    def prepare_training_prompts(self, batch: 'DataLoaderBatchDTO'):
        prompts = batch.get_caption_list()
        file_items = list(batch.file_items)
        is_reg_list = batch.get_is_reg_list()

        if self.train_config.short_and_long_captions and not any(is_reg_list):
            # dont do this with regs. No point

            # double batch and add short captions to the end
            prompts = prompts + batch.get_caption_short_list()
            is_reg_list = is_reg_list + is_reg_list
            file_items = file_items + file_items
        if self.model_config.refiner_name_or_path is not None and self.train_config.train_unet:
            prompts = prompts + prompts
            is_reg_list = is_reg_list + is_reg_list
            file_items = file_items + file_items

        conditioned_prompts = []

        for prompt, is_reg, item in zip(prompts, is_reg_list, file_items):
            if item.role == 'source_preservation':
                conditioned_prompts.append(prompt)
                continue

            # make sure the embedding is in the prompts
            if self.embedding is not None:
                prompt = self.embedding.inject_embedding_to_prompt(
                    prompt,
                    expand_token=True,
                    add_if_not_present=not is_reg,
                )

            if self.adapter and isinstance(self.adapter, ClipVisionAdapter):
                prompt = self.adapter.inject_trigger_into_prompt(
                    prompt,
                    expand_token=True,
                    add_if_not_present=not is_reg,
                )

            # A dataset override replaces the global trigger for this row.
            if item.trigger_word is not None:
                prompt = self.sd.inject_trigger_into_prompt(
                    prompt,
                    trigger=item.trigger_word,
                    add_if_not_present=item.add_trigger_if_missing,
                )

            if not is_reg and self.train_config.prompt_saturation_chance > 0.0:
                # do random prompt saturation by expanding the prompt to hit at least 77 tokens
                if random.random() < self.train_config.prompt_saturation_chance:
                    est_num_tokens = len(prompt.split(' '))
                    if est_num_tokens < 77:
                        num_repeats = int(77 / est_num_tokens) + 1
                        prompt = ', '.join([prompt] * num_repeats)

            conditioned_prompts.append(prompt)
        return conditioned_prompts

    def process_general_training_batch(self, batch: 'DataLoaderBatchDTO'):
        with torch.no_grad():
            with self.timer('prepare_prompt'):
                conditioned_prompts = self.prepare_training_prompts(batch)
                do_double = self.train_config.short_and_long_captions and not any(batch.get_is_reg_list())

            with self.timer('prepare_latents'):
                dtype = get_torch_dtype(self.train_config.dtype)
                imgs = None
                is_reg = any(batch.get_is_reg_list())
                if batch.tensor is not None:
                    imgs = batch.tensor
                    # Preserve waveform precision before the audio encoder.
                    input_dtype = torch.float32 if getattr(self.sd, 'is_audio_model', False) else dtype
                    imgs = imgs.to(self.device_torch, dtype=input_dtype)
                    # dont adjust for regs.
                    if self.train_config.img_multiplier is not None and not is_reg:
                        # do it ad contrast
                        imgs = reduce_contrast(imgs, self.train_config.img_multiplier)
                if batch.latents is not None:
                    latents = batch.latents.to(self.device_torch, dtype=dtype)
                    batch.latents = latents
                else:
                    # normalize to
                    if self.train_config.standardize_images:
                        if self.sd.is_xl or self.sd.is_vega or self.sd.is_ssd:
                            target_mean_list = [0.0002, -0.1034, -0.1879]
                            target_std_list = [0.5436, 0.5116, 0.5033]
                        else:
                            target_mean_list = [-0.0739, -0.1597, -0.2380]
                            target_std_list = [0.5623, 0.5295, 0.5347]
                        # Mean: tensor([-0.0739, -0.1597, -0.2380])
                        # Standard Deviation: tensor([0.5623, 0.5295, 0.5347])
                        imgs_channel_mean = imgs.mean(dim=(2, 3), keepdim=True)
                        imgs_channel_std = imgs.std(dim=(2, 3), keepdim=True)
                        imgs = (imgs - imgs_channel_mean) / imgs_channel_std
                        target_mean = torch.tensor(target_mean_list, device=self.device_torch, dtype=dtype)
                        target_std = torch.tensor(target_std_list, device=self.device_torch, dtype=dtype)
                        # expand them to match dim
                        target_mean = target_mean.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                        target_std = target_std.unsqueeze(0).unsqueeze(2).unsqueeze(3)

                        imgs = imgs * target_std + target_mean
                        batch.tensor = imgs

                        # show_tensors(imgs, 'imgs')

                    latents = self.sd.encode_images(imgs)
                    batch.latents = latents

                if batch.unconditional_tensor is not None and batch.unconditional_latents is None:
                    unconditional_imgs = batch.unconditional_tensor
                    unconditional_imgs = unconditional_imgs.to(self.device_torch, dtype=dtype)
                    unconditional_latents = self.sd.encode_images(unconditional_imgs)
                    batch.unconditional_latents = unconditional_latents

                unaugmented_latents = None
                if self.train_config.loss_target == 'differential_noise':
                    # we determine noise from the differential of the latents
                    unaugmented_latents = self.sd.encode_images(batch.unaugmented_tensor)

            with self.timer('prepare_scheduler'):

                batch_size = len(batch.file_items)
                min_noise_steps = self.train_config.min_denoising_steps
                max_noise_steps = self.train_config.max_denoising_steps
                if self.model_config.refiner_name_or_path is not None:
                    # if we are not training the unet, then we are only doing refiner and do not need to double up
                    if self.train_config.train_unet:
                        max_noise_steps = round(self.train_config.max_denoising_steps * self.model_config.refiner_start_at)
                        do_double = True
                    else:
                        min_noise_steps = round(self.train_config.max_denoising_steps * self.model_config.refiner_start_at)
                        do_double = False

                num_train_timesteps = self.train_config.num_train_timesteps
                flowmatch_patch_size = 1

                if self.train_config.noise_scheduler in ['custom_lcm']:
                    # we store this value on our custom one
                    self.sd.noise_scheduler.set_timesteps(
                        self.sd.noise_scheduler.train_timesteps, device=self.device_torch
                    )
                elif self.train_config.noise_scheduler in ['lcm']:
                    self.sd.noise_scheduler.set_timesteps(
                        num_train_timesteps, device=self.device_torch, original_inference_steps=num_train_timesteps
                    )
                elif self.train_config.noise_scheduler == 'flowmatch':
                    linear_timesteps = any([
                        self.train_config.linear_timesteps,
                        self.train_config.linear_timesteps2,
                        self.train_config.timestep_type == 'linear',
                        self.train_config.timestep_type == 'i1_lognorm',
                        self.train_config.timestep_type in ['one_step', 'two_step', 'four_step', 'eight_step'],
                    ])

                    timestep_type = 'linear' if linear_timesteps else None
                    if timestep_type is None:
                        timestep_type = self.train_config.timestep_type

                    if self.train_config.timestep_type == 'next_sample':
                        # simulate a sample
                        num_train_timesteps = self.train_config.next_sample_timesteps
                        timestep_type = 'shift'

                    if self.sd.is_flux or 'flex' in self.sd.arch:
                        # flux is a patch size of 1, but latents are divided by 2, so we need to double it
                        flowmatch_patch_size = 2
                    elif hasattr(self.sd.unet, 'config') and hasattr(self.sd.unet.config, 'patch_size'):
                        flowmatch_patch_size = self.sd.unet.config.patch_size

                    self.sd.noise_scheduler.set_train_timesteps(
                        num_train_timesteps,
                        device=self.device_torch,
                        timestep_type=timestep_type,
                        latents=latents,
                        patch_size=flowmatch_patch_size,
                    )
                else:
                    self.sd.noise_scheduler.set_timesteps(
                        num_train_timesteps, device=self.device_torch
                    )
            if self.sd.is_multistage:
                with self.timer('adjust_multistage_timesteps'):
                    # get our current sample range
                    boundaries = [1] + self.sd.multistage_boundaries
                    boundary_max, boundary_min = boundaries[self.current_boundary_index], boundaries[self.current_boundary_index + 1]
                    asc_timesteps = torch.flip(self.sd.noise_scheduler.timesteps, dims=[0])
                    lo = len(asc_timesteps) - torch.searchsorted(asc_timesteps, torch.tensor(boundary_max * 1000, device=asc_timesteps.device), right=False)
                    hi = len(asc_timesteps) - torch.searchsorted(asc_timesteps, torch.tensor(boundary_min * 1000, device=asc_timesteps.device), right=True)
                    first_idx = (lo - 1).item() if hi > lo else 0
                    last_idx  = (hi - 1).item() if hi > lo else 999
                    min_noise_steps = first_idx
                    max_noise_steps = last_idx

            # clip min max indicies
            min_noise_steps = max(min_noise_steps, 0)
            max_noise_steps = min(max_noise_steps, num_train_timesteps - 1)


            direct_timesteps = None
            with self.timer('prepare_timesteps_indices'):

                content_or_style = self.train_config.content_or_style
                if is_reg:
                    content_or_style = self.train_config.content_or_style_reg

                if getattr(self.sd.noise_scheduler, 'fixed_train_sigmas', None) is not None:
                    # Distilled heads own these exact sigmas, including when a
                    # legacy job selected a continuous or coarse timestep mode.
                    timestep_indices = torch.randint(
                        0, len(self.sd.noise_scheduler.timesteps), (batch_size,),
                        device=self.device_torch, dtype=torch.long,
                    )
                elif self.train_config.noise_scheduler == 'flowmatch' and self.train_config.timestep_type == 'shifted_logit_normal':
                    sampler = getattr(self.sd.noise_scheduler, 'sample_shifted_logit_normal_timesteps', None)
                    if sampler is None:
                        raise ValueError("shifted_logit_normal timestep sampling requires a flowmatch scheduler that supports it")

                    min_allowed_timestep = self.sd.noise_scheduler.timesteps[max_noise_steps]
                    max_allowed_timestep = self.sd.noise_scheduler.timesteps[min_noise_steps]
                    seq_length = None
                    if hasattr(self.sd, 'get_latent_sequence_length'):
                        seq_length = self.sd.get_latent_sequence_length(latents)

                    direct_timesteps = sampler(
                        batch_size=batch_size,
                        device=self.device_torch,
                        latents=latents,
                        patch_size=flowmatch_patch_size,
                        seq_length=seq_length,
                        min_timestep=min_allowed_timestep,
                        max_timestep=max_allowed_timestep,
                        dtype=torch.float32,
                    ).to(self.device_torch)
                    timestep_indices = self.sd.noise_scheduler.get_nearest_timestep_indices(
                        direct_timesteps
                    )
                elif self.train_config.timestep_type in ['two_step', 'four_step', 'eight_step']:
                    if self.train_config.timestep_type == 'two_step':
                        indice_choices = [0, 499]
                    elif self.train_config.timestep_type == 'four_step':
                        indice_choices = [0, 250, 500, 750]
                    else:  # The outer guard restricts this to eight_step.
                        indice_choices = [0, 125, 250, 375, 500, 625, 750, 875]
                    timestep_indices = torch.tensor(random.choices(indice_choices, k=batch_size), device=self.device_torch)
                    timestep_indices = timestep_indices.long()
                elif self.train_config.timestep_type == 'next_sample':
                    timestep_indices = torch.randint(
                            0,
                            num_train_timesteps - 2, # -1 for 0 idx, -1 so we can step
                            (batch_size,),
                            device=self.device_torch
                        )
                    timestep_indices = timestep_indices.long()
                elif self.train_config.timestep_type == 'one_step':
                    timestep_indices = torch.zeros((batch_size,), device=self.device_torch, dtype=torch.long)
                elif self.train_config.timestep_type == 'i1_lognorm':
                    t = torch.sigmoid(torch.randn((batch_size,), device=self.device_torch))
                    shift = 0.3
                    t = (shift * t) / (1.0 + (shift - 1.0) * t)
                    timestep_indices = ((1.0 - t) * (num_train_timesteps - 1)).long()
                    timestep_indices = timestep_indices.clamp(min_noise_steps, max_noise_steps)
                elif content_or_style in ['style', 'content']:
                    # this is from diffusers training code
                    # Cubic sampling for favoring later or earlier timesteps
                    # For more details about why cubic sampling is used for content / structure,
                    # refer to section 3.4 of https://arxiv.org/abs/2302.08453

                    # for content / structure, it is best to favor earlier timesteps
                    # for style, it is best to favor later timesteps

                    orig_timesteps = torch.rand((batch_size,), device=latents.device)

                    if content_or_style == 'content':
                        timestep_indices = orig_timesteps ** 3 * self.train_config.num_train_timesteps
                    elif content_or_style == 'style':
                        timestep_indices = (1 - orig_timesteps ** 3) * self.train_config.num_train_timesteps

                    timestep_indices = value_map(
                        timestep_indices,
                        0,
                        self.train_config.num_train_timesteps - 1,
                        min_noise_steps,
                        max_noise_steps
                    )
                    timestep_indices = timestep_indices.long().clamp(
                        min_noise_steps,
                        max_noise_steps
                    )

                elif content_or_style == 'balanced':
                    if min_noise_steps == max_noise_steps:
                        timestep_indices = torch.ones((batch_size,), device=self.device_torch) * min_noise_steps
                    else:
                        # todo, some schedulers use indices, otheres use timesteps. Not sure what to do here
                        min_idx = min_noise_steps + 1
                        max_idx = max_noise_steps - 1
                        if self.train_config.noise_scheduler == 'flowmatch':
                            # flowmatch uses indices, so we need to use indices
                            min_idx = min_noise_steps
                            max_idx = max_noise_steps
                        timestep_indices = torch.randint(
                            min_idx,
                            max_idx,
                            (batch_size,),
                            device=self.device_torch
                        )
                    timestep_indices = timestep_indices.long()
                else:
                    raise ValueError(f"Unknown content_or_style {content_or_style}")
                if self.train_config.first_timestep_chance > 0.0 and (not self.sd.is_multistage or min_noise_steps == 0):
                    from toolkit.samplers.custom_flowmatch_sampler import force_first_timestep_indices
                    # One shared draw must update both representations. Continuous
                    # timesteps otherwise bypass the forced index below. Do not
                    # send full-noise samples to a low-noise multistage expert.
                    force_first = force_first_timestep_indices(
                        torch.ones_like(timestep_indices), self.train_config.first_timestep_chance
                    ) == 0
                    timestep_indices = torch.where(force_first, 0, timestep_indices)
                    if direct_timesteps is not None:
                        direct_timesteps = torch.where(
                            force_first, self.sd.noise_scheduler.timesteps[0], direct_timesteps
                        )
            with self.timer('convert_timestep_indices_to_timesteps'):
                # convert the timestep_indices to a timestep
                if direct_timesteps is not None:
                    timesteps = direct_timesteps.to(self.device_torch)
                else:
                    timesteps = self.sd.noise_scheduler.timesteps[timestep_indices.long()]
                if callable(getattr(self, '_record_monitor_metric', None)):
                    self._record_monitor_metric('train/batch_size', batch_size)
                    self._record_monitor_metric('train/effective_batch_size', batch_size * max(1, int(self.train_config.gradient_accumulation)))
                    self._record_monitor_metric('train/timestep_index_mean', timestep_indices.float().mean())
                    self._record_monitor_metric('train/timestep_index_min', timestep_indices.float().min())
                    self._record_monitor_metric('train/timestep_index_max', timestep_indices.float().max())
                    self._record_monitor_metric('train/timestep_mean', timesteps.float().mean())
                    self._record_monitor_metric('train/timestep_min', timesteps.float().min())
                    self._record_monitor_metric('train/timestep_max', timesteps.float().max())
                    self._record_monitor_metric('train/sigma_mean', (timesteps.float() / 1000.0).mean())
                    self._record_monitor_metric('train/sigma_min', (timesteps.float() / 1000.0).min())
                    self._record_monitor_metric('train/sigma_max', (timesteps.float() / 1000.0).max())

            with self.timer('prepare_noise'):
                # get noise
                noise = self.get_noise(latents, batch_size, dtype=dtype, batch=batch, timestep=timesteps)

                # add dynamic noise offset. Dynamic noise is offsetting the noise to the same channelwise mean as the latents
                # this will negate any noise offsets
                if self.train_config.dynamic_noise_offset and not is_reg:
                    latents_channel_mean = latents.mean(dim=(2, 3), keepdim=True) / 2
                    # subtract channel mean to that we compensate for the mean of the latents on the noise offset per channel
                    noise = noise + latents_channel_mean

                if self.train_config.loss_target == 'differential_noise':
                    differential = latents - unaugmented_latents
                    # add noise to differential
                    # noise = noise + differential
                    noise = noise + (differential * 0.5)
                    # noise = value_map(differential, 0, torch.abs(differential).max(), 0, torch.abs(noise).max())
                    latents = unaugmented_latents

                noise_multiplier = self.train_config.noise_multiplier

                s = (noise.shape[0], noise.shape[1], 1, 1)
                if len(noise.shape) == 5:
                    # if we have a 5d tensor, then we need to do it on a per batch item, per channel basis, per frame
                    s = (noise.shape[0], noise.shape[1], noise.shape[2], 1, 1)

                noise = noise * noise_multiplier

                if self.train_config.do_signal_correction_noise:
                    batch_noise = latents.clone().to(noise.device, dtype=noise.dtype)
                    scn_scale = torch.randn(
                        batch_noise.shape[0], batch_noise.shape[1], 1, 1,
                        device=batch_noise.device,
                        dtype=batch_noise.dtype
                    ) * self.train_config.signal_correction_noise_scale
                    batch_noise = batch_noise * scn_scale
                    noise = noise + batch_noise

                if self.train_config.do_batch_noise_correction:
                    if latents.shape[0] == 1:
                        # if we only have a batch size of 1, then we cant do batch noise correction, so we skip it
                        print_acc("Skipping batch noise correction because batch size is 1, increase batch size and num_repeats to use this feature")
                    else:
                        # shuffle tensors ensuring that no tensor is in the same position as before
                        batch_noise = latents.clone().roll(shifts=torch.randint(1, latents.shape[0], (1,)).item(), dims=0).to(noise.device, dtype=noise.dtype)
                        batch_noise_scale = torch.randn(
                            batch_noise.shape[0], batch_noise.shape[1], 1, 1,
                            device=batch_noise.device,
                            dtype=batch_noise.dtype
                        ) * self.train_config.batch_noise_correction_scale
                        batch_noise = batch_noise * batch_noise_scale
                        noise = noise + batch_noise

                if self.train_config.random_noise_shift > 0.0:
                    # get random noise -1 to 1
                    noise_shift = torch.randn(
                        s,
                        device=noise.device,
                        dtype=noise.dtype
                    ) * self.train_config.random_noise_shift
                    # add to noise
                    noise += noise_shift

                if self.train_config.random_noise_multiplier > 0.0:
                    sigma = self.train_config.random_noise_multiplier
                    noise_multiplier = torch.exp(torch.randn(s, device=noise.device, dtype=noise.dtype) * sigma)
                    noise = noise * noise_multiplier
            with self.timer('make_noisy_latents'):

                # handle adaptive scaling mased on std
                if self.train_config.adaptive_scaling_factor:
                    std = latents.std(dim=(2, 3), keepdim=True)
                    latents = latents * (1 / (std + 1e-6))

                if self.train_config.do_blank_stabilization:
                    # zero out latents with blank prompts
                    blank_latent = torch.zeros_like(latents)
                    for i, prompt in enumerate(conditioned_prompts):
                        if prompt.strip() == '':
                            latents[i] = blank_latent[i]

                batch.latents = latents

                # normalize latents to a mean of 0 and an std of 1
                # mean_zero_latents = latents - latents.mean()
                # latents = mean_zero_latents / mean_zero_latents.std()

                noisy_latents = self.sd.add_noise(latents, noise, timesteps)

                if callable(getattr(self, '_record_tensor_stats', None)):
                    self._record_tensor_stats('train/latents', latents)
                    self._record_tensor_stats('train/noise', noise)
                    self._record_tensor_stats('train/noisy_latents', noisy_latents)

                # determine scaled noise
                # todo do we need to scale this or does it always predict full intensity
                # noise = noisy_latents - latents

                # https://github.com/huggingface/diffusers/blob/324d18fba23f6c9d7475b0ff7c777685f7128d40/examples/t2i_adapter/train_t2i_adapter_sdxl.py#L1170C17-L1171C77
                if self.train_config.loss_target == 'source' or self.train_config.loss_target == 'unaugmented':
                    sigmas = self.get_sigmas(timesteps, len(noisy_latents.shape), noisy_latents.dtype)
                    # add it to the batch
                    batch.sigmas = sigmas
                    # todo is this for sdxl? find out where this came from originally
                    # noisy_latents = noisy_latents / ((sigmas ** 2 + 1) ** 0.5)

            def double_up_tensor(tensor: torch.Tensor):
                if tensor is None:
                    return None
                return torch.cat([tensor, tensor], dim=0)

            if do_double:
                if self.model_config.refiner_name_or_path:
                    # apply refiner double up
                    refiner_timesteps = torch.randint(
                        max_noise_steps,
                        self.train_config.max_denoising_steps,
                        (batch_size,),
                        device=self.device_torch
                    )
                    refiner_timesteps = refiner_timesteps.long()
                    # add our new timesteps on to end
                    timesteps = torch.cat([timesteps, refiner_timesteps], dim=0)

                    refiner_noisy_latents = self.sd.noise_scheduler.add_noise(latents, noise, refiner_timesteps)
                    noisy_latents = torch.cat([noisy_latents, refiner_noisy_latents], dim=0)

                else:
                    # just double it
                    noisy_latents = double_up_tensor(noisy_latents)
                    timesteps = double_up_tensor(timesteps)

                noise = double_up_tensor(noise)
                # prompts are already updated above
                imgs = double_up_tensor(imgs)
                batch.mask_tensor = double_up_tensor(batch.mask_tensor)
                batch.control_tensor = double_up_tensor(batch.control_tensor)

            noisy_latent_multiplier = self.train_config.noisy_latent_multiplier

            if noisy_latent_multiplier != 1.0:
                noisy_latents = noisy_latents * noisy_latent_multiplier

            # remove grads for these
            noisy_latents.requires_grad = False
            noisy_latents = noisy_latents.detach()
            noise.requires_grad = False
            noise = noise.detach()

        return noisy_latents, noise, timesteps, conditioned_prompts, imgs

    def setup_adapter(self):
        # t2i adapter
        is_t2i = self.adapter_config.type == 't2i'
        is_control_net = self.adapter_config.type == 'control_net'
        if self.adapter_config.type == 't2i':
            suffix = 't2i'
        elif self.adapter_config.type == 'control_net':
            suffix = 'cn'
        elif self.adapter_config.type == 'clip':
            suffix = 'clip'
        elif self.adapter_config.type == 'reference':
            suffix = 'ref'
        elif self.adapter_config.type.startswith('ip'):
            suffix = 'ip'
        else:
            suffix = 'adapter'
        adapter_name = self.job.name
        if self.network_config is not None:
            adapter_name = f"{adapter_name}_{suffix}"
        latest_save_path = self.get_latest_save_path(adapter_name)

        if latest_save_path is not None and not self.adapter_config.train:
            # the save path is for something else since we are not training
            latest_save_path = self.adapter_config.name_or_path

        dtype = get_torch_dtype(self.train_config.dtype)
        if is_t2i:
            # if we do not have a last save path and we have a name_or_path,
            # load from that
            if latest_save_path is None and self.adapter_config.name_or_path is not None:
                self.adapter = T2IAdapter.from_pretrained(
                    self.adapter_config.name_or_path,
                    torch_dtype=get_torch_dtype(self.train_config.dtype),
                    varient="fp16",
                    # use_safetensors=True,
                )
            else:
                self.adapter = T2IAdapter(
                    in_channels=self.adapter_config.in_channels,
                    channels=self.adapter_config.channels,
                    num_res_blocks=self.adapter_config.num_res_blocks,
                    downscale_factor=self.adapter_config.downscale_factor,
                    adapter_type=self.adapter_config.adapter_type,
                )
        elif is_control_net:
            if self.adapter_config.name_or_path is None:
                raise ValueError("ControlNet requires a name_or_path to load from currently")
            load_from_path = self.adapter_config.name_or_path
            if latest_save_path is not None:
                load_from_path = latest_save_path
            self.adapter = ControlNetModel.from_pretrained(
                load_from_path,
                torch_dtype=get_torch_dtype(self.train_config.dtype),
            )
        elif self.adapter_config.type == 'clip':
            self.adapter = ClipVisionAdapter(
                sd=self.sd,
                adapter_config=self.adapter_config,
            )
        elif self.adapter_config.type == 'reference':
            self.adapter = ReferenceAdapter(
                sd=self.sd,
                adapter_config=self.adapter_config,
            )
        elif self.adapter_config.type.startswith('ip'):
            self.adapter = IPAdapter(
                sd=self.sd,
                adapter_config=self.adapter_config,
            )
            if self.train_config.gradient_checkpointing:
                self.adapter.enable_gradient_checkpointing()
        else:
            self.adapter = CustomAdapter(
                sd=self.sd,
                adapter_config=self.adapter_config,
                train_config=self.train_config,
            )
        self.adapter.to(self.device_torch, dtype=dtype)
        if latest_save_path is not None and not is_control_net:
            # load adapter from path
            print_acc(f"Loading adapter from {latest_save_path}")
            if is_t2i:
                loaded_state_dict = load_t2i_model(
                    latest_save_path,
                    self.device,
                    dtype=dtype
                )
                self.adapter.load_state_dict(loaded_state_dict)
            elif self.adapter_config.type.startswith('ip'):
                # ip adapter
                loaded_state_dict = load_ip_adapter_model(
                    latest_save_path,
                    self.device,
                    dtype=dtype,
                    direct_load=self.adapter_config.train_only_image_encoder
                )
                self.adapter.load_state_dict(loaded_state_dict)
            else:
                # custom adapter
                loaded_state_dict = load_custom_adapter_model(
                    latest_save_path,
                    self.device,
                    dtype=dtype
                )
                self.adapter.load_state_dict(loaded_state_dict)
        if latest_save_path is not None and self.adapter_config.train:
            self.load_training_state_from_metadata(latest_save_path)
        # set trainable params
        self.sd.adapter = self.adapter

    def mark_param_group_phase_lr(self, group, lr_key='lr'):
        if not isinstance(group, dict):
            return
        base_lr = float(getattr(self.train_config, lr_key, self.train_config.lr) or 0.0)
        current_lr = float(group.get('lr', base_lr))
        group['_phase_lr_key'] = lr_key
        group['_phase_lr_scale'] = current_lr / base_lr if base_lr != 0.0 else 1.0

    def finalize_phase_param_groups(self):
        for group in self.params:
            if isinstance(group, dict) and '_phase_lr_key' not in group:
                self.mark_param_group_phase_lr(group, 'lr')
        self.sync_phase_param_group_lrs()

    def sync_phase_param_group_lrs(self):
        for group in self.params:
            if not isinstance(group, dict):
                continue
            lr_key = group.get('_phase_lr_key', 'lr')
            scale = float(group.get('_phase_lr_scale', 1.0))
            base_lr = float(getattr(self.train_config, lr_key, self.train_config.lr) or 0.0)
            group['lr'] = base_lr * scale
            # A fresh phase scheduler must start from this phase's rate, not
            # the initial_lr retained on the previous optimizer's shared groups.
            if 'initial_lr' in group:
                group['initial_lr'] = group['lr']

    def _guard_chunked_optimizer_step(self, optimizer, optimizer_type):
        if optimizer_type == "adafactor" and getattr(optimizer, "chunk_size", 0):
            def mark_update_started(_optimizer, _args, _kwargs):
                # Mark the actual step, even when Accelerate wraps the optimizer.
                self._chunked_optimizer_update_started = True

            optimizer.register_step_pre_hook(mark_update_started)

    def setup_optimizer(self, load_existing_state=True):
        optimizer_type = self.train_config.optimizer.lower()
        self.sync_phase_param_group_lrs()

        # esure params require grad
        self.ensure_params_requires_grad(force=True)
        optimizer = get_optimizer(self.params, optimizer_type, learning_rate=self.train_config.lr,
                                  optimizer_params=self.train_config.optimizer_params)
        self.optimizer = optimizer
        self._guard_chunked_optimizer_step(optimizer, optimizer_type)

        # set it to do paramiter swapping
        if self.train_config.do_paramiter_swapping:
            # only works for adafactor, but it should have thrown an error prior to this otherwise
            self.optimizer.enable_paramiter_swapping(self.train_config.paramiter_swapping_factor)

        if load_existing_state:
            self.load_optimizer_state()

    def load_optimizer_state(self):
        optimizer_state_filename = 'optimizer.pt'
        optimizer_state_file_path = os.path.join(self.save_root, optimizer_state_filename)
        generation = generation_for_path(self._resume_checkpoint_path) if self._resume_checkpoint_path else None
        if generation is not None:
            optimizer_state_file_path = generation.optimizer
            if optimizer_state_file_path is None:
                print_acc("Checkpoint has no optimizer state; resume starts with a fresh optimizer")
                return
        if not os.path.exists(optimizer_state_file_path):
            return

        previous_lrs = []
        for group in self.optimizer.param_groups:
            previous_lrs.append(group['lr'])

        load_optimizer = True
        if self.network is not None:
            if self.network.did_change_weights:
                # do not load optimizer if the network changed, it will result in
                # a double state that will oom.
                load_optimizer = False

        if load_optimizer:
            if self._resume_checkpoint_step is None:
                print_acc(
                    "Skipping optimizer state because no model checkpoint step "
                    "was loaded from metadata"
                )
            else:
                try:
                    print_acc(f"Loading optimizer state from {optimizer_state_file_path}")
                    optimizer_state_dict, adapter_resume_state, ema_resume_state, trainer_resume_state = load_optimizer_checkpoint_for_resume(
                        optimizer_state_file_path,
                        expected_step=self._resume_checkpoint_step,
                        checkpoint_path=self._resume_checkpoint_path,
                        include_ema_state=True,
                        checkpoint_paths=generation.model_files if generation is not None else None,
                        include_trainer_state=True,
                    )
                    self._validate_ema_resume_state(ema_resume_state)
                    if self.network is not None:
                        self.network.restore_optimizer_resume_state(adapter_resume_state)
                    elif adapter_resume_state is not None:
                        raise OptimizerCheckpointValidationError(
                            "Optimizer checkpoint requires an adapter network"
                        )
                    self.optimizer.load_state_dict(optimizer_state_dict)
                    self._pending_training_resume_state = trainer_resume_state
                    if ema_resume_state is not None:
                        with torch.no_grad():
                            for parameter, saved in zip(self._ema_parameters(), ema_resume_state['parameters']):
                                parameter.copy_(saved)
                        self._pending_ema_resume_state = ema_resume_state
                    del optimizer_state_dict, adapter_resume_state
                    flush()
                except OptimizerCheckpointValidationError as error:
                    if generation is not None:
                        raise InvalidCheckpointError(f"Committed optimizer state is incompatible: {error}") from error
                    print_acc(f"Skipping incompatible optimizer state from {optimizer_state_file_path}")
                    print_acc(error)
                except Exception as error:
                    if generation is not None:
                        raise InvalidCheckpointError(f"Committed optimizer state could not be restored: {error}") from error
                    print_acc(f"Failed to load optimizer state from {optimizer_state_file_path}")
                    print_acc(error)

        # update the optimizer LR from the params
        print_acc('Updating optimizer LR from params')
        if len(previous_lrs) > 0:
            for i, group in enumerate(self.optimizer.param_groups):
                group['lr'] = previous_lrs[i]
                group['initial_lr'] = previous_lrs[i]

    def setup_lr_scheduler(self):
        lr_scheduler_params = copy.deepcopy(self.train_config.lr_scheduler_params)

        # make sure it had bare minimum
        if self.phase_manager.enabled:
            if 'max_iterations' not in lr_scheduler_params and 'total_iters' not in lr_scheduler_params:
                lr_scheduler_params['total_iters'] = self.phase_manager.current_phase_scheduler_steps(
                    self.train_config.steps
                )
        elif 'max_iterations' not in lr_scheduler_params:
            lr_scheduler_params['total_iters'] = self.train_config.steps

        lr_scheduler = get_lr_scheduler(
            self.train_config.lr_scheduler,
            self.optimizer,
            **lr_scheduler_params
        )
        self.lr_scheduler = lr_scheduler

    @staticmethod
    def _get_validation_module_device(module):
        module_device = getattr(module, 'device', None)
        if module_device is not None:
            return torch.device(module_device)
        try:
            return next(module.parameters()).device
        except (AttributeError, StopIteration):
            return torch.device('cpu')

    def setup_validation(self):
        """Cache deterministic validation inputs before VAE/TE unloading."""
        self._validation_cache = None
        val_config = self.train_config.validation_config
        if val_config is None:
            return

        validation_items = []
        for item in val_config.validation_items:
            if not item.image_path:
                print_acc("Skipping validation item with no image")
                continue
            if not os.path.isfile(item.image_path):
                print_acc(
                    f"Skipping validation item, image not found: {item.image_path}"
                )
                continue
            validation_items.append(item)

        if not validation_items:
            print_acc(
                "Validation config has no valid validation_items, "
                "skipping validation"
            )
            return
        if not val_config.validation_sigmas:
            print_acc(
                "Validation config has no validation_sigmas, skipping validation"
            )
            return

        print_acc(
            f"Caching validation latents and embeddings for "
            f"{len(validation_items)} images"
        )
        device = self.device_torch
        dtype = get_torch_dtype(self.train_config.dtype)
        resolution = val_config.resolution
        divisibility = self.sd.get_bucket_divisibility()

        image_list = []
        prompt_list = []
        bicubic_resampling = getattr(Image, 'Resampling', Image).BICUBIC
        for item in validation_items:
            with Image.open(item.image_path) as source_image:
                image = ImageOps.exif_transpose(source_image).convert(
                    'RGBA' if getattr(self.sd, 'preserve_image_alpha', False) else 'RGB'
                )
            bucket = get_bucket_for_image_size(
                image.width,
                image.height,
                resolution=resolution,
                divisibility=divisibility,
            )
            image = image.resize(
                (bucket['width'], bucket['height']),
                bicubic_resampling,
            )
            image_list.append(transforms.ToTensor()(image) * 2.0 - 1.0)

            prompt = item.prompt
            if self.trigger_word is not None:
                prompt = self.sd.inject_trigger_into_prompt(
                    prompt,
                    trigger=self.trigger_word,
                    add_if_not_present=False,
                )
            prompt_list.append(prompt)

        text_encoder = self.sd.text_encoder
        if isinstance(text_encoder, list):
            text_encoders = [encoder for encoder in text_encoder if encoder is not None]
        elif text_encoder is None:
            text_encoders = []
        else:
            text_encoders = [text_encoder]
        original_te_devices = [
            self._get_validation_module_device(encoder)
            for encoder in text_encoders
        ]

        vae = self.sd.vae
        original_vae_device = self._get_validation_module_device(vae)
        fork_devices = [device] if device.type == 'cuda' else []
        latent_list = []
        embeds_list = []
        with torch.no_grad(), torch.random.fork_rng(devices=fork_devices):
            try:
                if text_encoders:
                    self.sd.text_encoder_to(device)
                embeds_list = [
                    self.sd.encode_prompt([prompt])
                    .to('cpu', dtype=torch.float32)
                    .detach()
                    for prompt in prompt_list
                ]
            finally:
                for encoder, original_device in zip(
                    text_encoders, original_te_devices
                ):
                    encoder.to(original_device)

            # Keep VAE sampling deterministic without changing the caller's
            # RNG state. Different buckets are encoded independently.
            torch.manual_seed(42)
            try:
                latent_list = [
                    self.sd.encode_images(
                        [image],
                        device=device,
                        dtype=dtype,
                    ).to('cpu', dtype=torch.float32)
                    for image in image_list
                ]
            finally:
                vae.to(original_vae_device)

        noise_list = []
        for index, latent in enumerate(latent_list):
            generator = torch.Generator(device='cpu').manual_seed(42 + index)
            noise_list.append(
                torch.randn(
                    latent.shape,
                    generator=generator,
                    dtype=torch.float32,
                )
            )

        self._validation_cache = {
            'latents': latent_list,
            'noise': noise_list,
            'embeds': embeds_list,
        }
        flush()

    def _should_validate_step(self):
        val_config = self.train_config.validation_config
        if val_config is None or self._validation_cache is None:
            return False
        if self.step_num == self.start_step:
            return True
        cadence = val_config.validate_every_n_steps
        return bool(cadence and self.step_num % cadence == 0)

    def _publish_validation_logs(self, additional_logs):
        """Publish validation metrics independently of periodic train logs."""
        validation_logs = OrderedDict(
            (key, value)
            for key, value in additional_logs.items()
            if key == 'val/loss'
        )
        if validation_logs and self.accelerator.is_main_process:
            self.logger.log(validation_logs)
        return OrderedDict(
            (key, value)
            for key, value in additional_logs.items()
            if key not in validation_logs
        )

    def validate(self):
        val_config = self.train_config.validation_config
        if (
            val_config is None
            or self._validation_cache is None
        ):
            return

        sigmas = val_config.validation_sigmas
        if not sigmas:
            return

        device = self.device_torch
        dtype = get_torch_dtype(self.train_config.dtype)
        cache = self._validation_cache
        model = self.sd.get_model_to_train()
        was_model_training = model.training

        network = self.network if self.network is not None else BlankNetwork()
        original_multiplier = network.multiplier
        original_network_active = getattr(network, 'is_active', None)
        was_network_training = getattr(network, 'training', None)

        try:
            model.eval()
            if was_network_training is not None:
                network.eval()
            network.multiplier = 1.0
            with torch.no_grad(), network:
                if self.sd.is_flow_matching:
                    timestep_values = [
                        sigma * 1000.0 for sigma in sigmas
                    ]
                else:
                    num_train_timesteps = (
                        self.sd.noise_scheduler.config.num_train_timesteps
                    )
                    timestep_values = [
                        min(
                            int(round(sigma * num_train_timesteps)),
                            num_train_timesteps - 1,
                        )
                        for sigma in sigmas
                    ]
                timesteps = torch.tensor(timestep_values, device=device)

                losses = []
                for latents_cpu, noise_cpu, embeds_cpu in zip(
                    cache['latents'],
                    cache['noise'],
                    cache['embeds'],
                ):
                    latents = latents_cpu.to(device, dtype=dtype)
                    noise = noise_cpu.to(device, dtype=dtype)
                    batch_latents = torch.cat(
                        [latents] * len(sigmas), dim=0
                    )
                    batch_noise = torch.cat(
                        [noise] * len(sigmas), dim=0
                    )
                    batch_embeds = concat_prompt_embeds(
                        [
                            embeds_cpu.clone().to(device, dtype=dtype)
                            for _ in sigmas
                        ]
                    )

                    noisy_latents = self.sd.add_noise(
                        batch_latents,
                        batch_noise,
                        timesteps,
                    ).detach()
                    noise_pred = self.sd.predict_noise(
                        latents=noisy_latents.to(device, dtype=dtype),
                        conditional_embeddings=batch_embeds,
                        timestep=timesteps,
                        guidance_scale=1.0,
                        guidance_embedding_scale=self.train_config.cfg_scale,
                        bypass_guidance_embedding=(
                            self.train_config.bypass_guidance_embedding
                        ),
                    )

                    if self.sd.is_flow_matching:
                        target = batch_noise - batch_latents
                    elif self.sd.prediction_type == 'v_prediction':
                        target = self.sd.noise_scheduler.get_velocity(
                            batch_latents,
                            batch_noise,
                            timesteps,
                        )
                    else:
                        target = batch_noise

                    losses.append(
                        torch.nn.functional.mse_loss(
                            noise_pred.float(),
                            target.float(),
                        )
                    )

                # Keep the metric available on every rank.
                # _publish_validation_logs limits external writes to the main process.
                self.additional_logs['val/loss'] = (
                    torch.stack(losses).mean().item()
                )
        finally:
            try:
                network.multiplier = original_multiplier
                if original_network_active is not None:
                    network.is_active = original_network_active
                if was_network_training is not None:
                    network.train(was_network_training)
            finally:
                model.train(was_model_training)

    def apply_active_training_phase(self):
        self.phase_manager.apply(self.train_config, self.step_num)

    def restart_training_phase_optimizer(self):
        self.apply_active_training_phase()
        self.setup_optimizer(load_existing_state=False)
        self.setup_lr_scheduler()
        self.optimizer = self.accelerator.prepare(self.optimizer)
        self.lr_scheduler = self.accelerator.prepare(self.lr_scheduler)
        self.optimizer.zero_grad(set_to_none=True)
        self.lr_scheduler.step(0)

    def run(self):
        # torch.autograd.set_detect_anomaly(True)
        self.check_checkpoint_access()
        # run base process run
        BaseTrainProcess.run(self)
        params = []

        ### HOOK ###
        self.hook_before_model_load()
        model_config_to_load = copy.deepcopy(self.model_config)

        if self.is_fine_tuning or self.train_config.merge_network_on_save:
            # get the latest checkpoint
            # check to see if we have a latest save
            # Do not treat pretrained_lora_path as a full-model checkpoint. For
            # merge_network_on_save it is loaded below as the initial LoRA only
            # when no saved full-model checkpoint exists.
            latest_save_path = self.get_latest_save_path(include_pretrained_lora=False)

            if latest_save_path is not None:
                print_acc(f"#### IMPORTANT RESUMING FROM {latest_save_path} ####")
                model_config_to_load.name_or_path = latest_save_path
                self.load_training_state_from_metadata(latest_save_path)

        ModelClass = get_model_class(self.model_config)
        # if the model class has get_train_scheduler static method
        if hasattr(ModelClass, 'get_train_scheduler'):
            sampler = ModelClass.get_train_scheduler()
        else:
            # get the noise scheduler
            arch = 'sd'
            if self.model_config.is_pixart:
                arch = 'pixart'
            if self.model_config.is_flux:
                arch = 'flux'
            if self.model_config.is_lumina2:
                arch = 'lumina2'
            sampler = get_sampler(
                self.train_config.noise_scheduler,
                {
                    "prediction_type": "v_prediction" if self.model_config.is_v_pred else "epsilon",
                },
                arch=arch,
            )

        if self.train_config.train_refiner and self.model_config.refiner_name_or_path is not None and self.network_config is None:
            previous_refiner_save = self.get_latest_save_path(self.job.name + '_refiner')
            if previous_refiner_save is not None:
                model_config_to_load.refiner_name_or_path = previous_refiner_save
                self.load_training_state_from_metadata(previous_refiner_save)

        self._continuation_inspected = prepare_continuation(self)
        if self._continuation_inspected is not None:
            model_config_to_load = self.model_config
        self.sd = ModelClass(
            # todo handle single gpu and multi gpu here
            # device=self.device,
            device=self.accelerator.device,
            model_config=model_config_to_load,
            dtype=self.train_config.dtype,
            custom_pipeline=self.custom_pipeline,
            noise_scheduler=sampler,
        )

        self.hook_after_sd_init_before_load()
        # run base sd process run
        with self.cuda_memory_phase("loading"):
            self.sd.load_model()
        if (
            getattr(self.sd.model_config, "base_lora_path", None) is not None
            and not getattr(self.sd, "_base_lora_fused", False)
        ):
            if getattr(self.sd.model_config, "quantize", False) or getattr(self.sd.model_config, "layer_offloading", False):
                raise ValueError(
                    "model.base_lora_path must be merged before quantization or layer offloading. "
                    "This model loader did not pre-fuse the Base LoRA; disable quantize/layer_offloading "
                    "or use a loader with pre-quantization Base LoRA support."
                )
            result = fuse_base_lora_into_model(self.sd)
            if result is not None:
                print_acc(
                    f"Fused Base LoRA into training base: {result.path} "
                    f"(strength={result.strength}, modules={result.num_modules})"
                )
        warn_fp8_training_without_dequantize = getattr(
            self.sd, "warn_if_fp8_training_without_dequantize", None
        )
        if callable(warn_fp8_training_without_dequantize):
            warn_fp8_training_without_dequantize()
        if hasattr(self.sd, 'set_moe_aux_loss_alpha'):
            self.sd.set_moe_aux_loss_alpha(self.train_config.moe_aux_loss_alpha)

        self.sd.add_after_sample_image_hook(self.sample_step_hook)

        dtype = get_torch_dtype(self.train_config.dtype)

        # model is loaded from BaseSDProcess
        unet = self.sd.unet
        vae = self.sd.vae
        tokenizer = self.sd.tokenizer
        text_encoder = self.sd.text_encoder
        noise_scheduler = self.sd.noise_scheduler

        if self.train_config.xformers:
            if vae is not None:
                vae.enable_xformers_memory_efficient_attention()
            unet.enable_xformers_memory_efficient_attention()
            if isinstance(text_encoder, list):
                for te in text_encoder:
                    # if it has it
                    if hasattr(te, 'enable_xformers_memory_efficient_attention'):
                        te.enable_xformers_memory_efficient_attention()

        if self.train_config.attention_backend != 'native':
            if hasattr(vae, 'set_attention_backend'):
                vae.set_attention_backend(self.train_config.attention_backend)
            if hasattr(unet, 'set_attention_backend'):
                unet.set_attention_backend(self.train_config.attention_backend)
            if isinstance(text_encoder, list):
                for te in text_encoder:
                    if hasattr(te, 'set_attention_backend'):
                        te.set_attention_backend(self.train_config.attention_backend)
            else:
                if hasattr(text_encoder, 'set_attention_backend'):
                    text_encoder.set_attention_backend(self.train_config.attention_backend)
        if self.train_config.sdp:
            torch.backends.cuda.enable_math_sdp(True)
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)

        # # check if we have sage and is flux
        # if self.sd.is_flux:
        #     # try_to_activate_sage_attn()
        #     try:
        #         from sageattention import sageattn
        #         from toolkit.models.flux_sage_attn import FluxSageAttnProcessor2_0
        #         model: FluxTransformer2DModel = self.sd.unet
        #         # enable sage attention on each block
        #         for block in model.transformer_blocks:
        #             processor = FluxSageAttnProcessor2_0()
        #             block.attn.set_processor(processor)
        #         for block in model.single_transformer_blocks:
        #             processor = FluxSageAttnProcessor2_0()
        #             block.attn.set_processor(processor)

        #     except ImportError:
        #         print_acc("sage attention is not installed. Using SDP instead")

        if self.train_config.gradient_checkpointing:
            # if has method enable_gradient_checkpointing
            if hasattr(unet, 'enable_gradient_checkpointing'):
                unet.enable_gradient_checkpointing()
            elif hasattr(unet, 'gradient_checkpointing'):
                unet.gradient_checkpointing = True
            else:
                print("Gradient checkpointing not supported on this model")
            if isinstance(text_encoder, list):
                for te in text_encoder:
                    if hasattr(te, 'enable_gradient_checkpointing'):
                        te.enable_gradient_checkpointing()
                    if hasattr(te, "gradient_checkpointing_enable"):
                        te.gradient_checkpointing_enable()
            else:
                if hasattr(text_encoder, 'enable_gradient_checkpointing'):
                    text_encoder.enable_gradient_checkpointing()
                if hasattr(text_encoder, "gradient_checkpointing_enable"):
                    text_encoder.gradient_checkpointing_enable()

        if self.sd.refiner_unet is not None:
            self.sd.refiner_unet.to(self.device_torch, dtype=dtype)
            self.sd.refiner_unet.requires_grad_(False)
            self.sd.refiner_unet.eval()
            if self.train_config.xformers:
                self.sd.refiner_unet.enable_xformers_memory_efficient_attention()
            if self.train_config.gradient_checkpointing:
                self.sd.refiner_unet.enable_gradient_checkpointing()

        if isinstance(text_encoder, list):
            for te in text_encoder:
                te.requires_grad_(False)
                te.eval()
        elif text_encoder is not None:
            text_encoder.requires_grad_(False)
            text_encoder.eval()
        unet.to(self.device_torch, dtype=dtype)
        unet.requires_grad_(False)
        unet.eval()
        if vae is not None:
            vae = vae.to(torch.device('cpu'), dtype=self.sd.vae_torch_dtype)
            vae.requires_grad_(False)
            vae.eval()
        if self.train_config.learnable_snr_gos:
            self.snr_gos = LearnableSNRGamma(
                self.sd.noise_scheduler, device=self.device_torch
            )
            # check to see if previous settings exist
            path_to_load = os.path.join(self.save_root, 'learnable_snr.json')
            if os.path.exists(path_to_load):
                with open(path_to_load, 'r') as f:
                    json_data = json.load(f)
                    if 'offset' in json_data:
                        # legacy
                        self.snr_gos.offset_2.data = torch.tensor(json_data['offset'], device=self.device_torch)
                    else:
                        self.snr_gos.offset_1.data = torch.tensor(json_data['offset_1'], device=self.device_torch)
                        self.snr_gos.offset_2.data = torch.tensor(json_data['offset_2'], device=self.device_torch)
                    self.snr_gos.scale.data = torch.tensor(json_data['scale'], device=self.device_torch)
                    self.snr_gos.gamma.data = torch.tensor(json_data['gamma'], device=self.device_torch)

        self.hook_after_model_load()
        flush()
        if not self.is_fine_tuning:
            if self.network_config is not None:
                # TODO should we completely switch to LycorisSpecialNetwork?
                network_kwargs = dict(self.network_config.network_kwargs)
                if self._continuation_inspected is not None:
                    validate_targets(self._continuation_inspected, self.sd.get_model_to_train())
                    network_kwargs.update(self._continuation_inspected.network_kwargs())
                    self.network_config.transformer_only = False
                is_lycoris = False
                is_lorm = self.network_config.type.lower() == 'lorm'
                # default to LoCON if there are any conv layers or if it is named
                NetworkClass = LoRASpecialNetwork
                if self.network_config.type.lower() == 'locon' or self.network_config.type.lower() == 'lycoris':
                    NetworkClass = LycorisSpecialNetwork
                    is_lycoris = True

                if is_lorm:
                    network_kwargs['ignore_if_contains'] = lorm_ignore_if_contains
                    network_kwargs['parameter_threshold'] = lorm_parameter_threshold
                    network_kwargs['target_lin_modules'] = LORM_TARGET_REPLACE_MODULE

                # if is_lycoris:
                #     preset = PRESET['full']
                # NetworkClass.apply_preset(preset)

                if hasattr(self.sd, 'target_lora_modules'):
                    network_kwargs['target_lin_modules'] = self.sd.target_lora_modules

                self.network = NetworkClass(
                    text_encoder=text_encoder,
                    unet=self.sd.get_model_to_train(),
                    lora_dim=self.network_config.linear,
                    multiplier=1.0,
                    alpha=self.network_config.linear_alpha,
                    train_unet=self.train_config.train_unet,
                    train_text_encoder=self.train_config.train_text_encoder,
                    conv_lora_dim=self.network_config.conv,
                    conv_alpha=self.network_config.conv_alpha,
                    is_sdxl=self.model_config.is_xl or self.model_config.is_ssd,
                    is_v2=self.model_config.is_v2,
                    is_v3=self.model_config.is_v3,
                    is_pixart=self.model_config.is_pixart,
                    is_auraflow=self.model_config.is_auraflow,
                    is_flux=self.model_config.is_flux,
                    is_lumina2=self.model_config.is_lumina2,
                    is_ssd=self.model_config.is_ssd,
                    is_vega=self.model_config.is_vega,
                    dropout=self.network_config.dropout,
                    use_text_encoder_1=self.model_config.use_text_encoder_1,
                    use_text_encoder_2=self.model_config.use_text_encoder_2,
                    use_bias=is_lorm,
                    is_lorm=is_lorm,
                    network_config=self.network_config,
                    network_type=self.network_config.type,
                    transformer_only=self.network_config.transformer_only,
                    is_transformer=self.sd.is_transformer,
                    base_model=self.sd,
                    **network_kwargs
                )


                # todo switch everything to proper mixed precision like this
                self.network.force_to(self.device_torch, dtype=torch.float32)
                # give network to sd so it can use it
                self.sd.network = self.network
                self.network._update_torch_multiplier()

                self.network.apply_to(
                    text_encoder,
                    unet,
                    self.train_config.train_text_encoder,
                    self.train_config.train_unet
                )

                # We cannot merge in while sampling if quantized or offloaded.
                # torchao quantized weights may still be force-merged at save
                # time for merge_network_on_save.
                if self.model_config.quantize or self.model_config.layer_offloading:
                    # todo find a way around this
                    self.network.can_merge_in = False

                if is_lorm:
                    self.network.is_lorm = True
                    # make sure it is on the right device
                    self.sd.unet.to(self.sd.device, dtype=dtype)
                    original_unet_param_count = count_parameters(self.sd.unet)
                    self.network.setup_lorm()
                    new_unet_param_count = original_unet_param_count - self.network.calculate_lorem_parameter_reduction()

                    print_lorm_extract_details(
                        start_num_params=original_unet_param_count,
                        end_num_params=new_unet_param_count,
                        num_replaced=len(self.network.get_all_modules()),
                    )

                self.network.prepare_grad_etc(text_encoder, unet)
                flush()

                # LyCORIS doesnt have default_lr
                config = {
                    'text_encoder_lr': self.train_config.text_encoder_lr,
                    'unet_lr': self.train_config.unet_lr,
                }
                sig = inspect.signature(self.network.prepare_optimizer_params)
                if 'default_lr' in sig.parameters:
                    config['default_lr'] = self.train_config.lr
                if 'learning_rate' in sig.parameters:
                    config['learning_rate'] = self.train_config.lr
                params_net = self.network.prepare_optimizer_params(
                    **config
                )
                text_encoder_group_count = 1 if getattr(self.network, 'text_encoder_loras', None) else 0
                for group_idx, group in enumerate(params_net):
                    lr_key = 'text_encoder_lr' if group_idx < text_encoder_group_count else 'unet_lr'
                    self.mark_param_group_phase_lr(group, lr_key)

                params += params_net

                if self.train_config.gradient_checkpointing:
                    self.network.enable_gradient_checkpointing()

                lora_name = self.job.name
                # need to adapt name so they are not mixed up
                if self.named_lora:
                    lora_name = f"{lora_name}_LoRA"

                latest_save_path = self.get_latest_save_path(lora_name)
                extra_weights = None
                if latest_save_path is not None and not self.train_config.merge_network_on_save:
                    print_acc(f"#### IMPORTANT RESUMING FROM {latest_save_path} ####")
                    print_acc(f"Loading from {latest_save_path}")
                    extra_weights = self.load_weights(latest_save_path)
                    self.network.multiplier = 1.0
                elif self.train_config.merge_network_on_save and self.network_config.pretrained_lora_path is not None:
                    resume_save_path = self.get_latest_save_path(include_pretrained_lora=False)
                    pretrained_path = self.network_config.pretrained_lora_path
                    pretrained_ext = os.path.splitext(str(pretrained_path))[1]
                    if resume_save_path is None and pretrained_ext == ".safetensors" and os.path.exists(pretrained_path):
                        print_acc(f"Loading initial lora from pretrained lora path: {pretrained_path}")
                        extra_weights = self.load_weights(pretrained_path)
                        self.network.multiplier = 1.0
                    elif resume_save_path is None and pretrained_ext != ".safetensors":
                        print_acc(f"Pretrained lora path from config must be a .safetensors file: {pretrained_path}")

                if self.network_config.layer_offloading:
                    MemoryManager.attach(
                        self.network,
                        self.device_torch
                    )

                if self._continuation_inspected is not None:
                    self.network.can_merge_in = False
                    if self.train_config.source_preservation['mode'] in ('teacher', 'replay_teacher'):
                        self.source_teacher = build_source_teacher(self, self._continuation_inspected)

            if self.embed_config is not None:
                # we are doing embedding training as well
                self.embedding = Embedding(
                    sd=self.sd,
                    embed_config=self.embed_config
                )
                latest_save_path = self.get_latest_save_path(self.embed_config.trigger)
                # load last saved weights
                if latest_save_path is not None:
                    self.embedding.load_embedding_from_file(latest_save_path, self.device_torch)
                    embedding_step = self.embedding.step
                    if type(embedding_step) is int and embedding_step >= 0:
                        self._resume_checkpoint_path = latest_save_path
                        self._resume_checkpoint_step = embedding_step
                    if self.embedding.step > 1:
                        self.step_num = self.embedding.step
                        self.start_step = self.step_num

                # self.step_num = self.embedding.step
                # self.start_step = self.step_num
                params.append({
                    'params': list(self.embedding.get_trainable_params()),
                    'lr': self.train_config.embedding_lr,
                    '_phase_lr_key': 'embedding_lr',
                    '_phase_lr_scale': 1.0,
                })

                flush()

            if self.decorator_config is not None:
                self.decorator = Decorator(
                    num_tokens=self.decorator_config.num_tokens,
                    token_size=4096 # t5xxl hidden size for flux
                )
                latest_save_path = self.get_latest_save_path()
                # load last saved weights
                if latest_save_path is not None:
                    state_dict = load_file(latest_save_path)
                    self.decorator.load_state_dict(state_dict)
                    self.load_training_state_from_metadata(latest_save_path)

                params.append({
                    'params': list(self.decorator.parameters()),
                    'lr': self.train_config.lr,
                    '_phase_lr_key': 'lr',
                    '_phase_lr_scale': 1.0,
                })

                # give it to the sd network
                self.sd.decorator = self.decorator
                self.decorator.to(self.device_torch, dtype=torch.float32)
                self.decorator.train()

                flush()

            if self.adapter_config is not None:
                self.setup_adapter()
                if self.adapter_config.train:

                    if isinstance(self.adapter, IPAdapter):
                        # we have custom LR groups for IPAdapter
                        adapter_param_groups = self.adapter.get_parameter_groups(self.train_config.adapter_lr)
                        for group in adapter_param_groups:
                            self.mark_param_group_phase_lr(group, 'adapter_lr')
                            params.append(group)
                    else:
                        # set trainable params
                        params.append({
                            'params': list(self.adapter.parameters()),
                            'lr': self.train_config.adapter_lr,
                            '_phase_lr_key': 'adapter_lr',
                            '_phase_lr_scale': 1.0,
                        })

                if self.train_config.gradient_checkpointing:
                    self.adapter.enable_gradient_checkpointing()
                flush()

            params = self.load_additional_training_modules(params)

        else:  # no network, embedding or adapter
            # set the device state preset before getting params
            self.sd.set_device_state(self.get_params_device_state_preset)

            # params = self.get_params()
            if len(params) == 0:
                # will only return savable weights and ones with grad
                params = self.sd.prepare_optimizer_params(
                    unet=self.train_config.train_unet,
                    text_encoder=self.train_config.train_text_encoder,
                    text_encoder_lr=self.train_config.text_encoder_lr,
                    unet_lr=self.train_config.unet_lr,
                    default_lr=self.train_config.lr,
                    refiner=self.train_config.train_refiner and self.sd.refiner_unet is not None,
                    refiner_lr=self.train_config.refiner_lr,
                )
                param_group_idx = 0
                if self.train_config.train_unet and param_group_idx < len(params):
                    self.mark_param_group_phase_lr(params[param_group_idx], 'unet_lr')
                    param_group_idx += 1
                if self.train_config.train_text_encoder and param_group_idx < len(params):
                    self.mark_param_group_phase_lr(params[param_group_idx], 'text_encoder_lr')
                    param_group_idx += 1
                if self.train_config.train_refiner and self.sd.refiner_unet is not None and param_group_idx < len(params):
                    self.mark_param_group_phase_lr(params[param_group_idx], 'refiner_lr')
            # we may be using it for prompt injections
            if self.adapter_config is not None and self.adapter is None:
                self.setup_adapter()
        flush()

        ### HOOK ###
        params = self.hook_add_extra_train_params(params)
        self.params = params
        # self.params = []

        # for param in params:
        #     if isinstance(param, dict):
        #         self.params += param['params']
        #     else:
        #         self.params.append(param)

        if self.train_config.start_step is not None:
            self.step_num = self.train_config.start_step
            self.start_step = self.step_num
            self.phase_manager.apply(self.train_config, self.step_num)

        self.finalize_phase_param_groups()
        self.setup_optimizer(load_existing_state=True)
        self.setup_lr_scheduler()

        ### HOOk ###
        with self.cuda_memory_phase("caching"):
            # Cache validation inputs while the VAE and text encoder are still
            # available; before_dataset_load may unload either one.
            self.setup_validation()
            self.before_dataset_load()
            # load datasets if passed in the root process
            if self.datasets is not None:
                self.data_loader = get_dataloader_from_datasets(
                    self.datasets, self.train_config.batch_size, self.sd, pool_datasets=self.train_config.pool_datasets
                )
            if self.datasets_reg is not None:
                self.data_loader_reg = get_dataloader_from_datasets(
                    self.datasets_reg, self.train_config.batch_size, self.sd, pool_datasets=self.train_config.pool_datasets
                )
            if self.datasets_preservation is not None:
                self.data_loader_preservation = get_dataloader_from_datasets(
                    self.datasets_preservation, self.train_config.batch_size, self.sd,
                    pool_datasets=self.train_config.pool_datasets
                )

            # A fresh text-embedding cache leaves the text encoder on the GPU.
            # Park it once after both loaders, before accelerator preparation.
            if (
                self.is_caching_text_embeddings
                and self.model_config.low_vram
                and self.sd.text_encoder is not None
            ):
                self.sd.text_encoder_to('cpu')

            flush()
            self.last_save_step = self.step_num
            ### HOOK ###
            self.hook_before_train_loop()

        # ============================================================
        # COMPILE
        #
        # compile: true
        #     -> whole-model torch.compile
        #
        # compile: true
        # block_compile: true
        #     -> block-level compilation
        # ============================================================
        if self.model_config.compile:
            compiled_refs = []  # (block_list, index, original_block) for rollback on failure
            try:
                inner_unet_check = unwrap_model(self.sd.unet)
                is_unet_offloaded = (
                    hasattr(inner_unet_check, '_memory_manager')
                    or hasattr(inner_unet_check, '_block_offload_manager')
                )

                is_unet_quantized = getattr(self.model_config, 'quantize', False)

                if not is_unet_offloaded:
                    self.sd.unet.to(self.device_torch)

                cache_size_limit = getattr(self.model_config, 'cache_size_limit', None)
                user_set_cache_limit = cache_size_limit is not None
                if user_set_cache_limit:
                    torch._dynamo.config.cache_size_limit = cache_size_limit
                torch._dynamo.config.suppress_errors = False
                # Torch 2.9's coalescing analysis can assert on dynamic symbolic
                # shapes before it reaches the ConvRot custom-op boundary.
                if hasattr(
                    torch._inductor.config.triton, "coalesce_tiling_analysis"
                ):
                    torch._inductor.config.triton.coalesce_tiling_analysis = False

                compile_mode = getattr(self.model_config, 'compile_mode', 'default')
                compile_dynamic = getattr(self.model_config, 'compile_dynamic', True)
                compile_fullgraph = getattr(self.model_config, 'compile_fullgraph', False)
                block_compile = getattr(self.model_config, 'block_compile', False)

                if is_unet_quantized and is_unet_offloaded and compile_fullgraph:
                    print_acc(
                        "Quantized offloaded Transformer detected: fullgraph=True is incompatible, "
                        "switching to fullgraph=False."
                    )
                    compile_fullgraph = False

                cache_info = ""
                if block_compile:
                    block_list_attrs = self.sd.get_transformer_block_names()
                    if block_list_attrs is None or len(block_list_attrs) == 0:
                        block_list_attrs = [
                            'layers',
                            'transformer_blocks',
                            'single_transformer_blocks',
                            'double_stream_blocks',
                            'single_stream_blocks',
                            'double_blocks',
                            'single_blocks',
                            'blocks',
                        ]

                    inner_unet = unwrap_model(self.sd.unet)
                    compiled_block_count = 0

                    for attr_name in block_list_attrs:
                        block_list = inner_unet
                        for part in attr_name.split('.'):
                            block_list = getattr(block_list, part, None)
                            if block_list is None:
                                break

                        if block_list is None or not hasattr(block_list, '__len__'):
                            continue

                        for i, block in enumerate(block_list):
                            if not isinstance(block, torch.nn.Module):
                                continue
                            if hasattr(block, '_hf_hook'):
                                continue

                            compiled_refs.append((block_list, i, block))
                            block_list[i] = torch.compile(
                                block,
                                mode=compile_mode,
                                dynamic=compile_dynamic,
                                fullgraph=compile_fullgraph,
                            )
                            compiled_block_count += 1

                    if compiled_block_count > 0:
                        if user_set_cache_limit:
                            auto_cache_limit = max(cache_size_limit, compiled_block_count * 2)
                            if auto_cache_limit != cache_size_limit:
                                torch._dynamo.config.cache_size_limit = auto_cache_limit
                                cache_info = f", cache_size_limit={auto_cache_limit} (auto)"
                            else:
                                cache_info = f", cache_size_limit={cache_size_limit}"
                        else:
                            auto_cache_limit = compiled_block_count * 2
                            torch._dynamo.config.cache_size_limit = auto_cache_limit
                            cache_info = f", cache_size_limit={auto_cache_limit} (auto)"
                        print_acc(
                            f"Compiled {compiled_block_count} transformer block(s) "
                            f"with torch.compile (mode='{compile_mode}', fullgraph={compile_fullgraph}, dynamic={compile_dynamic}{cache_info})."
                        )
                        print_acc("The first forward pass will be slow during compile. This is normal.")
                        print_acc("If you are experiencing issues, disable block_compile.")
                    else:
                        print_acc(
                            f"No individual transformer blocks found; falling back to whole-model torch.compile "
                            f"(mode='{compile_mode}', fullgraph={compile_fullgraph}, dynamic={compile_dynamic}{cache_info})."
                        )
                        print_acc("The first forward pass will hang for a while. This is normal.")

                        if is_unet_quantized and not is_unet_offloaded and compile_fullgraph:
                            print_acc(
                                "Quantized model detected: fullgraph=True is incompatible "
                                "for whole-model compile, switching to fullgraph=False."
                            )
                            compile_fullgraph = False

                        if compile_mode == 'default':
                            self.sd.unet = torch.compile(
                                self.sd.unet,
                                dynamic=compile_dynamic,
                                fullgraph=compile_fullgraph,
                            )
                        else:
                            self.sd.unet = torch.compile(
                                self.sd.unet,
                                mode=compile_mode,
                                dynamic=compile_dynamic,
                                fullgraph=compile_fullgraph,
                            )
                else:
                    print_acc("Compiling model with torch.compile (whole-model compile).")
                    print_acc("The first forward pass will hang for a while. This is normal.")
                    print_acc(
                        f"Using torch.compile settings: "
                        f"mode={compile_mode}, "
                        f"dynamic={compile_dynamic}, "
                        f"fullgraph={compile_fullgraph}{cache_info}"
                    )

                    if compile_fullgraph:
                        print_acc(
                            "fullgraph=True is incompatible with whole-model compile, "
                            "switching to fullgraph=False."
                        )
                        compile_fullgraph = False

                    if compile_mode == 'default':
                        self.sd.unet = torch.compile(
                            self.sd.unet,
                            dynamic=compile_dynamic,
                            fullgraph=compile_fullgraph,
                        )
                    else:
                        self.sd.unet = torch.compile(
                            self.sd.unet,
                            mode=compile_mode,
                            dynamic=compile_dynamic,
                            fullgraph=compile_fullgraph,
                        )

                if not is_unet_offloaded:
                    unet_module = self.sd.unet
                    unet_module.to = lambda *args, **kwargs: unet_module
            except Exception as e:
                if len(compiled_refs) > 0:
                    for block_list, i, original_block in compiled_refs:
                        block_list[i] = original_block

                if 'triton' in str(e).lower():
                    print_acc("WARNING: compile is disabled.")
                    print_acc("Triton is not available or not working on this system.")
                    print_acc("Install a working 'triton' package to use compile.")
                    print_acc("Continuing without compilation.")
                else:
                    print_acc(f"Failed to compile model: {e}")
                    print_acc("Continuing without compilation")

        if self.has_first_sample_requested and self.step_num <= 1 and not self.train_config.disable_sampling:
            print_acc("Generating first sample from first sample config")
            self.sample(0, is_first=True)

        # sample first
        if self.train_config.skip_first_sample or self.train_config.disable_sampling:
            print_acc("Skipping first sample due to config setting")
        elif self.step_num <= 1 or self.train_config.force_first_sample:
            print_acc("Generating baseline samples before training")
            self.sample(self.step_num)

        if self.accelerator.is_local_main_process:
            progress_total = self.train_config.steps
            progress_iterable = range(0, self.train_config.steps)
            self.progress_bar = ToolkitProgressBar(
                total=progress_total,
                desc=self.job.name,
                leave=True,
                initial=self.step_num,
                iterable=progress_iterable,
            )
            self.progress_bar.pause()
        else:
            self.progress_bar = None

        if self.data_loader is not None:
            dataloader = self.data_loader
        else:
            dataloader = None

        if self.data_loader_reg is not None:
            dataloader_reg = self.data_loader_reg
        else:
            dataloader_reg = None

        # zero any gradients
        self.optimizer.zero_grad()
        self._accumulated_microbatches = 0

        initial_scheduler_step = self.phase_manager.get_phase_local_step(self.step_num) if self.phase_manager.enabled else self.step_num
        self.lr_scheduler.step(initial_scheduler_step)
        dataloader_iterator, dataloader_iterator_reg = self._restore_training_iterators(dataloader, dataloader_reg)
        self._in_training_step = False

        self.sd.set_device_state(self.train_device_state_preset)
        flush()
        # self.step_num = 0

        # print_acc(f"Compiling Model")
        # torch.compile(self.sd.unet, dynamic=True)

        # make sure all params require grad
        self.ensure_params_requires_grad(force=True)


        ###################################################################
        # TRAIN LOOP
        ###################################################################


        start_step_num = self.step_num
        did_first_flush = False
        flush_next = False
        step = start_step_num
        while step < self.train_config.steps:
            if self.train_config.do_paramiter_swapping:
                self.optimizer.optimizer.swap_paramiters()
            self.timer.start('train_loop')
            if flush_next:
                flush()
                flush_next = False
            if self.train_config.do_random_cfg:
                self.train_config.do_cfg = True
                self.train_config.cfg_scale = value_map(random.random(), 0, 1, 1.0, self.train_config.max_cfg_scale)
            self.step_num = step
            # default to true so various things can turn it off
            self.is_grad_accumulation_step = True
            if self.train_config.free_u:
                self.sd.pipeline.enable_freeu(s1=0.9, s2=0.2, b1=1.1, b2=1.2)
            if self.progress_bar is not None:
                self.progress_bar.unpause()
            with torch.no_grad():
                # if is even step and we have a reg dataset, use that
                # todo improve this logic to send one of each through if we can buckets and batch size might be an issue
                is_reg_step = False
                is_save_step = self.save_config.save_every and self.step_num % self.save_config.save_every == 0
                is_sample_step = (
                    self.sample_config.sample_every
                    and self.step_num >= self.sample_config.sample_start_step
                    and self.step_num % self.sample_config.sample_every == 0
                )
                if self.train_config.disable_sampling:
                    is_sample_step = False

                batch_list = []

                for b in range(self.train_config.gradient_accumulation):
                    # keep track to alternate on an accumulation step for reg
                    batch_step = step
                    # don't do a reg step on sample or save steps as we dont want to normalize on those
                    preservation_config = self.train_config.source_preservation
                    use_preservation = (self.data_loader_preservation is not None and
                        self._preservation_batch_index % (preservation_config['new_batches'] + 1) == preservation_config['new_batches'])
                    if use_preservation:
                        try:
                            batch = next(self._preservation_iterator)
                        except StopIteration:
                            trigger_dataloader_setup_epoch(self.data_loader_preservation)
                            self._preservation_iterator = self._training_iterator(self.data_loader_preservation, 'source_preservation')
                            batch = next(self._preservation_iterator)
                    elif batch_step % 2 == 0 and dataloader_reg is not None and not is_save_step and not is_sample_step:
                        try:
                            with self.timer('get_batch:reg'):
                                batch = next(dataloader_iterator_reg)
                        except StopIteration:
                            with self.timer('reset_batch:reg'):
                                # hit the end of an epoch, reset
                                trigger_dataloader_setup_epoch(dataloader_reg)
                                dataloader_iterator_reg = self._training_iterator(dataloader_reg, 'regularization')

                            with self.timer('get_batch:reg'):
                                batch = next(dataloader_iterator_reg)
                        is_reg_step = True
                    elif dataloader is not None:
                        try:
                            with self.timer('get_batch'):
                                batch = next(dataloader_iterator)
                        except StopIteration:
                            with self.timer('reset_batch'):
                                # hit the end of an epoch, reset
                                trigger_dataloader_setup_epoch(dataloader)
                                dataloader_iterator = self._training_iterator(dataloader, 'train')
                                self.epoch_num += 1
                                if self.train_config.gradient_accumulation_steps == -1:
                                    # if we are accumulating for an entire epoch, trigger a step
                                    self.is_grad_accumulation_step = False
                                    self.grad_accumulation_step = 0
                            with self.timer('get_batch'):
                                batch = next(dataloader_iterator)
                    else:
                        batch = None
                    batch_list.append(batch)
                    self._preservation_batch_index += 1
                    batch_step += 1

                # setup accumulation
                if self.train_config.gradient_accumulation_steps == -1:
                    # epoch is handling the accumulation, dont touch it
                    pass
                else:
                    # determine if we are accumulating or not
                    # since optimizer step happens in the loop, we trigger it a step early
                    # since we cannot reprocess it before them
                    optimizer_step_at = self.train_config.gradient_accumulation_steps
                    is_optimizer_step = self.grad_accumulation_step >= optimizer_step_at
                    self.is_grad_accumulation_step = not is_optimizer_step
                    if is_optimizer_step:
                        self.grad_accumulation_step = 0

                # Commit a short final accumulation window instead of dropping it.
                if step + 1 >= self.train_config.steps:
                    self.is_grad_accumulation_step = False

            # flush()
            ### HOOK ###
            if self.torch_profiler is not None:
                self.torch_profiler.start()
            did_oom = False
            loss_dict = None
            self.additional_logs = OrderedDict()
            boundary_index_before_attempt = self.current_boundary_index
            boundary_steps_before_attempt = self.steps_this_boundary
            self._in_training_step = True
            self._chunked_optimizer_update_started = False
            try:
                with self.accelerator.accumulate(self.modules_being_trained):
                    loss_dict = self.hook_train_loop(batch_list)
            except RuntimeError as e:
                if not self._can_retry_training_oom(e):
                    raise
                did_oom = True
            if self.torch_profiler is not None:
                torch.cuda.synchronize()  # Make sure all CUDA ops are done
                self.torch_profiler.stop()

                print("\n==== Profile Results ====")
                print(self.torch_profiler.key_averages().table(sort_by="cpu_time_total", row_limit=1000))
            self.timer.stop('train_loop')
            train_loop_timings = self.timer.timers.get('train_loop')
            step_seconds = train_loop_timings[-1] if train_loop_timings else None

            # Validate only after a successful training attempt so OOM retries
            # cannot emit metrics for a step that never completed.
            if not did_oom and self._should_validate_step():
                with self.timer('validate'):
                    self.validate()

            if not did_first_flush:
                flush()
                did_first_flush = True
            # flush()
            # setup the networks to gradient checkpointing and everything works
            if self.adapter is not None and isinstance(self.adapter, ReferenceAdapter):
                self.adapter.clear_memory()

            if did_oom:
                # Do not let a failed attempt reach metrics, checkpoint/sample
                # scheduling, phase transitions, or any of the step counters
                # below. Partial gradients cannot be distinguished from valid
                # accumulated gradients, so discard them and restart that
                # accumulation cycle while retrying the same global step.
                self.optimizer.zero_grad(set_to_none=True)
                should_abort = self._record_training_oom(
                    boundary_index_before_attempt,
                    boundary_steps_before_attempt,
                )
                with torch.no_grad():
                    self._cleanup_training_batches(batch_list)
                flush()
                if torch.cuda.is_available():
                    torch.cuda.ipc_collect()

                if should_abort:
                    raise RuntimeError(
                        f"OOM during training step {self.MAX_CONSECUTIVE_TRAINING_OOMS} "
                        "times in a row, aborting training"
                    )

                print_acc("")
                print_acc("################################################")
                print_acc(
                    f"# OOM during training step, retrying step "
                    f"{self.num_consecutive_oom}/{self.MAX_CONSECUTIVE_TRAINING_OOMS} #"
                )
                print_acc("################################################")
                print_acc("")
                continue

            self.num_consecutive_oom = 0

            with torch.no_grad():
                # torch.cuda.empty_cache()
                # if optimizer has get_lrs method, then use it
                learning_rate = 0.0
                extra_step_metrics = OrderedDict()
                additional_logs = OrderedDict()
                if not did_oom and self.additional_logs:
                    additional_logs = OrderedDict(self.additional_logs)
                    self.additional_logs = OrderedDict()
                if not did_oom and loss_dict is not None:
                    if hasattr(self.optimizer, 'get_avg_learning_rate'):
                        learning_rate = self.optimizer.get_avg_learning_rate()
                    elif hasattr(self.optimizer, 'get_learning_rates'):
                        learning_rate = self.optimizer.get_learning_rates()[0]
                    elif self.train_config.optimizer.lower().startswith('dadaptation') or \
                            self.train_config.optimizer.lower().startswith('prodigy'):
                        learning_rate = (
                                self.optimizer.param_groups[0]["d"] *
                                self.optimizer.param_groups[0]["lr"]
                        )
                    else:
                        learning_rate = self.optimizer.param_groups[0]['lr']

                    extra_step_metrics = OrderedDict()
                    if callable(getattr(self, 'consume_monitor_metrics', None)):
                        extra_step_metrics = self.consume_monitor_metrics()

                    runtime_metrics = self._collect_runtime_monitor_metrics(
                        learning_rate=learning_rate,
                        step_seconds=step_seconds,
                        did_oom=did_oom,
                    )
                    extra_step_metrics.update(runtime_metrics)

                    prog_bar_string = f"lr: {learning_rate:.1e}"
                    for key, value in loss_dict.items():
                        prog_bar_string += f" {key}: {value:.3e}"
                    for key in ('train/timestep_mean', 'train/grad_norm', 'train/gpu_mem_allocated_gb'):
                        value = extra_step_metrics.get(key)
                        if isinstance(value, (int, float)) and math.isfinite(float(value)):
                            prog_bar_string += f" {key.replace('train/', '')}: {float(value):.3e}"

                    if self.progress_bar is not None:
                        self.progress_bar.set_postfix_str(prog_bar_string)


                # Validation cadence is independent of the regular logging
                # cadence, and the mandatory baseline runs at start_step.
                periodic_additional_logs = self._publish_validation_logs(
                    additional_logs
                )

                with self.timer('batch_cleanup'):
                    self._cleanup_training_batches(batch_list)

                # Skip step 0 and legacy checkpoints that lacked next_step (avoiding immediate re-save)
                if self.step_num > 0 and (self.step_num != self.start_step or getattr(self, '_resumed_with_next_step', False)):
                    if is_sample_step or is_save_step:
                        self.accelerator.wait_for_everyone()

                    if is_save_step:
                        if self.accelerator.is_main_process:
                            self.logger.log({'event/checkpoint': 1})
                        self.accelerator
                        # print above the progress bar
                        if self.progress_bar is not None:
                            self.progress_bar.pause()
                        print_acc(f"\nSaving at step {self.step_num}")
                        self.save(self.step_num)
                        self.ensure_params_requires_grad()
                        # Saving between legacy accumulation calls must retain
                        # the gradients belonging to the pending update.
                        if not self.is_grad_accumulation_step:
                            self.optimizer.zero_grad()
                        flush()
                        flush_next = True
                        if self.progress_bar is not None:
                            self.progress_bar.unpause()

                    if is_sample_step:
                        if self.accelerator.is_main_process:
                            self.logger.log({'event/sample': 1})
                        if self.progress_bar is not None:
                            self.progress_bar.pause()
                        flush()
                        # print above the progress bar
                        if self.train_config.free_u:
                            self.sd.pipeline.disable_freeu()
                        self.sample(self.step_num)
                        if self.train_config.unload_text_encoder:
                            # make sure the text encoder is unloaded
                            self.sd.text_encoder_to('cpu')
                        flush()

                        self.ensure_params_requires_grad()
                        if self.progress_bar is not None:
                            self.progress_bar.unpause()

                    periodic_log_due = (
                        (self.logging_config.log_every and self.step_num % self.logging_config.log_every == 0)
                        or self.logging_config.log_every is None
                    )
                    if extra_step_metrics and not periodic_log_due and self.accelerator.is_main_process:
                        self.logger.log(extra_step_metrics)

                    if self.logging_config.log_every and self.step_num % self.logging_config.log_every == 0:
                        with self.timer('log_to_tensorboard'):
                            # log to tensorboard
                            if self.accelerator.is_main_process:
                                if self.writer is not None:
                                    if loss_dict is not None:
                                        for key, value in loss_dict.items():
                                            self.writer.add_scalar(f"{key}", value, self.step_num)
                                        self.writer.add_scalar('lr', learning_rate, self.step_num)

                        if self.accelerator.is_main_process:
                            # log to logger
                            telemetry_log = {
                                'learning_rate': learning_rate,
                            }
                            if step_seconds is not None and step_seconds > 0:
                                telemetry_log['train/step_seconds'] = step_seconds
                                telemetry_log['train/steps_per_sec'] = 1.0 / step_seconds
                            telemetry_log.update(extra_step_metrics)
                            self.logger.log(telemetry_log)
                            if loss_dict is not None:
                                for key, value in loss_dict.items():
                                    self.logger.log({
                                        f'loss/{key}': value,
                                    })
                            if periodic_additional_logs:
                                self.logger.log(periodic_additional_logs)
                    elif self.logging_config.log_every is None:
                        if self.accelerator.is_main_process:
                            # log every step
                            telemetry_log = {
                                'learning_rate': learning_rate,
                            }
                            if step_seconds is not None and step_seconds > 0:
                                telemetry_log['train/step_seconds'] = step_seconds
                                telemetry_log['train/steps_per_sec'] = 1.0 / step_seconds
                            telemetry_log.update(extra_step_metrics)
                            self.logger.log(telemetry_log)
                            if loss_dict is not None:
                                for key, value in loss_dict.items():
                                    self.logger.log({
                                        f'loss/{key}': value,
                                    })
                            if periodic_additional_logs:
                                self.logger.log(periodic_additional_logs)


                    if self.performance_log_every > 0 and self.step_num % self.performance_log_every == 0:
                        # print the timers and clear them
                        self.timer.print()
                        self.timer.reset()

                # commit log
                if self.accelerator.is_main_process:
                    with self.timer('commit_logger'):
                        if self.phase_manager.enabled:
                            self.logger.log(self.phase_manager.metrics_for_step(self.step_num))
                        self.logger.commit(step=self.step_num)

                # sets progress bar to match our step (step is complete, so completed count is step + 1)
                if self.progress_bar is not None:
                    self.progress_bar.update(step + 1 - self.progress_bar.n)

                #############################
                # End of step
                #############################

                # update various steps
                self.step_num = step + 1
                self._in_training_step = False
                self.grad_accumulation_step += 1
                should_stop_training = False
                if not did_oom and loss_dict is not None and not self.is_grad_accumulation_step:
                    phase_advance_result = self.phase_manager.maybe_advance_after_step(step)
                    if phase_advance_result.changed:
                        self.accelerator.wait_for_everyone()
                        if self.progress_bar is not None:
                            self.progress_bar.pause()
                        phase = self.phase_manager.current_phase
                        phase_name = phase.name if phase is not None else ""
                        print_acc(
                            f"\nSwitching to training phase "
                            f"{self.phase_manager.current_index + 1}/{len(self.phase_manager.phases)}: "
                            f"{phase_name} ({phase_advance_result.reason})"
                        )
                        self.restart_training_phase_optimizer()
                        if self.accelerator.is_main_process:
                            self.logger.log({'event/phase_change': 1})
                            if self.phase_manager.save_on_phase_change:
                                self.logger.log({'event/checkpoint': 1})
                            self.logger.log(self.phase_manager.metrics_for_step(self.step_num))
                            self.logger.commit(step=self.step_num)

                        if self.phase_manager.save_on_phase_change:
                            print_acc(f"\nSaving at phase change step {self.step_num}")
                            self.save(self.step_num)
                            self.ensure_params_requires_grad()
                            self.optimizer.zero_grad()
                            flush()
                            flush_next = True
                        if self.progress_bar is not None:
                            self.progress_bar.unpause()
                    elif phase_advance_result.should_stop:
                        print_acc(
                            f"\nStopping training after phase "
                            f"{self.phase_manager.current_index + 1}/{len(self.phase_manager.phases)} "
                            f"({phase_advance_result.reason})"
                        )
                        should_stop_training = True
                self.end_step_hook()
                if should_stop_training:
                    break
                step += 1


        ###################################################################
        ##  END TRAIN LOOP
        ###################################################################
        self.accelerator.wait_for_everyone()
        if self.progress_bar is not None:
            self.progress_bar.close()
        if self.train_config.free_u:
            self.sd.pipeline.disable_freeu()
        if self.accelerator.is_main_process:
            self.logger.log({'event/checkpoint': 1})
            self.save()
            self.logger.commit(step=self.step_num)
        if not self.train_config.disable_sampling:
            self.sample(self.step_num)
            if self.accelerator.is_main_process:
                self.logger.log({'event/sample': 1})
            self.logger.commit(step=self.step_num)
        print_acc("")
        if self.accelerator.is_main_process:
            self.logger.finish()
        self.accelerator.end_training()

        if self.accelerator.is_main_process:
            # push to hub
            if self.save_config.push_to_hub:
                if get_token() is None:
                    interpreter_login()
                self.push_to_hub(
                    repo_id=self.save_config.hf_repo_id,
                    private=self.save_config.hf_private
                )
        del (
            self.sd,
            unet,
            noise_scheduler,
            self.network,
            tokenizer,
            text_encoder,
        )

        flush()
        self.done_hook()

    def push_to_hub(
    self,
    repo_id: str,
    private: bool = False,
    ):
        if not self.accelerator.is_main_process:
            return
        readme_content = self._generate_readme(repo_id)
        readme_path = os.path.join(self.save_root, "README.md")
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(readme_content)

        api = HfApi()

        api.create_repo(
            repo_id,
            private=private,
            exist_ok=True
        )

        api.upload_folder(
            repo_id=repo_id,
            folder_path=self.save_root,
            ignore_patterns=["*.yaml", "*.pt"],
            repo_type="model",
        )


    def _generate_readme(self, repo_id: str) -> str:
        """Generates the content of the README.md file."""

        # Gather model info
        license_name = license_link = ""
        base_model = self.model_config.name_or_path
        trigger_words = self.effective_training_trigger_words()
        instance_prompt = trigger_words[0] if trigger_words else None
        if base_model == "black-forest-labs/FLUX.1-schnell":
            license = "apache-2.0"
        elif base_model == "black-forest-labs/FLUX.1-dev":
            license = "other"
            license_name = "flux-1-dev-non-commercial-license"
            license_link = "https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md"
        else:
            license = "creativeml-openrail-m"
        tags = [
            "text-to-image",
        ]
        if self.model_config.is_xl:
            tags.append("stable-diffusion-xl")
        if self.model_config.is_flux:
            tags.append("flux")
        if self.model_config.is_lumina2:
            tags.append("lumina2")
        if self.model_config.is_v3:
            tags.append("sd3")
        if self.network_config:
            tags.extend(
                [
                    "lora",
                    "diffusers",
                    "template:sd-lora",
                    "ai-toolkit",
                ]
            )

        # Generate the widget section
        widgets = []
        sample_image_paths = []
        samples_dir = os.path.join(self.save_root, "samples")
        if os.path.isdir(samples_dir):
            for filename in os.listdir(samples_dir):
                #The filenames are structured as 1724085406830__00000500_0.jpg
                #So here we capture the 2nd part (steps) and 3rd (index the matches the prompt)
                match = re.search(r"__(\d+)_(\d+)\.jpg$", filename)
                if match:
                    steps, index = int(match.group(1)), int(match.group(2))
                    #Here we only care about uploading the latest samples, the match with the # of steps
                    target_sample_step = self.train_config.steps
                    if steps == target_sample_step:
                        sample_image_paths.append((index, f"samples/{filename}"))

            # Sort by numeric index
            sample_image_paths.sort(key=lambda x: x[0])

            # Create widgets matching prompt with the index
            for i, prompt in enumerate(self.sample_config.prompts):
                if i < len(sample_image_paths):
                    # Associate prompts with sample image paths based on the extracted index
                    _, image_path = sample_image_paths[i]
                    widgets.append(
                        {
                            "text": prompt,
                            "output": {
                                "url": image_path
                            },
                        }
                    )
        dtype = "torch.bfloat16" if self.model_config.is_flux else "torch.float16"
        # Construct the README content
        readme_content = f"""---
tags:
{yaml.dump(tags, indent=4).strip()}
{"widget:" if os.path.isdir(samples_dir) else ""}
{yaml.dump(widgets, indent=4).strip() if widgets else ""}
base_model: {base_model}
{"instance_prompt: " + instance_prompt if instance_prompt else ""}
license: {license}
{'license_name: ' + license_name if license == "other" else ""}
{'license_link: ' + license_link if license == "other" else ""}
---

# {self.job.name}
Model trained with [AI Toolkit by Ostris](https://github.com/ostris/ai-toolkit)
<Gallery />

## Trigger words

{"Use the appropriate trigger word: " + ", ".join(f"`{word}`" for word in trigger_words) + "." if trigger_words else "No trigger words defined."}

## Download model and use it with ComfyUI, AUTOMATIC1111, SD.Next, Invoke AI, etc.

Weights for this model are available in Safetensors format.

[Download](/{repo_id}/tree/main) them in the Files & versions tab.

## Use it with the [🧨 diffusers library](https://github.com/huggingface/diffusers)

```py
from diffusers import AutoPipelineForText2Image
import torch

pipeline = AutoPipelineForText2Image.from_pretrained('{base_model}', torch_dtype={dtype}).to('cuda')
pipeline.load_lora_weights('{repo_id}', weight_name='{self.job.name}.safetensors')
image = pipeline('{instance_prompt if not widgets else self.sample_config.prompts[0]}').images[0]
image.save("my_image.png")
```

For more details, including weighting, merging and fusing LoRAs, check the [documentation on loading LoRAs in diffusers](https://huggingface.co/docs/diffusers/main/en/using-diffusers/loading_adapters)

"""
        return readme_content
