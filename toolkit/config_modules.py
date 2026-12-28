import os
import shutil
import tempfile
import threading
import time
import math
import json
import uuid
from typing import Any, List, Optional, Literal, Union, TYPE_CHECKING, Dict
import random

import torch
import torchaudio

from toolkit.audio.album_artwork import add_album_artwork
from toolkit.image_io import save_static_image
from toolkit.prompt_utils import PromptEmbeds
from torchao.quantization.quant_primitives import _DTYPE_TO_BIT_WIDTH
from toolkit.watermarking.codecs import get_builtin_codec_msg_bits, resolve_codec_path

ImgExt = Literal['jpg', 'png', 'webp', 'jxl']

SaveFormat = Literal['safetensors', 'diffusers']

GenerationBackend = Literal['native', 'comfy']
ComfyMode = Literal['external', 'managed']
ComfyOnError = Literal['fail', 'native', 'skip']

MAX_OPTIMAL_NOISE_PAIRING_SAMPLES = 16


def _validate_probability(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    return float(value)


def _validate_optimal_noise_pairing_samples(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            "train.optimal_noise_pairing_samples must be an integer between 1 "
            f"and {MAX_OPTIMAL_NOISE_PAIRING_SAMPLES}, got {value!r}"
        )
    if value < 1 or value > MAX_OPTIMAL_NOISE_PAIRING_SAMPLES:
        raise ValueError(
            "train.optimal_noise_pairing_samples must be between 1 "
            f"and {MAX_OPTIMAL_NOISE_PAIRING_SAMPLES}, got {value}"
        )
    return value


if TYPE_CHECKING:
    from toolkit.guidance import GuidanceType
    from toolkit.logging_aitk import EmptyLogger
else:
    EmptyLogger = None

class SaveConfig:
    def __init__(self, **kwargs):
        self.save_every: int = kwargs.get('save_every', 1000)
        self.dtype: str = kwargs.get('dtype', 'float16')
        self.max_step_saves_to_keep: int = kwargs.get('max_step_saves_to_keep', 5)
        self.save_format: SaveFormat = kwargs.get('save_format', 'safetensors')
        if self.save_format not in ['safetensors', 'diffusers']:
            raise ValueError(f"save_format must be safetensors or diffusers, got {self.save_format}")
        self.push_to_hub: bool = kwargs.get("push_to_hub", False)
        self.hf_repo_id: Optional[str] = kwargs.get("hf_repo_id", None)
        self.hf_private: Optional[str] = kwargs.get("hf_private", False)


WatermarkMethod = Literal['authenlora']


class WatermarkConfig:
    def __init__(self, **kwargs):
        self.enabled: bool = kwargs.get('enabled', False)
        self.method: WatermarkMethod = kwargs.get('method', 'authenlora')
        self.codec_path: Optional[str] = kwargs.get('codec_path', None)
        self.msg_bits: int = int(kwargs.get('msg_bits', 48))
        self.mapper_rank: int = int(kwargs.get('mapper_rank', 160))
        self.mapper_lr: float = float(kwargs.get('mapper_lr', 1e-4))
        self.watermark_loss_weight: float = float(kwargs.get('watermark_loss_weight', 1.0))
        self.style_loss_weight: float = float(kwargs.get('style_loss_weight', 1.0))
        self.zero_message_probability: float = float(kwargs.get('zero_message_probability', 0.0))
        self.verify_every: int = int(kwargs.get('verify_every', 100))
        self.secret: Optional[str] = kwargs.get('secret', None)
        self.bake_on_save: bool = kwargs.get('bake_on_save', False)

        if not self.enabled:
            return

        if self.method != 'authenlora':
            raise ValueError(f"watermark.method must be 'authenlora', got {self.method}")
        if self.codec_path is None or str(self.codec_path).strip() == "":
            raise ValueError("watermark.codec_path is required when watermark.enabled is true")
        configured_codec_path = str(self.codec_path).strip()
        builtin_msg_bits = get_builtin_codec_msg_bits(configured_codec_path)
        if builtin_msg_bits is not None and builtin_msg_bits != self.msg_bits:
            raise ValueError(
                f"watermark.msg_bits must be {builtin_msg_bits} for codec {configured_codec_path}"
            )
        self.codec_path = resolve_codec_path(configured_codec_path)
        if not os.path.isfile(self.codec_path):
            raise ValueError(f"watermark.codec_path must be an existing local file: {self.codec_path}")
        if self.msg_bits <= 0:
            raise ValueError("watermark.msg_bits must be greater than 0")
        if self.mapper_rank <= 0:
            raise ValueError("watermark.mapper_rank must be greater than 0")
        if self.mapper_lr < 0:
            raise ValueError("watermark.mapper_lr must be zero or greater")
        if self.watermark_loss_weight < 0:
            raise ValueError("watermark.watermark_loss_weight must be zero or greater")
        if self.style_loss_weight < 0:
            raise ValueError("watermark.style_loss_weight must be zero or greater")
        if self.zero_message_probability < 0 or self.zero_message_probability > 1:
            raise ValueError("watermark.zero_message_probability must be between 0 and 1")
        if self.verify_every < 0:
            raise ValueError("watermark.verify_every must be zero or greater")
        if self.secret is not None:
            secret = str(self.secret).strip()
            if len(secret) != self.msg_bits or any(bit not in {'0', '1'} for bit in secret):
                raise ValueError("watermark.secret must be a binary string with length watermark.msg_bits")
            self.secret = secret

class LoggingConfig:
    def __init__(self, **kwargs):
        self.log_every: Optional[int] = kwargs.get('log_every', 100)
        self.verbose: bool = kwargs.get('verbose', False)
        self.use_wandb: bool = kwargs.get('use_wandb', False)
        self.use_ui_logger: bool = kwargs.get('use_ui_logger', False)
        self.project_name: str = kwargs.get('project_name', 'ai-toolkit')
        self.run_name: str = kwargs.get('run_name', None)

        # Extra telemetry for the UI training monitor. Set monitor_every to 1
        # for per-step diagnostics, or 0/None to disable the extra diagnostic
        # stream while leaving ordinary loss logging untouched.
        self.monitor_every: Optional[int] = kwargs.get('monitor_every', self.log_every)
        if self.monitor_every is not None:
            self.monitor_every = int(self.monitor_every)
        self.monitor_tensor_stats: bool = kwargs.get('monitor_tensor_stats', True)
        self.monitor_gpu_stats: bool = kwargs.get('monitor_gpu_stats', True)
        self.monitor_grad_stats: bool = kwargs.get('monitor_grad_stats', True)


class ComfyConfig:
    def __init__(self, **kwargs):
        self.mode: ComfyMode = kwargs.get('mode', 'external')
        if self.mode not in ['external', 'managed']:
            raise ValueError(f"comfy.mode must be 'external' or 'managed', got {self.mode}")

        self.server_url: Optional[str] = kwargs.get('server_url', None)
        self.managed_install: bool = kwargs.get('managed_install', False)
        self.root: Optional[str] = kwargs.get('root', None)
        self.ref: Optional[str] = kwargs.get('ref', None)
        self.workflow_name: str = kwargs.get('workflow_name', 'auto')
        self.workflow: Optional[Union[str, Dict[str, Any]]] = kwargs.get('workflow', None)
        self.bindings: Dict[str, Any] = kwargs.get('bindings', {}) or {}
        self.on_error: ComfyOnError = kwargs.get('on_error', 'fail')
        if self.on_error not in ['fail', 'native', 'skip']:
            raise ValueError(f"comfy.on_error must be 'fail', 'native', or 'skip', got {self.on_error}")

        self.timeout: float = float(kwargs.get('timeout', 900))
        self.poll_interval: float = float(kwargs.get('poll_interval', 0.5))
        self.free_memory_after_each: bool = kwargs.get('free_memory_after_each', True)
        self.offload_training_model: bool = kwargs.get('offload_training_model', False)

class SampleItem:
    def __init__(
        self,
        sample_config: 'SampleConfig',
        **kwargs
    ):
        # prompt should always be in the kwargs
        self.prompt = kwargs.get('prompt', None)
        self.width: int = kwargs.get('width', sample_config.width)
        self.height: int = kwargs.get('height', sample_config.height)
        self.neg: str = kwargs.get('neg', sample_config.neg)
        self.seed: Optional[int] = kwargs.get('seed', None) # if none, default to autogen seed
        self.guidance_scale: float = kwargs.get('guidance_scale', sample_config.guidance_scale)
        self.sample_steps: int = kwargs.get('sample_steps', sample_config.sample_steps)
        self.sigmas = kwargs.get('sigmas', sample_config.sigmas)
        self.fps: int = kwargs.get('fps', sample_config.fps)
        self.num_frames: int = kwargs.get('num_frames', sample_config.num_frames)
        from toolkit.layered_output import validate_num_layers
        self.num_layers = validate_num_layers(kwargs.get('num_layers', sample_config.num_layers))
        # audio models: max seconds to generate
        self.duration: Optional[float] = kwargs.get('duration', sample_config.duration)
        self.ctrl_img: Optional[str] = kwargs.get('ctrl_img', None)
        self.ctrl_idx: int = kwargs.get('ctrl_idx', 0)
        # for multi control image models
        self.ctrl_img_1: Optional[str] = kwargs.get('ctrl_img_1', self.ctrl_img)
        self.ctrl_img_2: Optional[str] = kwargs.get('ctrl_img_2', None)
        self.ctrl_img_3: Optional[str] = kwargs.get('ctrl_img_3', None)
        from toolkit.sample_controls import validate_control_paths
        self.ctrl_imgs = validate_control_paths(kwargs.get('ctrl_imgs'))
        
        self.network_multiplier: float = kwargs.get('network_multiplier', sample_config.network_multiplier)
        # convert to a number if it is a string
        if isinstance(self.network_multiplier, str):
            try:
                self.network_multiplier = float(self.network_multiplier)
            except:
                print(f"Invalid network_multiplier {self.network_multiplier}, defaulting to 1.0")
                self.network_multiplier = 1.0
        
        # only for models that support it, (qwen image edit 2509 for now)
        self.do_cfg_norm: bool = kwargs.get('do_cfg_norm', False)

class SampleConfig:
    def __init__(self, **kwargs):
        self.backend: GenerationBackend = kwargs.get('backend', 'native')
        if self.backend not in ['native', 'comfy']:
            raise ValueError(f"sample backend must be 'native' or 'comfy', got {self.backend}")
        self.comfy = ComfyConfig(**kwargs.get('comfy', {}))
        self.sampler: str = kwargs.get('sampler', 'ddpm')
        self.sample_every: int = kwargs.get('sample_every', 100)
        self.sample_start_step: int = kwargs.get('sample_start_step', 0)
        self.width: int = kwargs.get('width', 512)
        self.height: int = kwargs.get('height', 512)
        self.neg = kwargs.get('neg', False)
        self.seed = kwargs.get('seed', 0)
        self.walk_seed = kwargs.get('walk_seed', False)
        self.guidance_scale = kwargs.get('guidance_scale', 7)
        self.sample_steps = kwargs.get('sample_steps', 20)
        self.sigmas = kwargs.get('sigmas', None)
        self.keep_low_vram_for_samples = kwargs.get('keep_low_vram_for_samples', False)
        self.network_multiplier = kwargs.get('network_multiplier', 1)
        self.guidance_rescale = kwargs.get('guidance_rescale', 0.0)
        raw_ext = str(kwargs.get('format', 'jpg')).lower().lstrip('.')
        if raw_ext not in ['jpg', 'png', 'webp', 'jxl']:
            raise ValueError(f"sample format must be one of ['jpg', 'png', 'webp', 'jxl'], got {raw_ext}")
        self.ext: ImgExt = raw_ext
        self.adapter_conditioning_scale = kwargs.get('adapter_conditioning_scale', 1.0)
        self.refiner_start_at = kwargs.get('refiner_start_at',
                                           0.5)  # step to start using refiner on sample if it exists
        self.extra_values = kwargs.get('extra_values', [])
        self.num_frames = kwargs.get('num_frames', 1)
        from toolkit.layered_output import validate_num_layers
        self.num_layers = validate_num_layers(kwargs.get('num_layers'))
        self.fps: int = kwargs.get('fps', 16)
        self.duration: Optional[float] = kwargs.get('duration', None)
        if self.num_frames > 1 and self.ext not in ['webp']:
            print("Changing sample extention to animated webp")
            self.ext = 'webp'
        
        prompts: list[str] = kwargs.get('prompts', [])
        
        self.samples: Optional[List[SampleItem]] = None
        # use the legacy prompts if it is passed that way to get samples object
        default_samples_kwargs = [
            {"prompt": x} for x in prompts
        ]
        raw_samples = kwargs.get('samples', default_samples_kwargs)
        self.samples = [SampleItem(self, **item) for item in raw_samples]
        # only for models that support it, (qwen image edit 2509 for now)
        self.do_cfg_norm: bool = kwargs.get('do_cfg_norm', False)
        
    @property
    def prompts(self):
        # for backwards compatibility as this is checked for length frequently
        return [sample.prompt for sample in self.samples if sample.prompt is not None]
  
                


class LormModuleSettingsConfig:
    def __init__(self, **kwargs):
        self.contains: str = kwargs.get('contains', '4nt$3')
        self.extract_mode: str = kwargs.get('extract_mode', 'ratio')
        # min num parameters to attach to
        self.parameter_threshold: int = kwargs.get('parameter_threshold', 0)
        self.extract_mode_param: dict = kwargs.get('extract_mode_param', 0.25)


class LoRMConfig:
    def __init__(self, **kwargs):
        self.extract_mode: str = kwargs.get('extract_mode', 'ratio')
        self.do_conv: bool = kwargs.get('do_conv', False)
        self.extract_mode_param: dict = kwargs.get('extract_mode_param', 0.25)
        self.parameter_threshold: int = kwargs.get('parameter_threshold', 0)
        module_settings = kwargs.get('module_settings', [])
        default_module_settings = {
            'extract_mode': self.extract_mode,
            'extract_mode_param': self.extract_mode_param,
            'parameter_threshold': self.parameter_threshold,
        }
        module_settings = [{**default_module_settings, **module_setting, } for module_setting in module_settings]
        self.module_settings: List[LormModuleSettingsConfig] = [LormModuleSettingsConfig(**module_setting) for
                                                                module_setting in module_settings]

    def get_config_for_module(self, block_name):
        for setting in self.module_settings:
            contain_pieces = setting.contains.split('|')
            if all(contain_piece in block_name for contain_piece in contain_pieces):
                return setting
            # try replacing the . with _
            contain_pieces = setting.contains.replace('.', '_').split('|')
            if all(contain_piece in block_name for contain_piece in contain_pieces):
                return setting
            # do default
        return LormModuleSettingsConfig(**{
            'extract_mode': self.extract_mode,
            'extract_mode_param': self.extract_mode_param,
            'parameter_threshold': self.parameter_threshold,
        })


NetworkType = Literal['lora', 'locon', 'lorm', 'lokr', 'dora']


def _config_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


class NetworkConfig:
    def __init__(self, **kwargs):
        self.type: NetworkType = kwargs.get('type', 'lora')
        rank = kwargs.get('rank', None)
        linear = kwargs.get('linear', None)
        if rank is not None:
            self.rank: int = rank  # rank for backward compatibility
            self.linear: int = rank
        elif linear is not None:
            self.rank: int = linear
            self.linear: int = linear
        else:
            self.rank: int = 4
            self.linear: int = 4
        self.conv: int = kwargs.get('conv', None)
        self.alpha: float = kwargs.get('alpha', 1.0)
        self.linear_alpha: float = kwargs.get('linear_alpha', self.alpha)
        self.conv_alpha: float = kwargs.get('conv_alpha', self.conv)
        self.dropout: Union[float, None] = kwargs.get('dropout', None)
        if self.type.lower() == 'lokr' and self.dropout:
            # LoKr currently ignores normal dropout; normalize early to avoid per-module warnings.
            self.dropout = None
        self.network_kwargs: dict = kwargs.get('network_kwargs', {}) or {}

        def get_lokr_value(name, default=None, *aliases):
            keys = (name, *aliases)
            for key in keys:
                if key in kwargs:
                    return kwargs[key]
            for key in keys:
                if key in self.network_kwargs:
                    return self.network_kwargs[key]
            return default

        def get_lokr_bool(name, default=False, *aliases):
            return _config_bool(get_lokr_value(name, default, *aliases))

        self.lorm_config: Union[LoRMConfig, None] = None
        lorm = kwargs.get('lorm', None)
        if lorm is not None:
            self.lorm_config: LoRMConfig = LoRMConfig(**lorm)

        if self.type == 'lorm':
            # set linear to arbitrary values so it makes them
            self.linear = 4
            self.rank = 4
            if self.lorm_config.do_conv:
                self.conv = 4

        self.transformer_only = kwargs.get('transformer_only', True)
        
        self.lokr_full_rank = kwargs.get('lokr_full_rank', True)
        if self.lokr_full_rank and self.type.lower() == 'lokr':
            self.linear = 9999999999
            self.linear_alpha = 9999999999
            self.conv = 9999999999
            self.conv_alpha = 9999999999
        # -1 automatically finds the largest factor
        self.lokr_factor = get_lokr_value('lokr_factor', -1, 'factor')

        disable_conv_cp = get_lokr_bool('disable_conv_cp', True)
        self.lokr_use_tucker = (
            get_lokr_bool('lokr_use_tucker', False, 'use_tucker')
            or get_lokr_bool('use_cp', False)
            or get_lokr_bool('use_conv_cp', False)
            or not disable_conv_cp
        )
        self.lokr_use_scalar = get_lokr_bool('lokr_use_scalar', False, 'use_scalar')
        self.lokr_decompose_both = get_lokr_bool('lokr_decompose_both', False, 'decompose_both')
        self.lokr_rank_dropout_scale = get_lokr_bool(
            'lokr_rank_dropout_scale', False, 'rank_dropout_scale'
        )
        self.lokr_weight_decompose = get_lokr_bool(
            'lokr_weight_decompose', False, 'weight_decompose', 'dora_wd'
        )
        self.lokr_wd_on_output = get_lokr_bool('lokr_wd_on_output', True, 'wd_on_output')
        self.lokr_full_matrix = get_lokr_bool('lokr_full_matrix', False, 'full_matrix')
        self.lokr_bypass_mode = get_lokr_bool('lokr_bypass_mode', False, 'bypass_mode')
        self.lokr_rs_lora = get_lokr_bool('lokr_rs_lora', False, 'rs_lora')
        self.lokr_unbalanced_factorization = get_lokr_bool(
            'lokr_unbalanced_factorization', False, 'unbalanced_factorization'
        )
        self.lokr_legacy_factorization = get_lokr_bool(
            'lokr_legacy_factorization', True, 'legacy_factorization'
        )
        if self.lokr_full_rank and self.type.lower() == 'lokr':
            self.lokr_full_matrix = True
        
        # Use the old lokr format
        self.old_lokr_format = kwargs.get('old_lokr_format', False)
        
        # for multi stage models
        self.split_multistage_loras = kwargs.get('split_multistage_loras', True)
        
        # Legacy per-module RAM offloading for network modules.
        self.layer_offloading = kwargs.get('layer_offloading', False)
        
        # start from a pretrained lora. `network_weights` is a legacy alias.
        pretrained_lora_path = kwargs.get('pretrained_lora_path', None)
        if 'pretrained_lora_path' not in kwargs:
            pretrained_lora_path = kwargs.get('network_weights', None)
        self.pretrained_lora_path = pretrained_lora_path
        self.continuation = kwargs.get('continuation', None)

        # Create full-weight diff modules for non-LoRA-compatible leaf layers.
        self.all_layers = kwargs.get('all_layers', False)


AdapterTypes = Literal['t2i', 'ip', 'ip+', 'clip', 'ilora', 'photo_maker', 'control_net', 'control_lora', 'i2v']

CLIPLayer = Literal['penultimate_hidden_states', 'image_embeds', 'last_hidden_state']


class AdapterConfig:
    def __init__(self, **kwargs):
        self.type: AdapterTypes = kwargs.get('type', 't2i')  # t2i, ip, clip, control_net, i2v
        self.in_channels: int = kwargs.get('in_channels', 3)
        self.channels: List[int] = kwargs.get('channels', [320, 640, 1280, 1280])
        self.num_res_blocks: int = kwargs.get('num_res_blocks', 2)
        self.downscale_factor: int = kwargs.get('downscale_factor', 8)
        self.adapter_type: str = kwargs.get('adapter_type', 'full_adapter')
        self.image_dir: str = kwargs.get('image_dir', None)
        self.test_img_path: List[str] = kwargs.get('test_img_path', None)
        if self.test_img_path is not None:
            if isinstance(self.test_img_path, str):
                self.test_img_path = self.test_img_path.split(',')
                self.test_img_path = [p.strip() for p in self.test_img_path]
                self.test_img_path = [p for p in self.test_img_path if p != '']
                
        self.train: str = kwargs.get('train', False)
        self.image_encoder_path: str = kwargs.get('image_encoder_path', None)
        self.name_or_path = kwargs.get('name_or_path', None)

        num_tokens = kwargs.get('num_tokens', None)
        if num_tokens is None and self.type.startswith('ip'):
            if self.type == 'ip+':
                num_tokens = 16
                num_tokens = 16
            elif self.type == 'ip':
                num_tokens = 4

        self.num_tokens: int = num_tokens
        self.train_image_encoder: bool = kwargs.get('train_image_encoder', False)
        self.train_only_image_encoder: bool = kwargs.get('train_only_image_encoder', False)
        if self.train_only_image_encoder:
            self.train_image_encoder = True
        self.train_only_image_encoder_positional_embedding: bool = kwargs.get(
            'train_only_image_encoder_positional_embedding', False)
        self.image_encoder_arch: str = kwargs.get('image_encoder_arch', 'clip')  # clip vit vit_hybrid, safe
        self.safe_reducer_channels: int = kwargs.get('safe_reducer_channels', 512)
        self.safe_channels: int = kwargs.get('safe_channels', 2048)
        self.safe_tokens: int = kwargs.get('safe_tokens', 8)
        self.quad_image: bool = kwargs.get('quad_image', False)

        # clip vision
        self.trigger = kwargs.get('trigger', 'tri993r')
        self.trigger_class_name = kwargs.get('trigger_class_name', None)

        self.class_names = kwargs.get('class_names', [])

        self.clip_layer: CLIPLayer = kwargs.get('clip_layer', None)
        if self.clip_layer is None:
            if self.type.startswith('ip+'):
                self.clip_layer = 'penultimate_hidden_states'
            else:
                self.clip_layer = 'last_hidden_state'

        # text encoder
        self.text_encoder_path: str = kwargs.get('text_encoder_path', None)
        self.text_encoder_arch: str = kwargs.get('text_encoder_arch', 'clip')  # clip t5

        self.train_scaler: bool = kwargs.get('train_scaler', False)
        self.scaler_lr: Optional[float] = kwargs.get('scaler_lr', None)

        # trains with a scaler to easy channel bias but merges it in on save
        self.merge_scaler: bool = kwargs.get('merge_scaler', False)

        # for ilora
        self.head_dim: int = kwargs.get('head_dim', 1024)
        self.num_heads: int = kwargs.get('num_heads', 1)
        self.ilora_down: bool = kwargs.get('ilora_down', True)
        self.ilora_mid: bool = kwargs.get('ilora_mid', True)
        self.ilora_up: bool = kwargs.get('ilora_up', True)
        
        self.pixtral_max_image_size: int = kwargs.get('pixtral_max_image_size', 512)
        self.pixtral_random_image_size: int = kwargs.get('pixtral_random_image_size', False)

        self.flux_only_double: bool = kwargs.get('flux_only_double', False)
        
        # train and use a conv layer to pool the embedding
        self.conv_pooling: bool = kwargs.get('conv_pooling', False)
        self.conv_pooling_stacks: int = kwargs.get('conv_pooling_stacks', 1)
        self.sparse_autoencoder_dim: Optional[int] = kwargs.get('sparse_autoencoder_dim', None)
        
        # for llm adapter
        self.num_cloned_blocks: int = kwargs.get('num_cloned_blocks', 0)
        self.quantize_llm: bool = kwargs.get('quantize_llm', False)
        
        # for control lora only
        lora_config: dict = kwargs.get('lora_config', None)
        if lora_config is not None:
            self.lora_config: NetworkConfig = NetworkConfig(**lora_config)
        else:
            self.lora_config = None
        self.num_control_images: int = kwargs.get('num_control_images', 1)
        # decimal for how often the control is dropped out and replaced with noise 1.0 is 100%
        self.control_image_dropout: float = kwargs.get('control_image_dropout', 0.0)
        self.has_inpainting_input: bool = kwargs.get('has_inpainting_input', False)
        self.invert_inpaint_mask_chance: float = kwargs.get('invert_inpaint_mask_chance', 0.0)
        
        # for subpixel adapter
        self.subpixel_downscale_factor: int = kwargs.get('subpixel_downscale_factor', 8)
        
        # for i2v adapter
        # append the masked start frame. During pretraining we will only do the vision encoder
        self.i2v_do_start_frame: bool = kwargs.get('i2v_do_start_frame', False)


class ValidationItem:
    def __init__(self, **kwargs):
        self.image_path: str = kwargs.get('image_path', '')
        self.prompt: str = kwargs.get('prompt', '')


class ValidationConfig:
    def __init__(self, **kwargs):
        self.validation_items: List[ValidationItem] = [
            item if isinstance(item, ValidationItem) else ValidationItem(**item)
            for item in kwargs.get('validation_items', [])
        ]
        self.resolution: int = kwargs.get('resolution', 512)
        self.validate_every_n_steps: int = kwargs.get(
            'validate_every_n_steps', 10
        )
        self.validation_sigmas: List[float] = kwargs.get(
            'validation_sigmas', [1.0, 0.75, 0.5, 0.25]
        )


class EmbeddingConfig:
    def __init__(self, **kwargs):
        self.trigger = kwargs.get('trigger', 'custom_embedding')
        self.tokens = kwargs.get('tokens', 4)
        self.init_words = kwargs.get('init_words', '*')
        self.save_format = kwargs.get('save_format', 'safetensors')
        self.trigger_class_name = kwargs.get('trigger_class_name', None)  # used for inverted masked prior


class DecoratorConfig:
    def __init__(self, **kwargs):
        self.num_tokens: str = kwargs.get('num_tokens', 4)


ContentOrStyleType = Literal['balanced', 'style', 'content']
LossTarget = Literal['noise', 'source', 'unaugmented', 'differential_noise']


class TrainConfig:
    def __init__(self, **kwargs):
        from toolkit.training_phases import validate_finite_training_config
        validate_finite_training_config(kwargs)
        self.noise_scheduler = kwargs.get('noise_scheduler', 'ddpm')
        self.content_or_style: ContentOrStyleType = kwargs.get('content_or_style', 'balanced')
        self.content_or_style_reg: ContentOrStyleType = kwargs.get('content_or_style_reg', self.content_or_style)
        self.steps: int = kwargs.get('steps', 1000)
        self.phases = kwargs.get('phases', None)
        self.save_on_phase_change: bool = kwargs.get('save_on_phase_change', True)
        self.lr = kwargs.get('lr', 1e-6)
        self.unet_lr = kwargs.get('unet_lr', self.lr)
        self.text_encoder_lr = kwargs.get('text_encoder_lr', self.lr)
        self.refiner_lr = kwargs.get('refiner_lr', self.lr)
        self.embedding_lr = kwargs.get('embedding_lr', self.lr)
        self.adapter_lr = kwargs.get('adapter_lr', self.lr)
        self.optimizer = kwargs.get('optimizer', 'adamw')
        self.optimizer_params = kwargs.get('optimizer_params', {})
        if self.optimizer.lower() == 'adamconvrot' and self.optimizer_params.get('fused', False):
            raise ValueError("AdamConvRot fused=True is incompatible with training gradient clipping and OOM recovery")
        self.lr_scheduler = kwargs.get('lr_scheduler', 'constant')
        self.lr_scheduler_params = kwargs.get('lr_scheduler_params', {})
        self.min_denoising_steps: int = kwargs.get('min_denoising_steps', 0)
        self.max_denoising_steps: int = kwargs.get('max_denoising_steps', 999)
        self.batch_size: int = kwargs.get('batch_size', 1)
        self.orig_batch_size: int = self.batch_size
        self.dtype: str = kwargs.get('dtype', 'fp32')
        self.xformers = kwargs.get('xformers', False)
        self.sdp = kwargs.get('sdp', False)
        # see https://huggingface.co/docs/diffusers/main/optimization/attention_backends#available-backends for options
        self.attention_backend: str = kwargs.get('attention_backend', 'native')  # native, flash, _flash_3_hub, _flash_3, 
        self.train_unet = kwargs.get('train_unet', True)
        self.train_text_encoder = kwargs.get('train_text_encoder', False)
        self.train_refiner = kwargs.get('train_refiner', True)
        self.train_turbo = kwargs.get('train_turbo', False)
        self.show_turbo_outputs = kwargs.get('show_turbo_outputs', False)
        self.min_snr_gamma = kwargs.get('min_snr_gamma', None)
        self.snr_gamma = kwargs.get('snr_gamma', None)
        # trains a gamma, offset, and scale to adjust loss to adapt to timestep differentials
        # this should balance the learning rate across all timesteps over time
        self.learnable_snr_gos = kwargs.get('learnable_snr_gos', False)
        self.noise_offset = kwargs.get('noise_offset', 0.0)
        self.skip_first_sample = kwargs.get('skip_first_sample', False)
        self.force_first_sample = kwargs.get('force_first_sample', False)
        self.gradient_checkpointing = kwargs.get('gradient_checkpointing', True)
        self.weight_jitter = kwargs.get('weight_jitter', 0.0)
        self.merge_network_on_save = kwargs.get('merge_network_on_save', False)
        self.merge_network_on_save_strength = kwargs.get('merge_network_on_save_strength', 1.0)
        self.max_grad_norm = kwargs.get('max_grad_norm', 1.0)
        self.start_step = kwargs.get('start_step', None)
        self.free_u = kwargs.get('free_u', False)
        self.adapter_assist_name_or_path: Optional[str] = kwargs.get('adapter_assist_name_or_path', None)
        self.adapter_assist_type: Optional[str] = kwargs.get('adapter_assist_type', 't2i')  # t2i, control_net
        self.noise_multiplier = kwargs.get('noise_multiplier', 1.0)
        self.target_noise_multiplier = kwargs.get('target_noise_multiplier', 1.0)
        self.random_noise_multiplier = kwargs.get('random_noise_multiplier', 0.0)
        self.do_signal_correction_noise = kwargs.get('do_signal_correction_noise', False)
        # batch noise correction adds other images in the batch as noise to correct away from other images
        self.do_batch_noise_correction = kwargs.get('do_batch_noise_correction', False)
        self.batch_noise_correction_scale = kwargs.get('batch_noise_correction_scale', 0.1)
        self.do_signal_amplification = kwargs.get('do_signal_amplification', False)
        self.signal_amplification_strength = kwargs.get('signal_amplification_strength', 0.5)
        
        self.signal_correction_noise_scale = kwargs.get('signal_correction_noise_scale', 1.0)
        self.random_noise_shift = kwargs.get('random_noise_shift', 0.0)
        self.img_multiplier = kwargs.get('img_multiplier', 1.0)
        self.noisy_latent_multiplier = kwargs.get('noisy_latent_multiplier', 1.0)
        self.negative_prompt = kwargs.get('negative_prompt', None)
        self.max_negative_prompts = kwargs.get('max_negative_prompts', 1)
        # multiplier applied to loos on regularization images
        self.reg_weight = kwargs.get('reg_weight', 1.0)
        self.num_train_timesteps = kwargs.get('num_train_timesteps', 1000)
        self.first_timestep_chance = _validate_probability(
            kwargs.get('first_timestep_chance', 0.0), 'first_timestep_chance'
        )
        # automatically adapte the vae scaling based on the image norm
        self.adaptive_scaling_factor = kwargs.get('adaptive_scaling_factor', False)

        # dropout that happens before encoding. It functions independently per text encoder
        self.prompt_dropout_prob = kwargs.get('prompt_dropout_prob', 0.0)

        # match the norm of the noise before computing loss. This will help the model maintain its
        # current understandin of the brightness of images.

        self.match_noise_norm = kwargs.get('match_noise_norm', False)

        # set to -1 to accumulate gradients for entire epoch
        # warning, only do this with a small dataset or you will run out of memory
        # This is legacy but left in for backwards compatibility
        self.gradient_accumulation_steps = kwargs.get('gradient_accumulation_steps', 1)

        # this will do proper gradient accumulation where you will not see a step until the end of the accumulation
        # the method above will show a step every accumulation
        self.gradient_accumulation = kwargs.get('gradient_accumulation', 1)
        if self.gradient_accumulation > 1:
            if self.gradient_accumulation_steps != 1:
                raise ValueError("gradient_accumulation and gradient_accumulation_steps are mutually exclusive")

        # short long captions will double your batch size. This only works when a dataset is
        # prepared with a json caption file that has both short and long captions in it. It will
        # Double up every image and run it through with both short and long captions. The idea
        # is that the network will learn how to generate good images with both short and long captions
        self.short_and_long_captions = kwargs.get('short_and_long_captions', False)
        # if above is NOT true, this will make it so the long caption foes to te2 and the short caption goes to te1 for sdxl only
        self.short_and_long_captions_encoder_split = kwargs.get('short_and_long_captions_encoder_split', False)

        # basically gradient accumulation but we run just 1 item through the network
        # and accumulate gradients. This can be used as basic gradient accumulation but is very helpful
        # for training tricks that increase batch size but need a single gradient step
        self.single_item_batching = kwargs.get('single_item_batching', False)

        match_adapter_assist = kwargs.get('match_adapter_assist', False)
        self.match_adapter_chance = kwargs.get('match_adapter_chance', 0.0)
        self.loss_target: LossTarget = kwargs.get('loss_target',
                                                  'noise')  # noise, source, unaugmented, differential_noise

        # When a mask is passed in a dataset, and this is true,
        # we will predict noise without a the LoRa network and use the prediction as a target for
        # unmasked reign. It is unmasked regularization basically
        self.inverted_mask_prior = kwargs.get('inverted_mask_prior', False)
        self.inverted_mask_prior_multiplier = kwargs.get('inverted_mask_prior_multiplier', 0.5)
        
        # DOP will will run the same image and prompt through the network without the trigger word blank and use it as a target
        self.diff_output_preservation = kwargs.get('diff_output_preservation', False)
        self.source_preservation = kwargs.get('source_preservation', {'mode': 'none'})
        self.diff_output_preservation_multiplier = kwargs.get('diff_output_preservation_multiplier', 1.0)
        # If the trigger word is in the prompt, we will use this class name to replace it eg. "sks woman" -> "woman"
        self.diff_output_preservation_class = kwargs.get('diff_output_preservation_class', '')
        
        # blank prompt preservation will preserve the model's knowledge of a blank prompt
        self.blank_prompt_preservation = kwargs.get('blank_prompt_preservation', False)
        self.blank_prompt_preservation_multiplier = kwargs.get('blank_prompt_preservation_multiplier', 1.0)

        # Online SEGA teacher distillation. Disabled by default; currently used by Flux2/Klein LoRA training.
        self.sega_distill = bool(kwargs.get('sega_distill', False))
        self.sega_distill_weight = float(kwargs.get('sega_distill_weight', 1.0))
        self.sega_distill_base_resolution = float(kwargs.get('sega_distill_base_resolution', 1024))
        self.sega_distill_strength = float(kwargs.get('sega_distill_strength', 1.0))
        self.sega_distill_min_scale = float(kwargs.get('sega_distill_min_scale', 0.5))
        self.sega_distill_max_scale = float(kwargs.get('sega_distill_max_scale', 2.0))
        self.sega_distill_on_reg = bool(kwargs.get('sega_distill_on_reg', False))
        
        # legacy
        if match_adapter_assist and self.match_adapter_chance == 0.0:
            self.match_adapter_chance = 1.0

        # standardize inputs to the meand std of the model knowledge
        self.standardize_images = kwargs.get('standardize_images', False)

        # if self.train_turbo and not self.noise_scheduler.startswith("euler"):
        #     raise ValueError(f"train_turbo is only supported with euler and wuler_a noise schedulers")

        self.dynamic_noise_offset = kwargs.get('dynamic_noise_offset', False)
        self.do_cfg = kwargs.get('do_cfg', False)
        self.do_random_cfg = kwargs.get('do_random_cfg', False)
        self.cfg_scale = kwargs.get('cfg_scale', 1.0)
        self.max_cfg_scale = kwargs.get('max_cfg_scale', self.cfg_scale)
        self.cfg_rescale = kwargs.get('cfg_rescale', None)
        if self.cfg_rescale is None:
            self.cfg_rescale = self.cfg_scale

        # applies the inverse of the prediction mean and std to the target to correct
        # for norm drift
        self.correct_pred_norm = kwargs.get('correct_pred_norm', False)
        self.correct_pred_norm_multiplier = kwargs.get('correct_pred_norm_multiplier', 1.0)

        self.loss_type = kwargs.get('loss_type', 'mse') # mse, mae, wavelet, pixelspace, mean_flow, pseudo_huber
        
        # do the loss on a timestep to 0 prediction
        self.t0_loss_target = kwargs.get('t0_loss_target', False)
        self.t0_velocity_equiv_weight = kwargs.get('t0_velocity_equiv_weight', False)

        # do additional fft loss
        self.do_fft_loss = kwargs.get('do_fft_loss', False)
        self.do_fft_velocity_equiv_weight = kwargs.get('do_fft_velocity_equiv_weight', False)

        # scale the prediction by this. Increase for more detail, decrease for less
        self.pred_scaler = kwargs.get('pred_scaler', 1.0)

        # repeats the prompt a few times to saturate the encoder
        self.prompt_saturation_chance = kwargs.get('prompt_saturation_chance', 0.0)

        # applies negative loss on the prior to encourage network to diverge from it
        self.do_prior_divergence = kwargs.get('do_prior_divergence', False)

        ema_config: Union[Dict, None] = kwargs.get('ema_config', None)
        # if it is set explicitly to false, leave it false. 
        if ema_config is not None and ema_config.get('use_ema', False):
            ema_config['use_ema'] = True
            print(f"Using EMA")
        else:
            ema_config = {'use_ema': False}

        self.ema_config: EMAConfig = EMAConfig(**ema_config)

        # adds an additional loss to the network to encourage it output a normalized standard deviation
        self.target_norm_std = kwargs.get('target_norm_std', None)
        self.target_norm_std_value = kwargs.get('target_norm_std_value', 1.0)
        self.timestep_type = kwargs.get('timestep_type', 'sigmoid')  # sigmoid, linear, lognorm_blend, next_sample, weighted, one_step, shifted_logit_normal
        self.ltx_strategy = kwargs.get('ltx_strategy', None)
        self.next_sample_timesteps = kwargs.get('next_sample_timesteps', 8)
        self.linear_timesteps = kwargs.get('linear_timesteps', False)
        self.linear_timesteps2 = kwargs.get('linear_timesteps2', False)
        self.disable_sampling = kwargs.get('disable_sampling', False)

        # will cache a blank prompt or the trigger word, and unload the text encoder to cpu
        # will make training faster and use less vram
        self.unload_text_encoder = kwargs.get('unload_text_encoder', False)
        # will toggle all datasets to cache text embeddings
        self.cache_text_embeddings: bool = kwargs.get('cache_text_embeddings', False)
        self.pool_datasets: bool = kwargs.get('pool_datasets', False)
        # for swapping which parameters are trained during training
        self.do_paramiter_swapping = kwargs.get('do_paramiter_swapping', False)
        # 0.1 is 10% of the parameters active at a time lower is less vram, higher is more
        self.paramiter_swapping_factor = kwargs.get('paramiter_swapping_factor', 0.1)
        # bypass the guidance embedding for training. For open flux with guidance embedding
        self.bypass_guidance_embedding = kwargs.get('bypass_guidance_embedding', False)
        
        # diffusion feature extractor
        self.latent_feature_extractor_path = kwargs.get('latent_feature_extractor_path', None)
        self.latent_feature_loss_weight = kwargs.get('latent_feature_loss_weight', 1.0)
        
        # we use this in the code, but it really needs to be called latent_feature_extractor as that makes more sense with new architecture
        self.diffusion_feature_extractor_path = kwargs.get('diffusion_feature_extractor_path', self.latent_feature_extractor_path)
        self.diffusion_feature_extractor_weight = kwargs.get('diffusion_feature_extractor_weight', self.latent_feature_loss_weight)
        
        # optimal noise pairing
        self.optimal_noise_pairing_samples = _validate_optimal_noise_pairing_samples(
            kwargs.get('optimal_noise_pairing_samples', 1)
        )
        
        # forces same noise for the same image at a given size.
        self.force_consistent_noise = kwargs.get('force_consistent_noise', False)
        self.blended_blur_noise = kwargs.get('blended_blur_noise', False)
        
        # contrastive loss
        self.do_guidance_loss = kwargs.get('do_guidance_loss', False)
        self.guidance_loss_target: Union[int, List[int, int]] = kwargs.get('guidance_loss_target', 3.0)
        self.do_guidance_loss_cfg_zero: bool = kwargs.get('do_guidance_loss_cfg_zero', False)
        self.guidance_loss_schedule: Literal['constant', 'sigma'] = kwargs.get(
            'guidance_loss_schedule', 'constant'
        )
        if self.guidance_loss_schedule not in {'constant', 'sigma'}:
            raise ValueError(
                "guidance_loss_schedule must be either 'constant' or 'sigma'"
            )
        self.unconditional_prompt: str = kwargs.get('unconditional_prompt', '')
        if isinstance(self.guidance_loss_target, tuple):
            self.guidance_loss_target = list(self.guidance_loss_target)

        self.do_differential_guidance = kwargs.get('do_differential_guidance', False)
        self.differential_guidance_scale = kwargs.get('differential_guidance_scale', 3.0)

        # for multi stage models, how often to switch the boundary
        self.switch_boundary_every: int = kwargs.get('switch_boundary_every', 1)

        # stabilizes empty prompts to be zeroed predictions
        self.do_blank_stabilization = kwargs.get('do_blank_stabilization', False)
        
        self.audio_loss_multiplier = kwargs.get("audio_loss_multiplier", 1.0)
        
        # will throw detailed error when it goes over
        self.max_loss_debug: bool = kwargs.get("max_loss_debug", False)
        # will clip the loss to this amount to prevent wild outliers
        self.max_loss: Optional[float] = kwargs.get("max_loss", None)
        self.validation_config: Optional[ValidationConfig] = None
        validation_config = kwargs.get('validation_config', None)
        if validation_config is not None:
            if isinstance(validation_config, ValidationConfig):
                self.validation_config = validation_config
            else:
                self.validation_config = ValidationConfig(**validation_config)
        # HiDream-I1/E1 MoE router load-balancing loss. Other model families ignore it.
        self.moe_aux_loss_alpha: float = kwargs.get("moe_aux_loss_alpha", 0.01)


ModelArch = Literal['sd1', 'sd2', 'sd3', 'sdxl', 'pixart', 'pixart_sigma', 'auraflow', 'flux', 'flex1', 'flex2', 'lumina2', 'vega', 'ssd', 'wan21', 'flux2', 'flux2_klein_4b', 'flux2_klein_9b', 'asymflux2_klein_9b', 'zimage', 'ltx2', 'ltx2.3', 'ideogram4', 'i1', 'prx_pixel', 'boogu_image', 'boogu_image_edit', 'boogu_image_turbo', 'anima', 'mageflow', 'mageflow_edit', 'minimax_h3', 'minimax_h3_ref2va', 'minimax_h3_vsa', 'minimax_h3_vsa_v2', 'minimax_h3_omni', 'p_h3_image', 'minimax_h3_image']
LayerOffloadingBackend = Literal['block', 'legacy']
QuantizationKernel = Literal['auto', 'triton', 'torch']

QUANTIZATION_KERNELS = {'auto', 'triton', 'torch'}
MIN_QUANTIZATION_WORKSPACE_MB = 1
MAX_QUANTIZATION_WORKSPACE_MB = 4096


def _normalize_quantize_kwargs(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(
            f"model.quantize_kwargs must be a mapping, got {type(value).__name__}"
        )

    normalized = dict(value)
    kernel = normalized.get('kernel')
    if kernel is not None and (
        not isinstance(kernel, str) or kernel not in QUANTIZATION_KERNELS
    ):
        raise ValueError(
            "model.quantize_kwargs.kernel must be one of "
            f"{sorted(QUANTIZATION_KERNELS)}, got {kernel!r}"
        )

    max_workspace_mb = normalized.get('max_workspace_mb')
    if max_workspace_mb is not None:
        if isinstance(max_workspace_mb, bool) or not isinstance(max_workspace_mb, int):
            raise ValueError(
                "model.quantize_kwargs.max_workspace_mb must be an integer between "
                f"{MIN_QUANTIZATION_WORKSPACE_MB} and {MAX_QUANTIZATION_WORKSPACE_MB}, "
                f"got {max_workspace_mb!r}"
            )
        if not MIN_QUANTIZATION_WORKSPACE_MB <= max_workspace_mb <= MAX_QUANTIZATION_WORKSPACE_MB:
            raise ValueError(
                "model.quantize_kwargs.max_workspace_mb must be between "
                f"{MIN_QUANTIZATION_WORKSPACE_MB} and {MAX_QUANTIZATION_WORKSPACE_MB}, "
                f"got {max_workspace_mb}"
            )

    for key in ('include', 'exclude'):
        patterns = normalized.get(key)
        if patterns is None:
            continue
        if not isinstance(patterns, list) or any(
            not isinstance(pattern, str) or not pattern.strip()
            for pattern in patterns
        ):
            raise ValueError(
                f"model.quantize_kwargs.{key} must be a list of non-empty strings"
            )
        normalized[key] = list(patterns)

    return normalized


def _is_orbit_qtype(value: Any) -> bool:
    return str(value or '').split('|', 1)[0].lower().startswith('orbit')


def _is_orbit4_qtype(value: Any) -> bool:
    return str(value or '').split('|', 1)[0].lower() == 'orbit4'


def _is_convrot_qtype(value: Any) -> bool:
    qtype = str(value or '').split('|', 1)[0].lower()
    return qtype in {
        'convrot4',
        'convrot8',
        'convrotbitnet',
        'convrotcomfyw4a4',
    } or qtype.startswith('convrotint')


def apply_orbit4_low_vram_training_defaults(
    model_config: Dict[str, Any],
    train_config: Dict[str, Any],
    dataset_configs: Optional[List[Dict[str, Any]]] = None,
) -> bool:
    """Fill the Orbit4 low-VRAM training profile without replacing YAML values.

    This works on raw configuration mappings so dataset caching is established
    before ``DatasetConfig`` and the device-state presets are constructed. Every
    value uses ``setdefault``: an explicit YAML value, including ``False``, wins.
    """

    orbit4_enabled = (
        bool(model_config.get('quantize'))
        and _is_orbit4_qtype(model_config.get('qtype'))
    ) or (
        bool(model_config.get('quantize_te'))
        and _is_orbit4_qtype(model_config.get('qtype_te'))
    )
    if not bool(model_config.get('low_vram')) or not orbit4_enabled:
        return False

    train_config.setdefault('batch_size', 1)
    train_config.setdefault('gradient_checkpointing', True)
    train_config.setdefault('optimizer', 'adamw8bit')

    cache_text_embeddings = False
    if not bool(train_config.get('train_text_encoder', False)):
        train_config.setdefault('cache_text_embeddings', True)
        train_config.setdefault('unload_text_encoder', True)
        cache_text_embeddings = bool(train_config.get('cache_text_embeddings'))

    for dataset_config in dataset_configs or []:
        if not isinstance(dataset_config, dict):
            continue
        dataset_config.setdefault('cache_latents_to_disk', True)
        if cache_text_embeddings:
            dataset_config.setdefault('cache_text_embeddings', True)

    return True

def _normalize_model_ref(value: Optional[str]) -> str:
    return str(value or '').strip().replace('\\', '/').lower()


def _normalize_arch(value: Optional[str]) -> str:
    return str(value or '').strip().lower().split(':', 1)[0]


def _looks_like_flex_ref(model_ref: str) -> bool:
    return (
        '/flex.1' in model_ref
        or model_ref.startswith('flex.1')
        or '/flex.2' in model_ref
        or model_ref.startswith('flex.2')
    )


def get_flux_guidance_bypass_policy(model_config: "ModelConfig") -> str:
    arch_candidates = {
        _normalize_arch(getattr(model_config, 'arch_original', None)),
        _normalize_arch(getattr(model_config, 'arch', None)),
    }
    arch_candidates.discard('')
    model_ref = _normalize_model_ref(getattr(model_config, 'name_or_path', None))

    # Keep model.use_flux_cfg's existing Flux behavior: it trains by bypassing the Flux guidance embedding.
    if getattr(model_config, 'use_flux_cfg', False) and (
        getattr(model_config, 'is_flux', False) or bool(arch_candidates & {'flux', 'flux_kontext'})
    ):
        return 'required'

    if arch_candidates & {'flex1', 'flex2'} or _looks_like_flex_ref(model_ref):
        return 'required'

    if arch_candidates:
        return 'forbidden'

    return 'unspecified'


class ModelConfig:
    def __init__(self, **kwargs):
        self.name_or_path: str = kwargs.get('name_or_path', None)
        # name or path is updated on fine tuning. Keep a copy of the original
        self.name_or_path_original: str = self.name_or_path
        self.is_v2: bool = kwargs.get('is_v2', False)
        self.is_xl: bool = kwargs.get('is_xl', False)
        self.is_pixart: bool = kwargs.get('is_pixart', False)
        self.is_pixart_sigma: bool = kwargs.get('is_pixart_sigma', False)
        self.is_auraflow: bool = kwargs.get('is_auraflow', False)
        self.is_v3: bool = kwargs.get('is_v3', False)
        self.is_flux: bool = kwargs.get('is_flux', False)
        self.is_lumina2: bool = kwargs.get('is_lumina2', False)
        if self.is_pixart_sigma:
            self.is_pixart = True
        self.use_flux_cfg = kwargs.get('use_flux_cfg', False)
        self.is_ssd: bool = kwargs.get('is_ssd', False)
        self.is_vega: bool = kwargs.get('is_vega', False)
        self.is_v_pred: bool = kwargs.get('is_v_pred', False)
        self.dtype: str = kwargs.get('dtype', 'float16')
        self.vae_path = kwargs.get('vae_path', None)
        self.refiner_name_or_path = kwargs.get('refiner_name_or_path', None)
        self._original_refiner_name_or_path = self.refiner_name_or_path
        self.refiner_start_at = kwargs.get('refiner_start_at', 0.5)
        self.lora_path = kwargs.get('lora_path', None)
        self.base_lora_path = kwargs.get('base_lora_path', None)
        if self.base_lora_path == '':
            self.base_lora_path = None
        base_lora_strength = kwargs.get('base_lora_strength', 1.0)
        if base_lora_strength is None:
            base_lora_strength = 1.0
        self.base_lora_strength = float(base_lora_strength)
        # mainly for decompression loras for distilled models
        self.assistant_lora_path = kwargs.get('assistant_lora_path', None)
        self.inference_lora_path = kwargs.get('inference_lora_path', None)
        self.latent_space_version = kwargs.get('latent_space_version', None)

        # only for SDXL models for now
        self.use_text_encoder_1: bool = kwargs.get('use_text_encoder_1', True)
        self.use_text_encoder_2: bool = kwargs.get('use_text_encoder_2', True)

        self.experimental_xl: bool = kwargs.get('experimental_xl', False)

        if self.name_or_path is None:
            raise ValueError('name_or_path must be specified')

        if self.is_ssd:
            # sed sdxl as true since it is mostly the same architecture
            self.is_xl = True

        if self.is_vega:
            self.is_xl = True

        # for text encoder quant. Only works with pixart currently
        self.text_encoder_bits = kwargs.get('text_encoder_bits', 16)  # 16, 8, 4
        self.unet_path = kwargs.get("unet_path", None)
        self.unet_sample_size = kwargs.get("unet_sample_size", None)
        self.vae_device = kwargs.get("vae_device", None)
        model_ref = str(kwargs.get("name_or_path", ""))
        is_kromoss = (
            model_ref == "lodestones/Kromoss" or model_ref.startswith("lodestones/Kromoss/")
            or str(kwargs.get("arch", "")).startswith("moss_image:kromoss")
        )
        self.vae_dtype = kwargs.get("vae_dtype", "fp32" if is_kromoss else self.dtype)
        self.te_device = kwargs.get("te_device", None)
        self.te_dtype = kwargs.get("te_dtype", self.dtype)

        # only for flux for now
        self.quantize = kwargs.get("quantize", False)
        self.quantize_te = kwargs.get("quantize_te", self.quantize)
        self.qtype = kwargs.get("qtype", "qfloat8")
        self.qtype_te = kwargs.get("qtype_te", "qfloat8")
        self.quantize_cache = kwargs.get("quantize_cache", True)
        self.quantize_cache_dir = kwargs.get("quantize_cache_dir", None)
        self.low_vram = kwargs.get("low_vram", False)
        self.attn_masking = kwargs.get("attn_masking", False)
        if self.attn_masking and not self.is_flux:
            raise ValueError("attn_masking is only supported with flux models currently")
        # for targeting a specific layers
        self.ignore_if_contains: Optional[List[str]] = kwargs.get("ignore_if_contains", None)
        self.only_if_contains: Optional[List[str]] = kwargs.get("only_if_contains", None)
        self.quantize_kwargs: Dict[str, Any] = _normalize_quantize_kwargs(
            kwargs.get("quantize_kwargs", {})
        )
        
        # splits the model over the available gpus WIP
        self.split_model_over_gpus = kwargs.get("split_model_over_gpus", False)
        if self.split_model_over_gpus and not self.is_flux:
            raise ValueError("split_model_over_gpus is only supported with flux models currently")
        self.split_model_other_module_param_count_scale = kwargs.get("split_model_other_module_param_count_scale", 0.3)
        
        self.te_name_or_path = kwargs.get("te_name_or_path", None)
        
        self.arch: ModelArch = kwargs.get("arch", None)
        self.arch_original: Optional[str] = self.arch
        
        # auto memory management, only for some models
        self.auto_memory = kwargs.get("auto_memory", False)
        # auto memory is deprecated, use layer offloading instead
        if self.auto_memory:
            print("auto_memory is deprecated, use layer_offloading instead")
        self._layer_offloading_explicit = "layer_offloading" in kwargs
        self.layer_offloading = kwargs.get("layer_offloading", self.auto_memory )
        self._layer_offloading_backend_explicit = "layer_offloading_backend" in kwargs
        self.layer_offloading_backend: LayerOffloadingBackend = kwargs.get("layer_offloading_backend", "block")
        if self.layer_offloading_backend not in {"block", "legacy"}:
            raise ValueError(
                f"layer_offloading_backend must be 'block' or 'legacy', got {self.layer_offloading_backend}"
            )
        if self.layer_offloading and self.qtype == "qfloat8":
            self.qtype = "float8"
        if self.layer_offloading and self.qtype_te == "qfloat8":
            self.qtype_te = "float8"
            
        # Mac mps only works with torachao uint
        if torch.backends.mps.is_available() and self.qtype == "qfloat8":
            self.qtype = "int8"
        if torch.backends.mps.is_available() and self.qtype_te == "qfloat8":
            self.qtype_te = "int8"
        
        # 0 is off and 1.0 is 100% of the layers/blocks, depending on backend.
        self._layer_offloading_transformer_percent_explicit = (
            "layer_offloading_transformer_percent" in kwargs
        )
        self._layer_offloading_text_encoder_percent_explicit = (
            "layer_offloading_text_encoder_percent" in kwargs
        )
        self.layer_offloading_transformer_percent = kwargs.get("layer_offloading_transformer_percent", 1.0)
        self.layer_offloading_text_encoder_percent = kwargs.get("layer_offloading_text_encoder_percent", 1.0)

        # can be used to load the extras like text encoder or vae from here
        # only setup for some models but will prevent having to download the te for
        # 20 different model variants
        self.extras_name_or_path = kwargs.get("extras_name_or_path", self.name_or_path)
        
        # path to an accuracy recovery adapter, either local or remote
        self.accuracy_recovery_adapter = kwargs.get("accuracy_recovery_adapter", None)
        
        # parse ARA from qtype
        if self.qtype is not None and "|" in self.qtype:
            self.qtype, self.accuracy_recovery_adapter = self.qtype.split('|')

        # compile the model with torch compile
        self.compile = kwargs.get("compile", False)
        
        if self.compile and self.quantize:
            print("Quantized model detected - allowing torch.compile (experimental)")
        self.block_compile = kwargs.get("block_compile", False)
        self.compile_mode = kwargs.get("compile_mode", "default")
        self.compile_fullgraph = kwargs.get("compile_fullgraph", False)
        self.compile_dynamic = kwargs.get("compile_dynamic", True)
        self.cache_size_limit = kwargs.get("cache_size_limit", None)
        
        # kwargs to pass to the model
        self.model_kwargs = kwargs.get("model_kwargs", {})
        
        # model paths for models that support it
        self.model_paths = kwargs.get("model_paths", {})
        
        self.in_context = kwargs.get("in_context", False)
        
        # allow frontend to pass arch with a color like arch:tag
        # but remove the tag
        if self.arch == 'qwen_image_2:turbo':
            self.model_kwargs = dict(self.model_kwargs)
            self.model_kwargs.setdefault('turbo', True)
        if self.arch == 'moss_image:kromoss_turbo':
            self.model_kwargs = dict(self.model_kwargs)
            self.model_kwargs.setdefault('distillation_lora_path', 'lodestones/Kromoss/8-steps-dmd-lora.safetensors')
            self.model_kwargs.setdefault('sample_shift', 5.0)
            self.model_kwargs.setdefault('uncond_skip_layers', [])
            distillation_path = self.model_kwargs['distillation_lora_path']
            if not isinstance(distillation_path, str) or not distillation_path.strip():
                raise ValueError('Kromoss Turbo requires a nonempty distillation_lora_path')
        if self.arch is not None:
            if ':' in self.arch:
                self.arch = self.arch.split(':')[0]
        
        if self.arch == "flex1":
            self.arch = "flux"
            
        
        # handle migrating to new model arch
        if self.arch is not None:
            # reverse the arch to the old style
            if self.arch == 'sd2':
                self.is_v2 = True
            elif self.arch == 'sd3':
                self.is_v3 = True
            elif self.arch == 'sdxl':
                self.is_xl = True
            elif self.arch == 'pixart':
                self.is_pixart = True
            elif self.arch == 'pixart_sigma':
                self.is_pixart_sigma = True
            elif self.arch == 'auraflow':
                self.is_auraflow = True
            elif self.arch == 'flux':
                self.is_flux = True
            elif self.arch == 'lumina2':
                self.is_lumina2 = True
            elif self.arch == 'vega':
                self.is_vega = True
            elif self.arch == 'ssd':
                self.is_ssd = True
            else:
                pass
        if self.arch is None:
            if kwargs.get('is_v2', False):
                self.arch = 'sd2'
            elif kwargs.get('is_v3', False):
                self.arch = 'sd3'
            elif kwargs.get('is_xl', False):
                self.arch = 'sdxl'
            elif kwargs.get('is_pixart', False):
                self.arch = 'pixart'
            elif kwargs.get('is_pixart_sigma', False):
                self.arch = 'pixart_sigma'
            elif kwargs.get('is_auraflow', False):
                self.arch = 'auraflow'
            elif kwargs.get('is_flux', False):
                self.arch = 'flux'
            elif kwargs.get('is_lumina2', False):
                self.arch = 'lumina2'
            elif kwargs.get('is_vega', False):
                self.arch = 'vega'
            elif kwargs.get('is_ssd', False):
                self.arch = 'ssd'
            else:
                self.arch = 'sd1'
        


class EMAConfig:
    def __init__(self, **kwargs):
        self.use_ema: bool = kwargs.get('use_ema', False)
        self.ema_decay: float = kwargs.get('ema_decay', 0.999)
        # feeds back the decay difference into the parameter
        self.use_feedback: bool = kwargs.get('use_feedback', False)
        self.feedback_rate = _validate_probability(
            kwargs.get('feedback_rate', 0.001), 'ema_config.feedback_rate'
        )
        
        # every update, the params are multiplied by this amount
        # only use for things without a bias like lora
        # similar to a decay in an optimizer but the opposite
        self.param_multiplier: float = kwargs.get('param_multiplier', 1.0)


class ReferenceDatasetConfig:
    def __init__(self, **kwargs):
        # can pass with a side by side pait or a folder with pos and neg folder
        self.pair_folder: str = kwargs.get('pair_folder', None)
        self.pos_folder: str = kwargs.get('pos_folder', None)
        self.neg_folder: str = kwargs.get('neg_folder', None)

        self.network_weight: float = float(kwargs.get('network_weight', 1.0))
        self.pos_weight: float = float(kwargs.get('pos_weight', self.network_weight))
        self.neg_weight: float = float(kwargs.get('neg_weight', self.network_weight))
        # make sure they are all absolute values no negatives
        self.pos_weight = abs(self.pos_weight)
        self.neg_weight = abs(self.neg_weight)

        self.target_class: str = kwargs.get('target_class', '')
        self.size: int = kwargs.get('size', 512)


class SliderTargetConfig:
    def __init__(self, **kwargs):
        self.target_class: str = kwargs.get('target_class', '')
        self.positive: str = kwargs.get('positive', '')
        self.negative: str = kwargs.get('negative', '')
        self.multiplier: float = kwargs.get('multiplier', 1.0)
        self.weight: float = kwargs.get('weight', 1.0)
        self.shuffle: bool = kwargs.get('shuffle', False)


class GuidanceConfig:
    def __init__(self, **kwargs):
        self.target_class: str = kwargs.get('target_class', '')
        self.guidance_scale: float = kwargs.get('guidance_scale', 1.0)
        self.positive_prompt: str = kwargs.get('positive_prompt', '')
        self.negative_prompt: str = kwargs.get('negative_prompt', '')


class SliderConfigAnchors:
    def __init__(self, **kwargs):
        self.prompt = kwargs.get('prompt', '')
        self.neg_prompt = kwargs.get('neg_prompt', '')
        self.multiplier = kwargs.get('multiplier', 1.0)


class SliderConfig:
    def __init__(self, **kwargs):
        targets = kwargs.get('targets', [])
        anchors = kwargs.get('anchors', [])
        anchors = [SliderConfigAnchors(**anchor) for anchor in anchors]
        self.anchors: List[SliderConfigAnchors] = anchors
        self.resolutions: List[List[int]] = kwargs.get('resolutions', [[512, 512]])
        self.prompt_file: str = kwargs.get('prompt_file', None)
        self.prompt_tensors: str = kwargs.get('prompt_tensors', None)
        self.batch_full_slide: bool = kwargs.get('batch_full_slide', True)
        self.use_adapter: bool = kwargs.get('use_adapter', None)  # depth
        self.adapter_img_dir = kwargs.get('adapter_img_dir', None)
        self.low_ram = kwargs.get('low_ram', False)

        # expand targets if shuffling
        from toolkit.prompt_utils import get_slider_target_permutations
        self.targets: List[SliderTargetConfig] = []
        targets = [SliderTargetConfig(**target) for target in targets]
        # do permutations if shuffle is true
        print(f"Building slider targets")
        for target in targets:
            if target.shuffle:
                target_permutations = get_slider_target_permutations(target, max_permutations=8)
                self.targets = self.targets + target_permutations
            else:
                self.targets.append(target)
        print(f"Built {len(self.targets)} slider targets (with permutations)")

ControlTypes = Literal['depth', 'line', 'pose', 'inpaint', 'mask', 'sapiens2_mask']

class DatasetConfig:
    """
    Dataset config for sd-datasets

    """

    def __init__(self, **kwargs):
        self.batch_size: Union[int, None] = kwargs.get('batch_size', None)
        self.type = kwargs.get('type', 'image')  # sd, slider, reference
        # will be legacy
        self.folder_path: str = kwargs.get('folder_path', None)
        # can be json or folder path
        self.dataset_path: str = kwargs.get('dataset_path', None)
        self.encrypted: bool = kwargs.get('encrypted', False)

        self.default_caption: str = kwargs.get('default_caption', None)
        # trigger word for just this dataset
        self.trigger_word: str = kwargs.get('trigger_word', None)
        if self.trigger_word is not None and not isinstance(self.trigger_word, str):
            raise ValueError('Dataset trigger_word must be a string or null')
        if isinstance(self.trigger_word, str) and not self.trigger_word.strip():
            self.trigger_word = None
        # Keep explicit overrides distinct from global fallback, including for regularization.
        self.has_own_trigger_word = bool(self.trigger_word)
        # Caption and embedding-cache code reads these even when preservation is off.
        self.diff_output_preservation: bool = kwargs.get('diff_output_preservation', False)
        self.diff_output_preservation_class: str = kwargs.get('diff_output_preservation_class', '')
        random_triggers = kwargs.get('random_triggers', [])
        # if they are a string, load them from a file
        if isinstance(random_triggers, str) and os.path.exists(random_triggers):
            with open(random_triggers, 'r') as f:
                random_triggers = f.read().splitlines()
                # remove empty lines
                random_triggers = [line for line in random_triggers if line.strip() != '']
        self.random_triggers: List[str] = random_triggers
        self.random_triggers_max: int = kwargs.get('random_triggers_max', 1)
        self.caption_ext: str = kwargs.get('caption_ext', '.txt')
        # if caption_ext doesnt start with a dot, add it
        if self.caption_ext and not self.caption_ext.startswith('.'):
            self.caption_ext = '.' + self.caption_ext
        self.random_scale: bool = kwargs.get('random_scale', False)
        self.random_crop: bool = kwargs.get('random_crop', False)
        self.resolution: int = kwargs.get('resolution', 512)
        self.scale: float = kwargs.get('scale', 1.0)
        self.buckets: bool = kwargs.get('buckets', True)
        self.bucket_tolerance: int = kwargs.get('bucket_tolerance', 64)
        self.is_reg: bool = kwargs.get('is_reg', False)
        self.role = kwargs.get('role', 'training')
        if self.role not in ('training', 'source_preservation'):
            raise ValueError('Unknown training dataset role')
        self.prior_reg: bool = kwargs.get('prior_reg', False)
        self.network_weight: float = float(kwargs.get('network_weight', 1.0))
        self.token_dropout_rate: float = float(kwargs.get('token_dropout_rate', 0.0))
        self.shuffle_tokens: bool = kwargs.get('shuffle_tokens', False)
        self.caption_dropout_rate: float = float(kwargs.get('caption_dropout_rate', 0.0))
        self.keep_tokens: int = kwargs.get('keep_tokens', 0)  # #of first tokens to always keep unless caption dropped
        self.flip_x: bool = kwargs.get('flip_x', False)
        self.flip_y: bool = kwargs.get('flip_y', False)
        self.augments: List[str] = kwargs.get('augments', [])
        self.control_path: Union[str,List[str]] = kwargs.get('control_path', None)  # depth maps, etc
        # Pull random control image(s) from the same folder as each source image.
        self.control_from_same_folder: bool = kwargs.get('control_from_same_folder', False)
        self.num_controls_from_same_folder: int = kwargs.get('num_controls_from_same_folder', 1)
        if self.control_path == '':
            self.control_path = None
        
        # handle multi control inputs from the ui. It is just easier to handle it here for a cleaner ui experience
        control_path_1 = kwargs.get('control_path_1', None)
        control_path_2 = kwargs.get('control_path_2', None)
        control_path_3 = kwargs.get('control_path_3', None)
        
        if any([control_path_1, control_path_2, control_path_3]):
            control_paths = []
            if control_path_1:
                control_paths.append(control_path_1)
            if control_path_2:
                control_paths.append(control_path_2)
            if control_path_3:
                control_paths.append(control_path_3)
            self.control_path = control_paths
        
        # color for transparent reigon of control images with transparency
        self.control_transparent_color: List[int] = kwargs.get('control_transparent_color', [0, 0, 0])
        # inpaint images should be png/webp/jxl images with alpha channel. The alpha 0 (invisible) section will
        # be the part conditioned to be inpainted. The alpha 1 (visible) section will be the part that is ignored
        self.inpaint_path: Union[str,List[str]] = kwargs.get('inpaint_path', None)
        # instead of cropping ot match image, it will serve the full size control image (clip images ie for ip adapters)
        self.full_size_control_images: bool = kwargs.get('full_size_control_images', True)
        self.alpha_mask: bool = kwargs.get('alpha_mask', False)  # if true, will use alpha channel as mask
        self.mask_path: str = kwargs.get('mask_path',
                                         None)  # focus mask (black and white. White has higher loss than black)
        self.unconditional_path: str = kwargs.get('unconditional_path',
                                                  None)  # path where matching unconditional images are located
        self.invert_mask: bool = kwargs.get('invert_mask', False)  # invert mask
        self.mask_min_value: float = kwargs.get('mask_min_value', 0.0)  # min value for . 0 - 1
        self.poi: Union[str, None] = kwargs.get('poi',
                                                None)  # if one is set and in json data, will be used as auto crop scale point of interes
        self.use_short_captions: bool = kwargs.get('use_short_captions', False)  # if true, will use 'caption_short' from json
        self.num_repeats: int = kwargs.get('num_repeats', 1)  # number of times to repeat dataset
        # cache latents will store them in memory
        self.cache_latents: bool = kwargs.get('cache_latents', False)
        # cache latents to disk will store them on disk. If both are true, it will save to disk, but keep in memory
        self.cache_latents_to_disk: bool = kwargs.get('cache_latents_to_disk', False)
        # One bounded CPU image decode ahead during cold latent caching only.
        self.latent_decode_prefetch: bool = kwargs.get('latent_decode_prefetch', True)
        # Persist compact source pixels/audio alongside latents for training
        # modes such as D-OPSD that need the original media after caching.
        self.cache_tensors_to_disk: bool = kwargs.get('cache_tensors_to_disk', False)
        self.cache_clip_vision_to_disk: bool = kwargs.get('cache_clip_vision_to_disk', False)
        self.cache_text_embeddings: bool = kwargs.get('cache_text_embeddings', False)
        self.load_image_when_caching_latents: bool = kwargs.get('load_image_when_caching_latents', False)

        self.standardize_images: bool = kwargs.get('standardize_images', False)

        # https://albumentations.ai/docs/api_reference/augmentations/transforms
        # augmentations are returned as a separate image and cannot currently be cached
        self.augmentations: List[dict] = kwargs.get('augmentations', None)
        self.shuffle_augmentations: bool = kwargs.get('shuffle_augmentations', False)

        has_augmentations = self.augmentations is not None and len(self.augmentations) > 0

        if (len(self.augments) > 0 or has_augmentations) and (self.cache_latents or self.cache_latents_to_disk):
            print(f"WARNING: Augments are not supported with caching latents. Setting cache_latents to False")
            self.cache_latents = False
            self.cache_latents_to_disk = False

        # legacy compatability
        legacy_caption_type = kwargs.get('caption_type', None)
        if legacy_caption_type:
            self.caption_ext = legacy_caption_type
        self.caption_type = self.caption_ext
        self.guidance_type: GuidanceType = kwargs.get('guidance_type', 'targeted')

        # ip adapter / reference dataset
        self.clip_image_path: str = kwargs.get('clip_image_path', None)  # depth maps, etc
        # get the clip image randomly from the same folder as the image. Useful for folder grouped pairs.
        self.clip_image_from_same_folder: bool = kwargs.get('clip_image_from_same_folder', False)
        self.clip_image_augmentations: List[dict] = kwargs.get('clip_image_augmentations', None)
        self.clip_image_shuffle_augmentations: bool = kwargs.get('clip_image_shuffle_augmentations', False)
        self.replacements: List[str] = kwargs.get('replacements', [])
        self.loss_multiplier: float = kwargs.get('loss_multiplier', 1.0)

        self.num_workers: int = kwargs.get('num_workers', 2)
        self.prefetch_factor: int = kwargs.get('prefetch_factor', 2)
        # Opt-in: pinned RAM can hurt Windows VRAM-overflow performance.
        self.pin_memory = kwargs.get('pin_memory', False)
        if not isinstance(self.pin_memory, bool):
            raise ValueError("dataset.pin_memory must be a boolean")
        # Opt-in parallel decoding/resizing within a bucketed batch. Keeping
        # the default serial preserves existing RNG ordering and memory use.
        self.batch_load_threads = kwargs.get('batch_load_threads', 1)
        if isinstance(self.batch_load_threads, bool) or not isinstance(self.batch_load_threads, int) or self.batch_load_threads < 0:
            raise ValueError("dataset.batch_load_threads must be a non-negative integer")
        self.extra_values: List[float] = kwargs.get('extra_values', [])
        self.square_crop: bool = kwargs.get('square_crop', False)
        # apply same augmentations to control images. Usually want this true unless special case
        self.replay_transforms: bool = kwargs.get('replay_transforms', True)
        
        # for video
        # if num_frames is greater than 1, the dataloader will look for video files.
        # num_frames will be the number of frames in the training batch. If num_frames is 1, it will look for images
        self.num_frames: int = kwargs.get('num_frames', 1)
        # if true, will shrink video to our frames. For instance, if we have a video with 100 frames and num_frames is 10,
        # we would pull frame 0, 10, 20, 30, 40, 50, 60, 70, 80, 90 so they are evenly spaced
        self.shrink_video_to_frames: bool = kwargs.get('shrink_video_to_frames', True)
        # fps is only used if shrink_video_to_frames is false. This will attempt to pull the num_frames at the given fps
        # it will select a random start frame and pull the frames at the given fps
        # this could have various issues with shorter videos and videos with variable fps
        # I recommend trimming your videos to the desired length and using shrink_video_to_frames(default)
        raw_fps = kwargs.get('fps', 24)
        try:
            self.fps: float = float(raw_fps)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid dataset fps '{raw_fps}'. fps must be a number >= 1.") from exc
        if not math.isfinite(self.fps) or self.fps < 1:
            raise ValueError(f"Invalid dataset fps '{raw_fps}'. fps must be a finite number >= 1.")
        
        # auto_frame_count pull as many frames as in the video at given fps
        # Important, make sure fps for dataset is set correctly.
        # this wont work with bucketing for now until I can handle this before bucketing.
        self.auto_frame_count: bool = kwargs.get('auto_frame_count', False)
        # Preserve existing video-folder behavior unless a model/profile
        # explicitly opts into mixed image/video discovery.
        self.include_images_in_video_dataset: bool = kwargs.get(
            'include_images_in_video_dataset', False
        )
        
        # debug the frame count and frame selection. You dont need this. It is for debugging.
        self.debug: bool = kwargs.get('debug', False)
        
        # automatic controls
        self.controls: List[ControlTypes] = kwargs.get('controls', [])
        if isinstance(self.controls, str):
            self.controls = [self.controls]
        # remove empty strings
        self.controls = [control for control in self.controls if control.strip() != '']
        
        # if true, will use a fask method to get image sizes. This can result in errors. Do not use unless you know what you are doing
        self.fast_image_size: bool = kwargs.get('fast_image_size', False)
        
        self.do_i2v: bool = kwargs.get('do_i2v', self.type != 'layered_image')  # Layered still images never use video conditioning.
        self.do_audio: bool = kwargs.get('do_audio', False) # load audio from video files for models that support it
        self.audio_preserve_pitch: bool = kwargs.get('audio_preserve_pitch', False) # preserve pitch when stretching audio to fit num_frames
        self.audio_normalize: bool = kwargs.get('audio_normalize', False) # normalize audio volume levels when loading


def preprocess_dataset_raw_config(raw_config: List[dict]) -> List[dict]:
    """
    This just splits up the datasets by resolutions so you dont have to do it manually
    :param raw_config:
    :return:
    """
    paths_expanded = []
    for dataset in raw_config:
        path_key = 'dataset_path' if dataset.get('dataset_path') is not None else 'folder_path'
        paths = dataset.get(path_key)
        if isinstance(paths, (list, tuple)):
            if not paths or any(not isinstance(path, str) or not path.strip() for path in paths):
                raise ValueError(f'dataset.{path_key} must contain non-empty paths')
            paths_expanded.extend({**dataset, path_key: path} for path in paths)
        else:
            paths_expanded.append(dataset)
    raw_config = paths_expanded
    # split up datasets by resolutions
    new_config = []
    for dataset in raw_config:
        resolution = dataset.get('resolution', 512)
        if isinstance(resolution, list):
            resolution_list = resolution
        else:
            resolution_list = [resolution]
        for res in resolution_list:
            dataset_copy = dataset.copy()
            dataset_copy['resolution'] = res
            new_config.append(dataset_copy)
    return new_config


class GenerateImageConfig:
    def __init__(
            self,
            prompt: str = '',
            prompt_2: Optional[str] = None,
            width: int = 512,
            height: int = 512,
            num_inference_steps: int = 50,
            guidance_scale: float = 7.5,
            negative_prompt: str = '',
            negative_prompt_2: Optional[str] = None,
            seed: int = -1,
            network_multiplier: float = 1.0,
            guidance_rescale: float = 0.0,
            # the tag [time] will be replaced with milliseconds since epoch
            output_path: str = None,  # full image path
            output_folder: str = None,  # folder to save image in if output_path is not specified
            output_ext: str = ImgExt,  # extension to save image as if output_path is not specified
            output_tail: str = '',  # tail to add to output filename
            add_prompt_file: bool = False,  # add a prompt file with generated image
            adapter_image_path: str = None,  # path to adapter image
            adapter_conditioning_scale: float = 1.0,  # scale for adapter conditioning
            latents: Union[torch.Tensor | None] = None,  # input latent to start with,
            extra_kwargs: dict = None,  # extra data to save with prompt file
            refiner_start_at: float = 0.5,  # start at this percentage of a step. 0.0 to 1.0 . 1.0 is the end
            extra_values: List[float] = None,  # extra values to save with prompt file
            logger: Optional[EmptyLogger] = None,
            ctrl_img: Optional[str] = None,  # control image for controlnet
            ctrl_img_1: Optional[str] = None,  # first control image for multi control model
            ctrl_img_2: Optional[str] = None,  # second control image for multi control model
            ctrl_img_3: Optional[str] = None,  # third control image for multi control model
            num_frames: int = 1,
            num_layers: Optional[int] = None,
            fps: int = 15,
            duration: Optional[float] = None,  # audio models: max seconds
            ctrl_idx: int = 0,
            do_cfg_norm: bool = False,
            ctrl_imgs: Optional[List[str]] = None,
            sample_step: Optional[int] = None,
            sample_prompt_index: Optional[int] = None,
            sample_sampler: Optional[str] = None,
            sample_iteration_id: Optional[str] = None,
            sigmas: Optional[List[float]] = None,
    ):
        self.width: int = width
        self.height: int = height
        from toolkit.sample_sigmas import normalize_sample_sigmas
        self.sigmas = normalize_sample_sigmas(sigmas)
        self.num_inference_steps = len(self.sigmas) if self.sigmas is not None else num_inference_steps
        self.guidance_scale: float = guidance_scale
        self.guidance_rescale: float = guidance_rescale
        self.prompt: str = prompt
        self.prompt_2: str = prompt_2
        self.negative_prompt: str = negative_prompt
        self.negative_prompt_2: str = negative_prompt_2
        self.latents: Union[torch.Tensor | None] = latents

        self.output_path: str = output_path
        self.seed: int = seed
        if self.seed == -1:
            # generate random one
            self.seed = random.randint(0, 2 ** 32 - 1)
        self.network_multiplier: float = network_multiplier
        self.output_folder: str = output_folder
        self.output_ext: str = output_ext
        self.add_prompt_file: bool = add_prompt_file
        self.output_tail: str = output_tail
        self.gen_time: int = int(time.time() * 1000)
        self._sample_write_lock = threading.Lock()
        self.sample_step = sample_step
        self.sample_prompt_index = sample_prompt_index
        self.sample_sampler = sample_sampler
        self.sample_iteration_id = sample_iteration_id
        self.adapter_image_path: str = adapter_image_path
        self.adapter_conditioning_scale: float = adapter_conditioning_scale
        self.extra_kwargs = extra_kwargs if extra_kwargs is not None else {}
        self.refiner_start_at = refiner_start_at
        self.extra_values = extra_values if extra_values is not None else []
        self.num_frames = num_frames
        from toolkit.layered_output import validate_num_layers
        self.num_layers = validate_num_layers(num_layers)
        self.fps = fps
        self.duration = duration
        self.ctrl_img = ctrl_img
        self.ctrl_idx = ctrl_idx
        
        if ctrl_img_1 is None and ctrl_img is not None:
            ctrl_img_1 = ctrl_img
        
        self.ctrl_img_1 = ctrl_img_1
        self.ctrl_img_2 = ctrl_img_2
        self.ctrl_img_3 = ctrl_img_3
        from toolkit.sample_controls import validate_control_paths
        self.ctrl_imgs = validate_control_paths(ctrl_imgs)

        # prompt string will override any settings above
        self._process_prompt_string()
        
        if self.num_frames < 1:
            raise ValueError(f"num_frames must be >= 1, got {self.num_frames}")
        if self.fps < 1:
            raise ValueError(f"fps must be >= 1, got {self.fps}")

        # handle dual text encoder prompts if nothing passed
        if negative_prompt_2 is None:
            self.negative_prompt_2 = negative_prompt

        if prompt_2 is None:
            self.prompt_2 = self.prompt

        # parse prompt paths
        if self.output_path is None and self.output_folder is None:
            raise ValueError('output_path or output_folder must be specified')
        elif self.output_path is not None:
            self.output_folder = os.path.dirname(self.output_path)
            self.output_ext = os.path.splitext(self.output_path)[1][1:]
            self.output_filename_no_ext = os.path.splitext(os.path.basename(self.output_path))[0]

        else:
            self.output_filename_no_ext = '[time]_[count]'
            if len(self.output_tail) > 0:
                self.output_filename_no_ext += '_' + self.output_tail
            self.output_path = os.path.join(self.output_folder, self.output_filename_no_ext + '.' + self.output_ext)

        # adjust height
        self.height = max(64, self.height - self.height % 8)  # round to divisible by 8
        self.width = max(64, self.width - self.width % 8)  # round to divisible by 8

        self.logger = logger
        
        self.do_cfg_norm: bool = do_cfg_norm

    def set_gen_time(self, gen_time: int = None):
        if gen_time is not None:
            self.gen_time = gen_time
        else:
            self.gen_time = int(time.time() * 1000)

    def _get_path_no_ext(self, count: int = 0, max_count=0):
        # zero pad count
        count_str = str(count).zfill(len(str(max_count)))
        # replace [time] with gen time
        filename = self.output_filename_no_ext.replace('[time]', str(self.gen_time))
        # replace [count] with count
        filename = filename.replace('[count]', count_str)
        return filename

    def get_image_path(self, count: int = 0, max_count=0):
        filename = self._get_path_no_ext(count, max_count)
        ext = self.output_ext
        # if it does not start with a dot add one
        if ext[0] != '.':
            ext = '.' + ext
        filename += ext
        # join with folder
        return os.path.join(self.output_folder, filename)

    def get_prompt_path(self, count: int = 0, max_count=0):
        filename = self._get_path_no_ext(count, max_count)
        filename += '.txt'
        # join with folder
        return os.path.join(self.output_folder, filename)

    def save_image_atomic(self, image, count: int = 0, max_count=0):
        from toolkit.layered_output import LayeredImageOutput, publish_layered_output
        from toolkit.sample_metadata import publish_sample_files
        layered_output = isinstance(image, LayeredImageOutput)
        # Stage each save in a unique directory on the destination filesystem,
        # then publish the thumbnail and sidecars before the media file. The lock
        # also protects model integrations that temporarily inspect output_folder
        # from concurrent use of the same GenerateImageConfig instance.
        with self._sample_write_lock:
            real_folder = self.output_folder
            os.makedirs(real_folder, exist_ok=True)
            tmp_root = os.path.join(real_folder, '.tmp')
            os.makedirs(tmp_root, exist_ok=True)
            tmp_folder = tempfile.mkdtemp(prefix='sample-', dir=tmp_root)
            try:
                self.output_folder = tmp_folder
                try:
                    self.save_image(image, count, max_count)
                    media_path = self.get_prompt_path(count, max_count) if isinstance(image, str) else self.get_image_path(count, max_count)
                    media_filename = os.path.basename(media_path)
                finally:
                    self.output_folder = real_folder

                generated_files = sorted(
                    entry.name
                    for entry in os.scandir(tmp_folder)
                    if entry.is_file(follow_symlinks=False)
                )
                if media_filename not in generated_files:
                    raise RuntimeError(f"Sample save did not create expected media file: {media_filename}")

                tmp_media_path = os.path.join(tmp_folder, media_filename)
                tmp_thumb_path = os.path.join(tmp_folder, media_filename + '.thumb')
                staged_thumbnail = None
                try:
                    thumb_ext = self._generate_thumbnail(tmp_media_path, tmp_thumb_path)
                    if thumb_ext:
                        staged_thumbnail = (tmp_thumb_path, os.path.join('.thumbs', media_filename + thumb_ext))
                except Exception as e:
                    print(f"Failed to generate thumbnail for {media_filename}: {e}")

                # Publish the media last so sample watchers never observe a
                # partially written file or a media file before its thumbnail.
                if layered_output:
                    publish_layered_output(tmp_folder, real_folder, media_filename, thumbnail=staged_thumbnail)
                    return
                publish_sample_files(tmp_folder, real_folder, media_filename, thumbnail=staged_thumbnail)
            finally:
                self.output_folder = real_folder
                # Keep the shared parent: another save may be about to create
                # its staging directory inside it.
                shutil.rmtree(tmp_folder, ignore_errors=True)

    def _generate_thumbnail(self, media_path, thumb_path):
        # 300x300 center-cropped PNG for alpha, otherwise 90% JPEG.
        # Returns the written extension, or None for unsupported media.
        from PIL import Image as PILImage
        ext = os.path.splitext(media_path)[1].lower()
        img = None
        if ext in ['.png', '.jpg', '.jpeg', '.webp', '.gif', '.bmp']:
            with PILImage.open(media_path) as source_img:
                # Animated formats open on their first frame.
                img = source_img.copy()
        elif ext == '.mp4':
            import cv2
            cap = cv2.VideoCapture(media_path)
            try:
                ok, frame = cap.read()
            finally:
                cap.release()
            if ok:
                img = PILImage.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        elif ext in ['.mp3', '.wav', '.flac', '.ogg']:
            # waveform cover rendered at thumb size so the UI never has to read the tags
            from toolkit.audio.album_artwork import create_artwork, load_waveform
            img = create_artwork(load_waveform(media_path), size=300)
        if img is None:
            return None
        has_alpha = img.mode in ('RGBA', 'LA') or (
            img.mode == 'P' and 'transparency' in img.info
        )
        img = img.convert('RGBA' if has_alpha else 'RGB')
        w, h = img.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        img = img.crop((left, top, left + side, top + side)).resize((300, 300), PILImage.Resampling.LANCZOS)
        if has_alpha:
            img.save(thumb_path, format='PNG', optimize=True)
            return '.png'
        img.save(thumb_path, format='JPEG', quality=90)
        return '.jpg'

    def save_image(self, image, count: int = 0, max_count=0):
        from toolkit.layered_output import LayeredImageOutput
        # make parent dirs
        os.makedirs(self.output_folder, exist_ok=True)
        self.set_gen_time()
        if isinstance(image, LayeredImageOutput):
            if self.output_ext != 'png':
                raise ValueError('Layered samples require PNG output')
            media_path = self.get_image_path(count, max_count)
            asset_id = uuid.uuid4().hex
            asset_dir = os.path.join(self.output_folder, '.layers', asset_id)
            os.makedirs(asset_dir)
            paths = []
            for index, layer in enumerate(image.layers):
                filename = f'{index:03d}.png'
                layer.convert('RGBA').save(os.path.join(asset_dir, filename))
                paths.append(f'.layers/{asset_id}/{filename}')
            with open(media_path + '.layers.json', 'w', encoding='utf-8') as handle:
                json.dump({'version': 1, 'order': 'bottom-to-top', 'layers': paths}, handle)
            save_static_image(image.composite.convert('RGBA'), media_path)
            if self.add_prompt_file:
                self.save_prompt_file(count, max_count)
        elif isinstance(image, str):
            # text-generating models: the sample is the text itself
            with open(self.get_prompt_path(count, max_count), 'w', encoding='utf-8') as f:
                f.write(image)
        elif isinstance(image, list):
            # video
            if self.num_frames == 1:
                raise ValueError(f"Expected 1 img but got a list {len(image)}")
            if self.num_frames > 1 and self.output_ext not in ['webp']:
                self.output_ext = 'webp'
            if self.output_ext == 'webp':
                # save as animated webp
                if self.fps < 1:
                    raise ValueError(f"fps must be >= 1 for animated webp output, got {self.fps}")
                duration = 1000 // self.fps  # Convert fps to milliseconds per frame
                image[0].save(
                    self.get_image_path(count, max_count),
                    format='WEBP',
                    append_images=image[1:],
                    save_all=True,
                    duration=duration,  # Duration per frame in milliseconds
                    loop=0,  # 0 means loop forever
                    quality=80  # Quality setting (0-100)
                )
            else:
                raise ValueError(f"Unsupported video format {self.output_ext}")
        elif self.output_ext in ['wav', 'mp3', 'flac', 'ogg']:
            # save audio file
            audio_path = self.get_image_path(count, max_count)
            torchaudio.save(
                audio_path, 
                image[0].to('cpu'),
                sample_rate=48000, 
                format=None, 
                backend=None
            )
            if self.output_ext == 'mp3':
                add_album_artwork(audio_path)
        else:
            save_static_image(image, self.get_image_path(count, max_count))
            # do prompt file
            if self.add_prompt_file:
                self.save_prompt_file(count, max_count)

        from toolkit.sample_metadata import write_sample_metadata
        media_path = self.get_prompt_path(count, max_count) if isinstance(image, str) else self.get_image_path(count, max_count)
        write_sample_metadata(self, media_path, count)

    def save_prompt_file(self, count: int = 0, max_count=0):
        # save prompt file
        with open(self.get_prompt_path(count, max_count), 'w', encoding='utf-8') as f:
            prompt = self.prompt
            if self.prompt_2 is not None:
                prompt += ' --p2 ' + self.prompt_2
            if self.negative_prompt is not None:
                prompt += ' --n ' + self.negative_prompt
            if self.negative_prompt_2 is not None:
                prompt += ' --n2 ' + self.negative_prompt_2
            prompt += ' --w ' + str(self.width)
            prompt += ' --h ' + str(self.height)
            prompt += ' --seed ' + str(self.seed)
            prompt += ' --cfg ' + str(self.guidance_scale)
            prompt += ' --steps ' + str(self.num_inference_steps)
            prompt += ' --m ' + str(self.network_multiplier)
            prompt += ' --gr ' + str(self.guidance_rescale)

            # get gen info
            try:
                f.write(prompt)
            except Exception as e:
                print(f"Error writing prompt file. Prompt contains non-unicode characters. {e}")

    def _process_prompt_string(self):
        # we will try to support all sd-scripts where we can

        # FROM SD-SCRIPTS
        # --n Treat everything until the next option as a negative prompt.
        # --w Specify the width of the generated image.
        # --h Specify the height of the generated image.
        # --d Specify the seed for the generated image.
        # --l Specify the CFG scale for the generated image.
        # --s Specify the number of steps during generation.

        # OURS and some QOL additions
        # --m Specify the network multiplier for the generated image.
        # --p2 Prompt for the second text encoder (SDXL only)
        # --n2 Negative prompt for the second text encoder (SDXL only)
        # --gr Specify the guidance rescale for the generated image (SDXL only)

        # --seed Specify the seed for the generated image same as --d
        # --cfg Specify the CFG scale for the generated image same as --l
        # --steps Specify the number of steps during generation same as --s
        # --network_multiplier Specify the network multiplier for the generated image same as --m

        # process prompt string and update values if it has some
        if self.prompt is not None and len(self.prompt) > 0:
            # process prompt string
            prompt = self.prompt
            prompt = prompt.strip()
            p_split = prompt.split('--')
            self.prompt = p_split[0].strip()

            if len(p_split) > 1:
                for split in p_split[1:]:
                    # allows multi char flags
                    flag = split.split(' ')[0].strip()
                    content = split[len(flag):].strip()
                    if flag == 'p2':
                        self.prompt_2 = content
                    elif flag == 'n':
                        self.negative_prompt = content
                    elif flag == 'n2':
                        self.negative_prompt_2 = content
                    elif flag == 'w':
                        self.width = int(content)
                    elif flag == 'h':
                        self.height = int(content)
                    elif flag == 'd':
                        self.seed = int(content)
                    elif flag == 'seed':
                        self.seed = int(content)
                    elif flag == 'l':
                        self.guidance_scale = float(content)
                    elif flag == 'cfg':
                        self.guidance_scale = float(content)
                    elif flag == 's':
                        self.num_inference_steps = int(content)
                    elif flag == 'steps':
                        self.num_inference_steps = int(content)
                    elif flag == 'm':
                        self.network_multiplier = float(content)
                    elif flag == 'network_multiplier':
                        self.network_multiplier = float(content)
                    elif flag == 'gr':
                        self.guidance_rescale = float(content)
                    elif flag == 'a':
                        self.adapter_conditioning_scale = float(content)
                    elif flag == 'ref':
                        self.refiner_start_at = float(content)
                    elif flag == 'ev':
                        # split by comma
                        self.extra_values = [float(val) for val in content.split(',')]
                    elif flag == 'extra_values':
                        # split by comma
                        self.extra_values = [float(val) for val in content.split(',')]
                    elif flag == 'frames':
                        self.num_frames = int(content)
                    elif flag == 'num_frames':
                        self.num_frames = int(content)
                    elif flag == 'fps':
                        self.fps = int(content)
                    elif flag == 'ctrl_img':
                        self.ctrl_img = content
                    elif flag == 'ctrl_idx':
                        self.ctrl_idx = int(content)

    def post_process_embeddings(
            self,
            conditional_prompt_embeds: PromptEmbeds,
            unconditional_prompt_embeds: Optional[PromptEmbeds] = None,
    ):
        # this is called after prompt embeds are encoded. We can override them in the future here
        pass
    
    def log_image(self, image, count: int = 0, max_count=0):
        from toolkit.layered_output import LayeredImageOutput
        if isinstance(image, LayeredImageOutput):
            image = image.composite
        if self.logger is None or isinstance(image, str):
            return

        self.logger.log_image(image, count, self.prompt)
        
        
def validate_configs(
    train_config: TrainConfig,
    model_config: ModelConfig,
    save_config: SaveConfig,
    dataset_configs: List[DatasetConfig],
    network_config: Optional[NetworkConfig] = None,
):
    from toolkit.memory_management.offload import is_block_offload_arch_supported

    if model_config.arch == "ostris_mgit":
        if any(dataset.cache_latents or dataset.cache_latents_to_disk for dataset in dataset_configs):
            raise ValueError("Ostris MGIT needs raw images; disable both latent cache settings")
        if train_config.train_text_encoder or train_config.unload_text_encoder:
            raise ValueError("Ostris MGIT uses its internal transformer for text; disable text encoder training and unloading")

    if model_config.arch == "fibo2":
        if train_config.train_text_encoder:
            raise ValueError("Fibo 2.0 requires frozen text conditioning")
        if train_config.unload_text_encoder:
            raise ValueError("Fibo 2.0 sampling requires the text encoder for text-only CFG negatives")

    model_ref = str(model_config.name_or_path_original or model_config.name_or_path)
    is_kromoss = model_config.arch == "moss_image" and (
        model_ref == "lodestones/Kromoss" or model_ref.startswith("lodestones/Kromoss/")
        or str(model_config.arch_original or "").startswith("moss_image:kromoss")
        or bool(model_config.model_kwargs.get("distillation_lora_path"))
    )
    if is_kromoss:
        if network_config is None or network_config.type.lower() not in {"lora", "lokr"}:
            raise ValueError("Kromoss training requires a separate LoRA or LoKr network; full fine-tuning is unsupported")
        if network_config.all_layers or network_config.network_kwargs.get("full_if_contains") or network_config.network_kwargs.get("full_train_in_out"):
            raise ValueError("Kromoss does not support full-weight adapter modules")
        if train_config.train_text_encoder:
            raise ValueError("Kromoss requires frozen text conditioning; disable text encoder training")
        if model_config.model_kwargs.get("edit", False):
            raise ValueError("Kromoss supports text-to-image training only")
    if model_config.arch == "moss_image" and model_config.model_kwargs.get("distillation_lora_path"):
        if train_config.merge_network_on_save:
            raise ValueError("Kromoss Turbo requires separate adapter saves; disable merge_network_on_save")
        conflicts = [name for name in ("lora_path", "base_lora_path", "assistant_lora_path", "inference_lora_path")
                     if getattr(model_config, name, None)]
        if conflicts:
            raise ValueError("Persistent Kromoss distillation cannot be combined with " + ", ".join(conflicts))

    if model_config.arch in {'ming_image_design', 'ming_image_design_layer'}:
        if model_config.arch == 'ming_image_design_layer' and train_config.validation_config is not None:
            raise ValueError('Ming Design-Layer does not support the single-image validation_config path; use layered previews')
        if network_config is None or network_config.type != 'lora' or network_config.all_layers:
            raise ValueError('Ming Image supports transformer LoRA training only')
        if network_config.network_kwargs.get('full_if_contains') or network_config.network_kwargs.get('full_train_in_out'):
            raise ValueError('Ming Image does not support full-weight adapter modules')
        if train_config.train_text_encoder or model_config.quantize_te:
            raise ValueError('Ming conditioning is frozen and staged in BF16; disable text encoder training/quantization')
        if train_config.diff_output_preservation or train_config.blank_prompt_preservation or train_config.do_guidance_loss:
            raise ValueError('Ming Image currently supports ordinary flow-matching LoRA loss only')
        if train_config.do_cfg or train_config.do_differential_guidance:
            raise ValueError('Ming training uses conditional flow loss; disable training CFG and differential guidance')
        if train_config.batch_size != 1:
            raise ValueError('Experimental Ming training currently requires batch_size=1')
        if train_config.standardize_images or train_config.img_multiplier not in (None, 1.0):
            raise ValueError('Ming RGBA training requires standardize_images: false and img_multiplier: 1.0')
        if train_config.noise_scheduler != 'flowmatch' or train_config.timestep_type not in ('linear', 'shift'):
            raise ValueError('Ming requires noise_scheduler: flowmatch and timestep_type: linear or shift (checkpoint shift 6)')
        for dataset in dataset_configs:
            if dataset.batch_size not in (None, 1):
                raise ValueError('Ming datasets cannot override batch_size above one')
            if dataset.num_frames != 1 or dataset.auto_frame_count or dataset.do_audio:
                raise ValueError('Ming accepts still images; layer counts come from manifests, not video/audio settings')
            if dataset.standardize_images:
                raise ValueError('Ming RGBA datasets require standardize_images: false')
            if model_config.arch == 'ming_image_design_layer' and dataset.type != 'layered_image':
                raise ValueError('Ming Design-Layer requires type: layered_image datasets; import PSD/ORA or prepare manifests')
            if model_config.arch == 'ming_image_design' and dataset.type != 'image':
                raise ValueError('Ming Design requires image datasets; select Design-Layer to train grouped layers')
            if dataset.resolution % 16:
                raise ValueError('Ming dataset resolutions must be divisible by 16')
            if dataset.cache_text_embeddings and (dataset.caption_dropout_rate or dataset.shuffle_tokens or dataset.random_triggers or dataset.token_dropout_rate or dataset.random_crop or dataset.random_scale):
                raise ValueError('Ming cached conditioning requires fixed captions and crops (no dropout, shuffle, random triggers/crop/scale)')

    orbit_enabled = (
        (model_config.quantize and _is_orbit_qtype(model_config.qtype))
        or (model_config.quantize_te and _is_orbit_qtype(model_config.qtype_te))
    )
    convrot_enabled = (
        (model_config.quantize and _is_convrot_qtype(model_config.qtype))
        or (model_config.quantize_te and _is_convrot_qtype(model_config.qtype_te))
    )
    packed_backend_enabled = orbit_enabled or convrot_enabled
    nvfp4_enabled = (
        model_config.quantize
        and str(model_config.qtype or '').split('|', 1)[0].lower() == 'nvfp4'
    ) or (
        model_config.quantize_te
        and str(model_config.qtype_te or '').split('|', 1)[0].lower() == 'nvfp4'
    )
    packed_backend_enabled = packed_backend_enabled or nvfp4_enabled
    if packed_backend_enabled and network_config is None and (
        train_config.train_unet or train_config.train_text_encoder
    ):
        raise ValueError(
            "Packed custom quantization supports frozen-base adapter training only; full base-model "
            "fine-tuning is not supported. Configure a supported adapter network or disable quantization."
        )
    if packed_backend_enabled and network_config is not None:
        packed_network_type = str(network_config.type or '').lower()
        supported_network_types = {'lora', 'lokr'} if convrot_enabled else {'lora', 'lokr', 'dora'}
        if packed_network_type not in supported_network_types:
            supported_label = "lora or lokr" if convrot_enabled else "lora, lokr, or dora"
            raise ValueError(
                f"The selected packed quantization backend supports network.type {supported_label} "
                f"only; got {network_config.type!r}. Use a supported adapter type or disable quantization."
            )
        if network_config.all_layers:
            raise ValueError(
                "Packed custom quantization does not support network.all_layers because it creates "
                "full-weight trainable modules. Set network.all_layers to false and target "
                "LoRA-compatible layers explicitly."
            )
        if packed_network_type == 'lokr':
            if network_config.lokr_full_rank:
                raise ValueError(
                    "Packed custom quantization does not support full-rank LoKr adapters. Set "
                    "network.lokr_full_rank to false and choose a finite network.linear rank."
                )
            if network_config.lokr_weight_decompose:
                raise ValueError(
                    "Packed custom quantization does not yet support LoKr weight decomposition. Set "
                    "network.lokr_weight_decompose to false (including weight_decompose/dora_wd aliases)."
                )

    orbit4_low_vram = model_config.low_vram and (
        (model_config.quantize and _is_orbit4_qtype(model_config.qtype))
        or (model_config.quantize_te and _is_orbit4_qtype(model_config.qtype_te))
    )
    if orbit4_low_vram and is_block_offload_arch_supported(model_config.arch):
        if not model_config._layer_offloading_explicit:
            model_config.layer_offloading = True
        if not model_config._layer_offloading_backend_explicit:
            model_config.layer_offloading_backend = "block"
        if not model_config._layer_offloading_transformer_percent_explicit:
            model_config.layer_offloading_transformer_percent = 0.70
        if not model_config._layer_offloading_text_encoder_percent_explicit:
            model_config.layer_offloading_text_encoder_percent = 0.50

    if model_config.is_flux:
        if save_config.save_format != 'diffusers':
            # make it diffusers
            save_config.save_format = 'diffusers'
        if model_config.use_flux_cfg:
            # bypass the embedding
            train_config.bypass_guidance_embedding = True

    minimax_h3_arches = {'minimax_h3', 'minimax_h3_ref2va', 'minimax_h3_vsa', 'minimax_h3_vsa_v2', 'minimax_h3_omni'}
    h3_image_arches = {'p_h3_image', 'minimax_h3_image'}
    if model_config.arch == 'minimax_h3_image':
        if train_config.noise_scheduler != 'flowmatch':
            raise ValueError('MiniMax-H3-Image requires train.noise_scheduler flowmatch for its fixed sigma grid.')
        phase_mean_flow = isinstance(train_config.phases, list) and any(
            isinstance(phase, dict) and phase.get('loss_type') == 'mean_flow'
            for phase in train_config.phases
        )
        if train_config.loss_type == 'mean_flow' or phase_mean_flow:
            raise ValueError('MiniMax-H3-Image does not support mean_flow loss, including training phases, on its fixed sigma grid.')
        if train_config.train_turbo:
            raise ValueError('MiniMax-H3-Image does not support the legacy train_turbo mode.')
    if model_config.arch in minimax_h3_arches | h3_image_arches:
        if model_config.arch in h3_image_arches and any(d.num_frames != 1 or d.do_audio or d.auto_frame_count for d in dataset_configs):
            raise ValueError(f'{model_config.arch} supports single-frame datasets without audio only.')
        if train_config.train_text_encoder:
            raise ValueError("MiniMax H3 text-encoder training is not supported; keep it frozen.")
        if network_config is None or str(network_config.type or '').lower() != 'lora':
            raise ValueError("MiniMax H3 training currently requires network.type lora.")

        partition = str(model_config.model_kwargs.get('partition', 'fl2va_pruned')).lower()
        if (model_config.arch in {'minimax_h3_ref2va', 'minimax_h3_omni'}
                or (model_config.arch == 'minimax_h3' and partition in {'ref2va', 'ref2va_pruned'})):
            if any(dataset.do_i2v and (dataset.num_frames > 1 or dataset.auto_frame_count)
                   and not dataset.control_path for dataset in dataset_configs):
                raise ValueError(
                    "MiniMax H3 ref2va I2V training is not supported without dataset.control_path: "
                    "reference partitions do not condition on the target video's first frame. "
                    "Provide matching reference controls, or use the fl2va partition for first-frame I2V."
                )

        dopsd = bool(model_config.model_kwargs.get('dopsd', False))
        if dopsd and model_config.arch not in {'minimax_h3_ref2va', 'minimax_h3_omni'}:
            raise ValueError("D-OPSD is only supported by the minimax_h3_ref2va and minimax_h3_omni architectures.")
        if dopsd and (train_config.diff_output_preservation or train_config.blank_prompt_preservation):
            raise ValueError(
                "MiniMax H3 D-OPSD cannot be combined with differential-output or blank-prompt preservation."
            )
        if dopsd and train_config.do_guidance_loss:
            raise ValueError("MiniMax H3 D-OPSD cannot be combined with contrastive guidance loss.")
        if dopsd and model_config.assistant_lora_path:
            raise ValueError("MiniMax H3 D-OPSD cannot be combined with a training adapter.")

        if 'image_ref_video_frames' in model_config.model_kwargs:
            image_ref_frames = int(model_config.model_kwargs['image_ref_video_frames'])
            if image_ref_frames < 5 or (image_ref_frames - 5) % 17 != 0:
                raise ValueError("model_kwargs.image_ref_video_frames must use the MiniMax H3 17n+5 frame grid.")
    flux_guidance_bypass_policy = get_flux_guidance_bypass_policy(model_config)
    if flux_guidance_bypass_policy == 'forbidden' and train_config.bypass_guidance_embedding:
        raise ValueError(
            "train.bypass_guidance_embedding must be false for official FLUX.1-dev, "
            "FLUX.1-schnell, FLUX.1-Kontext, Ideogram 4, and FLUX.2 Klein models. "
            "This setting is only for Flex-style models or model.use_flux_cfg Flux jobs; "
            "remove it or set it to false."
        )
    if train_config.bypass_guidance_embedding and train_config.do_guidance_loss:
        raise ValueError("Cannot bypass guidance embedding and do guidance loss at the same time. "
                         "Please set bypass_guidance_embedding to False or do_guidance_loss to False.")
        
    if model_config.accuracy_recovery_adapter is not None:
        if model_config.assistant_lora_path is not None:
            raise ValueError("Cannot use accuracy recovery adapter and assistant lora at the same time. "
                             "Please set one of them to None.")

    if model_config.base_lora_path is not None:
        if model_config.inference_lora_path is not None:
            raise ValueError(
                "Cannot use model.base_lora_path and model.inference_lora_path together. "
                "model.base_lora_path is fused into the frozen training base; "
                "model.inference_lora_path is sample-time only."
            )
        if not math.isfinite(model_config.base_lora_strength):
            raise ValueError("model.base_lora_strength must be a finite number.")

    boogu_arches = {'boogu_image', 'boogu_image_edit', 'boogu_image_turbo'}
    if model_config.arch in boogu_arches:
        model_ref = str(model_config.name_or_path or '').replace('\\', '/').lower()
        extras_ref = str(model_config.extras_name_or_path or '').replace('\\', '/').lower()
        if (
            model_ref.endswith('-fp8')
            or extras_ref.endswith('-fp8')
            or ('boogu-image-0.1-' in model_ref and '-fp8' in model_ref)
            or ('boogu-image-0.1-' in extras_ref and '-fp8' in extras_ref)
        ):
            raise ValueError(
                "Boogu fp8 repositories are inference-oriented and are not supported for "
                "AITK training. Use the non-fp8 Boogu repo with model.quantize: true instead."
            )
        if network_config is None and (train_config.train_unet or train_config.train_text_encoder):
            raise ValueError(
                "Boogu-Image training currently supports LoRA/network training only; "
                "full base-model fine-tuning is not supported."
            )
        if network_config is not None and getattr(network_config, 'type', '').lower() != 'lora':
            raise ValueError("Boogu-Image training currently supports network.type lora only.")
        if train_config.train_text_encoder:
            raise ValueError("Boogu-Image training freezes Qwen3-VL; set train.train_text_encoder to false.")
        if model_config.arch == 'boogu_image_edit' and train_config.unload_text_encoder:
            raise ValueError(
                "Cannot unload the text encoder with boogu_image_edit. Control images are encoded "
                "into Qwen3-VL prompt embeddings; cache text embeddings instead."
            )

    if (
        network_config is None
        and getattr(model_config, "layer_offloading", False)
        and getattr(model_config, "layer_offloading_backend", "block") == "block"
        and is_block_offload_arch_supported(getattr(model_config, "arch", None))
        and (train_config.train_unet or train_config.train_text_encoder)
    ):
        raise ValueError(
            "Block layer offloading is not supported for full base-model fine-tuning in this release. "
            "Use LoRA/network training, freeze the base transformer/text encoder, or set "
            "model.layer_offloading_backend: legacy."
        )

    if network_config is not None:
        if not train_config.train_unet and not train_config.train_text_encoder:
            raise ValueError(
                "Network training requires train.train_unet or train.train_text_encoder to be true."
            )

        network_type = network_config.type.lower()
        if model_config.arch == "zimage" and network_type not in {"lora", "lokr"}:
            raise ValueError("Z-Image training currently supports network.type lora or lokr.")

        if network_type in {"lora", "lokr", "dora"}:
            linear_rank = network_config.linear if network_config.linear is not None else 0
            conv_rank = network_config.conv if network_config.conv is not None else 0
            if linear_rank <= 0 and conv_rank <= 0:
                raise ValueError(
                    "network.linear must be greater than 0 for LoRA/LoKr training unless network.conv is greater than 0."
                )

    # see if any datasets are caching text embeddings
    is_caching_text_embeddings = any(dataset.cache_text_embeddings for dataset in dataset_configs)
    if train_config.train_text_encoder:
        if train_config.unload_text_encoder:
            raise ValueError(
                "Cannot unload the text encoder when train.train_text_encoder is true. "
                "Set train.unload_text_encoder to false before training the text encoder."
            )
        if train_config.cache_text_embeddings or is_caching_text_embeddings:
            raise ValueError(
                "Cannot cache text embeddings when train.train_text_encoder is true. "
                "Set train.cache_text_embeddings and dataset cache_text_embeddings to false before training the text encoder."
            )

    if is_caching_text_embeddings:
        
        # check if they are doing differential output preservation
        if train_config.diff_output_preservation:
            raise ValueError("Cannot use differential output preservation with caching text embeddings. Please set diff_output_preservation to False.")
    
        # make sure they are all cached
        for dataset in dataset_configs:
            if not dataset.cache_text_embeddings:
                raise ValueError("All datasets must have cache_text_embeddings set to True when caching text embeddings is enabled.")
    
    # qwen image edit cannot cache text embeddings
    if model_config.arch == 'qwen_image_edit':
        if train_config.unload_text_encoder:
            raise ValueError("Cannot cache unload text encoder with qwen_image_edit model. Control images are encoded with text embeddings. You can cache the text embeddings though")
    
    if train_config.diff_output_preservation and train_config.blank_prompt_preservation:
        raise ValueError("Cannot use both differential output preservation and blank prompt preservation at the same time. Please set one of them to False.")

    if train_config.sega_distill:
        supported_sega_arches = {'flux2', 'flux2_klein_4b', 'flux2_klein_9b', 'zimage'}
        if model_config.arch not in supported_sega_arches:
            raise ValueError(
                f"SEGA distillation currently supports {sorted(supported_sega_arches)}, got {model_config.arch}."
            )
        network_type = str(getattr(network_config, 'type', '')).lower() if network_config is not None else ''
        if network_config is None or network_type != 'lora':
            raise ValueError("SEGA distillation currently requires network.type to be lora.")
        if train_config.diff_output_preservation:
            raise ValueError("SEGA distillation cannot be combined with differential output preservation.")
        if train_config.blank_prompt_preservation:
            raise ValueError("SEGA distillation cannot be combined with blank prompt preservation.")
        if train_config.do_prior_divergence:
            raise ValueError("SEGA distillation cannot be combined with prior divergence.")
        if train_config.inverted_mask_prior:
            raise ValueError("SEGA distillation cannot be combined with inverted mask prior.")
        if train_config.do_guidance_loss:
            raise ValueError("SEGA distillation cannot be combined with guidance loss.")
        if train_config.do_differential_guidance:
            raise ValueError("SEGA distillation cannot be combined with differential guidance.")
        if train_config.loss_type == 'mean_flow':
            raise ValueError("SEGA distillation is not supported with mean_flow loss.")

        numeric_bounds = {
            'sega_distill_weight': train_config.sega_distill_weight,
            'sega_distill_base_resolution': train_config.sega_distill_base_resolution,
            'sega_distill_strength': train_config.sega_distill_strength,
            'sega_distill_min_scale': train_config.sega_distill_min_scale,
            'sega_distill_max_scale': train_config.sega_distill_max_scale,
        }
        for key, value in numeric_bounds.items():
            try:
                numeric_value = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{key} must be numeric for SEGA distillation.") from exc
            if not math.isfinite(numeric_value):
                raise ValueError(f"{key} must be finite for SEGA distillation.")
            if key != 'sega_distill_strength' and numeric_value <= 0:
                raise ValueError(f"{key} must be greater than 0 for SEGA distillation.")
            if key == 'sega_distill_strength' and numeric_value < 0:
                raise ValueError("sega_distill_strength must be greater than or equal to 0.")
        if float(train_config.sega_distill_min_scale) > float(train_config.sega_distill_max_scale):
            raise ValueError("sega_distill_min_scale must be less than or equal to sega_distill_max_scale.")
    
    if train_config.batch_size > 1 and any(dataset_config.auto_frame_count for dataset_config in dataset_configs):
        raise ValueError("Cannot use batch size greater than 1 with auto_frame_count. Please set batch_size to 1 or auto_frame_count to False.")

    
