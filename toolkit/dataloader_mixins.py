import base64
import glob
import hashlib
import json
import math
import os
import random
import tempfile
from collections import OrderedDict
from typing import TYPE_CHECKING, List, Dict, Union
import traceback

import cv2
import numpy as np
import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file, save_file
from tqdm import tqdm
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection, SiglipImageProcessor

from toolkit.audio.preserve_pitch import time_stretch_preserve_pitch
from toolkit import image_utils
from toolkit.basic import flush, value_map
from toolkit.buckets import get_bucket_for_image_size, get_resolution
from toolkit.config_modules import ControlTypes
from toolkit.control_generator import ControlGenerator
from toolkit.dto import DTO, DISK_PREFIX
from toolkit.metadata import get_meta_for_safetensors
from toolkit.latent_cache_preparation import LatentImageStager, mark_cached_survivors
from toolkit.models.pixtral_vision import PixtralVisionImagePreprocessorCompatible
from toolkit.prompt_utils import inject_trigger_into_prompt
from torchvision import transforms
from PIL import Image, ImageFilter, ImageOps
import albumentations as A
from toolkit.print import print_acc
from toolkit.accelerator import get_accelerator
from toolkit.prompt_utils import PromptEmbeds
from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from torchvision.transforms import functional as TF

from toolkit.train_tools import get_torch_dtype

TEXT_EMBED_CACHE_BATCH = 16

if TYPE_CHECKING:
    from toolkit.data_loader import AiToolkitDataset
    from toolkit.data_transfer_object.data_loader import FileItemDTO
    from toolkit.stable_diffusion_model import StableDiffusion

accelerator = get_accelerator()

# def get_associated_caption_from_img_path(img_path):
# https://demo.albumentations.ai/
class Augments:
    def __init__(self, **kwargs):
        self.method_name = kwargs.get('method', None)
        self.params = kwargs.get('params', {})

        # convert kwargs enums for cv2
        for key, value in self.params.items():
            if isinstance(value, str):
                # split the string
                split_string = value.split('.')
                if len(split_string) == 2 and split_string[0] == 'cv2':
                    if hasattr(cv2, split_string[1]):
                        self.params[key] = getattr(cv2, split_string[1].upper())
                    else:
                        raise ValueError(f"invalid cv2 enum: {split_string[1]}")


transforms_dict = {
    'ColorJitter': transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03),
    'RandomEqualize': transforms.RandomEqualize(p=0.2),
}

img_ext_list = ['.jpg', '.jpeg', '.png', '.webp', '.jxl']
video_ext_list = ['.mp4', '.avi', '.mov', '.webm', '.mkv', '.wmv', '.m4v', '.flv']


def standardize_images(images):
    """
    Standardize the given batch of images using the specified mean and std.
    Expects values of 0 - 1

    Args:
    images (torch.Tensor): A batch of images in the shape of (N, C, H, W),
                           where N is the number of images, C is the number of channels,
                           H is the height, and W is the width.

    Returns:
    torch.Tensor: Standardized images.
    """
    mean = [0.48145466, 0.4578275, 0.40821073]
    std = [0.26862954, 0.26130258, 0.27577711]

    # Define the normalization transform
    normalize = transforms.Normalize(mean=mean, std=std)

    # Apply normalization to each image in the batch
    standardized_images = torch.stack([normalize(img) for img in images])

    return standardized_images

def clean_caption(caption):
    # this doesnt make any sense anymore in a world that is not based on comma seperated tokens
    # # remove any newlines
    # caption = caption.replace('\n', ', ')
    # # remove new lines for all operating systems
    # caption = caption.replace('\r', ', ')
    # caption_split = caption.split(',')
    # # remove empty strings
    # caption_split = [p.strip() for p in caption_split if p.strip()]
    # # join back together
    # caption = ', '.join(caption_split)
    return caption

def waveform_to_stereo(waveform):
    c = waveform.shape[0]
    if c == 2:
        return waveform
    if c == 1:
        return waveform.expand(2, -1)
    if c == 6:  # 5.1: FL, FR, FC, LFE, BL, BR
        fl, fr, fc, _, bl, br = waveform
        k = 0.7071
        return torch.stack([fl + k * fc + k * bl, fr + k * fc + k * br])
    if c == 8:  # 7.1: FL, FR, FC, LFE, BL, BR, SL, SR
        fl, fr, fc, _, bl, br, sl, sr = waveform
        k = 0.7071
        return torch.stack([fl + k * fc + k * (bl + sl), fr + k * fc + k * (br + sr)])
    return waveform.mean(0, keepdim=True).expand(2, -1)


class CaptionMixin:
    def get_caption_item(self: 'AiToolkitDataset', index):
        if not hasattr(self, 'caption_type'):
            raise Exception('caption_type not found on class instance')
        if not hasattr(self, 'file_list'):
            raise Exception('file_list not found on class instance')
        img_path_or_tuple = self.file_list[index]
        ext = self.dataset_config.caption_ext
        if isinstance(img_path_or_tuple, tuple):
            img_path = img_path_or_tuple[0] if isinstance(img_path_or_tuple[0], str) else img_path_or_tuple[0].path
            # check if either has a prompt file
            path_no_ext = os.path.splitext(img_path)[0]
            prompt_path = None
            prompt_path = path_no_ext + ext
        else:
            img_path = img_path_or_tuple if isinstance(img_path_or_tuple, str) else img_path_or_tuple.path
            # see if prompt file exists
            path_no_ext = os.path.splitext(img_path)[0]
            prompt_path = path_no_ext + ext
                
        # allow folders to have a default prompt
        default_prompt_path = os.path.join(os.path.dirname(img_path), 'default.txt')
        default_prompt_path_with_ext = os.path.join(os.path.dirname(img_path), 'default' + ext)

        if os.path.exists(prompt_path):
            with open(prompt_path, 'r', encoding='utf-8') as f:
                prompt = f.read()
                # check if is json
                if prompt_path.endswith('.json'):
                    prompt = json.loads(prompt)
                    if 'caption' in prompt:
                        prompt = prompt['caption']

                prompt = clean_caption(prompt)
        elif os.path.exists(default_prompt_path_with_ext):
            with open(default_prompt_path, 'r', encoding='utf-8') as f:
                prompt = f.read()
                prompt = clean_caption(prompt)
        elif os.path.exists(default_prompt_path):
            with open(default_prompt_path, 'r', encoding='utf-8') as f:
                prompt = f.read()
                prompt = clean_caption(prompt)
        else:
            prompt = ''
            # get default_prompt if it exists on the class instance
            if hasattr(self, 'default_prompt'):
                prompt = self.default_prompt
            if hasattr(self, 'default_caption'):
                prompt = self.default_caption

        # handle replacements
        replacement_list = self.dataset_config.replacements if isinstance(self.dataset_config.replacements, list) else []
        for replacement in replacement_list:
            from_string, to_string = replacement.split('|')
            prompt = prompt.replace(from_string, to_string)

        return prompt


if TYPE_CHECKING:
    from toolkit.config_modules import DatasetConfig


class Bucket:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.file_list_idx: List[int] = []


def get_batch_signature(config: 'DatasetConfig') -> tuple:
    # every dataset-level value the batch DTO / trainer assumes is constant across a batch
    control_path = config.control_path
    if control_path is None:
        num_control_paths = 0
    elif isinstance(control_path, list):
        num_control_paths = len(control_path)
    else:
        num_control_paths = 1
    return (
        num_control_paths,
        tuple(config.controls),
        config.control_from_same_folder,
        config.num_controls_from_same_folder,
        config.inpaint_path is not None,
        config.mask_path is not None,
        config.alpha_mask,
        config.unconditional_path is not None,
        config.clip_image_path is not None,
        config.clip_image_from_same_folder,
        config.cache_latents,
        config.cache_latents_to_disk,
        config.cache_tensors_to_disk,
        config.cache_text_embeddings,
        config.load_image_when_caching_latents,
        config.standardize_images,
        config.num_frames,
        config.auto_frame_count,
        config.fps,
        config.do_i2v,
        config.do_audio,
        config.guidance_type,
        config.diff_output_preservation,
        len(config.extra_values),
    )



class BucketsMixin:
    def __init__(self):
        self.buckets: Dict[str, Bucket] = {}
        self.batch_indices: List[List[int]] = []

    def build_batch_indices(self: 'AiToolkitDataset'):
        self.batch_indices = []
        for key, bucket in self.buckets.items():
            for start_idx in range(0, len(bucket.file_list_idx), self.batch_size):
                end_idx = min(start_idx + self.batch_size, len(bucket.file_list_idx))
                batch = bucket.file_list_idx[start_idx:end_idx]
                # Keep bucketed batches at the requested batch size. Some training
                # paths assume stable batch shape even when a bucket has a short tail.
                if len(batch) < self.batch_size and len(batch) > 0:
                    pad = [batch[i % len(batch)] for i in range(self.batch_size - len(batch))]
                    batch = batch + pad
                self.batch_indices.append(batch)

    def shuffle_buckets(self: 'AiToolkitDataset'):
        for key, bucket in self.buckets.items():
            random.shuffle(bucket.file_list_idx)

    def setup_buckets(self: 'AiToolkitDataset', quiet=False):
        if not hasattr(self, 'file_list'):
            raise Exception(f'file_list not found on class instance {self.__class__.__name__}')
        if not hasattr(self, 'dataset_config'):
            raise Exception(f'dataset_config not found on class instance {self.__class__.__name__}')

        if self.epoch_num > 0 and self.dataset_config.poi is None:
            # no need to rebuild buckets for now
            # todo handle random cropping for buckets
            return
        self.buckets = {}  # clear it

        config: 'DatasetConfig' = self.dataset_config
        resolution = config.resolution
        bucket_tolerance = config.bucket_tolerance
        file_list: List['FileItemDTO'] = self.file_list

        items = file_list.bucket_items() if hasattr(file_list, 'bucket_items') else file_list
        for idx, file_item in enumerate(items):
            file_item: 'FileItemDTO' = file_item
            item_config = file_item.dataset_config
            resolution = item_config.resolution
            signature = get_batch_signature(item_config) if getattr(self, 'is_pooled', False) else ()
            suffix = repr(signature) if signature else ''
            if file_item.is_audio_model:
                bucket_key = f"{file_item.width}ms{suffix}"
                if bucket_key not in self.buckets:
                    self.buckets[bucket_key] = Bucket(file_item.width, 1)
                self.buckets[bucket_key].file_list_idx.append(idx)
                continue
            width = int(file_item.width * file_item.dataset_config.scale)
            height = int(file_item.height * file_item.dataset_config.scale)

            did_process_poi = False
            if file_item.has_point_of_interest:
                # Attempt to process the poi if we can. It wont process if the image is smaller than the resolution
                did_process_poi = file_item.setup_poi_bucket()
            if item_config.square_crop:
                # we scale first so smallest size matches resolution
                scale_factor_x = resolution / width
                scale_factor_y = resolution / height
                scale_factor = max(scale_factor_x, scale_factor_y)
                file_item.scale_to_width = math.ceil(width * scale_factor)
                file_item.scale_to_height = math.ceil(height * scale_factor)
                file_item.crop_width = resolution
                file_item.crop_height = resolution
                if width > height:
                    file_item.crop_x = int(file_item.scale_to_width / 2 - resolution / 2)
                    file_item.crop_y = 0
                else:
                    file_item.crop_x = 0
                    file_item.crop_y = int(file_item.scale_to_height / 2 - resolution / 2)
            elif not did_process_poi:
                bucket_resolution = get_bucket_for_image_size(
                    width, height,
                    resolution=resolution,
                    divisibility=bucket_tolerance
                )

                # Calculate scale factors for width and height
                width_scale_factor = bucket_resolution["width"] / width
                height_scale_factor = bucket_resolution["height"] / height

                # Use the maximum of the scale factors to ensure both dimensions are scaled above the bucket resolution
                max_scale_factor = max(width_scale_factor, height_scale_factor)

                # round up
                file_item.scale_to_width = int(math.ceil(width * max_scale_factor))
                file_item.scale_to_height = int(math.ceil(height * max_scale_factor))

                file_item.crop_height = bucket_resolution["height"]
                file_item.crop_width = bucket_resolution["width"]

                new_width = bucket_resolution["width"]
                new_height = bucket_resolution["height"]

                if item_config.random_crop:
                    # Cached latents need stable crop coordinates so the cache key
                    # survives process restarts.
                    max_crop_x = file_item.scale_to_width - new_width
                    max_crop_y = file_item.scale_to_height - new_height
                    if item_config.cache_latents or item_config.cache_latents_to_disk:
                        crop_seed_info = OrderedDict([
                            ("path", os.path.abspath(file_item.path)),
                            ("width", file_item.width),
                            ("height", file_item.height),
                            ("resolution", resolution),
                            ("bucket_tolerance", bucket_tolerance),
                            ("scale", item_config.scale),
                            ("flip_x", file_item.flip_x),
                            ("flip_y", file_item.flip_y),
                        ])
                        crop_seed_input = json.dumps(crop_seed_info, sort_keys=True).encode('utf-8')
                        crop_seed = int(hashlib.md5(crop_seed_input).hexdigest(), 16) & 0xffffffff
                        crop_rng = random.Random(crop_seed)
                        crop_x = crop_rng.randint(0, max_crop_x) if max_crop_x > 0 else 0
                        crop_y = crop_rng.randint(0, max_crop_y) if max_crop_y > 0 else 0
                    else:
                        # random crop
                        crop_x = random.randint(0, max_crop_x) if max_crop_x > 0 else 0
                        crop_y = random.randint(0, max_crop_y) if max_crop_y > 0 else 0
                    file_item.crop_x = crop_x
                    file_item.crop_y = crop_y
                else:
                    # do central crop
                    file_item.crop_x = int((file_item.scale_to_width - new_width) / 2)
                    file_item.crop_y = int((file_item.scale_to_height - new_height) / 2)

                if file_item.crop_y < 0 or file_item.crop_x < 0:
                    print_acc('debug')

            # check if bucket exists, if not, create it
            bucket_key = f'{file_item.crop_width}x{file_item.crop_height}'
            if self.is_video or getattr(self, 'is_layered', False):
                # Keep one-frame images separate from every temporal video
                # bucket even when their spatial dimensions match.
                bucket_key = f'{bucket_key}x{file_item.num_frames}f'
            bucket_key += suffix
            if bucket_key not in self.buckets:
                self.buckets[bucket_key] = Bucket(file_item.crop_width, file_item.crop_height)
            self.buckets[bucket_key].file_list_idx.append(idx)

        # print the buckets
        self.shuffle_buckets()
        self.build_batch_indices()
        if not quiet:
            print_acc(f'Bucket sizes for {self.dataset_path}:')
            for key, bucket in self.buckets.items():
                print_acc(f'{key}: {len(bucket.file_list_idx)} files')
            print_acc(f'{len(self.buckets)} buckets made')


class CaptionProcessingDTOMixin:
    def __init__(self: 'FileItemDTO', *args, **kwargs):
        if hasattr(super(), '__init__'):
            super().__init__(*args, **kwargs)
            self.raw_caption: str = None
            self.raw_caption_short: str = None
            self.caption: str = None
            self.caption_short: str = None
            # caption with the trigger word replaced by the diff output preservation class
            self.caption_dop: str = None
            # D-OPSD teacher caption (trigger word replaced by <Picture 1>/<Video 1>)
            self.caption_dopsd: str = None

            dataset_config: DatasetConfig = kwargs.get('dataset_config', None)
            self.extra_values: List[float] = dataset_config.extra_values
            self.trigger_word = dataset_config.trigger_word

    # todo allow for loading from sd-scripts style dict
    def load_caption(self: 'FileItemDTO', caption_dict: Union[dict, None]=None):
        if self.raw_caption is not None:
            # we already loaded it
            pass
        elif getattr(self, 'is_layered', False):
            self.raw_caption = self.layered_sample.caption(self.dataset_config.default_caption or '')
            self.raw_caption_short = self.raw_caption
        elif getattr(self, 'is_encrypted', False):
            prompt = self.encrypted_reader.get_caption(self.encrypted_item) or ''
            short_caption = None
            if prompt.strip() == '' and self.dataset_config.default_caption is not None:
                prompt = self.dataset_config.default_caption
            self.raw_caption = clean_caption(prompt)
            self.raw_caption_short = short_caption if short_caption is not None else self.dataset_config.default_caption
        elif caption_dict is not None and self.path in caption_dict and "caption" in caption_dict[self.path]:
            self.raw_caption = caption_dict[self.path]["caption"]
            if 'caption_short' in caption_dict[self.path]:
                self.raw_caption_short = caption_dict[self.path]["caption_short"]
                if self.dataset_config.use_short_captions:
                    self.raw_caption = caption_dict[self.path]["caption_short"]
        else:
            # see if prompt file exists
            path_no_ext = os.path.splitext(self.path)[0]
            prompt_ext = self.dataset_config.caption_ext
            prompt_path = path_no_ext + prompt_ext
            short_caption = None

            if os.path.exists(prompt_path):
                with open(prompt_path, 'r', encoding='utf-8') as f:
                    prompt = f.read()
                    short_caption = None
                    if prompt_path.endswith('.json'):
                        # replace any line endings with commas for \n \r \r\n
                        prompt = prompt.replace('\r\n', ' ')
                        prompt = prompt.replace('\n', ' ')
                        prompt = prompt.replace('\r', ' ')

                        prompt_json = json.loads(prompt)
                        if 'caption' in prompt_json:
                            prompt = prompt_json['caption']
                        if 'caption_short' in prompt_json:
                            short_caption = prompt_json['caption_short']
                            if self.dataset_config.use_short_captions:
                                prompt = short_caption
                        if 'extra_values' in prompt_json:
                            self.extra_values = prompt_json['extra_values']

                    prompt = clean_caption(prompt)
                    if short_caption is not None:
                        short_caption = clean_caption(short_caption)
                    
                    if prompt.strip() == '' and self.dataset_config.default_caption is not None:
                        prompt = self.dataset_config.default_caption
            else:
                prompt = ''
                if self.dataset_config.default_caption is not None:
                    prompt = self.dataset_config.default_caption

            if short_caption is None:
                short_caption = self.dataset_config.default_caption
            self.raw_caption = prompt
            self.raw_caption_short = short_caption

        self.caption = self.get_caption()
        if self.raw_caption_short is not None:
            self.caption_short = self.get_caption(short_caption=True)
        if self.dataset_config.diff_output_preservation:
            # replace this dataset's trigger word with the preservation class.
            # do it on the final caption so token order matches the normal caption
            self.caption_dop = self.caption
            if self.trigger_word is not None:
                self.caption_dop = self.caption.replace(
                    self.trigger_word, self.dataset_config.diff_output_preservation_class
                )
        if getattr(self, 'dopsd_self_ref', False):
            # trigger word -> the self-reference token, or the token prepended
            # when there is no trigger word
            if self.trigger_word is not None:
                self.caption_dopsd = self.caption.replace(
                    self.trigger_word, self.get_dopsd_ref_token()
                )
            else:
                self.caption_dopsd = f"{self.get_dopsd_ref_token()} {self.caption}".strip()

    def get_dopsd_ref_token(self: 'FileItemDTO') -> str:
        # the item is always the only reference in D-OPSD mode
        return "<Video 1>" if self.is_video else "<Picture 1>"

    def get_caption(
            self: 'FileItemDTO',
            trigger=None,
            to_replace_list=None,
            add_if_not_present=False,
            short_caption=False
    ):
        if trigger is None and self.trigger_word is not None:
            trigger = self.trigger_word
        
        if trigger is not None and not self.is_reg:
            # add if not present if not regularization
            add_if_not_present = True
            
        if short_caption:
            raw_caption = self.raw_caption_short
        else:
            raw_caption = self.raw_caption
        if raw_caption is None:
            raw_caption = ''
        # handle dropout
        if self.dataset_config.caption_dropout_rate > 0 and not short_caption and not self.dataset_config.cache_text_embeddings:
            # get a random float form 0 to 1
            rand = random.random()
            if rand < self.dataset_config.caption_dropout_rate:
                # drop the caption
                return ''

        # Prose captions retain their punctuation and whitespace unless tag
        # dropout or shuffling actually needs to split them into tokens.
        do_token_dropout = (
            self.dataset_config.token_dropout_rate > 0
            and not short_caption
            and not self.dataset_config.cache_text_embeddings
        )
        token_list = None
        if do_token_dropout or self.dataset_config.shuffle_tokens:
            token_list = [token.strip() for token in raw_caption.split(',') if token.strip()]

        # handle token dropout
        if do_token_dropout:
            new_token_list = []
            keep_tokens: int = self.dataset_config.keep_tokens
            for idx, token in enumerate(token_list):
                if idx < keep_tokens:
                    new_token_list.append(token)
                elif self.dataset_config.token_dropout_rate >= 1.0:
                    # drop the token
                    pass
                else:
                    # get a random float form 0 to 1
                    rand = random.random()
                    if rand > self.dataset_config.token_dropout_rate:
                        # keep the token
                        new_token_list.append(token)
            token_list = new_token_list

        if self.dataset_config.shuffle_tokens:
            random.shuffle(token_list)

        # join back together
        caption = ', '.join(token_list) if token_list is not None else raw_caption
        caption = inject_trigger_into_prompt(caption, trigger, to_replace_list, add_if_not_present)

        if self.dataset_config.random_triggers:
            num_triggers = self.dataset_config.random_triggers_max
            if num_triggers > 1:
                num_triggers = random.randint(0, num_triggers)

            if num_triggers > 0:
                triggers = random.sample(self.dataset_config.random_triggers, num_triggers)
                caption = caption + ', ' + ', '.join(triggers)
                # add random triggers
                # for i in range(num_triggers):
                #     # fastest method
                #     trigger = self.dataset_config.random_triggers[int(random.random() * (len(self.dataset_config.random_triggers)))]
                #     caption = caption + ', ' + trigger

        if self.dataset_config.shuffle_tokens:
            # shuffle again
            token_list = caption.split(',')
            # trim whitespace
            token_list = [x.strip() for x in token_list]
            # remove empty strings
            token_list = [x for x in token_list if x]
            random.shuffle(token_list)
            caption = ', '.join(token_list)
        if caption == '':
            pass
        if getattr(self, 'is_layered', False):
            from toolkit.layered_dataset import format_layered_caption
            caption = format_layered_caption(self.layered_sample, caption)
        return caption

class AudioProcessingDTOMixin:
    def load_and_process_audio(self: 'FileItemDTO'):
        # Default to "no audio" unless we successfully extract it
        self.audio_data = None
        self.audio_tensor = None
        self.tensor = None
        try:
            import torchaudio

            if getattr(self, 'is_encrypted', False):
                waveform, sample_rate = self.encrypted_reader.load_audio_waveform(self.encrypted_item)
            else:
                waveform, sample_rate = torchaudio.load(self.path)  # [channels, samples]
            waveform = waveform_to_stereo(waveform)  # Convert to stereo if not already
            if sample_rate != self.sample_rate:
                waveform = torchaudio.functional.resample(waveform, sample_rate, self.sample_rate)
            self.tensor = waveform
            self.audio_tensor = waveform
            self.audio_data = {"waveform": waveform, "sample_rate": int(self.sample_rate)}

        except Exception as e:
            # if issue with libtorchcodec "Could not load libtorchcodec"
            raise Exception(f"** WARNING ** - Error Processing audio for {self.path}. Error: {e}")
        

class ImageProcessingDTOMixin:
    def load_and_process_video(
        self: 'FileItemDTO',
        transform: Union[None, transforms.Compose],
        only_load_latents=False
    ):
        
        if self.augments is not None and len(self.augments) > 0:
            raise Exception('Augments not supported for videos')
            
        if self.has_augmentations:
            raise Exception('Augmentations not supported for videos')
        
        if not self.dataset_config.buckets:
            raise Exception('Buckets required for video processing')
        
        do_audio = self.dataset_config.do_audio
        if getattr(self, 'is_encrypted', False):
            try:
                selected_frames, video_fps, frames_to_extract, selected_num_frames = self.encrypted_reader.load_video_frames(
                    self.encrypted_item,
                    self.num_frames,
                    self.dataset_config.fps,
                    self.dataset_config.shrink_video_to_frames,
                    self.dataset_config.auto_frame_count,
                    self.temporal_compression,
                    self.frame_count_snapper,
                )
                self.num_frames = selected_num_frames
                frames = []
                for img in selected_frames:
                    img = img.convert('RGB')
                    if self.flip_x:
                        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    if self.flip_y:
                        img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                    img = img.resize((self.scale_to_width, self.scale_to_height), Image.Resampling.BICUBIC)
                    img = img.crop((
                        self.crop_x,
                        self.crop_y,
                        self.crop_x + self.crop_width,
                        self.crop_y + self.crop_height
                    ))
                    if transform:
                        img = transform(img)
                    frames.append(img)
                self.tensor = torch.stack(frames)

                if do_audio:
                    self.audio_data = None
                    self.audio_tensor = None
                if do_audio and self.encrypted_reader.has_audio_stream(
                    self.encrypted_item
                ):
                    import torch.nn.functional as F

                    waveform, sample_rate = self.encrypted_reader.load_audio_waveform(self.encrypted_item)
                    waveform = waveform_to_stereo(waveform)
                    if self.dataset_config.audio_normalize:
                        peak = waveform.abs().amax()
                        waveform = waveform * (0.999 / (peak + 1e-9))

                    if video_fps and video_fps > 0 and len(frames_to_extract) > 0:
                        clip_start_time = int(frames_to_extract[0]) / float(video_fps)
                        clip_end_time = (int(frames_to_extract[-1]) + 1) / float(video_fps)
                        source_duration = max(0.0, clip_end_time - clip_start_time)
                    else:
                        clip_start_time = 0.0
                        source_duration = 0.0

                    target_duration = float(self.num_frames) / float(self.dataset_config.fps) if self.dataset_config.fps else source_duration
                    if source_duration > 0.0:
                        start_sample = int(round(clip_start_time * sample_rate))
                        end_sample = int(round((clip_start_time + source_duration) * sample_rate))
                        start_sample = max(0, min(start_sample, waveform.shape[-1]))
                        end_sample = max(0, min(end_sample, waveform.shape[-1]))
                        waveform = waveform[..., start_sample:end_sample] if end_sample > start_sample else None
                    else:
                        waveform = None

                    if waveform is not None and waveform.numel() > 0:
                        target_samples = int(round(target_duration * sample_rate))
                        if target_samples > 0 and waveform.shape[-1] != target_samples:
                            if self.dataset_config.audio_preserve_pitch:
                                waveform = time_stretch_preserve_pitch(waveform, sample_rate, target_samples)
                            else:
                                waveform = F.interpolate(
                                    waveform.unsqueeze(0), size=target_samples, mode="linear", align_corners=False
                                ).squeeze(0)
                        self.audio_tensor = waveform
                        self.audio_data = {"waveform": waveform, "sample_rate": int(sample_rate)}
                return
            except Exception as e:
                traceback.print_exc()
                raise Exception(f"Encrypted video loading error ({self.path}): {e}") from e

        cap = None
        
        try:
            # Use OpenCV to capture video frames
            cap = cv2.VideoCapture(self.path)
            
            if not cap.isOpened():
                raise Exception(f"Failed to open video file: {self.path}")
            
            # Get video properties
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            video_fps = cap.get(cv2.CAP_PROP_FPS)

            # Guardrails for user-supplied/metadata-driven frame selection.
            max_total_frames = 1_000_000
            max_dataset_fps = 240
            max_auto_num_frames = 4_097
            if total_frames <= 0:
                raise Exception(f"Invalid video frame count ({total_frames}) for {self.path}")
            if total_frames > max_total_frames:
                raise Exception(
                    f"Video has too many frames ({total_frames}). Maximum supported is {max_total_frames}."
                )
            if not video_fps or video_fps <= 0:
                raise Exception(f"Invalid video FPS ({video_fps}) for {self.path}")
            if self.dataset_config.fps <= 0:
                raise Exception(f"Invalid dataset FPS ({self.dataset_config.fps}). FPS must be > 0.")
            if self.dataset_config.fps > max_dataset_fps:
                raise Exception(
                    f"Configured FPS is too high ({self.dataset_config.fps}). Maximum supported is {max_dataset_fps}."
                )
            
            # Calculate the max valid frame index (accounting for zero-indexing)
            max_frame_index = total_frames - 1
            
            # Only log video properties if in debug mode
            if hasattr(self.dataset_config, 'debug') and self.dataset_config.debug:
                print_acc(f"Video properties: {self.path}")
                print_acc(f"  Total frames: {total_frames}")
                print_acc(f"  Max valid frame index: {max_frame_index}")
                print_acc(f"  FPS: {video_fps}")
            
            frames_to_extract = []
            
            if self.dataset_config.auto_frame_count:
                # allow for any length video here but make sure it is temporally compressable.
                vid_length_seconds = total_frames / video_fps
                
                desired_num_frames = int(vid_length_seconds * self.dataset_config.fps)
                
                if self.frame_count_snapper is not None:
                    desired_num_frames = self.frame_count_snapper(desired_num_frames)
                else:
                    # Default model geometry: temporal_compression * n + one
                    # key frame.
                    desired_num_frames = desired_num_frames // self.temporal_compression * self.temporal_compression
                    desired_num_frames += 1
                
                if desired_num_frames <= 1:
                    raise Exception(
                        f"Computed frame count ({desired_num_frames}) is invalid for auto_frame_count on {self.path}"
                    )
                if desired_num_frames > max_auto_num_frames:
                    raise Exception(
                        f"Computed frame count ({desired_num_frames}) exceeds maximum supported ({max_auto_num_frames})"
                    )

                self.num_frames = desired_num_frames
                
            
            # Always stretch/shrink to the requested number of frames if needed
            if self.dataset_config.shrink_video_to_frames or total_frames < self.num_frames:
                # Distribute frames evenly across the entire video
                interval = max_frame_index / (self.num_frames - 1) if self.num_frames > 1 else 0
                frames_to_extract = [min(int(round(i * interval)), max_frame_index) for i in range(self.num_frames)]
            else:
                # Calculate frame interval based on FPS ratio
                fps_ratio = video_fps / self.dataset_config.fps
                frame_interval = max(1, int(round(fps_ratio)))
                
                # Calculate max consecutive frames we can extract at desired FPS
                max_consecutive_frames = (total_frames // frame_interval)
                
                if max_consecutive_frames < self.num_frames:
                    # Not enough frames at desired FPS, so stretch instead
                    interval = max_frame_index / (self.num_frames - 1) if self.num_frames > 1 else 0
                    frames_to_extract = [min(int(round(i * interval)), max_frame_index) for i in range(self.num_frames)]
                else:
                    # Calculate max start frame to ensure we can get all num_frames
                    max_start_frame = max_frame_index - ((self.num_frames - 1) * frame_interval)
                    start_frame = random.randint(0, max(0, max_start_frame))
                    
                    # Generate list of frames to extract
                    frames_to_extract = [start_frame + (i * frame_interval) for i in range(self.num_frames)]
                    
            # Final safety check - ensure no frame exceeds max valid index
            frames_to_extract = [min(frame_idx, max_frame_index) for frame_idx in frames_to_extract]
            
            # Only log frames to extract if in debug mode
            if hasattr(self.dataset_config, 'debug') and self.dataset_config.debug:
                print_acc(f"  Frames to extract: {frames_to_extract}")
            
            # Decode selected frames in one forward pass. Seeking for every
            # frame forces a keyframe seek and GOP re-decode, which is
            # especially expensive for long videos. Stretched clips may
            # repeat indexes, so decode each unique frame once and reassemble
            # the requested order afterward.
            unique_frame_idxs = sorted(set(frames_to_extract))
            if len(unique_frame_idxs) == 0:
                raise Exception(f"No frames selected for video: {self.path}")
            processed_frames = {}

            def process_rgb_frame(rgb_frame):
                img = Image.fromarray(rgb_frame).convert('RGB')
                if self.flip_x:
                    img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                if self.flip_y:
                    img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                img = img.resize((self.scale_to_width, self.scale_to_height), Image.Resampling.BICUBIC)
                img = img.crop((
                    self.crop_x,
                    self.crop_y,
                    self.crop_x + self.crop_width,
                    self.crop_y + self.crop_height,
                ))
                if transform:
                    img = transform(img)
                return img

            decode_with_pyav = False
            next_frame_pos = unique_frame_idxs[0]
            if next_frame_pos > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, next_frame_pos)
                if hasattr(self.dataset_config, 'debug') and self.dataset_config.debug:
                    actual_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                    if actual_pos != next_frame_pos:
                        print_acc(
                            f"Warning: Failed to set exact frame position. "
                            f"Requested: {next_frame_pos}, Actual: {actual_pos}"
                        )

            for frame_idx in unique_frame_idxs:
                # A positive fallback can move past the next requested frame.
                # Reseek in that case so the fallback never shifts later
                # samples.
                if next_frame_pos > frame_idx:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    next_frame_pos = frame_idx

                grab_succeeded = True
                while next_frame_pos < frame_idx:
                    if not cap.grab():
                        grab_succeeded = False
                        break
                    next_frame_pos += 1

                if grab_succeeded:
                    ret, frame = cap.read()
                    if ret:
                        next_frame_pos += 1
                else:
                    ret, frame = False, None

                if not ret:
                    # Try to provide more detailed error information
                    actual_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                    frame_pos_info = f"Requested frame: {frame_idx}, Actual frame position: {actual_frame}"
                    
                    # Try to read the next available frame as a fallback
                    for fallback_offset in [1, -1, 5, -5, 10, -10]:
                        fallback_pos = max(0, min(frame_idx + fallback_offset, max_frame_index))
                        cap.set(cv2.CAP_PROP_POS_FRAMES, fallback_pos)
                        fallback_ret, fallback_frame = cap.read()
                        if fallback_ret:
                            # Only log in debug mode
                            if hasattr(self.dataset_config, 'debug') and self.dataset_config.debug:
                                print_acc(f"Falling back to nearby frame {fallback_pos} instead of {frame_idx}")
                            frame = fallback_frame
                            next_frame_pos = fallback_pos + 1
                            break
                    else:
                        # OpenCV's bundled FFmpeg cannot decode every codec
                        # (notably some AV1 streams). Decode the still-missing
                        # frames with PyAV below before declaring the file bad.
                        decode_with_pyav = True
                        break
                
                # Convert BGR to RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                processed_frames[frame_idx] = process_rgb_frame(frame)

            if decode_with_pyav:
                # Do not keep two decoder stacks open against the same file
                # (notably problematic on Windows), and make the fallback's
                # ownership explicit before any PyAV exception can escape.
                cap.release()
                cap = None
                needed = {
                    frame_idx
                    for frame_idx in unique_frame_idxs
                    if frame_idx not in processed_frames
                }
                last_av_frame = None
                last_decoded_idx = -1
                try:
                    import av

                    with av.open(self.path) as container:
                        for decoded_idx, av_frame in enumerate(container.decode(video=0)):
                            last_decoded_idx = decoded_idx
                            last_av_frame = av_frame
                            if decoded_idx in needed:
                                processed_frames[decoded_idx] = process_rgb_frame(
                                    av_frame.to_ndarray(format='rgb24')
                                )
                                needed.discard(decoded_idx)
                                if not needed:
                                    break
                except Exception as av_error:
                    raise Exception(
                        f"Failed to decode video with both OpenCV and PyAV: {av_error}"
                    ) from av_error

                if needed:
                    if last_av_frame is None:
                        raise Exception(
                            f"Failed to read frames {sorted(needed)} from video with both OpenCV and PyAV. "
                            f"Video: {self.path}, Total frames: {total_frames}, FPS: {video_fps}"
                        )
                    if any(frame_idx <= last_decoded_idx for frame_idx in needed):
                        raise Exception(
                            f"PyAV skipped requested non-tail frames {sorted(needed)} "
                            f"while decoding {self.path}; refusing to replace interior frames"
                        )
                    # Metadata can slightly over-report the final frame. Match
                    # the existing OpenCV recovery behavior by reusing the
                    # last real frame for only those missing tail requests.
                    tail_frame = process_rgb_frame(
                        last_av_frame.to_ndarray(format='rgb24')
                    )
                    for frame_idx in needed:
                        processed_frames[frame_idx] = tail_frame

            frames = [processed_frames[frame_idx] for frame_idx in frames_to_extract]
            
            # Release the OpenCV decoder unless ownership already moved to
            # the PyAV fallback above.
            if cap is not None:
                cap.release()
                cap = None
            
            # Stack frames into tensor [frames, channels, height, width]
            self.tensor = torch.stack(frames)

            # ------------------------------
            # Audio extraction + stretching
            # ------------------------------
            if do_audio:
                # Default to "no audio" unless we successfully extract it
                self.audio_data = None
                self.audio_tensor = None

                try:
                    import av
                    import torchaudio
                    import torch.nn.functional as F

                    # torchaudio raises for a valid silent video. Probe the
                    # container first so silent clips remain valid no-audio
                    # examples while real decoder failures still surface.
                    with av.open(self.path) as audio_probe:
                        has_audio_stream = len(audio_probe.streams.audio) > 0
                    if not has_audio_stream:
                        return

                    # Compute the time range of the selected frames in the *source* video
                    # Include the last frame by extending to the next frame boundary.
                    if video_fps and video_fps > 0 and len(frames_to_extract) > 0:
                        clip_start_frame = int(frames_to_extract[0])
                        clip_end_frame = int(frames_to_extract[-1])
                        clip_start_time = clip_start_frame / float(video_fps)
                        clip_end_time = (clip_end_frame + 1) / float(video_fps)
                        source_duration = max(0.0, clip_end_time - clip_start_time)
                    else:
                        clip_start_time = 0.0
                        clip_end_time = 0.0
                        source_duration = 0.0

                    # Target duration is how this sampled/stretched clip is interpreted for training
                    # (i.e. num_frames at the configured dataset FPS).
                    if hasattr(self.dataset_config, "fps") and self.dataset_config.fps and self.dataset_config.fps > 0:
                        target_duration = float(self.num_frames) / float(self.dataset_config.fps)
                    else:
                        target_duration = source_duration

                    waveform, sample_rate = torchaudio.load(self.path)  # [channels, samples]
                    
                    waveform = waveform_to_stereo(waveform)  # Convert to stereo if not already
                    
                    if self.dataset_config.audio_normalize:
                        peak = waveform.abs().amax()  # global peak across channels
                        eps = 1e-9
                        target_peak = 0.999  # ~ -0.01 dBFS
                        gain = target_peak / (peak + eps)
                        waveform = waveform * gain

                    # Slice to the selected clip region (when we have a meaningful time range)
                    if source_duration > 0.0:
                        start_sample = int(round(clip_start_time * sample_rate))
                        end_sample = int(round(clip_end_time * sample_rate))
                        start_sample = max(0, min(start_sample, waveform.shape[-1]))
                        end_sample = max(0, min(end_sample, waveform.shape[-1]))
                        if end_sample > start_sample:
                            waveform = waveform[..., start_sample:end_sample]
                        else:
                            # No valid audio segment
                            waveform = None
                    else:
                        # If we can't compute a meaningful time range, treat as no-audio
                        waveform = None

                    if waveform is not None and waveform.numel() > 0:
                        target_samples = int(round(target_duration * sample_rate))
                        if target_samples > 0 and waveform.shape[-1] != target_samples:
                            # Time-stretch/shrink to match the video clip duration implied by dataset FPS.
                            if self.dataset_config.audio_preserve_pitch:
                                waveform = time_stretch_preserve_pitch(waveform, sample_rate, target_samples)  # waveform is [C, L]
                            else:
                                # Use linear interpolation over the time axis.
                                wf = waveform.unsqueeze(0)  # [1, C, L]
                                wf = F.interpolate(wf, size=target_samples, mode="linear", align_corners=False)
                                waveform = wf.squeeze(0)  # [C, L]

                        self.audio_tensor = waveform
                        self.audio_data = {"waveform": waveform, "sample_rate": int(sample_rate)}

                except Exception as e:
                    # if issue with libtorchcodec "Could not load libtorchcodec"
                    raise Exception(f"** WARNING ** - Error Processing audio for {self.path}. Error: {e}")
            
            # Only log success in debug mode
            if hasattr(self.dataset_config, 'debug') and self.dataset_config.debug:
                print_acc(f"Successfully loaded video with {len(frames)} frames: {self.path}")
        
        except Exception as e:
            # Print full traceback
            traceback.print_exc()
            
            # Provide more context about the error
            error_msg = str(e)
            try:
                if 'Failed to read frame' in error_msg and cap is not None:
                    # Try to get more info about the video that failed
                    cap_status = "Opened" if cap.isOpened() else "Closed"
                    current_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) if cap.isOpened() else "Unknown"
                    reported_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else "Unknown"
                    
                    print_acc(f"Video details when error occurred:")
                    print_acc(f"  Cap status: {cap_status}")
                    print_acc(f"  Current position: {current_pos}")
                    print_acc(f"  Reported total frames: {reported_total}")
                    
                    # Try to verify if the video is corrupted
                    if cap.isOpened():
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Go to start
                        start_ret, _ = cap.read()
                        
                        # Try to read the last frame to check if it's accessible
                        if reported_total > 0:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, reported_total - 1)
                            end_ret, _ = cap.read()
                            print_acc(f"  Can read first frame: {start_ret}, Can read last frame: {end_ret}")
                    
                    # Close the cap if it's still open
                    cap.release()
                    cap = None
            except Exception as debug_err:
                print_acc(f"Error during error diagnosis: {debug_err}")
            
            print_acc(f"Error: {error_msg}")
            print_acc(f"Error loading video: {self.path}")
            
            # Re-raise with more detailed information
            raise Exception(f"Video loading error ({self.path}): {error_msg}") from e
        finally:
            if cap is not None:
                cap.release()
        
    def load_and_process_image(
            self: 'FileItemDTO',
            transform: Union[None, transforms.Compose],
            only_load_latents=False
    ):
        # handle get_prompt_embedding
        if self.is_text_embedding_cached:
            self.load_prompt_embedding()
        if getattr(self, 'is_layered', False):
            from toolkit.layered_dataset import load_layered_tensor
            if self.is_latent_cached:
                self.get_latent()
                if not self.dataset_config.load_image_when_caching_latents:
                    load_layered_tensor(self, composite_only=True)
                    return
            load_layered_tensor(self)
            return
        # if we are caching latents, just do that
        if self.is_latent_cached:
            self.get_latent()
            # If requested, keep going so the raw image tensor is available
            # alongside cached latents for pixel-space losses.
            if not self.dataset_config.load_image_when_caching_latents:
                if self.has_control_image:
                    self.load_control_image()
                if self.has_inpaint_image:
                    self.load_inpaint_image()
                if self.has_clip_image:
                    self.load_clip_image()
                if self.has_mask_image:
                    self.load_mask_image()
                if self.has_unconditional:
                    self.load_unconditional_image()
                return
        if self.is_audio_model:
            self.load_and_process_audio()
            return
        if self.is_video:
            self.load_and_process_video(transform, only_load_latents)
            return
        try:
            if getattr(self, 'is_encrypted', False):
                img = self.encrypted_reader.open_image(
                    self.encrypted_item,
                    mode='RGBA' if self.use_alpha_as_mask else None,
                    require_alpha=self.use_alpha_as_mask,
                )
            else:
                # Only cold-cache decode is staged. All RNG-consuming crop,
                # augmentation and transforms below remain on the owner thread.
                img = getattr(self, '_latent_predecoded_image', None)
                if img is None:
                    img = image_utils.open_static_image(
                        self.path,
                        mode='RGBA' if self.use_alpha_as_mask else None,
                        require_alpha=self.use_alpha_as_mask,
                    )
        except Exception as e:
            print_acc(f"Error: {e}")
            print_acc(f"Error loading image: {self.path}")
            raise Exception(f"Image loading error ({self.path}): {e}") from e

        if self.use_alpha_as_mask and not self.preserve_image_alpha:
            # we do this to make sure it does not replace the alpha with another color
            # we want the image just without the alpha channel
            np_img = np.array(img)
            # strip off alpha
            np_img = np_img[:, :, :3]
            img = Image.fromarray(np_img)

        img = img.convert('RGBA' if self.preserve_image_alpha else 'RGB')
        w, h = img.size
        if w > h and self.scale_to_width < self.scale_to_height:
            # throw error, they should match
            print_acc(
                f"unexpected values: w={w}, h={h}, file_item.scale_to_width={self.scale_to_width}, file_item.scale_to_height={self.scale_to_height}, file_item.path={self.path}")
        elif h > w and self.scale_to_height < self.scale_to_width:
            # throw error, they should match
            print_acc(
                f"unexpected values: w={w}, h={h}, file_item.scale_to_width={self.scale_to_width}, file_item.scale_to_height={self.scale_to_height}, file_item.path={self.path}")

        if self.flip_x:
            # do a flip
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.flip_y:
            # do a flip
            img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

        if self.dataset_config.buckets:
            # scale and crop based on file item
            img = img.resize((self.scale_to_width, self.scale_to_height), Image.Resampling.BICUBIC)
            # crop to x_crop, y_crop, x_crop + crop_width, y_crop + crop_height
            if img.width < self.crop_x + self.crop_width or img.height < self.crop_y + self.crop_height:
                # todo look into this. This still happens sometimes
                print_acc('size mismatch')
            img = img.crop((
                self.crop_x,
                self.crop_y,
                self.crop_x + self.crop_width,
                self.crop_y + self.crop_height
            ))

            # img = transforms.CenterCrop((self.crop_height, self.crop_width))(img)
        else:
            # Downscale the source image first
            # TODO this is nto right
            img = img.resize(
                (int(img.size[0] * self.dataset_config.scale), int(img.size[1] * self.dataset_config.scale)),
                Image.Resampling.BICUBIC)
            min_img_size = min(img.size)
            if self.dataset_config.random_crop:
                if self.dataset_config.random_scale and min_img_size > self.dataset_config.resolution:
                    if min_img_size < self.dataset_config.resolution:
                        print_acc(
                            f"Unexpected values: min_img_size={min_img_size}, self.resolution={self.dataset_config.resolution}, image file={self.path}")
                        scale_size = self.dataset_config.resolution
                    else:
                        scale_size = random.randint(self.dataset_config.resolution, int(min_img_size))
                    scaler = scale_size / min_img_size
                    scale_width = int((img.width + 5) * scaler)
                    scale_height = int((img.height + 5) * scaler)
                    img = img.resize((scale_width, scale_height), Image.Resampling.BICUBIC)
                img = transforms.RandomCrop(self.dataset_config.resolution)(img)
            else:
                img = transforms.CenterCrop(min_img_size)(img)
                img = img.resize((self.dataset_config.resolution, self.dataset_config.resolution), Image.Resampling.BICUBIC)

        if self.augments is not None and len(self.augments) > 0:
            # do augmentations
            for augment in self.augments:
                if augment in transforms_dict:
                    if self.preserve_image_alpha:
                        alpha = img.getchannel('A')
                        img = transforms_dict[augment](img.convert('RGB')).convert('RGBA')
                        img.putalpha(alpha)
                    else:
                        img = transforms_dict[augment](img)

        if self.has_augmentations:
            # augmentations handles transforms
            img = self.augment_image(img, transform=transform)
        elif transform:
            img = transform(img)

        self.tensor = img
        if not only_load_latents:
            if self.has_control_image:
                self.load_control_image()
            if self.has_inpaint_image:
                self.load_inpaint_image()
            if self.has_clip_image:
                self.load_clip_image()
            if self.has_mask_image:
                self.load_mask_image()
            if self.has_unconditional:
                self.load_unconditional_image()


class InpaintControlFileItemDTOMixin:
    def __init__(self: 'FileItemDTO', *args, **kwargs):
        if hasattr(super(), '__init__'):
            super().__init__(*args, **kwargs)
        self.has_inpaint_image = False
        self.inpaint_path: Union[str, None] = None
        self.inpaint_tensor: Union[torch.Tensor, None] = None
        dataset_config: 'DatasetConfig' = kwargs.get('dataset_config', None)
        if dataset_config.inpaint_path is not None:
            # find the control image path
            inpaint_path = dataset_config.inpaint_path
            # we are using control images
            img_path = kwargs.get('path', None)
            img_inpaint_ext_list = ['.png', '.webp', '.jxl']
            file_name_no_ext = os.path.splitext(os.path.basename(img_path))[0]

            for ext in img_inpaint_ext_list:
                p = os.path.join(inpaint_path, file_name_no_ext + ext)
                if os.path.exists(p):
                    self.inpaint_path = p
                    self.has_inpaint_image = True
                    break
                
    def load_inpaint_image(self: 'FileItemDTO'):
        try:
            # image must have alpha channel for inpaint
            img = image_utils.open_static_image(self.inpaint_path, mode='RGBA', require_alpha=True)
        
            w, h = img.size
            if w > h and self.scale_to_width < self.scale_to_height:
                # throw error, they should match
                raise ValueError(
                    f"unexpected values: w={w}, h={h}, file_item.scale_to_width={self.scale_to_width}, file_item.scale_to_height={self.scale_to_height}, file_item.path={self.path}")
            elif h > w and self.scale_to_height < self.scale_to_width:
                # throw error, they should match
                raise ValueError(
                    f"unexpected values: w={w}, h={h}, file_item.scale_to_width={self.scale_to_width}, file_item.scale_to_height={self.scale_to_height}, file_item.path={self.path}")

            if self.flip_x:
                # do a flip
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if self.flip_y:
                # do a flip
                img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

            if self.dataset_config.buckets:
                # scale and crop based on file item
                img = img.resize((self.scale_to_width, self.scale_to_height), Image.Resampling.BICUBIC)
                # img = transforms.CenterCrop((self.crop_height, self.crop_width))(img)
                # crop
                img = img.crop((
                    self.crop_x,
                    self.crop_y,
                    self.crop_x + self.crop_width,
                    self.crop_y + self.crop_height
                ))
            else:
                raise Exception("Inpaint images not supported for non-bucket datasets")
            
            transform = transforms.Compose([
                transforms.ToTensor(),
            ])
            if self.aug_replay_spatial_transforms:
                tensor = self.augment_spatial_control(img, transform=transform)
            else:
                tensor = transform(img)
            
            # is 0 to 1 with alpha
            self.inpaint_tensor = tensor
        
        except Exception as e:
            print_acc(f"Error: {e}")
            print_acc(f"Error loading image: {self.inpaint_path}")
            raise Exception(f"Inpaint image loading error ({self.inpaint_path}): {e}") from e

    
    def cleanup_inpaint(self: 'FileItemDTO'):
        self.inpaint_tensor = None
                

class ControlFileItemDTOMixin:
    def __init__(self: 'FileItemDTO', *args, **kwargs):
        if hasattr(super(), '__init__'):
            super().__init__(*args, **kwargs)
        self.has_control_image = False
        self.control_path: Union[str, List[str], None] = None
        self.control_tensor: Union[torch.Tensor, None] = None
        self.control_tensor_list: Union[List[torch.Tensor], None] = None
        sd = kwargs.get('sd', None)
        self.use_raw_control_images = sd is not None and sd.use_raw_control_images
        dataset_config: 'DatasetConfig' = kwargs.get('dataset_config', None)
        self.full_size_control_images = False
        if dataset_config.control_path is not None:
            # find the control image path
            control_path_list = dataset_config.control_path
            if not isinstance(control_path_list, list):
                control_path_list = [control_path_list]
            self.full_size_control_images = dataset_config.full_size_control_images
            # we are using control images
            img_path = kwargs.get('path', None)
            file_name_no_ext = os.path.splitext(os.path.basename(img_path))[0]
            
            found_control_images = []
            found_control_videos = []
            allow_video_controls = sd is not None and getattr(
                sd, 'supports_video_control_images', False)
            for control_path in control_path_list:
                for ext in img_ext_list:
                    if os.path.exists(os.path.join(control_path, file_name_no_ext + ext)):
                        found_control_images.append(os.path.join(control_path, file_name_no_ext + ext))
                        self.has_control_image = True
                        break
                else:
                    if allow_video_controls:
                        for ext in video_ext_list:
                            if os.path.exists(os.path.join(control_path, file_name_no_ext + ext)):
                                found_control_videos.append(os.path.join(control_path, file_name_no_ext + ext))
                                self.has_control_image = True
                                break
            # control VIDEO paths ride on the item; the model encodes and
            # disk-caches them on first use (see minimax_h3 ref2va)
            self.control_video_paths = found_control_videos or None
            self.control_path = found_control_images
            if len(self.control_path) == 0:
                self.control_path = None
            elif len(self.control_path) == 1:
                # only do one
                self.control_path = self.control_path[0]

        if dataset_config.control_from_same_folder:
            self.full_size_control_images = dataset_config.full_size_control_images
            self.has_control_image = True

    def get_new_control_paths(self: 'FileItemDTO'):
        if self.dataset_config.control_from_same_folder:
            pool_folder = os.path.dirname(self.path)
            img_files = []
            for ext in img_ext_list:
                img_files += glob.glob(os.path.join(pool_folder, f'*{ext}'))

            if len(img_files) > 1:
                current_path = os.path.normcase(os.path.abspath(self.path))
                img_files = [
                    img_path for img_path in img_files
                    if os.path.normcase(os.path.abspath(img_path)) != current_path
                ]

            num_controls = min(self.dataset_config.num_controls_from_same_folder, len(img_files))
            return random.sample(img_files, num_controls)

        return self.control_path

    def load_control_image(self: 'FileItemDTO'):
        if getattr(self, 'is_layered', False):
            from toolkit.layered_dataset import load_layered_tensor
            load_layered_tensor(self, composite_only=True)
            return
        control_tensors = []
        control_path_list = self.get_new_control_paths()
        if not isinstance(control_path_list, list):
            control_path_list = [control_path_list]
        # video-only controls leave control_path as None (their latents come
        # from the ref-video cache, not this image loader)
        control_path_list = [p for p in control_path_list if p is not None]
        
        for control_path in control_path_list:
            try:
                img = image_utils.open_static_image(control_path)

                if self.preserve_image_alpha:
                    img = img.convert("RGBA")
                elif image_utils.image_has_alpha(img):
                    img = img.convert("RGBA")
                    # Create a background with the specified transparent color
                    transparent_color = tuple(self.dataset_config.control_transparent_color)
                    background = Image.new("RGB", img.size, transparent_color)
                    # Paste the image on top using its alpha channel as mask
                    background.paste(img, mask=img.getchannel("A"))
                    img = background
                else:
                    # Already no alpha channel
                    img = img.convert("RGB")
            except Exception as e:
                print_acc(f"Error: {e}")
                print_acc(f"Error loading image: {control_path}")
            
            if not self.full_size_control_images:
                # we just scale them to 512x512:
                w, h = img.size
                img = img.resize((512, 512), Image.Resampling.BICUBIC)

            elif not self.use_raw_control_images:
                w, h = img.size
                if self.flip_x:
                    # do a flip
                    img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                if self.flip_y:
                    # do a flip
                    img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

                if self.dataset_config.buckets:
                    # scale and crop based on file item
                    img = img.resize((self.scale_to_width, self.scale_to_height), Image.Resampling.BICUBIC)
                    # img = transforms.CenterCrop((self.crop_height, self.crop_width))(img)
                    # crop
                    img = img.crop((
                        self.crop_x,
                        self.crop_y,
                        self.crop_x + self.crop_width,
                        self.crop_y + self.crop_height
                    ))
                else:
                    raise Exception("Control images not supported for non-bucket datasets")
            transform = transforms.Compose([
                transforms.ToTensor(),
            ])
            if self.aug_replay_spatial_transforms:
                tensor = self.augment_spatial_control(img, transform=transform)
            else:
                tensor = transform(img)
            control_tensors.append(tensor)
            
        if len(control_tensors) == 0:
            self.control_tensor = None
        elif len(control_tensors) == 1:
            self.control_tensor = control_tensors[0]
        elif self.use_raw_control_images:
            # just send the list of tensors as their shapes wont match
            self.control_tensor_list = control_tensors
        else:
            self.control_tensor = torch.stack(control_tensors, dim=0)

    def cleanup_control(self: 'FileItemDTO'):
        self.control_tensor = None
        self.control_tensor_list = None


class ClipImageFileItemDTOMixin:
    def __init__(self: 'FileItemDTO', *args, **kwargs):
        if hasattr(super(), '__init__'):
            super().__init__(*args, **kwargs)
        self.has_clip_image = False
        self.clip_image_path: Union[str, None] = None
        self.clip_image_tensor: Union[torch.Tensor, None] = None
        self.clip_image_embeds: Union[dict, None] = None
        self.clip_image_embeds_unconditional: Union[dict, None] = None
        self.has_clip_augmentations = False
        self.clip_image_aug_transform: Union[None, A.Compose] = None
        self.clip_image_processor: Union[None, CLIPImageProcessor] = None
        self.clip_image_encoder_path: Union[str, None] = None
        self.is_caching_clip_vision_to_disk = False
        self.is_vision_clip_cached = False
        self.clip_vision_is_quad = False
        self.clip_vision_load_device = 'cpu'
        self.clip_vision_unconditional_paths: Union[List[str], None] = None
        self._clip_vision_embeddings_path: Union[str, None] = None
        dataset_config: 'DatasetConfig' = kwargs.get('dataset_config', None)
        if dataset_config.clip_image_path is not None or dataset_config.clip_image_from_same_folder:
            # copy the clip image processor so the dataloader can do it
            sd = kwargs.get('sd', None)
            if hasattr(sd.adapter, 'clip_image_processor'):
                self.clip_image_processor = sd.adapter.clip_image_processor
        if dataset_config.clip_image_path is not None:
            # find the control image path
            clip_image_path = dataset_config.clip_image_path
            # we are using control images
            img_path = kwargs.get('path', None)
            file_name_no_ext = os.path.splitext(os.path.basename(img_path))[0]
            for ext in img_ext_list:
                if os.path.exists(os.path.join(clip_image_path, file_name_no_ext + ext)):
                    self.clip_image_path = os.path.join(clip_image_path, file_name_no_ext + ext)
                    self.has_clip_image = True
                    break
            self.build_clip_imag_augmentation_transform()
            
        if dataset_config.clip_image_from_same_folder:
            # assume we have one. We will pull it on load.
            self.has_clip_image = True
            self.build_clip_imag_augmentation_transform()

    def build_clip_imag_augmentation_transform(self: 'FileItemDTO'):
        if self.dataset_config.clip_image_augmentations is not None and len(self.dataset_config.clip_image_augmentations) > 0:
            self.has_clip_augmentations = True
            augmentations = [Augments(**aug) for aug in self.dataset_config.clip_image_augmentations]

            if self.dataset_config.clip_image_shuffle_augmentations:
                random.shuffle(augmentations)

            augmentation_list = []
            for aug in augmentations:
                # make sure method name is valid
                assert hasattr(A, aug.method_name), f"invalid augmentation method: {aug.method_name}"
                # get the method
                method = getattr(A, aug.method_name)
                # add the method to the list
                augmentation_list.append(method(**aug.params))

            self.clip_image_aug_transform = A.Compose(augmentation_list)

    def augment_clip_image(self: 'FileItemDTO', img: Image, transform: Union[None, transforms.Compose], ):
        if self.dataset_config.clip_image_shuffle_augmentations:
            self.build_clip_imag_augmentation_transform()

        open_cv_image = np.array(img)
        # Convert RGB to BGR
        open_cv_image = open_cv_image[:, :, ::-1].copy()

        if self.clip_vision_is_quad:
            # image is in a 2x2 gris. split, run augs, and recombine
            # split
            img1, img2 = np.hsplit(open_cv_image, 2)
            img1_1, img1_2 = np.vsplit(img1, 2)
            img2_1, img2_2 = np.vsplit(img2, 2)
            # apply augmentations
            img1_1 = self.clip_image_aug_transform(image=img1_1)["image"]
            img1_2 = self.clip_image_aug_transform(image=img1_2)["image"]
            img2_1 = self.clip_image_aug_transform(image=img2_1)["image"]
            img2_2 = self.clip_image_aug_transform(image=img2_2)["image"]
            # recombine
            augmented = np.vstack((np.hstack((img1_1, img1_2)), np.hstack((img2_1, img2_2))))

        else:
            # apply augmentations
            augmented = self.clip_image_aug_transform(image=open_cv_image)["image"]

        # convert back to RGB tensor
        augmented = cv2.cvtColor(augmented, cv2.COLOR_BGR2RGB)

        # convert to PIL image
        augmented = Image.fromarray(augmented)

        augmented_tensor = transforms.ToTensor()(augmented) if transform is None else transform(augmented)

        return augmented_tensor

    def get_clip_vision_info_dict(self: 'FileItemDTO'):
        item = OrderedDict([
            ("image_encoder_path", self.clip_image_encoder_path),
            ("filename", os.path.basename(self.clip_image_path)),
            ("is_quad", self.clip_vision_is_quad)
        ])
        # when adding items, do it after so we dont change old latents
        if self.flip_x:
            item["flip_x"] = True
        if self.flip_y:
            item["flip_y"] = True
        return item
    def get_clip_vision_embeddings_path(self: 'FileItemDTO', recalculate=False):
        if self._clip_vision_embeddings_path is not None and not recalculate:
            return self._clip_vision_embeddings_path
        else:
            # we store latents in a folder in same path as image called _latent_cache
            img_dir = os.path.dirname(self.clip_image_path)
            latent_dir = os.path.join(img_dir, '_clip_vision_cache')
            hash_dict = self.get_clip_vision_info_dict()
            filename_no_ext = os.path.splitext(os.path.basename(self.clip_image_path))[0]
            # get base64 hash of md5 checksum of hash_dict
            hash_input = json.dumps(hash_dict, sort_keys=True).encode('utf-8')
            hash_str = base64.urlsafe_b64encode(hashlib.md5(hash_input).digest()).decode('ascii')
            hash_str = hash_str.replace('=', '')
            self._clip_vision_embeddings_path = os.path.join(latent_dir, f'{filename_no_ext}_{hash_str}.safetensors')

        return self._clip_vision_embeddings_path
    
    def get_new_clip_image_path(self: 'FileItemDTO'):
        if self.dataset_config.clip_image_from_same_folder:
            # randomly grab an image path from the same folder
            pool_folder = os.path.dirname(self.path)
            # find all images in the folder
            img_files = []
            for ext in img_ext_list:
                img_files += glob.glob(os.path.join(pool_folder, f'*{ext}'))
            # remove the current image if len is greater than 1
            if len(img_files) > 1:
                img_files.remove(self.path)
            # randomly grab one
            return random.choice(img_files)
        else:
            return self.clip_image_path

    def load_clip_image(self: 'FileItemDTO'):
        is_dynamic_size_and_aspect = isinstance(self.clip_image_processor, PixtralVisionImagePreprocessorCompatible) or \
                                    isinstance(self.clip_image_processor, SiglipImageProcessor)
        if self.clip_image_processor is None:
            is_dynamic_size_and_aspect = True # serving it raw
        if self.is_vision_clip_cached:
            self.clip_image_embeds = load_file(self.get_clip_vision_embeddings_path())

            # get a random unconditional image
            if self.clip_vision_unconditional_paths is not None:
                unconditional_path = random.choice(self.clip_vision_unconditional_paths)
                self.clip_image_embeds_unconditional = load_file(unconditional_path)

            return
        clip_image_path = self.get_new_clip_image_path()
        try:
            img = image_utils.open_static_image(clip_image_path, mode='RGB')
        except Exception as e:
            # make a random noise image
            img = Image.new('RGB', (self.dataset_config.resolution, self.dataset_config.resolution))
            print_acc(f"Error: {e}")
            print_acc(f"Error loading image: {clip_image_path}")

        img = img.convert('RGB')

        if self.flip_x:
            # do a flip
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.flip_y:
            # do a flip
            img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            
        if is_dynamic_size_and_aspect:
            pass  # let the image processor handle it
        elif img.width != img.height:
            min_size = min(img.width, img.height)
            if self.dataset_config.square_crop:
                # center crop to a square
                img = transforms.CenterCrop(min_size)(img)
            else:
                # image must be square. If it is not, we will resize/squish it so it is, that way we don't crop out data
                # resize to the smallest dimension
                img = img.resize((min_size, min_size), Image.Resampling.BICUBIC)

        if self.has_clip_augmentations:
            self.clip_image_tensor = self.augment_clip_image(img, transform=None)
        else:
            self.clip_image_tensor = transforms.ToTensor()(img)

        # random crop
        # if self.dataset_config.clip_image_random_crop:
        #     # crop up to 20% on all sides. Keep is square
        #     crop_percent = random.randint(0, 20) / 100
        #     crop_width = int(self.clip_image_tensor.shape[2] * crop_percent)
        #     crop_height = int(self.clip_image_tensor.shape[1] * crop_percent)
        #     crop_left = random.randint(0, crop_width)
        #     crop_top = random.randint(0, crop_height)
        #     crop_right = self.clip_image_tensor.shape[2] - crop_width - crop_left
        #     crop_bottom = self.clip_image_tensor.shape[1] - crop_height - crop_top
        #     if len(self.clip_image_tensor.shape) == 3:
        #         self.clip_image_tensor = self.clip_image_tensor[:, crop_top:-crop_bottom, crop_left:-crop_right]
        #     elif len(self.clip_image_tensor.shape) == 4:
        #         self.clip_image_tensor = self.clip_image_tensor[:, :, crop_top:-crop_bottom, crop_left:-crop_right]

        if self.clip_image_processor is not None:
            # run it
            tensors_0_1 = self.clip_image_tensor.to(dtype=torch.float16)
            clip_out = self.clip_image_processor(
                images=tensors_0_1,
                return_tensors="pt",
                do_resize=True,
                do_rescale=False,
            ).pixel_values
            self.clip_image_tensor = clip_out.squeeze(0).clone().detach()

    def cleanup_clip_image(self: 'FileItemDTO'):
        self.clip_image_tensor = None
        self.clip_image_embeds = None




class AugmentationFileItemDTOMixin:
    def __init__(self: 'FileItemDTO', *args, **kwargs):
        if hasattr(super(), '__init__'):
            super().__init__(*args, **kwargs)
        self.has_augmentations = False
        self.unaugmented_tensor: Union[torch.Tensor, None] = None
        # self.augmentations: Union[None, List[Augments]] = None
        self.dataset_config: 'DatasetConfig' = kwargs.get('dataset_config', None)
        self.aug_transform: Union[None, A.Compose] = None
        self.aug_replay_spatial_transforms = None
        self.build_augmentation_transform()

    def build_augmentation_transform(self: 'FileItemDTO'):
        if self.dataset_config.augmentations is not None and len(self.dataset_config.augmentations) > 0:
            self.has_augmentations = True
            augmentations = [Augments(**aug) for aug in self.dataset_config.augmentations]

            if self.dataset_config.shuffle_augmentations:
                random.shuffle(augmentations)

            augmentation_list = []
            for aug in augmentations:
                # make sure method name is valid
                assert hasattr(A, aug.method_name), f"invalid augmentation method: {aug.method_name}"
                # get the method
                method = getattr(A, aug.method_name)
                # add the method to the list
                augmentation_list.append(method(**aug.params))

            # add additional targets so we can augment the control image
            self.aug_transform = A.ReplayCompose(augmentation_list, additional_targets={'image2': 'image'})

    def augment_image(self: 'FileItemDTO', img: Image, transform: Union[None, transforms.Compose], ):

        # rebuild each time if shuffle
        if self.dataset_config.shuffle_augmentations:
            self.build_augmentation_transform()

        # save the original tensor
        self.unaugmented_tensor = transforms.ToTensor()(img) if transform is None else transform(img)

        keep_alpha = getattr(self, 'preserve_image_alpha', False) and img.mode == 'RGBA'
        alpha = np.array(img.getchannel('A')) if keep_alpha else None
        open_cv_image = np.array(img.convert('RGB') if keep_alpha else img)
        # Convert RGB to BGR
        open_cv_image = open_cv_image[:, :, ::-1].copy()

        # apply augmentations
        transformed = self.aug_transform(image=open_cv_image, **({'mask': alpha} if keep_alpha else {}))
        augmented = transformed["image"]

        # save just the spatial transforms for controls and masks
        augmented_params = transformed["replay"]
        spatial_transforms = ['Rotate', 'Flip', 'HorizontalFlip', 'VerticalFlip', 'Resize', 'Crop', 'RandomCrop',
                              'ElasticTransform', 'GridDistortion', 'OpticalDistortion']
        # only store the spatial transforms
        augmented_params['transforms'] = [t for t in augmented_params['transforms'] if t['__class_fullname__'].split('.')[-1] in spatial_transforms]

        if self.dataset_config.replay_transforms:
            self.aug_replay_spatial_transforms = augmented_params

        # convert back to RGB tensor
        augmented = cv2.cvtColor(augmented, cv2.COLOR_BGR2RGB)
        if keep_alpha:
            augmented = np.concatenate([augmented, transformed['mask'][..., None]], axis=-1)

        # convert to PIL image
        augmented = Image.fromarray(augmented)

        augmented_tensor = transforms.ToTensor()(augmented) if transform is None else transform(augmented)

        return augmented_tensor

    # augment control images spatially consistent with transforms done to the main image
    def augment_spatial_control(self: 'FileItemDTO', img: Image, transform: Union[None, transforms.Compose] ):
        if self.aug_replay_spatial_transforms is None:
            # no transforms
            return transform(img)

        # save colorspace to convert back to
        colorspace = img.mode
        keep_alpha = getattr(self, 'preserve_image_alpha', False) and colorspace == 'RGBA'
        alpha = np.array(img.getchannel('A')) if keep_alpha else None

        # convert to rgb
        img = img.convert('RGB')

        open_cv_image = np.array(img)
        # Convert RGB to BGR
        open_cv_image = open_cv_image[:, :, ::-1].copy()

        # Replay transforms
        transformed = A.ReplayCompose.replay(self.aug_replay_spatial_transforms, image=open_cv_image, **({'mask': alpha} if keep_alpha else {}))
        augmented = transformed["image"]

        # convert back to RGB tensor
        augmented = cv2.cvtColor(augmented, cv2.COLOR_BGR2RGB)
        if keep_alpha:
            augmented = np.concatenate([augmented, transformed['mask'][..., None]], axis=-1)

        # convert to PIL image
        augmented = Image.fromarray(augmented)

        # convert back to original colorspace
        augmented = augmented.convert(colorspace)

        augmented_tensor = transforms.ToTensor()(augmented) if transform is None else transform(augmented)
        return augmented_tensor

    def cleanup_control(self: 'FileItemDTO'):
        self.unaugmented_tensor = None


class MaskFileItemDTOMixin:
    def __init__(self: 'FileItemDTO', *args, **kwargs):
        if hasattr(super(), '__init__'):
            super().__init__(*args, **kwargs)
        self.has_mask_image = False
        self.mask_path: Union[str, None] = None
        self.mask_tensor: Union[torch.Tensor, None] = None
        self.use_alpha_as_mask: bool = False
        dataset_config: 'DatasetConfig' = kwargs.get('dataset_config', None)
        self.mask_min_value = dataset_config.mask_min_value
        if dataset_config.alpha_mask:
            self.use_alpha_as_mask = True
            self.mask_path = kwargs.get('path', None)
            self.has_mask_image = True
        elif dataset_config.mask_path is not None:
            # find the control image path
            mask_path = dataset_config.mask_path if dataset_config.mask_path is not None else dataset_config.alpha_mask
            # we are using control images
            img_path = kwargs.get('path', None)
            file_name_no_ext = os.path.splitext(os.path.basename(img_path))[0]
            for ext in img_ext_list:
                if os.path.exists(os.path.join(mask_path, file_name_no_ext + ext)):
                    self.mask_path = os.path.join(mask_path, file_name_no_ext + ext)
                    self.has_mask_image = True
                    break

    def load_mask_image(self: 'FileItemDTO'):
        try:
            img = image_utils.open_static_image(
                self.mask_path,
                mode='RGBA' if self.use_alpha_as_mask else None,
                require_alpha=self.use_alpha_as_mask,
            )
        except Exception as e:
            print_acc(f"Error: {e}")
            print_acc(f"Error loading image: {self.mask_path}")
            raise Exception(f"Mask image loading error ({self.mask_path}): {e}") from e

        if self.use_alpha_as_mask or image_utils.image_has_alpha(img):
            # pipeline expectws an rgb image so we need to put alpha in all channels
            np_img = np.array(img.convert("RGBA"))
            np_img[:, :, :3] = np_img[:, :, 3:]

            np_img = np_img[:, :, :3]
            img = Image.fromarray(np_img)

        img = img.convert('RGB')
        if self.dataset_config.invert_mask:
            img = ImageOps.invert(img)
        w, h = img.size
        fix_size = False
        if w > h and self.scale_to_width < self.scale_to_height:
            # throw error, they should match
            print_acc(f"unexpected values: w={w}, h={h}, file_item.scale_to_width={self.scale_to_width}, file_item.scale_to_height={self.scale_to_height}, file_item.path={self.path}")
            fix_size = True
        elif h > w and self.scale_to_height < self.scale_to_width:
            # throw error, they should match
            print_acc(f"unexpected values: w={w}, h={h}, file_item.scale_to_width={self.scale_to_width}, file_item.scale_to_height={self.scale_to_height}, file_item.path={self.path}")
            fix_size = True

        if fix_size:
            # swap all the sizes
            self.scale_to_width, self.scale_to_height = self.scale_to_height, self.scale_to_width
            self.crop_width, self.crop_height = self.crop_height, self.crop_width
            self.crop_x, self.crop_y = self.crop_y, self.crop_x




        if self.flip_x:
            # do a flip
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.flip_y:
            # do a flip
            img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

        # randomly apply a blur up to 0.5% of the size of the min (width, height)
        min_size = min(img.width, img.height)
        blur_radius = int(min_size * random.random() * 0.005)
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

        # make grayscale
        img = img.convert('L')

        if self.dataset_config.buckets:
            # scale and crop based on file item
            img = img.resize((self.scale_to_width, self.scale_to_height), Image.Resampling.BICUBIC)
            # img = transforms.CenterCrop((self.crop_height, self.crop_width))(img)
            # crop
            img = img.crop((
                self.crop_x,
                self.crop_y,
                self.crop_x + self.crop_width,
                self.crop_y + self.crop_height
            ))
        else:
            raise Exception("Mask images not supported for non-bucket datasets")

        transform = transforms.Compose([
            transforms.ToTensor(),
        ])
        if self.aug_replay_spatial_transforms:
            self.mask_tensor = self.augment_spatial_control(img, transform=transform)
        else:
            self.mask_tensor = transform(img)
        self.mask_tensor = value_map(self.mask_tensor, 0, 1.0, self.mask_min_value, 1.0)
        # convert to grayscale

    def cleanup_mask(self: 'FileItemDTO'):
        self.mask_tensor = None


class UnconditionalFileItemDTOMixin:
    def __init__(self: 'FileItemDTO', *args, **kwargs):
        if hasattr(super(), '__init__'):
            super().__init__(*args, **kwargs)
        self.has_unconditional = False
        self.unconditional_path: Union[str, None] = None
        self.unconditional_tensor: Union[torch.Tensor, None] = None
        self.unconditional_latent: Union[torch.Tensor, None] = None
        self.unconditional_transforms = self.dataloader_transforms
        dataset_config: 'DatasetConfig' = kwargs.get('dataset_config', None)

        if dataset_config.unconditional_path is not None:
            # we are using control images
            img_path = kwargs.get('path', None)
            file_name_no_ext = os.path.splitext(os.path.basename(img_path))[0]
            for ext in img_ext_list:
                if os.path.exists(os.path.join(dataset_config.unconditional_path, file_name_no_ext + ext)):
                    self.unconditional_path = os.path.join(dataset_config.unconditional_path, file_name_no_ext + ext)
                    self.has_unconditional = True
                    break

    def load_unconditional_image(self: 'FileItemDTO'):
        try:
            img = image_utils.open_static_image(self.unconditional_path, mode='RGB')
        except Exception as e:
            print_acc(f"Error: {e}")
            print_acc(f"Error loading image: {self.mask_path}")
            raise Exception(f"Unconditional image loading error ({self.unconditional_path}): {e}") from e

        img = img.convert('RGB')
        w, h = img.size
        if w > h and self.scale_to_width < self.scale_to_height:
            # throw error, they should match
            raise ValueError(
                f"unexpected values: w={w}, h={h}, file_item.scale_to_width={self.scale_to_width}, file_item.scale_to_height={self.scale_to_height}, file_item.path={self.path}")
        elif h > w and self.scale_to_height < self.scale_to_width:
            # throw error, they should match
            raise ValueError(
                f"unexpected values: w={w}, h={h}, file_item.scale_to_width={self.scale_to_width}, file_item.scale_to_height={self.scale_to_height}, file_item.path={self.path}")

        if self.flip_x:
            # do a flip
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.flip_y:
            # do a flip
            img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

        if self.dataset_config.buckets:
            # scale and crop based on file item
            img = img.resize((self.scale_to_width, self.scale_to_height), Image.Resampling.BICUBIC)
            # img = transforms.CenterCrop((self.crop_height, self.crop_width))(img)
            # crop
            img = img.crop((
                self.crop_x,
                self.crop_y,
                self.crop_x + self.crop_width,
                self.crop_y + self.crop_height
            ))
        else:
            raise Exception("Unconditional images are not supported for non-bucket datasets")

        if self.aug_replay_spatial_transforms:
            self.unconditional_tensor = self.augment_spatial_control(img, transform=self.unconditional_transforms)
        else:
            self.unconditional_tensor = self.unconditional_transforms(img)

    def cleanup_unconditional(self: 'FileItemDTO'):
        self.unconditional_tensor = None
        self.unconditional_latent = None


class PoiFileItemDTOMixin:
    # Point of interest bounding box. Allows for dynamic cropping without cropping out the main subject
    # items in the poi will always be inside the image when random cropping
    def __init__(self: 'FileItemDTO', *args, **kwargs):
        if hasattr(super(), '__init__'):
            super().__init__(*args, **kwargs)
        # poi is a name of the box point of interest in the caption json file
        dataset_config = kwargs.get('dataset_config', None)
        path = kwargs.get('path', None)
        self.poi: Union[str, None] = dataset_config.poi
        self.has_point_of_interest = self.poi is not None
        self.poi_x: Union[int, None] = None
        self.poi_y: Union[int, None] = None
        self.poi_width: Union[int, None] = None
        self.poi_height: Union[int, None] = None

        if self.poi is not None:
            # make sure latent caching is off
            if dataset_config.cache_latents or dataset_config.cache_latents_to_disk:
                raise Exception(
                    f"Error: poi is not supported when caching latents. Please set cache_latents and cache_latents_to_disk to False in the dataset config"
                )
                # make sure we are loading through json
            if dataset_config.caption_ext != 'json':
                raise Exception(
                    f"Error: poi is only supported when using json captions. Please set caption_ext to json in the dataset config"
                )
            self.poi = self.poi.strip()
            # get the caption path
            file_path_no_ext = os.path.splitext(path)[0]
            caption_path = file_path_no_ext + '.json'
            if not os.path.exists(caption_path):
                raise Exception(f"Error: caption file not found for poi: {caption_path}")
            with open(caption_path, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            if 'poi' not in json_data:
                print_acc(f"Warning: poi not found in caption file: {caption_path}")
            if self.poi not in json_data['poi']:
                print_acc(f"Warning: poi not found in caption file: {caption_path}")
            # poi has, x, y, width, height
            # do full image if no poi
            self.poi_x = 0
            self.poi_y = 0
            self.poi_width = self.width
            self.poi_height = self.height
            try:
                if self.poi in json_data['poi']:
                    poi = json_data['poi'][self.poi]
                    self.poi_x = int(poi['x'])
                    self.poi_y = int(poi['y'])
                    self.poi_width = int(poi['width'])
                    self.poi_height = int(poi['height'])
            except Exception as e:
                pass

            # handle flipping
            if kwargs.get('flip_x', False):
                # flip the poi
                self.poi_x = self.width - self.poi_x - self.poi_width
            if kwargs.get('flip_y', False):
                # flip the poi
                self.poi_y = self.height - self.poi_y - self.poi_height

    def setup_poi_bucket(self: 'FileItemDTO'):
        initial_width = int(self.width * self.dataset_config.scale)
        initial_height = int(self.height * self.dataset_config.scale)
        # we are using poi, so we need to calculate the bucket based on the poi

        # if img resolution is less than dataset resolution, just return and let the normal bucketing happen
        img_resolution = get_resolution(initial_width, initial_height)
        if img_resolution <= self.dataset_config.resolution:
            return False  # will trigger normal bucketing

        bucket_tolerance = self.dataset_config.bucket_tolerance
        poi_x = int(self.poi_x * self.dataset_config.scale)
        poi_y = int(self.poi_y * self.dataset_config.scale)
        poi_width = int(self.poi_width * self.dataset_config.scale)
        poi_height = int(self.poi_height * self.dataset_config.scale)

        # loop to keep expanding until we are at the proper resolution. This is not ideal, we can probably handle it better
        num_loops = 0
        while True:
            # crop left
            if poi_x > 0:
                poi_x = random.randint(0, poi_x)
            else:
                poi_x = 0

            # crop right
            cr_min = poi_x + poi_width
            if cr_min < initial_width:
                crop_right = random.randint(poi_x + poi_width, initial_width)
            else:
                crop_right = initial_width

            poi_width = crop_right - poi_x

            if poi_y > 0:
                poi_y = random.randint(0, poi_y)
            else:
                poi_y = 0

            if poi_y + poi_height < initial_height:
                crop_bottom = random.randint(poi_y + poi_height, initial_height)
            else:
                crop_bottom = initial_height

            poi_height = crop_bottom - poi_y
            try:
                # now we have our random crop, but it may be smaller than resolution. Check and expand if needed
                current_resolution = get_resolution(poi_width, poi_height)
            except Exception as e:
                print_acc(f"Error: {e}")
                print_acc(f"Error getting resolution: {self.path}")
                raise e
                return False
            if current_resolution >= self.dataset_config.resolution:
                # We can break now
                break
            else:
                num_loops += 1
                if num_loops > 100:
                    print_acc(
                        f"Warning: poi bucketing looped too many times. This should not happen. Please report this issue.")
                    return False

        new_width = poi_width
        new_height = poi_height

        bucket_resolution = get_bucket_for_image_size(
            new_width, new_height,
            resolution=self.dataset_config.resolution,
            divisibility=bucket_tolerance
        )

        width_scale_factor = bucket_resolution["width"] / new_width
        height_scale_factor = bucket_resolution["height"] / new_height
        # Use the maximum of the scale factors to ensure both dimensions are scaled above the bucket resolution
        max_scale_factor = max(width_scale_factor, height_scale_factor)

        self.scale_to_width = math.ceil(initial_width * max_scale_factor)
        self.scale_to_height = math.ceil(initial_height * max_scale_factor)
        self.crop_width = bucket_resolution['width']
        self.crop_height = bucket_resolution['height']
        self.crop_x = int(poi_x * max_scale_factor)
        self.crop_y = int(poi_y * max_scale_factor)

        if self.scale_to_width < self.crop_x + self.crop_width or self.scale_to_height < self.crop_y + self.crop_height:
            # todo look into this. This still happens sometimes
            print_acc('size mismatch')

        return True


class ArgBreakMixin:
    # just stops super calls form hitting object
    def __init__(self, *args, **kwargs):
        pass


def _latent_to_uint8(latent: torch.Tensor) -> torch.Tensor:
    # Pixel-space latents in [-1, 1] -> compact uint8 storage.
    return ((latent.float().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)


def _latent_from_uint8(latent: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    # Compact pixel-space cache -> normalized pixel tensor in [-1, 1].
    return (latent.to(torch.float32) / 127.5 - 1.0).to(dtype)


def _waveform_to_int16(waveform: torch.Tensor) -> torch.Tensor:
    # audio waveform in [-1, 1] -> int16 for compact caching. 8 bits is too coarse for audio.
    return (waveform.float().clamp(-1, 1) * 32767.0).round().to(torch.int16)


def _waveform_from_int16(waveform: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    # int16 -> audio waveform in [-1, 1]
    return (waveform.to(torch.float32) / 32767.0).to(dtype)


def _dto_extras_from_state_dict(state_dict) -> dict:
    """Extra latent streams in a cache file: legacy named keys written by
    older versions plus the generic dto.<name> keys new caches write."""
    extras = {}
    if 'audio_latent' in state_dict:
        extras['audio'] = state_dict['audio_latent']
    for k, v in state_dict.items():
        if k.startswith(DISK_PREFIX):
            extras[k[len(DISK_PREFIX):]] = v
    return extras


class LatentCachingFileItemDTOMixin:
    def __init__(self, *args, **kwargs):
        # if we have super, call it
        if hasattr(super(), '__init__'):
            super().__init__(*args, **kwargs)
        # a plain tensor, or a DTO carrying extra streams (audio rows, ...)
        self._encoded_latent: Union[torch.Tensor, None] = None
        self._cached_first_frame_latent: Union[torch.Tensor, None] = None
        self._cached_audio_latent: Union[torch.Tensor, None] = None
        self._cached_tensor_uint8: Union[torch.Tensor, None] = None
        self._cached_waveform_int16: Union[torch.Tensor, None] = None
        self._cached_waveform_sample_rate: Union[int, None] = None
        self._latent_path: Union[str, None] = None
        self.is_latent_cached = False
        self.is_caching_to_disk = False
        self.is_caching_to_memory = False
        self.latent_load_device = 'cpu'
        # todo, increment this if we change the latent format to invalidate cache
        self.latent_version = 1

    def get_latent_info_dict(self: 'FileItemDTO'):
        item = OrderedDict([
            ("filename", os.path.basename(self.path)),
            ("file_signature", self.file_signature),
            ("scale_to_width", self.scale_to_width),
            ("scale_to_height", self.scale_to_height),
            ("crop_x", self.crop_x),
            ("crop_y", self.crop_y),
            ("crop_width", self.crop_width),
            ("crop_height", self.crop_height),
            ("latent_space_version", self.latent_space_version),
            ("latent_version", self.latent_version),
            # Include both values: legacy caches could contain either transform.
            ("standardize_images", self.dataset_config.standardize_images),
        ])
        if getattr(self, "preserve_image_alpha", False):
            item["image_channels"] = 4
        if getattr(self, 'is_layered', False):
            item['layered_signature'] = self.layered_signature
            item['layered_frames'] = self.num_frames
        is_video = self.is_video
        # when adding items, do it after so we dont change old latents
        if self.flip_x:
            item["flip_x"] = True
        if self.flip_y:
            item["flip_y"] = True
        if is_video and self.dataset_config.auto_frame_count:
            # don't store num frames here as it is calculated dynamically
            item["auto_frame_count"] = True
            is_video = True
        elif is_video:
            item["num_frames"] = self.num_frames
        if is_video and self.dataset_config.fps != 24:
            # only add fps if it deviates from the default
            item["fps"] = self.dataset_config.fps
        if is_video and self.dataset_config.do_i2v:
                item["do_i2v"] = True
        if is_video and self.dataset_config.do_audio:
            item["do_audio"] = True
            if self.dataset_config.audio_normalize:
                item["audio_normalize"] = True
            if self.dataset_config.audio_preserve_pitch:
                item["audio_preserve_pitch"] = True
        if self.is_audio_model:
            item["is_audio_model"] = True
            item["sample_rate"] = self.sample_rate
        if self.dataset_config.cache_tensors_to_disk:
            item["cache_tensors_to_disk"] = True
        return item

    def get_latent_path(self: 'FileItemDTO', recalculate=False):
        if self._latent_path is not None and not recalculate:
            return self._latent_path
        else:
            # we store latents in a folder in same path as image called _latent_cache
            img_dir = os.path.dirname(self.path)
            latent_dir = os.path.join(img_dir, '_latent_cache')
            hash_dict = self.get_latent_info_dict()
            filename_no_ext = os.path.splitext(os.path.basename(self.path))[0]
            # get base64 hash of md5 checksum of hash_dict
            hash_input = json.dumps(hash_dict, sort_keys=True).encode('utf-8')
            hash_str = base64.urlsafe_b64encode(hashlib.md5(hash_input).digest()).decode('ascii')
            hash_str = hash_str.replace('=', '')
            self._latent_path = os.path.join(latent_dir, f'{filename_no_ext}_{hash_str}.safetensors')

        return self._latent_path

    def cleanup_latent(self):
        if self._encoded_latent is not None:
            if not self.is_caching_to_memory:
                # we are caching on disk, don't save in memory
                self._encoded_latent = None
                self._cached_first_frame_latent = None
                self._cached_audio_latent = None
                self._cached_tensor_uint8 = None
                self._cached_waveform_int16 = None
                self._cached_waveform_sample_rate = None
            else:
                # move it back to cpu (a DTO carries its extras along)
                self._encoded_latent = self._encoded_latent.to('cpu')
                if self._cached_first_frame_latent is not None:
                    self._cached_first_frame_latent = self._cached_first_frame_latent.to('cpu')

    def get_latent(self, device=None):
        if not self.is_latent_cached:
            return None
        if self._encoded_latent is None:
            # load it from disk
            state_dict = load_file(
                self.get_latent_path(),
                # device=device if device is not None else self.latent_load_device
                device='cpu'
            )
            self._encoded_latent = state_dict['latent']
            if self._encoded_latent.dtype == torch.uint8:
                self._encoded_latent = _latent_from_uint8(self._encoded_latent)
            if 'first_frame_latent' in state_dict:
                self._cached_first_frame_latent = state_dict['first_frame_latent']
                if self._cached_first_frame_latent.dtype == torch.uint8:
                    self._cached_first_frame_latent = _latent_from_uint8(self._cached_first_frame_latent)
            extras = _dto_extras_from_state_dict(state_dict)
            if extras:
                self._encoded_latent = DTO(self._encoded_latent, **extras)
            if 'num_frames' in state_dict:
                self.num_frames = int(state_dict['num_frames'].item())
            if 'tensor' in state_dict:
                self._cached_tensor_uint8 = state_dict['tensor']
            if 'waveform' in state_dict:
                self._cached_waveform_int16 = state_dict['waveform']
                self._cached_waveform_sample_rate = int(state_dict['waveform_sample_rate'].item())
        # FileItemDTO materializes cached pixels only when a consumer reads them.
        if self._cached_waveform_int16 is not None and self.audio_data is None:
            waveform = _waveform_from_int16(self._cached_waveform_int16)
            self.audio_tensor = waveform
            self.audio_data = {
                "waveform": waveform,
                "sample_rate": self._cached_waveform_sample_rate,
            }
            if self.is_audio_model:
                self.tensor = waveform
        return self._encoded_latent


class LatentCachingMixin:
    def __init__(self: 'AiToolkitDataset', **kwargs):
        # if we have super, call it
        if hasattr(super(), '__init__'):
            super().__init__(**kwargs)
        self.latent_cache = {}

    def _reuse_published_latent(self, latent_path):
        try:
            state_dict = load_file(latent_path, device='cpu')
            # Exercise the normal decoder before accepting a concurrent winner.
            # An empty target list validates the state without changing items.
            self._assign_latent_state_to_file_items([], state_dict)
            return state_dict
        except (OSError, SafetensorError, KeyError, ValueError, RuntimeError, TypeError):
            return None

    def _assign_latent_state_to_file_items(
            self: 'AiToolkitDataset',
            file_items: List['FileItemDTO'],
            state_dict: OrderedDict,
    ):
        latent = state_dict['latent']
        if latent.dtype == torch.uint8:
            latent = _latent_from_uint8(latent)
        latent = latent.to('cpu', dtype=self.sd.torch_dtype)
        first_frame_latent = None
        audio_latent = None
        tensor_uint8 = state_dict.get('tensor')
        waveform_int16 = state_dict.get('waveform')
        waveform_sample_rate = (
            int(state_dict['waveform_sample_rate'].item())
            if 'waveform_sample_rate' in state_dict
            else None
        )
        num_frames = None
        if 'first_frame_latent' in state_dict:
            first_frame_latent = state_dict['first_frame_latent']
            if first_frame_latent.dtype == torch.uint8:
                first_frame_latent = _latent_from_uint8(first_frame_latent)
            first_frame_latent = first_frame_latent.to('cpu', dtype=self.sd.torch_dtype)
        extras = _dto_extras_from_state_dict(state_dict)
        if 'audio' in extras:
            audio_latent = extras['audio'].to('cpu', dtype=self.sd.torch_dtype)
        if extras:
            latent = DTO(latent, **extras).to('cpu', dtype=self.sd.torch_dtype)
        if 'num_frames' in state_dict:
            num_frames = int(state_dict['num_frames'].item())

        for file_item in file_items:
            file_item._encoded_latent = latent
            file_item._cached_first_frame_latent = first_frame_latent
            file_item._cached_audio_latent = audio_latent
            file_item._cached_tensor_uint8 = tensor_uint8
            file_item._cached_waveform_int16 = waveform_int16
            file_item._cached_waveform_sample_rate = waveform_sample_rate
            if num_frames is not None:
                file_item.num_frames = num_frames

    def _encode_latent_for_file_item(
            self: 'AiToolkitDataset',
            file_item: 'FileItemDTO',
            latent_path: str,
            to_disk: bool,
    ):
        file_item.load_and_process_image(self.transform, only_load_latents=True)
        dtype = self.sd.torch_dtype
        device = self.sd.device_torch
        state_dict = OrderedDict()
        frames = None

        if self.dataset_config.cache_tensors_to_disk:
            if not file_item.is_audio_model:
                state_dict['tensor'] = _latent_to_uint8(file_item.tensor).cpu()
            else:
                state_dict['waveform'] = _waveform_to_int16(file_item.tensor).cpu()
                state_dict['waveform_sample_rate'] = torch.tensor(file_item.sample_rate, dtype=torch.int32)
            if file_item.audio_data is not None:
                state_dict['waveform'] = _waveform_to_int16(
                    file_item.audio_data['waveform']
                ).cpu()
                state_dict['waveform_sample_rate'] = torch.tensor(
                    int(file_item.audio_data['sample_rate']), dtype=torch.int32
                )

        # add batch dimension
        try:
            input_dtype = torch.float32 if file_item.is_audio_model else dtype
            imgs = file_item.tensor.unsqueeze(0).to(device, dtype=input_dtype)
            latent = self.sd.encode_images(imgs)
            latent = latent.map(lambda value: value.squeeze(0)) if isinstance(latent, DTO) else latent.squeeze(0)
            if isinstance(latent, DTO):
                state_dict.update(latent.detach().cpu().clone().to_state_dict())
            else:
                state_dict['latent'] = latent.clone().detach().cpu()
        except Exception as e:
            print_acc(f"Error processing image: {file_item.path}")
            print_acc(f"Error: {str(e)}")
            raise e

        # do first frame
        is_video = file_item.is_video
        if is_video and self.dataset_config.do_i2v:
            frames = file_item.tensor.unsqueeze(0).to(device, dtype=dtype)
            if len(frames.shape) == 4:
                first_frames = frames
            elif len(frames.shape) == 5:
                first_frames = frames[:, 0]
            else:
                raise ValueError(f"Unknown frame shape {frames.shape}")
            first_frame_latent = self.sd.encode_images(first_frames).squeeze(0)
            state_dict['first_frame_latent'] = first_frame_latent.clone().detach().cpu()
            del first_frame_latent

        # audio (video+audio models only - audio-only models already encoded above via encode_images)
        if not file_item.is_audio_model and file_item.audio_data is not None:
            audio_latent = self.sd.encode_audio([file_item.audio_data]).squeeze(0)
            # The legacy reader still accepts audio_latent; new caches use the
            # generic DTO namespace so additional streams can be added safely.
            state_dict[f'{DISK_PREFIX}audio'] = audio_latent.clone().detach().cpu()
            del audio_latent

        if is_video:
            state_dict['num_frames'] = torch.tensor(file_item.num_frames, dtype=torch.int32)

        if to_disk:
            meta = get_meta_for_safetensors(file_item.get_latent_info_dict())
            os.makedirs(os.path.dirname(latent_path), exist_ok=True)
            disk_state_dict = OrderedDict(state_dict)
            if getattr(self.sd, 'cache_latents_as_uint8', False):
                disk_state_dict['latent'] = _latent_to_uint8(state_dict['latent'])
                if 'first_frame_latent' in state_dict:
                    disk_state_dict['first_frame_latent'] = _latent_to_uint8(
                        state_dict['first_frame_latent']
                    )
            # Independent jobs can populate the same dataset cache. Only expose
            # a complete file, and leave any previous cache intact on failure.
            descriptor, temporary_path = tempfile.mkstemp(
                prefix=f'.{os.path.basename(latent_path)}.',
                suffix='.tmp',
                dir=os.path.dirname(latent_path),
            )
            os.close(descriptor)
            try:
                save_file(disk_state_dict, temporary_path, metadata=meta)
                published_state = self._reuse_published_latent(latent_path)
                if published_state is None:
                    try:
                        os.replace(temporary_path, latent_path)
                    except PermissionError:
                        # Windows can reject replacing a just-published file
                        # while another reader holds its mapped tensors open.
                        published_state = self._reuse_published_latent(latent_path)
                        if published_state is None:
                            raise
                if published_state is not None:
                    state_dict = published_state
            finally:
                try:
                    os.remove(temporary_path)
                except FileNotFoundError:
                    pass
            del disk_state_dict

        del imgs
        del latent
        del frames
        del file_item.tensor
        file_item.cleanup()

        return state_dict

    def cache_latents_all_latents(self: 'AiToolkitDataset'):
        with accelerator.main_process_first():
            # cache all latents to disk
            to_disk = self.is_caching_latents_to_disk
            to_memory = self.is_caching_latents_to_memory

            file_items_by_latent_path = OrderedDict()
            for file_item in self.file_list:
                file_item.is_caching_to_disk = to_disk
                file_item.is_caching_to_memory = to_memory
                file_item.latent_load_device = self.sd.device

                latent_path = file_item.get_latent_path(recalculate=True)
                if latent_path not in file_items_by_latent_path:
                    file_items_by_latent_path[latent_path] = []
                file_items_by_latent_path[latent_path].append(file_item)

            missing_latent_paths = []
            existing_latent_paths = []
            for latent_path, file_items in file_items_by_latent_path.items():
                if to_disk or to_memory:
                    try:
                        if to_memory:
                            state_dict = load_file(latent_path, device='cpu')
                            self._assign_latent_state_to_file_items(file_items, state_dict)
                            del state_dict
                        else:
                            # Validate the header and file length without loading
                            # every latent tensor into RAM for disk-only caches.
                            with safe_open(latent_path, framework='pt', device='cpu') as cached:
                                if 'latent' not in cached.keys():
                                    raise ValueError('Latent cache has no latent tensor')
                    except FileNotFoundError:
                        pass
                    except (OSError, SafetensorError, KeyError, ValueError) as error:
                        print_acc(f"Rebuilding unreadable latent cache {latent_path}: {error}")
                    else:
                        existing_latent_paths.append(latent_path)
                        continue
                missing_latent_paths.append(latent_path)

            if len(missing_latent_paths) == 0 and len(existing_latent_paths) > 0:
                print_acc(f"Using existing latent cache for {self.dataset_path}")
            else:
                print_acc(f"Caching latents for {self.dataset_path}")
                if to_disk:
                    print_acc(" - Saving latents to disk")
                if len(existing_latent_paths) > 0:
                    print_acc(f" - Reusing {len(existing_latent_paths)} existing latent files")
            if to_memory:
                print_acc(" - Keeping latents in memory")

            if len(missing_latent_paths) > 0:
                # move sd items to cpu except for vae
                self.sd.set_device_state_preset('cache_latents')
                failed_items = []

                try:
                    with LatentImageStager(
                        getattr(self.dataset_config, 'latent_decode_prefetch', True) and len(missing_latent_paths) > 1
                    ) as stager:
                        stager.submit(file_items_by_latent_path[missing_latent_paths[0]][0])
                        for index, latent_path in enumerate(tqdm(missing_latent_paths, desc=f'Caching latents{" to disk" if to_disk else ""}')):
                            file_items = file_items_by_latent_path[latent_path]
                            file_item = file_items[0]
                            next_item = (
                                file_items_by_latent_path[missing_latent_paths[index + 1]][0]
                                if index + 1 < len(missing_latent_paths) else None
                            )
                            prepared_image = None
                            try:
                                try:
                                    prepared_image = stager.take_and_stage(next_item)
                                except Exception:
                                    # Speculation must not bypass a cache published
                                    # since the missing scan, or change owner errors.
                                    prepared_image = None
                                if prepared_image is not None:
                                    file_item._latent_predecoded_image = prepared_image
                                state_dict = self._reuse_published_latent(latent_path) if to_disk else None
                                if state_dict is None:
                                    state_dict = self._encode_latent_for_file_item(file_item, latent_path, to_disk)
                                for warning in getattr(self.sd, 'pop_encode_warnings', lambda: [])():
                                    print_acc(f"{file_item.path}: {warning}")
                            except Exception as error:
                                print_acc(f"Skipping cache item {file_item.path}: {error}")
                                failed_items.extend(file_items)
                                continue
                            finally:
                                if prepared_image is not None:
                                    del file_item._latent_predecoded_image
                                    prepared_image.close()
                            if to_memory:
                                self._assign_latent_state_to_file_items(file_items, state_dict)
                            del state_dict
                finally:
                    self.sd.restore_device_state()

                if failed_items:
                    failed_ids = {id(item) for item in failed_items}
                    # Buckets were built before encoding. Remap their indices
                    # without recomputing crops or changing existing cache keys.
                    surviving_indices = {}
                    surviving_items = []
                    for old_index, item in enumerate(self.file_list):
                        if id(item) not in failed_ids:
                            surviving_indices[old_index] = len(surviving_items)
                            surviving_items.append(item)
                    self.file_list = surviving_items
                    if not self.file_list:
                        raise ValueError(f"No usable samples remain after caching latents for {self.dataset_path}")
                    if self.dataset_config.buckets:
                        for bucket in self.buckets.values():
                            bucket.file_list_idx = [
                                surviving_indices[index] for index in bucket.file_list_idx
                                if index in surviving_indices
                            ]
                        self.buckets = {
                            key: bucket for key, bucket in self.buckets.items()
                            if bucket.file_list_idx
                        }
                        self.build_batch_indices()

            # Failed samples have already been removed and buckets remapped.
            # Iterating the survivor list avoids O(n²) equality membership tests.
            mark_cached_survivors(self.file_list)

class TextEmbeddingFileItemDTOMixin:
    def __init__(self, *args, **kwargs):
        # if we have super, call it
        if hasattr(super(), '__init__'):
            super().__init__(*args, **kwargs)
        self.prompt_embeds: Union[PromptEmbeds, None] = None
        self._text_embedding_path: Union[str, None] = None
        # diff output preservation embeds (caption with trigger word replaced by class)
        self.dop_prompt_embeds: Union[PromptEmbeds, None] = None
        self._dop_text_embedding_path: Union[str, None] = None
        # blank caption embeds used for caption dropout when caching text embeddings
        self._blank_text_embedding_path: Union[str, None] = None
        # DOP embeds for dropout steps (dropout caption with trigger replaced by class)
        self._dop_blank_text_embedding_path: Union[str, None] = None
        # D-OPSD teacher embeds (caption with trigger replaced by the self-reference
        # token, encoded WITH the item's own image/video as the vision reference)
        self.dopsd_prompt_embeds: Union[PromptEmbeds, None] = None
        self._dopsd_text_embedding_path: Union[str, None] = None
        self._dopsd_blank_text_embedding_path: Union[str, None] = None
        self._loaded_text_embedding_path: Union[str, None] = None
        self._caption_was_dropped = False
        self.is_text_embedding_cached = False
        self.text_embedding_load_device = 'cpu'
        self.text_embedding_version = 1

    def get_text_embedding_info_dict(self: 'FileItemDTO', caption_override=None, text_only=False, dopsd_self_ref=False):
        # make sure the caption is loaded here
        # TODO: we need a way to cache all the other features like trigger words, DOP, etc. For now, we need to throw an error if not compatible.
        if self.caption is None:
            self.load_caption()
        item = OrderedDict([
            ("caption", self.caption if caption_override is None else caption_override),
            ("text_embedding_space_version", self.text_embedding_space_version),
            ("text_embedding_version", self.text_embedding_version),
        ])
        if getattr(self, 'is_layered', False):
            item['layered_signature'] = self.layered_signature
            item['layered_geometry'] = [self.scale_to_width, self.scale_to_height, self.crop_x,
                self.crop_y, self.crop_width, self.crop_height, self.flip_x, self.flip_y]
        if dopsd_self_ref:
            # teacher embeds carry the item's own media as the vision reference
            item["dopsd_self_ref"] = True
            return item
        # Explicit text-only callers omit reference conditioning from the key.
        if text_only:
            return item
        is_ming_comfy = self.text_embedding_space_version.endswith('_ming_comfy_v1')
        if (getattr(self, "preserve_image_alpha", False) or is_ming_comfy) and self.control_path is not None:
            item["reference_crop"] = [self.scale_to_width, self.scale_to_height, self.crop_x, self.crop_y,
                self.crop_width, self.crop_height, self.flip_x, self.flip_y]
        # if we have a control image, cache the path
        if self.encode_control_in_text_embeddings and self.control_path is not None:
            item["control_path"] = self.control_path
            if getattr(self, 'text_embedding_uses_target_size', False) and getattr(self, 'crop_width', None):
                item["control_target_size"] = [self.crop_width, self.crop_height]
            if (
                not getattr(self, 'is_layered', False)
                and not getattr(self, 'is_encrypted', False)
            ):
                # Every reference-conditioned encoder depends on the pixels,
                # including replacements that preserve the path and file stats.
                paths = self.control_path if isinstance(self.control_path, list) else [self.control_path]
                signatures = []
                for path in paths:
                    digest = hashlib.sha256()
                    with open(path, 'rb') as stream:
                        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                            digest.update(chunk)
                    signatures.append(digest.hexdigest())
                is_ming = is_ming_comfy or self.text_embedding_space_version.startswith(
                    ('ming_image_design_conditioning_', 'ming_image_design_layer_conditioning_')
                )
                # Preserve Ming's already content-aware cache identity.
                item['ming_reference_contents' if is_ming else 'control_reference_contents'] = signatures
        if self.encode_control_in_text_embeddings and getattr(self, 'control_video_paths', None):
            item["control_videos"] = sorted(self.control_video_paths)
            # v2: reference-video vision blocks are no longer resampled by the
            # processor (do_sample_frames=False); older video-ref embeds are
            # misaligned with their presentation. Only items WITH control
            # videos carry this key, so no other cache is touched.
            item["control_videos_version"] = 2
        # first-frame vision conditioning changes the embedding content -> new cache key
        elif (
            getattr(self, "encode_first_frame_in_text_embeddings", False)
            and self.dataset_config.do_i2v
            and self.is_video
        ):
            item["first_frame_in_te"] = True
        return item

    def _build_text_embedding_path(self: 'FileItemDTO', caption_override=None, text_only=False, dopsd_self_ref=False):
        # we store text embeddings in a folder in same path as image called _text_embedding_cache
        img_dir = os.path.dirname(self.path)
        te_dir = os.path.join(img_dir, '_t_e_cache')
        hash_dict = self.get_text_embedding_info_dict(caption_override=caption_override, text_only=text_only, dopsd_self_ref=dopsd_self_ref)
        filename_no_ext = os.path.splitext(os.path.basename(self.path))[0]
        # get base64 hash of md5 checksum of hash_dict
        hash_input = json.dumps(hash_dict, sort_keys=True).encode('utf-8')
        hash_str = base64.urlsafe_b64encode(hashlib.md5(hash_input).digest()).decode('ascii')
        hash_str = hash_str.replace('=', '')
        return os.path.join(te_dir, f'{filename_no_ext}_{hash_str}.safetensors')

    def get_text_embedding_path(self: 'FileItemDTO', recalculate=False):
        if self._text_embedding_path is not None and not recalculate:
            return self._text_embedding_path
        else:
            # we store text embeddings in a folder in same path as image called _text_embedding_cache
            img_dir = os.path.dirname(self.path)
            te_dir = os.path.join(img_dir, '_t_e_cache')
            hash_dict = self.get_text_embedding_info_dict()
            filename_no_ext = os.path.splitext(os.path.basename(self.path))[0]
            # get base64 hash of md5 checksum of hash_dict
            hash_input = json.dumps(hash_dict, sort_keys=True).encode('utf-8')
            hash_str = base64.urlsafe_b64encode(hashlib.md5(hash_input).digest()).decode('ascii')
            hash_str = hash_str.replace('=', '')
            self._text_embedding_path = os.path.join(te_dir, f'{filename_no_ext}_{hash_str}.safetensors')

        return self._text_embedding_path

    def get_dop_text_embedding_path(self: 'FileItemDTO', recalculate=False):
        if self._dop_text_embedding_path is not None and not recalculate:
            return self._dop_text_embedding_path
        else:
            # make sure the caption is loaded so caption_dop is built
            if self.caption is None:
                self.load_caption()
            # if the trigger word is not in the caption, this hashes to the same
            # path as the normal embedding and the cache file is shared
            self._dop_text_embedding_path = self._build_text_embedding_path(
                caption_override=self.caption_dop
            )

        return self._dop_text_embedding_path

    def get_dropout_caption(self: 'FileItemDTO'):
        # when encoding live, dropped captions still get the trigger word injected
        # downstream (add_if_not_present when not a reg image), so match that here
        if self.trigger_word is not None and not self.is_reg:
            return inject_trigger_into_prompt('', trigger=self.trigger_word, add_if_not_present=True)
        return ''

    def get_dop_dropout_caption(self: 'FileItemDTO'):
        # live encoding replaces the trigger word with the preservation class on the
        # dropped caption (class only), so the cached DOP dropout caption must match
        dropout_caption = self.get_dropout_caption()
        if self.trigger_word is not None:
            return dropout_caption.replace(
                self.trigger_word, self.dataset_config.diff_output_preservation_class
            )
        return dropout_caption

    def get_dop_blank_text_embedding_path(self: 'FileItemDTO', recalculate=False):
        if self._dop_blank_text_embedding_path is not None and not recalculate:
            return self._dop_blank_text_embedding_path
        else:
            # if the DOP dropout caption matches the dropout caption, this hashes to
            # the same path as the blank embedding and the cache file is shared.
            # Caption dropout retains the references, just like live encoding.
            self._dop_blank_text_embedding_path = self._build_text_embedding_path(
                caption_override=self.get_dop_dropout_caption()
            )

        return self._dop_blank_text_embedding_path

    def get_dopsd_text_embedding_path(self: 'FileItemDTO', recalculate=False):
        if self._dopsd_text_embedding_path is not None and not recalculate:
            return self._dopsd_text_embedding_path
        # make sure the caption is loaded so caption_dopsd is built
        if self.caption is None:
            self.load_caption()
        self._dopsd_text_embedding_path = self._build_text_embedding_path(
            caption_override=self.caption_dopsd, dopsd_self_ref=True
        )
        return self._dopsd_text_embedding_path

    def get_dopsd_dropout_caption(self: 'FileItemDTO'):
        # dropout caption with the trigger word swapped for the self-reference token
        dropout_caption = self.get_dropout_caption()
        if self.trigger_word is not None:
            return dropout_caption.replace(
                self.trigger_word, self.get_dopsd_ref_token()
            )
        return f"{self.get_dopsd_ref_token()} {dropout_caption}".strip()

    def get_dopsd_blank_text_embedding_path(self: 'FileItemDTO', recalculate=False):
        if self._dopsd_blank_text_embedding_path is not None and not recalculate:
            return self._dopsd_blank_text_embedding_path
        # Dropout embeds keep the vision reference.
        self._dopsd_blank_text_embedding_path = self._build_text_embedding_path(
            caption_override=self.get_dopsd_dropout_caption(), dopsd_self_ref=True
        )
        return self._dopsd_blank_text_embedding_path

    def get_blank_text_embedding_path(self: 'FileItemDTO', recalculate=False):
        if self._blank_text_embedding_path is not None and not recalculate:
            return self._blank_text_embedding_path
        else:
            # if the dropout caption matches the normal caption (and the item has no
            # control conditioning), this hashes to the same path as the normal
            # embedding and the cache file is shared.
            # Caption dropout retains the references, just like live encoding.
            self._blank_text_embedding_path = self._build_text_embedding_path(
                caption_override=self.get_dropout_caption()
            )

        return self._blank_text_embedding_path

    def cleanup_text_embedding(self):
        if self.prompt_embeds is not None:
            # Release the active mutable batch copy; the optional job LRU owns
            # a separate bounded CPU copy.
            self.prompt_embeds = None
        if self.dop_prompt_embeds is not None:
            self.dop_prompt_embeds = None
        if self.dopsd_prompt_embeds is not None:
            self.dopsd_prompt_embeds = None

    def load_prompt_embedding(self, device=None):
        if not self.is_text_embedding_cached:
            return
        cache = getattr(self, '_cpu_text_embedding_cache', None)
        load_embeds = PromptEmbeds.load if cache is None else lambda path: cache.load(path, PromptEmbeds.load)
        if self.prompt_embeds is None:
            te_path = self.get_text_embedding_path()
            self._caption_was_dropped = False
            if self.dataset_config.caption_dropout_rate > 0:
                # get a random float form 0 to 1
                rand = random.random()
                if rand < self.dataset_config.caption_dropout_rate:
                    # drop the caption by using the cached blank embedding
                    te_path = self.get_blank_text_embedding_path()
                    self._caption_was_dropped = True
            # load it from disk
            self.prompt_embeds = load_embeds(te_path)
            self._loaded_text_embedding_path = te_path
        if self.dataset_config.diff_output_preservation and self.dop_prompt_embeds is None:
            if self._caption_was_dropped:
                # match live encoding, which builds the DOP caption from the
                # dropped caption (trigger word replaced with the class)
                dop_path = self.get_dop_blank_text_embedding_path()
            else:
                dop_path = self.get_dop_text_embedding_path()
            if dop_path == self._loaded_text_embedding_path:
                # no trigger word in caption, same embedding
                self.dop_prompt_embeds = self.prompt_embeds
            else:
                self.dop_prompt_embeds = load_embeds(dop_path)
        if getattr(self, 'dopsd_self_ref', False) and self.dopsd_prompt_embeds is None:
            if self._caption_was_dropped:
                dopsd_path = self.get_dopsd_blank_text_embedding_path()
            else:
                dopsd_path = self.get_dopsd_text_embedding_path()
            self.dopsd_prompt_embeds = load_embeds(dopsd_path)

class TextEmbeddingCachingMixin:
    def __init__(self: 'AiToolkitDataset', **kwargs):
        # if we have super, call it
        if hasattr(super(), '__init__'):
            super().__init__(**kwargs)
        self.is_caching_text_embeddings = self.dataset_config.cache_text_embeddings

    def cache_text_embeddings(self: 'AiToolkitDataset'):
        with accelerator.main_process_first():
            print_acc(f"Caching text_embeddings for {self.dataset_path}")
            print_acc(" - Saving text embeddings to disk")
            
            did_move = False
            pending = []
            pending_paths = set()
            batch_size = TEXT_EMBED_CACHE_BATCH

            def flush_pending():
                nonlocal batch_size
                # Group similarly sized plain-text prompts to reduce padding.
                pending.sort(key=lambda target: len(target[1]))
                start = 0
                while start < len(pending):
                    chunk = pending[start:start + batch_size]
                    captions = [caption for _, caption in chunk]
                    try:
                        embeds = self.sd.encode_prompt(captions if len(chunk) > 1 else captions[0])
                    except torch.OutOfMemoryError:
                        if len(chunk) == 1:
                            raise
                        # Batching must not make a previously viable single-item
                        # cache job require more VRAM. Retry outside this handler
                        # so the failed encoder's traceback can release tensors.
                        batch_size = 1
                        continue
                    if isinstance(embeds, AdvancedPromptEmbeds):
                        parts = AdvancedPromptEmbeds.split_prompt_embeds(embeds, len(chunk))
                    elif len(chunk) == 1:
                        parts = [embeds]
                    else:
                        # Legacy containers have no per-item splitting contract.
                        del embeds
                        batch_size = 1
                        continue
                    for (path, _), part in zip(chunk, parts):
                        part.save(path)
                    del embeds, parts, part
                    start += len(chunk)
                pending.clear()
                pending_paths.clear()

            # use tqdm to show progress
            i = 0
            for file_item in tqdm(self.file_list, desc='Caching text embeddings to disk'):
                file_item.latent_load_device = self.sd.device

                text_embedding_path = file_item.get_text_embedding_path(recalculate=True)
                # (path, caption) pairs to encode for this item
                encode_targets = [(text_embedding_path, file_item.caption)]
                if self.dataset_config.diff_output_preservation:
                    dop_path = file_item.get_dop_text_embedding_path(recalculate=True)
                    if dop_path != text_embedding_path:
                        # trigger word was in the caption, cache the DOP version too
                        encode_targets.append((dop_path, file_item.caption_dop))
                # Only the caption is dropped; reference conditioning is retained.
                if self.dataset_config.caption_dropout_rate > 0:
                    blank_path = file_item.get_blank_text_embedding_path(recalculate=True)
                    if blank_path != text_embedding_path:
                        # cache the dropout caption embedding (blank, or trigger word only)
                        encode_targets.append((blank_path, file_item.get_dropout_caption()))
                    if self.dataset_config.diff_output_preservation:
                        # cache the DOP version of the dropout caption (class only)
                        dop_blank_path = file_item.get_dop_blank_text_embedding_path(recalculate=True)
                        if dop_blank_path not in [t[0] for t in encode_targets] + [text_embedding_path]:
                            encode_targets.append((dop_blank_path, file_item.get_dop_dropout_caption()))
                # A normal caption can be cached while newly enabled dropout or
                # preservation captions still need their own entries.
                encode_targets = [
                    (path, caption) for path, caption in encode_targets
                    if not os.path.exists(path)
                ]
                if encode_targets:
                    # load if not loaded
                    if not did_move:
                        self.sd.set_device_state_preset('cache_text_encoder')
                        did_move = True

                    control_video_paths = getattr(file_item, 'control_video_paths', None) or []
                    if file_item.encode_control_in_text_embeddings and (
                        file_item.control_path is not None or len(control_video_paths) > 0
                    ):
                        ctrl_img_list = []
                        control_path_list = file_item.control_path
                        if control_path_list is None:
                            control_path_list = []
                        elif not isinstance(control_path_list, list):
                            control_path_list = [control_path_list]
                        if getattr(file_item, 'is_layered', False):
                            from toolkit.layered_dataset import load_layered_tensor
                            load_layered_tensor(file_item, composite_only=True)
                            ctrl_img_list = [file_item.control_tensor.unsqueeze(0).to(self.sd.device_torch, dtype=self.sd.torch_dtype)]
                        elif callable(getattr(self.sd, "load_cached_control_images", None)):
                            ctrl_img_list = self.sd.load_cached_control_images(file_item)
                        else:
                            for i in range(len(control_path_list)):
                                try:
                                    img = image_utils.open_static_image(control_path_list[i], mode="RGBA" if file_item.preserve_image_alpha else "RGB")
                                    # convert to 0 to 1 tensor
                                    img = (
                                        TF.to_tensor(img)
                                        .unsqueeze(0)
                                        .to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                                    )
                                    ctrl_img_list.append(img)
                                except Exception as e:
                                    print_acc(f"Error: {e}")
                                    print_acc(f"Error loading control image: {control_path_list[i]}")
                        # control VIDEOS ride into the presentation by path (models
                        # with supports_video_control_images turn them into
                        # timestamped vision blocks); images first, then videos.
                        # The model needs the dataset config to treat the clip
                        # exactly like its latent rows (frame count / trim)
                        ctrl_img_list.extend(control_video_paths)
                        if len(control_video_paths) > 0:
                            self.sd._ref_video_dataset_config = self.dataset_config
                        
                        if len(ctrl_img_list) == 0:
                            ctrl_img = None
                        elif not self.sd.has_multiple_control_images:
                            ctrl_img = ctrl_img_list[0]
                        else:
                            ctrl_img = ctrl_img_list
                        target_size = None
                        if getattr(file_item, 'crop_width', None) and getattr(file_item, 'crop_height', None):
                            target_size = (file_item.crop_width, file_item.crop_height)
                        for path, caption in encode_targets:
                            prompt_embeds: PromptEmbeds = self.sd.encode_prompt(
                                caption, control_images=ctrl_img, target_size=target_size)
                            prompt_embeds.save(path)
                            del prompt_embeds
                    elif (
                        getattr(self.sd, 'encode_first_frame_in_text_embeddings', False)
                        and self.dataset_config.do_i2v
                        and file_item.is_video
                    ):
                        # video item: encode the clip's FIRST FRAME into the text embeddings
                        # as a vision reference, matching sampling (where the ctrl image goes
                        # into the embeds and is held as the clean first frames)
                        file_item.load_and_process_image(self.transform, only_load_latents=True)
                        frames = file_item.tensor  # (T, C, H, W) or (C, H, W), in [-1, 1]
                        first = frames[0] if frames.dim() == 4 else frames
                        ctrl_img = (
                            ((first + 1.0) / 2.0)
                            .clamp(0, 1)
                            .unsqueeze(0)
                            .to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                        )
                        if self.sd.has_multiple_control_images:
                            ctrl_img = [ctrl_img]
                        for path, caption in encode_targets:
                            prompt_embeds: PromptEmbeds = self.sd.encode_prompt(caption, control_images=ctrl_img)
                            prompt_embeds.save(path)
                            del prompt_embeds
                        file_item.tensor = None
                    else:
                        for path, caption in encode_targets:
                            if path not in pending_paths:
                                pending_paths.add(path)
                                pending.append((path, caption))
                        if len(pending) >= 4 * TEXT_EMBED_CACHE_BATCH:
                            flush_pending()
                if getattr(file_item, 'dopsd_self_ref', False):
                    # D-OPSD teacher embeds encode with the item's own media as the reference
                    control_video_paths = getattr(file_item, 'control_video_paths', None) or []
                    if file_item.control_path is not None or len(control_video_paths) > 0:
                        raise ValueError(
                            "D-OPSD self-reference training cannot be combined with "
                            "control images/videos: the item itself must be the only "
                            f"reference. Offending item: {file_item.path}"
                        )
                    dopsd_targets = [(
                        file_item.get_dopsd_text_embedding_path(recalculate=True),
                        file_item.caption_dopsd,
                    )]
                    if self.dataset_config.caption_dropout_rate > 0:
                        dopsd_blank_path = file_item.get_dopsd_blank_text_embedding_path(recalculate=True)
                        if dopsd_blank_path != dopsd_targets[0][0]:
                            dopsd_targets.append((dopsd_blank_path, file_item.get_dopsd_dropout_caption()))
                    dopsd_targets = [t for t in dopsd_targets if not os.path.exists(t[0])]
                    if len(dopsd_targets) > 0:
                        if not did_move:
                            self.sd.set_device_state_preset('cache_text_encoder')
                            did_move = True
                        if file_item.is_video:
                            # own path rides through the video-ref presentation
                            ctrl_img = [file_item.path]
                            self.sd._ref_video_dataset_config = self.dataset_config
                        else:
                            # own bucketed pixels as the reference image
                            file_item.load_and_process_image(self.transform, only_load_latents=True)
                            img = file_item.tensor  # (C, H, W) in [-1, 1]
                            ctrl_img = [
                                ((img + 1.0) / 2.0)
                                .clamp(0, 1)
                                .unsqueeze(0)
                                .to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                            ]
                            # release the cached latent/pixels the load pulled in
                            file_item.cleanup()
                        if not self.sd.has_multiple_control_images:
                            ctrl_img = ctrl_img[0]
                        for path, caption in dopsd_targets:
                            prompt_embeds: PromptEmbeds = self.sd.encode_prompt(caption, control_images=ctrl_img)
                            prompt_embeds.save(path)
                            del prompt_embeds
                i += 1
            flush_pending()
            # Do not advertise a queued cache as usable before all writes succeed.
            for file_item in self.file_list:
                file_item.is_text_embedding_cached = True
            # restore device state
            # if did_move:
            #     self.sd.restore_device_state()


class CLIPCachingMixin:
    def __init__(self: 'AiToolkitDataset', **kwargs):
        # if we have super, call it
        if hasattr(super(), '__init__'):
            super().__init__(**kwargs)
        self.clip_vision_num_unconditional_cache = 20
        self.clip_vision_unconditional_cache = []

    def cache_clip_vision_to_disk(self: 'AiToolkitDataset'):
        if not self.is_caching_clip_vision_to_disk:
            return
        with torch.no_grad():
            print_acc(f"Caching clip vision for {self.dataset_path}")

            print_acc(" - Saving clip to disk")
            # move sd items to cpu except for vae
            self.sd.set_device_state_preset('cache_clip')

            # make sure the adapter has attributes
            if self.sd.adapter is None:
                raise Exception("Error: must have an adapter to cache clip vision to disk")

            clip_image_processor: CLIPImageProcessor = None
            if hasattr(self.sd.adapter, 'clip_image_processor'):
                clip_image_processor = self.sd.adapter.clip_image_processor

            if clip_image_processor is None:
                raise Exception("Error: must have a clip image processor to cache clip vision to disk")

            vision_encoder: CLIPVisionModelWithProjection = None
            if hasattr(self.sd.adapter, 'image_encoder'):
                vision_encoder = self.sd.adapter.image_encoder
            if hasattr(self.sd.adapter, 'vision_encoder'):
                vision_encoder = self.sd.adapter.vision_encoder

            if vision_encoder is None:
                raise Exception("Error: must have a vision encoder to cache clip vision to disk")

            # move vision encoder to device
            vision_encoder.to(self.sd.device)

            is_quad = self.sd.adapter.config.quad_image
            image_encoder_path = self.sd.adapter.config.image_encoder_path

            dtype = self.sd.torch_dtype
            device = self.sd.device_torch
            if hasattr(self.sd.adapter, 'clip_noise_zero') and self.sd.adapter.clip_noise_zero:
                # just to do this, we did :)
                # need more samples as it is random noise
                self.clip_vision_num_unconditional_cache = self.clip_vision_num_unconditional_cache
            else:
                # only need one since it doesnt change
                self.clip_vision_num_unconditional_cache = 1

            # cache unconditionals
            print_acc(f" - Caching {self.clip_vision_num_unconditional_cache} unconditional clip vision to disk")
            clip_vision_cache_path = os.path.join(self.dataset_config.clip_image_path, '_clip_vision_cache')

            unconditional_paths = []

            is_noise_zero = hasattr(self.sd.adapter, 'clip_noise_zero') and self.sd.adapter.clip_noise_zero

            for i in range(self.clip_vision_num_unconditional_cache):
                hash_dict = OrderedDict([
                    ("image_encoder_path", image_encoder_path),
                    ("is_quad", is_quad),
                    ("is_noise_zero", is_noise_zero),
                ])
                # get base64 hash of md5 checksum of hash_dict
                hash_input = json.dumps(hash_dict, sort_keys=True).encode('utf-8')
                hash_str = base64.urlsafe_b64encode(hashlib.md5(hash_input).digest()).decode('ascii')
                hash_str = hash_str.replace('=', '')

                uncond_path = os.path.join(clip_vision_cache_path, f'uncond_{hash_str}_{i}.safetensors')
                if os.path.exists(uncond_path):
                    # skip it
                    unconditional_paths.append(uncond_path)
                    continue

                # generate a random image
                img_shape = (1, 3, self.sd.adapter.input_size, self.sd.adapter.input_size)
                if is_noise_zero:
                    tensors_0_1 = torch.rand(img_shape).to(device, dtype=torch.float32)
                else:
                    tensors_0_1 = torch.zeros(img_shape).to(device, dtype=torch.float32)
                clip_image = clip_image_processor(
                    images=tensors_0_1,
                    return_tensors="pt",
                    do_resize=True,
                    do_rescale=False,
                ).pixel_values

                if is_quad:
                    # split the 4x4 grid and stack on batch
                    ci1, ci2 = clip_image.chunk(2, dim=2)
                    ci1, ci3 = ci1.chunk(2, dim=3)
                    ci2, ci4 = ci2.chunk(2, dim=3)
                    clip_image = torch.cat([ci1, ci2, ci3, ci4], dim=0).detach()

                clip_output = vision_encoder(
                    clip_image.to(device, dtype=dtype),
                    output_hidden_states=True
                )
                # make state_dict ['last_hidden_state', 'image_embeds', 'penultimate_hidden_states']
                state_dict = OrderedDict([
                    ('image_embeds', clip_output.image_embeds.clone().detach().cpu()),
                    ('last_hidden_state', clip_output.hidden_states[-1].clone().detach().cpu()),
                    ('penultimate_hidden_states', clip_output.hidden_states[-2].clone().detach().cpu()),
                ])

                os.makedirs(os.path.dirname(uncond_path), exist_ok=True)
                save_file(state_dict, uncond_path)
                unconditional_paths.append(uncond_path)

            self.clip_vision_unconditional_cache = unconditional_paths

            # use tqdm to show progress
            i = 0
            for file_item in tqdm(self.file_list, desc=f'Caching clip vision to disk'):
                file_item.is_caching_clip_vision_to_disk = True
                file_item.clip_vision_load_device = self.sd.device
                file_item.clip_vision_is_quad = is_quad
                file_item.clip_image_encoder_path = image_encoder_path
                file_item.clip_vision_unconditional_paths = unconditional_paths
                if file_item.has_clip_augmentations:
                    raise Exception("Error: clip vision caching is not supported with clip augmentations")

                embedding_path = file_item.get_clip_vision_embeddings_path(recalculate=True)
                # check if it is saved to disk already
                if not os.path.exists(embedding_path):
                    # load the image first
                    file_item.load_clip_image()
                    # add batch dimension
                    clip_image = file_item.clip_image_tensor.unsqueeze(0).to(device, dtype=dtype)

                    if is_quad:
                        # split the 4x4 grid and stack on batch
                        ci1, ci2 = clip_image.chunk(2, dim=2)
                        ci1, ci3 = ci1.chunk(2, dim=3)
                        ci2, ci4 = ci2.chunk(2, dim=3)
                        clip_image = torch.cat([ci1, ci2, ci3, ci4], dim=0).detach()

                    clip_output = vision_encoder(
                        clip_image.to(device, dtype=dtype),
                        output_hidden_states=True
                    )

                    # make state_dict ['last_hidden_state', 'image_embeds', 'penultimate_hidden_states']
                    state_dict = OrderedDict([
                        ('image_embeds', clip_output.image_embeds.clone().detach().cpu()),
                        ('last_hidden_state', clip_output.hidden_states[-1].clone().detach().cpu()),
                        ('penultimate_hidden_states', clip_output.hidden_states[-2].clone().detach().cpu()),
                    ])
                    # metadata
                    meta = get_meta_for_safetensors(file_item.get_clip_vision_info_dict())
                    os.makedirs(os.path.dirname(embedding_path), exist_ok=True)
                    save_file(state_dict, embedding_path, metadata=meta)

                    del clip_image
                    del clip_output
                    del file_item.clip_image_tensor

                    # flush(garbage_collect=False)
                file_item.is_vision_clip_cached = True
                i += 1
            # flush every 100
            # if i % 100 == 0:
            #     flush()

        # restore device state
        self.sd.restore_device_state()



class ControlCachingMixin:
    def __init__(self: 'AiToolkitDataset', **kwargs):
        if hasattr(super(), '__init__'):
            super().__init__(**kwargs)
            self.control_generator: ControlGenerator = None
    
    def add_control_path_to_file_item(self: 'AiToolkitDataset', file_item: 'FileItemDTO', control_path: str, control_type: ControlTypes):
        if control_type == 'inpaint':
            file_item.inpaint_path = control_path
            file_item.has_inpaint_image = True
        elif control_type == 'mask' or control_type == 'sapiens2_mask':
            file_item.mask_path = control_path
            file_item.has_mask_image = True
        else:
            if file_item.control_path is None:
                file_item.control_path = [control_path]
            elif isinstance(file_item.control_path, str):
                file_item.control_path = [file_item.control_path, control_path]
            elif isinstance(file_item.control_path, list):
                file_item.control_path.append(control_path)
            else:
                raise Exception(f"Error: control_path is not a string or list: {file_item.control_path}")
            file_item.has_control_image = True

    def setup_controls(self: 'AiToolkitDataset'):
        if not self.is_generating_controls:
            return
        with torch.no_grad():
            print_acc(f"Generating controls for {self.dataset_path}")
            device = self.sd.device
            
            self.control_generator = ControlGenerator(
                device=device,
                sd=self.sd,
            )

            # use tqdm to show progress
            for file_item in tqdm(self.file_list, desc=f'Generating Controls'):
                for control_type in self.dataset_config.controls:
                    # generates the control if it is not already there
                    control_path = self.control_generator.get_control_path(file_item.path, control_type)
                    if control_path is not None:
                        self.add_control_path_to_file_item(file_item, control_path, control_type)
                
            # remove models
            self.control_generator.cleanup()
            self.control_generator = None
            
            flush()
