import os
import copy
from typing import TYPE_CHECKING, Callable, List, Literal, Optional, Union
import cv2
import torch

import av
            
from toolkit import image_utils
from toolkit.basic import get_quick_signature_string
from toolkit.dto import DTO
from toolkit.dataloader_mixins import (
    _latent_from_uint8,
    CaptionProcessingDTOMixin,
    ImageProcessingDTOMixin,
    LatentCachingFileItemDTOMixin,
    ControlFileItemDTOMixin,
    ArgBreakMixin,
    PoiFileItemDTOMixin,
    MaskFileItemDTOMixin,
    AugmentationFileItemDTOMixin,
    UnconditionalFileItemDTOMixin,
    ClipImageFileItemDTOMixin,
    InpaintControlFileItemDTOMixin,
    TextEmbeddingFileItemDTOMixin,
    AudioProcessingDTOMixin,
)
from toolkit.prompt_utils import AdvancedPromptEmbeds, PromptEmbeds, concat_prompt_embeds

if TYPE_CHECKING:
    from toolkit.config_modules import DatasetConfig

printed_messages = []
MAX_IMAGE_DIMENSION = 100_000
VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".webm", ".mkv", ".wmv", ".m4v", ".flv"
}


def snap_fixed_video_frame_count(
    num_frames: int,
    *,
    is_video: bool,
    auto_frame_count: bool,
    frame_count_snapper: Optional[Callable[[int], int]],
) -> int:
    """Apply model geometry before decoding so video, audio, and cache
    metadata all agree on the same fixed clip length.

    Auto-frame datasets are snapped after their source duration is known, and
    mixed-media image items deliberately remain one frame.
    """
    if not is_video or auto_frame_count or frame_count_snapper is None:
        return num_frames
    snapped = frame_count_snapper(num_frames)
    if isinstance(snapped, bool) or not isinstance(snapped, int) or snapped <= 1:
        raise ValueError(
            "A model frame-count snapper must return an integer greater than one "
            f"for video items; got {snapped!r}"
        )
    return snapped


def print_once(msg):
    global printed_messages
    if msg not in printed_messages:
        print(msg)
        printed_messages.append(msg)


def read_plain_image_size(path, fast_image_size):
    if fast_image_size:
        try:
            return image_utils.get_image_size(path)
        except image_utils.UnknownImageFormat:
            print_once("Warning: Some images in the dataset cannot be fast read. This process is faster for png, jpeg")
    with image_utils.open_static_image(path) as image:
        return image.size


def get_plain_image_size(path, signature, cache, key, fast_image_size):
    oriented_signature = f"{signature}:oriented-size-v1"
    row = cache.get(key)
    if (
        isinstance(row, (list, tuple)) and len(row) == 3 and row[2] == oriented_signature
        and FileItemDTO._is_valid_dimension(row[0]) and FileItemDTO._is_valid_dimension(row[1])
    ):
        return row[0], row[1]
    w, h = read_plain_image_size(path, fast_image_size)
    cache[key] = (w, h, oriented_signature)
    return w, h


class FileItemDTO(
    LatentCachingFileItemDTOMixin,
    TextEmbeddingFileItemDTOMixin,
    CaptionProcessingDTOMixin,
    ImageProcessingDTOMixin,
    AudioProcessingDTOMixin,
    ControlFileItemDTOMixin,
    InpaintControlFileItemDTOMixin,
    ClipImageFileItemDTOMixin,
    MaskFileItemDTOMixin,
    AugmentationFileItemDTOMixin,
    UnconditionalFileItemDTOMixin,
    PoiFileItemDTOMixin,
    ArgBreakMixin,
):
    @staticmethod
    def _is_valid_dimension(value) -> bool:
        return isinstance(value, int) and value > 0 and value <= MAX_IMAGE_DIMENSION

    def __init__(self, *args, **kwargs):
        self.path = kwargs.get("path", "")
        self.layered_sample = kwargs.get("layered_sample")
        self.is_layered = self.layered_sample is not None
        self.layered_signature = self.layered_sample.signature() if self.is_layered else None
        self.encrypted_reader = kwargs.get("encrypted_reader", None)
        self.encrypted_item = kwargs.get("encrypted_item", None)
        self.is_encrypted = self.encrypted_reader is not None and self.encrypted_item is not None
        self.dataset_config: "DatasetConfig" = kwargs.get("dataset_config", None)
        self.is_audio_model = kwargs.get("is_audio_model", False)
        self.preserve_image_alpha = bool(getattr(kwargs.get("sd"), "preserve_image_alpha", False))
        dataset_is_video = (
            self.dataset_config.num_frames > 1
            or self.dataset_config.auto_frame_count
        )
        if self.is_layered:
            self.is_video = False
            self.preserve_image_alpha = True
        elif self.is_audio_model:
            self.is_video = False
        elif dataset_is_video and (self.dataset_config.include_images_in_video_dataset or getattr(kwargs.get("sd"), "is_multimodal_llm", False)):
            if self.is_encrypted:
                self.is_video = self.encrypted_item.mediaKind == "video"
            else:
                self.is_video = os.path.splitext(self.path)[1].lower() in VIDEO_EXTENSIONS
        else:
            # Preserve legacy behavior for video datasets unless mixed media
            # was explicitly enabled, including extensionless JSON entries.
            self.is_video = dataset_is_video
        self.sample_rate = kwargs.get("sample_rate", 48000)
        self.temporal_compression = kwargs.get("temporal_compression", 8)
        sd = kwargs.get("sd", None)
        self.frame_count_snapper = (
            sd.get_frame_count_snapper()
            if self.is_video
            and sd is not None
            and hasattr(sd, "get_frame_count_snapper")
            else None
        )
        requested_num_frames = self.dataset_config.num_frames if self.is_video else 1
        self.num_frames = snap_fixed_video_frame_count(
            requested_num_frames,
            is_video=self.is_video,
            auto_frame_count=self.dataset_config.auto_frame_count,
            frame_count_snapper=self.frame_count_snapper,
        )
        if self.is_layered:
            self.num_frames = self.layered_sample.num_frames
        size_database = kwargs.get("size_database", {})
        dataset_root = kwargs.get("dataset_root", None)
        self.encode_control_in_text_embeddings = kwargs.get(
            "encode_control_in_text_embeddings", False
        )
        self.encode_first_frame_in_text_embeddings = kwargs.get(
            "encode_first_frame_in_text_embeddings", False
        )
        # D-OPSD: also cache teacher embeds with the item's own media as reference 1
        self.dopsd_self_ref = kwargs.get("dopsd_self_ref", False)
        self.te_padding_side = kwargs.get("te_padding_side", "right")
        self.latent_space_version = kwargs.get("latent_space_version", "sd1")
        self.text_embedding_space_version = kwargs.get("text_embedding_space_version", "sd1")
        self.text_embedding_uses_target_size = kwargs.get("text_embedding_uses_target_size", False)
        if self.is_encrypted:
            file_key = self.encrypted_item.id
        elif dataset_root is not None:
            # remove dataset root from path
            file_key = self.path.replace(dataset_root, "")
        else:
            file_key = os.path.basename(self.path)

        file_signature = self.layered_signature if self.is_layered else self.encrypted_reader.item_signature(self.encrypted_item) if self.is_encrypted else get_quick_signature_string(self.path)
        if file_signature is None:
            raise Exception("Error: Could not get file signature for {self.path}")
        self.file_signature = file_signature
        # Invalidate sizes recorded before EXIF-aware fast sizing, without
        # changing content/reference cache identities or encrypted signatures.
        if not (self.is_encrypted or self.is_layered or self.is_video or self.is_audio_model):
            file_signature = f"{file_signature}:oriented-size-v1"

        use_db_entry = False
        if file_key in size_database:
            db_entry = size_database[file_key]
            if (
                db_entry is not None
                and len(db_entry) >= 3
                and self._is_valid_dimension(db_entry[0])
                and self._is_valid_dimension(db_entry[1])
                and db_entry[2] == file_signature
            ):
                use_db_entry = True
        plain_image_size = kwargs.get("plain_image_size")
        if plain_image_size is not None:
            if self.is_encrypted or self.is_layered or self.is_video or self.is_audio_model:
                raise ValueError("Precomputed dimensions are only valid for plain still images")
            w, h = plain_image_size
        elif self.is_encrypted:
            if self.is_audio_model:
                w = int(self.encrypted_item.durationMs or 0)
                h = 1
                if w <= 0:
                    waveform, sample_rate = self.encrypted_reader.load_audio_waveform(self.encrypted_item)
                    w = int((waveform.shape[-1] / sample_rate) * 1000)
            elif self.is_video:
                w = int(self.encrypted_item.width or 0)
                h = int(self.encrypted_item.height or 0)
            else:
                w = int(self.encrypted_item.width or 0)
                h = int(self.encrypted_item.height or 0)
                if not self._is_valid_dimension(w) or not self._is_valid_dimension(h):
                    img = self.encrypted_reader.open_image(self.encrypted_item)
                    w, h = img.size
            size_database[file_key] = (w, h, file_signature)
        elif self.is_audio_model:
            # get the length of the audio file in ms
            with av.open(self.path) as c:
                if c.duration is not None:
                    w =  int(c.duration / 1_000)
                else:
                    s = c.streams.audio[0]
                    w = int(float(s.duration * s.time_base) * 1_000)
            h = 1
        elif use_db_entry:
            w, h, _ = size_database[file_key]
        elif self.is_video:
            # Open the video file
            video = cv2.VideoCapture(self.path)

            # Check if video opened successfully
            if not video.isOpened():
                raise Exception(f"Error: Could not open video file {self.path}")

            # Get width and height
            width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
            w, h = width, height

            # Release the video capture object immediately
            video.release()
            size_database[file_key] = (width, height, file_signature)
        else:
            w, h = read_plain_image_size(self.path, self.dataset_config.fast_image_size)
            size_database[file_key] = (w, h, file_signature)
        self.width: int = w
        self.height: int = h
        self.dataloader_transforms = kwargs.get("dataloader_transforms", None)
        super().__init__(*args, **kwargs)
        if self.is_layered:
            self.has_control_image = True
            self.control_path = self.path

        # self.caption_path: str = kwargs.get('caption_path', None)
        self.raw_caption: str = kwargs.get("raw_caption", None)
        # we scale first, then crop
        self.scale_to_width: int = kwargs.get(
            "scale_to_width", int(self.width * self.dataset_config.scale)
        )
        self.scale_to_height: int = kwargs.get(
            "scale_to_height", int(self.height * self.dataset_config.scale)
        )
        # crop values are from scaled size
        self.crop_x: int = kwargs.get("crop_x", 0)
        self.crop_y: int = kwargs.get("crop_y", 0)
        self.crop_width: int = kwargs.get("crop_width", self.scale_to_width)
        self.crop_height: int = kwargs.get("crop_height", self.scale_to_height)
        self.flip_x: bool = kwargs.get("flip_x", False)
        self.flip_y: bool = kwargs.get("flip_x", False)
        self.augments: List[str] = self.dataset_config.augments
        self.loss_multiplier: float = self.dataset_config.loss_multiplier

        self.network_weight: float = self.dataset_config.network_weight
        self.is_reg = self.dataset_config.is_reg
        self.role = getattr(self.dataset_config, 'role', 'training')
        self.prior_reg = self.dataset_config.prior_reg
        self.tensor: Union[torch.Tensor, None] = None
        self.audio_data = None
        self.audio_tensor = None

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for key, value in self.__dict__.items():
            if key == "encrypted_reader":
                setattr(result, key, value)
            else:
                setattr(result, key, copy.deepcopy(value, memo))
        return result

    def cleanup(self):
        self.tensor = None
        self.audio_data = None
        self.audio_tensor = None
        self.cleanup_latent()
        self.cleanup_text_embedding()
        self.cleanup_control()
        self.cleanup_inpaint()
        self.cleanup_clip_image()
        self.cleanup_mask()
        self.cleanup_unconditional()


    @property
    def tensor(self) -> Union[torch.Tensor, None]:
        tensor = self.__dict__.get('_tensor')
        cached = getattr(self, '_cached_tensor_uint8', None)
        if tensor is None and cached is not None:
            tensor = _latent_from_uint8(cached, dtype=torch.float16)
            self._tensor = tensor
        return tensor

    @tensor.setter
    def tensor(self, value):
        self._tensor = value
        self._cached_tensor_uint8 = None

    @tensor.deleter
    def tensor(self):
        self.tensor = None


class DataLoaderBatchDTO:
    def __init__(self, **kwargs):
        try:
            self.file_items: List["FileItemDTO"] = kwargs.get("file_items", None)
            if any(getattr(item, 'is_layered', False) for item in self.file_items):
                if not all(getattr(item, 'is_layered', False) for item in self.file_items):
                    raise ValueError("A batch cannot mix grouped layered-image samples with ordinary images")
                if len({item.num_frames for item in self.file_items}) != 1:
                    raise ValueError("Layered-image batches must contain equal layer counts")
            is_latents_cached = self.file_items[0].is_latent_cached
            self.tensor: Union[torch.Tensor, None] = None
            self.latents: Union[torch.Tensor, None] = None
            self.control_tensor: Union[torch.Tensor, None] = None
            self.control_tensor_list: Union[List[List[torch.Tensor]], None] = None
            self.clip_image_tensor: Union[torch.Tensor, None] = None
            self.mask_tensor: Union[torch.Tensor, None] = None
            self.unaugmented_tensor: Union[torch.Tensor, None] = None
            self.unconditional_tensor: Union[torch.Tensor, None] = None
            self.unconditional_latents: Union[torch.Tensor, None] = None
            self.clip_image_embeds: Union[List[dict], None] = None
            self.clip_image_embeds_unconditional: Union[List[dict], None] = None
            self.sigmas: Union[torch.Tensor, None] = (
                None  # can be added elseware and passed along training code
            )
            self.extra_values: Union[torch.Tensor, None] = (
                torch.tensor([x.extra_values for x in self.file_items])
                if len(self.file_items[0].extra_values) > 0
                else None
            )
            self.audio_data: Union[List, None] = None
            if any(x.audio_data is not None for x in self.file_items):
                # A batch may combine silent and audio-bearing videos. Build a
                # zero-waveform entry for each silent row from the first real
                # soundtrack instead of assuming item zero has audio or
                # passing None into a model audio encoder.
                base_audio_data = next(
                    x.audio_data for x in self.file_items if x.audio_data is not None
                )
                self.audio_data = [
                    x.audio_data
                    if x.audio_data is not None
                    else {
                        "waveform": torch.zeros_like(base_audio_data["waveform"]),
                        "sample_rate": int(base_audio_data["sample_rate"]),
                    }
                    for x in self.file_items
                ]
            self.audio_tensor: Union[torch.Tensor, None] = None
            self.first_frame_latents: Union[torch.Tensor, None] = None
            self._audio_latents: Union[torch.Tensor, None] = None

            # just for holding noise and preds during training
            self.audio_target: Union[torch.Tensor, None] = None
            self.audio_pred: Union[torch.Tensor, None] = None
            # Drawn once for a training step and reused by every secondary
            # prediction so all audio targets refer to the same noisy sample.
            self.audio_noise: Union[torch.Tensor, None] = None
            self.audio_pred_uncond: Union[torch.Tensor, None] = None
            self.audio_pred_prior: Union[torch.Tensor, None] = None
            self.audio_pred_preservation: Union[torch.Tensor, None] = None
            self.audio_pred_slot: Union[
                Literal[
                    "audio_pred_uncond",
                    "audio_pred_prior",
                    "audio_pred_preservation",
                ],
                None,
            ] = None
            self.audio_noisy: Union[torch.Tensor, None] = None
            self.audio_sigma: Union[torch.Tensor, None] = None
            # MiniMax-H3 noise-augments its spatial keyframe condition. Keep
            # that draw stable across primary and secondary model passes.
            self.keyframe_conditioning_noise: Union[torch.Tensor, None] = None
            self.audio_loss_mask: Union[torch.Tensor, None] = None
            self.video_loss_mask: Union[torch.Tensor, None] = None
            self.ltx_strategy = None
            
            # control-video reference paths (encoded + disk-cached lazily by
            # models with supports_video_control_images)
            self.control_video_paths_list: Union[List, None] = None
            if any(getattr(x, 'control_video_paths', None) for x in self.file_items):
                self.control_video_paths_list = [
                    list(getattr(x, 'control_video_paths', None) or [])
                    for x in self.file_items
                ]

            # set by the trainer around the D-OPSD teacher pass
            self.dopsd_teacher_pass: bool = False

            self.num_frames: int = self.file_items[0].num_frames

            if (
                not is_latents_cached
                or self.file_items[0].dataset_config.load_image_when_caching_latents
                or self.file_items[0].dataset_config.cache_tensors_to_disk
            ):
                # only return a tensor if latents are not cached, or if we are explicitly
                # loading the raw image alongside the cached latents
                if all(x.__dict__.get('_tensor') is None and getattr(x, '_cached_tensor_uint8', None) is not None for x in self.file_items):
                    self._tensor_uint8 = torch.stack([x._cached_tensor_uint8 for x in self.file_items])
                else:
                    self.tensor = torch.cat([x.tensor.unsqueeze(0) for x in self.file_items])
            # if we have encoded latents, we concatenate them
            self.latents: Union[torch.Tensor, None] = None
            if is_latents_cached:
                # this get_latent call with trigger loading all cached items from the disk.
                # DTO.stack keeps any extra streams (audio, ...) riding on the batch latents
                self.latents = DTO.stack([x.get_latent() for x in self.file_items])
                if any(
                    [x._cached_first_frame_latent is not None for x in self.file_items]
                ):
                    # find one to use as a base; item 0 may not have one
                    base_first_frame_latent = None
                    for x in self.file_items:
                        if x._cached_first_frame_latent is not None:
                            base_first_frame_latent = x._cached_first_frame_latent
                            break
                    self.first_frame_latents = torch.cat(
                        [
                            x._cached_first_frame_latent.unsqueeze(0)
                            if x._cached_first_frame_latent is not None
                            else torch.zeros_like(base_first_frame_latent).unsqueeze(0)
                            for x in self.file_items
                        ]
                    )
            self.prompt_embeds: Union[PromptEmbeds, None] = None
            # diff output preservation embeds (trigger word replaced with class)
            self.dop_prompt_embeds: Union[PromptEmbeds, None] = None
            # D-OPSD teacher embeds (trigger word replaced with the self-reference token)
            self.dopsd_prompt_embeds: Union[PromptEmbeds, None] = None
            # if self.file_items[0].control_tensor is not None:
            # if any have a control tensor, we concatenate them
            if any([x.control_tensor is not None for x in self.file_items]):
                # find one to use as a base
                base_control_tensor = None
                for x in self.file_items:
                    if x.control_tensor is not None:
                        base_control_tensor = x.control_tensor
                        break
                control_tensors = []
                for x in self.file_items:
                    if x.control_tensor is None:
                        control_tensors.append(torch.zeros_like(base_control_tensor))
                    else:
                        control_tensors.append(x.control_tensor)
                self.control_tensor = torch.cat(
                    [x.unsqueeze(0) for x in control_tensors]
                )

            # handle control tensor list
            if any([x.control_tensor_list is not None for x in self.file_items]):
                self.control_tensor_list = []
                for x in self.file_items:
                    if x.control_tensor_list is not None:
                        self.control_tensor_list.append(x.control_tensor_list)
                    else:
                        raise Exception(
                            f"Could not find control tensors for all file items, missing for {x.path}"
                        )

            self.inpaint_tensor: Union[torch.Tensor, None] = None
            if any([x.inpaint_tensor is not None for x in self.file_items]):
                # find one to use as a base
                base_inpaint_tensor = None
                for x in self.file_items:
                    if x.inpaint_tensor is not None:
                        base_inpaint_tensor = x.inpaint_tensor
                        break
                inpaint_tensors = []
                for x in self.file_items:
                    if x.inpaint_tensor is None:
                        inpaint_tensors.append(torch.zeros_like(base_inpaint_tensor))
                    else:
                        inpaint_tensors.append(x.inpaint_tensor)
                self.inpaint_tensor = torch.cat(
                    [x.unsqueeze(0) for x in inpaint_tensors]
                )

            self.loss_multiplier_list: List[float] = [
                x.loss_multiplier for x in self.file_items
            ]

            if any([x.clip_image_tensor is not None for x in self.file_items]):
                # find one to use as a base
                base_clip_image_tensor = None
                for x in self.file_items:
                    if x.clip_image_tensor is not None:
                        base_clip_image_tensor = x.clip_image_tensor
                        break
                clip_image_tensors = []
                for x in self.file_items:
                    if x.clip_image_tensor is None:
                        clip_image_tensors.append(
                            torch.zeros_like(base_clip_image_tensor)
                        )
                    else:
                        clip_image_tensors.append(x.clip_image_tensor)
                self.clip_image_tensor = torch.cat(
                    [x.unsqueeze(0) for x in clip_image_tensors]
                )

            if any([x.mask_tensor is not None for x in self.file_items]):
                # find one to use as a base
                base_mask_tensor = None
                for x in self.file_items:
                    if x.mask_tensor is not None:
                        base_mask_tensor = x.mask_tensor
                        break
                mask_tensors = []
                for x in self.file_items:
                    if x.mask_tensor is None:
                        mask_tensors.append(torch.zeros_like(base_mask_tensor))
                    else:
                        mask_tensors.append(x.mask_tensor)
                self.mask_tensor = torch.cat([x.unsqueeze(0) for x in mask_tensors])

            # add unaugmented tensors for ones with augments
            if any([x.unaugmented_tensor is not None for x in self.file_items]):
                # find one to use as a base
                base_unaugmented_tensor = None
                for x in self.file_items:
                    if x.unaugmented_tensor is not None:
                        base_unaugmented_tensor = x.unaugmented_tensor
                        break
                unaugmented_tensor = []
                for x in self.file_items:
                    if x.unaugmented_tensor is None:
                        unaugmented_tensor.append(
                            torch.zeros_like(base_unaugmented_tensor)
                        )
                    else:
                        unaugmented_tensor.append(x.unaugmented_tensor)
                self.unaugmented_tensor = torch.cat(
                    [x.unsqueeze(0) for x in unaugmented_tensor]
                )

            # add unconditional tensors
            if any([x.unconditional_tensor is not None for x in self.file_items]):
                # find one to use as a base
                base_unconditional_tensor = None
                for x in self.file_items:
                    if x.unconditional_tensor is not None:
                        base_unconditional_tensor = x.unconditional_tensor
                        break
                unconditional_tensor = []
                for x in self.file_items:
                    if x.unconditional_tensor is None:
                        unconditional_tensor.append(
                            torch.zeros_like(base_unconditional_tensor)
                        )
                    else:
                        unconditional_tensor.append(x.unconditional_tensor)
                self.unconditional_tensor = torch.cat(
                    [x.unsqueeze(0) for x in unconditional_tensor]
                )

            if any([x.clip_image_embeds is not None for x in self.file_items]):
                self.clip_image_embeds = []
                for x in self.file_items:
                    if x.clip_image_embeds is not None:
                        self.clip_image_embeds.append(x.clip_image_embeds)
                    else:
                        raise Exception("clip_image_embeds is None for some file items")

            if any(
                [x.clip_image_embeds_unconditional is not None for x in self.file_items]
            ):
                self.clip_image_embeds_unconditional = []
                for x in self.file_items:
                    if x.clip_image_embeds_unconditional is not None:
                        self.clip_image_embeds_unconditional.append(
                            x.clip_image_embeds_unconditional
                        )
                    else:
                        raise Exception(
                            "clip_image_embeds_unconditional is None for some file items"
                        )

            if any([x.prompt_embeds is not None for x in self.file_items]):
                # find one to use as a base
                base_prompt_embeds = None
                for x in self.file_items:
                    if x.prompt_embeds is not None:
                        base_prompt_embeds = x.prompt_embeds
                        break
                prompt_embeds_list = []
                for x in self.file_items:
                    if x.prompt_embeds is None:
                        y = base_prompt_embeds
                    else:
                        y = x.prompt_embeds
                    if x.text_embedding_space_version == "zimage":
                        # z image needs to be a list if it is not already
                        if not isinstance(y.text_embeds, list):
                            y.text_embeds = [y.text_embeds]
                    prompt_embeds_list.append(y)
                padding_side = self.file_items[0].te_padding_side
                
                self.prompt_embeds = concat_prompt_embeds(prompt_embeds_list, padding_side=padding_side)

            if any([x.dop_prompt_embeds is not None for x in self.file_items]):
                # find one to use as a base
                base_dop_prompt_embeds = None
                for x in self.file_items:
                    if x.dop_prompt_embeds is not None:
                        base_dop_prompt_embeds = x.dop_prompt_embeds
                        break
                dop_prompt_embeds_list = []
                for x in self.file_items:
                    if x.dop_prompt_embeds is None:
                        y = base_dop_prompt_embeds
                    else:
                        y = x.dop_prompt_embeds
                    if x.text_embedding_space_version == "zimage":
                        # z image needs to be a list if it is not already
                        if not isinstance(y.text_embeds, list):
                            y.text_embeds = [y.text_embeds]
                    dop_prompt_embeds_list.append(y)
                padding_side = self.file_items[0].te_padding_side

                self.dop_prompt_embeds = concat_prompt_embeds(dop_prompt_embeds_list, padding_side=padding_side)

            if any([getattr(x, 'dopsd_prompt_embeds', None) is not None for x in self.file_items]):
                # find one to use as a base
                base_dopsd_prompt_embeds = None
                for x in self.file_items:
                    if x.dopsd_prompt_embeds is not None:
                        base_dopsd_prompt_embeds = x.dopsd_prompt_embeds
                        break
                dopsd_prompt_embeds_list = []
                for x in self.file_items:
                    if x.dopsd_prompt_embeds is None:
                        y = base_dopsd_prompt_embeds
                    else:
                        y = x.dopsd_prompt_embeds
                    dopsd_prompt_embeds_list.append(y)
                padding_side = self.file_items[0].te_padding_side

                self.dopsd_prompt_embeds = concat_prompt_embeds(dopsd_prompt_embeds_list, padding_side=padding_side)

            if any([x.audio_tensor is not None for x in self.file_items]):
                # find one to use as a base
                base_audio_tensor = None
                for x in self.file_items:
                    if x.audio_tensor is not None:
                        base_audio_tensor = x.audio_tensor
                        break
                max_audio_samples = max(
                    x.audio_tensor.shape[-1]
                    for x in self.file_items
                    if x.audio_tensor is not None
                )
                audio_tensors = []
                for x in self.file_items:
                    if x.audio_tensor is None:
                        audio_tensors.append(
                            torch.zeros(
                                *base_audio_tensor.shape[:-1],
                                max_audio_samples,
                                dtype=base_audio_tensor.dtype,
                                device=base_audio_tensor.device,
                            )
                        )
                    else:
                        audio_tensor = x.audio_tensor
                        if audio_tensor.shape[-1] < max_audio_samples:
                            audio_tensor = torch.nn.functional.pad(
                                audio_tensor,
                                (0, max_audio_samples - audio_tensor.shape[-1]),
                            )
                        audio_tensors.append(audio_tensor)
                self.audio_tensor = torch.cat([x.unsqueeze(0) for x in audio_tensors])

        except Exception as e:
            print(e)
            raise e

    def select_item(self, index: int, batch_size: Optional[int] = None) -> 'DataLoaderBatchDTO':
        """Select one training row without modifying the source batch or file caches.

        Caption augmentation can repeat the original rows. Some tensors have
        already been repeated by preprocessing, while cached streams and file
        metadata still have the original batch size.
        """
        source_size = len(self.file_items)
        batch_size = source_size if batch_size is None else batch_size
        if source_size == 0 or batch_size % source_size or not 0 <= index < batch_size:
            raise ValueError("Invalid training batch item selection")

        def row_index(size):
            if size == batch_size:
                return index
            if size == source_size:
                return index % source_size
            return None

        def select_tensor(value):
            if value.ndim:
                row = row_index(value.shape[0])
                if row is not None:
                    return value[row:row + 1]
            return value

        def select(value):
            if isinstance(value, DTO):
                return DTO(select_tensor(value.tensor), **{
                    key: select(extra) for key, extra in value.extras.items()
                })
            if isinstance(value, torch.Tensor):
                return select_tensor(value)
            if isinstance(value, dict):
                return {key: select(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return type(value)(select(item) for item in value)
            return value

        def select_rows(value):
            if value is None:
                return None
            row = row_index(len(value))
            if row is None:
                return copy.copy(value)
            # A selected row can contain unbatched waveforms or reference
            # images; do not interpret their channel dimension as a batch.
            return value[row:row + 1]

        def select_prompt(value):
            result = copy.copy(value)
            if isinstance(value, AdvancedPromptEmbeds):
                result.__dict__['_store'] = {
                    key: select_rows(rows) for key, rows in value._store.items()
                }
                result.__dict__['_frozen_dtype_keys'] = list(value._frozen_dtype_keys)
            else:
                per_item_text = (
                    isinstance(value.text_embeds, (list, tuple))
                    and bool(value.text_embeds)
                    and value.text_embeds[0].ndim == 2
                )
                for key, item in value.__dict__.items():
                    if per_item_text and key in ('text_embeds', 'attention_mask') and isinstance(item, (list, tuple)):
                        result.__dict__[key] = select_rows(item)
                    else:
                        result.__dict__[key] = select(item)
            return result

        row_lists = {
            'file_items', 'control_tensor_list', 'control_video_paths_list',
            'clip_image_embeds', 'clip_image_embeds_unconditional', 'audio_data',
            'loss_multiplier_list',
        }
        result = copy.copy(self)
        for name, value in self.__dict__.items():
            if isinstance(value, (PromptEmbeds, AdvancedPromptEmbeds)):
                result.__dict__[name] = select_prompt(value)
            elif name in row_lists:
                result.__dict__[name] = select_rows(value)
            else:
                result.__dict__[name] = select(value)
        return result

    def pin_memory(self):
        """Pin batch-owned payloads without traversing or mutating file caches."""
        if not self.file_items or not all(
            getattr(item.dataset_config, 'pin_memory', False) for item in self.file_items
        ):
            return self

        def pin(value):
            if isinstance(value, DTO):
                return DTO(pin(value.tensor), **{key: pin(v) for key, v in value.extras.items()})
            if isinstance(value, torch.Tensor):
                if value.device.type == 'cpu' and value.layout == torch.strided:
                    return value.pin_memory()
                return value
            if isinstance(value, dict):
                return {key: pin(v) for key, v in value.items()}
            if isinstance(value, list):
                return [pin(v) for v in value]
            if isinstance(value, tuple):
                return tuple(pin(v) for v in value)
            return value

        for name in (
            '_tensor', '_tensor_uint8', 'latents', 'control_tensor', 'control_tensor_list',
            'clip_image_tensor', 'mask_tensor', 'unaugmented_tensor',
            'unconditional_tensor', 'unconditional_latents', 'extra_values',
            'clip_image_embeds', 'clip_image_embeds_unconditional',
            'audio_data', 'audio_tensor', 'first_frame_latents', '_audio_latents',
        ):
            setattr(self, name, pin(getattr(self, name, None)))
        return self

    def get_is_reg_list(self):
        return [x.is_reg for x in self.file_items]

    @property
    def tensor(self) -> Union[torch.Tensor, None]:
        if self._tensor is None and self._tensor_uint8 is not None:
            cached = self._tensor_uint8
            self._tensor = _latent_from_uint8(cached, dtype=torch.float16)
            if cached.is_pinned():
                self._tensor = self._tensor.pin_memory()
            self._tensor_uint8 = None
        return self._tensor

    @tensor.setter
    def tensor(self, value):
        self._tensor = value
        self._tensor_uint8 = None

    @tensor.deleter
    def tensor(self):
        self.tensor = None

    def get_network_weight_list(self):
        return [x.network_weight for x in self.file_items]

    def get_caption_list(
        self, trigger=None, to_replace_list=None, add_if_not_present=True
    ):
        return [x.caption for x in self.file_items]

    def get_caption_short_list(
        self, trigger=None, to_replace_list=None, add_if_not_present=True
    ):
        return [x.caption_short for x in self.file_items]

    def set_secondary_audio_pred(self, pred: torch.Tensor) -> None:
        """Store a secondary-pass prediction without replacing the primary."""
        if self.audio_pred_slot is not None:
            setattr(self, self.audio_pred_slot, pred)

    @property
    def latents(self) -> Union[torch.Tensor, None]:
        return self._latents

    @latents.setter
    def latents(self, value):
        # math on a DTO returns a plain tensor, so trainer code that rescales
        # or re-noises the latents would silently drop the extra streams
        # (audio, ...) riding on them. Re-attach them here so assignments stay
        # plain tensor code everywhere else.
        prev = getattr(self, '_latents', None)
        if isinstance(prev, DTO) and value is not None and not isinstance(value, DTO):
            value = DTO(value, **prev.extras)
        self._latents = value

    @latents.deleter
    def latents(self):
        self._latents = None

    @property
    def audio_latents(self) -> Union[torch.Tensor, None]:
        # New caches carry audio in the DTO; retain the explicit field for
        # legacy in-memory cache entries and live model code.
        if isinstance(self.latents, DTO):
            audio = self.latents.get('audio')
            if audio is not None:
                return audio
        return getattr(self, '_audio_latents', None)

    @audio_latents.setter
    def audio_latents(self, value):
        self._audio_latents = value

    @audio_latents.deleter
    def audio_latents(self):
        self._audio_latents = None

    def cleanup(self):
        del self.latents
        del self.tensor
        del self.control_tensor
        del self.audio_tensor
        del self.audio_data
        del self.audio_target
        del self.audio_pred
        del self.audio_noise
        del self.audio_pred_uncond
        del self.audio_pred_prior
        del self.audio_pred_preservation
        del self.audio_pred_slot
        del self.audio_noisy
        del self.audio_sigma
        del self.keyframe_conditioning_noise
        del self.audio_loss_mask
        del self.video_loss_mask
        del self.ltx_strategy
        del self.first_frame_latents
        for file_item in self.file_items:
            file_item.cleanup()

    @property
    def dataset_config(self) -> "DatasetConfig":
        if len(self.file_items) > 0:
            return self.file_items[0].dataset_config
        else:
            return None
