import base64
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace

import torch
from PIL import Image, ImageDraw, features

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from toolkit.config_modules import DatasetConfig
from toolkit.data_loader import AiToolkitDataset
from toolkit import image_utils


class FakeSD:
    def __init__(self):
        self.adapter = None
        self.device = "cpu"
        self.device_torch = torch.device("cpu")
        self.encode_control_in_text_embeddings = False
        self.is_audio_model = False
        self.is_auraflow = False
        self.is_flux = False
        self.is_v3 = False
        self.is_xl = False
        self.latent_space_version = None
        self.model_config = SimpleNamespace(
            arch="sd1",
            is_pixart_sigma=False,
            latent_space_version=None,
        )
        self.sample_rate = 48000
        self.te_padding_side = "right"
        self.text_embedding_space_version = "sd1"
        self.torch_dtype = torch.float32
        self.unet = SimpleNamespace()
        self.use_raw_control_images = False
        self.vae = SimpleNamespace()

    def get_latent_space_version(self):
        return self.latent_space_version

    def get_text_embedding_space_version(self):
        return self.text_embedding_space_version

    def get_bucket_divisibility(self):
        return 32


def _write_rgb_webp(path, size=(96, 80), color=(32, 64, 128)):
    Image.new("RGB", size, color).save(path, format="WEBP", lossless=True)


def _write_rgba_webp(path, size=(64, 64)):
    image = Image.new("RGBA", size, (20, 40, 60, 255))
    alpha = Image.new("L", size, 255)
    draw = ImageDraw.Draw(alpha)
    draw.rectangle((0, 0, size[0] // 2 - 1, size[1] - 1), fill=0)
    image.putalpha(alpha)
    image.save(path, format="WEBP", lossless=True)


def _b64(value: bytes) -> str:
    return base64.b64encode(value).decode("ascii")


@unittest.skipUnless(features.check("webp"), "Pillow WebP support is required")
class WebPDatasetTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="aitk-webp-")
        self.dataset_dir = os.path.join(self.root, "dataset")
        self.inpaint_dir = os.path.join(self.root, "inpaint")
        os.makedirs(self.dataset_dir)
        os.makedirs(self.inpaint_dir)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def _dataset_config(self, **overrides):
        kwargs = {
            "dataset_path": self.dataset_dir,
            "resolution": 32,
            "buckets": False,
        }
        kwargs.update(overrides)
        return DatasetConfig(**kwargs)

    def test_static_webp_is_discovered_fast_sized_and_loaded_as_rgb_tensor(self):
        _write_rgb_webp(os.path.join(self.dataset_dir, "sample.webp"))

        dataset = AiToolkitDataset(
            self._dataset_config(fast_image_size=True),
            batch_size=1,
            sd=FakeSD(),
        )

        self.assertEqual(len(dataset.file_list), 1)
        self.assertEqual(os.path.basename(dataset.file_list[0].path), "sample.webp")
        self.assertEqual((dataset.file_list[0].width, dataset.file_list[0].height), (96, 80))

        item = dataset._get_single_item(0)
        self.assertEqual(tuple(item.tensor.shape), (3, 32, 32))
        self.assertTrue(torch.isfinite(item.tensor).all())

    def test_fast_metadata_reads_webp_dimensions(self):
        webp_path = os.path.join(self.dataset_dir, "metadata.webp")
        _write_rgb_webp(webp_path, size=(123, 77))

        self.assertEqual(image_utils.get_image_size(webp_path), (123, 77))

    def test_alpha_mask_extracts_webp_alpha_channel(self):
        _write_rgba_webp(os.path.join(self.dataset_dir, "alpha.webp"))
        dataset = AiToolkitDataset(
            self._dataset_config(buckets=True, alpha_mask=True),
            batch_size=1,
            sd=FakeSD(),
        )

        item = dataset._get_single_item(0)

        self.assertIsNotNone(item.mask_tensor)
        self.assertEqual(tuple(item.mask_tensor.shape), (1, 32, 32))
        left_alpha = item.mask_tensor[:, :, :16].mean().item()
        right_alpha = item.mask_tensor[:, :, 16:].mean().item()
        self.assertLess(left_alpha, 0.1)
        self.assertGreater(right_alpha, 0.9)

    def test_inpaint_webp_without_alpha_raises_clear_error(self):
        Image.new("RGB", (64, 64), (10, 20, 30)).save(os.path.join(self.dataset_dir, "plain.png"))
        _write_rgb_webp(os.path.join(self.inpaint_dir, "plain.webp"), size=(64, 64))
        dataset = AiToolkitDataset(
            self._dataset_config(buckets=True, inpaint_path=self.inpaint_dir),
            batch_size=1,
            sd=FakeSD(),
        )

        with self.assertRaisesRegex(RuntimeError, "No compatible replacement") as caught:
            dataset._get_single_item(0)
        self.assertIn("alpha channel", str(caught.exception.__context__))

    def test_obsolete_encrypted_dataset_marker_is_rejected(self):
        encrypted_root = os.path.join(self.root, "encrypted")
        os.makedirs(encrypted_root)
        with open(os.path.join(encrypted_root, ".aitk_encrypted_dataset.json"), "w", encoding="utf-8") as f:
            json.dump({"format": "aitk-encrypted-dataset", "version": 1}, f)
        try:
            with self.assertRaisesRegex(ValueError, "ENCRYPTED_DATASETS_REMOVED"):
                AiToolkitDataset(DatasetConfig(folder_path=encrypted_root), batch_size=1, sd=FakeSD())
        finally:
            shutil.rmtree(encrypted_root)


if __name__ == "__main__":
    unittest.main()
