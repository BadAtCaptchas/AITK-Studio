import json
import pickle
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import torch

from testing.test_webp_dataset import FakeSD
from toolkit.config_modules import DatasetConfig
from toolkit.data_loader import AiToolkitDataset, get_dataloader_from_datasets
from toolkit.lazy_file_list import LazyImageFileList
from toolkit.size_database import SizeDatabase
from toolkit.training_resume import ResumableDataIterator


class LazyImageLoaderTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for name, size in (("a", (145, 87)), ("b", (67, 111)), ("c", (145, 87))):
            image = Image.new("RGB", size, "blue")
            image.putpixel((0, 0), (255, 0, 0))
            image.save(self.root / f"{name}.png")
            (self.root / f"{name}.txt").write_text("caption " + name)
        self.path = self.root / ".aitk_size.json"

    def config(self, **kw):
        return DatasetConfig(dataset_path=str(self.root), resolution=64, buckets=True, num_workers=0, **kw)

    def make(self, lazy=True, **kw):
        random.seed(902)
        return AiToolkitDataset(self.config(**kw), batch_size=2, sd=FakeSD(), allow_lazy=lazy)

    def test_bucket_geometry_order_and_tensors_match(self):
        options = dict(flip_x=True, flip_y=True, num_repeats=2, random_crop=True)
        fast, eager = self.make(**options), self.make(False, **options)
        self.assertIsInstance(fast.file_list, LazyImageFileList)
        self.assertEqual(fast.batch_indices, eager.batch_indices)
        self.assertEqual(list(fast.file_list.iter_paths()), [item.path for item in eager.file_list])
        self.assertEqual(len(fast.file_list), 24)
        seen = set()
        for index in range(len(fast.file_list)):
            lazy_result = fast._get_single_item(index)
            eager_result = eager._get_single_item(index)
            seen.add((lazy_result.flip_x, lazy_result.flip_y))
            self.assertEqual(lazy_result.caption, eager_result.caption)
            self.assertEqual(fast.file_list.geometry(index), {
                k: getattr(eager_result, k) for k in fast.file_list.geometry(index)
            })
            self.assertTrue(torch.equal(lazy_result.tensor, eager_result.tensor))
        self.assertEqual(len(seen), 4)

    def test_warm_cache_does_not_rewrite_and_is_pickleable(self):
        self.make()
        with patch("toolkit.size_database.os.replace", side_effect=AssertionError("unexpected write")):
            fast = self.make()
        files = pickle.loads(pickle.dumps(fast.file_list))
        self.assertEqual(files.geometry(0), fast.file_list.geometry(0))
        self.assertEqual(files[0].path, fast.file_list[0].path)

    def test_changed_image_invalidates_cache(self):
        self.make()
        Image.new("RGB", (101, 81)).save(self.root / "a.png")
        fast = self.make()
        item = next(item for item in fast.file_list if Path(item.path).name == "a.png")
        self.assertEqual((item.width, item.height), (101, 81))

    def test_resume_restores_packed_crop_and_keeps_identity(self):
        def loader():
            return get_dataloader_from_datasets([self.config(random_crop=True)], batch_size=2, sd=FakeSD())
        first = loader()
        files = first.dataset.datasets[0].file_list
        original = files.geometry(0)["crop_x"]
        saved = ResumableDataIterator(first).state_dict()
        saved["datasets"][0]["crops"][0]["crop_x"] = original + 1
        second = loader()
        ResumableDataIterator(second, saved)
        self.assertEqual(second.dataset.datasets[0].file_list[0].crop_x, original + 1)

    def test_legacy_marker_is_fail_closed_before_scan(self):
        (self.root / ".aitk_encrypted_dataset.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "ENCRYPTED_DATASET_MIGRATION_REQUIRED"):
            self.make()
        self.assertFalse(self.path.exists())

    def test_size_cache_failed_publish_leaves_previous_file(self):
        original = {"__version__": "0.1.2"}
        self.path.write_text(json.dumps(original))
        cache = SizeDatabase.load(str(self.path))
        cache["other.png"] = (1, 2, "signature")
        with patch("toolkit.size_database.os.replace", side_effect=OSError("simulated error")):
            with self.assertRaises(OSError):
                cache.save(str(self.path))
        self.assertEqual(json.loads(self.path.read_text()), original)
        self.assertEqual(list(self.root.glob(".aitk_size.*.tmp")), [])
