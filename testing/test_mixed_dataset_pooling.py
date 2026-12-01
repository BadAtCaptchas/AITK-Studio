import tempfile
import unittest
from pathlib import Path

from PIL import Image

from testing.test_webp_dataset import FakeSD
from toolkit.config_modules import DatasetConfig
from toolkit.data_loader import PooledDataset, get_dataloader_from_datasets, trigger_dataloader_setup_epoch
from toolkit.training_resume import loader_resume_reason


class MixedDatasetPoolingTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def source(self, name, **kwargs):
        folder = self.root / name
        folder.mkdir()
        Image.new("RGB", (96, 80), "blue").save(folder / "sample.png")
        (folder / "sample.txt").write_text(name, encoding="utf-8")
        return DatasetConfig(
            folder_path=str(folder), resolution=64, num_workers=0, caption_dropout_rate=0, **kwargs,
        )

    def test_groups_by_effective_size_without_repartitioning_sources(self):
        configs = [
            self.source("default"),
            self.source("three-a", batch_size=3),
            self.source("two", batch_size=2),
            self.source("three-b", batch_size=3),
            self.source("one", batch_size=1),
            self.source("regularization", batch_size=2, is_reg=True),
        ]
        loader = get_dataloader_from_datasets(configs, batch_size=2, sd=FakeSD(), pool_datasets=True)
        two, three, singleton, regularization = loader.dataset.datasets
        self.assertIsInstance(two, PooledDataset)
        self.assertIsInstance(three, PooledDataset)
        self.assertEqual(two.source_configs, [configs[0], configs[2]])
        self.assertEqual(three.source_configs, [configs[1], configs[3]])
        self.assertIs(singleton.dataset_config, configs[4])
        self.assertIs(regularization.dataset_config, configs[5])
        self.assertIn("pooled buckets", loader_resume_reason(loader))

        expected = {
            (2, frozenset({"default", "two"})),
            (3, frozenset({"three-a", "three-b"})),
            (1, frozenset({"one"})),
            (2, frozenset({"regularization"})),
        }
        for _ in range(2):
            with self.subTest():
                actual = {
                    (len(batch.file_items), frozenset(item.caption for item in batch.file_items))
                    for batch in loader
                }
                self.assertEqual(actual, expected)
            trigger_dataloader_setup_epoch(loader)

    def test_incompatible_bucket_mode_is_still_rejected(self):
        configs = [
            self.source("bucketed", batch_size=2),
            self.source("unbucketed", batch_size=3, buckets=False),
        ]
        with self.assertRaisesRegex(ValueError, "requires buckets on pooled sources"):
            get_dataloader_from_datasets(configs, sd=FakeSD(), pool_datasets=True)
