"""Caption and text-cache regressions using real dataset objects and temporary media."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from PIL import Image

from toolkit.config_modules import DatasetConfig
from toolkit.data_loader import get_dataloader_from_datasets
from toolkit.data_transfer_object.data_loader import FileItemDTO
from toolkit.prompt_utils import PromptEmbeds, inject_trigger_into_prompt
from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess
from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
from toolkit.config_modules import TrainConfig


class DatasetCaptionLoadingTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory(prefix="aitk-caption-regression-")
        self.addCleanup(self.temp_dir.cleanup)
        self.path = Path(self.temp_dir.name) / "sample.png"
        Image.new("RGB", (64, 64)).save(self.path)
        self.caption = "a red flower"
        self.path.with_suffix(".txt").write_text(self.caption, encoding="utf-8")

    def config(self, num_workers=0, **overrides):
        return DatasetConfig(
            folder_path=self.temp_dir.name,
            resolution=64,
            num_workers=num_workers,
            **overrides,
        )

    def item(self, **overrides):
        return FileItemDTO(path=str(self.path), dataset_config=self.config(**overrides))

    def encoder(self):
        # Only model inference is synthetic; dataset construction, caption
        # processing, safetensors persistence, and batch loading are real.
        return SimpleNamespace(
            adapter=None,
            device="cpu",
            device_torch=torch.device("cpu"),
            torch_dtype=torch.float32,
            model_config=SimpleNamespace(arch="krea2", latent_space_version="issue87"),
            text_embedding_space_version="issue87",
            encode_control_in_text_embeddings=False,
            use_raw_control_images=False,
            te_padding_side="right",
            unet=SimpleNamespace(),
            vae=SimpleNamespace(),
            get_bucket_divisibility=lambda: 32,
            get_latent_space_version=lambda: "issue87",
            get_text_embedding_space_version=lambda: "issue87",
            encode_prompt=Mock(side_effect=lambda caption: PromptEmbeds(
                torch.full((1, 2, 4), float(len(caption)))
            )),
            set_device_state_preset=Mock(),
            restore_device_state=Mock(),
        )

    def test_ordinary_caption_loads_with_and_without_embedding_cache(self):
        for cache in (False, True):
            with self.subTest(cache_text_embeddings=cache):
                item = self.item(cache_text_embeddings=cache)
                # This is the exact caption-loading entry point in issue #87.
                path = item.get_text_embedding_path(recalculate=True)
                self.assertEqual(item.caption, self.caption)
                self.assertIsNone(item.caption_dop)
                self.assertEqual(Path(path).parent, self.path.parent / "_t_e_cache")

    def test_preservation_caption_uses_configured_class(self):
        item = self.item(
            trigger_word="flower",
            diff_output_preservation=True,
            diff_output_preservation_class="plant",
        )
        item.load_caption()
        self.assertEqual(item.caption, self.caption)
        self.assertEqual(item.caption_dop, "a red plant")
        self.assertNotEqual(item.get_text_embedding_path(), item.get_dop_text_embedding_path())

    def test_per_dataset_trigger_override_live_cache_dropout_and_regularization(self):
        trainer = BaseSDTrainProcess.__new__(BaseSDTrainProcess)
        trainer.trigger_word = 'globaltoken'
        trainer.train_config = TrainConfig()
        trainer.model_config = SimpleNamespace(refiner_name_or_path=None)
        trainer.embedding = trainer.adapter = None
        trainer.sd = SimpleNamespace(inject_trigger_into_prompt=inject_trigger_into_prompt)
        for own, regularization, expected in [
            (None, False, 'globaltoken'),
            ('localtoken', False, 'localtoken'),
            (None, True, ''),
            ('localtoken', True, 'localtoken'),
            ('   ', False, 'globaltoken'),
        ]:
            with self.subTest(own=own, reg=regularization):
                config = self.config(trigger_word=own, is_reg=regularization, cache_text_embeddings=True)
                if config.trigger_word is None:
                    config.trigger_word = trainer.trigger_word
                item = FileItemDTO(path=str(self.path), dataset_config=config)
                item.load_caption()
                batch = SimpleNamespace(file_items=[item], get_caption_list=lambda item=item: [item.caption],
                                        get_is_reg_list=lambda regularization=regularization: [regularization])
                live = trainer.prepare_training_prompts(batch)[0]
                expected_full = f'{expected} {self.caption}' if expected else self.caption
                self.assertEqual(item.caption, expected_full)
                self.assertEqual(live, expected_full)
                cached_dropout = item.get_dropout_caption()
                batch.get_caption_list = lambda: ['']
                self.assertEqual(trainer.prepare_training_prompts(batch)[0], cached_dropout)
                self.assertEqual(cached_dropout.strip(), expected)
                # Regularization still replaces explicit placeholders with inherited trigger.
                item.raw_caption = '[trigger] object'
                self.assertEqual(item.get_caption(), f'{config.trigger_word} object')

    def test_trigger_mapping_survives_doubled_captions_and_preserves_source_rows(self):
        trainer = BaseSDTrainProcess.__new__(BaseSDTrainProcess)
        trainer.trigger_word = 'globaltoken'
        trainer.train_config = TrainConfig(short_and_long_captions=True)
        trainer.model_config = SimpleNamespace(refiner_name_or_path=None)
        trainer.embedding = trainer.adapter = None
        trainer.sd = SimpleNamespace(inject_trigger_into_prompt=inject_trigger_into_prompt)
        items = [self.item(trigger_word='alpha'), self.item(trigger_word='beta'), self.item(role='source_preservation')]
        batch = SimpleNamespace(file_items=items, get_caption_list=lambda: ['long'] * 3,
                                get_caption_short_list=lambda: ['short'] * 3, get_is_reg_list=lambda: [False]*3)
        self.assertEqual(trainer.prepare_training_prompts(batch),
                         ['alpha long', 'beta long', 'long', 'alpha short', 'beta short', 'short'])

    def test_preservation_replaces_only_each_rows_effective_trigger(self):
        trainer = SDTrainer.__new__(SDTrainer)
        trainer.train_config = TrainConfig(diff_output_preservation_class='class')
        items = [self.item(trigger_word='alpha'), self.item(trigger_word='beta'), self.item()]
        batch = SimpleNamespace(file_items=items)
        prompts = ['alpha beta', 'beta alpha', 'no trigger'] * 2
        expected = ['class beta', 'class alpha', 'no trigger'] * 2
        self.assertEqual(trainer.prepare_preservation_prompts(prompts, batch), expected)
        selected = SimpleNamespace(file_items=[items[1]])
        self.assertEqual(trainer.prepare_preservation_prompts(['beta alpha'], selected), ['class alpha'])

    def test_preservation_accepts_dataset_only_triggers_and_rejects_missing_or_invalid(self):
        trainer = SDTrainer.__new__(SDTrainer)
        trainer.trigger_word = None
        trainer.dataset_configs = [self.config(trigger_word='alpha'), self.config(trigger_word='beta'),
                                   self.config(is_reg=True)]
        trainer.validate_preservation_triggers()
        trainer.dataset_configs.append(self.config())
        with self.assertRaisesRegex(ValueError, 'every training dataset'):
            trainer.validate_preservation_triggers()
        for invalid in (123, ['alpha'], {'word': 'alpha'}):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'string or null'):
                self.config(trigger_word=invalid)

    def test_effective_training_trigger_metadata_omits_unused_global_and_source(self):
        process = BaseSDTrainProcess.__new__(BaseSDTrainProcess)
        process.trigger_word = 'global'
        inherited_reg = self.config(is_reg=True)
        inherited_reg.trigger_word = process.trigger_word
        process.dataset_configs = [
            self.config(trigger_word='alpha'), self.config(trigger_word='beta', is_reg=True),
            inherited_reg, self.config(trigger_word='alpha'), self.config(role='source_preservation', trigger_word='hidden'),
        ]
        self.assertEqual(process.effective_training_trigger_words(), ['alpha', 'beta'])
        inherited = self.config()
        inherited.trigger_word = process.trigger_word
        process.dataset_configs.append(inherited)
        self.assertEqual(process.effective_training_trigger_words(), ['alpha', 'beta', 'global'])
        process.get_training_info = lambda: {'step': 1}
        process.sd = SimpleNamespace(get_base_model_version=lambda: 'test')
        process.model_config = SimpleNamespace(name_or_path='test/model', model_kwargs={}, is_xl=False,
                                               is_flux=False, is_lumina2=False, is_v3=False)
        process.job = SimpleNamespace(name='fixture')
        process.network_config = None
        metadata = {}
        process.add_meta = metadata.update
        process.update_training_metadata()
        self.assertEqual(metadata['ss_tag_frequency'], {
            '1_alpha': {'alpha': 1}, '1_beta': {'beta': 1}, '1_global': {'global': 1},
        })
        process.save_root = self.temp_dir.name
        readme = process._generate_readme('test/fixture')
        self.assertIn('instance_prompt: alpha', readme)
        self.assertIn('`alpha`, `beta`, `global`', readme)
        process.dataset_configs = []
        self.assertEqual(process.effective_training_trigger_words(), ['global'])

    def test_trigger_changes_invalidate_cache_and_same_trigger_reuses_cache(self):
        config = self.config(cache_text_embeddings=True, is_reg=True, trigger_word='alpha',
                             caption_dropout_rate=1.)
        encoder = self.encoder()
        first = next(iter(get_dataloader_from_datasets([config], batch_size=1, sd=encoder)))
        self.assertEqual(first.file_items[0].get_dropout_caption().strip(), 'alpha')
        first_path = first.file_items[0].get_blank_text_embedding_path()
        encoder.encode_prompt.reset_mock()
        same = next(iter(get_dataloader_from_datasets([config], batch_size=1, sd=encoder)))
        encoder.encode_prompt.assert_not_called()
        self.assertEqual(same.file_items[0].get_blank_text_embedding_path(), first_path)
        config = self.config(cache_text_embeddings=True, is_reg=True, trigger_word='betatoken',
                             caption_dropout_rate=1.)
        changed = next(iter(get_dataloader_from_datasets([config], batch_size=1, sd=encoder)))
        self.assertNotEqual(changed.file_items[0].get_blank_text_embedding_path(), first_path)
        self.assertEqual(changed.prompt_embeds.text_embeds[0, 0, 0].item(),
                         float(len(changed.file_items[0].get_dropout_caption())))

    def test_empty_caption_override_has_its_own_cache_key(self):
        item = self.item(cache_text_embeddings=True)
        normal_path = item.get_text_embedding_path()
        self.assertNotEqual(normal_path, item.get_blank_text_embedding_path())
        self.assertEqual(item.get_text_embedding_info_dict(caption_override="")["caption"], "")
        self.assertEqual(
            item._build_text_embedding_path(caption_override=self.caption), normal_path
        )
        self.assertEqual(item.caption, self.caption)

    def test_dataset_caches_reloads_and_reuses_ordinary_embeddings(self):
        config = self.config(cache_text_embeddings=True)
        encoder = self.encoder()
        loader = get_dataloader_from_datasets([config], batch_size=1, sd=encoder)
        batch = next(iter(loader))
        encoder.encode_prompt.assert_called_once_with(self.caption)
        self.assertTrue(torch.equal(
            batch.prompt_embeds.text_embeds, torch.full((1, 2, 4), float(len(self.caption)))
        ))
        self.assertIsNone(batch.dop_prompt_embeds)

        encoder.encode_prompt.reset_mock()
        resumed = get_dataloader_from_datasets([config], batch_size=1, sd=encoder)
        resumed_batch = next(iter(resumed))
        encoder.encode_prompt.assert_not_called()
        self.assertTrue(torch.equal(
            resumed_batch.prompt_embeds.text_embeds, batch.prompt_embeds.text_embeds
        ))

    def test_cached_caption_dropout_loads_blank_embeddings(self):
        encoder = self.encoder()
        config = self.config(cache_text_embeddings=True, caption_dropout_rate=1.0)
        loader = get_dataloader_from_datasets([config], batch_size=1, sd=encoder)
        batch = next(iter(loader))
        self.assertEqual(
            [call.args[0] for call in encoder.encode_prompt.call_args_list],
            [["", self.caption], "", self.caption],
        )
        # The legacy probe must never be saved as either per-caption cache.
        # Dropout still loads the blank entry, while the normal entry keeps its
        # own conditioning after the length-sorted single-item fallback.
        self.assertTrue(torch.equal(batch.prompt_embeds.text_embeds, torch.zeros(1, 2, 4)))
        normal = PromptEmbeds.load(batch.file_items[0].get_text_embedding_path())
        self.assertTrue(torch.equal(normal.text_embeds, torch.full((1, 2, 4), float(len(self.caption)))))

    def test_enabling_dropout_fills_missing_cache_without_reencoding_caption(self):
        encoder = self.encoder()
        config = self.config(cache_text_embeddings=True)
        loader = get_dataloader_from_datasets([config], batch_size=1, sd=encoder)
        next(iter(loader))
        encoder.encode_prompt.reset_mock()

        config.caption_dropout_rate = 1.0
        resumed = get_dataloader_from_datasets([config], batch_size=1, sd=encoder)
        batch = next(iter(resumed))
        encoder.encode_prompt.assert_called_once_with("")
        self.assertTrue(torch.equal(batch.prompt_embeds.text_embeds, torch.zeros(1, 2, 4)))

    def test_prefetch_options_follow_effective_worker_count_on_each_platform(self):
        cases = [
            (True, False, 2, 0),   # Windows forces synchronous loading.
            (False, True, 2, 0),   # macOS forces synchronous loading.
            (False, False, 0, 0),  # Linux can opt into synchronous loading.
            (False, False, 2, 2),  # Linux workers retain configured prefetching.
        ]
        for windows, macos, workers, expected_workers in cases:
            for buckets in (False, True):
                with (
                    self.subTest(windows=windows, macos=macos, workers=workers, buckets=buckets),
                    patch("toolkit.data_loader.is_native_windows", return_value=windows),
                    patch("toolkit.data_loader.is_macos", return_value=macos),
                ):
                    config = self.config(num_workers=workers, prefetch_factor=3, buckets=buckets)
                    loader = get_dataloader_from_datasets([config], batch_size=1, sd=self.encoder())
                    self.assertEqual(loader.num_workers, expected_workers)
                    self.assertEqual(loader.prefetch_factor, 3 if expected_workers else None)
                    if expected_workers == 0:
                        batch = next(iter(loader))
                        self.assertEqual(batch.file_items[0].caption, self.caption)


if __name__ == "__main__":
    unittest.main()
