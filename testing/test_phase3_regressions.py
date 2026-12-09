import json
import os
import sqlite3
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from safetensors.torch import save_file

from extensions_built_in.captioner.BaseCaptioner import BaseCaptioner, IDEOGRAM_JSON_SCHEMA
from extensions_built_in.captioner.OllamaCaptioner import OllamaCaptioner
from extensions_built_in.captioner.secure_remote_crypto import (
    decrypt_secure_caption_json,
    encrypt_secure_caption_json,
)
from extensions_built_in.inference_engine.engine import Engine
from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess
from toolkit.checkpoint_transaction import begin_checkpoint, sweep_stale_checkpoint_staging
from toolkit.ideogram_caption import normalize_element
from toolkit.memory_management.manager_modules import clear_device_ring_buffers
from toolkit.memory_management.offload import resolve_layer_offloading_backend
from toolkit.prompt_utils import PromptEmbeds
from toolkit.saving import get_lora_keymap_from_model_keymap, get_slices_from_string
from toolkit.training_resume import capture_training_resume, restore_preservation_schedule
from toolkit.ui_database import UIJobStore


class DenseToyBlockModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)])


class Phase3RegressionTests(unittest.TestCase):
    def test_non_ostris_non_explicit_block_offload_routes_to_legacy_on_cuda(self):
        model = DenseToyBlockModel()
        config = SimpleNamespace(
            arch="flux",
            qtype="bf16",
            layer_offloading=True,
            layer_offloading_backend="block",
            _layer_offloading_backend_explicit=False,
        )
        with mock.patch("torch.cuda.is_available", return_value=True):
            backend = resolve_layer_offloading_backend(
                config,
                model,
                torch.device("cuda"),
                block_paths=["blocks"],
            )
        self.assertEqual(backend, "legacy")

    def test_clear_device_ring_buffers_is_safe_without_active_buffers(self):
        clear_device_ring_buffers()
        clear_device_ring_buffers(torch.device("cpu"))

    def test_sweep_stale_checkpoint_staging_removes_only_tmp_dirs(self):
        with tempfile.TemporaryDirectory() as root:
            staging = Path(begin_checkpoint(root))
            keep_dir = staging.parent / "gen-000000010"
            keep_dir.mkdir()
            self.assertTrue(staging.is_dir())
            removed = sweep_stale_checkpoint_staging(root, warn=None)
            self.assertEqual(removed, 1)
            self.assertFalse(staging.exists())
            self.assertTrue(keep_dir.is_dir())

    def test_clean_up_saves_excludes_authenlora_sidecars_from_step_count_and_cleans_them(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            process = BaseSDTrainProcess.__new__(BaseSDTrainProcess)
            process.name = "job-1"
            process.job = SimpleNamespace(name="MyLoRA")
            process.save_root = root
            process.save_config = SimpleNamespace(max_step_saves_to_keep=2, dtype="float32")
            process.embed_config = None
            process.network_config = None
            process.sd = SimpleNamespace()
            process.accelerator = SimpleNamespace(is_main_process=True)

            created = []
            for idx, step in enumerate((100, 200, 300)):
                stem = f"MyLoRA_{step:09d}"
                primary = root_path / f"{stem}.safetensors"
                mapper = root_path / f"{stem}_authenlora_mapper.safetensors"
                baked = root_path / f"{stem}_authenlora_baked.safetensors"
                private_json = root_path / f"{stem}_authenlora.private.json"
                save_file({"w": torch.ones(1)}, str(primary))
                save_file({"w": torch.ones(1)}, str(mapper))
                save_file({"w": torch.ones(1)}, str(baked))
                private_json.write_text("{}", encoding="utf-8")
                created.append((idx, primary, mapper, baked, private_json))

            ctime_map = {}
            for idx, primary, mapper, baked, private_json in created:
                for p in (primary, mapper, baked, private_json):
                    ctime_map[str(p)] = float(idx)

            with mock.patch("jobs.process.BaseSDTrainProcess.os.path.getctime", side_effect=lambda p: ctime_map.get(str(p), 0.0)), \
                    mock.patch("jobs.process.BaseSDTrainProcess.print_acc"):
                process.clean_up_saves()

            # Step 100 and all its sidecars removed; steps 200 and 300 preserved
            _, p100, m100, b100, j100 = created[0]
            self.assertFalse(p100.exists())
            self.assertFalse(m100.exists())
            self.assertFalse(b100.exists())
            self.assertFalse(j100.exists())
            for _, p_keep, m_keep, b_keep, j_keep in created[1:]:
                self.assertTrue(p_keep.exists())
                self.assertTrue(m_keep.exists())
                self.assertTrue(b_keep.exists())
                self.assertTrue(j_keep.exists())

    def test_approximate_resume_records_and_restores_completed_step_boundary(self):
        process = SimpleNamespace(
            _resume_approximate_reasons=["Multiple workers"],
            _training_data_iterators={"train": None},
            _in_training_step=True,
            _preservation_batch_index=5,
            step_num=100,
            start_step=0,
            train_config=SimpleNamespace(start_step=None),
            accelerator=SimpleNamespace(num_processes=1),
            phase_manager=SimpleNamespace(enabled=False),
        )
        state = capture_training_resume(process)
        self.assertEqual(state["mode"], "approximate")
        self.assertEqual(state["next_step"], 101)

        resumed = SimpleNamespace(
            step_num=100,
            start_step=100,
            _preservation_batch_index=0,
            train_config=SimpleNamespace(start_step=None),
        )
        restore_preservation_schedule(resumed, state)
        self.assertEqual(resumed.step_num, 101)
        self.assertEqual(resumed.start_step, 101)
        self.assertEqual(resumed._preservation_batch_index, 5)

    def test_prompt_embeds_save_and_load_preserves_numeric_order_beyond_ten(self):
        with tempfile.TemporaryDirectory() as root:
            cache_path = os.path.join(root, "embeds.safetensors")
            embeds = [torch.full((1, 2), float(i)) for i in range(12)]
            masks = [torch.full((1, 2), float(i + 100)) for i in range(12)]
            pe = PromptEmbeds(None)
            pe.text_embeds = embeds
            pe.attention_mask = masks
            pe.save(cache_path)

            loaded = PromptEmbeds.load(cache_path)
            self.assertEqual(len(loaded.text_embeds), 12)
            for i in range(12):
                self.assertEqual(float(loaded.text_embeds[i][0, 0].item()), float(i))
            # Verify Windows handle was closed by safe_open context manager (can delete immediately)
            os.remove(cache_path)
            self.assertFalse(os.path.exists(cache_path))

    def test_saving_helpers_parse_slices_safely_and_map_dual_text_encoders(self):
        self.assertEqual(get_slices_from_string("0:4, :, 1:8:2, 3"), (slice(0, 4), slice(None, None), slice(1, 8, 2), 3))
        with self.assertRaises(ValueError):
            get_slices_from_string("__import__('os').system('echo bad')")

        keymap = OrderedDict([
            ("conditioner.embedders.0.transformer.layer.weight", "te0.layer.weight"),
            ("conditioner.embedders.1.transformer.layer.weight", "te1.layer.weight"),
        ])
        lora_map = get_lora_keymap_from_model_keymap(keymap)
        values = list(lora_map.values())
        self.assertTrue(any(v.startswith("lora_te1_") for v in values))
        self.assertTrue(any(v.startswith("lora_te2_") for v in values))
        self.assertFalse(any(v.startswith("lora_te0_") for v in values))

    def test_ui_job_store_does_not_clobber_stopping_with_running(self):
        with tempfile.TemporaryDirectory() as root:
            db_path = os.path.join(root, "aitk.db")
            conn = sqlite3.connect(db_path)
            try:
                conn.execute(
                    "CREATE TABLE Job (id TEXT PRIMARY KEY, attempt_id TEXT, status TEXT, stop INTEGER, info TEXT)"
                )
                conn.execute(
                    "INSERT INTO Job VALUES ('job-1', 'att-1', 'stopping', 1, 'Stopping')"
                )
                conn.commit()
            finally:
                conn.close()

            with mock.patch.dict(
                os.environ,
                {
                    "AITK_DB_PROVIDER": "sqlite",
                    "AITK_SQLITE_PATH": db_path,
                    "AITK_ATTEMPT_ID": "att-1",
                },
            ):
                store = UIJobStore("job-1", db_path)
                try:
                    self.assertTrue(store.should_stop())
                    store.update_status("running", "Training")
                finally:
                    store.close()

            conn = sqlite3.connect(db_path)
            try:
                row = conn.execute("SELECT status, info FROM Job WHERE id = 'job-1'").fetchone()
            finally:
                conn.close()
            self.assertEqual(row, ("stopping", "Stopping"))

    def test_base_captioner_atomic_save_prompt_cleanup_bbox_clamp_and_recaption(self):
        with tempfile.TemporaryDirectory() as root:
            img_path = os.path.join(root, "sample.png")
            Path(img_path).write_bytes(b"img")

            captioner = object.__new__(BaseCaptioner)
            captioner.caption_config = SimpleNamespace(
                output_format="ideogram_json",
                caption_extension="json",
                source_caption_extension="json",
                delete_source_caption=False,
                recaption=True,
                caption_prompt="Caption this.\nExisting: {existing_caption}",
            )
            captioner.is_ui_captioner = False

            # Empty source caption removes {existing_caption} placeholder line
            prompt = captioner.build_caption_prompt(img_path)
            self.assertNotIn("{existing_caption}", prompt)

            # Atomic save writes caption and recaption=True bypasses preserved JSON short-circuit
            valid_ideogram = json.dumps({
                "high_level_description": "A red apple on a table.",
                "style_description": {
                    "aesthetics": "clean studio",
                    "lighting": "softbox",
                    "photo": " crisp macro photograph",
                    "medium": "photograph",
                    "color_palette": ["#AA0000"],
                },
                "compositional_deconstruction": {
                    "background": "wooden table",
                    "elements": [],
                },
            })
            captioner.save_caption_for_file(img_path, valid_ideogram)
            self.assertIsNone(captioner.get_preserved_ideogram_json_caption_for_file(img_path))

            captioner.caption_config.recaption = False
            self.assertIsNotNone(captioner.get_preserved_ideogram_json_caption_for_file(img_path))

            # Bbox clamping and ordering
            self.assertEqual(
                BaseCaptioner._normalize_ideogram_bbox([900, 800, -15, 1050]),
                [0, 800, 900, 1000],
            )
            # [0, 0, 1, 1] integer 1-unit box stays [0, 0, 1, 1], while [0.1, 0.2, 0.8, 0.9] scales to 0..1000
            self.assertEqual(
                BaseCaptioner._normalize_ideogram_bbox([0, 0, 1, 1]),
                [0, 0, 1, 1],
            )
            self.assertEqual(
                BaseCaptioner._normalize_ideogram_bbox([0.1, 0.2, 0.8, 0.9]),
                [100, 200, 800, 900],
            )

    def test_ideogram_strict_schema_and_null_element_normalization(self):
        style_schema = IDEOGRAM_JSON_SCHEMA["properties"]["style_description"]
        self.assertEqual(
            set(style_schema["properties"].keys()),
            set(style_schema["required"]),
        )
        elem_schema = (
            IDEOGRAM_JSON_SCHEMA["properties"]["compositional_deconstruction"]
            ["properties"]["elements"]["items"]
        )
        self.assertEqual(
            set(elem_schema["properties"].keys()),
            set(elem_schema["required"]),
        )
        normalized_obj = normalize_element({
            "type": "obj",
            "bbox": [10, 20, 30, 40],
            "text": None,
            "desc": "a wooden chair",
            "color_palette": ["#112233"],
            "bbox_px": [1, 2, 3, 4],
        })
        self.assertNotIn("text", normalized_obj)
        self.assertNotIn("bbox_px", normalized_obj)

    def test_ollama_captioner_text_budget_and_json_retry(self):
        captioner = object.__new__(OllamaCaptioner)
        captioner.caption_config = SimpleNamespace(
            model_name_or_path="qwen3.5:9b",
            output_format="text",
            max_new_tokens=128,
            system_prompt="",
        )
        self.assertEqual(captioner._caption_num_predict(1), 128)
        captioner.caption_config.output_format = "ideogram_json"
        self.assertEqual(captioner._caption_num_predict(1), 2048)

    def test_secure_caption_crypto_enforces_expected_job_and_item_ids(self):
        envelope = encrypt_secure_caption_json(
            "secret-token",
            "response",
            "job-123",
            "item-abc",
            {"caption": "hello"},
        )
        self.assertEqual(
            decrypt_secure_caption_json(
                "secret-token",
                "response",
                envelope,
                expected_job_id="job-123",
                expected_item_id="item-abc",
            ),
            {"caption": "hello"},
        )
        with self.assertRaisesRegex(ValueError, "jobId mismatch"):
            decrypt_secure_caption_json(
                "secret-token",
                "response",
                envelope,
                expected_job_id="job-other",
                expected_item_id="item-abc",
            )
        with self.assertRaisesRegex(ValueError, "itemId mismatch"):
            decrypt_secure_caption_json(
                "secret-token",
                "response",
                envelope,
                expected_job_id="job-123",
                expected_item_id="item-other",
            )

    def test_inference_engine_resolve_asset_blocks_path_traversal(self):
        with tempfile.TemporaryDirectory() as root:
            assets_dir = Path(root) / "assets"
            assets_dir.mkdir()
            inside = assets_dir / "valid.png"
            inside.write_bytes(b"ok")
            outside = Path(root) / "secret.png"
            outside.write_bytes(b"secret")

            engine = object.__new__(Engine)
            engine.assets_folder = str(assets_dir)
            engine.output_folder = None

            self.assertEqual(Path(engine._resolve_asset("valid.png")), inside.resolve())
            with self.assertRaisesRegex(FileNotFoundError, "within engine assets/outputs"):
                engine._resolve_asset(str(outside))
            with self.assertRaisesRegex(FileNotFoundError, "within engine assets/outputs"):
                engine._resolve_asset("../secret.png")


if __name__ == "__main__":
    unittest.main()
