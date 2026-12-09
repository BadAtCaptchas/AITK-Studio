"""CPU coverage for the separately registered Ideogram 4.6 port."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from toolkit.ideogram_caption import digest_caption_string
from toolkit.model_registry import resolve_model
from safetensors.torch import load_file
from extensions_built_in.inference_engine.validation import validate_generation
from extensions_built_in.diffusion_models.ideogram4.src import checkpoints46 as ckpt
from extensions_built_in.diffusion_models.ideogram4.src.packing46 import predict_velocity
from extensions_built_in.diffusion_models.ideogram4.src.pipeline46 import (
    patchify_reference_latents, prepare_reference_image,
)
from extensions_built_in.diffusion_models.ideogram4.src.transformer import (
    Ideogram4Config, Ideogram4Transformer2DModel,
)


class Ideogram46CheckpointSelectionTests(unittest.TestCase):
    def test_stock_repos_reuse_local_matching_weights_without_hub(self):
        with TemporaryDirectory() as folder, patch(
            "toolkit.models.v2.resolver.MODELS_PATH", folder
        ), patch.object(ckpt, "_hub_cached", side_effect=AssertionError("cache inspected")):
            for entries, select in (
                (ckpt.COMFY_TRANSFORMER_FILES, lambda **kw: ckpt.transformer_source(
                    ckpt.DIFFUSERS_REPO, **kw
                )[0]),
                (ckpt.COMFY_TEXT_ENCODER_FILES, lambda **kw: ckpt.text_encoder_source(
                    ckpt.DIFFUSERS_REPO, **kw
                )),
            ):
                for rel in entries:
                    path = Path(folder) / rel
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
                self.assertEqual(select(convrot8=True), str(Path(folder) / entries[0]))
                self.assertEqual(select(convrot8=False), str(Path(folder) / entries[1]))
                (Path(folder) / entries[1]).unlink()
                self.assertIsNone(select(convrot8=False))
            vae = Path(folder) / ckpt.COMFY_VAE_FILE
            vae.parent.mkdir()
            vae.touch()
            self.assertEqual(ckpt.vae_source(ckpt.DIFFUSERS_REPO), (str(vae), None))

    def test_comfy_repo_uses_complete_hub_cache_or_downloads_requested_precision(self):
        with patch.object(ckpt, "_local_comfy_file", return_value=None), patch.object(
            ckpt, "resolve_comfy_candidates", return_value="fetched"
        ) as fetch, patch.object(ckpt, "_hub_cached", return_value=True) as cached:
            self.assertEqual(ckpt.transformer_source(ckpt.COMFY_REPO), (None, ckpt.DIFFUSERS_REPO))
            self.assertIsNone(ckpt.text_encoder_source(ckpt.COMFY_REPO, convrot8=True))
            self.assertEqual(ckpt.vae_source(ckpt.COMFY_REPO), (None, ckpt.DIFFUSERS_REPO))
            fetch.assert_not_called()
            cached.return_value = False
            self.assertEqual(ckpt.transformer_source(ckpt.COMFY_REPO, convrot8=True), ("fetched", None))
            self.assertEqual(fetch.call_args.args[0], [ckpt.COMFY_TRANSFORMER_FILES[0]])
            self.assertEqual(ckpt.transformer_source(ckpt.COMFY_REPO), ("fetched", None))
            self.assertEqual(fetch.call_args.args[0], [ckpt.COMFY_TRANSFORMER_FILES[1]])

    def test_hub_cache_requires_all_shards_and_a_valid_nonempty_index(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            index = root / "index.json"
            first, second = root / "first.safetensors", root / "second.safetensors"
            first.touch()
            cache = {
                "transformer/weights.safetensors.index.json": str(index),
                "transformer/first.safetensors": str(first),
                "transformer/second.safetensors": str(second),
            }
            with patch("huggingface_hub.try_to_load_from_cache", side_effect=lambda repo, f: cache.get(f)):
                for weights in ({}, {"a": "../first.safetensors"}, {"a": 42}):
                    index.write_text(json.dumps({"weight_map": weights}), encoding="utf-8")
                    self.assertFalse(ckpt._hub_cached("test/repo", "transformer", "weights"))
                index.write_text(json.dumps({"weight_map": {"a": first.name, "b": second.name}}),
                                 encoding="utf-8")
                self.assertFalse(ckpt._hub_cached("test/repo", "transformer", "weights"))
                second.touch()
                self.assertTrue(ckpt._hub_cached("test/repo", "transformer", "weights"))
                index.unlink()
                cache["transformer/weights.safetensors"] = str(first)
                self.assertTrue(ckpt._hub_cached("test/repo", "transformer", "weights"))

    def test_custom_repos_and_explicit_transformer_are_preserved(self):
        with patch.object(ckpt, "_local_comfy_file", side_effect=AssertionError("used shared weights")):
            self.assertEqual(ckpt.transformer_source("me/custom"), (None, "me/custom"))
            self.assertEqual(ckpt.vae_source("me/custom"), (None, "me/custom"))
            self.assertIsNone(ckpt.text_encoder_source("me/custom"))
        with patch.object(ckpt, "resolve_hub_file", return_value="explicit") as resolve:
            path = "me/custom/weights.safetensors"
            self.assertEqual(ckpt.transformer_source(path), ("explicit", None))
            self.assertEqual(resolve.call_args.args, (path,))

    def test_recovery_adapter_disables_automatic_prequantized_transformer(self):
        cls = resolve_model("ideogram4.6")
        probe = SimpleNamespace(model_config=SimpleNamespace(
            quantize=True, qtype=ckpt.CONVROT_QTYPE, accuracy_recovery_adapter="adapter.safetensors",
            model_kwargs={},
        ), print_and_status_update=lambda _: None)
        with patch.object(cls.__bases__[0], "_load_transformer", return_value="base"), patch(
            cls.__module__ + ".transformer_source", return_value=(None, ckpt.DIFFUSERS_REPO)
        ) as source:
            # Call using an actual instance for the zero-argument super() fallback.
            model = cls.__new__(cls)
            model.__dict__.update(vars(probe))
            self.assertEqual(model._load_transformer(ckpt.DIFFUSERS_REPO), "base")
            self.assertFalse(source.call_args.kwargs["convrot8"])
            model.model_config.accuracy_recovery_adapter = None
            self.assertEqual(model._load_transformer(ckpt.DIFFUSERS_REPO), "base")
            self.assertTrue(source.call_args.kwargs["convrot8"])
            source.reset_mock()
            model.model_config.model_kwargs["use_comfy_weights"] = False
            self.assertEqual(model._load_transformer(ckpt.DIFFUSERS_REPO), "base")
            source.assert_not_called()
            self.assertTrue(model._use_checkpoint_reuse(ckpt.COMFY_REPO))


class Ideogram46Tests(unittest.TestCase):
    def test_arches_resolve_to_distinct_model_classes(self):
        old, new = resolve_model("ideogram4"), resolve_model("ideogram4.6")
        self.assertTrue(old.__module__.endswith(".ideogram4_model"))
        self.assertEqual(new.arch, "ideogram4.6")
        self.assertFalse(issubclass(new, old))

    def test_instruction_caption_is_opt_in(self):
        instruction = '{ "instruction_caption": { "instruction": "make it blue" } }'
        self.assertEqual(digest_caption_string(instruction), instruction)
        self.assertEqual(
            digest_caption_string(instruction, allow_instruction=True),
            '{"instruction_caption":{"instruction":"make it blue"}}',
        )

    def test_reference_grid_and_packing(self):
        resized = prepare_reference_image(torch.rand(1, 3, 38, 70), 4096, False)
        self.assertEqual(resized.shape[-2:], (32, 64))
        data = torch.arange(128 * 2 * 4).reshape(1, 128, 2, 4).float()
        packed, grid = patchify_reference_latents(data)
        self.assertEqual(grid, (1, 2))
        self.assertEqual(packed.shape, (2, 512))
        torch.testing.assert_close(packed.flatten().sort().values, data.flatten().sort().values)

    def test_native_api_allows_ordered_references_only_for_new_arch(self):
        paths = ["reference-b.png", "reference-a.png"]
        validate_generation({"model": {"arch": "ideogram4.6"}, "sample": {"ctrl_imgs": paths}})
        with self.assertRaisesRegex(ValueError, "not supported"):
            validate_generation({"model": {"arch": "ideogram4"}, "sample": {"ctrl_imgs": paths}})

    def test_tiny_checkpoint_keeps_reference_projection(self):
        config = Ideogram4Config(emb_dim=128, num_layers=1, num_heads=1,
                                 intermediate_size=128, adanln_dim=64,
                                 in_channels=8, ref_in_channels=16, llm_features_dim=32)
        model = Ideogram4Transformer2DModel(config)
        with TemporaryDirectory() as folder:
            path = str(Path(folder) / "model.safetensors")
            model.save_model(path, dtype=torch.float32, quantized=False)
            state = load_file(path)
            recovered = model.aitk_config_from_state_dict(state)
            self.assertEqual(recovered.ref_in_channels, 16)
            actual = model.load_from_state_dict(state, dtype=torch.float32)
            torch.testing.assert_close(actual.ref_latent_proj.weight, model.ref_latent_proj.weight)

    def test_mixed_batch_with_reference_padding_and_backward(self):
        torch.manual_seed(56)
        config = Ideogram4Config(emb_dim=128, num_layers=1, num_heads=1,
                                 intermediate_size=128, adanln_dim=64,
                                 in_channels=8, ref_in_channels=16, llm_features_dim=32)
        model = Ideogram4Transformer2DModel(config)
        latent = torch.randn(3, 8, 2, 2)
        t = torch.full((3,), 0.5)
        text = torch.randn(3, 4, 32)
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]])
        refs = [None, torch.randn(1, 16), torch.randn(3, 16)]
        grids = [[], [(1, 1)], [(1, 1), (1, 2)]]
        actual = predict_velocity(model, latent, t, text, mask, refs, grids)
        self.assertEqual(actual.shape, latent.shape)
        self.assertTrue(torch.isfinite(actual).all())
        for i in range(3):
            kwargs = {} if refs[i] is None else dict(ref_tokens=refs[i:i+1], ref_grids=grids[i:i+1])
            solo = predict_velocity(model, latent[i:i+1], t[i:i+1], text[i:i+1], mask[i:i+1], **kwargs)
            torch.testing.assert_close(actual[i:i+1], solo, atol=1e-5, rtol=1e-5)
        actual.square().mean().backward()
        grad = model.ref_latent_proj.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)

    def test_mixed_raw_references_keep_their_sample_positions(self):
        cls = resolve_model("ideogram4.6")
        one, two = torch.zeros(3, 32, 32), torch.ones(3, 32, 32)
        batch = SimpleNamespace(
            control_tensor_list=[[one, two]], control_tensor=None,
            file_items=[SimpleNamespace(control_tensor_list=None),
                        SimpleNamespace(control_tensor_list=[one, two])],
        )
        self.assertEqual(cls._batch_control_images(batch, 2), [[], [one, two]])
