"""CPU coverage for the separately registered Ideogram 4.6 port."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace

import torch
from toolkit.ideogram_caption import digest_caption_string
from toolkit.model_registry import resolve_model
from safetensors.torch import load_file
from extensions_built_in.inference_engine.validation import validate_generation
from extensions_built_in.diffusion_models.ideogram4.src.packing46 import predict_velocity
from extensions_built_in.diffusion_models.ideogram4.src.pipeline46 import (
    patchify_reference_latents, prepare_reference_image,
)
from extensions_built_in.diffusion_models.ideogram4.src.transformer import (
    Ideogram4Config, Ideogram4Transformer2DModel,
)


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
