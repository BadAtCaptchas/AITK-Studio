"""Offline preview coverage with a toy transformer, never production weights."""
import unittest
from unittest.mock import patch

import torch

from toolkit.config_modules import DatasetConfig, ModelConfig, SaveConfig, TrainConfig, validate_configs
from toolkit.model_registry import resolve_model


class OstrisMGITTests(unittest.TestCase):
    def test_rejects_both_modes_of_latent_caching(self):
        model = ModelConfig(arch="ostris_mgit", name_or_path="test")
        train = TrainConfig(train_text_encoder=False, unload_text_encoder=False)
        for key in ("cache_latents", "cache_latents_to_disk"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "needs raw images"):
                validate_configs(train, model, SaveConfig(), [DatasetConfig(**{key: True})])

    def test_joint_training_matches_cached_sampling(self):
        from extensions_built_in.diffusion_models.ostris_mgit.src.transformer import MGITTransformer

        self.assertEqual(resolve_model("ostris_mgit").arch, "ostris_mgit")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(10)
            model = MGITTransformer({
                "language_model.embed_tokens.weight": (32, 8),
                "language_model.layers.0.self_attn.q_norm.weight": (8,),
                "language_model.layers.0.self_attn.q_proj.weight": (8, 8),
                "language_model.layers.0.self_attn.k_proj.weight": (8, 8),
                "language_model.layers.0.mlp.gate_proj.weight": (16, 8),
                "code_in.weight": (8, 6),
                "code_proj.weight": (8, 8),
                "code_head.weight": (6, 8),
                "code_levels": (2,),
            })
            model.model.code_levels.copy_(torch.tensor([2, 3]))
            model = MGITTransformer.from_state(model.state_dict())
            codes = torch.arange(8).view(2, 2, 2, 1) % 6
            known = codes % 2 == 0
            ids = torch.tensor([[1, 2, 0], [3, 4, 5]])
            valid = ids != 0
            with torch.no_grad():
                cached = model.forward_image(codes, known, model.encode_text(ids, valid))
            model.enable_gradient_checkpointing()
            joint = model.forward_joint(codes, known, ids, valid)
            torch.testing.assert_close(joint, cached, atol=2e-5, rtol=2e-5)
            model.code_logits(joint).square().mean().backward()
            grad = model.model.code_head.weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(torch.count_nonzero(grad).item(), 0)

    def test_mask_counts_and_straight_through_loss(self):
        from extensions_built_in.diffusion_models.ostris_mgit.src.codes import halton_mask, straight_through_digits

        fractions = torch.tensor([[0.0], [0.25], [0.75], [1.0]])
        mask = halton_mask(fractions, 4, 4, 2, fractions.device)
        self.assertEqual(mask.sum(dim=1).tolist(), [1, 8, 24, 32])
        logits = torch.linspace(-1, 1, 30).view(5, 6).requires_grad_()
        digits = straight_through_digits(logits, (2, 3))
        self.assertEqual(tuple(digits.shape), (5, 5))
        digits.square().sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(torch.count_nonzero(logits.grad).item(), 0)

    def test_vision_tower_loads_and_encodes_image_tokens_offline(self):
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
        from extensions_built_in.diffusion_models.ostris_mgit.src import vision

        config = Qwen3VLVisionConfig.from_dict({
            "depth": 1, "hidden_size": 64, "intermediate_size": 96, "num_heads": 16,
            "in_channels": 3, "patch_size": 16, "temporal_patch_size": 2,
            "spatial_merge_size": 2, "out_hidden_size": 32,
            "num_position_embeddings": 4, "deepstack_visual_indexes": [],
        })
        weights = {
            vision.VISION_PREFIX + name: value
            for name, value in Qwen3VLVisionModel(config).state_dict().items()
        }
        tower = vision.VisionTower(weights, torch.device("cpu"))
        self.assertEqual(tower.config.depth, 1)
        self.assertEqual(tower.config.num_heads, 16)
        self.assertEqual(tower.config.out_hidden_size, 32)
        with patch.object(vision, "VISION_PX", 32):
            tokens, grid_h, grid_w = tower(torch.zeros(2, 3, 32, 32))
        self.assertEqual((grid_h, grid_w), (1, 1))
        self.assertEqual(tuple(tokens.shape), (2, 1, 32))
        self.assertTrue(torch.isfinite(tokens).all())

    def test_group_order_lock_masks_and_legacy_seed_parity(self):
        from extensions_built_in.diffusion_models.ostris_mgit.src.codes import halton_rank, halton_mask

        def ranks(group_order=None):
            generator = torch.Generator(device="cpu").manual_seed(123)
            extra = {} if group_order is None else {"by_group": group_order}
            return halton_rank(3, 5, 3, 2, generator, **extra)

        # The published preview continues to use the original interleaved order.
        torch.testing.assert_close(ranks(), ranks(False))
        legacy_order = halton_rank(2, 3, 2, 1, torch.Generator().manual_seed(123)).argsort(1)
        self.assertEqual(legacy_order.tolist(), [[9, 11, 0, 2, 7, 4, 6, 5, 10, 1, 3, 8]])
        rank = ranks(True).view(2, 15, 3)
        for group in range(3):
            expected = torch.arange(group * 15, (group + 1) * 15).expand(2, -1)
            torch.testing.assert_close(rank[:, :, group].sort(dim=1).values, expected)
        fractions = torch.tensor([[0.0], [1 / 3], [2 / 3], [1.0]])
        mask = halton_mask(fractions, 3, 5, 3, fractions.device, by_group=True).view(4, 15, 3)
        self.assertEqual(mask.sum(dim=(1, 2)).tolist(), [1, 15, 30, 45])
        self.assertFalse(mask[1, :, :2].any())
        self.assertTrue(mask[1, :, 2].all())
        self.assertFalse(mask[2, :, 0].any())
        self.assertTrue(mask[2, :, 1:].all())

    def test_progressive_mode_is_used_by_training_and_sampler(self):
        from types import SimpleNamespace
        from extensions_built_in.diffusion_models.ostris_mgit.ostris_mgit import OstrisMGITModel

        def assert_progressive(known):
            rows = known.reshape(known.shape[0], -1, 3)
            for group in range(2):
                self.assertTrue((~rows[:, :, group + 1].any(dim=1) | rows[:, :, group].all(dim=1)).all())

        snapshots = []

        def forward_image(grid, known, _cond):
            snapshots.append(known.clone())
            return torch.zeros(1, grid.numel(), 6)

        model = SimpleNamespace(
            model_unwrapped=SimpleNamespace(code_groups=3, forward_image=forward_image,
                                            code_logits=lambda states: states),
            device_torch=torch.device("cpu"), lock_by_group=True,
            sample_temperature=1.0, sample_temperature_end=0.2,
            timestep_shift=1.0, first_timestep_chance=0.0,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5)
            indices = torch.zeros(4, 2, 3, 3, dtype=torch.long)
            mask = OstrisMGITModel._train_code_mask(model, indices)
            assert_progressive(~mask)
        result = OstrisMGITModel._sample_codes(model, {}, None, 2, 3, 8, 1.0,
                                             torch.Generator().manual_seed(7))
        self.assertEqual(tuple(result.shape), (1, 2, 3, 3))
        self.assertEqual(len(snapshots), 8)
        self.assertTrue(snapshots[-1].any())
        for known in snapshots:
            assert_progressive(known)
