"""Offline preview coverage with a toy transformer, never production weights."""
import unittest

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
