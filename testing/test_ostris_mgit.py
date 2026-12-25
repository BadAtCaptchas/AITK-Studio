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
            sample_overwrite_locked=None, sample_overwrite_ratio=0.01,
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

    def test_repair_config_validation_and_defaults(self):
        from extensions_built_in.diffusion_models.ostris_mgit.ostris_mgit import OstrisMGITModel

        def model(**kw):
            return OstrisMGITModel('cpu', ModelConfig(arch="ostris_mgit", name_or_path="test", model_kwargs=kw))

        default = model()
        self.assertIsNone(default.sample_overwrite_locked)
        self.assertEqual(default.corrupt_known_chance, 0.0)
        self.assertEqual(default.clean_known_loss_weight, 0.0)
        self.assertEqual(default.corrupt_known_loss_weight, 0.0)
        repair = model(sample_overwrite_locked=True, corrupt_known_chance=0.2)
        self.assertEqual(repair.sample_overwrite_locked, "temp")
        self.assertEqual(repair.clean_known_loss_weight, 10.0)
        self.assertEqual(repair.corrupt_known_loss_weight, 1.0)
        self.assertEqual(model(sample_overwrite_locked="argmax").sample_overwrite_locked, "argmax")
        for key, value in (
            ("sample_overwrite_locked", 1), ("sample_overwrite_locked", "invalid"),
            ("sample_overwrite_ratio", -0.1), ("sample_overwrite_ratio", float("nan")),
            ("corrupt_known_chance", 1.1), ("corrupt_known_chance", float("inf")),
            ("clean_known_loss_weight", -1), ("clean_known_loss_weight", float("nan")),
            ("corrupt_known_loss_weight", float("inf")),
        ):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                model(**{key: value})

    def test_locked_repair_respects_probability_ratio_and_mask_schedule(self):
        from types import SimpleNamespace
        from extensions_built_in.diffusion_models.ostris_mgit.ostris_mgit import OstrisMGITModel

        # At the first step every position strongly favors 0. Later steps
        # favor 1, but previous locks cannot change in legacy mode.
        def run(mode, ratio):
            snapshots = []
            def forward_image(grid, known, _cond):
                snapshots.append((grid.clone(), known.clone()))
                logits = torch.full((1, grid.numel(), 2), -100.0)
                logits[..., 0 if len(snapshots) == 1 else 1] = 100.0
                return logits

            model = SimpleNamespace(
                model_unwrapped=SimpleNamespace(code_groups=2, forward_image=forward_image,
                                                code_logits=lambda states: states),
                device_torch=torch.device("cpu"), lock_by_group=False,
                sample_temperature=1.0, sample_temperature_end=0.2,
                sample_overwrite_locked=mode, sample_overwrite_ratio=ratio,
            )
            codes = OstrisMGITModel._sample_codes(model, {}, None, 2, 3, 4, 1.0,
                                                torch.Generator().manual_seed(7))
            self.assertEqual(len(snapshots), 4)
            for (_, before), (_, after) in zip(snapshots, snapshots[1:]):
                self.assertTrue((~before | after).all())
            return codes, snapshots[1][1]

        old, first_lock = run(None, 0.01)
        self.assertTrue(first_lock.any())
        self.assertTrue((old[first_lock] == 0).all())
        for mode in ("argmax", "temp"):
            repaired, _ = run(mode, 0.01)
            self.assertTrue((repaired == 1).all())
            unchanged, lock = run(mode, 0.0)
            self.assertTrue((unchanged[lock] == 0).all())

    def test_known_loss_corrupts_only_known_codes_and_targets_original(self):
        from types import SimpleNamespace, MethodType
        from extensions_built_in.diffusion_models.ostris_mgit.ostris_mgit import OstrisMGITModel

        indices = torch.tensor([[[[0, 1], [2, 0]]], [[[2, 1], [0, 2]]]])
        mask = torch.tensor([[True, False, False, False], [True, True, False, False]])
        for chance, clean_weight, corrupt_weight in [(0., 0., 0.), (0., 2., 0.), (1., 0., 3.)]:
            with self.subTest(chance=chance, clean_weight=clean_weight, corrupt_weight=corrupt_weight):
                logits = torch.linspace(-0.8, 1.2, 24).reshape(2, 4, 3).clone().requires_grad_()
                captured = []
                def forward_joint(codes, known, _ids, _valid, vision=None):
                    captured.append((codes.clone(), known.clone()))
                    return logits
                transformer = SimpleNamespace(forward_joint=forward_joint, code_logits=lambda states: states)
                model = SimpleNamespace(
                    device_torch=torch.device("cpu"),
                    model=SimpleNamespace(device=torch.device("cpu"), to=lambda *_: None),
                    model_unwrapped=transformer,
                    code_tokenizer=SimpleNamespace(encode=lambda _: indices,
                                                   cfg=SimpleNamespace(codebook_size=3, levels=(3,))),
                    _control_rows=lambda _, bs: torch.zeros(bs, dtype=torch.bool),
                    use_as_control_chance=0.0,
                    _stack_ids=lambda _: (None, None), _train_code_mask=lambda _: mask,
                    clean_known_loss_weight=clean_weight, corrupt_known_loss_weight=corrupt_weight,
                    corrupt_known_chance=chance, code_siglip_loss_weight=0., siglip_loss_cutoff=0.2,
                )
                model._masked_ce = MethodType(OstrisMGITModel._masked_ce, model)
                batch = SimpleNamespace(tensor=torch.zeros(2, 3, 4, 4),
                                        prompt_embeds=SimpleNamespace(text_embeds=[torch.ones(1), torch.ones(1)]))
                loss = OstrisMGITModel.get_llm_loss(model, batch)
                actual, known = captured[0]
                torch.testing.assert_close(known, ~mask.view_as(indices))
                if chance:
                    self.assertTrue((actual[known] != indices[known]).all())
                    torch.testing.assert_close(actual[~known], indices[~known])
                else:
                    torch.testing.assert_close(actual, indices)
                ce = torch.nn.functional.cross_entropy(logits.view(-1, 3), indices.flatten(), reduction="none").view_as(mask)
                masked_loss = ((ce * mask).sum(1) / mask.sum(1)).mean()
                known_loss = (ce * ~mask).mean()
                expected = masked_loss + (corrupt_weight if chance else clean_weight) * known_loss
                torch.testing.assert_close(loss, expected)
                expected_grad, = torch.autograd.grad(expected, logits, retain_graph=True)
                loss.backward()
                torch.testing.assert_close(logits.grad, expected_grad)
                self.assertAlmostEqual(model.additional_loss_logs["loss/ce"], masked_loss.item(), places=6)
                if chance:
                    self.assertAlmostEqual(model.additional_loss_logs["ar/corrupt_frac"], (~mask).float().mean().item())

    def test_disabled_repair_preserves_preview_seed_and_rng(self):
        from types import SimpleNamespace
        from extensions_built_in.diffusion_models.ostris_mgit.ostris_mgit import OstrisMGITModel

        def forward(grid, _known, cond):
            return torch.arange(grid.numel() * 6).float().view(1, grid.numel(), 6).sin() + cond["offset"]
        model = SimpleNamespace(
            model_unwrapped=SimpleNamespace(code_groups=2, forward_image=forward, code_logits=lambda states: states),
            device_torch=torch.device("cpu"), lock_by_group=False,
            sample_temperature=1.0, sample_temperature_end=0.2,
            sample_overwrite_locked=None, sample_overwrite_ratio=0.01,
        )
        # Captured from the previous Studio main sampler with identical CPU input.
        for uncond in (None, {"offset": 0.2}):
            gen = torch.Generator().manual_seed(17)
            codes = OstrisMGITModel._sample_codes(model, {"offset": 1.0}, uncond, 2, 3, 6, 2.0, gen)
            self.assertEqual(codes.flatten().tolist(), [2, 2, 1, 2, 2, 4, 2, 4, 4, 3, 3, 4])
            torch.testing.assert_close(torch.rand(4, generator=gen), torch.tensor([
                0.10053849220275879, 0.8881247043609619, 0.40255528688430786, 0.7275711894035339,
            ]), rtol=0, atol=0)

    def test_known_feature_loss_uses_predictions_for_every_code_group(self):
        from types import SimpleNamespace, MethodType
        from extensions_built_in.diffusion_models.ostris_mgit.ostris_mgit import OstrisMGITModel
        from extensions_built_in.diffusion_models.ostris_mgit.src.codes import straight_through_digits

        indices = torch.tensor([[[[0, 1], [0, 1]]]])
        mask = torch.tensor([[True, False, True, False]])
        logits = torch.tensor([[[0.0, 2., 3., 1.], [4., 0., 1., 2.], [1., 4., 0., 3.], [3., 2., 1., 0.]]], requires_grad=True)
        observed = []
        def decode_weights(weights, h, w):
            self.assertEqual((h, w), (1, 2))
            self.assertEqual(tuple(weights.shape), (1, 2, 8))
            observed.append(weights.detach().clone())
            return weights

        model = SimpleNamespace(
            device_torch=torch.device("cpu"),
            model=SimpleNamespace(device=torch.device("cpu"), to=lambda *_: None),
            model_unwrapped=SimpleNamespace(forward_joint=lambda *_a, **_kw: logits,
                                            code_logits=lambda states: states),
            code_tokenizer=SimpleNamespace(encode=lambda _: indices, decode_weights=decode_weights,
                                          cfg=SimpleNamespace(codebook_size=4, levels=(2, 2))),
            _control_rows=lambda _, bs: torch.zeros(bs, dtype=torch.bool),
            use_as_control_chance=0., _stack_ids=lambda _: (None, None), _train_code_mask=lambda _: mask,
            clean_known_loss_weight=1., corrupt_known_loss_weight=1., corrupt_known_chance=1.,
            code_siglip_loss_weight=1., siglip_loss_cutoff=0.2,
            siglip_loss=lambda decoded, _: (decoded * torch.arange(8, dtype=decoded.dtype)).mean(),
        )
        model._masked_ce = MethodType(OstrisMGITModel._masked_ce, model)
        batch = SimpleNamespace(tensor=torch.zeros(1, 3, 4, 4),
                               prompt_embeds=SimpleNamespace(text_embeds=[torch.ones(1)]))
        loss = OstrisMGITModel.get_llm_loss(model, batch)
        expected_weights = straight_through_digits(logits.reshape(-1, 4), (2, 2)).reshape(1, 2, 8)
        torch.testing.assert_close(observed[0], expected_weights.detach())
        self.assertIn("loss/code_siglip_mse", model.additional_loss_logs)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue((logits.grad.abs().sum(-1) > 0).all())
