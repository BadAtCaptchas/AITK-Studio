"""Weight-free CPU coverage for SenseNova and Studio's checkpoint contracts."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file, load_file

from toolkit.model_registry import BY_ARCH, CONTRACT, resolve_model
from toolkit.models.registry import ARCH_REGISTRY
from toolkit.models.v2._mixin import OstrisModelMixin
from extensions_built_in.diffusion_models.sensenova.src import checkpoints as ck
from extensions_built_in.diffusion_models.sensenova.src.model import (
    SenseNovaParams, SenseNovaTransformer, SenseNovaPrefixEncoder, SenseNovaPrefix,
)


class SenseNovaTests(unittest.TestCase):
    def test_registry_and_defaults(self):
        self.assertEqual(resolve_model('sensenova_u16').arch, 'sensenova_u16')
        choice = next(row for row in CONTRACT['choices'] if row['name'] == 'sensenova_u16')
        self.assertIn('train.unload_text_encoder', choice['disableSections'])
        self.assertIn('datasets.multi_control_paths', choice['additionalSections'])
        self.assertEqual(ARCH_REGISTRY['sensenova_u16']['sample']['guidance_scale'], 4)

    def test_resolver_delegates_precision_and_local_file_wins(self):
        with tempfile.NamedTemporaryFile(suffix='.safetensors') as f:
            with patch.object(ck, 'resolve_comfy_candidates') as resolve:
                self.assertEqual(ck.resolve_checkpoint(f.name), f.name)
                resolve.assert_not_called()
        with patch.object(ck, 'resolve_comfy_candidates', return_value='chosen') as resolve:
            self.assertEqual(ck.resolve_checkpoint(ck.COMFY_REPO, qtype='convrot8'), 'chosen')
            self.assertEqual(resolve.call_args.kwargs['qtype'], 'convrot8')
        with self.assertRaises(ValueError):
            ck.resolve_checkpoint('unrecognized/repository')

    def test_vendor_round_trip_and_split_flags(self):
        p = SenseNovaParams(hidden_size=16, intermediate_size=32, num_layers=1,
                            num_heads=2, num_kv_heads=1, head_dim=8, vision_dim=8,
                            vocab_size=32)
        gen, pre = SenseNovaTransformer(p), SenseNovaPrefixEncoder(p)
        sd = {}
        for model, to_vendor, from_vendor in ((gen, ck.generation_key_to_vendor, ck.generation_key),
                                             (pre, ck.prefix_key_to_vendor, ck.prefix_key)):
            for key, value in model.aitk_export_state_dict(quantized=False).items():
                self.assertEqual(from_vendor(to_vendor(key)), key)
                self.assertNotIn(to_vendor(key), sd)
                sd[to_vendor(key)] = value
        marker = 'language_model.model.layers.0.mlp.down_proj.comfy_quant'
        sd[marker] = torch.tensor(list(json.dumps({'full_precision_matrix_mult': True}).encode()), dtype=torch.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'model.safetensors')
            save_file(sd, path)
            g, pr, flags = ck.read_split(path, 'cpu', 'cpu')
        self.assertEqual(set(g), set(gen.state_dict()))
        self.assertEqual(set(pr), set(pre.state_dict()) | {marker})
        self.assertEqual(flags, ['language_model.model.layers.0.mlp.down_proj'])
        for key, val in gen.state_dict().items():
            torch.testing.assert_close(g[key], val)

    def test_tiny_forward_backward_and_padded_prefix(self):
        p = SenseNovaParams(hidden_size=16, intermediate_size=32, num_layers=1,
                            num_heads=2, num_kv_heads=1, head_dim=8, vision_dim=8, vocab_size=32)
        model = SenseNovaTransformer(p)
        model.enable_gradient_checkpointing()
        prefix = SenseNovaPrefix([torch.randn(2, 1, 3, 8)], [torch.randn(2, 1, 3, 8)],
                                 torch.tensor([3, 2]), [3, 2])
        mask = prefix.key_mask(1)
        self.assertEqual(mask[1, 0, 0].tolist(), [True, True, False, True])
        x = torch.randn(2, 3, 32, 32)
        out = model(x, torch.tensor([0.5, 0.7]), prefix)
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(torch.isfinite(out).all())
        out.square().mean().backward()
        self.assertIsNotNone(model.layers[0].self_attn.q_proj.weight.grad)
        with self.assertRaises(ValueError):
            model(torch.randn(2, 3, 31, 32), torch.tensor([0.5]), prefix)

    def test_export_retains_studio_compiled_collision_guard(self):
        class Tiny(torch.nn.Module, OstrisModelMixin):
            def state_dict(self):
                return {'layer.weight': torch.ones(1), 'layer._orig_mod.weight': torch.zeros(1)}
        with self.assertRaisesRegex(ValueError, 'collision'):
            Tiny().aitk_export_state_dict(quantized=False)

    def test_save_and_export_equivalence(self):
        class Tiny(torch.nn.Module, OstrisModelMixin):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(2))
        model = Tiny()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'saved.safetensors')
            model.save_model(path, dtype=torch.float16, quantized=False)
            saved = load_file(path)
        exported = model.aitk_export_state_dict(dtype=torch.float16, quantized=False)
        self.assertEqual(saved['weight'].dtype, torch.float16)
        torch.testing.assert_close(saved['weight'], exported['weight'])


if __name__ == '__main__':
    unittest.main()
