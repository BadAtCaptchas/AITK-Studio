"""Offline ConvRot compile/checkpoint compatibility regressions."""
import unittest

import torch

from toolkit.util import convrot_quant


class ConvRotCompileTests(unittest.TestCase):
    def setUp(self):
        convrot_quant._hadamard_cache.clear()
        self.addCleanup(convrot_quant._hadamard_cache.clear)

    def test_cold_hadamard_cache_does_not_recompile_checkpoint(self):
        from torch._dynamo.testing import CompileCounter
        from torch.utils.checkpoint import checkpoint

        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        reference = torch.randn(2, 16, requires_grad=True)
        expected = convrot_quant.rotate(reference, 16)
        expected.square().mean().backward()
        convrot_quant._hadamard_cache.clear()
        counter = CompileCounter()
        compiled = torch.compile(lambda x: convrot_quant.rotate(x, 16), backend=counter, fullgraph=True)
        for _ in range(2):
            value = reference.detach().clone().requires_grad_(True)
            output = checkpoint(compiled, value, use_reentrant=False)
            output.square().mean().backward()
            torch.testing.assert_close(output, expected)
            torch.testing.assert_close(value.grad, reference.grad)
        self.assertEqual(counter.frame_count, 1)

    def test_quantized_linear_checkpoint_forward_and_gradients(self):
        from torch._dynamo.testing import CompileCounter
        from torch.utils.checkpoint import checkpoint
        from toolkit.util.ostris_quant import OstrisLinear
        from toolkit.util.quantize import get_qtype, quantize

        self.addCleanup(torch._dynamo.reset)
        for qtype in ("convrot4", "convrot8"):
            with self.subTest(qtype=qtype):
                layer = torch.nn.Linear(64, 64, dtype=torch.float32)
                quantize(layer, weights=get_qtype(qtype, kernel="torch", max_workspace_mb=1))
                self.assertIsInstance(layer, OstrisLinear)
                reference = torch.randn(2, 64, requires_grad=True)
                expected = layer(reference)
                expected.square().mean().backward()
                convrot_quant._hadamard_cache.clear()
                torch._dynamo.reset()
                counter = CompileCounter()
                compiled = torch.compile(layer, backend=counter, fullgraph=True)
                value = reference.detach().clone().requires_grad_(True)
                output = checkpoint(compiled, value, use_reentrant=False)
                output.square().mean().backward()
                torch.testing.assert_close(output, expected)
                torch.testing.assert_close(value.grad, reference.grad)
                self.assertEqual(counter.frame_count, 1)

    def test_inference_warmed_hadamard_cache_supports_autograd(self):
        with torch.inference_mode():
            matrix = convrot_quant.regular_hadamard(16, "cpu", torch.float32)
        self.assertFalse(matrix.is_inference())
        value = torch.randn(2, 16, requires_grad=True)
        convrot_quant.rotate(value, 16).sum().backward()
        torch.testing.assert_close(value.grad, torch.ones_like(value))
        for size in (0, 1, 8, 15):
            with self.assertRaisesRegex(ValueError, "power of 4"):
                convrot_quant.regular_hadamard(size, "cpu", torch.float32)
