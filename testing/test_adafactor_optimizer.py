import copy
import unittest
from unittest import mock

import torch

from toolkit.optimizer import get_optimizer
from toolkit.optimizers.adafactor import Adafactor
from toolkit.optimizers.optimizer_utils import copy_stochastic


class AdafactorOptimizerTest(unittest.TestCase):
    def _build_optimizer_with_param(self):
        param = torch.nn.Parameter(torch.ones(2, 2))
        optimizer = Adafactor(
            [param],
            lr=1e-3,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
        )
        return optimizer, param

    def _step_once(self, optimizer, param):
        param.grad = torch.ones_like(param)
        optimizer.step()

    def test_load_state_dict_backfills_missing_beta1(self):
        optimizer, param = self._build_optimizer_with_param()
        state_dict = optimizer.state_dict()
        for group in state_dict["param_groups"]:
            group.pop("beta1", None)

        resumed_optimizer, resumed_param = self._build_optimizer_with_param()

        resumed_optimizer.load_state_dict(state_dict)
        self._step_once(resumed_optimizer, resumed_param)

        self.assertIn("beta1", resumed_optimizer.param_groups[0])
        self.assertIsNone(resumed_optimizer.param_groups[0]["beta1"])

    def test_step_reinitializes_missing_factored_state(self):
        optimizer, param = self._build_optimizer_with_param()
        self._step_once(optimizer, param)
        state_dict = optimizer.state_dict()
        for state in state_dict["state"].values():
            state.pop("exp_avg_sq_row", None)

        resumed_optimizer, resumed_param = self._build_optimizer_with_param()
        resumed_optimizer.load_state_dict(state_dict)
        self._step_once(resumed_optimizer, resumed_param)

        resumed_state = resumed_optimizer.state[resumed_param]
        self.assertIn("exp_avg_sq_row", resumed_state)
        self.assertEqual(tuple(resumed_state["exp_avg_sq_row"].shape), (2,))


    def _new_optimizer(self, start, chunk_size, **options):
        parameter = torch.nn.Parameter(start.clone())
        defaults = dict(scale_parameter=True, relative_step=False, clip_threshold=0.4,
                        weight_decay=0.03, stochastic_rounding=False)
        optimizer = get_optimizer(
            [parameter], "adafactor", learning_rate=0.03,
            optimizer_params={**defaults, **options, "chunk_size": chunk_size},
        )
        return optimizer, parameter

    def _update(self, optimizer, parameter, gradient):
        parameter.grad = gradient.clone().to(parameter)
        optimizer.step()

    def _compare(self, first, second, **weight_tolerance):
        opt_a, p_a = first
        opt_b, p_b = second
        torch.testing.assert_close(p_a, p_b, **weight_tolerance)
        state_a, state_b = opt_a.state[p_a], opt_b.state[p_b]
        self.assertEqual(state_a.keys(), state_b.keys())
        self.assertEqual(state_a["step"], state_b["step"])
        for key in state_a.keys() - {"step"}:
            torch.testing.assert_close(state_a[key], state_b[key], rtol=3e-5, atol=5e-7)

    def test_cpu_parity_with_uneven_tiles_and_global_clipping(self):
        rng = torch.Generator().manual_seed(73)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                start = torch.randn((13, 11), generator=rng).to(dtype)
                dense = self._new_optimizer(start, 0)
                tiled = self._new_optimizer(start, 46)
                with mock.patch.object(tiled[0], "_step_chunked", wraps=tiled[0]._step_chunked) as tiled_step:
                    for step in range(4):
                        gradient = torch.randn(start.shape, generator=rng)
                        gradient[:4] *= 70 + step
                        gradient[8:] *= 0.02
                        self._update(*dense, gradient)
                        self._update(*tiled, gradient)
                        tolerance = (dict(rtol=3e-5, atol=5e-7) if dtype == torch.float32 else
                                     dict(rtol=0, atol=torch.finfo(dtype).eps))
                        self._compare(dense, tiled, **tolerance)
                self.assertEqual(tiled_step.call_count, 4)
                self.assertFalse(torch.equal(start, tiled[1]))

    def test_checkpoint_round_trip_and_legacy_state_switch(self):
        start = torch.linspace(-1, 1, 143).reshape(13, 11)
        gradient = (start + .3).square()
        dense = self._new_optimizer(start, 0)
        self._update(*dense, gradient)
        legacy = copy.deepcopy(dense[0].state_dict())
        tiled = self._new_optimizer(dense[1], 46)
        tiled[0].load_state_dict(legacy)
        self._update(*dense, gradient + .2)
        self._update(*tiled, gradient + .2)
        self._compare(dense, tiled, rtol=3e-5, atol=5e-7)

        resumed = self._new_optimizer(tiled[1], 46)
        resumed[0].load_state_dict(copy.deepcopy(tiled[0].state_dict()))
        self._update(*tiled, gradient + .5)
        self._update(*resumed, gradient + .5)
        self._compare(tiled, resumed, rtol=0, atol=0)

    def test_bf16_checkpoint_preserves_fp32_moments_and_next_step(self):
        start = torch.linspace(-1, 1, 143).reshape(13, 11).bfloat16()
        gradient = (start.float() + .3).square().bfloat16()
        original = self._new_optimizer(start, 46)
        self._update(*original, gradient)
        payload = copy.deepcopy(original[0].state_dict())
        resumed = self._new_optimizer(original[1], 46)
        resumed[0].load_state_dict(payload)
        for key in ("exp_avg_sq_row", "exp_avg_sq_col", "RMS"):
            live, restored = original[0].state[original[1]][key], resumed[0].state[resumed[1]][key]
            self.assertEqual(restored.dtype, torch.float32)
            torch.testing.assert_close(live, restored, rtol=0, atol=0)
        self._update(*original, gradient + .1)
        self._update(*resumed, gradient + .1)
        self._compare(original, resumed, rtol=0, atol=0)

    def test_no_update_or_rng_draw_during_accumulated_backward(self):
        start = torch.linspace(-1, 1, 143).reshape(13, 11)
        optimizer, parameter = self._new_optimizer(start, 46)
        rng_before = torch.random.get_rng_state()
        parameter.square().sum().backward()
        (parameter * 2).sum().backward()
        torch.testing.assert_close(parameter, start, rtol=0, atol=0)
        torch.testing.assert_close(parameter.grad, start * 2 + 2)
        self.assertFalse(optimizer.state)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_before))
        optimizer.step()
        self.assertEqual(optimizer.state[parameter]["step"], 1)

    def test_bf16_stochastic_rounding_uses_same_rounder_per_tile(self):
        rng = torch.Generator().manual_seed(79)
        start = torch.randn((13, 11), generator=rng).bfloat16()
        gradient = torch.randn(start.shape, generator=rng).bfloat16()
        opts = dict(stochastic_rounding=True, stochastic_accumulation=False)
        dense, tiled = self._new_optimizer(start, 0, **opts), self._new_optimizer(start, 46, **opts)
        with mock.patch("toolkit.optimizers.adafactor.copy_stochastic",
                        wraps=copy_stochastic) as rounding, torch.random.fork_rng():
            torch.manual_seed(680)
            self._update(*dense, gradient)
            torch.manual_seed(680)
            self._update(*tiled, gradient)
        self.assertEqual([call.args[0].shape for call in rounding.call_args_list],
                         [(13, 11), (4, 11), (4, 11), (4, 11), (1, 11)])
        self._compare(dense, tiled, rtol=0, atol=torch.finfo(torch.bfloat16).eps * 2)

    def test_cpu_bf16_post_accumulate_hook_combines_two_backwards(self):
        start = torch.ones(13, 11, dtype=torch.bfloat16)
        optimizer, parameter = self._new_optimizer(
            start, 46, stochastic_rounding=True, stochastic_accumulation=True,
        )
        parameter.float().sum().backward()
        (parameter.float().sum() * 2).backward()
        torch.testing.assert_close(parameter._accum_grad, torch.full_like(start, 3), rtol=0, atol=0)
        torch.testing.assert_close(parameter, start, rtol=0, atol=0)
        self.assertFalse(optimizer.state)
        optimizer.step()
        self.assertFalse(torch.equal(parameter, start))
        self.assertEqual(optimizer.state[parameter]["step"], 1)

    def test_unsupported_geometries_and_first_moment_keep_dense_path(self):
        cases = [(torch.ones(6, 6).t(), 12, {}), (torch.ones(6, 6), 5, {}),
                 (torch.ones(6, 6), 36, {}), (torch.ones(6, 6), 12, {"beta1": 0.9}),
                 (torch.ones(6, 6, 6), 12, {})]
        for start, chunk_size, options in cases:
            with self.subTest(shape=start.shape, chunk_size=chunk_size, options=options):
                actual = self._new_optimizer(start, chunk_size, **options)
                with mock.patch.object(actual[0], "_step_chunked",
                                       side_effect=AssertionError("must use dense path")):
                    self._update(*actual, torch.ones_like(start))
                self.assertEqual(actual[0].state[actual[1]]["step"], 1)

    def test_unsafe_fused_mode_and_invalid_tile_sizes_rejected(self):
        p = torch.nn.Parameter(torch.ones(4, 4))
        with self.assertRaisesRegex(ValueError, "bypass"):
            get_optimizer([p], "adafactor", optimizer_params={"fused": True})
        for value in (-1, True, 2.5, "4", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "nonnegative integer"):
                get_optimizer([p], "adafactor", optimizer_params={"chunk_size": value})


if __name__ == "__main__":
    unittest.main()
