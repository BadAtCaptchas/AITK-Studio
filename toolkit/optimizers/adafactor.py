import math
from typing import List
import torch
from toolkit.optimizers.optimizer_utils import copy_stochastic, stochastic_grad_accummulation
from optimum.quanto import QBytesTensor
import random


class Adafactor(torch.optim.Optimizer):
    """
    Adafactor implementation with stochastic rounding accumulation and stochastic rounding on apply.
    Modified from transformers Adafactor implementation to support stochastic rounding accumulation and apply.

    AdaFactor pytorch implementation can be used as a drop in replacement for Adam original fairseq code:
    https://github.com/pytorch/fairseq/blob/master/fairseq/optim/adafactor.py

    Paper: *Adafactor: Adaptive Learning Rates with Sublinear Memory Cost* https://arxiv.org/abs/1804.04235 Note that
    this optimizer internally adjusts the learning rate depending on the `scale_parameter`, `relative_step` and
    `warmup_init` options. To use a manual (external) learning rate schedule you should set `scale_parameter=False` and
    `relative_step=False`.

    Arguments:
        params (`Iterable[nn.parameter.Parameter]`):
            Iterable of parameters to optimize or dictionaries defining parameter groups.
        lr (`float`, *optional*):
            The external learning rate.
        eps (`Tuple[float, float]`, *optional*, defaults to `(1e-30, 0.001)`):
            Regularization constants for square gradient and parameter scale respectively
        clip_threshold (`float`, *optional*, defaults to 1.0):
            Threshold of root mean square of final gradient update
        decay_rate (`float`, *optional*, defaults to -0.8):
            Coefficient used to compute running averages of square
        beta1 (`float`, *optional*):
            Coefficient used for computing running averages of gradient
        weight_decay (`float`, *optional*, defaults to 0.0):
            Weight decay (L2 penalty)
        scale_parameter (`bool`, *optional*, defaults to `True`):
            If True, learning rate is scaled by root mean square
        relative_step (`bool`, *optional*, defaults to `True`):
            If True, time-dependent learning rate is computed instead of external learning rate
        warmup_init (`bool`, *optional*, defaults to `False`):
            Time-dependent learning rate computation depends on whether warm-up initialization is being used
        chunk_size (`int`, *optional*, defaults to `0`):
            Opt-in maximum elements per row tile for supported 2D factored updates.
            Zero disables chunking. Weights are only updated in step(), never during backward.

    This implementation handles low-precision (FP16, bfloat) values, but we have not thoroughly tested.

    Recommended T5 finetuning settings (https://discuss.huggingface.co/t/t5-finetuning-tips/684/3):

        - Training without LR warmup or clip_threshold is not recommended.

           - use scheduled LR warm-up to fixed LR
           - use clip_threshold=1.0 (https://arxiv.org/abs/1804.04235)
        - Disable relative updates
        - Use scale_parameter=False
        - Additional optimizer operations like gradient clipping should not be used alongside Adafactor

    Example:

    ```python
    Adafactor(model.parameters(), scale_parameter=False, relative_step=False, warmup_init=False, lr=1e-3)
    ```

    Others reported the following combination to work well:

    ```python
    Adafactor(model.parameters(), scale_parameter=True, relative_step=True, warmup_init=True, lr=None)
    ```

    When using `lr=None` with [`Trainer`] you will most likely need to use [`~optimization.AdafactorSchedule`]
    scheduler as following:

    ```python
    from transformers.optimization import Adafactor, AdafactorSchedule

    optimizer = Adafactor(model.parameters(), scale_parameter=True, relative_step=True, warmup_init=True, lr=None)
    lr_scheduler = AdafactorSchedule(optimizer)
    trainer = Trainer(..., optimizers=(optimizer, lr_scheduler))
    ```

    Usage:

    ```python
    # replace AdamW with Adafactor
    optimizer = Adafactor(
        model.parameters(),
        lr=1e-3,
        eps=(1e-30, 1e-3),
        clip_threshold=1.0,
        decay_rate=-0.8,
        beta1=None,
        weight_decay=0.0,
        relative_step=False,
        scale_parameter=False,
        warmup_init=False,
    )
    ```"""

    def __init__(
        self,
        params,
        lr=None,
        eps=(1e-30, 1e-3),
        clip_threshold=1.0,
        decay_rate=-0.8,
        beta1=None,
        weight_decay=0.0,
        scale_parameter=True,
        relative_step=True,
        warmup_init=False,
        do_paramiter_swapping=False,
        paramiter_swapping_factor=0.1,
        stochastic_accumulation=True,
        stochastic_rounding=True,
        chunk_size=0,
        fused=False,
    ):
        if fused:
            raise ValueError("Adafactor fused backward updates bypass Studio's gradient checks and recovery")
        if type(chunk_size) is not int or chunk_size < 0:
            raise ValueError("Adafactor chunk_size must be a nonnegative integer (0 disables chunking)")
        self.chunk_size = chunk_size
        self.stochastic_rounding = stochastic_rounding
        if lr is not None and relative_step:
            raise ValueError(
                "Cannot combine manual `lr` and `relative_step=True` options")
        if warmup_init and not relative_step:
            raise ValueError(
                "`warmup_init=True` requires `relative_step=True`")

        defaults = {
            "lr": lr,
            "eps": eps,
            "clip_threshold": clip_threshold,
            "decay_rate": decay_rate,
            "beta1": beta1,
            "weight_decay": weight_decay,
            "scale_parameter": scale_parameter,
            "relative_step": relative_step,
            "warmup_init": warmup_init,
        }
        super().__init__(params, defaults)
        self._normalize_param_groups()
        
        self.base_lrs: List[float] = self._get_base_lrs()

        self.is_stochastic_rounding_accumulation = False

        # setup stochastic grad accum hooks
        if stochastic_accumulation:
            for group in self.param_groups:
                for param in group['params']:
                    if param.requires_grad and param.dtype != torch.float32:
                        self.is_stochastic_rounding_accumulation = True
                        param.register_post_accumulate_grad_hook(
                            stochastic_grad_accummulation
                        )
    
        self.do_paramiter_swapping = do_paramiter_swapping
        self.paramiter_swapping_factor = paramiter_swapping_factor
        self._total_paramiter_size = 0
        # count total paramiters
        for group in self.param_groups:
            for param in group['params']:
                self._total_paramiter_size += torch.numel(param)
        # pretty print total paramiters with comma seperation
        print(f"Total training paramiters: {self._total_paramiter_size:,}")
        
        # needs to be enabled to count paramiters
        if self.do_paramiter_swapping:
            self.enable_paramiter_swapping(self.paramiter_swapping_factor)
        
    def _normalize_param_groups(self):
        for group in self.param_groups:
            for key, value in self.defaults.items():
                group.setdefault(key, value)

    def _get_base_lrs(self):
        return [group["lr"] for group in self.param_groups]

    def load_state_dict(self, state_dict):
        result = super().load_state_dict(state_dict)
        self._normalize_param_groups()
        self.base_lrs = self._get_base_lrs()
        if self.chunk_size:
            # torch.optim casts floating state to the parameter dtype on load.
            # Restore the small factored state from the uncast checkpoint before
            # a low-precision tiled step, without changing the checkpoint schema.
            for group, saved_group in zip(self.param_groups, state_dict["param_groups"]):
                for p, key in zip(group["params"], saved_group["params"]):
                    if p.dtype == torch.float32 or not self._can_chunk_parameter(p, group):
                        continue
                    saved = state_dict["state"].get(key, {})
                    for name, shape in (("exp_avg_sq_row", (p.shape[0],)),
                                        ("exp_avg_sq_col", (p.shape[1],)), ("RMS", ())):
                        if self._has_tensor(saved, name, shape):
                            self.state[p][name] = saved[name].to(device=p.device, dtype=torch.float32, copy=True)
        return result

    @staticmethod
    def _has_tensor(state, key, shape):
        value = state.get(key)
        return isinstance(value, torch.Tensor) and tuple(value.shape) == tuple(shape)

    @staticmethod
    def _state_zeros(grad, shape):
        return grad.new_zeros(shape)

    def _ensure_param_state(self, state, grad, factored, use_first_moment, grad_shape=None):
        grad_shape = grad.shape if grad_shape is None else grad_shape
        state.setdefault("step", 0)
        state.setdefault("RMS", 0)

        if use_first_moment:
            if self._has_tensor(state, "exp_avg", grad_shape):
                state["exp_avg"] = state["exp_avg"].to(grad)
            else:
                state["exp_avg"] = torch.zeros_like(grad)

        if factored:
            row_shape = grad_shape[:-1]
            col_shape = grad_shape[:-2] + grad_shape[-1:]
            if self._has_tensor(state, "exp_avg_sq_row", row_shape):
                state["exp_avg_sq_row"] = state["exp_avg_sq_row"].to(grad)
            else:
                state["exp_avg_sq_row"] = self._state_zeros(grad, row_shape)
            if self._has_tensor(state, "exp_avg_sq_col", col_shape):
                state["exp_avg_sq_col"] = state["exp_avg_sq_col"].to(grad)
            else:
                state["exp_avg_sq_col"] = self._state_zeros(grad, col_shape)
        else:
            if self._has_tensor(state, "exp_avg_sq", grad_shape):
                state["exp_avg_sq"] = state["exp_avg_sq"].to(grad)
            else:
                state["exp_avg_sq"] = torch.zeros_like(grad)
    
    def enable_paramiter_swapping(self, paramiter_swapping_factor=0.1):
        self.do_paramiter_swapping = True
        self.paramiter_swapping_factor = paramiter_swapping_factor
        # call it an initial time
        self.swap_paramiters()
                    
    def swap_paramiters(self):
        all_params = []
        # deactivate all paramiters
        for group in self.param_groups:
            for param in group['params']:
                param.requires_grad_(False)
                # remove any grad
                param.grad = None
                all_params.append(param)
        # shuffle all paramiters
        random.shuffle(all_params)
        
        # keep activating paramiters until we are going to go over the target paramiters
        target_paramiters = int(self._total_paramiter_size * self.paramiter_swapping_factor)
        total_paramiters = 0
        for param in all_params:
            total_paramiters += torch.numel(param)
            if total_paramiters >= target_paramiters:
                break
            else:
                param.requires_grad_(True)

    @staticmethod
    def _get_lr(param_group, param_state):
        rel_step_sz = param_group["lr"]
        if param_group["relative_step"]:
            min_step = 1e-6 * \
                param_state["step"] if param_group["warmup_init"] else 1e-2
            rel_step_sz = min(min_step, 1.0 / math.sqrt(param_state["step"]))
        param_scale = 1.0
        if param_group["scale_parameter"]:
            param_scale = max(param_group["eps"][1], param_state["RMS"])
        return param_scale * rel_step_sz

    @staticmethod
    def _get_options(param_group, param_shape):
        factored = len(param_shape) >= 2
        use_first_moment = param_group.get("beta1") is not None
        return factored, use_first_moment

    @staticmethod
    def _rms(tensor):
        return tensor.norm(2) / (tensor.numel() ** 0.5)

    @staticmethod
    def _approx_sq_grad(exp_avg_sq_row, exp_avg_sq_col):
        # copy from fairseq's adafactor implementation:
        # https://github.com/huggingface/transformers/blob/8395f14de6068012787d83989c3627c3df6a252b/src/transformers/optimization.py#L505
        r_factor = (exp_avg_sq_row / exp_avg_sq_row.mean(dim=-
                    1, keepdim=True)).rsqrt_().unsqueeze(-1)
        c_factor = exp_avg_sq_col.unsqueeze(-2).rsqrt()
        return torch.mul(r_factor, c_factor)

    def step_hook(self):
        if not self.is_stochastic_rounding_accumulation:
            return
        # copy over stochastically rounded grads
        for group in self.param_groups:
            for param in group['params']:
                if param.requires_grad and hasattr(param, "_accum_grad"):
                    param.grad = param._accum_grad
                    del param._accum_grad

    # adafactor manages its own lr
    def get_learning_rates(self):
        lrs = [
            self._get_lr(group, self.state[group["params"][0]])
            for group in self.param_groups
            if group["params"][0].grad is not None
        ]
        if len(lrs) == 0:
            lrs = self.base_lrs  # if called before stepping
        return lrs

    def _can_chunk_parameter(self, p, group):
        return (
            self.chunk_size > 0 and group["beta1"] is None
            and type(p) in (torch.nn.Parameter, torch.Tensor)
            and p.ndim == 2 and p.device.type in ("cpu", "cuda")
            and p.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and p.layout == torch.strided and p.is_contiguous()
            and p.numel() > self.chunk_size >= p.shape[1]
        )

    def _can_chunk(self, p, grad, group):
        return (
            self._can_chunk_parameter(p, group)
            and type(grad) is torch.Tensor and grad.layout == torch.strided and grad.is_contiguous()
        )

    def _write_weight(self, target, data):
        if target.dtype == torch.float32:
            return
        if self.stochastic_rounding:
            copy_stochastic(target, data)
        elif type(target) in (torch.nn.Parameter, torch.Tensor) and target.dtype in (torch.float16, torch.bfloat16):
            # Casting the FP32 update back is required even without stochastic rounding.
            target.copy_(data)

    def _step_chunked(self, p, grad, group):
        # Preserve the same factored moments and matrix-wide clipping as the dense step.
        # No persistent full-sized FP32 weight, gradient, or update is materialized.
        rows, cols = p.shape
        tile_rows = self.chunk_size // cols
        scale = math.sqrt(p.numel())
        fp32 = grad.new_empty((), dtype=torch.float32)
        row_mean = fp32.new_empty(rows)
        col_mean = fp32.new_zeros(cols)
        weight_rms = fp32.new_zeros(())
        eps = group["eps"]
        if isinstance(eps, (tuple, list)):
            eps = eps[0]

        for start in range(0, rows, tile_rows):
            end = min(start + tile_rows, rows)
            # Combine partial L2 norms in FP32; no FP64 GPU reductions or host sync.
            weight_rms = torch.hypot(weight_rms, p[start:end].float().norm(2) / scale)
            sq = torch.square(grad[start:end].float()).add_(eps)
            row_mean[start:end] = sq.mean(dim=-1)
            col_mean.add_(sq.mean(dim=0), alpha=(end - start) / rows)
            del sq

        state = self.state[p]
        self._ensure_param_state(state, fp32, True, False, grad_shape=p.shape)
        state["step"] += 1
        state["RMS"] = weight_rms
        lr = self._get_lr(group, state)
        beta2t = 1.0 - math.pow(state["step"], group["decay_rate"])
        row = state["exp_avg_sq_row"]
        col = state["exp_avg_sq_col"]
        row.mul_(beta2t).add_(row_mean, alpha=(1.0 - beta2t))
        col.mul_(beta2t).add_(col_mean, alpha=(1.0 - beta2t))
        r_factor = (row / row.mean()).rsqrt_().unsqueeze(-1)
        c_factor = col.unsqueeze(0).rsqrt()

        update_rms = fp32.new_zeros(())
        for start in range(0, rows, tile_rows):
            end = min(start + tile_rows, rows)
            update = torch.mul(r_factor[start:end], c_factor).mul_(grad[start:end])
            update_rms = torch.hypot(update_rms, update.norm(2) / scale)
            del update
        clip = (update_rms / group["clip_threshold"]).clamp_(min=1.0)

        for start in range(0, rows, tile_rows):
            end = min(start + tile_rows, rows)
            update = torch.mul(r_factor[start:end], c_factor).mul_(grad[start:end])
            update.div_(clip).mul_(lr)
            target = p[start:end]
            data = target.float()
            if group["weight_decay"] != 0:
                data.add_(data, alpha=(-group["weight_decay"] * lr))
            data.sub_(update)
            self._write_weight(target, data)
            del data, update

    @torch.no_grad()
    def step(self, closure=None):
        """
        Performs a single optimization step

        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        self.step_hook()
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None or not p.requires_grad:
                    continue

                grad = p.grad
                if self._can_chunk(p, grad, group):
                    self._step_chunked(p, grad, group)
                    continue
                if grad.dtype != torch.float32:
                    grad = grad.to(torch.float32)
                if grad.is_sparse:
                    raise RuntimeError(
                        "Adafactor does not support sparse gradients.")
                
                # if p has atts _scale then it is quantized. We need to divide the grad by the scale
                # if hasattr(p, "_scale"):
                #     grad = grad / p._scale

                state = self.state[p]
                grad_shape = grad.shape

                factored, use_first_moment = self._get_options(
                    group, grad_shape)
                self._ensure_param_state(
                    state, grad, factored, use_first_moment)

                p_data_fp32 = p
                
                if isinstance(p_data_fp32, QBytesTensor):
                    p_data_fp32 = p_data_fp32.dequantize()
                if p.dtype != torch.float32:
                    p_data_fp32 = p_data_fp32.clone().float()

                state["step"] += 1
                state["RMS"] = self._rms(p_data_fp32)
                lr = self._get_lr(group, state)

                beta2t = 1.0 - math.pow(state["step"], group["decay_rate"])
                eps = group["eps"]
                if isinstance(eps, tuple) or isinstance(eps, list):
                    eps = eps[0]
                update = (grad**2) + eps
                if factored:
                    exp_avg_sq_row = state["exp_avg_sq_row"]
                    exp_avg_sq_col = state["exp_avg_sq_col"]

                    exp_avg_sq_row.mul_(beta2t).add_(
                        update.mean(dim=-1), alpha=(1.0 - beta2t))
                    exp_avg_sq_col.mul_(beta2t).add_(
                        update.mean(dim=-2), alpha=(1.0 - beta2t))

                    # Approximation of exponential moving average of square of gradient
                    update = self._approx_sq_grad(
                        exp_avg_sq_row, exp_avg_sq_col)
                    update.mul_(grad)
                else:
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg_sq.mul_(beta2t).add_(update, alpha=(1.0 - beta2t))
                    update = exp_avg_sq.rsqrt().mul_(grad)

                update.div_(
                    (self._rms(update) / group["clip_threshold"]).clamp_(min=1.0))
                update.mul_(lr)

                if use_first_moment:
                    exp_avg = state["exp_avg"]
                    exp_avg.mul_(group["beta1"]).add_(
                        update, alpha=(1 - group["beta1"]))
                    update = exp_avg

                if group["weight_decay"] != 0:
                    p_data_fp32.add_(
                        p_data_fp32, alpha=(-group["weight_decay"] * lr))

                p_data_fp32.add_(-update)

                self._write_weight(p, p_data_fp32)

        return loss
