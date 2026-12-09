import ctypes
import gc
import random

import torch
from .manager_modules import LinearLayerMemoryManager, ConvLayerMemoryManager, _DEVICE_STATE
from .manager_modules import _move_own_param, _storage_device

LINEAR_MODULES = [
    "Linear",
    "LoRACompatibleLinear",
    "QLinear",
    "Linear4bit",
    "Linear8bitLt",
    "Fp8Linear",
    "Nvfp4Linear",
]
CONV_MODULES = [
    "Conv2d",
    "LoRACompatibleConv",
    "QConv2d",
]

UNMANAGED_MODULES = [
    # Custom quantized buffers move together and stay compressed/resident. The
    # legacy Linear bouncer expects a concrete weight Parameter and would otherwise
    # materialize a full CPU weight on every call.
    "OstrisLinear",
    "LayerNorm",
    "BatchNorm1d",
    "BatchNorm2d",
    "BatchNorm3d",
    "GroupNorm",
    "InstanceNorm1d",
    "InstanceNorm2d",
    "InstanceNorm3d",
    "Embedding",
    "EmbeddingBag",
    "RNNBase",
    "LSTM",
    "GRU",
    "RNN",
    "Conv3d"
]

UNMANAGED_MODULES_INCLUDES = ["RotaryEmbedding", "Norm", "RotaryPosEmbed"]


class MemoryManager:
    def __init__(
        self,
        module: torch.nn.Module,
        process_device: torch.device = torch.device("cpu"),
    ):
        self.module: torch.nn.Module = module
        self.process_device: torch.device = process_device
        self.resident_device: torch.device = torch.device(process_device)
        self.unmanaged_modules: list[torch.nn.Module] = []

    def _move_resident_tensors(self, device: torch.device):
        # Bouncing layers keep their pinned CPU weights. Everything else,
        # including quantized buffers and bare root tensors, belongs to the
        # phase's resident set. Preserve tied parameters when wrappers must
        # be replaced instead of moving through .data.
        registered = {id(tensor) for tensor in self.module.parameters()} | {
            id(tensor) for tensor in self.module.buffers()
        }
        moved_params = {}
        for sub in self.module.modules():
            if hasattr(sub, "_layer_memory_manager"):
                continue
            for name, param in list(sub.named_parameters(recurse=False, remove_duplicate=False)):
                if id(param) in moved_params:
                    setattr(sub, name, moved_params[id(param)])
                elif _storage_device(param) != device:
                    moved_params[id(param)] = _move_own_param(sub, name, param, device)
                    if param.grad is not None:
                        moved_params[id(param)].grad = param.grad.to(device)
            for name, buffer in sub._buffers.items():
                if buffer is not None and buffer.device != device:
                    sub._buffers[name] = buffer.to(device)
        # ignore_modules also accepts unregistered tensor attributes. They
        # are not reachable through the module tree, but still need the
        # historical explicit placement behavior. Do not recurse through
        # ignored modules here: they may contain managed CPU children.
        for tensor in self.unmanaged_modules:
            if isinstance(tensor, torch.Tensor) and id(tensor) not in registered:
                tensor.data = tensor.data.to(device)
        self.resident_device = device
        staged = getattr(self.module, "aitk_on_device_staged", None)
        if callable(staged):
            staged(device)
        return self.module

    def activate_for_forward(self, device: torch.device):
        """Restore the resident set after explicit sample-phase parking."""
        self.process_device = torch.device(device)
        for sub in self.module.modules():
            if hasattr(sub, "_memory_management_device"):
                sub._memory_management_device = self.process_device
        return self._move_resident_tensors(self.process_device)

    def deactivate_to_cpu(self):
        """Park resident tensors without changing the forward compute device.

        Ordinary .to('cpu') remains a legacy parking hint; only a coordinator
        that also guarantees explicit reactivation may actually park them.
        """
        from .manager_modules import clear_device_ring_buffers

        clear_device_ring_buffers(self.process_device)
        return self._move_resident_tensors(torch.device("cpu"))

    def memory_managed_to(self, *args, **kwargs):
        # the manager owns placement: the resident (unmanaged/ignore) set must
        # live on the compute device for forwards to work. Legacy parking
        # gestures (.to("cpu") between phases) must not silently deactivate
        # it; explicit phase parking provides a matching reactivation path.
        # Honor ordinary device moves only TO the
        # compute device; skip the device part of anything else (dtype
        # handling below is unaffected).
        target_device = kwargs.get("device", None)
        for arg in args:
            if isinstance(arg, (torch.device, str)) and not isinstance(arg, torch.dtype):
                try:
                    target_device = torch.device(arg)
                except (TypeError, RuntimeError):
                    pass
            elif isinstance(arg, torch.device):
                target_device = arg
        move_resident = target_device is not None and (
            torch.device(target_device) == torch.device(self.process_device)
        )
        if move_resident:
            self.activate_for_forward(torch.device(target_device))
        elif target_device is None:
            # first move all the unmanaged modules
            for module in self.unmanaged_modules:
                if isinstance(module, torch.Tensor):
                    # Parameters and bare tensor buffers cannot move this way
                    module.data = module.data.to(*args, **kwargs)
                else:
                    module.to(*args, **kwargs)
        # check for a dtype argument
        dtype = None
        if "dtype" in kwargs:
            dtype = kwargs["dtype"]
        elif len(args) > 0:
            for i, arg in enumerate(args):
                if isinstance(arg, torch.dtype):
                    dtype = arg
                    break
        if dtype is not None:
            return self.module._mm_to(dtype=dtype)
        return self.module

    @classmethod
    def attach(
        cls, 
        module: torch.nn.Module, 
        device: torch.device, 
        offload_percent: float = 1.0,
        ignore_modules: list[torch.nn.Module] = []
    ):
        if hasattr(module, "_memory_manager"):
            # already attached
            return

        module._memory_manager = cls(module, device)

        # override the to method to handle memory management
        module._mm_to = module.to
        module.to = module._memory_manager.memory_managed_to

        # a fully offloaded module's parameters all live on cpu, which makes
        # ModelMixin.device (and pipelines deriving their execution device
        # from it) report "cpu" and plant latents/timesteps there. Report the
        # compute device while active, or CPU after explicit phase parking,
        # via an in-place subclass (same class-swap
        # pattern as OstrisLinear/adopt_component); detach() restores it.
        try:
            module._mm_orig_class = module.__class__
            managed_cls = type(
                module.__class__.__name__,
                (module.__class__,),
                {
                    "device": property(
                        lambda self: self._memory_manager.resident_device,
                        lambda self, value: self.__dict__.__setitem__(
                            "_mm_device_shadow", value
                        ),
                    )
                },
            )
            # transformers keys per-class registries (e.g. the hidden-states
            # capture specs) by str(model.__class__); make the subclass
            # stringify identically so those lookups still hit
            managed_cls.__module__ = module.__class__.__module__
            managed_cls.__qualname__ = module.__class__.__qualname__
            module.__class__ = managed_cls
        except TypeError:
            # exotic class layouts (__slots__ etc.): keep the original class
            module._mm_orig_class = None

        # add ignore modules to unmanaged list; they must stay RESIDENT on the
        # compute device (fp32 tables, pad tokens) — a model attached while
        # parked on cpu would otherwise feed cpu tensors into gpu math
        for im in ignore_modules:
            module._memory_manager.unmanaged_modules.append(im)
            
        # count ignore modules as processed
        modules_processed = [x for x in ignore_modules]
        for im in ignore_modules:
            if isinstance(im, torch.nn.Module):
                modules_processed.extend(im.modules())

        # weights tied to an embedding (lm_head <-> embed_tokens) must not be
        # managed: pinning the linear's weight to cpu strands the (unmanaged)
        # embedding that shares the same tensor
        embedding_weight_ptrs = {
            m.weight.data_ptr()
            for m in module.modules()
            if isinstance(m, torch.nn.Embedding)
        }
        # weights of embeddings that get MANAGED (cpu-resident bouncing): a
        # linear sharing one of these must be managed too, not left resident
        managed_embedding_ptrs = set()
        # attach to all modules
        for name, sub_module in module.named_modules():
            for child_name, child_module in sub_module.named_modules():
                if (
                    child_module.__class__.__name__ in LINEAR_MODULES
                    and child_module not in modules_processed
                ):
                    skip = False
                    if offload_percent < 1.0:
                        # randomly skip some modules
                        if random.random() > offload_percent:
                            skip = True
                    if (
                        not getattr(child_module, "is_ostris_quantized", False)
                        and isinstance(getattr(child_module, "weight", None), torch.Tensor)
                        and child_module.weight.data_ptr() in embedding_weight_ptrs
                        and child_module.weight.data_ptr()
                        not in managed_embedding_ptrs
                    ):
                        skip = True
                    if skip:
                        module._memory_manager.unmanaged_modules.append(child_module)
                    else:
                        # linear
                        LinearLayerMemoryManager.attach(
                            child_module, module._memory_manager
                        )
                        # attach to ARA as well
                        if hasattr(child_module, "ara_lora_ref"):
                            ara = child_module.ara_lora_ref()
                            if ara not in modules_processed:
                                MemoryManager.attach(
                                    ara, 
                                    device,
                                )
                    modules_processed.append(child_module)
                elif (
                    child_module.__class__.__name__ in CONV_MODULES
                    and child_module not in modules_processed
                ):
                    skip = False
                    if offload_percent < 1.0:
                        # randomly skip some modules
                        if random.random() > offload_percent:
                            skip = True
                    if skip:
                        module._memory_manager.unmanaged_modules.append(child_module)
                    else:
                        # conv
                        ConvLayerMemoryManager.attach(
                            child_module, module._memory_manager
                        )
                        # attach to ARA as well
                        if hasattr(child_module, "ara_lora_ref"):
                            ara = child_module.ara_lora_ref()
                            if ara not in modules_processed:
                                MemoryManager.attach(
                                    ara, 
                                    device,
                                )
                            modules_processed.append(ara)
                    modules_processed.append(child_module)
                elif child_module not in modules_processed and (
                    child_module.__class__.__name__ in UNMANAGED_MODULES
                    or any(
                        inc in child_module.__class__.__name__
                        for inc in UNMANAGED_MODULES_INCLUDES
                    )
                ):
                    # unmanaged
                    module._memory_manager.unmanaged_modules.append(child_module)
                    modules_processed.append(child_module)
                else:
                    continue

        # everything NOT managed is the resident set and must live on the
        # compute device. A model attached while parked on cpu (the offload
        # load flow) otherwise keeps its rotary buffers / norms / conv towers
        # on cpu and the first forward explodes on a device mismatch. Managed
        # layers (pinned-cpu weights, cpu-resident bouncing embeddings) are
        # skipped via their _layer_memory_manager.
        module._memory_manager._move_resident_tensors(torch.device(device))

    @classmethod
    def detach(cls, module: torch.nn.Module):
        block_manager = getattr(module, "_block_offload_manager", None)
        if block_manager is not None:
            block_manager.detach()
            if hasattr(module, "_block_offload_manager"):
                del module._block_offload_manager

        if not hasattr(module, "_memory_manager"):
            if hasattr(module, "_aitk_layer_offloading_backend"):
                del module._aitk_layer_offloading_backend
            if hasattr(module, "_aitk_layer_offloading_component"):
                del module._aitk_layer_offloading_component
            return

        if getattr(module, "_mm_orig_class", None) is not None:
            module.__class__ = module._mm_orig_class
            del module._mm_orig_class

        for unmanaged in module._memory_manager.unmanaged_modules:
            try:
                if isinstance(unmanaged, torch.nn.Parameter):
                    unmanaged.data = unmanaged.data.to("cpu")
                else:
                    unmanaged.to("cpu")
            except Exception:
                pass

        if hasattr(module, "_mm_to"):
            module.to = module._mm_to
            del module._mm_to

        del module._memory_manager

        for child in module.modules():
            lmm = getattr(child, "_layer_memory_manager", None)
            if lmm is None:
                continue

            original_forward = getattr(lmm, "_original_forward", None)
            if original_forward is not None:
                if hasattr(child, "ara_lora_ref"):
                    ara = child.ara_lora_ref()
                    if ara is not None:
                        ara.org_forward = original_forward
                else:
                    child.forward = original_forward

            for param_name in ("weight", "bias"):
                param = getattr(child, param_name, None)
                if param is None or not isinstance(param, torch.nn.Parameter):
                    continue
                try:
                    if param.data.is_pinned():
                        object.__setattr__(
                            child,
                            param_name,
                            torch.nn.Parameter(
                                param.data.clone(),
                                requires_grad=param.requires_grad,
                            ),
                        )
                except Exception:
                    pass

            del child._layer_memory_manager
            if hasattr(child, "_memory_management_device"):
                del child._memory_management_device
            if hasattr(child, "_is_memory_managed"):
                del child._is_memory_managed

        keys_to_delete = [
            dev
            for dev in _DEVICE_STATE
            if isinstance(dev, torch.device) and dev.type == "cuda"
        ]
        for key in keys_to_delete:
            del _DEVICE_STATE[key]

        if hasattr(module, "_aitk_layer_offloading_backend"):
            del module._aitk_layer_offloading_backend
        if hasattr(module, "_aitk_layer_offloading_component"):
            del module._aitk_layer_offloading_component

        torch.cuda.empty_cache()

    @classmethod
    def free(cls, module: torch.nn.Module):
        """Detach memory management and irreversibly release module storage."""
        block_manager = getattr(module, "_block_offload_manager", None)
        if block_manager is not None:
            block_manager.detach()
            if hasattr(module, "_block_offload_manager"):
                del module._block_offload_manager
        if hasattr(module, "_block_offload_original_to"):
            module.to = module._block_offload_original_to
            del module._block_offload_original_to

        if hasattr(module, "_memory_manager"):
            if hasattr(module, "_mm_to"):
                module.to = module._mm_to
                del module._mm_to

            del module._memory_manager

            for child in module.modules():
                lmm = getattr(child, "_layer_memory_manager", None)
                if lmm is None:
                    continue

                original_forward = getattr(lmm, "_original_forward", None)
                if original_forward is not None:
                    if hasattr(child, "ara_lora_ref"):
                        ara = child.ara_lora_ref()
                        if ara is not None:
                            ara.org_forward = original_forward
                    else:
                        child.forward = original_forward

                del child._layer_memory_manager
                if hasattr(child, "_memory_management_device"):
                    del child._memory_management_device
                if hasattr(child, "_is_memory_managed"):
                    del child._is_memory_managed

            keys_to_delete = [
                dev
                for dev in _DEVICE_STATE
                if isinstance(dev, torch.device) and dev.type == "cuda"
            ]
            for key in keys_to_delete:
                del _DEVICE_STATE[key]

        for attr_name in (
            "_aitk_layer_offloading_backend",
            "_aitk_layer_offloading_component",
            "_aitk_block_offload_skipped_layers",
        ):
            if hasattr(module, attr_name):
                delattr(module, attr_name)

        # Bypass an overridden .to() so discarded storage is never staged to CPU.
        torch.nn.Module.to(module, "meta")
        torch.cuda.empty_cache()

    @classmethod
    def release_cached_memory(cls):
        """Best-effort release of freed CUDA, pinned-host, and libc memory."""
        gc.collect()
        torch.cuda.empty_cache()

        # MPS host-cache clearing can segfault; Python exception handling cannot protect it.
        on_mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        if not on_mps:
            for fn_name in ("_accelerator_emptyHostCache", "_host_emptyCache"):
                fn = getattr(torch._C, fn_name, None)
                if fn is not None:
                    try:
                        fn()
                        break
                    except Exception:
                        pass

        try:
            ctypes.CDLL(None).malloc_trim(0)
        except Exception:
            pass
