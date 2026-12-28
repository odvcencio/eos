"""Opt-in Kuda kernels for the Qwen-Image blocks in Comfy-Tatami."""
import ctypes as ct
import sys
from functools import lru_cache
from pathlib import Path

import torch


_TYPES = {torch.float16: "f16", torch.bfloat16: "bf16", torch.float32: "f32"}


def _check(code, op):
    if code != 0:
        raise RuntimeError(f"Tatami Kuda {op} failed with CUDA driver status {code}")


@lru_cache(maxsize=1)
def _driver():
    # Importing this node on a CPU-only ComfyUI installation is harmless.
    lib = ct.CDLL("libcuda.so.1")
    lib.cuLaunchKernel.argtypes = [ct.c_void_p, *([ct.c_uint] * 7), ct.c_void_p,
                                  ct.POINTER(ct.c_void_p), ct.c_void_p]
    return lib


@lru_cache(maxsize=None)
def _kernels(context):
    # PyTorch owns the primary context. Keep the module alive for submissions
    # on all of its streams, without synchronizing any of them.
    lib = _driver()
    module = ct.c_void_p()
    ptx = Path(__file__).with_name("tatami.ptx").read_bytes()
    _check(lib.cuModuleLoadData(ct.byref(module), ct.c_char_p(ptx)), "load")
    entries = {}
    try:
        for kind in ("mod", "gate"):
            for dtype, suffix in _TYPES.items():
                fn = ct.c_void_p()
                name = f"kd_tatami_{kind}_{suffix}".encode()
                _check(lib.cuModuleGetFunction(ct.byref(fn), module, name), name)
                entries[kind, dtype] = fn
    except Exception:
        lib.cuModuleUnload(module)
        raise
    return module, entries


def _eligible(x, p):
    if (torch.is_grad_enabled() or not x.is_cuda or x.dtype not in _TYPES
            or torch.version.cuda is None or sys.platform != "linux" or x.is_neg() or p.is_neg()):
        return False
    if (p.device != x.device or p.dtype != x.dtype or x.ndim != 3 or not x.is_contiguous()
            or p.ndim != 2 or p.stride(1) != 1 or p.shape[0] != x.shape[0]):
        return False
    batch, rows, width = x.shape
    return (0 < batch <= 65535 and 0 < rows <= 65535 and 0 < width
            and x.numel() < 2**31 and 0 <= p.stride(0) < 2**31
            and (batch - 1) * p.stride(0) + p.shape[1] < 2**31
            and torch.cuda.get_device_capability(x.device)[0] >= 8)


def _launch(kind, x, params, residual=None):
    b, rows, width = x.shape
    with torch.cuda.device(x.device):
        lib = _driver()
        stream = torch.cuda.current_stream(x.device)
        context = ct.c_void_p()
        _check(lib.cuCtxGetCurrent(ct.byref(context)), "current context")
        fn = _kernels(context.value)[1][kind, x.dtype]
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        args = (ct.c_uint64(x.data_ptr()), ct.c_uint64(params.data_ptr()),
                ct.c_uint64(residual.data_ptr() if residual is not None else 0),
                ct.c_uint64(out.data_ptr()), ct.c_uint32(width), ct.c_uint32(params.stride(0)))
        ptrs = (ct.c_void_p * len(args))(*(ct.addressof(a) for a in args))
        _check(lib.cuLaunchKernel(fn, (width + 255) // 256, rows, b, 256, 1, 1, 0,
                                  stream.cuda_stream, ptrs, None), kind)
        return out


def _modulate(original, calls):
    def apply(x, mod_params, timestep_zero_index=None):
        if (timestep_zero_index is not None or not _eligible(x, mod_params)
                or mod_params.shape[1] != x.shape[2] * 3):
            return original(x, mod_params, timestep_zero_index)
        result = _launch("mod", x, mod_params)
        calls["modulate"] += 1
        return result, mod_params[:, None, 2 * x.shape[2]:]
    return apply


def _gate(original, calls):
    def apply(x, y, gate, timestep_zero_index=None):
        if (timestep_zero_index is not None or not isinstance(gate, torch.Tensor)
                or gate.ndim != 3 or gate.shape[1] != 1 or not _eligible(x, gate[:, 0])
                or gate.shape[2] != x.shape[2] or x.shape != y.shape or y.device != x.device
                or y.dtype != x.dtype or not y.is_contiguous() or y.is_neg()):
            return original(x, y, gate, timestep_zero_index)
        result = _launch("gate", x, gate[:, 0], y)
        calls["gate"] += 1
        return result
    return apply


class EosKudaTatami:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("MODEL", "EOS_KUDA_CALLS")
    FUNCTION = "patch"
    CATEGORY = "Eos/Tatami"

    @classmethod
    def IS_CHANGED(cls, model):
        # Each prompt needs its own counters even for a cached LoRA. A failed
        # or cancelled sampling pass must never satisfy a later check.
        return float("nan")

    def patch(self, model):
        patched = model.clone()
        blocks = patched.get_model_object("diffusion_model").transformer_blocks
        calls = {"modulate": 0, "gate": 0}
        for i, block in enumerate(blocks):
            if block.__class__.__name__ != "QwenImageTransformerBlock":
                raise TypeError("EosKudaTatami requires Qwen-Image transformer blocks")
            for method, wrapper in (("_modulate", _modulate), ("_apply_gate", _gate)):
                path = f"diffusion_model.transformer_blocks.{i}.{method}"
                patched.add_object_patch(path, wrapper(patched.get_model_object(path), calls))
        return patched, calls


class EosKudaTatamiCheck:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "calls": ("EOS_KUDA_CALLS",)}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "check"
    CATEGORY = "Eos/Tatami"

    def check(self, samples, calls):
        if not calls["modulate"] or not calls["gate"]:
            raise RuntimeError("Missing Kuda modulation or gate calls. Use Linux CUDA SM80+ or omit --kuda.")
        return {"ui": {k: [n] for k, n in calls.items()}, "result": (samples,)}


NODE_CLASS_MAPPINGS = {"EosKudaTatami": EosKudaTatami, "EosKudaTatamiCheck": EosKudaTatamiCheck}
