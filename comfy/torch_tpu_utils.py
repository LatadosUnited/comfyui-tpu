"""
TorchTPU (native PyTorch on Google TPUs, `pip install torch_tpu`) support for ComfyUI.

TorchTPU registers a regular PyTorch device type, "tpu", and runs eagerly like
CUDA does, so ComfyUI needs no graph-cutting here (unlike the PyTorch/XLA path
in comfy/xla_utils.py). What it does not expose (as of torch_tpu 0.3) is a
documented live memory API, so memory use falls back to ComfyUI's own count of
loaded models when torch.accelerator.memory_stats is not implemented.

Environment settings (visible devices, op fusion, compilation cache) are
applied in comfy/cli_args.py, before torch is imported.
"""

from __future__ import annotations

import logging

import torch

from comfy.cli_args import args

ENABLED = bool(args.tpu)

_device = None
_memory_api_works = None


def init():
    if not ENABLED:
        return
    try:
        import torch_tpu  # noqa: F401  (torch usually autoloads it; importing makes a missing install obvious)
    except ImportError as e:
        raise ImportError(
            "--tpu needs TorchTPU (Linux x86-64, Python 3.11+). Install it with:\n"
            "  pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu\n"
            "See README_TPU.md."
        ) from e
    if not hasattr(torch, "tpu"):
        raise RuntimeError("torch_tpu is installed but did not register the 'tpu' device. Check that torch and torch_tpu versions match.")
    try:
        name = torch.tpu.get_device_properties().name
    except Exception:
        name = "TPU"
    logging.info("Using TorchTPU: {}".format(name))


def device():
    global _device
    if _device is None:
        idx = 0
        try:
            idx = torch.accelerator.current_device_index()
        except Exception:
            pass
        _device = torch.device("tpu", idx)
    return _device


def is_tpu_device(dev) -> bool:
    return getattr(dev, "type", None) == "tpu"


def total_memory(dev) -> int:
    if args.tpu_vram_gb is not None:
        return int(args.tpu_vram_gb * 1024 ** 3)
    try:
        return int(torch.tpu.get_device_properties(dev).hbm_bytes_per_device)
    except Exception:
        try:
            return int(torch.tpu.get_device_properties().hbm_bytes_per_device)
        except Exception:
            logging.warning("Could not read TPU HBM size; assuming 16 GB. Use --tpu-vram-gb to override.")
            return 16 * 1024 ** 3


def live_memory(dev):
    """(reserved_bytes, active_bytes) from the device allocator, or None if TorchTPU does not report it."""
    global _memory_api_works
    if _memory_api_works is False:
        return None
    try:
        idx = dev.index if dev.index is not None else 0
        stats = torch.accelerator.memory_stats(idx)
        reserved = int(stats["reserved_bytes.all.current"])
        active = int(stats["active_bytes.all.current"])
    except Exception:
        if _memory_api_works is None:
            logging.info("TorchTPU does not report live memory use; estimating it from the models ComfyUI has loaded.")
        _memory_api_works = False
        return None
    _memory_api_works = True
    return reserved, active


def synchronize():
    if ENABLED:
        torch.accelerator.synchronize()


def empty_cache():
    if not ENABLED:
        return
    try:
        torch.accelerator.empty_cache()
    except Exception:
        pass


def is_oom(e) -> bool:
    if not ENABLED:
        return False
    msg = str(e)
    return "RESOURCE_EXHAUSTED" in msg or "out of memory" in msg.lower()
