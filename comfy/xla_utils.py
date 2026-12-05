"""
PyTorch/XLA (Google TPU) support for ComfyUI.

Everything XLA-specific lives here so the hooks in the rest of ComfyUI stay
small and easy to carry across upstream merges.

Modes:
  --xla        one XLA device (a single TPU chip).
  --xla-spmd   all local chips as one SPMD device. Diffusion model inputs are
               sharded on the batch dimension (data parallel) when the batch
               divides evenly by the chip count; --xla-shard-weights also
               shards the weights (FSDP style), so models bigger than one chip
               can run once loaded.

PyTorch/XLA records operations lazily and compiles them into graphs. ComfyUI
must cut the graph once per sampling step (mark_step) or the graph grows
without bound. Every new input shape (resolution, batch size, model) means a
new compilation, so the first run of a workflow is slow and later runs reuse
the compiled graphs (persisted in the compilation cache).
"""

from __future__ import annotations

import logging
import os
import tempfile

import torch

from comfy.cli_args import args

ENABLED = bool(args.xla or args.xla_spmd)
SPMD = bool(args.xla_spmd)
SHARD_WEIGHTS = bool(args.xla_shard_weights and SPMD)

DEFAULT_CHIP_MEMORY_GB = 16.0  # TPU v5e (Kaggle TPU v5e-8) has 16 GB HBM per chip.

torch_xla = None
xm = None
xr = None
xs = None
_mesh = None
_num_devices = 1
_device = None
_compiles_at_prompt_start = 0


def _warn_unused_flags():
    if args.xla_shard_weights and not SPMD:
        logging.warning("--xla-shard-weights only has an effect together with --xla-spmd; ignoring it.")


def init():
    """Import PyTorch/XLA and set up the runtime. Called once from model_management at import time."""
    global torch_xla, xm, xr, xs, _mesh, _num_devices
    _warn_unused_flags()
    if not ENABLED:
        return

    os.environ.setdefault("PJRT_DEVICE", "TPU")

    try:
        import torch_xla as _torch_xla
        import torch_xla.core.xla_model as _xm
        from torch_xla import runtime as _xr
    except ImportError as e:
        raise ImportError(
            "--xla/--xla-spmd needs PyTorch/XLA. Install a matching pair, for example:\n"
            "  pip install torch==2.9.0 'torch_xla[tpu]==2.9.0'\n"
            "See README_TPU.md."
        ) from e

    torch_xla, xm, xr = _torch_xla, _xm, _xr

    cache_dir = args.xla_cache_dir
    if cache_dir is None:
        cache_dir = os.path.join(tempfile.gettempdir(), "comfyui_xla_cache")
    if cache_dir.lower() != "none":
        try:
            os.makedirs(cache_dir, exist_ok=True)
            xr.initialize_cache(cache_dir, readonly=False)
            logging.info("XLA compilation cache: {}".format(cache_dir))
        except Exception as e:
            logging.warning("Could not enable the XLA compilation cache ({}): {}".format(cache_dir, e))

    if SPMD:
        import numpy as np
        import torch_xla.distributed.spmd as _xs
        xs = _xs
        xr.use_spmd()
        _num_devices = xr.global_runtime_device_count()
        # One mesh axis; batch (and, with --xla-shard-weights, weights) are split on it.
        _mesh = xs.Mesh(np.arange(_num_devices), (_num_devices, 1), ("fsdp", "model"))
        xs.set_global_mesh(_mesh)
        logging.info("Using XLA SPMD over {} devices{}".format(_num_devices, ", weights sharded" if SHARD_WEIGHTS else ""))
    else:
        logging.info("Using XLA device")


def device():
    global _device
    if _device is None:
        _device = torch_xla.device()
    return _device


def is_xla_device(dev) -> bool:
    return getattr(dev, "type", None) == "xla"


def device_count() -> int:
    return _num_devices


def mark_step():
    """Cut the lazy graph and launch it on the device."""
    if ENABLED:
        torch_xla.sync()


def wait():
    """Block until all queued device work is done."""
    if not ENABLED:
        return
    mark_step()
    xm.wait_device_ops()


def _query_memory(dev):
    """Return (bytes_used, bytes_total) for one device, or None if it cannot be queried."""
    candidates = [lambda: xm.get_memory_info(dev)]
    if SPMD:
        # The SPMD virtual device may not report memory; ask a physical chip instead.
        candidates.append(lambda: torch_xla._XLAC._xla_memory_info("TPU:0"))
    for get in candidates:
        try:
            info = get()
        except Exception:
            continue
        return int(info["bytes_used"]), int(info["bytes_limit"])
    return None


_memory_warning_shown = False


def memory_info(dev):
    """(bytes_used, bytes_total) as ComfyUI should see the XLA device."""
    global _memory_warning_shown
    if args.xla_vram_gb is not None:
        used, total = 0, int(args.xla_vram_gb * 1024 ** 3)
        q = _query_memory(dev)
        if q is not None:
            used = q[0]
    else:
        q = _query_memory(dev)
        if q is None:
            if not _memory_warning_shown:
                logging.warning("Could not query XLA device memory; assuming {} GB per device. Use --xla-vram-gb to override.".format(DEFAULT_CHIP_MEMORY_GB))
                _memory_warning_shown = True
            used, total = 0, int(DEFAULT_CHIP_MEMORY_GB * 1024 ** 3)
        else:
            used, total = q

    if SHARD_WEIGHTS:
        # Weights are spread over all chips, so roughly n times more fits.
        used *= _num_devices
        total *= _num_devices
    return used, total


def is_oom(e) -> bool:
    if not ENABLED:
        return False
    msg = str(e)
    return "RESOURCE_EXHAUSTED" in msg or "Out of memory" in msg or "out of memory" in msg


# ---------------------------------------------------------------------------
# SPMD model preparation
# ---------------------------------------------------------------------------

def _has_sharding(t) -> bool:
    try:
        return bool(torch_xla._XLAC._get_xla_sharding_spec(t))
    except Exception:
        return False


def _shard_weights(module):
    n = _num_devices
    for p in module.parameters():
        if not is_xla_device(p.device) or p.ndim < 2 or _has_sharding(p):
            continue
        spec = [None] * p.ndim
        for d in range(p.ndim):
            if p.shape[d] >= n and p.shape[d] % n == 0:
                spec[d] = "fsdp"
                break
        else:
            continue
        xs.mark_sharding(p, _mesh, tuple(spec))


def _batch_shard_pre_hook(module, hook_args, hook_kwargs):
    if not hook_args:
        return None
    x = hook_args[0]
    if isinstance(x, torch.Tensor) and is_xla_device(x.device) and x.ndim >= 1:
        if x.shape[0] % _num_devices == 0:
            xs.mark_sharding(x, _mesh, ("fsdp",) + (None,) * (x.ndim - 1))
    return None


def prepare_diffusion_model(model_patcher):
    """Called before sampling. In SPMD mode, annotate the diffusion model for sharding."""
    if not SPMD or _num_devices <= 1:
        return
    try:
        dm = model_patcher.model.diffusion_model
    except AttributeError:
        return
    if not getattr(dm, "_comfy_xla_batch_hook", False):
        dm.register_forward_pre_hook(_batch_shard_pre_hook, with_kwargs=True)
        dm._comfy_xla_batch_hook = True
    if SHARD_WEIGHTS:
        # Re-checked every time: weights reloaded onto the device are new tensors.
        _shard_weights(dm)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def _compile_count() -> int:
    try:
        import torch_xla.debug.metrics as met
        data = met.metric_data("CompileTime")
        return int(data[0]) if data else 0
    except Exception:
        return 0


def prompt_started():
    global _compiles_at_prompt_start
    if ENABLED:
        _compiles_at_prompt_start = _compile_count()


def prompt_finished():
    if not ENABLED:
        return
    n = _compile_count() - _compiles_at_prompt_start
    if n > 0:
        logging.info("XLA: compiled {} new graph(s) for this prompt. Re-running with the same settings and resolution reuses them.".format(n))
    if args.xla_debug_metrics:
        try:
            import torch_xla.debug.metrics as met
            logging.info("XLA metrics:\n{}".format(met.short_metrics_report()))
        except Exception as e:
            logging.warning("Could not get XLA metrics: {}".format(e))
