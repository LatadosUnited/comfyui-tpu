"""Checks the --tpu / --xla / --xla-spmd hooks against fake torch_tpu and torch_xla packages.

Real PyTorch/XLA only runs on Linux with TPUs, so these tests verify the
wiring (device selection, dtypes, memory accounting, graph cuts, SPMD
annotations) without any XLA computation. Each scenario runs in a fresh
interpreter because ComfyUI parses its command line at import time.
"""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

FAKE_FILES = {
    # Fake TorchTPU: renames PrivateUse1 to "tpu" so torch.device("tpu") parses; no real kernels.
    "torch_tpu/__init__.py": """
        import types, torch
        torch.utils.rename_privateuse1_backend("tpu")
        mod = types.ModuleType("torch.tpu")
        class _Props:
            name = "TPU v5 lite"
            hbm_bytes_per_device = 16 << 30
        mod.get_device_properties = lambda device=None: _Props()
        torch._register_device_module("tpu", mod)
    """,
    "torch_xla/__init__.py": """
        import torch
        from . import _XLAC  # noqa: F401
        sync_calls = 0
        cache_dir = None
        def device():
            return torch.device("xla", 0)
        def sync():
            global sync_calls
            sync_calls += 1
    """,
    "torch_xla/_XLAC.py": """
        def _get_xla_sharding_spec(t):
            return getattr(t, "_fake_spec", "")
        def _xla_memory_info(name):
            return {"bytes_used": 2 << 30, "bytes_limit": 16 << 30}
    """,
    "torch_xla/core/__init__.py": "",
    "torch_xla/core/xla_model.py": """
        import os
        wait_calls = 0
        def get_memory_info(dev):
            if os.environ.get("FAKE_XLA_NO_MEMINFO"):
                raise RuntimeError("not supported")
            return {"bytes_used": 1 << 30, "bytes_limit": 16 << 30, "peak_bytes_used": 1 << 30}
        def wait_device_ops():
            global wait_calls
            wait_calls += 1
        def mark_step():
            import torch_xla
            torch_xla.sync()
    """,
    "torch_xla/runtime.py": """
        import torch_xla
        spmd = False
        def initialize_cache(path, readonly=False):
            torch_xla.cache_dir = path
        def use_spmd():
            global spmd
            spmd = True
        def global_runtime_device_count():
            return 8
    """,
    "torch_xla/distributed/__init__.py": "",
    "torch_xla/distributed/spmd.py": """
        calls = []
        global_mesh = None
        class Mesh:
            def __init__(self, ids, shape, names):
                self.ids, self.shape, self.names = list(ids), shape, names
        def set_global_mesh(m):
            global global_mesh
            global_mesh = m
        def mark_sharding(t, mesh, spec):
            calls.append((tuple(t.shape), tuple(spec)))
            t._fake_spec = str(spec)
    """,
    "torch_xla/debug/__init__.py": "",
    "torch_xla/debug/metrics.py": """
        def metric_data(name):
            return (3, 0, [])
        def short_metrics_report():
            return "fake report"
    """,
}

PRELUDE = """
import sys
import comfy.options
comfy.options.enable_args_parsing()
sys.argv = ["main.py"] + {argv!r}
import comfy.cli_args  # applies TorchTPU environment settings before torch loads
import torch
import torch_xla
import comfy.model_management as mm
import comfy.xla_utils as xu
"""


@pytest.fixture(scope="module")
def fake_xla(tmp_path_factory):
    root = tmp_path_factory.mktemp("fake_xla")
    for rel, body in FAKE_FILES.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(textwrap.dedent(body))
    return root


def run(fake_xla, argv, body, env_extra=None):
    code = PRELUDE.format(argv=argv) + textwrap.dedent(body) + "\nprint('SCENARIO_OK')\n"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(fake_xla), str(REPO)])
    env.update(env_extra or {})
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert "SCENARIO_OK" in r.stdout, "stdout:\n{}\nstderr:\n{}".format(r.stdout, r.stderr[-4000:])
    return r


def test_without_xla_flag_nothing_changes(fake_xla):
    run(fake_xla, ["--cpu"], """
        assert not xu.ENABLED
        assert not mm.xla_mode()
        assert mm.get_torch_device().type == "cpu"
        assert torch_xla.cache_dir is None
        xu.mark_step()  # no-op when disabled
        assert torch_xla.sync_calls == 0
    """)


def test_single_device(fake_xla, tmp_path):
    cache = str(tmp_path / "cache")
    run(fake_xla, ["--xla", "--xla-cache-dir", cache], f"""
        dev = mm.get_torch_device()
        assert mm.xla_mode() and dev.type == "xla"
        assert torch_xla.cache_dir == {cache!r}
        assert mm.vram_state == mm.VRAMState.NORMAL_VRAM
        assert mm.ENABLE_PYTORCH_ATTENTION

        # dtypes: bf16 everywhere, no fp16 / fp8 / int8 compute
        assert mm.should_use_bf16(dev) and not mm.should_use_fp16(dev)
        assert not mm.supports_fp8_compute(dev)
        assert mm.text_encoder_dtype(dev) == torch.bfloat16
        assert mm.lora_compute_dtype(dev) == torch.bfloat16
        assert mm.unet_dtype(dev, model_params=2_600_000_000) == torch.bfloat16
        assert mm.text_encoder_device() == dev
        assert not mm.device_supports_non_blocking(dev)

        # memory comes from xm.get_memory_info
        assert mm.get_total_memory(dev) == 16 << 30
        assert mm.get_free_memory(dev) == 15 << 30

        assert mm.is_oom(RuntimeError("RESOURCE_EXHAUSTED: Error allocating device buffer"))
        assert not mm.is_oom(RuntimeError("some other error"))

        import torch_xla.core.xla_model as xm
        mm.synchronize()
        assert xm.wait_calls == 1 and torch_xla.sync_calls >= 1

        # one graph cut per model evaluation
        import comfy.samplers
        class Inner:
            def __call__(self, x, sigma, model_options=None, seed=None):
                return x * 2
        k = comfy.samplers.KSamplerX0Inpaint(Inner(), None)
        n = torch_xla.sync_calls
        out = k(torch.ones(2), torch.ones(1), None)
        assert torch_xla.sync_calls == n + 1 and torch.equal(out, torch.full((2,), 2.0))

        assert "PyTorch/XLA" in mm.get_torch_device_name(dev)
    """)


def test_memory_fallback_and_override(fake_xla):
    run(fake_xla, ["--xla"], """
        assert mm.get_total_memory(mm.get_torch_device()) == int(16 * 1024 ** 3)
    """, env_extra={"FAKE_XLA_NO_MEMINFO": "1"})
    run(fake_xla, ["--xla", "--xla-vram-gb", "32"], """
        assert mm.get_total_memory(mm.get_torch_device()) == 32 * 1024 ** 3
    """)


def test_spmd_data_parallel_and_weight_sharding(fake_xla):
    run(fake_xla, ["--xla-spmd", "--xla-shard-weights"], """
        import torch_xla.runtime as xr
        import torch_xla.distributed.spmd as xs
        assert xr.spmd and xu.device_count() == 8
        assert xs.global_mesh.shape == (8, 1) and xs.global_mesh.names == ("fsdp", "model")

        # sharded weights: memory scales with chip count (from the physical chip query fallback)
        dev = mm.get_torch_device()
        assert mm.get_total_memory(dev) == 8 * (16 << 30)

        xu.is_xla_device = lambda d: True  # CPU tensors stand in for XLA tensors here

        class DM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(16, 24)   # weight (24, 16): dim0 divisible by 8
                self.b = torch.nn.Linear(10, 6)    # weight (6, 10): nothing divisible, stays replicated
            def forward(self, x, t, context=None):
                return x
        class Patcher:
            class model:
                diffusion_model = DM()
        p = Patcher()
        xu.prepare_diffusion_model(p)
        xu.prepare_diffusion_model(p)  # second call must not re-shard or add a second hook
        weight_calls = [c for c in xs.calls]
        assert weight_calls == [((24, 16), ("fsdp", None))], weight_calls

        xs.calls.clear()
        p.model.diffusion_model(torch.zeros(8, 4, 2, 2), torch.zeros(8))
        p.model.diffusion_model(torch.zeros(2, 4, 2, 2), torch.zeros(2))  # 2 % 8 != 0 -> replicated
        assert xs.calls == [((8, 4, 2, 2), ("fsdp", None, None, None))], xs.calls

        xu.prompt_started(); xu.prompt_finished()
    """)


def test_dynamic_vram_disabled_under_xla(fake_xla):
    run(fake_xla, ["--xla"], """
        from comfy.cli_args import enables_dynamic_vram
        assert not enables_dynamic_vram()
    """)


def test_missing_torch_xla_gives_clear_error(tmp_path):
    code = PRELUDE.format(argv=["--xla"]).replace("import torch_xla\n", "")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO)
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0
    assert "needs PyTorch/XLA" in r.stderr, r.stderr[-2000:]


def test_torch_tpu_backend(fake_xla, tmp_path):
    run(fake_xla, ["--tpu", "--tpu-device", "3", "--tpu-fuse", "--tpu-cache-dir", str(tmp_path)], f"""
        import os
        assert os.environ["TPU_VISIBLE_DEVICES"] == "3" and os.environ["TPU_PROCESS_PORT"] == "8479"
        assert os.environ["TORCH_TPU_DEFER_AND_FUSE"] == "1"
        assert os.environ["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"] == {str(tmp_path)!r}

        dev = mm.get_torch_device()
        assert mm.torch_tpu_mode() and mm.tpu_mode() and not mm.xla_mode()
        assert dev == torch.device("tpu", 0)
        assert mm.vram_state == mm.VRAMState.NORMAL_VRAM
        assert mm.ENABLE_PYTORCH_ATTENTION
        assert mm.should_use_bf16(dev) and not mm.should_use_fp16(dev)
        assert mm.unet_dtype(dev, model_params=2_600_000_000) == torch.bfloat16
        assert mm.text_encoder_dtype(dev) == torch.bfloat16 and mm.text_encoder_device() == dev
        assert not mm.device_supports_non_blocking(dev)
        assert "TPU v5 lite" in mm.get_torch_device_name(dev)

        # HBM size from device properties; free memory estimated from loaded models
        assert mm.get_total_memory(dev) == 16 << 30
        assert mm.get_free_memory(dev) == 16 << 30
        class FakeLoaded:
            device = dev
            def model_loaded_memory(self):
                return 5 << 30
        mm.current_loaded_models.append(FakeLoaded())
        assert mm.get_free_memory(dev) == 11 << 30
        mm.current_loaded_models.clear()

        assert mm.is_oom(RuntimeError("RESOURCE_EXHAUSTED: out of HBM"))
        assert not xu.ENABLED
        assert torch_xla.cache_dir is None
    """)


def test_tpu_vram_override(fake_xla):
    run(fake_xla, ["--tpu", "--tpu-vram-gb", "95"], """
        assert mm.get_total_memory(mm.get_torch_device()) == 95 * 1024 ** 3
    """)


def test_missing_torch_tpu_gives_clear_error():
    code = PRELUDE.format(argv=["--tpu"]).replace("import torch_xla\n", "")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO)
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0
    assert "needs TorchTPU" in r.stderr, r.stderr[-2000:]
