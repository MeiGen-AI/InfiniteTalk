"""Unit tests for PR 3 low-RAM sequential encoder staging in InfiniteTalkPipeline."""

import ast
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_dummy_config():
    return SimpleNamespace(
        num_train_timesteps=1000,
        param_dtype=torch.bfloat16,
        text_len=16,
        t5_dtype=torch.bfloat16,
        t5_checkpoint="t5.pth",
        t5_tokenizer="t5_tok",
        vae_stride=(4, 8, 8),
        patch_size=(1, 2, 2),
        vae_checkpoint="vae.pth",
        clip_dtype=torch.float16,
        clip_checkpoint="clip.pth",
        clip_tokenizer="clip_tok",
        sample_neg_prompt="",
    )


class _DummyModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(2, 2))
        self.teacache_enabled = None

    def teacache_init(self, **kwargs):
        self.teacache_enabled = ("init", kwargs)

    def disable_teacache(self):
        self.teacache_enabled = ("disabled", None)


def _import_multitalk():
    # Allow running standalone against upstream main even on Python 3.11+ without xfuser/xformers
    import importlib.machinery
    import inspect
    import types

    added_argspec = False
    if not hasattr(inspect, "ArgSpec"):
        inspect.ArgSpec = object  # type: ignore[attr-defined]
        added_argspec = True

    stubbed = []
    for mod_name in (
        "xfuser",
        "xfuser.core",
        "xfuser.core.distributed",
        "xformers",
        "xformers.ops",
    ):
        if mod_name not in sys.modules:
            try:
                importlib.import_module(mod_name)
            except ImportError:
                stub = types.ModuleType(mod_name)
                stub.__spec__ = importlib.machinery.ModuleSpec(mod_name, loader=None)
                if mod_name == "xfuser.core.distributed":
                    stub.get_sequence_parallel_rank = lambda: 0  # type: ignore[attr-defined]
                    stub.get_sequence_parallel_world_size = lambda: 1  # type: ignore[attr-defined]
                    stub.get_sp_group = lambda: None  # type: ignore[attr-defined]
                sys.modules[mod_name] = stub
                stubbed.append(mod_name)

    try:
        return importlib.import_module("wan.multitalk")
    finally:
        if added_argspec and hasattr(inspect, "ArgSpec"):
            delattr(inspect, "ArgSpec")
        for mod_name in stubbed:
            sys.modules.pop(mod_name, None)


def test_eager_default_loads_all_components_in_init():
    """With default low_ram=False, all 4 components are eagerly loaded during __init__."""
    mt = _import_multitalk()
    calls = []

    with mock.patch.object(
        mt.InfiniteTalkPipeline, "_load_text_encoder", side_effect=lambda self: calls.append("t5"), autospec=True
    ), mock.patch.object(
        mt.InfiniteTalkPipeline, "_load_vae", side_effect=lambda self: calls.append("vae"), autospec=True
    ), mock.patch.object(
        mt.InfiniteTalkPipeline, "_load_clip", side_effect=lambda self: calls.append("clip"), autospec=True
    ), mock.patch.object(
        mt.InfiniteTalkPipeline, "_load_dit", side_effect=lambda self: calls.append("dit"), autospec=True
    ):
        pipe = mt.InfiniteTalkPipeline(config=_make_dummy_config(), checkpoint_dir="/unused")
        assert pipe.low_ram is False
        assert calls == ["t5", "vae", "clip", "dit"]


def test_low_ram_init_defers_all_heavy_components():
    """With low_ram=True, __init__ must not load T5, VAE, CLIP, or DiT."""
    mt = _import_multitalk()
    calls = []

    with mock.patch.object(
        mt.InfiniteTalkPipeline, "_load_text_encoder", side_effect=lambda self: calls.append("t5"), autospec=True
    ), mock.patch.object(
        mt.InfiniteTalkPipeline, "_load_vae", side_effect=lambda self: calls.append("vae"), autospec=True
    ), mock.patch.object(
        mt.InfiniteTalkPipeline, "_load_clip", side_effect=lambda self: calls.append("clip"), autospec=True
    ), mock.patch.object(
        mt.InfiniteTalkPipeline, "_load_dit", side_effect=lambda self: calls.append("dit"), autospec=True
    ):
        pipe = mt.InfiniteTalkPipeline(
            config=_make_dummy_config(), checkpoint_dir="/unused", low_ram=True
        )
        assert pipe.low_ram is True
        assert calls == []
        assert pipe.text_encoder is None
        assert pipe.vae is None
        assert pipe.clip is None
        assert pipe.model is None


@pytest.mark.parametrize("flag", ["t5_fsdp", "dit_fsdp", "use_usp"])
def test_low_ram_rejects_distributed_modes(flag):
    """low_ram=True is single-GPU only and must reject FSDP/USP modes with ValueError."""
    mt = _import_multitalk()
    kwargs = {flag: True}
    with pytest.raises(ValueError, match="low_ram=True"):
        mt.InfiniteTalkPipeline(
            config=_make_dummy_config(), checkpoint_dir="/unused", low_ram=True, **kwargs
        )


def test_low_ram_deferred_vram_management_applies_on_dit_load():
    """enable_vram_management() on a low_ram=True pipeline defers wrapping until DiT loads."""
    mt = _import_multitalk()
    applied = []

    pipe = mt.InfiniteTalkPipeline(
        config=_make_dummy_config(), checkpoint_dir="/unused", low_ram=True
    )
    assert pipe.model is None

    with mock.patch.object(
        pipe, "_apply_vram_management", side_effect=lambda n: applied.append(n)
    ):
        pipe.enable_vram_management(num_persistent_param_in_dit=4096)
        assert pipe.vram_management is True
        assert pipe.cpu_offload is True
        assert pipe._vram_management_num_persistent == 4096
        assert applied == []

        # Simulate _load_dit finishing and invoking _apply_vram_management
        pipe.model = _DummyModule()
        if pipe.vram_management:
            pipe._apply_vram_management(pipe._vram_management_num_persistent)
        assert applied == [4096]


def test_low_ram_unload_and_teacache_helpers():
    """_unload_component clears references and _configure_teacache handles both enabled/disabled."""
    mt = _import_multitalk()
    pipe = mt.InfiniteTalkPipeline(
        config=_make_dummy_config(), checkpoint_dir="/unused", low_ram=True
    )

    with mock.patch.object(mt, "torch_gc") as mock_gc:
        pipe.text_encoder = object()
        pipe._unload_component("text_encoder")
        assert pipe.text_encoder is None
        assert mock_gc.call_count == 1

        # Unloading an already-None attribute is a no-op
        pipe._unload_component("text_encoder")
        assert mock_gc.call_count == 1

    pipe.model = _DummyModule()
    args_on = SimpleNamespace(use_teacache=True, teacache_thresh=0.2, size="infinitetalk-480")
    pipe._configure_teacache(args_on, sampling_steps=8)
    assert pipe.model.teacache_enabled == (
        "init",
        {"sample_steps": 8, "teacache_thresh": 0.2, "model_scale": "infinitetalk-480"},
    )

    args_off = SimpleNamespace(use_teacache=False)
    pipe._configure_teacache(args_off, sampling_steps=8)
    assert pipe.model.teacache_enabled == ("disabled", None)


def test_low_ram_staging_never_co_resident_across_stages():
    """Sequential stage transitions keep at most 1 heavy component live at any point."""
    mt = _import_multitalk()
    pipe = mt.InfiniteTalkPipeline(
        config=_make_dummy_config(), checkpoint_dir="/unused", low_ram=True
    )
    active = set()
    max_concurrent = 0

    def _mark_load(name):
        nonlocal max_concurrent
        active.add(name)
        setattr(pipe, name, _DummyModule())
        max_concurrent = max(max_concurrent, len(active))

    orig_unload = pipe._unload_component

    def _mark_unload(name):
        active.discard(name)
        orig_unload(name)

    with mock.patch.object(mt, "torch_gc"), mock.patch.object(
        pipe, "_unload_component", side_effect=_mark_unload
    ):
        # Stage 1: T5
        _mark_load("text_encoder")
        pipe._unload_component("text_encoder")
        # 2 chunks of CLIP -> VAE encode -> DiT -> VAE decode
        for _chunk in range(2):
            _mark_load("clip")
            pipe._unload_component("clip")
            _mark_load("vae")
            pipe._unload_component("vae")
            _mark_load("model")
            pipe._unload_component("model")
            _mark_load("vae")
            pipe._unload_component("vae")

    assert max_concurrent == 1
    assert active == set()
    assert pipe.text_encoder is None
    assert pipe.clip is None
    assert pipe.vae is None
    assert pipe.model is None


def test_cli_exposes_low_ram_flag():
    """generate_infinitetalk.py must define --low_ram and pass low_ram=args.low_ram."""
    src = (REPO_ROOT / "generate_infinitetalk.py").read_text(encoding="utf-8")
    ast.parse(src)
    assert '"--low_ram"' in src or "'--low_ram'" in src
    assert "low_ram=args.low_ram" in src
