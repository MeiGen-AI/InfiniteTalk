"""Unit tests for PR 2 compatibility & crash fixes (Python 3.11+, optional xformers/xfuser,
PyTorch SDPA fallback, transformers >= 4.50 Wav2Vec2, T5 int8->fp8 fallback, audio length filter).
"""

import ast
import builtins
import importlib
import json
import os
import sys
import types
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _devices():
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))
    return devs


def test_multitalk_has_no_argspec_import():
    """Python 3.11 removed inspect.ArgSpec; wan/multitalk.py must not import it."""
    src = (REPO_ROOT / "wan" / "multitalk.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "inspect":
            imported = [alias.name for alias in node.names]
            assert "ArgSpec" not in imported


def test_multitalk_audio_length_filter_allows_exact_frame_num():
    """Exact frame_num audio embeddings (e.g. 81 frames for frame_num=81) must not be rejected."""
    src = (REPO_ROOT / "wan" / "multitalk.py").read_text(encoding="utf-8")
    assert "if full_audio_emb.shape[0] < frame_num:" in src
    assert "if full_audio_emb.shape[0] <= frame_num:" not in src
    assert "Aduio file not exists" not in src


def test_optional_xfuser_and_xformers_imports_in_attention_and_utils():
    """wan.modules.attention and wan.utils.multitalk_utils must import cleanly without xfuser/xformers."""
    real_import = builtins.__import__

    def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "xfuser" or name.startswith("xfuser.") or name == "xformers" or name.startswith("xformers."):
            raise ImportError(f"Blocked optional dependency: {name}")
        return real_import(name, globals, locals, fromlist, level)

    saved = {}
    for mod_name in list(sys.modules):
        if (
            mod_name in ("wan.modules.attention", "wan.utils.multitalk_utils")
            or mod_name == "xfuser"
            or mod_name.startswith("xfuser.")
            or mod_name == "xformers"
            or mod_name.startswith("xformers.")
        ):
            saved[mod_name] = sys.modules.pop(mod_name)

    try:
        with mock.patch("builtins.__import__", side_effect=blocked_import):
            utils_mod = importlib.import_module("wan.utils.multitalk_utils")
            attn_mod = importlib.import_module("wan.modules.attention")
            assert attn_mod.XFORMERS_AVAILABLE is False
            with pytest.raises(ImportError, match="xfuser"):
                utils_mod.get_sp_group()
            with pytest.raises(ImportError, match="xfuser"):
                attn_mod.get_sequence_parallel_world_size()
    finally:
        for mod_name in ("wan.modules.attention", "wan.utils.multitalk_utils"):
            sys.modules.pop(mod_name, None)
        sys.modules.update(saved)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_flash_attention_sdpa_fallback_equivalence(device, dtype, causal):
    """flash_attention() falls back cleanly to PyTorch SDPA when flash_attn is unavailable."""
    attn_mod = importlib.import_module("wan.modules.attention")
    torch.manual_seed(0)
    b, lq, lk, h, d = 2, 16, 16, 4, 32
    q = torch.randn(b, lq, h, d, device=device, dtype=dtype)
    k = torch.randn(b, lk, h, d, device=device, dtype=dtype)
    v = torch.randn(b, lk, h, d, device=device, dtype=dtype)

    with mock.patch.object(attn_mod, "FLASH_ATTN_2_AVAILABLE", False), mock.patch.object(
        attn_mod, "FLASH_ATTN_3_AVAILABLE", False
    ):
        out = attn_mod.flash_attention(
            q, k, v, q_scale=0.5, softmax_scale=0.25, causal=causal, dtype=torch.bfloat16, version=2
        )

    assert out.shape == (b, lq, h, d)
    assert out.dtype == dtype
    assert out.device.type == device.type

    # Compare against reference SDPA
    q_ref = (q * 0.5)
    if device.type == "cuda" and dtype == torch.float32:
        q_ref = q_ref.to(torch.bfloat16)
        k_ref = k.to(torch.bfloat16)
        v_ref = v.to(torch.bfloat16)
    else:
        k_ref, v_ref = k, v
    expected = (
        F.scaled_dot_product_attention(
            q_ref.transpose(1, 2),
            k_ref.transpose(1, 2),
            v_ref.transpose(1, 2),
            is_causal=causal,
            scale=0.25,
        )
        .transpose(1, 2)
        .to(dtype)
    )
    atol = 1e-2 if dtype == torch.bfloat16 or device.type == "cuda" else 1e-5
    assert torch.allclose(out, expected, atol=atol, rtol=atol)


@pytest.mark.parametrize("device", _devices())
def test_single_stream_attention_sdpa_fallback(device):
    """SingleStreamAttention and SingleStreamMutiAttention run cleanly without xformers."""
    attn_mod = importlib.import_module("wan.modules.attention")
    torch.manual_seed(1)

    with mock.patch.object(attn_mod, "XFORMERS_AVAILABLE", False), mock.patch.object(
        attn_mod, "_xformers_ops", None
    ):
        # Single-speaker SingleStreamAttention
        mod = attn_mod.SingleStreamAttention(
            dim=64,
            encoder_hidden_states_dim=32,
            num_heads=4,
            qkv_bias=True,
            qk_norm=False,
            norm_layer=torch.nn.LayerNorm,
        ).to(device)
        x = torch.randn(1, 2 * 4, 64, device=device)
        enc = torch.randn(2, 6, 32, device=device)
        out = mod(x, enc, shape=(2, 2, 2), enable_sp=False)
        assert out.shape == x.shape
        assert torch.isfinite(out).all()

        # Multi-speaker SingleStreamMutiAttention
        multi = attn_mod.SingleStreamMutiAttention(
            dim=64,
            encoder_hidden_states_dim=32,
            num_heads=4,
            qkv_bias=True,
            qk_norm=False,
            norm_layer=torch.nn.LayerNorm,
        ).to(device)
        enc_multi = torch.randn(1, 2, 6, 32, device=device)
        ref_map = torch.rand(3, 2 * 4, device=device)
        out_multi = multi(x, enc_multi, shape=(2, 2, 2), x_ref_attn_map=ref_map, human_num=2)
        assert out_multi.shape == x.shape
        assert torch.isfinite(out_multi).all()

        # Calling _memory_efficient_attention with attn_bias != None without xformers raises ImportError
        with pytest.raises(ImportError, match="xformers"):
            attn_mod._memory_efficient_attention(
                torch.randn(1, 4, 2, 8, device=device),
                torch.randn(1, 4, 2, 8, device=device),
                torch.randn(1, 4, 2, 8, device=device),
                attn_bias=object(),
            )


def test_t5_int8_falls_back_to_fp8_when_int8_checkpoint_missing(tmp_path):
    """T5EncoderModel falls back to t5_fp8.safetensors when quant='int8' weights are absent."""
    t5_mod = importlib.import_module("wan.modules.t5")

    fp8_weights = tmp_path / "t5_fp8.safetensors"
    fp8_map = tmp_path / "t5_map_fp8.json"
    fp8_weights.write_bytes(b"stub")
    fp8_map.write_text(json.dumps({"layer": "fp8"}), encoding="utf-8")

    loaded_paths = []

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(2, 2)

    def fake_load_file(path):
        loaded_paths.append(str(path))
        return {}

    with mock.patch.object(t5_mod, "umt5_xxl", return_value=DummyModel()), mock.patch.object(
        t5_mod, "load_file", side_effect=fake_load_file
    ), mock.patch.object(t5_mod, "requantize") as mock_req, mock.patch.object(
        t5_mod, "HuggingfaceTokenizer", return_value=object()
    ):
        t5_mod.T5EncoderModel(
            text_len=16,
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
            checkpoint_path="unused.pth",
            tokenizer_path="unused_tok",
            quant="int8",
            quant_dir=str(tmp_path),
        )

    assert loaded_paths == [str(fp8_weights)]
    assert mock_req.call_count == 1
    assert mock_req.call_args[0][2] == {"layer": "fp8"}


def test_t5_int8_prefers_int8_when_present(tmp_path):
    """When t5_int8.safetensors and t5_map_int8.json exist, T5EncoderModel uses them."""
    t5_mod = importlib.import_module("wan.modules.t5")

    for tag in ("int8", "fp8"):
        (tmp_path / f"t5_{tag}.safetensors").write_bytes(b"stub")
        (tmp_path / f"t5_map_{tag}.json").write_text(json.dumps({"tag": tag}), encoding="utf-8")

    loaded_paths = []

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(2, 2)

    with mock.patch.object(t5_mod, "umt5_xxl", return_value=DummyModel()), mock.patch.object(
        t5_mod, "load_file", side_effect=lambda p: (loaded_paths.append(str(p)) or {})
    ), mock.patch.object(t5_mod, "requantize") as mock_req, mock.patch.object(
        t5_mod, "HuggingfaceTokenizer", return_value=object()
    ):
        t5_mod.T5EncoderModel(
            text_len=16,
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
            checkpoint_path="unused.pth",
            tokenizer_path="unused_tok",
            quant="int8",
            quant_dir=str(tmp_path),
        )

    assert loaded_paths == [str(tmp_path / "t5_int8.safetensors")]
    assert mock_req.call_args[0][2] == {"tag": "int8"}


def test_wav2vec2_sdpa_guard_and_eager_default():
    """Wav2Vec2Model defaults to eager attention and does not mutate output_attentions under SDPA."""
    src = (REPO_ROOT / "src" / "audio_analysis" / "wav2vec2.py").read_text(encoding="utf-8")
    assert 'attn_implementation="eager"' in src
    assert 'getattr(self.config, "_attn_implementation", "eager") == "eager"' in src

    # Verify custom_init in both CLI and Gradio entrypoints passes attn_implementation="eager"
    for entry in ("generate_infinitetalk.py", "app.py"):
        entry_src = (REPO_ROOT / entry).read_text(encoding="utf-8")
        assert 'attn_implementation="eager"' in entry_src
