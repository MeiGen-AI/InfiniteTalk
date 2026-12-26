"""Unit tests for InfiniteTalk DiT inference optimizations.

Verifies numerical equivalence, dtype preservation, edge cases, and autograd
compatibility for:
  1. Cached fp32/complex64 rope_apply vs. reference fp64/complex128 RoPE.
  2. Exact uniform-mask short-circuit and arbitrary-head-count chunking in
     get_attn_map_with_target vs. reference calculate_x_ref_attn_map.
  3. Activation-dtype DRAM LayerNorm + fused addcmul modulation in
     WanAttentionBlock.forward vs. reference fp32-intermediate forward pass.
"""

import ast
from collections import OrderedDict
import pathlib
import weakref

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_functions_from_source(rel_path: str, names: list[str], extra_globals: dict):
    """Extract top-level defs/assignments without importing heavy optional deps."""
    src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(REPO_ROOT / rel_path))
    wanted = set(names)
    kept = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in wanted:
            kept.append(node)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in wanted:
                    kept.append(node)
                    break
    mod = ast.Module(body=kept, type_ignores=[])
    ns = dict(extra_globals)
    exec(compile(mod, str(REPO_ROOT / rel_path), "exec"), ns)
    return ns


def _get_test_devices():
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    return devices


# ---------------------------------------------------------------------------
# Reference implementations (exact upstream baseline at commit 50aa0a9418)
# ---------------------------------------------------------------------------

def _ref_rope_params(max_seq_len, dim, theta=10000):
    assert dim % 2 == 0
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float64).div(dim)),
    )
    return torch.polar(torch.ones_like(freqs), freqs)


def _ref_rope_apply(x, grid_sizes, freqs):
    s, n, c = x.size(1), x.size(2), x.size(3) // 2
    freqs_split = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs_split[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs_split[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs_split[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(seq_len, 1, -1).to(device=x_i.device)
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        if seq_len < s:
            x_i = torch.cat([x_i, x[i, seq_len:]])
        output.append(x_i)
    return torch.stack(output).float()


def _ref_calculate_x_ref_attn_map(visual_q, ref_k, ref_target_masks, mode="mean"):
    ref_k = ref_k.to(visual_q.dtype).to(visual_q.device)
    scale = 1.0 / visual_q.shape[-1] ** 0.5
    vq = (visual_q * scale).transpose(1, 2)
    rk = ref_k.transpose(1, 2)
    attn = vq @ rk.transpose(-2, -1)
    src = attn.softmax(-1).to(visual_q.dtype)
    masks = ref_target_masks.to(visual_q.dtype).to(visual_q.device)
    outs = []
    for m in masks:
        m4 = m[None, None, None, ...]
        am = (src * m4).sum(-1) / m4.sum()
        am = am.permute(0, 2, 1)
        am = am.mean(-1) if mode == "mean" else am.max(-1)
        outs.append(am)
    return torch.concat(outs, dim=0)


# ---------------------------------------------------------------------------
# Load patched functions directly from repository files
# ---------------------------------------------------------------------------

class _DummyAmp:
    @staticmethod
    def autocast(enabled=True, dtype=None):
        def _dec(fn):
            return fn
        return _dec


_MODEL_NS = _load_functions_from_source(
    "wan/modules/multitalk_model.py",
    ["_ROPE_CACHE_MAXSIZE", "_ROPE_FREQS_CACHE", "rope_apply", "WanLayerNorm"],
    {
        "OrderedDict": OrderedDict,
        "weakref": weakref,
        "torch": torch,
        "nn": nn,
        "F": F,
        "amp": _DummyAmp,
    },
)
patched_rope_apply = _MODEL_NS["rope_apply"]
_ROPE_FREQS_CACHE = _MODEL_NS["_ROPE_FREQS_CACHE"]

_UTILS_NS = _load_functions_from_source(
    "wan/utils/multitalk_utils.py",
    ["get_attn_map_with_target"],
    {"torch": torch},
)
patched_get_attn_map_with_target = _UTILS_NS["get_attn_map_with_target"]


def _load_patched_block_forward():
    src = (REPO_ROOT / "wan/modules/multitalk_model.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "WanAttentionBlock":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "forward":
                    mod = ast.Module(body=[item], type_ignores=[])
                    ns = {"torch": torch, "F": F, "amp": _DummyAmp}
                    exec(compile(mod, "wan/modules/multitalk_model.py", "exec"), ns)
                    return ns["forward"]
    raise RuntimeError("WanAttentionBlock.forward not found")


patched_block_forward = _load_patched_block_forward()


# ---------------------------------------------------------------------------
# 1. RoPE tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _get_test_devices())
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_rope_apply_numerical_equivalence(device, dtype):
    torch.manual_seed(0)
    f, h, w = 5, 6, 8
    seq_len = f * h * w
    n_heads, head_dim = 8, 128

    freqs = torch.cat([
        _ref_rope_params(128, head_dim - 4 * (head_dim // 6)),
        _ref_rope_params(128, 2 * (head_dim // 6)),
        _ref_rope_params(128, 2 * (head_dim // 6)),
    ], dim=1)

    x = torch.randn(1, seq_len, n_heads, head_dim, device=device, dtype=dtype)
    grid_sizes = torch.tensor([[f, h, w]], dtype=torch.long)

    ref = _ref_rope_apply(x, grid_sizes, freqs).to(dtype)
    out = patched_rope_apply(x, grid_sizes, freqs)

    assert out.dtype == dtype
    assert out.device == x.device
    assert out.shape == x.shape

    mae = (out.float() - ref.float()).abs().mean().item()
    cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    if dtype == torch.bfloat16:
        assert mae < 1e-4, f"bf16 RoPE MAE too high: {mae}"
        assert cos > 0.99998
    else:
        assert mae < 1e-6, f"fp32 RoPE MAE too high: {mae}"
        assert cos > 0.999999


def test_rope_apply_padded_sequence_and_cache_isolation():
    torch.manual_seed(1)
    f, h, w = 2, 3, 4
    seq_len = f * h * w
    s_padded = seq_len + 5
    n_heads, head_dim = 4, 48

    freqs_a = torch.cat([
        _ref_rope_params(32, head_dim - 4 * (head_dim // 6), theta=10000),
        _ref_rope_params(32, 2 * (head_dim // 6), theta=10000),
        _ref_rope_params(32, 2 * (head_dim // 6), theta=10000),
    ], dim=1)
    freqs_b = torch.cat([
        _ref_rope_params(32, head_dim - 4 * (head_dim // 6), theta=50000),
        _ref_rope_params(32, 2 * (head_dim // 6), theta=50000),
        _ref_rope_params(32, 2 * (head_dim // 6), theta=50000),
    ], dim=1)

    x = torch.randn(1, s_padded, n_heads, head_dim, dtype=torch.float32)
    grid_sizes = torch.tensor([[f, h, w]], dtype=torch.long)

    out_a = patched_rope_apply(x, grid_sizes, freqs_a)
    ref_a = _ref_rope_apply(x, grid_sizes, freqs_a)
    assert torch.allclose(out_a[:, :seq_len], ref_a[:, :seq_len], atol=1e-5)
    assert torch.equal(out_a[:, seq_len:], x[:, seq_len:])

    # Distinct freqs tensor with identical (f, h, w, c, device) must not hit stale cache
    out_b = patched_rope_apply(x, grid_sizes, freqs_b)
    ref_b = _ref_rope_apply(x, grid_sizes, freqs_b)
    assert torch.allclose(out_b[:, :seq_len], ref_b[:, :seq_len], atol=1e-5)
    assert not torch.allclose(out_a[:, :seq_len], out_b[:, :seq_len], atol=1e-3)


# ---------------------------------------------------------------------------
# 2. get_attn_map_with_target tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _get_test_devices())
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_attn_map_uniform_mask_short_circuit(device, dtype):
    torch.manual_seed(2)
    n_t, n_h, n_w = 3, 4, 5
    x_seqlens = n_h * n_w
    seq_lens = n_t * x_seqlens
    heads, head_dim = 8, 32

    q = torch.randn(1, seq_lens, heads, head_dim, device=device, dtype=dtype)
    k = torch.randn(1, seq_lens, heads, head_dim, device=device, dtype=dtype)

    for const_val in (1.0, 0.5, 3.0):
        masks = torch.full((1, x_seqlens), const_val, device=device, dtype=dtype)
        ref = _ref_calculate_x_ref_attn_map(q, k[:, :x_seqlens], masks)
        out = patched_get_attn_map_with_target(q, k, (n_t, n_h, n_w), ref_target_masks=masks)

        assert out.dtype == dtype
        assert out.device == q.device
        assert out.shape == (1, seq_lens)
        expected = torch.full((1, seq_lens), 1.0 / x_seqlens, device=device, dtype=dtype)
        assert torch.equal(out, expected)
        tol = 2e-3 if dtype == torch.bfloat16 else 1e-6
        assert (out.float() - ref.float()).abs().max().item() < tol


@pytest.mark.parametrize("device", _get_test_devices())
@pytest.mark.parametrize("heads,split_num", [(8, 2), (8, 8), (12, 5), (7, 3), (4, 16)])
def test_attn_map_multispeaker_and_nondivisible_heads(device, heads, split_num):
    torch.manual_seed(3)
    n_t, n_h, n_w = 2, 4, 6
    x_seqlens = n_h * n_w
    seq_lens = n_t * x_seqlens
    head_dim = 32

    q = torch.randn(1, seq_lens, heads, head_dim, device=device, dtype=torch.float32)
    k = torch.randn(1, seq_lens, heads, head_dim, device=device, dtype=torch.float32)

    masks = torch.zeros(3, x_seqlens, device=device, dtype=torch.float32)
    masks[0, :8] = 1.0
    masks[1, 8:16] = 1.0
    masks[2, 16:] = 1.0

    ref = _ref_calculate_x_ref_attn_map(q, k[:, :x_seqlens], masks)
    out = patched_get_attn_map_with_target(
        q, k, (n_t, n_h, n_w), ref_target_masks=masks, split_num=split_num
    )
    assert out.shape == (3, seq_lens)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)


def test_attn_map_zero_mask_not_short_circuited():
    n_t, n_h, n_w = 1, 2, 2
    x_seqlens = n_h * n_w
    q = torch.randn(1, x_seqlens, 4, 16)
    k = torch.randn(1, x_seqlens, 4, 16)
    masks = torch.zeros(1, x_seqlens)
    out = patched_get_attn_map_with_target(q, k, (n_t, n_h, n_w), ref_target_masks=masks)
    assert torch.isnan(out).all(), "All-zero mask should not trigger uniform non-zero short-circuit"


# ---------------------------------------------------------------------------
# 3. WanAttentionBlock.forward tests (inference & training/autograd)
# ---------------------------------------------------------------------------

class _StubAttentionBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) * 0.1)
        self.norm1 = _MODEL_NS["WanLayerNorm"](dim, eps=1e-6, elementwise_affine=False)
        self.norm2 = _MODEL_NS["WanLayerNorm"](dim, eps=1e-6, elementwise_affine=False)
        self.norm3 = _MODEL_NS["WanLayerNorm"](dim, eps=1e-6, elementwise_affine=True)
        self.norm_x = _MODEL_NS["WanLayerNorm"](dim, eps=1e-6, elementwise_affine=True)
        self._sa_proj = nn.Linear(dim, dim)
        self._ca_proj = nn.Linear(dim, dim)
        self._aa_proj = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def self_attn(self, z, seq_lens, grid_sizes, freqs, ref_target_masks=None):
        return self._sa_proj(z), None

    def cross_attn(self, z, context, context_lens):
        return self._ca_proj(z)

    def audio_cross_attn(self, z, encoder_hidden_states=None, shape=None, x_ref_attn_map=None, human_num=None):
        return self._aa_proj(z)

    def ref_forward(self, x, e, seq_lens, grid_sizes, freqs, context, context_lens):
        dtype = x.dtype
        e_chunks = (self.modulation.to(e.device).float() + e).chunk(6, dim=1)
        y, attn_map = self.self_attn(
            (self.norm1(x).float() * (1 + e_chunks[1]) + e_chunks[0]).type_as(x),
            seq_lens, grid_sizes, freqs,
        )
        x = (x.float() + y.float() * e_chunks[2]).to(dtype)
        x = x + self.cross_attn(self.norm3(x), context, context_lens)
        x = x + self.audio_cross_attn(self.norm_x(x), shape=grid_sizes[0], x_ref_attn_map=attn_map)
        y = self.ffn((self.norm2(x).float() * (1 + e_chunks[4]) + e_chunks[3]).to(dtype))
        x = (x.float() + y.float() * e_chunks[5]).to(dtype)
        return x


@pytest.mark.parametrize("device", _get_test_devices())
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_block_forward_inference_equivalence(device, dtype):
    torch.manual_seed(4)
    dim = 64
    block = _StubAttentionBlock(dim).to(device=device, dtype=dtype)
    block.modulation.data = block.modulation.data.float()

    x = torch.randn(1, 32, dim, device=device, dtype=dtype)
    e = torch.randn(1, 6, dim, device=device, dtype=torch.float32) * 0.1
    grid_sizes = torch.tensor([[2, 4, 4]], dtype=torch.long)

    with torch.no_grad():
        ref = block.ref_forward(x.clone(), e, None, grid_sizes, None, None, None)
        out = patched_block_forward(block, x.clone(), e, None, grid_sizes, None, None, None)

    assert out.dtype == dtype
    cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    mae = (out.float() - ref.float()).abs().mean().item()
    if dtype == torch.bfloat16:
        assert mae < 5e-3, f"bf16 block MAE too high: {mae}"
        assert cos > 0.9999
    else:
        assert mae < 1e-6, f"fp32 block MAE too high: {mae}"
        assert cos > 0.999999


def test_block_forward_autograd_training_compatibility():
    torch.manual_seed(5)
    dim = 32
    block = _StubAttentionBlock(dim)
    x_ref = torch.randn(1, 16, dim, requires_grad=True)
    x_opt = x_ref.detach().clone().requires_grad_(True)
    e = torch.randn(1, 6, dim, dtype=torch.float32) * 0.1
    grid_sizes = torch.tensor([[1, 4, 4]], dtype=torch.long)

    out_ref = block.ref_forward(x_ref, e, None, grid_sizes, None, None, None)
    out_ref.sum().backward()
    grad_ref = x_ref.grad.clone()

    block.zero_grad()
    out_opt = patched_block_forward(block, x_opt, e, None, grid_sizes, None, None, None)
    out_opt.sum().backward()
    grad_opt = x_opt.grad.clone()

    assert torch.allclose(out_opt, out_ref, atol=1e-5)
    assert torch.allclose(grad_opt, grad_ref, atol=1e-5)
