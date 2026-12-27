"""Static Cross-Attention K/V Precomputation, Weight Eviction, and 2-Chunk FFN Slicing.

At CFG=1 (text_guide_scale == 1.0 and audio_guide_scale == 1.0), the T5 text
embeddings, CLIP image embeddings, and audio embeddings are completely invariant
across all denoising steps of a chunk. Precomputing every DiT block's projected
cross-attention (k, v, k_img, v_img) and audio cross-attention (audio_k, audio_v)
once before step 0 allows:
  1. Skipping 40x redundant K/V linear projections on steps 1..N-1.
  2. Optionally evicting cross_attn.{k,v,k_img,v_img}, audio_cross_attn.kv_linear,
     text_embedding, img_emb, and audio_proj (~4.64B params / ~2.5 GB in 4-bit)
     so all 40 DiT blocks fit 100% resident in 12 GB VRAM.
  3. Combining with 2-chunk FFN token slicing (S/2) to halve peak FFN activation
     memory (~1.5 GB -> ~0.75 GB) with bit-exact math.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn


@dataclass
class BlockStaticKV:
    """Precomputed cross-attention and audio-cross-attention K/V tensors for one block."""

    k: torch.Tensor
    v: torch.Tensor
    k_img: torch.Tensor
    v_img: torch.Tensor
    audio_k: torch.Tensor
    audio_v: torch.Tensor


@dataclass
class StaticKVCache:
    """Precomputed static K/V cache across all DiT blocks for a single chunk."""

    blocks: List[BlockStaticKV]
    human_num: int
    context_dtype: torch.dtype


def _prepare_audio_windows(
    audio_cond: torch.Tensor,
    vae_scale: int,
    audio_window: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch equivalent of WanModel.forward audio window slicing."""
    first_frame_audio_emb_s = audio_cond[:, :1, ...]
    latter = audio_cond[:, 1:, ...]
    b, total_latter, w, s, c = latter.shape
    n_t = total_latter // vae_scale
    latter = latter.reshape(b, n_t, vae_scale, w, s, c)
    middle_index = audio_window // 2

    latter_first = latter[:, :, :1, : middle_index + 1, ...].reshape(
        b, n_t, middle_index + 1, s, c
    )
    latter_last = latter[:, :, -1:, middle_index:, ...].reshape(
        b, n_t, w - middle_index, s, c
    )
    latter_mid = latter[:, :, 1:-1, middle_index : middle_index + 1, ...].reshape(
        b, n_t, max(vae_scale - 2, 0), s, c
    )
    latter_frame_audio_emb_s = torch.cat(
        [latter_first, latter_mid, latter_last], dim=2
    )
    return first_frame_audio_emb_s, latter_frame_audio_emb_s


@torch.no_grad()
def precompute_static_kv(
    model: nn.Module,
    context: Sequence[torch.Tensor],
    clip_fea: torch.Tensor,
    audio: torch.Tensor,
    dtype: Optional[torch.dtype] = None,
    store_device: Optional[Union[str, torch.device]] = None,
) -> StaticKVCache:
    """Precompute static text/CLIP and audio K/V projections for all DiT blocks.

    Runs text_embedding, img_emb, audio_proj, and each block's
    cross_attn.{k, v, k_img, v_img} + audio_cross_attn.kv_linear once.
    """
    ref_param = next(model.parameters())
    compute_device = ref_param.device
    compute_dtype = dtype if dtype is not None else context[0].dtype
    target_device = (
        torch.device(store_device) if store_device is not None else compute_device
    )

    # 1. Text + CLIP context
    text_len = getattr(model, "text_len", 512)
    padded_ctx = torch.stack(
        [
            torch.cat(
                [
                    u.to(device=compute_device),
                    u.new_zeros(
                        text_len - u.size(0), u.size(1), device=compute_device
                    ),
                ],
                dim=0,
            )
            for u in context
        ]
    )
    ctx_emb = model.text_embedding(padded_ctx)
    if clip_fea is not None:
        ctx_clip = model.img_emb(clip_fea.to(device=compute_device))
        full_ctx = torch.cat([ctx_clip, ctx_emb], dim=1).to(compute_dtype)
    else:
        full_ctx = ctx_emb.to(compute_dtype)

    context_img = full_ctx[:, :257]
    context_txt = full_ctx[:, 257:]

    # 2. Audio projection
    audio_cond = audio.to(device=compute_device, dtype=compute_dtype)
    first_s, latter_s = _prepare_audio_windows(
        audio_cond,
        vae_scale=getattr(model, "vae_scale", 4),
        audio_window=getattr(model, "audio_window", 5),
    )
    audio_emb = model.audio_proj(first_s, latter_s)
    human_num = len(audio_emb)
    audio_emb = torch.cat(audio_emb.split(1), dim=2).to(compute_dtype)
    audio_emb_sq = audio_emb.squeeze(0)  # (N_t, N_a, C_audio)

    # 3. Per-block K/V projections
    block_kvs: List[BlockStaticKV] = []
    b = full_ctx.size(0)
    b_t, n_a, _ = audio_emb_sq.shape

    for block in model.blocks:
        ca = block.cross_attn
        n_heads, head_dim = ca.num_heads, ca.head_dim
        k = ca.norm_k(ca.k(context_txt)).view(b, -1, n_heads, head_dim)
        v = ca.v(context_txt).view(b, -1, n_heads, head_dim)
        k_img = ca.norm_k_img(ca.k_img(context_img)).view(b, -1, n_heads, head_dim)
        v_img = ca.v_img(context_img).view(b, -1, n_heads, head_dim)

        aca = block.audio_cross_attn
        a_heads, a_head_dim = aca.num_heads, aca.head_dim
        enc_kv = aca.kv_linear(audio_emb_sq)
        if getattr(aca, "qk_norm", False):
            enc_kv = enc_kv.view(b_t, n_a, 2, a_heads, a_head_dim).permute(
                2, 0, 3, 1, 4
            )
            a_k, a_v = enc_kv.unbind(0)
            a_k = aca.add_k_norm(a_k)
            a_k = a_k.permute(0, 2, 1, 3).contiguous()
            a_v = a_v.permute(0, 2, 1, 3).contiguous()
        else:
            a_k, a_v = enc_kv.view(b_t, n_a, 2, a_heads, a_head_dim).unbind(2)
            a_k = a_k.contiguous()
            a_v = a_v.contiguous()

        if human_num > 1 and hasattr(aca, "rope_1d"):
            per_frame = torch.zeros(n_a, dtype=a_k.dtype, device=a_k.device)
            per_frame[: n_a // 2] = (aca.rope_h1[0] + aca.rope_h1[1]) / 2.0
            per_frame[n_a // 2 :] = (aca.rope_h2[0] + aca.rope_h2[1]) / 2.0
            encoder_pos = torch.cat([per_frame] * b_t, dim=0)
            a_k_rope = a_k.permute(2, 0, 1, 3).reshape(1, a_heads, b_t * n_a, a_head_dim)
            a_k_rope = aca.rope_1d(a_k_rope, encoder_pos)
            a_k = (
                a_k_rope.reshape(a_heads, b_t, n_a, a_head_dim)
                .permute(1, 2, 0, 3)
                .contiguous()
            )

        block_kvs.append(
            BlockStaticKV(
                k=k.to(target_device),
                v=v.to(target_device),
                k_img=k_img.to(target_device),
                v_img=v_img.to(target_device),
                audio_k=a_k.to(target_device),
                audio_v=a_v.to(target_device),
            )
        )

    return StaticKVCache(
        blocks=block_kvs,
        human_num=human_num,
        context_dtype=compute_dtype,
    )


def _count_module_params_and_bytes(mod: Optional[nn.Module]) -> Tuple[int, int]:
    if mod is None or isinstance(mod, nn.Identity):
        return 0, 0
    n_params = 0
    n_bytes = 0
    for p in mod.parameters():
        n_params += p.numel()
        n_bytes += p.numel() * p.element_size()
    for b in mod.buffers():
        n_bytes += b.numel() * b.element_size()
    return n_params, n_bytes


def evict_static_kv_weights(model: nn.Module) -> Dict[str, int]:
    """Free static cross-attention K/V and conditioning encoder weights in-place.

    Must be called AFTER precompute_static_kv for a CFG=1 run. Replaces
    evicted submodules with nn.Identity() and returns a summary dict with
    freed_modules, freed_params, and freed_bytes.
    """
    freed_modules = 0
    freed_params = 0
    freed_bytes = 0

    for top_attr in ("text_embedding", "img_emb", "audio_proj"):
        mod = getattr(model, top_attr, None)
        if mod is not None and not isinstance(mod, nn.Identity):
            p, b = _count_module_params_and_bytes(mod)
            freed_params += p
            freed_bytes += b
            freed_modules += 1
            setattr(model, top_attr, nn.Identity())

    for block in getattr(model, "blocks", []):
        ca = getattr(block, "cross_attn", None)
        if ca is not None:
            for attr in ("k", "v", "k_img", "v_img"):
                mod = getattr(ca, attr, None)
                if mod is not None and not isinstance(mod, nn.Identity):
                    p, b = _count_module_params_and_bytes(mod)
                    freed_params += p
                    freed_bytes += b
                    freed_modules += 1
                    setattr(ca, attr, nn.Identity())
        aca = getattr(block, "audio_cross_attn", None)
        if aca is not None:
            mod = getattr(aca, "kv_linear", None)
            if mod is not None and not isinstance(mod, nn.Identity):
                p, b = _count_module_params_and_bytes(mod)
                freed_params += p
                freed_bytes += b
                freed_modules += 1
                setattr(aca, "kv_linear", nn.Identity())

    return {
        "freed_modules": freed_modules,
        "freed_params": freed_params,
        "freed_bytes": freed_bytes,
    }


class ChunkedFFN(nn.Module):
    """Bit-exact sequence-dimension chunked wrapper for DiT FFN blocks.

    Splits x of shape [B, S, C] into num_chunks slices along dim=1
    to cut peak FFN intermediate [B, S, ffn_dim] activation VRAM by
    num_chunks x (e.g. 2x with num_chunks=2).
    """

    def __init__(self, ffn: nn.Module, num_chunks: int = 2):
        super().__init__()
        if num_chunks < 1:
            raise ValueError(f"num_chunks must be >= 1, got {num_chunks}")
        self.ffn = ffn
        self.num_chunks = int(num_chunks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_chunks == 1 or x.ndim < 2 or x.shape[1] < self.num_chunks:
            return self.ffn(x)
        chunks = torch.chunk(x, self.num_chunks, dim=1)
        out_chunks = [self.ffn(c) for c in chunks]
        return torch.cat(out_chunks, dim=1)


def enable_chunked_ffn(model: nn.Module, num_chunks: int = 2) -> int:
    """Wrap every block.ffn in model.blocks with ChunkedFFN (idempotent)."""
    wrapped = 0
    for block in getattr(model, "blocks", []):
        ffn = getattr(block, "ffn", None)
        if ffn is None:
            continue
        if isinstance(ffn, ChunkedFFN):
            ffn.num_chunks = int(num_chunks)
        else:
            block.ffn = ChunkedFFN(ffn, num_chunks=num_chunks)
        wrapped += 1
    return wrapped
