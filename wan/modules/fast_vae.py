"""Fast Wan 3D VAE decoder optimizations and GPU CIE-Lab color transfer.

Optimizations:
1. CausalConv3d native cuDNN spatial padding: moves (pad_h, pad_w) back into
   nn.Conv3d.padding so F.pad is skipped on temporal chunks i >= 1 where
   cache_x supplies the causal temporal context.
2. Native BF16/FP16 Upsample: drops the legacy PyTorch 2.1 .float() /
   .type_as() round-trip in Upsample.forward.
3. Fused Triton RMS_norm + SiLU kernel operating directly on channels_last_3d
   (NTHWC) tensors where C is contiguous (single VRAM read + write instead of
   multiple unfused passes), with an exact PyTorch fallback when Triton or
   CUDA is unavailable.
4. List-based temporal frame accumulation with per-chunk CPU offload
   (eliminates quadratic GPU torch.cat and reduces peak decode VRAM).
5. Exact D65/2deg sRGB <-> CIE-Lab color transfer on GPU (drop-in replacement
   for the CPU skimage loop in match_and_blend_colors).
"""

from contextlib import contextmanager
import types
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _rms_norm_cl_kernel(
        X_ptr,
        G_ptr,
        B_ptr,
        Y_ptr,
        N_ROWS,
        C: tl.constexpr,
        SCALE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        FUSE_SILU: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.arange(0, BLOCK_C)
        row_mask = rows < N_ROWS
        col_mask = cols < C
        mask_2d = row_mask[:, None] & col_mask[None, :]
        offsets = rows[:, None] * C + cols[None, :]

        # Load gamma (and optional bias) once per BLOCK_M rows
        g = tl.load(G_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        x = tl.load(X_ptr + offsets, mask=mask_2d, other=0.0).to(tl.float32)
        ss = tl.sum(x * x, axis=1)
        inv_norm = tl.rsqrt(tl.maximum(ss, 1e-24)) * SCALE
        y = x * inv_norm[:, None] * g[None, :]
        if HAS_BIAS:
            b = tl.load(B_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            y = y + b[None, :]
        if FUSE_SILU:
            y = y * tl.sigmoid(y)
        tl.store(Y_ptr + offsets, y, mask=mask_2d)


def triton_rms_norm(
    x: torch.Tensor,
    gamma: torch.Tensor,
    bias: Union[torch.Tensor, float],
    scale: float,
    fuse_silu: bool = False,
    channel_first: bool = True,
) -> torch.Tensor:
    """Fused RMS normalization (+ optional SiLU) with automatic PyTorch fallback."""
    if (
        _HAS_TRITON
        and channel_first
        and x.is_cuda
        and x.ndim == 5
        and x.stride(1) == 1
    ):
        B, C, T, H, W = x.shape
        x_flat = x.permute(0, 2, 3, 4, 1)
        if x_flat.is_contiguous():
            y = torch.empty_like(x)
            y_flat = y.permute(0, 2, 3, 4, 1)
            n_rows = B * T * H * W
            block_c = triton.next_power_of_2(C)
            block_m = 16 if block_c <= 256 else 8
            grid = (triton.cdiv(n_rows, block_m),)
            has_bias = isinstance(bias, torch.Tensor)
            b_ptr = bias.contiguous() if has_bias else gamma
            _rms_norm_cl_kernel[grid](
                x_flat,
                gamma.contiguous(),
                b_ptr,
                y_flat,
                n_rows,
                C,
                float(scale),
                has_bias,
                fuse_silu,
                block_m,
                block_c,
                num_warps=4 if block_c <= 256 else 8,
            )
            return y

    dim = 1 if channel_first else -1
    out = F.normalize(x.float(), dim=dim) * scale
    out = out.to(x.dtype) * gamma
    if isinstance(bias, torch.Tensor):
        out = out + bias
    elif bias != 0.0:
        out = out + bias
    if fuse_silu:
        out = F.silu(out, inplace=True)
    return out


class FusedRMSSiLU(nn.Module):
    """Fused RMS_norm + nn.SiLU module."""

    def __init__(self, rms_mod: nn.Module):
        super().__init__()
        self.gamma = rms_mod.gamma
        self.bias = rms_mod.bias
        self.scale = rms_mod.scale
        self.channel_first = getattr(rms_mod, "channel_first", True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return triton_rms_norm(
            x,
            self.gamma,
            self.bias,
            self.scale,
            fuse_silu=True,
            channel_first=self.channel_first,
        )


def patch_wan_vae_fast(model: nn.Module) -> nn.Module:
    """In-place, idempotent optimization patch for WanVAE_ decoder modules."""
    if getattr(model, "_fast_vae_patched", False):
        return model

    from .vae import CausalConv3d, RMS_norm, ResidualBlock, Upsample

    def fast_causal_conv3d_forward(self, x, cache_x=None):
        pad_t = self._pad_t
        if cache_x is not None and pad_t > 0:
            if cache_x.device != x.device:
                cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)
            pad_t -= cache_x.shape[2]
        if pad_t > 0:
            x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        return nn.Conv3d.forward(self, x)

    def fast_upsample_forward(self, x):
        return F.interpolate(x, scale_factor=self.scale_factor, mode=self.mode)

    def fast_rms_norm_forward(self, x):
        return triton_rms_norm(
            x,
            self.gamma,
            self.bias,
            self.scale,
            fuse_silu=False,
            channel_first=getattr(self, "channel_first", True),
        )

    for m in model.modules():
        if isinstance(m, CausalConv3d):
            pad_w, _, pad_h, _, pad_t, _ = m._padding
            m.padding = (0, pad_h, pad_w)
            m._pad_t = pad_t
            m.forward = types.MethodType(fast_causal_conv3d_forward, m)
        elif isinstance(m, Upsample):
            m.forward = types.MethodType(fast_upsample_forward, m)
        elif isinstance(m, RMS_norm):
            m.forward = types.MethodType(fast_rms_norm_forward, m)
        elif isinstance(m, nn.SiLU):
            m.inplace = True
        elif isinstance(m, ResidualBlock):
            layers = list(m.residual)
            if (
                len(layers) >= 5
                and isinstance(layers[0], RMS_norm)
                and isinstance(layers[1], nn.SiLU)
            ):
                layers[0] = FusedRMSSiLU(layers[0])
                layers[1] = nn.Identity()
            if (
                len(layers) >= 5
                and isinstance(layers[3], RMS_norm)
                and isinstance(layers[4], nn.SiLU)
            ):
                layers[3] = FusedRMSSiLU(layers[3])
                layers[4] = nn.Identity()
            m.residual = nn.Sequential(*layers)

    if hasattr(model, "decoder") and hasattr(model.decoder, "head"):
        hl = list(model.decoder.head)
        if len(hl) >= 2 and isinstance(hl[0], RMS_norm) and isinstance(hl[1], nn.SiLU):
            hl[0] = FusedRMSSiLU(hl[0])
            hl[1] = nn.Identity()
            model.decoder.head = nn.Sequential(*hl)

    for m in model.modules():
        if isinstance(m, nn.Conv3d):
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last_3d)
        elif isinstance(m, nn.Conv2d):
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last)

    model._fast_vae_patched = True
    return model


@contextmanager
def _fast_vae_cudnn_context(enable_benchmark: bool):
    """Temporarily enable cuDNN autotuning for isolated VAE decode, then restore."""
    if not enable_benchmark or not hasattr(torch.backends, "cudnn"):
        yield
        return
    prev_det = torch.backends.cudnn.deterministic
    prev_bench = torch.backends.cudnn.benchmark
    try:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        yield
    finally:
        torch.backends.cudnn.deterministic = prev_det
        torch.backends.cudnn.benchmark = prev_bench


def fast_decode_listcat(
    vae_model: nn.Module,
    z: torch.Tensor,
    scale: Sequence[Union[torch.Tensor, float]],
    micro_batch_t: int = 1,
    cudnn_benchmark: bool = False,
    output_uint8: bool = False,
) -> torch.Tensor:
    """Decode latents chunk-by-chunk with CPU list accumulation to cut peak VRAM.

    Args:
        vae_model: WanVAE_ instance.
        z: Latent tensor [B, C, T, H, W].
        scale: [mean, inv_std] scale sequence.
        micro_batch_t: Temporal chunk size for i >= 1 (default 1; 2 is
            mathematically identical to T=1 for CACHE_T=2 causal Conv3d and
            improves GPU utilization).
        cudnn_benchmark: If True, temporarily disables cudnn.deterministic and
            enables cudnn.benchmark during decode, restoring previous flags on
            exit.
        output_uint8: If True, quantizes each decoded chunk to uint8 [0, 255]
            on-device before D2H transfer (4x smaller PCIe transfer).
    """
    step_t = max(int(micro_batch_t), 1)
    with _fast_vae_cudnn_context(cudnn_benchmark):
        vae_model.clear_cache()
        if isinstance(scale[0], torch.Tensor):
            z = (
                z / scale[1].view(1, vae_model.z_dim, 1, 1, 1)
                + scale[0].view(1, vae_model.z_dim, 1, 1, 1)
            )
        else:
            z = z / scale[1] + scale[0]
        iter_ = z.shape[2]
        x = vae_model.conv2(z)
        outs = []

        def _append_chunk(chunk_out: torch.Tensor) -> None:
            if output_uint8:
                u8 = (
                    (chunk_out.float().clamp_(-1.0, 1.0) + 1.0) * 127.5
                ).round().to(torch.uint8)
                outs.append(u8.cpu())
            else:
                outs.append(chunk_out.float().clamp_(-1.0, 1.0).cpu())

        if iter_ > 0:
            # Frame 0 always runs with T=1 to initialize causal caches & 'Rep' state
            vae_model._conv_idx = [0]
            out_0 = vae_model.decoder(
                x[:, :, 0:1, :, :],
                feat_cache=vae_model._feat_map,
                feat_idx=vae_model._conv_idx,
            )
            _append_chunk(out_0)

            pos = 1
            while pos < iter_:
                end = min(pos + step_t, iter_)
                vae_model._conv_idx = [0]
                out_ = vae_model.decoder(
                    x[:, :, pos:end, :, :],
                    feat_cache=vae_model._feat_map,
                    feat_idx=vae_model._conv_idx,
                )
                _append_chunk(out_)
                pos = end

        vae_model.clear_cache()
    return torch.cat(outs, dim=2)


def _rgb_to_lab_torch(rgb: torch.Tensor) -> torch.Tensor:
    """Exact sRGB [0, 1] -> CIE Lab (D65/2deg) matching skimage.color.rgb2lab."""
    linear = torch.where(
        rgb > 0.04045,
        torch.pow((rgb + 0.055) / 1.055, 2.4),
        rgb / 12.92,
    )
    M = rgb.new_tensor(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    xyz = linear @ M.T
    ref_white = rgb.new_tensor([0.95047, 1.00000, 1.08883])
    xyz = xyz / ref_white
    eps = 0.008856
    f = torch.where(
        xyz > eps,
        torch.pow(xyz.clamp_min(eps), 1.0 / 3.0),
        7.787 * xyz + 16.0 / 116.0,
    )
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return torch.stack([L, a, b], dim=-1)


def _lab_to_rgb_torch(lab: torch.Tensor) -> torch.Tensor:
    """Exact CIE Lab (D65/2deg) -> sRGB [0, 1] matching skimage.color.lab2rgb."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0
    f = torch.stack([fx, fy, fz], dim=-1)
    xyz = torch.where(f > 0.2068966, f**3, (f - 16.0 / 116.0) / 7.787)
    ref_white = lab.new_tensor([0.95047, 1.00000, 1.08883])
    xyz = xyz * ref_white
    M_inv = lab.new_tensor(
        [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ]
    )
    linear = (xyz @ M_inv.T).clamp_min(0.0)
    rgb = torch.where(
        linear > 0.0031308,
        1.055 * torch.pow(linear.clamp_min(0.0031308), 1.0 / 2.4) - 0.055,
        12.92 * linear,
    )
    return rgb.clamp(0.0, 1.0)


@torch.no_grad()
def match_and_blend_colors_gpu(
    source_chunk: torch.Tensor,
    reference_image: torch.Tensor,
    strength: float,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Drop-in PyTorch/GPU replacement for wan.utils.multitalk_utils.match_and_blend_colors."""
    if strength == 0.0:
        return source_chunk
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"Strength must be between 0.0 and 1.0, got {strength}")

    orig_device = source_chunk.device
    orig_dtype = source_chunk.dtype

    if device is None:
        if reference_image.is_cuda:
            device = reference_image.device
        elif source_chunk.is_cuda:
            device = source_chunk.device
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = orig_device

    # source_chunk: (1, C, T, H, W) in [-1, 1], reference_image: (1, C, 1, H, W) in [-1, 1]
    src = (
        (source_chunk.squeeze(0).permute(1, 2, 3, 0).to(device=device, dtype=torch.float32) + 1.0)
        * 0.5
    ).clamp(0.0, 1.0)
    ref = (
        (
            reference_image.squeeze(0)
            .squeeze(1)
            .permute(1, 2, 0)
            .to(device=device, dtype=torch.float32)
            + 1.0
        )
        * 0.5
    ).clamp(0.0, 1.0)

    ref_lab = _rgb_to_lab_torch(ref)  # (H, W, 3)
    ref_mean = ref_lab.mean(dim=(0, 1), keepdim=True)  # (1, 1, 3)
    ref_std = ref_lab.std(dim=(0, 1), unbiased=False, keepdim=True)

    # Process in 16-frame slices to keep VRAM overhead minimal (<300 MB)
    out_frames = []
    T = src.shape[0]
    for s in range(0, T, 16):
        chunk = src[s : s + 16]  # (t, H, W, 3)
        lab = _rgb_to_lab_torch(chunk)
        src_mean = lab.mean(dim=(1, 2), keepdim=True)  # (t, 1, 1, 3)
        src_std = lab.std(dim=(1, 2), unbiased=False, keepdim=True)
        safe_std = torch.where(src_std > 1e-6, src_std, torch.ones_like(src_std))
        transferred = (lab - src_mean) * (ref_std.unsqueeze(0) / safe_std) + ref_mean.unsqueeze(0)
        transferred = torch.where(src_std > 1e-6, transferred, lab)
        corr_rgb = _lab_to_rgb_torch(transferred)
        if strength < 1.0:
            corr_rgb = corr_rgb * strength + chunk * (1.0 - strength)
        out_frames.append((corr_rgb * 2.0 - 1.0).clamp(-1.0, 1.0).cpu())

    out = torch.cat(out_frames, dim=0)  # (T, H, W, 3)
    return out.permute(3, 0, 1, 2).unsqueeze(0).to(device=orig_device, dtype=orig_dtype)
