"""Blackwell sm_120 FP8 (E4M3) Linear wrapper via torch._scaled_mm.

Uses per-channel (row-wise) static FP8 E4M3 weight quantization and dynamic
per-row FP8 E4M3 activation quantization. Skips audio_cross_attn and other
sensitive projections by default to preserve lip-sync fidelity.

On CUDA with torch._scaled_mm available, dispatches directly to Blackwell
FP8 Tensor Cores. On CPU (or unsupported devices), falls back to exact
dequantized FP32/BF16 matmul so quantization parity can be verified in CPU unit
tests.
"""

from typing import Iterable, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

FP8_E4M3_MAX = 448.0

DEFAULT_FP8_SKIP_PATTERNS: Tuple[str, ...] = (
    "audio_cross_attn",
    "audio_proj",
    "head",
    "time_embedding",
    "time_projection",
    "patch_embedding",
    "text_embedding",
    "img_emb",
)


def quantize_weight_fp8_per_channel(
    weight: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight [out_features, in_features] to FP8 E4M3 per-row."""
    w_fp32 = weight.detach().float()
    amax = w_fp32.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    scale = (amax / FP8_E4M3_MAX).to(torch.float32)  # [out, 1]
    w_scaled = (w_fp32 / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    w_fp8 = w_scaled.to(torch.float8_e4m3fn)
    return w_fp8, scale


def quantize_weight_fp8_per_tensor(
    weight: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight [out_features, in_features] to FP8 E4M3 per-tensor."""
    w_fp32 = weight.detach().float()
    amax = w_fp32.abs().amax().clamp_min(1e-12)
    scale = (amax / FP8_E4M3_MAX).to(torch.float32).reshape(1)
    w_scaled = (w_fp32 / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    w_fp8 = w_scaled.to(torch.float8_e4m3fn)
    return w_fp8, scale


def quantize_act_fp8_per_row(
    x_2d: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dynamically quantize 2D activations [M, K] to FP8 E4M3 per-row."""
    x_fp32 = x_2d.float()
    amax = x_fp32.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    scale = (amax / FP8_E4M3_MAX).to(torch.float32)  # [M, 1]
    x_scaled = (x_fp32 / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    x_fp8 = x_scaled.to(torch.float8_e4m3fn)
    return x_fp8, scale


class FP8ScaledLinear(nn.Module):
    """Drop-in FP8 E4M3 linear layer backed by torch._scaled_mm on CUDA."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        per_channel: bool = True,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.per_channel = bool(per_channel)

        self.register_buffer(
            "weight_fp8",
            torch.zeros(out_features, in_features, dtype=torch.float8_e4m3fn),
        )
        scale_shape = (out_features, 1) if self.per_channel else (1,)
        self.register_buffer(
            "weight_scale",
            torch.ones(scale_shape, dtype=torch.float32),
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        per_channel: bool = True,
    ) -> "FP8ScaledLinear":
        mod = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            per_channel=per_channel,
        )
        if per_channel:
            w_fp8, w_scale = quantize_weight_fp8_per_channel(linear.weight)
        else:
            w_fp8, w_scale = quantize_weight_fp8_per_tensor(linear.weight)
        mod.weight_fp8.copy_(w_fp8)
        mod.weight_scale.copy_(w_scale)
        if linear.bias is not None:
            mod.bias = nn.Parameter(linear.bias.detach().clone())
        return mod.to(device=linear.weight.device)

    def dequantize_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return (self.weight_fp8.float() * self.weight_scale).to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        x_2d = x.reshape(-1, self.in_features)

        if (
            x_2d.is_cuda
            and hasattr(torch, "_scaled_mm")
            and (x_2d.shape[0] % 16 == 0 or not self.per_channel)
            and (self.in_features % 16 == 0)
            and (self.out_features % 16 == 0)
        ):
            out_dtype = (
                orig_dtype
                if orig_dtype in (torch.bfloat16, torch.float16)
                else torch.bfloat16
            )
            if self.per_channel:
                x_fp8, x_scale = quantize_act_fp8_per_row(x_2d)
                scale_b = self.weight_scale.t().contiguous()
            else:
                # Fast native-dtype amax + reciprocal multiply (avoids 4x larger FP32 activation copy)
                x_scale = (
                    x_2d.abs().amax().float().clamp_min(1e-12) / FP8_E4M3_MAX
                ).reshape(1)
                inv_scale = (1.0 / x_scale).to(x_2d.dtype)
                x_fp8 = (
                    (x_2d * inv_scale)
                    .clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
                    .to(torch.float8_e4m3fn)
                )
                scale_b = self.weight_scale

            w_col = self.weight_fp8.t()
            bias_arg = (
                self.bias.to(out_dtype)
                if (self.bias is not None and out_dtype in (torch.bfloat16, torch.float16))
                else None
            )
            out = torch._scaled_mm(
                x_fp8,
                w_col,
                scale_a=x_scale,
                scale_b=scale_b,
                out_dtype=out_dtype,
                bias=bias_arg,
            )
            if self.bias is not None and bias_arg is None:
                out = out + self.bias.to(out.dtype)
            return out.to(orig_dtype).reshape(*orig_shape[:-1], self.out_features)

        # CPU / fallback path: exact FP8-quantized matmul via dequantized FP32
        x_fp8, x_scale = quantize_act_fp8_per_row(x_2d)
        x_deq = x_fp8.float() * x_scale
        w_deq = self.dequantize_weight(torch.float32)
        b_fp32 = self.bias.float() if self.bias is not None else None
        out = F.linear(x_deq, w_deq, b_fp32)
        return out.to(orig_dtype).reshape(*orig_shape[:-1], self.out_features)


def replace_linears_with_fp8(
    model: nn.Module,
    skip_patterns: Iterable[str] = DEFAULT_FP8_SKIP_PATTERNS,
    per_channel: bool = True,
    min_features: int = 16,
) -> List[str]:
    """Replace eligible nn.Linear layers in model with FP8ScaledLinear.

    Skips any module whose dotted name contains a substring in skip_patterns
    (default protects audio_cross_attn, audio_proj, head, and embedding layers).
    Returns the list of replaced module names.
    """
    skip_tuple = tuple(skip_patterns)
    replaced: List[str] = []

    for full_name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if any(pat in full_name for pat in skip_tuple):
            continue
        if module.in_features < min_features or module.out_features < min_features:
            continue
        if module.in_features % 16 != 0 or module.out_features % 16 != 0:
            continue

        parts = full_name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(
            parent,
            parts[-1],
            FP8ScaledLinear.from_linear(module, per_channel=per_channel),
        )
        replaced.append(full_name)

    return replaced
