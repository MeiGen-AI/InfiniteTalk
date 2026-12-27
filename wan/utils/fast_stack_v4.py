"""Fast Stack v4 sampler, CFG=1 short-circuit, and multi-chunk helpers.

Kept lightweight (torch + numpy only) so both production pipelines and CPU unit
tests can import these helpers without requiring diffusers/xformers/quanto.
"""

import math
import os
from typing import List, Optional, Union

import numpy as np
import torch

STATIC_IMAGE_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
)


def should_skip_null_audio_pass(
    text_guide_scale: float,
    audio_guide_scale: float,
) -> bool:
    """Return True when both text and audio CFG scales are 1.0.

    At text_guide_scale == 1.0 and audio_guide_scale == 1.0 (the distilled
    LightX2V operating point), both vanilla CFG:
        drop_audio + 1.0 * (cond - drop_audio) == cond
    and APG:
        cond + (1.0 - 1.0) * apg(...) == cond
    reduce identically to noise_pred_cond, so the second drop_audio
    forward pass is mathematically dead work.
    """
    return math.isclose(float(text_guide_scale), 1.0, rel_tol=1e-6, abs_tol=1e-6) and (
        math.isclose(float(audio_guide_scale), 1.0, rel_tol=1e-6, abs_tol=1e-6)
    )


def _timestep_transform(
    t: torch.Tensor,
    shift: float = 5.0,
    num_timesteps: int = 1000,
) -> torch.Tensor:
    t = t / num_timesteps
    new_t = shift * t / (1 + (shift - 1) * t)
    new_t = new_t * num_timesteps
    return new_t


def build_distilled_timesteps(
    sampling_steps: int,
    shift: float = 5.0,
    num_timesteps: int = 1000,
    use_timestep_transform: bool = True,
    schedule_mode: str = "default",
    drop_near_zero_step: bool = False,
    near_zero_threshold: float = 0.02,
    device: Optional[Union[str, torch.device]] = None,
) -> List[torch.Tensor]:
    """Build denoising timesteps with optional Fast Stack v4 distilled schedules.

    Args:
        sampling_steps: Number of denoising steps (e.g. 4).
        shift: Flow-matching timestep shift parameter.
        num_timesteps: Maximum timestep integer (default 1000).
        use_timestep_transform: Whether to apply flow-matching shift transform.
        schedule_mode:
            - "default": upstream linspace(num_timesteps, 1, sampling_steps) + 0.0.
            - "lightx2v_shift5": [1000, 750, 500, 250, 0] (or uniform
              step-down ending at num_timesteps / sampling_steps when
              sampling_steps != 4) transformed with shift=5.0.
        drop_near_zero_step: When True, drop trailing non-zero timesteps whose
            normalized noise level t / num_timesteps is strictly below
            near_zero_threshold (e.g. the 0.007 -> 0 step on shift=7
            4-step linspace(1000, 1, 4)), always keeping at least 1 step.
        near_zero_threshold: Normalized cutoff in (0, 1) for
            drop_near_zero_step (default 0.02).
        device: Optional target device for timestep tensors.
    """
    if sampling_steps < 1:
        raise ValueError(f"sampling_steps must be >= 1, got {sampling_steps}")

    mode = (schedule_mode or "default").lower()
    if mode == "lightx2v_shift5":
        if sampling_steps == 4 and num_timesteps == 1000:
            raw = [1000.0, 750.0, 500.0, 250.0, 0.0]
        else:
            step_size = float(num_timesteps) / float(sampling_steps)
            raw = [float(num_timesteps) - i * step_size for i in range(sampling_steps)]
            raw.append(0.0)
        effective_shift = 5.0
    elif mode == "default":
        raw = list(np.linspace(num_timesteps, 1, sampling_steps, dtype=np.float32))
        raw.append(0.0)
        effective_shift = float(shift)
    else:
        raise ValueError(
            f"Unsupported schedule_mode={schedule_mode!r}; "
            "expected 'default' or 'lightx2v_shift5'"
        )

    timesteps = [
        torch.tensor([float(t)], dtype=torch.float32, device=device) for t in raw
    ]
    if use_timestep_transform:
        timesteps = [
            _timestep_transform(t, shift=effective_shift, num_timesteps=num_timesteps)
            for t in timesteps
        ]

    if drop_near_zero_step and len(timesteps) > 2:
        active = timesteps[:-1]
        terminal = timesteps[-1]
        filtered = [
            t
            for idx, t in enumerate(active)
            if idx == 0 or (float(t.item()) / float(num_timesteps)) >= near_zero_threshold
        ]
        timesteps = filtered + [terminal]

    return timesteps


def is_static_image_path(path: Optional[str]) -> bool:
    """Return True if path has a known static image file extension."""
    if not path:
        return False
    _, ext = os.path.splitext(str(path))
    return ext.lower() in STATIC_IMAGE_EXTENSIONS


def compute_right_sized_frame_num(
    remaining_audio_frames: int,
    motion_frames: int,
    max_frame_num: int = 81,
    is_first_clip: bool = False,
) -> int:
    """Compute the smallest valid 4k + 1 frame count covering a chunk.

    For the final chunk of a multi-chunk clip, avoids padding to a full 81
    frames when far fewer audio frames remain. Always returns a valid
    4k + 1 integer in [min_valid, max_frame_num] that covers at least
    remaining_audio_frames (plus motion_frames overlap on chunks 2+).
    """
    if max_frame_num < 5 or (max_frame_num - 1) % 4 != 0:
        raise ValueError(f"max_frame_num must be 4k+1 >= 5, got {max_frame_num}")

    overlap = 0 if is_first_clip else max(int(motion_frames), 0)
    needed = max(int(remaining_audio_frames), 1) + overlap
    min_needed = max(needed, overlap + 4 if overlap > 0 else 5)
    aligned = ((min_needed - 1 + 3) // 4) * 4 + 1
    return min(aligned, max_frame_num)
