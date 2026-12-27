"""Optional SHA-256 keyed Stage 1 conditioning cache for InfiniteTalk.

Caches expensive, audio-independent Stage 1 conditioning tensors on disk:
- T5 text prompt embeddings (keyed by prompt + negative prompt SHA-256, max_len, dtype)
- Reference image CLIP + Wan VAE latents (keyed by image SHA-256, target_h, target_w,
  frame_num, dtype)

Disabled by default (cache_dir=None). Uses atomic temp-file + os.replace
writes so concurrent or interrupted runs never leave corrupt cache entries.
"""

import hashlib
import logging
import os
import uuid
from typing import Any, Dict, List, Optional, Tuple

import torch


def sha256_file(path: str) -> str:
    """Return the hex SHA-256 digest of a file's contents."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    """Return the hex SHA-256 digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_torch_save(obj: Any, path: str) -> None:
    """Write a torch payload atomically via a same-directory temp file + os.replace."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _dtype_tag(dtype: Any) -> str:
    return str(dtype).replace("torch.", "")


def _torch_load_cpu(path: str) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


class Stage1CondCache:
    """Disk-backed SHA-256 cache for T5 text embeddings and reference image latents."""

    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = cache_dir if cache_dir else None
        self.enabled = self.cache_dir is not None
        if self.enabled:
            os.makedirs(self.cache_dir, exist_ok=True)

    @staticmethod
    def t5_key(
        prompt: str,
        neg_prompt: str = "",
        max_len: int = 512,
        dtype: Any = "fp32",
    ) -> str:
        payload = f"{prompt}\x00{neg_prompt}"
        digest = sha256_text(payload)[:16]
        return f"t5_{digest}_len{int(max_len)}_{_dtype_tag(dtype)}"

    @staticmethod
    def image_key(
        image_path: str,
        target_h: int,
        target_w: int,
        frame_num: int,
        dtype: Any = "bfloat16",
    ) -> str:
        digest = sha256_file(image_path)[:16]
        return f"img_{digest}_{int(target_h)}x{int(target_w)}_f{int(frame_num)}_{_dtype_tag(dtype)}"

    def t5_path(self, key: str) -> Optional[str]:
        if not self.enabled:
            return None
        return os.path.join(self.cache_dir, f"{key}.pt")

    def image_path(self, key: str) -> Optional[str]:
        if not self.enabled:
            return None
        return os.path.join(self.cache_dir, f"{key}.pt")

    def load_t5(
        self,
        key: str,
        device: Optional[torch.device] = None,
    ) -> Optional[Tuple[List[torch.Tensor], List[torch.Tensor]]]:
        path = self.t5_path(key)
        if not path or not os.path.exists(path):
            return None
        try:
            data = _torch_load_cpu(path)
            ctx = data["context"]
            ctx_null = data["context_null"]
            if device is not None:
                ctx = [t.to(device) for t in ctx]
                ctx_null = [t.to(device) for t in ctx_null]
            return ctx, ctx_null
        except Exception as exc:
            logging.warning(f"Failed to load Stage 1 T5 cache {path}: {exc}")
            return None

    def save_t5(
        self,
        key: str,
        context: List[torch.Tensor],
        context_null: List[torch.Tensor],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        path = self.t5_path(key)
        if not path:
            return None
        payload: Dict[str, Any] = {
            "context": [t.detach().cpu() for t in context],
            "context_null": [t.detach().cpu() for t in context_null],
        }
        if metadata:
            payload["metadata"] = metadata
        atomic_torch_save(payload, path)
        return path

    def load_image_cond(
        self,
        key: str,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Optional[Dict[str, torch.Tensor]]:
        path = self.image_path(key)
        if not path or not os.path.exists(path):
            return None
        try:
            data = _torch_load_cpu(path)
            out: Dict[str, torch.Tensor] = {}
            for field in ("clip_context", "y", "latent_motion_frames"):
                t = data.get(field)
                if t is None:
                    out[field] = None
                    continue
                if device is not None:
                    t = t.to(device)
                if dtype is not None and field in ("clip_context", "y"):
                    t = t.to(dtype)
                out[field] = t
            return out
        except Exception as exc:
            logging.warning(f"Failed to load Stage 1 image cache {path}: {exc}")
            return None

    def save_image_cond(
        self,
        key: str,
        clip_context: torch.Tensor,
        y: torch.Tensor,
        latent_motion_frames: Optional[torch.Tensor] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        path = self.image_path(key)
        if not path:
            return None
        payload: Dict[str, Any] = {
            "clip_context": clip_context.detach().cpu(),
            "y": y.detach().cpu(),
            "latent_motion_frames": (
                latent_motion_frames.detach().cpu()
                if latent_motion_frames is not None
                else None
            ),
        }
        if metadata:
            payload["metadata"] = metadata
        atomic_torch_save(payload, path)
        return path
