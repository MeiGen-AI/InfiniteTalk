"""Unit tests for Fast Wan 3D VAE optimizations and Stage 1 conditioning cache."""

import ast
import copy
import os
import subprocess
import sys
import tempfile
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

import types

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _ensure_lightweight_wan_pkg():
    """Allow importing wan.modules.vae / fast_vae / stage1_cache without optional deps like easydict."""
    try:
        import wan  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    for pkg_name, rel_dir in (
        ("wan", "wan"),
        ("wan.modules", os.path.join("wan", "modules")),
        ("wan.utils", os.path.join("wan", "utils")),
    ):
        if pkg_name not in sys.modules:
            mod = types.ModuleType(pkg_name)
            mod.__path__ = [os.path.join(REPO_ROOT, rel_dir)]
            sys.modules[pkg_name] = mod


def _ensure_einops_fallback():
    try:
        import einops  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    mod = types.ModuleType("einops")

    def rearrange(x, pattern, **axes):
        if pattern == "b c t h w -> (b t) c h w":
            b, c, t, h, w = x.shape
            return x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        norm = " ".join(pattern.replace("->", " -> ").split())
        if norm == "(b t) c h w -> b c t h w":
            bt, c, h, w = x.shape
            b = axes.get("b", bt // axes["t"]) if "t" in axes else axes["b"]
            return x.reshape(b, bt // b, c, h, w).permute(0, 2, 1, 3, 4)
        raise NotImplementedError(f"Unsupported rearrange pattern in fallback: {pattern}")

    mod.rearrange = rearrange
    sys.modules["einops"] = mod


_ensure_lightweight_wan_pkg()
_ensure_einops_fallback()

from wan.modules.fast_vae import (
    FusedRMSSiLU,
    _lab_to_rgb_torch,
    _rgb_to_lab_torch,
    fast_decode_listcat,
    match_and_blend_colors_gpu,
    patch_wan_vae_fast,
    triton_rms_norm,
)
from wan.modules.vae import CausalConv3d, RMS_norm, ResidualBlock, Upsample, WanVAE_
from wan.utils.stage1_cache import (
    Stage1CondCache,
    atomic_torch_save,
    sha256_file,
    sha256_text,
)


class TestFastWanVAE(unittest.TestCase):
    def test_causal_conv3d_spatial_padding_equivalence(self):
        torch.manual_seed(0)
        conv_ref = CausalConv3d(4, 6, kernel_size=(3, 3, 3), padding=(1, 1, 1)).eval()
        conv_fast = copy.deepcopy(conv_ref).eval()
        patch_wan_vae_fast(conv_fast)

        # Iteration 0 (no cache_x)
        x0 = torch.randn(1, 4, 2, 8, 8)
        with torch.no_grad():
            out_ref_0 = conv_ref(x0)
            out_fast_0 = conv_fast(x0)
        self.assertLess((out_ref_0 - out_fast_0).abs().max().item(), 1e-6)

        # Iteration >= 1 (with temporal cache_x of length 2 -> pad_t becomes 0)
        cache_x = torch.randn(1, 4, 2, 8, 8)
        x1 = torch.randn(1, 4, 1, 8, 8)
        with torch.no_grad():
            out_ref_1 = conv_ref(x1, cache_x=cache_x)
            out_fast_1 = conv_fast(x1, cache_x=cache_x)
        self.assertLess((out_ref_1 - out_fast_1).abs().max().item(), 1e-6)
        self.assertEqual(conv_fast.padding, (0, 1, 1))
        self.assertEqual(conv_fast._pad_t, 2)

    def test_rms_norm_and_fused_silu_fallback_equivalence(self):
        torch.manual_seed(1)
        for use_bias in (False, True):
            rms = RMS_norm(16, channel_first=True, images=False, bias=use_bias).eval()
            with torch.no_grad():
                rms.gamma.copy_(torch.randn_like(rms.gamma))
                if use_bias:
                    rms.bias.copy_(torch.randn_like(rms.bias))
            x = torch.randn(1, 16, 2, 6, 6)
            with torch.no_grad():
                ref_norm = rms(x)
                fast_norm = triton_rms_norm(x, rms.gamma, rms.bias, rms.scale, fuse_silu=False)
                self.assertLess((ref_norm - fast_norm).abs().max().item(), 1e-6)

                ref_silu = F.silu(ref_norm)
                fused_mod = FusedRMSSiLU(rms)
                fast_silu = fused_mod(x)
                self.assertLess((ref_silu - fast_silu).abs().max().item(), 1e-6)

    def test_residual_block_fusion_and_idempotency(self):
        torch.manual_seed(2)
        block_ref = ResidualBlock(8, 8).eval()
        block_fast = copy.deepcopy(block_ref).eval()
        patch_wan_vae_fast(block_fast)
        # Calling twice must be a no-op
        patch_wan_vae_fast(block_fast)

        self.assertIsInstance(block_fast.residual[0], FusedRMSSiLU)
        self.assertIsInstance(block_fast.residual[1], nn.Identity)
        self.assertIsInstance(block_fast.residual[3], FusedRMSSiLU)
        self.assertIsInstance(block_fast.residual[4], nn.Identity)

        x = torch.randn(1, 8, 2, 6, 6)
        with torch.no_grad():
            out_ref = block_ref(x)
            out_fast = block_fast(x)
        self.assertLess((out_ref - out_fast).abs().max().item(), 1e-5)

    def test_fast_decode_listcat_matches_original_wan_vae(self):
        torch.manual_seed(3)
        tiny_cfg = dict(
            dim=8,
            z_dim=4,
            dim_mult=[1, 2],
            num_res_blocks=1,
            attn_scales=[],
            temperal_downsample=[False],
            dropout=0.0,
        )
        vae_ref = WanVAE_(**tiny_cfg).eval()
        vae_fast = copy.deepcopy(vae_ref).eval()
        patch_wan_vae_fast(vae_fast)

        z = torch.randn(1, 4, 3, 4, 4)
        mean = torch.zeros(4)
        inv_std = torch.ones(4)
        scale = [mean, inv_std]
        with torch.no_grad():
            out_ref = vae_ref.decode(z, scale).float().clamp_(-1, 1)
            out_fast = fast_decode_listcat(vae_fast, z, scale)
        self.assertEqual(out_ref.shape, out_fast.shape)
        self.assertLess((out_ref - out_fast).abs().max().item(), 1e-5)

        # Verify WanVAE wrapper enable_fast_decode leaves encoder weights in FP32 while decoding in BF16
        from wan.modules.vae import WanVAE

        wrapper = object.__new__(WanVAE)
        wrapper.dtype = torch.float32
        wrapper.device = torch.device("cpu")
        wrapper.mean = mean
        wrapper.std = inv_std
        wrapper.scale = [mean, inv_std]
        wrapper.model = copy.deepcopy(vae_ref).eval()
        wrapper._fast_vae = False
        wrapper._fast_vae_dtype = None
        wrapper._fast_vae_scale = None
        wrapper.enable_fast_decode(dtype=torch.bfloat16)
        self.assertTrue(wrapper._fast_vae)
        self.assertEqual(next(wrapper.model.encoder.parameters()).dtype, torch.float32)
        self.assertEqual(next(wrapper.model.decoder.parameters()).dtype, torch.bfloat16)
        decoded = wrapper.decode([z.squeeze(0)])
        self.assertEqual(len(decoded), 1)
        self.assertEqual(decoded[0].shape, out_ref.squeeze(0).shape)
        self.assertEqual(decoded[0].dtype, torch.float32)

    def test_rgb_lab_roundtrip_and_color_transfer(self):
        torch.manual_seed(4)
        # Check sRGB <-> CIE-Lab round-trip across the full [0, 1] gamut
        rgb = torch.rand(4, 16, 16, 3, dtype=torch.float32)
        lab = _rgb_to_lab_torch(rgb)
        rgb_rec = _lab_to_rgb_torch(lab)
        self.assertLess((rgb - rgb_rec).abs().max().item(), 2e-4)

        # Check D65 white point: sRGB (1, 1, 1) -> Lab (100, 0, 0) and black (0, 0, 0) -> (0, 0, 0)
        bw = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=torch.float32)
        bw_lab = _rgb_to_lab_torch(bw)
        self.assertLess((bw_lab[0] - torch.tensor([0.0, 0.0, 0.0])).abs().max().item(), 1e-3)
        self.assertLess((bw_lab[1] - torch.tensor([100.0, 0.0, 0.0])).abs().max().item(), 5e-2)

        # Check match_and_blend_colors_gpu strength=0 identity, invalid strength, and blending
        src = torch.rand(1, 3, 5, 16, 16) * 2.0 - 1.0
        ref = torch.rand(1, 3, 1, 16, 16) * 2.0 - 1.0
        self.assertTrue(torch.equal(match_and_blend_colors_gpu(src, ref, 0.0, device='cpu'), src))
        with self.assertRaises(ValueError):
            match_and_blend_colors_gpu(src, ref, 1.5, device='cpu')
        matched_full = match_and_blend_colors_gpu(src, ref, 1.0, device='cpu')
        matched_half = match_and_blend_colors_gpu(src, ref, 0.5, device='cpu')
        self.assertEqual(matched_full.shape, src.shape)
        self.assertEqual(matched_full.dtype, src.dtype)
        self.assertGreaterEqual(matched_full.min().item(), -1.0)
        self.assertLessEqual(matched_full.max().item(), 1.0)
        self.assertLess((matched_half - (0.5 * matched_full + 0.5 * src)).abs().max().item(), 1e-5)

        # Optional exact parity check against skimage if installed in this Python env
        try:
            from skimage import color as skcolor
            import numpy as np

            lab_sk = torch.from_numpy(skcolor.rgb2lab(rgb[0].numpy()).astype(np.float32))
            self.assertLess((lab[0] - lab_sk).abs().max().item(), 2e-3)
        except ImportError:
            pass


class TestStage1CondCache(unittest.TestCase):
    def test_disabled_cache_is_noop(self):
        cache = Stage1CondCache(None)
        self.assertFalse(cache.enabled)
        self.assertIsNone(cache.t5_path('k'))
        self.assertIsNone(cache.load_t5('k'))
        self.assertIsNone(cache.save_t5('k', [torch.zeros(2)], [torch.zeros(2)]))
        self.assertIsNone(cache.load_image_cond('k'))
        self.assertIsNone(
            cache.save_image_cond('k', torch.zeros(1), torch.zeros(1), torch.zeros(1))
        )

    def test_key_determinism_and_sensitivity(self):
        k1 = Stage1CondCache.t5_key('hello world', 'bad quality', max_len=512, dtype=torch.bfloat16)
        k2 = Stage1CondCache.t5_key('hello world', 'bad quality', max_len=512, dtype=torch.bfloat16)
        k3 = Stage1CondCache.t5_key('hello world!', 'bad quality', max_len=512, dtype=torch.bfloat16)
        k4 = Stage1CondCache.t5_key('hello world', 'bad quality', max_len=256, dtype=torch.bfloat16)
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)
        self.assertNotEqual(k1, k4)

        with tempfile.TemporaryDirectory() as tmpdir:
            img_a = os.path.join(tmpdir, 'a.bin')
            img_b = os.path.join(tmpdir, 'b.bin')
            with open(img_a, 'wb') as f:
                f.write(b'image-bytes-v1')
            with open(img_b, 'wb') as f:
                f.write(b'image-bytes-v2')
            ik1 = Stage1CondCache.image_key(img_a, 480, 832, 81, dtype=torch.bfloat16)
            ik2 = Stage1CondCache.image_key(img_a, 480, 832, 81, dtype=torch.bfloat16)
            ik3 = Stage1CondCache.image_key(img_b, 480, 832, 81, dtype=torch.bfloat16)
            ik4 = Stage1CondCache.image_key(img_a, 720, 1280, 81, dtype=torch.bfloat16)
            self.assertEqual(ik1, ik2)
            self.assertNotEqual(ik1, ik3)
            self.assertNotEqual(ik1, ik4)

    def test_t5_and_image_roundtrip_bit_exact(self):
        torch.manual_seed(5)
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = Stage1CondCache(tmpdir)
            self.assertTrue(cache.enabled)

            # T5 miss -> save -> hit (0.0 max abs diff)
            t5_key = cache.t5_key('prompt a', 'neg a')
            self.assertIsNone(cache.load_t5(t5_key))
            ctx = [torch.randn(12, 32, dtype=torch.bfloat16)]
            ctx_null = [torch.randn(8, 32, dtype=torch.bfloat16)]
            saved_t5 = cache.save_t5(t5_key, ctx, ctx_null)
            self.assertTrue(os.path.isfile(saved_t5))
            loaded_ctx, loaded_null = cache.load_t5(t5_key)
            self.assertEqual((ctx[0] - loaded_ctx[0]).abs().max().item(), 0.0)
            self.assertEqual((ctx_null[0] - loaded_null[0]).abs().max().item(), 0.0)

            # Image cond miss -> save -> hit (0.0 max abs diff)
            img_file = os.path.join(tmpdir, 'ref.png')
            with open(img_file, 'wb') as f:
                f.write(b'fake-png-content')
            img_key = cache.image_key(img_file, 480, 832, 81, dtype=torch.bfloat16)
            self.assertIsNone(cache.load_image_cond(img_key))
            clip_ctx = torch.randn(1, 257, 16, dtype=torch.bfloat16)
            y = torch.randn(1, 20, 21, 8, 8, dtype=torch.bfloat16)
            lmf = torch.randn(16, 1, 8, 8, dtype=torch.float32)
            saved_img = cache.save_image_cond(img_key, clip_ctx, y, lmf)
            self.assertTrue(os.path.isfile(saved_img))
            loaded = cache.load_image_cond(img_key, dtype=torch.bfloat16)
            self.assertEqual((clip_ctx - loaded['clip_context']).abs().max().item(), 0.0)
            self.assertEqual((y - loaded['y']).abs().max().item(), 0.0)
            self.assertEqual((lmf - loaded['latent_motion_frames']).abs().max().item(), 0.0)
            # Ensure no leftover .tmp files exist after atomic_torch_save
            leftover = [f for f in os.listdir(tmpdir) if '.tmp.' in f]
            self.assertEqual(leftover, [])


class TestCLIAndSyntax(unittest.TestCase):
    def test_generate_infinitetalk_cli_flags_declared(self):
        gen_path = os.path.join(REPO_ROOT, 'generate_infinitetalk.py')
        with open(gen_path, 'r', encoding='utf-8') as f:
            src = f.read()
        tree = ast.parse(src, filename=gen_path)
        found_flags = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == 'add_argument' and node.args:
                    first = node.args[0]
                    if isinstance(first, ast.Constant) and isinstance(first.value, str):
                        found_flags.add(first.value)
        for expected in ('--fast_vae', '--vae_dtype', '--cond_cache_dir'):
            self.assertIn(expected, found_flags)

    def test_py_compile_all_modified_files(self):
        files = [
            'wan/modules/fast_vae.py',
            'wan/modules/vae.py',
            'wan/utils/stage1_cache.py',
            'wan/utils/multitalk_utils.py',
            'wan/multitalk.py',
            'generate_infinitetalk.py',
        ]
        for rel in files:
            res = subprocess.run(
                [sys.executable, '-m', 'py_compile', os.path.join(REPO_ROOT, rel)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, f'py_compile failed for {rel}: {res.stderr}')


if __name__ == '__main__':
    unittest.main()
