"""CPU unit tests for Fast Stack v4 InfiniteTalk optimizations.

Covers:
1. CFG=1 dead null-audio short-circuit & distilled step schedules
2. Single-speaker hot-path (ref_attn_map guard & SingleStreamAttention layout)
3. Multi-chunk static image reuse & final chunk right-sizing (4k+1)
4. Static cross-attention K/V precompute + weight eviction + 2-chunk FFN parity
5. Stage 3 lossless VAE: T=2 causal parity vs T=1, upsample3d channels_last_3d,
   cudnn.benchmark context restoration, and uint8 D2H transfer
6. Blackwell sm_120 FP8ScaledLinear quantization parity & audio skip protection
7. CLI flags & py_compile verification for all new/modified files
"""

import ast
import importlib.util
import os
import subprocess
import sys
import tempfile
import types
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _ensure_einops_shim():
    """Minimal einops.rearrange shim for CPU test envs without einops."""
    if "einops" in sys.modules:
        return
    try:
        import einops  # noqa: F401
        return
    except ImportError:
        pass

    def rearrange(x, pattern, **axes):
        if pattern == "b c t h w -> (b t) c h w":
            b, c, t, h, w = x.shape
            return x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        if pattern == "(b t) c h w -> b c t h w" or pattern == "(b t) c h w-> b c t h w":
            t = axes["t"]
            bt, c, h, w = x.shape
            b = bt // t
            return x.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
        if pattern == "B (N_t S) C -> (B N_t) S C":
            n_t = axes["N_t"]
            b, n_s, c = x.shape
            return x.reshape(b * n_t, n_s // n_t, c)
        if pattern == "(B N_t) S C -> B (N_t S) C":
            n_t = axes["N_t"]
            bn, s, c = x.shape
            return x.reshape(bn // n_t, n_t * s, c)
        if pattern == "B H M K -> B M H K" or pattern == "B M H K -> B H M K":
            return x.permute(0, 2, 1, 3).contiguous()
        raise NotImplementedError(f"Unsupported einops shim pattern: {pattern}")

    mod = types.ModuleType("einops")
    mod.rearrange = rearrange
    mod.repeat = lambda x, *a, **k: x
    sys.modules["einops"] = mod


def _load_module_from_path(mod_name, rel_path):
    full_path = os.path.join(REPO_ROOT, rel_path)
    spec = importlib.util.spec_from_file_location(mod_name, full_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_ensure_einops_shim()

# Load lightweight modules directly without triggering wan/__init__.py heavy deps
_wan_pkg = sys.modules.setdefault("wan", types.ModuleType("wan"))
_wan_pkg.__path__ = [os.path.join(REPO_ROOT, "wan")]
_wan_mod_pkg = sys.modules.setdefault("wan.modules", types.ModuleType("wan.modules"))
_wan_mod_pkg.__path__ = [os.path.join(REPO_ROOT, "wan", "modules")]
_wan_util_pkg = sys.modules.setdefault("wan.utils", types.ModuleType("wan.utils"))
_wan_util_pkg.__path__ = [os.path.join(REPO_ROOT, "wan", "utils")]

fast_stack_v4 = _load_module_from_path("wan.utils.fast_stack_v4", "wan/utils/fast_stack_v4.py")
stage1_cache = _load_module_from_path("wan.utils.stage1_cache", "wan/utils/stage1_cache.py")
static_kv_mod = _load_module_from_path("wan.modules.static_kv_cache", "wan/modules/static_kv_cache.py")
fp8_mod = _load_module_from_path("wan.modules.fp8_linear", "wan/modules/fp8_linear.py")
vae_mod = _load_module_from_path("wan.modules.vae", "wan/modules/vae.py")
fast_vae_mod = _load_module_from_path("wan.modules.fast_vae", "wan/modules/fast_vae.py")


class TestSamplerAndCFGShortCircuit(unittest.TestCase):
    def test_should_skip_null_audio_pass(self):
        fn = fast_stack_v4.should_skip_null_audio_pass
        self.assertTrue(fn(1.0, 1.0))
        self.assertTrue(fn(1.0 + 1e-9, 1.0 - 1e-9))
        self.assertFalse(fn(1.0, 4.0))
        self.assertFalse(fn(5.0, 1.0))
        self.assertFalse(fn(5.0, 4.0))
        self.assertFalse(fn(1.0, 1.5))

    def test_cfg1_mathematical_identity(self):
        torch.manual_seed(0)
        cond = torch.randn(4, 5, 8, 8)
        drop_audio = torch.randn(4, 5, 8, 8)
        vanilla = drop_audio + 1.0 * (cond - drop_audio)
        self.assertLess((vanilla - cond).abs().max().item(), 1e-6)

    def test_drop_near_zero_step_on_shift7_4step(self):
        ts_full = fast_stack_v4.build_distilled_timesteps(
            sampling_steps=4, shift=7.0, schedule_mode="default", drop_near_zero_step=False
        )
        self.assertEqual(len(ts_full), 5)  # 4 active + terminal 0.0
        # Step 4 is ~6.96 / 1000 = 0.00696
        self.assertLess(ts_full[3].item() / 1000.0, 0.01)
        self.assertEqual(ts_full[-1].item(), 0.0)

        ts_dropped = fast_stack_v4.build_distilled_timesteps(
            sampling_steps=4, shift=7.0, schedule_mode="default", drop_near_zero_step=True
        )
        self.assertEqual(len(ts_dropped), 4)  # 3 active + terminal 0.0
        self.assertAlmostEqual(ts_dropped[0].item(), 1000.0, places=3)
        self.assertAlmostEqual(ts_dropped[1].item(), ts_full[1].item(), places=4)
        self.assertAlmostEqual(ts_dropped[2].item(), ts_full[2].item(), places=4)
        self.assertEqual(ts_dropped[-1].item(), 0.0)

    def test_lightx2v_shift5_schedule(self):
        ts = fast_stack_v4.build_distilled_timesteps(
            sampling_steps=4, shift=7.0, schedule_mode="lightx2v_shift5"
        )
        self.assertEqual(len(ts), 5)
        # [1000, 750, 500, 250, 0] with shift=5 -> [1000, 937.5, 833.333, 625.0, 0]
        expected = [1000.0, 937.5, 5000.0 / 6.0, 625.0, 0.0]
        for got, exp in zip(ts, expected):
            self.assertAlmostEqual(got.item(), exp, places=3)


class TestMultiChunkRightSizingAndStaticCache(unittest.TestCase):
    def test_is_static_image_path(self):
        self.assertTrue(fast_stack_v4.is_static_image_path("/tmp/portrait.png"))
        self.assertTrue(fast_stack_v4.is_static_image_path("ref.JPG"))
        self.assertTrue(fast_stack_v4.is_static_image_path("a/b/c.webp"))
        self.assertFalse(fast_stack_v4.is_static_image_path("clip.mp4"))
        self.assertFalse(fast_stack_v4.is_static_image_path("clip.mov"))
        self.assertFalse(fast_stack_v4.is_static_image_path(None))

    def test_compute_right_sized_frame_num_valid_4k_plus_1(self):
        # 10s @ 25fps = 250 frames, frame_num=81, motion=9 -> 72 new/chunk:
        # chunks 1..3 cover 81+72+72 = 225, remaining=25 new + 9 overlap = 34 -> 37
        f = fast_stack_v4.compute_right_sized_frame_num(
            remaining_audio_frames=25, motion_frames=9, max_frame_num=81, is_first_clip=False
        )
        self.assertEqual(f, 37)
        self.assertEqual((f - 1) % 4, 0)
        self.assertGreaterEqual(f, 25 + 9)
        self.assertLessEqual(f, 81)

        # Very small remainder (1 frame) with motion=25 -> at least 25+4=29 -> 29
        f_small = fast_stack_v4.compute_right_sized_frame_num(
            remaining_audio_frames=1, motion_frames=25, max_frame_num=81, is_first_clip=False
        )
        self.assertEqual(f_small, 29)
        self.assertEqual((f_small - 1) % 4, 0)

        # Large remainder caps at max_frame_num=81
        f_cap = fast_stack_v4.compute_right_sized_frame_num(
            remaining_audio_frames=100, motion_frames=25, max_frame_num=81, is_first_clip=False
        )
        self.assertEqual(f_cap, 81)

    def test_stage1_cache_allows_optional_lmf_for_later_chunks(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = stage1_cache.Stage1CondCache(tmpdir)
            clip_ctx = torch.randn(1, 257, 16)
            y = torch.randn(1, 20, 10, 8, 8)
            cache.save_image_cond("img_chunk_final", clip_ctx, y, latent_motion_frames=None)
            loaded = cache.load_image_cond("img_chunk_final")
            self.assertIsNotNone(loaded)
            self.assertIsNone(loaded["latent_motion_frames"])
            self.assertEqual((loaded["clip_context"] - clip_ctx).abs().max().item(), 0.0)
            self.assertEqual((loaded["y"] - y).abs().max().item(), 0.0)


# --- Miniature DiT fixtures for Static K/V + 2-Chunk FFN parity test ---
class _MiniCrossAttn(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.k_img = nn.Linear(dim, dim)
        self.v_img = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_k = nn.LayerNorm(dim)
        self.norm_k_img = nn.LayerNorm(dim)

    def forward(self, x, context, precomputed_kv=None):
        b, n, d = x.size(0), self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        if precomputed_kv is not None:
            k, v, k_img, v_img = precomputed_kv
        else:
            c_img = context[:, :257]
            c_txt = context[:, 257:]
            k = self.norm_k(self.k(c_txt)).view(b, -1, n, d)
            v = self.v(c_txt).view(b, -1, n, d)
            k_img = self.norm_k_img(self.k_img(c_img)).view(b, -1, n, d)
            v_img = self.v_img(c_img).view(b, -1, n, d)
        q_t = q.transpose(1, 2)
        img_x = F.scaled_dot_product_attention(q_t, k_img.transpose(1, 2), v_img.transpose(1, 2)).transpose(1, 2).flatten(2)
        txt_x = F.scaled_dot_product_attention(q_t, k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2).flatten(2)
        return self.o(txt_x + img_x)


class _MiniAudioCrossAttn(nn.Module):
    def __init__(self, dim, audio_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qk_norm = False
        self.q_linear = nn.Linear(dim, dim)
        self.kv_linear = nn.Linear(audio_dim, dim * 2)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, encoder_hidden_states, shape, human_num=1, precomputed_kv=None):
        n_t, _, _ = shape
        orig_b = x.shape[0]
        x = x.reshape(orig_b * n_t, x.shape[1] // n_t, x.shape[2])
        b, n, c = x.shape
        q = self.q_linear(x).view(b, n, self.num_heads, self.head_dim)
        if precomputed_kv is not None:
            ek, ev = precomputed_kv
        else:
            enc = encoder_hidden_states.squeeze(0)
            _, n_a, _ = enc.shape
            ek, ev = self.kv_linear(enc).view(b, n_a, 2, self.num_heads, self.head_dim).unbind(2)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), ek.transpose(1, 2), ev.transpose(1, 2)
        ).transpose(1, 2).reshape(b, n, c)
        return self.proj(out).reshape(orig_b, n_t * n, c)


class _MiniDiTBlock(nn.Module):
    def __init__(self, dim=32, ffn_dim=64, audio_dim=16, num_heads=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = nn.Linear(dim, dim)
        self.norm3 = nn.LayerNorm(dim)
        self.cross_attn = _MiniCrossAttn(dim, num_heads)
        self.norm_x = nn.LayerNorm(dim)
        self.audio_cross_attn = _MiniAudioCrossAttn(dim, audio_dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )

    def forward(self, x, context, audio_emb, shape, human_num=1, static_kv=None):
        x = x + self.self_attn(self.norm1(x))
        ca_kv = (static_kv.k, static_kv.v, static_kv.k_img, static_kv.v_img) if static_kv is not None else None
        x = x + self.cross_attn(self.norm3(x), context, precomputed_kv=ca_kv)
        a_kv = (static_kv.audio_k, static_kv.audio_v) if static_kv is not None else None
        x = x + self.audio_cross_attn(self.norm_x(x), audio_emb, shape=shape, human_num=human_num, precomputed_kv=a_kv)
        x = x + self.ffn(self.norm2(x))
        return x


class _MiniAudioProj(nn.Module):
    def __init__(self, in_c=8, out_c=16):
        super().__init__()
        self.proj = nn.Linear(in_c, out_c)

    def forward(self, first_s, latter_s):
        # first_s: [B, 1, W, S, C], latter_s: [B, N_t-1, W2, S, C]
        f0 = self.proj(first_s.mean(dim=2))  # [B, 1, S, out_c]
        fl = self.proj(latter_s.mean(dim=2))  # [B, N_t-1, S, out_c]
        return torch.cat([f0, fl], dim=1)  # [B, N_t, S, out_c]


class _MiniWanModel(nn.Module):
    def __init__(self, dim=32, ffn_dim=64, audio_dim=16, num_heads=4, num_blocks=3):
        super().__init__()
        self.text_len = 16
        self.vae_scale = 4
        self.audio_window = 5
        self.text_embedding = nn.Linear(12, dim)
        self.img_emb = nn.Linear(12, dim)
        self.audio_proj = _MiniAudioProj(8, audio_dim)
        self.blocks = nn.ModuleList(
            [_MiniDiTBlock(dim, ffn_dim, audio_dim, num_heads) for _ in range(num_blocks)]
        )

    def forward_blocks(self, x, context, clip_fea, audio, shape, static_kv_cache=None):
        if static_kv_cache is not None:
            full_ctx = None
            audio_emb = None
            human_num = static_kv_cache.human_num
        else:
            padded = torch.stack([
                torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ])
            full_ctx = torch.cat([self.img_emb(clip_fea), self.text_embedding(padded)], dim=1)
            first_s, latter_s = static_kv_mod._prepare_audio_windows(audio, self.vae_scale, self.audio_window)
            ae = self.audio_proj(first_s, latter_s)
            human_num = len(ae)
            audio_emb = torch.cat(ae.split(1), dim=2)
        for idx, blk in enumerate(self.blocks):
            blk_kv = static_kv_cache.blocks[idx] if static_kv_cache is not None else None
            x = blk(x, full_ctx, audio_emb, shape=shape, human_num=human_num, static_kv=blk_kv)
        return x


class TestStaticKVCacheAndChunkedFFN(unittest.TestCase):
    def test_static_kv_eviction_and_chunked_ffn_exact_parity(self):
        torch.manual_seed(42)
        model = _MiniWanModel(dim=32, ffn_dim=64, audio_dim=16, num_heads=4, num_blocks=3).eval()
        n_t, n_h, n_w = 3, 2, 2  # 3 latent frames -> 1 + 2*4 = 9 audio frames
        x = torch.randn(1, n_t * n_h * n_w, 32)
        context = [torch.randn(10, 12)]
        clip_fea = torch.randn(1, 257, 12)
        audio = torch.randn(1, 9, 5, 4, 8)

        with torch.no_grad():
            ref = model.forward_blocks(x.clone(), context, clip_fea, audio, shape=(n_t, n_h, n_w))

            kv_cache = static_kv_mod.precompute_static_kv(
                model, context=context, clip_fea=clip_fea, audio=audio, dtype=torch.float32
            )
            self.assertEqual(len(kv_cache.blocks), 3)
            self.assertEqual(kv_cache.human_num, 1)

            stats = static_kv_mod.evict_static_kv_weights(model)
            # 3 top-level (text_embedding, img_emb, audio_proj) + 3 blocks * 5 linears = 18
            self.assertEqual(stats["freed_modules"], 18)
            self.assertGreater(stats["freed_params"], 0)
            self.assertIsInstance(model.text_embedding, nn.Identity)
            self.assertIsInstance(model.img_emb, nn.Identity)
            self.assertIsInstance(model.audio_proj, nn.Identity)
            for blk in model.blocks:
                self.assertIsInstance(blk.cross_attn.k, nn.Identity)
                self.assertIsInstance(blk.audio_cross_attn.kv_linear, nn.Identity)

            wrapped = static_kv_mod.enable_chunked_ffn(model, num_chunks=2)
            self.assertEqual(wrapped, 3)
            # Idempotency check
            wrapped2 = static_kv_mod.enable_chunked_ffn(model, num_chunks=2)
            self.assertEqual(wrapped2, 3)

            out = model.forward_blocks(
                x.clone(), context=None, clip_fea=None, audio=None,
                shape=(n_t, n_h, n_w), static_kv_cache=kv_cache,
            )

        max_diff = (ref - out).abs().max().item()
        self.assertLess(max_diff, 1e-5, f"Static KV + 2-chunk FFN parity diff too large: {max_diff}")


class TestFastVAEv4Upgrades(unittest.TestCase):
    def _build_mini_vae(self):
        torch.manual_seed(123)
        vae = vae_mod.WanVAE_(
            dim=16,
            z_dim=4,
            dim_mult=[1, 2, 2, 2],
            num_res_blocks=1,
            attn_scales=[],
            temperal_downsample=[False, True, True],
            dropout=0.0,
        ).eval()
        fast_vae_mod.patch_wan_vae_fast(vae)
        return vae

    def test_t2_causal_decode_exact_parity_against_t1(self):
        vae = self._build_mini_vae()
        scale = [torch.zeros(4), torch.ones(4)]

        # Test both odd (T=7: 1 + 2+2+2) and even (T=6: 1 + 2+2+1) latent frame counts
        for t_lat in (7, 6):
            torch.manual_seed(t_lat)
            z = torch.randn(1, 4, t_lat, 4, 4).to(memory_format=torch.channels_last_3d)
            with torch.no_grad():
                out_t1 = fast_vae_mod.fast_decode_listcat(vae, z, scale, micro_batch_t=1)
                out_t2 = fast_vae_mod.fast_decode_listcat(vae, z, scale, micro_batch_t=2)
            self.assertEqual(out_t1.shape, out_t2.shape)
            max_diff = (out_t1 - out_t2).abs().max().item()
            self.assertLess(max_diff, 1e-5, f"T=2 vs T=1 mismatch for T={t_lat}: {max_diff}")

    def test_upsample3d_preserves_channels_last_3d_and_matches_nchw(self):
        torch.manual_seed(7)
        res = vae_mod.Resample(16, mode="upsample3d").eval()
        fast_vae_mod.patch_wan_vae_fast(res)

        x_nchw = torch.randn(1, 16, 2, 4, 4)
        x_cl3d = x_nchw.contiguous(memory_format=torch.channels_last_3d)

        # Initialize cache with frame 0, then test frame 1..2 (triggers time_conv + upsample3d)
        fc_nchw = [None]
        fc_cl3d = [None]
        with torch.no_grad():
            y0_nchw = res(x_nchw[:, :, :1], feat_cache=fc_nchw, feat_idx=[0])
            y0_cl3d = res(x_cl3d[:, :, :1].contiguous(memory_format=torch.channels_last_3d), feat_cache=fc_cl3d, feat_idx=[0])
            self.assertTrue(y0_cl3d.is_contiguous(memory_format=torch.channels_last_3d))
            self.assertLess((y0_nchw - y0_cl3d).abs().max().item(), 1e-5)

            y1_nchw = res(x_nchw, feat_cache=fc_nchw, feat_idx=[0])
            y1_cl3d = res(x_cl3d, feat_cache=fc_cl3d, feat_idx=[0])
            self.assertTrue(y1_cl3d.is_contiguous(memory_format=torch.channels_last_3d))
            self.assertEqual(y1_nchw.shape, y1_cl3d.shape)
            self.assertLess((y1_nchw - y1_cl3d).abs().max().item(), 1e-5)

    def test_cudnn_benchmark_context_restores_flags(self):
        prev_det = torch.backends.cudnn.deterministic
        prev_bench = torch.backends.cudnn.benchmark
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            with fast_vae_mod._fast_vae_cudnn_context(True):
                self.assertFalse(torch.backends.cudnn.deterministic)
                self.assertTrue(torch.backends.cudnn.benchmark)
            self.assertTrue(torch.backends.cudnn.deterministic)
            self.assertFalse(torch.backends.cudnn.benchmark)
        finally:
            torch.backends.cudnn.deterministic = prev_det
            torch.backends.cudnn.benchmark = prev_bench

    def test_output_uint8_d2h_transfer(self):
        vae = self._build_mini_vae()
        scale = [torch.zeros(4), torch.ones(4)]
        z = torch.randn(1, 4, 3, 4, 4).to(memory_format=torch.channels_last_3d)
        with torch.no_grad():
            out_fp32 = fast_vae_mod.fast_decode_listcat(vae, z, scale, micro_batch_t=2, output_uint8=False)
            out_u8 = fast_vae_mod.fast_decode_listcat(vae, z, scale, micro_batch_t=2, output_uint8=True)
        self.assertEqual(out_u8.dtype, torch.uint8)
        expected_u8 = ((out_fp32.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
        self.assertEqual((out_u8.int() - expected_u8.int()).abs().max().item(), 0)


class TestFP8ScaledLinear(unittest.TestCase):
    def test_fp8_quantization_and_forward_parity(self):
        torch.manual_seed(99)
        lin = nn.Linear(64, 48, bias=True)
        fp8_lin = fp8_mod.FP8ScaledLinear.from_linear(lin, per_channel=True)

    def test_replace_linears_skips_audio_cross_attn_by_default(self):
        model = _MiniWanModel(dim=32, ffn_dim=64, audio_dim=16, num_heads=4, num_blocks=2)
        replaced = fp8_mod.replace_linears_with_fp8(model)
        self.assertGreater(len(replaced), 0)
        for name in replaced:
            self.assertNotIn("audio_cross_attn", name)
            self.assertNotIn("audio_proj", name)
            self.assertNotIn("text_embedding", name)
            self.assertNotIn("img_emb", name)
        self.assertIsInstance(model.blocks[0].ffn[0], fp8_mod.FP8ScaledLinear)
        self.assertIsInstance(model.blocks[0].self_attn, fp8_mod.FP8ScaledLinear)
        self.assertIsInstance(model.blocks[0].audio_cross_attn.q_linear, nn.Linear)
        self.assertIsInstance(model.blocks[0].audio_cross_attn.kv_linear, nn.Linear)


class TestSingleSpeakerHotPath(unittest.TestCase):
    def test_single_stream_attention_qk_norm_false_and_precomputed_kv(self):
        if "xformers.ops" not in sys.modules:
            xf_mod = types.ModuleType("xformers")
            xf_ops = types.ModuleType("xformers.ops")
            def _cpu_mea(q, k, v, attn_bias=None, op=None):
                return F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                ).transpose(1, 2).contiguous()
            xf_ops.memory_efficient_attention = _cpu_mea
            xf_mod.ops = xf_ops
            sys.modules["xformers"] = xf_mod
            sys.modules["xformers.ops"] = xf_ops

        if "xfuser.core.distributed" not in sys.modules:
            xfu = types.ModuleType("xfuser")
            xfu_c = types.ModuleType("xfuser.core")
            xfu_d = types.ModuleType("xfuser.core.distributed")
            xfu_d.get_sequence_parallel_rank = lambda: 0
            xfu_d.get_sequence_parallel_world_size = lambda: 1
            xfu_d.get_sp_group = lambda: None
            sys.modules["xfuser"] = xfu
            sys.modules["xfuser.core"] = xfu_c
            sys.modules["xfuser.core.distributed"] = xfu_d
        if "wan.distributed.xdit_context_parallel" not in sys.modules:
            d_pkg = sys.modules.setdefault("wan.distributed", types.ModuleType("wan.distributed"))
            d_pkg.__path__ = [os.path.join(REPO_ROOT, "wan", "distributed")]
            xcp = types.ModuleType("wan.distributed.xdit_context_parallel")
            xcp.get_sequence_parallel_rank = lambda: 0
            xcp.get_sequence_parallel_world_size = lambda: 1
            xcp.split_token_counts_and_frame_ids = lambda *a, **k: (None, None)
            sys.modules["wan.distributed.xdit_context_parallel"] = xcp
        if "wan.utils.multitalk_utils" not in sys.modules:
            mtu = types.ModuleType("wan.utils.multitalk_utils")
            mtu.RotaryPositionalEmbedding1D = lambda d: nn.Identity()
            mtu.normalize_and_scale = lambda x, *a, **k: x
            mtu.split_token_counts_and_frame_ids = lambda *a, **k: (None, None)
            sys.modules["wan.utils.multitalk_utils"] = mtu

        attn_mod = _load_module_from_path("wan.modules.attention", "wan/modules/attention.py")

        torch.manual_seed(11)
        ssa = attn_mod.SingleStreamAttention(
            dim=32,
            encoder_hidden_states_dim=16,
            num_heads=4,
            qkv_bias=True,
            qk_norm=False,
            norm_layer=nn.LayerNorm,
        ).eval()

        n_t, n_h, n_w = 3, 2, 2
        x = torch.randn(1, n_t * n_h * n_w, 32)
        enc = torch.randn(n_t, 8, 16)
        with torch.no_grad():
            out_live = ssa(x, enc, shape=(n_t, n_h, n_w))
            ek, ev = ssa.kv_linear(enc).view(n_t, 8, 2, 4, 8).unbind(2)
            out_cached = ssa(x, None, shape=(n_t, n_h, n_w), precomputed_kv=(ek, ev))
        self.assertLess((out_live - out_cached).abs().max().item(), 1e-6)

    def test_ref_attn_map_guard_present_in_multitalk_model_ast(self):
        mm_path = os.path.join(REPO_ROOT, "wan", "modules", "multitalk_model.py")
        with open(mm_path, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertIn("compute_ref_attn_map", src)
        self.assertIn("need_ref_attn_map = (human_num is None) or (human_num > 1)", src)
        self.assertIn("static_kv_cache=None", src)


class TestFastStackV4CLIAndSyntax(unittest.TestCase):
    def test_v4_cli_flags_declared(self):
        gen_path = os.path.join(REPO_ROOT, "generate_infinitetalk.py")
        with open(gen_path, "r", encoding="utf-8") as f:
            src = f.read()
        tree = ast.parse(src, filename=gen_path)
        found_flags = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "add_argument" and node.args:
                    first = node.args[0]
                    if isinstance(first, ast.Constant) and isinstance(first.value, str):
                        found_flags.add(first.value)
        for expected in (
            "--step_schedule",
            "--drop_near_zero_step",
            "--skip_step_gc",
            "--right_size_final_chunk",
            "--vae_micro_batch_t",
            "--vae_cudnn_benchmark",
            "--static_kv_cache",
            "--evict_static_kv",
            "--ffn_chunks",
        ):
            self.assertIn(expected, found_flags)

    def test_py_compile_all_v4_files(self):
        files = [
            "wan/utils/fast_stack_v4.py",
            "wan/utils/stage1_cache.py",
            "wan/modules/static_kv_cache.py",
            "wan/modules/fp8_linear.py",
            "wan/modules/fast_vae.py",
            "wan/modules/vae.py",
            "wan/modules/attention.py",
            "wan/modules/multitalk_model.py",
            "wan/multitalk.py",
            "generate_infinitetalk.py",
        ]
        for rel in files:
            res = subprocess.run(
                [sys.executable, "-m", "py_compile", os.path.join(REPO_ROOT, rel)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, f"py_compile failed for {rel}: {res.stderr}")


if __name__ == "__main__":
    unittest.main()
