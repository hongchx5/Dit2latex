"""Numerical and integration tests: python scripts/test_local_attention.py."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from einops import rearrange

from config.config_loader import FitConfig, load_config
from models.dit.attention import SelfAttention, CrossAttention, rms_norm
from models.dit.dit import DiT


def reference_self(module, x, coords, gh, gw):
    """Dense reference with non-cyclic shifted coordinates, no window helpers."""
    qkv = rearrange(module.qkv(x), "b n (h d t) -> t b h n d", h=module.num_heads, t=3)
    q, k, v = qkv.unbind(0)
    if module.rotary is not None:
        q, k = module.rotary(q, k, coords)
    if module.qk_norm:
        q, k = rms_norm(q), rms_norm(k)
    scores = (q @ k.transpose(-1, -2)) * module.scale
    if module.attention_type != "global":
        wh, ww = min(gh, module.window_size[0]), min(gw, module.window_size[1])
        shifted = module.attention_type == "shifted_local"
        sh = wh // 2 if shifted and gh > wh else 0
        sw = ww // 2 if shifted and gw > ww else 0
        rows = torch.arange(gh, device=x.device).repeat_interleave(gw)
        cols = torch.arange(gw, device=x.device).repeat(gh)
        groups_h = torch.div(rows - sh, wh, rounding_mode="floor")
        groups_w = torch.div(cols - sw, ww, rounding_mode="floor")
        allowed = ((groups_h[:, None] == groups_h[None, :])
                   & (groups_w[:, None] == groups_w[None, :]))
        scores = scores.masked_fill(~allowed, float("-inf"))
    out = scores.softmax(-1) @ v
    return module.proj(rearrange(out, "b h n d -> b n (h d)"))


class AttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(1234)

    def test_self_outputs_and_gradients(self):
        for gh, gw in ((16, 32), (5, 37), (2, 64), (1, 1), (9, 11), (37, 5)):
            for kind in ("global", "local", "shifted_local"):
                with self.subTest(grid=(gh, gw), kind=kind):
                    actual = SelfAttention(32, 2, attention_type=kind).double()
                    expected = copy.deepcopy(actual)
                    x = torch.randn(2, gh * gw, 32, dtype=torch.float64, requires_grad=True)
                    xr = x.detach().clone().requires_grad_()
                    coords = DiT._make_coords(gh, gw, x.device)
                    out = actual(x, coords, gh, gw)
                    ref = reference_self(expected, xr, coords, gh, gw)
                    torch.testing.assert_close(out, ref, atol=1e-10, rtol=1e-8)
                    weights = torch.randn_like(out)
                    (out * weights).sum().backward()
                    (ref * weights).sum().backward()
                    torch.testing.assert_close(x.grad, xr.grad, atol=1e-9, rtol=1e-7)
                    self.assertGreater(x.grad.abs().sum().item(), 0)
                    for p, pr in zip(actual.parameters(), expected.parameters()):
                        torch.testing.assert_close(p.grad, pr.grad, atol=1e-8, rtol=1e-7)

    def test_cross_padding_and_gradients(self):
        for padding in (None, torch.tensor([[False, False, True], [True, True, True]])):
            actual = CrossAttention(32, 24, 2).double()
            expected = copy.deepcopy(actual)
            x = torch.randn(2, 7, 32, dtype=torch.float64, requires_grad=True)
            ctx = torch.randn(2, 3, 24, dtype=torch.float64, requires_grad=True)
            xr, cr = x.detach().clone().requires_grad_(), ctx.detach().clone().requires_grad_()
            out = actual(x, ctx, padding)
            q = rearrange(expected.to_q(xr), "b n (h d) -> b h n d", h=2)
            kv = rearrange(expected.to_kv(cr), "b m (h d t) -> t b h m d", h=2, t=2)
            k, v = kv.unbind(0)
            scores = (q @ k.transpose(-1, -2)) * expected.scale
            if padding is not None:
                allowed = ~padding
                has_keys = allowed.any(-1)
                scores = scores.masked_fill(~(allowed | ~has_keys[:, None])[:, None, None, :], float("-inf"))
            ref = expected.proj(rearrange(scores.softmax(-1) @ v, "b h n d -> b n (h d)"))
            if padding is not None:
                ref = ref.masked_fill(~has_keys[:, None, None], 0)
            torch.testing.assert_close(out, ref, atol=1e-10, rtol=1e-8)
            weights = torch.randn_like(out)
            (out * weights).sum().backward()
            (ref * weights).sum().backward()
            for left, right in ((x.grad, xr.grad), (ctx.grad, cr.grad)):
                torch.testing.assert_close(left, right, atol=1e-9, rtol=1e-7)
                self.assertTrue(torch.isfinite(left).all())
            for p, pr in zip(actual.parameters(), expected.parameters()):
                torch.testing.assert_close(p.grad, pr.grad, atol=1e-9, rtol=1e-7)
            if padding is not None:
                changed = ctx.detach().clone()
                changed[padding] += 1000
                torch.testing.assert_close(actual(x.detach(), changed, padding), out.detach())
                self.assertEqual(out[1].count_nonzero().item(), 0)

    def test_eval_disables_dropout(self):
        for kind in ("global", "local", "shifted_local"):
            module = SelfAttention(32, 2, dropout=0.8, attention_type=kind).eval()
            x = torch.randn(2, 45, 32)
            coords = DiT._make_coords(5, 9, x.device)
            torch.testing.assert_close(module(x, coords, 5, 9), reference_self(module, x, coords, 5, 9))
        cross = CrossAttention(32, 24, 2, dropout=0.8).eval()
        x, ctx = torch.randn(2, 7, 32), torch.randn(2, 3, 24)
        torch.testing.assert_close(cross(x, ctx), cross(x, ctx))

    def test_cpu_bf16_sdpa_inputs(self):
        sdpa = torch.nn.functional.scaled_dot_product_attention
        for kind in ("global", "local", "shifted_local"):
            module = SelfAttention(32, 2, attention_type=kind)
            x = torch.randn(2, 185, 32, requires_grad=True)
            coords = DiT._make_coords(5, 37, x.device)
            with patch("models.dit.attention.F.scaled_dot_product_attention", wraps=sdpa) as call:
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    out = module(x, coords, 5, 37)
                q, k, v = call.call_args.args[:3]
                self.assertEqual((q.dtype, k.dtype, v.dtype), (torch.bfloat16,) * 3)
                self.assertEqual(q.ndim, 4)
            out.float().square().mean().backward()
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_model_config_and_512_tokens(self):
        cfg = load_config(str(Path(__file__).resolve().parents[1] / "config/default.yaml"))
        self.assertEqual(cfg.data.fit.max_patch, 512)
        self.assertEqual(FitConfig().max_patch, 512)
        self.assertEqual(cfg.model.dit.patch_size, 4)
        self.assertEqual(cfg.model.dit.attention_pattern, "local_shift_global")
        for caption in (False, True):
            model = DiT(hidden_dim=32, num_heads=2, depth=12, patch_size=4,
                        context_dim=32, use_caption=caption)
            self.assertEqual([b.self_attn.attention_type for b in model.blocks],
                             ["local", "shifted_local", "global"] * 4)
            # Exercise attention gradients beyond AdaLN-Zero and the zero output head.
            with torch.no_grad():
                model.final_proj.weight.normal_(std=0.01)
                for block in model.blocks:
                    block.adaln.mlp[1].bias.fill_(0.1)
            z = torch.randn(1, 8, 64, 128)
            style = torch.randn(1, 4, 32)
            cap = torch.randn(1, 6, 32) if caption else None
            mask = torch.tensor([[False, False, False, True, True, True]]) if caption else None
            out = model(z, style, style.mean(1), cap, mask, torch.tensor([10]))
            self.assertEqual(out.shape, (1, 4, 64, 128))
            out.square().mean().backward()
            for block in model.blocks:
                grad = block.self_attn.qkv.weight.grad
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().sum().item(), 0)
        baseline = DiT(hidden_dim=32, num_heads=2, depth=12, attention_pattern="global")
        self.assertTrue(all(b.self_attn.attention_type == "global" for b in baseline.blocks))

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            DiT(hidden_dim=32, num_heads=2, attention_pattern="unknown")
        with self.assertRaises(ValueError):
            SelfAttention(32, 2, window_size=(0, 8))
        module = SelfAttention(32, 2, attention_type="local")
        with self.assertRaises(ValueError):
            module(torch.randn(1, 4, 32), torch.zeros(4, 2), 2, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
