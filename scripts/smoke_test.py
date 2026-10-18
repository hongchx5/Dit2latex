"""FiT 可变分辨率 + caption 开关端到端冒烟验证。

覆盖：
1. FiT 动态分桶：dataset 按 patch 预算缩放并按尺寸分桶。
2. caption 开启（use_caption=True）：DiT 前向/反向 + pipeline + DDIM。
3. caption 关闭（use_caption=False）：DiT 前向/反向（caption_seq=None）+ pipeline + DDIM。

运行：python scripts/smoke_test.py
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_image(path, w, h):
    img = Image.new("RGB", (w, h), (255, 255, 255))
    ImageDraw.Draw(img).text((w // 10, h // 3), "x+1", fill=(0, 0, 0))
    img.save(path)


class FakePerceptual(torch.nn.Module):
    def forward(self, x, y):
        return F.mse_loss(x, y)


def _build_pipe(use_caption, use_local_enhance=False, local_enhance_kernel=3):
    from models.vae import OfflineVAE
    from models.style_encoder import OfflineStyleEncoder
    from models.caption_encoder import CaptionEncoder
    from models.dit.dit import DiT
    from models.pipeline import DiTtolatexPipeline
    from diffusion.noise_schedule import NoiseSchedule

    H = 192
    heads = 3
    vae = OfflineVAE(latent_dim=4, f=8).to(DEV)
    style_enc = OfflineStyleEncoder(feature_dim=H).to(DEV)
    cap_enc = CaptionEncoder(
        vocab_size=112, hidden_dim=H, max_len=256, num_layers=1,
        num_heads=heads, dropout=0.1, max_depth=8,
    ).to(DEV) if use_caption else None
    dit = DiT(hidden_dim=H, num_heads=heads, depth=3, patch_size=2, in_channels=8, out_channels=8,
              latent_dim=4, context_dim=H, use_caption=use_caption,
              local_enhance=use_local_enhance,
              local_enhance_kernel=local_enhance_kernel).to(DEV)
    ns = NoiseSchedule(num_timesteps=100, beta_schedule="cosine", device=DEV)
    pipe = DiTtolatexPipeline(
        vae=vae, style_encoder=style_enc, caption_encoder=cap_enc, dit=dit,
        noise_schedule=ns, perceptual_loss=FakePerceptual(),
        perceptual_loss_weight=0.0, cfg_dropout_rate=0.1,
        structure_loss_weight=0.05, device=str(DEV),
    ).to(DEV)
    return pipe


def test_fit_bucket():
    from data.dataset import HandwrittenFormulaDataset, bucket_collate
    from torch.utils.data import DataLoader

    tmp = tempfile.mkdtemp(prefix="fit_ds_")
    try:
        os.makedirs(os.path.join(tmp, "print"))
        os.makedirs(os.path.join(tmp, "style1"))
        # 多种宽高比
        make_image(os.path.join(tmp, "print", "square.png"), 256, 256)
        make_image(os.path.join(tmp, "print", "wide.png"), 512, 128)
        make_image(os.path.join(tmp, "print", "narrow.png"), 128, 512)
        make_image(os.path.join(tmp, "print", "tiny.png"), 300, 20)   # 应被 min_height 过滤
        for i in range(6):
            make_image(os.path.join(tmp, "style1", f"s{i}.png"), 300, 128)

        ds = HandwrittenFormulaDataset(
            data_root=tmp,
            max_patch=192,
            patch_size=16,
            multiple=8,
            min_height=64,
            batch_size=2,
            drop_last=True,
            seed=42,
            repeats_per_image=1,
            styles_per_repeat=1,
            style_as_tensor=True,
            vae_f=8,
            use_caption=False,
        )
        assert len(ds.print_images) == 3, f"expected 3 kept, got {len(ds.print_images)}"
        assert "tiny.png" not in ds.print_images, "tiny.png should be discarded by min_height"
        print(f"[1] FiT filtering: {len(ds.print_images)} images kept, tiny discarded OK")

        # 验证 build_batches 每个 batch 内尺寸一致
        batches = ds.build_batches(epoch=0)
        for batch in batches:
            sizes = {ds.bucket_of_sample[i] for i in batch}
            assert len(sizes) == 1, f"mixed sizes in batch: {sizes}"
        print(f"[1] FiT batches: {len(batches)} batches, all uniform size OK")

        # 用 DataLoader 走一遍
        from data.dataset import FitDistributedSampler
        sampler = FitDistributedSampler(ds, batch_size=2, num_replicas=1, rank=0, seed=42)
        loader = DataLoader(ds, batch_size=None, sampler=sampler, collate_fn=bucket_collate)
        seen_sizes = set()
        for I_p, I_s, I_t, buckets, _, _, _, _, _ in loader:
            h, w = I_p.shape[2], I_p.shape[3]
            seen_sizes.add((h, w))
            assert I_p.shape == I_t.shape
            assert buckets[:, 0].tolist() == [h] * I_p.shape[0]
            assert buckets[:, 1].tolist() == [w] * I_p.shape[0]
            break  # 只验证一个 batch
        print(f"[1] FiT DataLoader: sampled sizes {seen_sizes} OK")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_caption_on():
    from diffusion.ddim import ddim_sample
    pipe = _build_pipe(use_caption=True)

    B, L = 2, 6
    # 固定 128x256 -> latent 16x32，与动态分辨率无关
    z = torch.randn(B, 8, 16, 32, device=DEV)
    f_seq = torch.randn(B, 4, 192, device=DEV)
    f_pooled = torch.randn(B, 192, device=DEV)
    cap_seq = torch.randn(B, L, 192, device=DEV)
    cap_mask = torch.zeros(B, L, dtype=torch.bool, device=DEV)
    cap_mask[:, 4:] = True
    t = torch.randint(0, 100, (B,), device=DEV)
    out = pipe.dit(z, f_seq, f_pooled, cap_seq, cap_mask, t)
    assert out.shape == (B, 4, 16, 32)
    out.mean().backward()
    assert pipe.dit.blocks[0].caption_attn.to_kv.weight.grad is not None
    pipe.zero_grad()

    I_p = torch.rand(B, 3, 128, 256, device=DEV) * 2 - 1
    I_t = torch.rand(B, 3, 128, 256, device=DEV) * 2 - 1
    I_s = [torch.rand(3, 224, 224, device=DEV) * 2 - 1 for _ in range(B)]
    cap_ids = torch.randint(0, 112, (B, L), device=DEV)
    cap_depth = torch.randint(0, 9, (B, L), device=DEV)
    cap_roles = (torch.rand(B, L, 6, device=DEV) > 0.7).long()
    cap_types = torch.randint(0, 6, (B, L), device=DEV)
    outs = pipe(I_p, I_s, I_t, cap_ids, cap_mask, cap_depth, cap_roles, cap_types)
    assert torch.isfinite(outs["loss"])
    assert torch.isfinite(outs["structure_loss"])
    outs["loss"].backward()
    assert pipe.caption_encoder.token_embed.weight.grad is not None
    assert pipe.caption_encoder.depth_head.weight.grad is not None
    pipe.zero_grad()
    print(f"[2] caption ON: DiT + pipeline forward/backward OK (loss={outs['loss'].item():.4f})")

    with torch.no_grad():
        z_t = torch.randn(1, 4, 16, 32, device=DEV)
        z_p = torch.randn(1, 4, 16, 32, device=DEV)
        f_seq = torch.randn(1, 4, 192, device=DEV)
        f_pooled = torch.randn(1, 192, device=DEV)
        cap_seq = torch.randn(1, L, 192, device=DEV)
        cap_mask1 = torch.zeros(1, L, dtype=torch.bool, device=DEV)
        z0 = ddim_sample(pipe, pipe.noise_schedule, z_t, z_p, f_pooled, f_seq, cap_seq, cap_mask1,
                         num_steps=5, cfg_scale=2.0)
        assert z0.shape == z_t.shape and torch.isfinite(z0).all()
    print("[2] caption ON: DDIM OK")


def test_caption_off():
    from diffusion.ddim import ddim_sample
    pipe = _build_pipe(use_caption=False)
    assert pipe.caption_encoder is None
    assert pipe.dit.blocks[0].caption_attn is None

    B, L = 2, 6
    z = torch.randn(B, 8, 16, 32, device=DEV)
    f_seq = torch.randn(B, 4, 192, device=DEV)
    f_pooled = torch.randn(B, 192, device=DEV)
    t = torch.randint(0, 100, (B,), device=DEV)
    out = pipe.dit(z, f_seq, f_pooled, None, None, t)
    assert out.shape == (B, 4, 16, 32)
    out.mean().backward()
    pipe.zero_grad()

    I_p = torch.rand(B, 3, 128, 256, device=DEV) * 2 - 1
    I_t = torch.rand(B, 3, 128, 256, device=DEV) * 2 - 1
    I_s = [torch.rand(3, 224, 224, device=DEV) * 2 - 1 for _ in range(B)]
    cap_ids = torch.zeros(B, 1, dtype=torch.long, device=DEV)
    cap_mask = torch.ones(B, 1, dtype=torch.bool, device=DEV)
    zeros = torch.zeros(B, 1, dtype=torch.long, device=DEV)
    outs = pipe(I_p, I_s, I_t, cap_ids, cap_mask, zeros, zeros.unsqueeze(-1).expand(B, 1, 6), zeros)
    assert torch.isfinite(outs["loss"])
    outs["loss"].backward()
    pipe.zero_grad()
    print(f"[3] caption OFF: DiT + pipeline forward/backward OK (loss={outs['loss'].item():.4f})")

    with torch.no_grad():
        z_t = torch.randn(1, 4, 16, 32, device=DEV)
        z_p = torch.randn(1, 4, 16, 32, device=DEV)
        f_seq = torch.randn(1, 4, 192, device=DEV)
        f_pooled = torch.randn(1, 192, device=DEV)
        z0 = ddim_sample(pipe, pipe.noise_schedule, z_t, z_p, f_pooled, f_seq, None, None,
                         num_steps=5, cfg_scale=2.0)
        assert z0.shape == z_t.shape and torch.isfinite(z0).all()
    print("[3] caption OFF: DDIM OK")


def test_local_enhance():
    """验证局部增强模块开启/关闭两种路径。"""
    from models.dit.dit import DiT

    H, heads = 192, 3

    # 关闭：不应创建任何增强参数
    dit_off = DiT(hidden_dim=H, num_heads=heads, depth=2, patch_size=2, in_channels=8,
                  out_channels=8, latent_dim=4, context_dim=H, use_caption=False,
                  local_enhance=False).to(DEV)
    assert dit_off.patch_embed.local_enhance is None
    off_keys = [k for k in dit_off.state_dict().keys() if "local_enhance" in k]
    assert len(off_keys) == 0, f"disabled enhance should have no params, got {off_keys}"

    # 开启：应有 depthwise + pointwise 参数
    dit_on = DiT(hidden_dim=H, num_heads=heads, depth=2, patch_size=2, in_channels=8,
                 out_channels=8, latent_dim=4, context_dim=H, use_caption=False,
                 local_enhance=True, local_enhance_kernel=3).to(DEV)
    assert dit_on.patch_embed.local_enhance is not None
    on_keys = [k for k in dit_on.state_dict().keys() if "local_enhance" in k]
    assert any("depthwise.weight" in k for k in on_keys)
    assert any("pointwise.weight" in k for k in on_keys)
    assert dit_on.patch_embed.local_enhance.depthwise.kernel_size == (3, 3)

    B = 2
    z = torch.randn(B, 8, 16, 32, device=DEV)
    f_seq = torch.randn(B, 4, H, device=DEV)
    f_pooled = torch.randn(B, H, device=DEV)
    t = torch.randint(0, 100, (B,), device=DEV)

    out_off = dit_off(z, f_seq, f_pooled, None, None, t)
    out_on = dit_on(z, f_seq, f_pooled, None, None, t)
    assert out_off.shape == (B, 4, 16, 32)
    assert out_on.shape == (B, 4, 16, 32)

    # 首次前向：pointwise 零初始化，局部增强应等价于原输入
    with torch.no_grad():
        enhanced = dit_on.patch_embed.local_enhance(z)
    assert torch.allclose(enhanced, z, atol=1e-6), "zero-init enhance should be identity at start"

    out_on.mean().backward()
    assert dit_on.patch_embed.local_enhance.depthwise.weight.grad is not None
    print("[4] local enhance: disabled/identity/forward/backward OK")


def test_tokenizer_structure():
    from data.latex_tokenizer import ROLE_FRAC_DEN, ROLE_FRAC_NUM, ROLE_SUP, parse_structure, tokenize_latex

    compact = r"x^{\frac{\frac{v}{y}}{z}}"
    spaced = r"x ^ { \frac { \frac { v } { y } } { z } }"
    assert tokenize_latex(compact) == tokenize_latex(spaced)

    tokens = tokenize_latex(compact)
    depth, roles, types = parse_structure(tokens)
    v_idx = tokens.index("v")
    y_idx = tokens.index("y")
    assert roles[v_idx][ROLE_SUP] == 1 and roles[v_idx][ROLE_FRAC_NUM] == 1
    assert roles[y_idx][ROLE_SUP] == 1 and roles[y_idx][ROLE_FRAC_DEN] == 1
    assert depth[v_idx] == 3 and depth[y_idx] == 3
    assert all(len(r) == 6 for r in roles) and len(types) == len(tokens)

    assert tokenize_latex(r"\dfrac{a}{b}") == tokenize_latex(r"\frac{a}{b}")
    assert tokenize_latex(r"\left( x \right)") == ["(", "x", ")"]
    print("[5] tokenizer/structure: compact==spaced, roles/depth OK")


def test_caption_encoder_structure():
    from models.caption_encoder import CaptionEncoder

    B, L, H, heads = 2, 9, 96, 3
    enc = CaptionEncoder(vocab_size=112, hidden_dim=H, max_len=32, num_layers=2,
                         num_heads=heads, dropout=0.1).to(DEV)
    ids = torch.randint(2, 112, (B, L), device=DEV)
    mask = torch.zeros(B, L, dtype=torch.bool, device=DEV)
    mask[:, 7:] = True
    depth = torch.randint(0, 9, (B, L), device=DEV)
    roles = (torch.rand(B, L, 6, device=DEV) > 0.7).long()
    types = torch.randint(0, 6, (B, L), device=DEV)

    plain = enc(ids, mask)
    seq, aux = enc(ids, mask, depth, roles, types, return_aux=True)
    assert plain.shape == seq.shape == (B, L, H)
    assert torch.isfinite(seq).all() and torch.isfinite(aux["depth_logits"]).all()
    (seq.mean() + aux["depth_logits"].mean() + aux["role_logits"].mean()).backward()
    for name in ("depth_embed", "type_embed", "role_embed", "depth_head", "role_head"):
        module = getattr(enc, name)
        assert module.weight.grad is not None, f"{name} missing gradient"
    print("[6] caption encoder: structure/no-structure forward + gradients OK")


def test_collate_structure():
    from data.dataset import bucket_collate
    from data.latex_tokenizer import EncodedCaption

    I = torch.zeros(2, 3, 16, 16)
    batch = [
        (I[0], "s0", I[0], (16, 16), EncodedCaption([2, 3], [0, 1], [[0, 0, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]], [4, 0])),
        (I[1], "s1", I[1], (16, 16), EncodedCaption([4], [2], [[0, 0, 0, 1, 0, 0]], [5])),
    ]
    out = bucket_collate(batch)
    assert len(out) == 9
    _, _, _, _, ids, mask, depth, roles, types = out
    assert ids.shape == (2, 2) and roles.shape == (2, 2, 6)
    assert mask.tolist() == [[False, False], [False, True]]
    assert depth[1].tolist() == [2, 0] and types[0].tolist() == [4, 0]
    print("[7] bucket_collate: 9-tuple padding/mask/structure OK")


def test_checkpoint_caption_guard():
    from train.checkpoint import load_checkpoint

    pipe = _build_pipe(use_caption=True)
    state = {k: v for k, v in pipe.state_dict().items() if not k.startswith("caption_encoder.")}
    path = os.path.join(tempfile.mkdtemp(prefix="ckpt_guard_"), "old.pt")
    torch.save({"model_state_dict": state, "step": 0}, path)
    try:
        try:
            load_checkpoint(path, pipe, device=str(DEV))
        except RuntimeError as exc:
            assert "caption encoder" in str(exc)
            print("[8] checkpoint: missing caption weights rejected explicitly")
        else:
            raise AssertionError("expected missing caption weights to raise")
    finally:
        shutil.rmtree(os.path.dirname(path), ignore_errors=True)


def test_inferencer_caption_encoding():
    from config.config_loader import Config
    from inference.inferencer import Inferencer

    cfg = Config()
    cfg.mode.device = str(DEV)
    cfg.data.dictionary_path = os.path.join(PROJ, "data", "dictionary.txt")
    pipe = _build_pipe(use_caption=True)
    inferencer = Inferencer(cfg, pipe)

    compact = r"\frac{x^{2}+\sqrt[3]{y}}{\sum_{i=1}^{n} a_{i} b_{i}}"
    spaced = r"\frac { x ^ { 2 } + \sqrt [ 3 ] { y } } { \sum _ { i = 1 } ^ { n } a _ { i } b _ { i } }"
    seq_c, mask_c = inferencer._make_caption(compact)
    seq_s, mask_s = inferencer._make_caption(spaced)
    assert seq_c.shape == seq_s.shape and mask_c.shape == mask_s.shape
    assert torch.isfinite(seq_c).all() and torch.isfinite(seq_s).all()
    print(f"[9] inferencer caption: compact/spaced shapes {tuple(seq_c.shape)} OK")


def main():
    test_fit_bucket()
    test_caption_on()
    test_caption_off()
    test_local_enhance()
    test_tokenizer_structure()
    test_caption_encoder_structure()
    test_collate_structure()
    test_checkpoint_caption_guard()
    test_inferencer_caption_encoding()
    print("\nALL FIT + CAPTION-SWITCH SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()

