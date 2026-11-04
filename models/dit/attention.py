"""Multi-head Self-Attention 和 Cross-Attention 模块。

Self-Attention 支持 2D RoPE（旋转位置编码），支持动态分桶下的任意 grid 尺寸：
head_dim 前一半维度用行坐标旋转，后一半用列坐标旋转，注意力对行差/列差都敏感。

Cross-Attention（Q 来自 DiT 特征，K/V 来自风格序列）不施加 DiT grid 的 RoPE：
风格序列坐标系与 DiT grid 无关（CLIP 自带位置编码），保持原样。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ── 2D RoPE ─────────────────────────────────────────────────────────


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """标准 RoPE 旋转（前后两半配对）。"""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    QK-Norm（SD3 / Flux 同款）：对最后一维做 RMS 归一化。

    无参数、不改变 state_dict，旧 checkpoint 可直接加载。
    内部升到 fp32 计算，避免 fp16 下 x.pow(2) 自身溢出。
    """
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps).to(x.dtype)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    Args:
        x:   (B, H, N, D)
        cos: (N, D)
        sin: (N, D)
    Returns:
        旋转后的 (B, H, N, D)
    """
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return x * cos + rotate_half(x) * sin


class RotaryPositionEmbedding2D(nn.Module):
    """
    2D 旋转位置编码：head_dim 前一半（行组）用行坐标旋转，后一半（列组）用列坐标旋转。

    支持任意 grid 尺寸：坐标 (row, col) 由输入形状决定，实时生成旋转矩阵，
    天然适配动态分桶训练（不同桶 = 不同 grid，无需预计算固定长度 buffer）。
    """

    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        assert head_dim % 4 == 0, f"head_dim must be divisible by 4 for 2D RoPE, got {head_dim}"
        self.head_dim = head_dim
        self.half = head_dim // 2          # 行组 / 列组各占 head_dim // 2 维
        freq_dim = self.half // 2          # 每组内每对维度一个频率
        inv_freq = 1.0 / (base ** (torch.arange(0, freq_dim, dtype=torch.float32) / freq_dim))
        self.register_buffer("inv_freq", inv_freq)

    def _cos_sin_1d(self, pos: torch.Tensor) -> tuple:
        """
        Args:
            pos: (N,) 一维坐标（行或列）。
        Returns:
            cos, sin: (N, self.half)
        """
        angles = pos.unsqueeze(-1) * self.inv_freq  # (N, freq_dim)
        cos = torch.cos(angles).repeat_interleave(2, dim=-1)  # (N, half)
        sin = torch.sin(angles).repeat_interleave(2, dim=-1)
        return cos, sin

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        coords: torch.Tensor,
    ) -> tuple:
        """
        Args:
            q, k: (B, H, N, head_dim)
            coords: (N, 2) float，每行 [row, col] 坐标（row ∈ [0, grid_h)，col ∈ [0, grid_w)）。
        Returns:
            (q_rot, k_rot)：旋转后的 (B, H, N, head_dim)
        """
        B, H, N, D = q.shape
        assert D == self.head_dim
        h = self.half

        cos_row, sin_row = self._cos_sin_1d(coords[:, 0])
        cos_col, sin_col = self._cos_sin_1d(coords[:, 1])

        q_row = apply_rotary(q[..., :h], cos_row, sin_row)
        q_col = apply_rotary(q[..., h:], cos_col, sin_col)
        k_row = apply_rotary(k[..., :h], cos_row, sin_row)
        k_col = apply_rotary(k[..., h:], cos_col, sin_col)

        q_rot = torch.cat([q_row, q_col], dim=-1).to(q.dtype)
        k_rot = torch.cat([k_row, k_col], dim=-1).to(k.dtype)
        return q_rot, k_rot


# ── 注意力模块 ──────────────────────────────────────────────────────


class SelfAttention(nn.Module):
    """Multi-head Self-Attention + 2D RoPE。"""

    def __init__(
        self,
        dim: int,
        num_heads: int = 12,
        dropout: float = 0.0,
        use_rope: bool = True,
        qk_norm: bool = True,
        attention_type: str = "global",
        window_size: tuple = (8, 8),
    ):
        """
        Args:
            qk_norm: True 时对 q/k 做 RMS 归一化后再点积（P2，fp16 防溢出关键）。
                     无新增参数，不影响 checkpoint 兼容性。
        """
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} must be divisible by num_heads {num_heads}"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.use_rope = use_rope
        self.qk_norm = qk_norm
        if attention_type not in ("global", "local", "shifted_local"):
            raise ValueError(f"Unknown attention_type: {attention_type}")
        if len(window_size) != 2 or any(type(s) is not int or s <= 0 for s in window_size):
            raise ValueError("window_size must contain two positive integers")
        self.attention_type = attention_type
        self.window_size = tuple(window_size)

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

        if use_rope:
            self.rotary = RotaryPositionEmbedding2D(self.head_dim)
        else:
            self.rotary = None

    def forward(self, x: torch.Tensor, coords: torch.Tensor,
                grid_h: int = None, grid_w: int = None) -> torch.Tensor:
        """
        Args:
            x: (B, N, dim) patch token 序列。
            coords: (N, 2) float 坐标网格（row, col）。
        Returns:
            (B, N, dim)
        """
        B, N, D = x.shape
        qkv = self.qkv(x)  # (B, N, 3*D)
        qkv = rearrange(qkv, "b n (h d three) -> three b h n d", h=self.num_heads, three=3)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each (B, H, N, head_dim)

        if self.rotary is not None:
            q, k = self.rotary(q, k, coords)

        # QK-Norm：把 q/k 的 RMS 拉回 1，点积量级不再随 AdaLN 的放大而增长，
        # fp16 下 logits 不会冲到 65504 以上（本次 NaN 崩溃的主因之一）。
        if self.qk_norm:
            q = rms_norm(q)
            k = rms_norm(k)

        dropout_p = self.dropout.p if self.training else 0.0
        if self.attention_type == "global":
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        else:
            if grid_h is None or grid_w is None or grid_h <= 0 or grid_w <= 0 or grid_h * grid_w != N:
                raise ValueError("Local attention requires a positive grid_h/grid_w matching token count")
            out = self._window_attention(q, k, v, grid_h, grid_w, dropout_p)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.proj(out)

    @staticmethod
    def _partition(x: torch.Tensor, wh: int, ww: int) -> torch.Tensor:
        # Windows are the SDPA batch axis, samples and heads share its head axis.
        # This keeps Q/K/V four-dimensional and masks broadcast across samples.
        b, heads, hp, wp, d = x.shape
        return (x.reshape(b, heads, hp // wh, wh, wp // ww, ww, d)
                .permute(2, 4, 0, 1, 3, 5, 6)
                .reshape((hp // wh) * (wp // ww), b * heads, wh * ww, d))

    def _window_attention(self, q, k, v, grid_h, grid_w, dropout_p):
        b, heads, _, d = q.shape
        wh, ww = min(self.window_size[0], grid_h), min(self.window_size[1], grid_w)
        hp = ((grid_h + wh - 1) // wh) * wh
        wp = ((grid_w + ww - 1) // ww) * ww
        shifted = self.attention_type == "shifted_local"
        sh = wh // 2 if shifted and grid_h > wh else 0
        sw = ww // 2 if shifted and grid_w > ww else 0

        def prepare(x):
            x = x.reshape(b, heads, grid_h, grid_w, d)
            x = F.pad(x, (0, 0, 0, wp - grid_w, 0, hp - grid_h))
            return self._partition(torch.roll(x, (-sh, -sw), (2, 3)), wh, ww)

        qw, kw, vw = prepare(q), prepare(k), prepare(v)
        mask = None
        valid_windows = None
        if sh or sw or hp != grid_h or wp != grid_w:
            rows = torch.arange(hp, device=q.device)[:, None]
            cols = torch.arange(wp, device=q.device)[None, :]
            valid = (rows < grid_h) & (cols < grid_w)
            # Distinguish wrapped edges so cyclic roll never links image ends.
            regions = (rows < sh).to(torch.int64) * 2 + (cols < sw).to(torch.int64)

            def partition_map(x):
                x = torch.roll(x, (-sh, -sw), (0, 1))
                return self._partition(x[None, None, :, :, None], wh, ww)[:, 0, :, 0]

            valid_windows = partition_map(valid)
            region_windows = partition_map(regions)
            mask = ((region_windows[:, :, None] == region_windows[:, None, :])
                    & valid_windows[:, None, :] & valid_windows[:, :, None])
            # Invalid queries attend only to themselves, then their outputs are zeroed.
            diagonal = torch.eye(wh * ww, device=q.device, dtype=torch.bool)
            mask = mask | (~valid_windows[:, :, None] & diagonal)
            mask = mask[:, None, :, :]

        out = F.scaled_dot_product_attention(qw, kw, vw, attn_mask=mask, dropout_p=dropout_p)
        if valid_windows is not None:
            out = out.masked_fill(~valid_windows[:, None, :, None], 0.0)
        out = (out.reshape(hp // wh, wp // ww, b, heads, wh, ww, d)
               .permute(2, 3, 0, 4, 1, 5, 6).reshape(b, heads, hp, wp, d))
        out = torch.roll(out, (sh, sw), (2, 3))[:, :, :grid_h, :grid_w, :]
        return out.reshape(b, heads, grid_h * grid_w, d)


class CrossAttention(nn.Module):
    """Multi-head Cross-Attention：Q 来自 DiT 特征，K/V 来自风格特征序列（无 RoPE）。"""

    def __init__(self, dim: int, context_dim: int, num_heads: int = 12, dropout: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.to_q = nn.Linear(dim, dim, bias=True)
        self.to_kv = nn.Linear(context_dim, dim * 2, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        key_padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            x:               DiT 特征 (B, N, dim)
            context:         风格/caption 特征序列 (B, M, context_dim)
            key_padding_mask: (B, M) bool，True 表示忽略该 key（如 caption padding 位置）
        Returns:
            (B, N, dim)
        """
        B, N, _ = x.shape
        M = context.shape[1]

        q = self.to_q(x)  # (B, N, dim)
        kv = self.to_kv(context)  # (B, M, 2*dim)

        q = rearrange(q, "b n (h d) -> b h n d", h=self.num_heads)
        kv = rearrange(kv, "b m (h d two) -> two b h m d", h=self.num_heads, two=2)
        k, v = kv[0], kv[1]

        mask = None
        has_keys = None
        if key_padding_mask is not None:
            allowed = ~key_padding_mask
            has_keys = allowed.any(dim=-1)
            # Make fully padded rows safe on older SDPA versions, then zero them.
            safe_allowed = allowed | ~has_keys[:, None]
            mask = safe_allowed[:, None, None, :]
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.proj(out)
        if has_keys is not None:
            out = out.masked_fill(~has_keys[:, None, None], 0.0)
        return out
