"""Structure-aware LaTeX caption encoder.

Token ids are enriched with absolute position, grouping depth, structural role
and token type embeddings.  The encoder uses four pre-norm blocks with rotary
position embeddings inside self-attention and QK-Norm.  Two auxiliary heads
predict depth and role annotations for the structure loss.

The sequence output remains ``(B, L, hidden_dim)`` and is consumed by the DiT
caption cross-attention as K/V.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.latex_tokenizer import (
    NUM_ROLES,
    NUM_TYPES,
    PAD_ID,
    PAD_TOKEN,
    UNK_ID,
    UNK_TOKEN,
    encode_caption_string,
)

__all__ = [
    "PAD_ID",
    "UNK_ID",
    "PAD_TOKEN",
    "UNK_TOKEN",
    "build_vocab",
    "encode_caption_string",
    "CaptionEncoder",
]


def build_vocab(dictionary_path: str) -> Tuple[Dict[str, int], List[str]]:
    """Build the token vocabulary from ``dictionary.txt``.

    PAD=0, UNK=1, remaining tokens follow file order starting at 2.
    """
    token2id: Dict[str, int] = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
    with open(dictionary_path, "r", encoding="utf-8") as f:
        for line in f:
            token = line.strip()
            if token and token not in token2id:
                token2id[token] = len(token2id)
    id2token = [""] * len(token2id)
    for tok, idx in token2id.items():
        id2token[idx] = tok
    return token2id, id2token


def _rope_frequencies(seq_len: int, head_dim: int, device, dtype):
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    freqs = torch.outer(torch.arange(seq_len, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin


class _CaptionBlock(nn.Module):
    """Pre-norm transformer block with RoPE and QK-Norm."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        use_rope: bool = True,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim {hidden_dim} not divisible by num_heads {num_heads}")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.use_rope = use_rope
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.proj_dropout = nn.Dropout(dropout)

        ffn_dim = int(hidden_dim * mlp_ratio)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, L, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, L, D_h)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = self.q_norm(q)
        k = self.k_norm(k)
        if self.use_rope:
            cos, sin = _rope_frequencies(L, self.head_dim, x.device, q.dtype)
            cos = cos.view(1, 1, L, self.head_dim)
            sin = sin.view(1, 1, L, self.head_dim)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if padding_mask is not None:
            attn = attn.masked_fill(padding_mask[:, None, None, :], -1e9)
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)  # (B, H, L, D_h)
        out = out.transpose(1, 2).reshape(B, L, self.hidden_dim)
        x = x + self.proj_dropout(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class CaptionEncoder(nn.Module):
    """Structure-aware caption encoder.

    ``forward`` accepts optional depth/role/type tensors.  When they are omitted
    the corresponding embeddings are zero, which keeps smoke tests and
    ``use_caption=False`` call sites compatible.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int = 768,
        max_len: int = 256,
        num_layers: int = 4,
        num_heads: int = 12,
        dropout: float = 0.1,
        max_depth: int = 8,
        use_rope: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_len = max_len
        self.max_depth = max_depth
        self.num_depth_classes = max_depth + 1

        self.token_embed = nn.Embedding(vocab_size, hidden_dim, padding_idx=PAD_ID)
        self.pos_embed = nn.Embedding(max_len, hidden_dim)
        self.depth_embed = nn.Embedding(self.num_depth_classes, hidden_dim)
        self.type_embed = nn.Embedding(NUM_TYPES, hidden_dim)

        # Role 0 is the always-on ``no_role`` term; active roles are summed in.
        self.no_role_embed = nn.Parameter(torch.zeros(hidden_dim))
        self.role_embed = nn.Embedding(NUM_ROLES, hidden_dim)
        nn.init.normal_(self.no_role_embed, std=0.02)
        nn.init.normal_(self.role_embed.weight, std=0.02)

        self.input_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                _CaptionBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    mlp_ratio=4.0,
                    dropout=dropout,
                    use_rope=use_rope,
                )
                for _ in range(num_layers)
            ]
        )

        self.depth_head = nn.Linear(hidden_dim, self.num_depth_classes)
        self.role_head = nn.Linear(hidden_dim, NUM_ROLES)

    def forward(
        self,
        token_ids: torch.Tensor,
        padding_mask: torch.Tensor,
        depth_ids: Optional[torch.Tensor] = None,
        role_flags: Optional[torch.Tensor] = None,
        type_ids: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        """Encode captions.

        Args:
            token_ids: ``(B, L)`` long token ids.
            padding_mask: ``(B, L)`` bool, True means padding.
            depth_ids: optional ``(B, L)`` long depth ids.
            role_flags: optional ``(B, L, 6)`` multi-hot role flags.
            type_ids: optional ``(B, L)`` long token type ids.
            return_aux: also return depth/role logits.

        Returns:
            ``(B, L, hidden_dim)`` or ``(sequence, aux_dict)``.
        """
        B, L = token_ids.shape
        assert L <= self.max_len, f"caption length {L} exceeds max_len {self.max_len}"

        positions = torch.arange(L, device=token_ids.device).unsqueeze(0).expand(B, L)
        x = self.token_embed(token_ids) + self.pos_embed(positions)

        if depth_ids is not None:
            depth_ids = depth_ids.clamp(0, self.max_depth)
            x = x + self.depth_embed(depth_ids)
        if type_ids is not None:
            type_ids = type_ids.clamp(0, NUM_TYPES - 1)
            x = x + self.type_embed(type_ids)
        if role_flags is not None:
            flags = role_flags.to(dtype=x.dtype)
            role = self.no_role_embed.to(dtype=x.dtype)
            for bit in range(NUM_ROLES):
                role = role + flags[..., bit : bit + 1] * self.role_embed.weight[bit]
            x = x + role

        x = self.input_dropout(x)
        for block in self.blocks:
            x = block(x, padding_mask)

        if return_aux:
            return x, {"depth_logits": self.depth_head(x), "role_logits": self.role_head(x)}
        return x
