"""
Tiny Transformer Encoder Classifier (Pre-LN architecture).

Implements a minimal bidirectional Transformer for sequence classification.
Features:
  - Token + positional embeddings
  - Multi-head self-attention (bidirectional, no causal mask)
  - Feed-forward networks with ReLU
  - Pre-LN (LayerNorm before attention and FFN)
  - Mean pooling over sequence and classification head
"""

from typing import Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttentionHead(nn.Module):
    """Single self-attention head (bidirectional)."""

    def __init__(self, embed_dim: int, head_dim: int, dropout: float):
        super().__init__()
        self.key = nn.Linear(embed_dim, head_dim, bias=False)
        self.query = nn.Linear(embed_dim, head_dim, bias=False)
        self.value = nn.Linear(embed_dim, head_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        B, T, C = x.shape
        k = self.key(x)  # (B, T, H)
        q = self.query(x)  # (B, T, H)
        v = self.value(x)  # (B, T, H)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))  # (B, T, T)
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)

        out = att @ v  # (B, T, H)
        return out


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention module."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float):
        super().__init__()
        assert embed_dim % num_heads == 0
        head_dim = embed_dim // num_heads
        self.heads = nn.ModuleList(
            [
                SelfAttentionHead(embed_dim, head_dim, dropout)
                for _ in range(num_heads)
            ]
        )
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # (B, T, C)
        out = self.dropout(self.proj(out))
        return out


class FFN(nn.Module):
    """Feed-forward network with ReLU activation."""

    def __init__(self, embed_dim: int, mlp_ratio: int, dropout: float):
        super().__init__()
        hidden = mlp_ratio * embed_dim
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-LN Transformer block (LayerNorm before attention and FFN)."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: int,
        dropout: float,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.ffn = FFN(embed_dim, mlp_ratio, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TinyTransformerClassifier(nn.Module):
    """
    Tiny Transformer encoder classifier:
    - Token + positional embeddings
    - N transformer blocks (bidirectional attention)
    - Mean pooling over time
    - Classification head
    """

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        n_classes: int,
        embed_dim: int = 64,
        num_heads: int = 2,
        num_layers: int = 2,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.n_classes = n_classes

        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(seq_len, embed_dim)

        self.blocks = nn.Sequential(
            *[
                TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
                for _ in range(num_layers)
            ]
        )
        self.final_ln = nn.LayerNorm(embed_dim)
        self.cls_head = nn.Linear(embed_dim, n_classes)

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> Tuple:
        """
        Forward pass.

        Args:
            idx: (B, T) token ids
            targets: (B,) class ids (optional)

        Returns:
            Tuple of (logits, loss) where loss is None if targets is None.
        """
        B, T = idx.shape
        assert T == self.seq_len, f"Expected seq_len={self.seq_len}, got T={T}"

        tok = self.token_emb(idx)  # (B, T, C)
        pos = self.pos_emb(torch.arange(T, device=idx.device))  # (T, C)
        x = tok + pos
        x = self.blocks(x)
        x = self.final_ln(x)

        # Mean pooling over time (robust for quantization)
        pooled = x.mean(dim=1)  # (B, C)
        logits = self.cls_head(pooled)  # (B, K)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits, targets)

        return logits, loss
