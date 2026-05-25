"""
Temporal encoder — Sequential branch for time-series data.

Processes:
    - Light curves (EclipsingBinary photometry, from FITS)
    - RV time-series (SB1 / AstroSpectroSB1)
    - MESA stellar evolution output sequences
    - Perturbation evolution sequences

Architecture options from README:
    Option A: Sequence → BiLSTM → Attention → Temporal Embedding
    Option B: Sequence → Transformer Encoder → Temporal Embedding

Both are implemented. Selection via config.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Literal


class MultiHeadTemporalAttention(nn.Module):
    """
    Multi-head attention pooling over sequence dimension.

    Learns to weight time steps by physical importance.
    """

    def __init__(self, hidden_dim: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (batch, seq_len, hidden_dim).
        key_padding_mask : torch.Tensor, optional
            Shape (batch, seq_len) — True for padded positions.

        Returns
        -------
        torch.Tensor
            Shape (batch, hidden_dim) — pooled temporal embedding.
        """
        attn_out, _ = self.attention(x, x, x, key_padding_mask=key_padding_mask)
        x = self.norm(x + attn_out)
        # Mean pool over non-padded positions
        if key_padding_mask is not None:
            mask = (~key_padding_mask).unsqueeze(-1).float()
            return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return x.mean(dim=1)


class BiLSTMTemporalEncoder(nn.Module):
    """
    Bidirectional LSTM with attention pooling for temporal sequences.

    Architecture: Input → BiLSTM → Attention → Embedding
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        n_layers: int = 2,
        embedding_dim: int = 64,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        self.bilstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )

        self.attention_pool = MultiHeadTemporalAttention(hidden_dim, n_heads, dropout)

        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

        self.embedding_dim = embedding_dim

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (batch, seq_len, input_dim).
        lengths : torch.Tensor, optional
            Shape (batch,) — actual sequence lengths for packing.
        key_padding_mask : torch.Tensor, optional
            Shape (batch, seq_len) — True for padded positions.

        Returns
        -------
        torch.Tensor
            Shape (batch, embedding_dim).
        """
        x = self.input_proj(x)

        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            lstm_out, _ = self.bilstm(packed)
            x, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)
        else:
            x, _ = self.bilstm(x)

        pooled = self.attention_pool(x, key_padding_mask)
        return self.output_proj(pooled)


class TransformerTemporalEncoder(nn.Module):
    """
    Transformer encoder for temporal sequences.

    More parallelizable than LSTM; better for longer sequences.
    Architecture: Input → PositionalEncoding → TransformerEncoder → Pooling → Embedding
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        ffn_dim: int = 256,
        embedding_dim: int = 64,
        max_seq_len: int = 1000,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, d_model)

        # Learnable positional encoding (better than sinusoidal for variable-length astro sequences)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.output_proj = nn.Sequential(
            nn.Linear(d_model, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

        self.d_model = d_model
        self.embedding_dim = embedding_dim
        self.max_seq_len = max_seq_len

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (batch, seq_len, input_dim).
        key_padding_mask : torch.Tensor, optional
            Shape (batch, seq_len) — True for padded positions.

        Returns
        -------
        torch.Tensor
            Shape (batch, embedding_dim).
        """
        batch_size, seq_len, _ = x.shape
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)

        x = self.input_proj(x) + self.pos_embedding(positions)
        x = self.transformer(x, src_key_padding_mask=key_padding_mask)

        # Mean pooling over non-masked positions
        if key_padding_mask is not None:
            mask = (~key_padding_mask).unsqueeze(-1).float()
            pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            pooled = x.mean(dim=1)

        return self.output_proj(pooled)


def build_temporal_encoder(
    architecture: Literal["bilstm", "transformer"],
    input_dim: int,
    embedding_dim: int = 64,
    **kwargs,
) -> nn.Module:
    """
    Factory function for temporal encoder selection.

    Parameters
    ----------
    architecture : str
        'bilstm' or 'transformer'.
    input_dim : int
    embedding_dim : int
    **kwargs : passed to encoder constructor.

    Returns
    -------
    nn.Module
    """
    if architecture == "bilstm":
        return BiLSTMTemporalEncoder(input_dim=input_dim, embedding_dim=embedding_dim, **kwargs)
    elif architecture == "transformer":
        return TransformerTemporalEncoder(input_dim=input_dim, embedding_dim=embedding_dim, **kwargs)
    else:
        raise ValueError(f"Unknown temporal encoder architecture: {architecture}")