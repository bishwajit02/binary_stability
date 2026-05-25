"""
Fusion model — Multi-modal architecture combining static and temporal branches.

Architecture from README:
    Static Embedding + Temporal Embedding → Fusion MLP → Prediction Head

Supports:
    - Classification (evolutionary state)
    - Regression (stability index chi)
    - Dual head (joint prediction)
    - Static-only mode (when no time-series data)
"""

import torch
import torch.nn as nn
from typing import Optional, Literal

from models.static_encoder import StaticEncoder
from models.temporal_encoder import build_temporal_encoder


class FusionMLP(nn.Module):
    """
    MLP fusion layer combining static and temporal embeddings.

    Handles optional temporal branch (static-only mode for Gaia-only data).
    """

    def __init__(
        self,
        static_dim: int,
        temporal_dim: int,
        fusion_hidden: int = 128,
        output_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()

        total_input = static_dim + temporal_dim

        self.net = nn.Sequential(
            nn.Linear(total_input, fusion_hidden),
            nn.LayerNorm(fusion_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, fusion_hidden // 2),
            nn.LayerNorm(fusion_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden // 2, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, static_emb: torch.Tensor, temporal_emb: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([static_emb, temporal_emb], dim=-1)
        return self.net(combined)


class StaticOnlyFusion(nn.Module):
    """Fallback fusion when no temporal data is available."""

    def __init__(self, static_dim: int, output_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(static_dim, static_dim // 2),
            nn.LayerNorm(static_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(static_dim // 2, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, static_emb: torch.Tensor, temporal_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.net(static_emb)


class BinaryEvolutionFusionModel(nn.Module):
    """
    Full multi-modal fusion model for binary evolution analysis.

    Combines:
        - StaticEncoder (orbital/dynamical features)
        - TemporalEncoder (light curves / RV sequences / FITS data)
        - FusionMLP
        - Task-specific prediction head

    Parameters
    ----------
    static_input_dim : int
        Dimension of static feature vector.
    temporal_input_dim : int
        Dimension of temporal sequence features (0 = static-only mode).
    static_hidden_dims : list
        Hidden dims for static encoder.
    static_embedding_dim : int
        Static encoder output dim.
    temporal_architecture : str
        'bilstm' or 'transformer'.
    temporal_embedding_dim : int
        Temporal encoder output dim.
    fusion_hidden : int
        Fusion MLP hidden dim.
    fusion_output_dim : int
        Fused representation dim.
    task : str
        'classification', 'regression', or 'dual'.
    n_classes : int
        Number of classes for classification head.
    dropout : float
    use_type_embedding : bool
    """

    def __init__(
        self,
        static_input_dim: int,
        temporal_input_dim: int = 0,
        static_hidden_dims: Optional[list] = None,
        static_embedding_dim: int = 64,
        temporal_architecture: str = "bilstm",
        temporal_embedding_dim: int = 64,
        fusion_hidden: int = 128,
        fusion_output_dim: int = 64,
        task: Literal["classification", "regression", "dual"] = "classification",
        n_classes: int = 4,
        dropout: float = 0.1,
        use_type_embedding: bool = True,
    ):
        super().__init__()

        self.static_encoder = StaticEncoder(
            input_dim=static_input_dim,
            hidden_dims=static_hidden_dims or [256, 256, 128],
            embedding_dim=static_embedding_dim,
            dropout=dropout,
            use_type_embedding=use_type_embedding,
        )

        self.has_temporal = temporal_input_dim > 0
        if self.has_temporal:
            self.temporal_encoder = build_temporal_encoder(
                architecture=temporal_architecture,
                input_dim=temporal_input_dim,
                embedding_dim=temporal_embedding_dim,
                dropout=dropout,
            )
            self.fusion = FusionMLP(
                static_dim=static_embedding_dim,
                temporal_dim=temporal_embedding_dim,
                fusion_hidden=fusion_hidden,
                output_dim=fusion_output_dim,
                dropout=dropout,
            )
        else:
            self.fusion = StaticOnlyFusion(
                static_dim=static_embedding_dim,
                output_dim=fusion_output_dim,
                dropout=dropout,
            )

        # Task heads
        self.task = task
        if task in ("classification", "dual"):
            self.cls_head = nn.Linear(fusion_output_dim, n_classes)

        if task in ("regression", "dual"):
            # Regression head for stability index chi
            self.reg_head = nn.Sequential(
                nn.Linear(fusion_output_dim, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )

        self.fusion_output_dim = fusion_output_dim

    def forward(
        self,
        static_x: torch.Tensor,
        type_codes: Optional[torch.Tensor] = None,
        sequence_x: Optional[torch.Tensor] = None,
        seq_lengths: Optional[torch.Tensor] = None,
        seq_padding_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Forward pass.

        Parameters
        ----------
        static_x : torch.Tensor
            Shape (batch, static_input_dim).
        type_codes : torch.Tensor, optional
            Shape (batch,).
        sequence_x : torch.Tensor, optional
            Shape (batch, seq_len, temporal_input_dim).
        seq_lengths : torch.Tensor, optional
            Actual sequence lengths.
        seq_padding_mask : torch.Tensor, optional
            Shape (batch, seq_len).

        Returns
        -------
        dict with keys: embedding, logits, chi (depending on task heads).
        """
        static_emb = self.static_encoder(static_x, type_codes)

        if self.has_temporal and sequence_x is not None:
            temporal_emb = self.temporal_encoder(sequence_x, seq_lengths, seq_padding_mask)
            fused = self.fusion(static_emb, temporal_emb)
        else:
            fused = self.fusion(static_emb)

        output = {"embedding": fused}

        if self.task in ("classification", "dual"):
            output["logits"] = self.cls_head(fused)

        if self.task in ("regression", "dual"):
            output["chi"] = self.reg_head(fused).squeeze(-1)

        return output

    def get_embedding(
        self,
        static_x: torch.Tensor,
        type_codes: Optional[torch.Tensor] = None,
        sequence_x: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Extract fused embedding without task heads (for anomaly detection)."""
        with torch.no_grad():
            out = self.forward(static_x, type_codes, sequence_x)
        return out["embedding"]