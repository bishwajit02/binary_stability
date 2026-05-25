"""
Static encoder — Dense branch for orbital feature processing.

Architecture from README:
    Input → Dense → LayerNorm → GELU → Embedding

Processes static orbital and dynamical descriptors.
Produces a fixed-dimensional physics embedding.
"""

import torch
import torch.nn as nn
from typing import Optional


class ResidualBlock(nn.Module):
    """
    Dense residual block with LayerNorm and GELU activation.

    Architecture:
        x → Linear → LayerNorm → GELU → Linear → LayerNorm → + x → output
    """

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class StaticEncoder(nn.Module):
    """
    Static branch encoder for orbital/dynamical features.

    Encodes the unified physics feature vector into a latent embedding
    suitable for fusion with temporal encodings.

    Parameters
    ----------
    input_dim : int
        Dimensionality of input feature vector.
    hidden_dims : list of int
        Dimensions of hidden layers (default: [256, 256, 128]).
    embedding_dim : int
        Output embedding dimension (default: 64).
    dropout : float
        Dropout probability.
    use_type_embedding : bool
        If True, include learnable solution-type embedding.
    n_types : int
        Number of binary solution types (5 for Gaia NSS).
    type_embedding_dim : int
        Dimension of type embedding.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Optional[list] = None,
        embedding_dim: int = 64,
        dropout: float = 0.1,
        use_type_embedding: bool = True,
        n_types: int = 5,
        type_embedding_dim: int = 16,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [256, 256, 128]

        self.use_type_embedding = use_type_embedding

        # Type-aware embedding lookup
        if use_type_embedding:
            self.type_embedding = nn.Embedding(n_types + 1, type_embedding_dim, padding_idx=n_types)
            effective_input_dim = input_dim + type_embedding_dim
        else:
            effective_input_dim = input_dim

        # Input projection
        layers = [
            nn.Linear(effective_input_dim, hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),
            nn.GELU(),
            nn.Dropout(dropout),
        ]

        # Hidden residual blocks with dimension transitions
        for i in range(len(hidden_dims) - 1):
            if hidden_dims[i] != hidden_dims[i + 1]:
                layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
                layers.append(nn.LayerNorm(hidden_dims[i + 1]))
                layers.append(nn.GELU())
            else:
                layers.append(ResidualBlock(hidden_dims[i], dropout=dropout))

        self.trunk = nn.Sequential(*layers)

        # Output projection to embedding space
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dims[-1], embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

        self.embedding_dim = embedding_dim
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        x: torch.Tensor,
        type_codes: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Shape (batch_size, input_dim) — normalized feature vector.
        type_codes : torch.Tensor, optional
            Shape (batch_size,) — integer solution type codes.

        Returns
        -------
        torch.Tensor
            Shape (batch_size, embedding_dim) — physics embedding.
        """
        if self.use_type_embedding and type_codes is not None:
            type_emb = self.type_embedding(type_codes)
            x = torch.cat([x, type_emb], dim=-1)

        h = self.trunk(x)
        return self.output_proj(h)