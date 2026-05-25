"""
Autoencoder and Variational Autoencoder for binary evolution anomaly detection.

Tasks from README:
    - Discover unusual binaries
    - Detect compact object candidates
    - Identify pseudo-binary states
    - Latent manifold learning for OrbitalAlternative systems

Two architectures:
    1. StandardAutoencoder — reconstruction-based anomaly scoring
    2. VariationalAutoencoder (VAE) — latent density-based anomaly scoring

Anomaly score = reconstruction loss (per sample).
High reconstruction error → unusual system → candidate for follow-up.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class EncoderBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class StandardAutoencoder(nn.Module):
    """
    Deterministic autoencoder for orbital feature reconstruction.

    Anomaly score = MSE reconstruction error per sample.
    High error = system lies outside the learned orbital manifold.

    Parameters
    ----------
    input_dim : int
        Input feature dimension.
    hidden_dims : list of int
        Encoder hidden dimensions (decoder mirrors these).
    latent_dim : int
        Bottleneck dimension.
    dropout : float
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Optional[list] = None,
        latent_dim: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [128, 64, 32]

        # Encoder
        enc_layers = []
        in_d = input_dim
        for h_d in hidden_dims:
            enc_layers.append(EncoderBlock(in_d, h_d, dropout))
            in_d = h_d
        enc_layers.append(nn.Linear(in_d, latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        # Decoder (mirrors encoder)
        dec_layers = []
        in_d = latent_dim
        for h_d in reversed(hidden_dims):
            dec_layers.append(EncoderBlock(in_d, h_d, dropout))
            in_d = h_d
        dec_layers.append(nn.Linear(in_d, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

        self.latent_dim = latent_dim

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        (reconstruction, latent_code)
        """
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z

    def reconstruction_loss(self, x: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
        x_hat, _ = self.forward(x)
        return F.mse_loss(x_hat, x, reduction=reduction)

    def anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """Per-sample reconstruction error for anomaly ranking."""
        x_hat, _ = self.forward(x)
        return F.mse_loss(x_hat, x, reduction="none").mean(dim=-1)


class VariationalAutoencoder(nn.Module):
    """
    Variational Autoencoder for latent binary evolution manifold learning.

    Anomaly score = ELBO loss (reconstruction + KL divergence).
    Low ELBO likelihood → unusual system.

    Parameters
    ----------
    input_dim : int
    hidden_dims : list of int
    latent_dim : int
    dropout : float
    beta : float
        KL weight (beta-VAE). beta > 1 encourages disentanglement.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Optional[list] = None,
        latent_dim: int = 16,
        dropout: float = 0.1,
        beta: float = 1.0,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [128, 64, 32]

        self.beta = beta

        # Encoder trunk
        enc_layers = []
        in_d = input_dim
        for h_d in hidden_dims:
            enc_layers.append(EncoderBlock(in_d, h_d, dropout))
            in_d = h_d
        self.encoder_trunk = nn.Sequential(*enc_layers)

        # Latent distribution parameters
        self.mu_layer = nn.Linear(in_d, latent_dim)
        self.logvar_layer = nn.Linear(in_d, latent_dim)

        # Decoder
        dec_layers = []
        in_d = latent_dim
        for h_d in reversed(hidden_dims):
            dec_layers.append(EncoderBlock(in_d, h_d, dropout))
            in_d = h_d
        dec_layers.append(nn.Linear(in_d, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

        self.latent_dim = latent_dim

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (mu, logvar)."""
        h = self.encoder_trunk(x)
        return self.mu_layer(h), self.logvar_layer(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick: z = mu + eps * std."""
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu  # Deterministic at inference

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        (reconstruction, mu, logvar)
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

    def elbo_loss(self, x: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        Compute ELBO = reconstruction_loss + beta * KL_divergence.

        Returns
        -------
        (total_loss, components_dict)
        """
        x_hat, mu, logvar = self.forward(x)
        recon = F.mse_loss(x_hat, x, reduction="mean")
        # KL: -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        total = recon + self.beta * kl
        return total, {"recon_loss": recon.item(), "kl_loss": kl.item()}

    def anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """
        Per-sample anomaly score using reconstruction + KL.

        Parameters
        ----------
        x : torch.Tensor
            Shape (batch, input_dim).

        Returns
        -------
        torch.Tensor
            Shape (batch,) — anomaly scores.
        """
        x_hat, mu, logvar = self.forward(x)
        recon_per_sample = F.mse_loss(x_hat, x, reduction="none").mean(dim=-1)
        kl_per_sample = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean(dim=-1)
        return recon_per_sample + self.beta * kl_per_sample

    def sample_latent(self, x: torch.Tensor) -> torch.Tensor:
        """Extract mean latent code (deterministic, for visualization)."""
        with torch.no_grad():
            mu, _ = self.encode(x)
        return mu