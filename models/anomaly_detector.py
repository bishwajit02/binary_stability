"""
Anomaly detector for binary evolution outlier identification.

Wraps autoencoder anomaly scoring with:
    - Threshold calibration (percentile-based)
    - Multi-score ensemble (reconstruction + latent distance)
    - Compact object candidate screening
    - Per-type anomaly ranking
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Union
from models.autoencoder import StandardAutoencoder, VariationalAutoencoder


class BinaryAnomalyDetector:
    """
    Physics-aware anomaly detector for Gaia NSS binary systems.

    Uses autoencoder reconstruction error as the primary anomaly signal.
    High error = system outside the learned orbital manifold = candidate for follow-up.

    Parameters
    ----------
    model : StandardAutoencoder or VariationalAutoencoder
        Fitted autoencoder model.
    threshold_percentile : float
        Percentile of training scores used as anomaly threshold (default: 95).
    device : str
        Torch device string.
    """

    def __init__(
        self,
        model: Union[StandardAutoencoder, VariationalAutoencoder],
        threshold_percentile: float = 95.0,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.model.eval()
        self.threshold_percentile = threshold_percentile
        self.device = device
        self.threshold_ = None
        self.training_score_stats_ = None

    def fit_threshold(self, x: torch.Tensor) -> "BinaryAnomalyDetector":
        """
        Compute anomaly threshold from training/validation data.

        Parameters
        ----------
        x : torch.Tensor
            Training feature tensor.

        Returns
        -------
        self
        """
        with torch.no_grad():
            scores = self.model.anomaly_score(x.to(self.device)).cpu().numpy()

        self.threshold_ = np.percentile(scores, self.threshold_percentile)
        self.training_score_stats_ = {
            "mean": float(scores.mean()),
            "std": float(scores.std()),
            "p50": float(np.percentile(scores, 50)),
            "p95": float(np.percentile(scores, 95)),
            "p99": float(np.percentile(scores, 99)),
        }
        return self

    def score(self, x: torch.Tensor) -> np.ndarray:
        """
        Compute anomaly scores for input samples.

        Parameters
        ----------
        x : torch.Tensor
            Shape (n_samples, feature_dim).

        Returns
        -------
        np.ndarray
            Shape (n_samples,) — anomaly scores.
        """
        self.model.eval()
        with torch.no_grad():
            return self.model.anomaly_score(x.to(self.device)).cpu().numpy()

    def predict(self, x: torch.Tensor) -> np.ndarray:
        """
        Binary anomaly predictions: 1 = anomaly, 0 = normal.

        Parameters
        ----------
        x : torch.Tensor

        Returns
        -------
        np.ndarray of int
        """
        if self.threshold_ is None:
            raise RuntimeError("Call fit_threshold() before predict().")
        scores = self.score(x)
        return (scores > self.threshold_).astype(int)

    def top_anomalies(
        self,
        x: torch.Tensor,
        source_ids: Optional[np.ndarray] = None,
        top_k: int = 100,
    ) -> dict:
        """
        Return the top-k most anomalous systems.

        Parameters
        ----------
        x : torch.Tensor
        source_ids : np.ndarray, optional
            Source IDs for annotation.
        top_k : int
            Number of top anomalies to return.

        Returns
        -------
        dict with keys: indices, scores, source_ids (if provided).
        """
        scores = self.score(x)
        top_indices = np.argsort(scores)[::-1][:top_k]
        result = {
            "indices": top_indices,
            "scores": scores[top_indices],
            "threshold": self.threshold_,
        }
        if source_ids is not None:
            result["source_ids"] = source_ids[top_indices]
        return result

    def compact_object_screen(
        self,
        x: torch.Tensor,
        mass_functions: np.ndarray,
        score_percentile_min: float = 90.0,
        mass_function_min: float = 0.5,
    ) -> np.ndarray:
        """
        Screen for compact object companion candidates.

        Combines high anomaly score with high mass function.
        Both signals together indicate a potentially hidden heavy companion.

        Parameters
        ----------
        x : torch.Tensor
        mass_functions : np.ndarray
            Pre-computed mass function values (solar masses).
        score_percentile_min : float
            Minimum anomaly score percentile for candidates.
        mass_function_min : float
            Minimum mass function (solar masses) for candidates.

        Returns
        -------
        np.ndarray
            Boolean mask — True for compact object candidates.
        """
        scores = self.score(x)
        score_threshold = np.percentile(scores, score_percentile_min)
        high_score = scores >= score_threshold
        high_fM = mass_functions >= mass_function_min

        return high_score & high_fM

    def get_latent_codes(self, x: torch.Tensor) -> np.ndarray:
        """
        Extract latent representations for visualization.

        Parameters
        ----------
        x : torch.Tensor

        Returns
        -------
        np.ndarray
            Shape (n_samples, latent_dim).
        """
        self.model.eval()
        with torch.no_grad():
            if isinstance(self.model, VariationalAutoencoder):
                z = self.model.sample_latent(x.to(self.device))
            else:
                z = self.model.encode(x.to(self.device))
        return z.cpu().numpy()