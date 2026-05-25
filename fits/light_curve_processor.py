"""
Light curve processor for FITS photometry data.

Converts raw FITS photometry into ML-ready temporal sequences.

Pipeline:
    1. Quality masking (NaN, outlier sigma-clipping)
    2. Normalization (median flux = 1.0)
    3. Phase-folding on orbital period
    4. Uniform resampling to fixed sequence length
    5. Feature vector construction per time step
"""

import numpy as np
import logging
import pandas as pd
from typing import Optional, Tuple
from physics.constants import LOG_EPSILON
from utils.logging_utils import get_logger

logger = get_logger(__name__)


def sigma_clip(flux: np.ndarray, n_sigma: float = 4.0) -> np.ndarray:
    """
    Boolean mask: True = good point, False = outlier.

    Parameters
    ----------
    flux : np.ndarray
    n_sigma : float

    Returns
    -------
    np.ndarray of bool
    """
    median = np.nanmedian(flux)
    mad = np.nanmedian(np.abs(flux - median))
    std_est = 1.4826 * mad
    return np.abs(flux - median) < n_sigma * std_est


def normalize_flux(flux: np.ndarray) -> np.ndarray:
    """
    Normalize flux so that median = 1.0.

    Parameters
    ----------
    flux : np.ndarray

    Returns
    -------
    np.ndarray
    """
    median = np.nanmedian(flux)
    if abs(median) < LOG_EPSILON:
        return flux
    return flux / median


def phase_fold(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float = 0.0,
    flux_err: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Phase-fold a light curve onto orbital period.

    Phase = ((time - t0) mod period) / period  ∈ [0, 1)

    Parameters
    ----------
    time : np.ndarray
    flux : np.ndarray
    period : float
        Orbital period (same units as time).
    t0 : float
        Reference epoch (e.g., time of periastron).
    flux_err : np.ndarray, optional

    Returns
    -------
    (phase, sorted_flux, sorted_err)
        Sorted by phase.
    """
    phase = ((time - t0) % period) / period
    sort_idx = np.argsort(phase)
    err_sorted = flux_err[sort_idx] if flux_err is not None else None
    return phase[sort_idx], flux[sort_idx], err_sorted


def resample_to_fixed_length(
    phase: np.ndarray,
    flux: np.ndarray,
    n_points: int = 256,
    flux_err: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Resample a phase-folded light curve to n_points using linear interpolation.

    Parameters
    ----------
    phase : np.ndarray
        Phase values in [0, 1), sorted.
    flux : np.ndarray
    n_points : int
        Target number of phase bins.
    flux_err : np.ndarray, optional

    Returns
    -------
    (phase_uniform, flux_resampled, err_resampled)
    """
    phase_uniform = np.linspace(0.0, 1.0, n_points, endpoint=False)
    # Wrap phase for circular interpolation
    phase_ext = np.concatenate([phase - 1.0, phase, phase + 1.0])
    flux_ext = np.tile(flux, 3)

    flux_resampled = np.interp(phase_uniform, phase_ext, flux_ext)

    if flux_err is not None:
        err_ext = np.tile(flux_err, 3)
        err_resampled = np.interp(phase_uniform, phase_ext, err_ext)
    else:
        err_resampled = np.ones(n_points) * np.nanstd(flux_resampled) * 0.1

    return phase_uniform, flux_resampled, err_resampled


def build_lightcurve_sequence(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float = 0.0,
    flux_err: Optional[np.ndarray] = None,
    n_points: int = 256,
    n_sigma_clip: float = 4.0,
) -> np.ndarray:
    """
    Full pipeline: raw LC → ML-ready sequence tensor.

    Output shape: (n_points, n_features)
    Features per timestep: [phase, normalized_flux, flux_err_normalized, sin(2pi*phase), cos(2pi*phase)]

    Parameters
    ----------
    time : np.ndarray
    flux : np.ndarray
    period : float
    t0 : float
    flux_err : np.ndarray, optional
    n_points : int
    n_sigma_clip : float

    Returns
    -------
    np.ndarray
        Shape (n_points, 5) — temporal feature matrix.
    """
    # Quality mask
    good = np.isfinite(flux) & np.isfinite(time)
    if flux_err is not None:
        good &= np.isfinite(flux_err) & (flux_err > 0)
    good &= sigma_clip(flux[good] if good.any() else flux, n_sigma_clip)[good] if good.any() else good

    if good.sum() < 10:
        logger.warning(f"Only {good.sum()} good LC points — returning zero sequence.")
        return np.zeros((n_points, 5), dtype=np.float32)

    t_clean = time[good]
    f_clean = flux[good]
    e_clean = flux_err[good] if flux_err is not None else None

    # Normalize
    f_norm = normalize_flux(f_clean)
    if e_clean is not None:
        median_f = np.nanmedian(f_clean)
        e_norm = e_clean / (abs(median_f) + LOG_EPSILON)
    else:
        e_norm = None

    # Phase fold
    phase, f_folded, e_folded = phase_fold(t_clean, f_norm, period, t0, e_norm)

    # Resample
    phase_u, f_u, e_u = resample_to_fixed_length(phase, f_folded, n_points, e_folded)

    # Build feature matrix
    phi_rad = 2.0 * np.pi * phase_u
    sequence = np.stack([
        phase_u,
        f_u,
        e_u,
        np.sin(phi_rad),
        np.cos(phi_rad),
    ], axis=1).astype(np.float32)

    return sequence


def extract_lightcurve_statistics(
    flux: np.ndarray,
    period: Optional[float] = None,
    time: Optional[np.ndarray] = None,
) -> dict:
    """
    Compute summary statistics from a light curve for static feature augmentation.

    Parameters
    ----------
    flux : np.ndarray
    period : float, optional
    time : np.ndarray, optional

    Returns
    -------
    dict of scalar features.
    """
    flux = flux[np.isfinite(flux)]
    if len(flux) == 0:
        return {k: np.nan for k in [
            "lc_amplitude", "lc_std", "lc_skewness", "lc_kurtosis",
            "lc_p5", "lc_p95", "lc_iqr"
        ]}

    p5, p25, p75, p95 = np.percentile(flux, [5, 25, 75, 95])

    return {
        "lc_amplitude": float(p95 - p5),
        "lc_std": float(np.std(flux)),
        "lc_skewness": float(_skewness(flux)),
        "lc_kurtosis": float(_kurtosis(flux)),
        "lc_p5": float(p5),
        "lc_p95": float(p95),
        "lc_iqr": float(p75 - p25),
    }


def _skewness(x: np.ndarray) -> float:
    mu = np.mean(x)
    sigma = np.std(x) + LOG_EPSILON
    return float(np.mean(((x - mu) / sigma) ** 3))


def _kurtosis(x: np.ndarray) -> float:
    mu = np.mean(x)
    sigma = np.std(x) + LOG_EPSILON
    return float(np.mean(((x - mu) / sigma) ** 4) - 3.0)