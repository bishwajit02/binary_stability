"""
Radial velocity processor for FITS time-series data.

Processes RV measurements into ML-ready sequences and
extracts physical parameters for verification against Gaia NSS values.

Supports:
    - Keplerian orbit fitting (scipy curve_fit)
    - RV residual analysis (O-C)
    - RV-derived mass function for cross-validation with Gaia values
    - Sequence construction for temporal encoder
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict
from typing import Optional, Tuple, Dict
from physics.constants import LOG_EPSILON, G, M_SUN, SEC_PER_DAY, KMS_TO_MS
from utils.logging_utils import get_logger

logger = get_logger(__name__)


def keplerian_rv(
    t: np.ndarray,
    K: float,
    P: float,
    e: float,
    omega: float,
    t0: float,
    gamma: float,
) -> np.ndarray:
    """
    Keplerian radial velocity model for SB1 system.

    RV(t) = gamma + K * [cos(nu(t) + omega) + e * cos(omega)]

    Parameters
    ----------
    t : np.ndarray
        Time array (days).
    K : float
        RV semi-amplitude (km/s).
    P : float
        Orbital period (days).
    e : float
        Eccentricity.
    omega : float
        Argument of periastron (radians).
    t0 : float
        Time of periastron (days).
    gamma : float
        Center-of-mass velocity (km/s).

    Returns
    -------
    np.ndarray
        Model RV values (km/s).
    """
    e = np.clip(e, 0.0, 0.9999)
    M = 2.0 * np.pi * (t - t0) / P  # Mean anomaly
    nu = _mean_to_true_anomaly(M, e)  # True anomaly
    return gamma + K * (np.cos(nu + omega) + e * np.cos(omega))


def _mean_to_true_anomaly(M: np.ndarray, e: float, n_iter: int = 50) -> np.ndarray:
    """
    Convert mean anomaly to true anomaly via eccentric anomaly (Newton-Raphson).

    Parameters
    ----------
    M : np.ndarray
        Mean anomaly (radians).
    e : float
        Eccentricity.
    n_iter : int
        Number of Newton-Raphson iterations.

    Returns
    -------
    np.ndarray
        True anomaly (radians).
    """
    # Initial guess: eccentric anomaly E ≈ M
    E = M.copy()
    for _ in range(n_iter):
        dE = (M - E + e * np.sin(E)) / (1.0 - e * np.cos(E))
        E += dE
        if np.max(np.abs(dE)) < 1e-10:
            break

    # True anomaly from eccentric anomaly
    nu = 2.0 * np.arctan2(
        np.sqrt(1 + e) * np.sin(E / 2.0),
        np.sqrt(1 - e) * np.cos(E / 2.0),
    )
    return nu


def fit_keplerian(
    time: np.ndarray,
    rv: np.ndarray,
    rv_err: Optional[np.ndarray] = None,
    period_guess: float = 100.0,
    n_restarts: int = 5,
) -> Dict:
    """
    Fit a Keplerian RV orbit to observed data.

    Parameters
    ----------
    time : np.ndarray
        Observation times (days).
    rv : np.ndarray
        Radial velocities (km/s).
    rv_err : np.ndarray, optional
        RV uncertainties.
    period_guess : float
        Initial period guess (days).
    n_restarts : int
        Number of random restarts for robustness.

    Returns
    -------
    dict with keys: K, P, e, omega, t0, gamma, residuals, chi2_reduced
    """
    try:
        from scipy.optimize import curve_fit
    except ImportError:
        raise ImportError("scipy is required for Keplerian fitting. pip install scipy")

    sigma = rv_err if rv_err is not None else np.ones_like(rv)

    best_chi2 = np.inf
    best_params = None

    for _ in range(n_restarts):
        p0 = [
            np.std(rv) * np.sqrt(2),       # K
            period_guess * (0.5 + np.random.rand()),  # P
            np.random.uniform(0, 0.5),     # e
            np.random.uniform(0, 2 * np.pi),  # omega
            time[np.argmax(rv)],            # t0
            np.median(rv),                  # gamma
        ]
        bounds = (
            [0, 0.1, 0, 0, time.min(), rv.min() - 3 * np.std(rv)],
            [np.inf, np.inf, 0.9999, 2 * np.pi, time.max(), rv.max() + 3 * np.std(rv)],
        )
        try:
            popt, _ = curve_fit(
                keplerian_rv, time, rv,
                p0=p0, sigma=sigma, bounds=bounds,
                maxfev=5000,
            )
            rv_model = keplerian_rv(time, *popt)
            residuals = rv - rv_model
            chi2 = np.sum((residuals / sigma) ** 2) / max(len(rv) - 6, 1)

            if chi2 < best_chi2:
                best_chi2 = chi2
                best_params = popt
        except Exception:
            continue

    if best_params is None:
        logger.warning("Keplerian fit failed — returning NaN parameters.")
        return {k: np.nan for k in ["K", "P", "e", "omega", "t0", "gamma", "chi2_reduced"]}

    K, P, e, omega, t0, gamma = best_params
    rv_model = keplerian_rv(time, *best_params)
    residuals = rv - rv_model

    return {
        "K": K,
        "P": P,
        "e": e,
        "omega": omega,
        "t0": t0,
        "gamma": gamma,
        "residuals": residuals,
        "chi2_reduced": best_chi2,
        "rv_model": rv_model,
    }


def build_rv_sequence(
    time: np.ndarray,
    rv: np.ndarray,
    rv_err: Optional[np.ndarray] = None,
    period: Optional[float] = None,
    t0: float = 0.0,
    n_points: int = 128,
) -> np.ndarray:
    """
    Build a phase-folded, resampled RV sequence for temporal encoder input.

    Output shape: (n_points, 4)
    Features: [phase, rv_normalized, rv_err_normalized, sin(2pi*phase)]

    Parameters
    ----------
    time, rv, rv_err : np.ndarray
    period : float, optional
    t0 : float
    n_points : int

    Returns
    -------
    np.ndarray shape (n_points, 4).
    """
    good = np.isfinite(rv) & np.isfinite(time)
    if rv_err is not None:
        good &= np.isfinite(rv_err) & (rv_err > 0)

    if good.sum() < 5:
        return np.zeros((n_points, 4), dtype=np.float32)

    t, v, e = time[good], rv[good], rv_err[good] if rv_err is not None else np.ones(good.sum())

    # Normalize RV by semi-amplitude proxy
    rv_center = np.median(v)
    rv_scale = np.std(v) + LOG_EPSILON
    v_norm = (v - rv_center) / rv_scale
    e_norm = e / rv_scale

    if period is not None and period > 0:
        phase = ((t - t0) % period) / period
    else:
        phase = (t - t.min()) / (t.max() - t.min() + LOG_EPSILON)

    sort_idx = np.argsort(phase)
    phase, v_norm, e_norm = phase[sort_idx], v_norm[sort_idx], e_norm[sort_idx]

    phase_u = np.linspace(0, 1, n_points, endpoint=False)
    phase_ext = np.concatenate([phase - 1, phase, phase + 1])
    v_ext = np.tile(v_norm, 3)
    e_ext = np.tile(e_norm, 3)

    v_u = np.interp(phase_u, phase_ext, v_ext)
    e_u = np.interp(phase_u, phase_ext, e_ext)

    phi_rad = 2.0 * np.pi * phase_u

    sequence = np.stack([
        phase_u,
        v_u,
        e_u,
        np.sin(phi_rad),
    ], axis=1).astype(np.float32)

    return sequence


def verify_rv_against_gaia(
    fit_result: Dict,
    gaia_K1: float,
    gaia_period: float,
    gaia_ecc: float,
    tolerance_K: float = 0.2,
    tolerance_P: float = 0.05,
) -> Dict:
    """
    Cross-validate FITS RV fit against Gaia NSS catalog values.

    Used to verify equation consistency (PPT Section: stability verification).

    Parameters
    ----------
    fit_result : dict
        Output of fit_keplerian().
    gaia_K1, gaia_period, gaia_ecc : float
        Catalog values from Gaia NSS.
    tolerance_K, tolerance_P : float
        Fractional tolerances for agreement check.

    Returns
    -------
    dict with consistency flags and relative differences.
    """
    if any(np.isnan(v) for v in [fit_result.get("K", np.nan), gaia_K1, gaia_period]):
        return {"consistent": None, "note": "insufficient data"}

    rel_K = abs(fit_result["K"] - gaia_K1) / (gaia_K1 + LOG_EPSILON)
    rel_P = abs(fit_result["P"] - gaia_period) / (gaia_period + LOG_EPSILON)
    rel_e = abs(fit_result["e"] - gaia_ecc)

    consistent = rel_K < tolerance_K and rel_P < tolerance_P

    return {
        "consistent": consistent,
        "rel_K_diff": rel_K,
        "rel_P_diff": rel_P,
        "abs_e_diff": rel_e,
        "fits_K": fit_result["K"],
        "gaia_K": gaia_K1,
        "fits_P": fit_result["P"],
        "gaia_P": gaia_period,
        "chi2_reduced": fit_result.get("chi2_reduced", np.nan),
    }