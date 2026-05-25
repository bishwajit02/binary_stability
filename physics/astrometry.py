"""
Astrometry module.

Implements Thiele-Innes coefficient processing and astrometric
orbit reconstruction for Orbital and AstroSpectroSB1 systems.

Thiele-Innes coefficients (A, B, F, G) encode:
    - sky-plane orbital orientation
    - projected orbital geometry
    - orbital complexity

Extended coefficients (C, H) appear in AstroSpectroSB1 systems
and encode the spectro-astrometric coupling.
"""

import numpy as np
from physics.constants import LOG_EPSILON


def orbital_norm(A: float, B: float, F: float, G: float) -> float:
    """
    Compute Thiele-Innes orbital norm T.

    T = sqrt(A^2 + B^2 + F^2 + G^2)

    Interpretation:
        - Astrometric orbit strength
        - Projected orbital extent (mas equivalent)
        - Orbital complexity indicator

    Parameters
    ----------
    A, B, F, G : float
        Thiele-Innes coefficients (mas).

    Returns
    -------
    float
        Orbital norm in mas.
    """
    return np.sqrt(A**2 + B**2 + F**2 + G**2)


def log_orbital_norm(A: float, B: float, F: float, G: float) -> float:
    """Log10-scaled orbital norm for ML features."""
    T = orbital_norm(A, B, F, G)
    return np.log10(np.maximum(T, LOG_EPSILON))


def thiele_innes_to_campbell(A: float, B: float, F: float, G: float) -> dict:
    """
    Convert Thiele-Innes coefficients to Campbell orbital elements.

    Campbell elements: (a, omega, Omega, i)
    where:
        a     = semi-major axis (mas)
        omega = argument of periastron
        Omega = longitude of ascending node
        i     = inclination

    Equations follow Binnendijk (1960) / ESA Gaia DR3 convention.

    Parameters
    ----------
    A, B, F, G : float
        Thiele-Innes coefficients.

    Returns
    -------
    dict
        Campbell elements with keys: a_mas, omega_deg, Omega_deg, i_deg.
    """
    p = A**2 + B**2 + F**2 + G**2
    q = A * G - B * F

    # Semi-major axis
    a_mas = np.sqrt(0.5 * (p + 2.0 * np.abs(q)))

    if a_mas < LOG_EPSILON:
        return {
            "a_mas": np.nan,
            "omega_deg": np.nan,
            "Omega_deg": np.nan,
            "i_deg": np.nan,
        }

    # Inclination
    cos_i = q / (a_mas**2 + LOG_EPSILON)
    cos_i = np.clip(cos_i, -1.0, 1.0)
    i_rad = np.arccos(cos_i)
    i_deg = np.rad2deg(i_rad)

    # Omega + omega and Omega - omega
    sin_i = np.sin(i_rad) + LOG_EPSILON
    OmegaPomega = np.arctan2(B - F, A + G)
    OmegaMomega = np.arctan2(-B - F, A - G)

    Omega_rad = 0.5 * (OmegaPomega + OmegaMomega)
    omega_rad = 0.5 * (OmegaPomega - OmegaMomega)

    return {
        "a_mas": a_mas,
        "omega_deg": np.rad2deg(omega_rad) % 360.0,
        "Omega_deg": np.rad2deg(Omega_rad) % 360.0,
        "i_deg": i_deg,
    }


def astrometric_jitter(
    A: float, B: float, F: float, G: float,
    A_err: float, B_err: float, F_err: float, G_err: float,
) -> float:
    """
    Compute astrometric jitter as normalized coefficient uncertainty.

    Jitter = sqrt(A_err^2 + B_err^2 + F_err^2 + G_err^2) / orbital_norm

    High jitter → uncertain or complex orbital motion.

    Parameters
    ----------
    A, B, F, G : float
        Thiele-Innes coefficients.
    A_err, B_err, F_err, G_err : float
        Associated errors.

    Returns
    -------
    float
        Dimensionless astrometric jitter.
    """
    T = orbital_norm(A, B, F, G)
    if T < LOG_EPSILON:
        return np.nan
    err_norm = np.sqrt(A_err**2 + B_err**2 + F_err**2 + G_err**2)
    return err_norm / T


def extended_orbital_norm_astrospectro(
    A: float, B: float, F: float, G: float,
    C: float = 0.0, H: float = 0.0,
) -> float:
    """
    Extended orbital norm for AstroSpectroSB1 including C, H coefficients.

    T_ext = sqrt(A^2 + B^2 + F^2 + G^2 + C^2 + H^2)

    Parameters
    ----------
    A, B, F, G : float
        Standard Thiele-Innes coefficients.
    C, H : float
        Extended spectro-astrometric coefficients (default 0).

    Returns
    -------
    float
        Extended orbital norm.
    """
    return np.sqrt(A**2 + B**2 + F**2 + G**2 + C**2 + H**2)


def orbital_asymmetry(A: float, B: float, F: float, G: float) -> float:
    """
    Compute the orbital asymmetry: difference between semi-major and semi-minor axis.

    Asymmetry = |A^2 + B^2 - F^2 - G^2| / orbital_norm^2

    Parameters
    ----------
    A, B, F, G : float
        Thiele-Innes coefficients.

    Returns
    -------
    float
        Dimensionless orbital asymmetry.
    """
    T2 = A**2 + B**2 + F**2 + G**2
    if T2 < LOG_EPSILON:
        return np.nan
    return abs(A**2 + B**2 - F**2 - G**2) / T2


def angular_momentum_direction_proxy(B: float, A: float) -> float:
    """
    Compute B/A ratio as a proxy for angular momentum direction asymmetry.

    Useful for characterizing orbital orientation on the sky.

    Parameters
    ----------
    B, A : float
        Thiele-Innes B and A coefficients.

    Returns
    -------
    float
        tan(phi) proxy.
    """
    if abs(A) < LOG_EPSILON:
        return np.nan
    return B / A