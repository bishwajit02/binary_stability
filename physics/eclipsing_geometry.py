"""
Eclipsing binary geometry module.

Implements photometric feature engineering for EclipsingBinary systems.

Physical quantities covered:
    - Eclipse asymmetry
    - Fill factors (Roche lobe occupation)
    - Luminosity and temperature ratios
    - Contact binary indicators
    - Mass transfer state proxies
"""

import numpy as np
from physics.constants import LOG_EPSILON


def eclipse_asymmetry(
    duration_primary: float,
    duration_secondary: float,
) -> float:
    """
    Compute eclipse asymmetry delta_eclipse.

    delta_eclipse = |duration_primary - duration_secondary|

    Interpretation:
        - Accretion asymmetry
        - Tidal distortion
        - Orbital irregularity

    Parameters
    ----------
    duration_primary : float
        Duration of primary eclipse (days or normalized).
    duration_secondary : float
        Duration of secondary eclipse (days or normalized).

    Returns
    -------
    float
        Eclipse asymmetry (same units as input).
    """
    return abs(duration_primary - duration_secondary)


def eclipse_ratio(
    duration_primary: float,
    duration_secondary: float,
) -> float:
    """
    Compute ratio of eclipse durations.

    ratio = duration_primary / duration_secondary

    Strongly deviates from 1.0 → significant orbital asymmetry.

    Parameters
    ----------
    duration_primary : float
    duration_secondary : float

    Returns
    -------
    float
        Eclipse ratio.
    """
    if abs(duration_secondary) < LOG_EPSILON:
        return np.nan
    return duration_primary / duration_secondary


def fill_factor(radius_star: float, roche_lobe_radius: float) -> float:
    """
    Compute Roche lobe fill factor.

    f = R_star / R_roche

    Interpretation:
        f < 1.0   → detached binary
        f ~ 1.0   → semi-detached (Roche lobe overflow)
        f > 1.0   → contact binary (unphysical in isolation)

    Parameters
    ----------
    radius_star : float
        Stellar radius (in units consistent with roche_lobe_radius).
    roche_lobe_radius : float
        Roche lobe radius estimate.

    Returns
    -------
    float
        Fill factor.
    """
    if abs(roche_lobe_radius) < LOG_EPSILON:
        return np.nan
    return radius_star / roche_lobe_radius


def roche_lobe_radius_eggleton(q: float, a: float) -> float:
    """
    Compute Roche lobe radius using Eggleton (1983) formula.

    R_L / a = 0.49 q^(2/3) / [0.6 q^(2/3) + ln(1 + q^(1/3))]

    Parameters
    ----------
    q : float
        Mass ratio M_donor / M_accretor.
    a : float
        Orbital separation (any units).

    Returns
    -------
    float
        Roche lobe radius in same units as a.
    """
    if q <= 0:
        return np.nan
    q23 = q ** (2.0 / 3.0)
    q13 = q ** (1.0 / 3.0)
    RL_over_a = 0.49 * q23 / (0.6 * q23 + np.log(1.0 + q13))
    return RL_over_a * a


def luminosity_ratio(L1: float, L2: float) -> float:
    """
    Compute luminosity ratio L2/L1.

    Interpretation:
        Strongly deviates from 1.0 → evolutionary difference or compact companion.

    Parameters
    ----------
    L1 : float
        Primary luminosity.
    L2 : float
        Secondary luminosity.

    Returns
    -------
    float
        Luminosity ratio L2/L1.
    """
    if abs(L1) < LOG_EPSILON:
        return np.nan
    return L2 / L1


def temperature_ratio(T1: float, T2: float) -> float:
    """
    Compute temperature ratio T2/T1.

    Parameters
    ----------
    T1 : float
        Primary effective temperature (K).
    T2 : float
        Secondary effective temperature (K).

    Returns
    -------
    float
        Temperature ratio T2/T1.
    """
    if abs(T1) < LOG_EPSILON:
        return np.nan
    return T2 / T1


def contact_binary_indicator(fill_factor_primary: float, fill_factor_secondary: float) -> int:
    """
    Binary flag indicating contact binary state.

    If both fill factors are >= 0.9, system is likely in contact.

    Parameters
    ----------
    fill_factor_primary : float
    fill_factor_secondary : float

    Returns
    -------
    int
        1 if contact binary, 0 otherwise.
    """
    if np.isnan(fill_factor_primary) or np.isnan(fill_factor_secondary):
        return 0
    return int(fill_factor_primary >= 0.9 and fill_factor_secondary >= 0.9)


def normalized_eclipse_depth_ratio(depth_primary: float, depth_secondary: float) -> float:
    """
    Compute ratio of eclipse depths.

    Depth ratio encodes the luminosity contrast between components.

    Parameters
    ----------
    depth_primary : float
        Depth of primary eclipse (magnitude or normalized flux).
    depth_secondary : float
        Depth of secondary eclipse.

    Returns
    -------
    float
        Depth ratio.
    """
    if abs(depth_secondary) < LOG_EPSILON:
        return np.nan
    return depth_primary / depth_secondary


def eclipsing_geometry_features(row: dict) -> dict:
    """
    Extract all eclipsing binary geometry features from a Gaia NSS row.

    Designed to handle missing values gracefully via NaN propagation.

    Parameters
    ----------
    row : dict
        Dictionary of Gaia NSS columns for one EclipsingBinary system.

    Returns
    -------
    dict
        Dictionary of engineered geometric features.
    """
    period = row.get("period", np.nan)
    eccentricity = row.get("eccentricity", 0.0)
    if np.isnan(eccentricity):
        eccentricity = 0.0

    # Eclipsing binaries in Gaia NSS typically have circular orbits (e=0)
    # t_periastron encodes the phase offset for the primary eclipse
    t_peri = row.get("t_periastron", np.nan)

    # Phase of primary eclipse (normalized to period)
    phase_primary = np.nan
    if not (np.isnan(t_peri) or np.isnan(period) or period <= 0):
        phase_primary = (t_peri % period) / period

    return {
        "period": period,
        "eccentricity": eccentricity,
        "phase_primary": phase_primary,
        "log_period": np.log10(max(period, LOG_EPSILON)) if not np.isnan(period) else np.nan,
    }