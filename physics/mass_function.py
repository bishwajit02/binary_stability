"""
Mass function module for spectroscopic binary systems.

Implements f(M) = (P K1^3 / 2*pi*G) * (1 - e^2)^(3/2)

This constrains (M2 sin i)^3 / (M1 + M2)^2.

Used in:
    - SB1 feature engineering
    - AstroSpectroSB1 feature engineering
    - Compact object candidate screening
"""

import numpy as np
from physics.constants import G, M_SUN, SEC_PER_DAY, KMS_TO_MS, LOG_EPSILON


def mass_function(
    period_days: float,
    K1_km_s: float,
    eccentricity: float,
) -> float:
    """
    Compute the spectroscopic mass function f(M).

    f(M) = (P * K1^3) / (2 * pi * G) * (1 - e^2)^(3/2)

    Result in solar masses.

    Parameters
    ----------
    period_days : float
        Orbital period in days.
    K1_km_s : float
        RV semi-amplitude of primary in km/s.
    eccentricity : float
        Orbital eccentricity.

    Returns
    -------
    float
        Mass function in solar masses. Returns NaN if inputs are unphysical.
    """
    if period_days <= 0 or K1_km_s <= 0:
        return np.nan

    P = period_days * SEC_PER_DAY          # seconds
    K1 = K1_km_s * KMS_TO_MS              # m/s
    e = np.clip(eccentricity, 0.0, 0.9999)

    numerator = P * K1**3 * (1.0 - e**2) ** 1.5
    denominator = 2.0 * np.pi * G

    f_M_kg = numerator / denominator
    return f_M_kg / M_SUN


def log_mass_function(
    period_days: float,
    K1_km_s: float,
    eccentricity: float,
) -> float:
    """
    Log10-scaled mass function for ML feature engineering.

    Parameters
    ----------
    period_days, K1_km_s, eccentricity : float
        Same as mass_function.

    Returns
    -------
    float
        log10(f(M) + epsilon) in solar masses.
    """
    f_M = mass_function(period_days, K1_km_s, eccentricity)
    if np.isnan(f_M):
        return np.nan
    return np.log10(np.maximum(f_M, LOG_EPSILON))


def minimum_companion_mass(
    mass_function_solar: float,
    primary_mass_solar: float,
    inclination_deg: float = 90.0,
) -> float:
    """
    Estimate minimum companion mass M2_min from f(M).

    Solves: f(M) = (M2 sin i)^3 / (M1 + M2)^2
    at i=90 deg (edge-on, maximum) for the minimum M2.

    Uses iterative Newton solver.

    Parameters
    ----------
    mass_function_solar : float
        Observed f(M) in solar masses.
    primary_mass_solar : float
        Primary mass estimate in solar masses.
    inclination_deg : float
        Inclination in degrees (default 90 = minimum mass estimate).

    Returns
    -------
    float
        Estimated minimum companion mass in solar masses.
    """
    if np.isnan(mass_function_solar) or mass_function_solar <= 0:
        return np.nan

    sin_i = np.sin(np.deg2rad(inclination_deg))
    fM = mass_function_solar
    M1 = primary_mass_solar

    # Initial guess
    M2 = max(0.1, (fM * (M1 + 1.0) ** 2) ** (1.0 / 3.0) / sin_i)

    for _ in range(100):
        f_eval = (M2 * sin_i) ** 3 / (M1 + M2) ** 2
        df_dM2 = (
            3 * sin_i**3 * M2**2 * (M1 + M2) ** 2
            - 2 * (M2 * sin_i) ** 3 * (M1 + M2)
        ) / (M1 + M2) ** 4
        delta = (f_eval - fM) / (df_dM2 + LOG_EPSILON)
        M2 -= delta
        M2 = max(M2, LOG_EPSILON)
        if abs(delta) < 1e-8:
            break

    return M2


def compact_object_flag(mass_function_solar: float, threshold: float = 1.4) -> int:
    """
    Flag potential compact object companions.

    Systems with f(M) > threshold solar masses may harbor
    neutron star or black hole companions.

    Parameters
    ----------
    mass_function_solar : float
        Mass function in solar masses.
    threshold : float
        Mass threshold in solar masses (default 1.4 = Chandrasekhar limit).

    Returns
    -------
    int
        1 if potential compact object, 0 otherwise.
    """
    if np.isnan(mass_function_solar):
        return 0
    return int(mass_function_solar > threshold)