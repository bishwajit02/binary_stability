"""
Orbital mechanics module.

Implements Keplerian and post-Keplerian orbital quantities derived from
Gaia NSS observables. Designed for physics-aware feature engineering.
"""

import numpy as np
from physics.constants import G, M_SUN, AU, SEC_PER_DAY, KMS_TO_MS, LOG_EPSILON


def period_to_seconds(period_days: float) -> float:
    """Convert orbital period from days to seconds."""
    return period_days * SEC_PER_DAY


def semi_major_axis_from_kepler(period_days: float, total_mass_solar: float) -> float:
    """
    Compute semi-major axis from Kepler's third law.

    a^3 = G * M_total * P^2 / (4 * pi^2)

    Parameters
    ----------
    period_days : float
        Orbital period in days.
    total_mass_solar : float
        Total system mass in solar masses.

    Returns
    -------
    float
        Semi-major axis in AU.
    """
    P = period_to_seconds(period_days)
    M = total_mass_solar * M_SUN
    a_m = ((G * M * P**2) / (4 * np.pi**2)) ** (1.0 / 3.0)
    return a_m / AU


def orbital_angular_frequency(period_days: float) -> float:
    """
    Compute mean orbital angular frequency Omega = 2*pi / P.

    Parameters
    ----------
    period_days : float
        Orbital period in days.

    Returns
    -------
    float
        Angular frequency in rad/s.
    """
    P = period_to_seconds(period_days)
    return 2.0 * np.pi / P


def projected_semi_major_axis(
    K1_km_s: float, period_days: float, eccentricity: float
) -> float:
    """
    Compute projected semi-major axis a1 * sin(i).

    a1 sin(i) = (K1 * P * sqrt(1 - e^2)) / (2 * pi)

    Parameters
    ----------
    K1_km_s : float
        RV semi-amplitude of primary in km/s.
    period_days : float
        Orbital period in days.
    eccentricity : float
        Orbital eccentricity.

    Returns
    -------
    float
        Projected semi-major axis in AU.
    """
    K1 = K1_km_s * KMS_TO_MS
    P = period_to_seconds(period_days)
    e = np.clip(eccentricity, 0.0, 0.9999)
    a1_sin_i = (K1 * P * np.sqrt(1.0 - e**2)) / (2.0 * np.pi)
    return a1_sin_i / AU


def log_period(period_days: float) -> float:
    """Log10-scaled period for ML features."""
    return np.log10(np.maximum(period_days, LOG_EPSILON))


def log_semi_amplitude(K_km_s: float) -> float:
    """Log10-scaled RV semi-amplitude."""
    return np.log10(np.maximum(np.abs(K_km_s), LOG_EPSILON))


def sin_cos_inclination(inclination_deg: float):
    """
    Encode inclination as (sin i, cos i) to avoid angular discontinuities.

    Parameters
    ----------
    inclination_deg : float
        Inclination in degrees.

    Returns
    -------
    tuple[float, float]
        (sin(i), cos(i))
    """
    i_rad = np.deg2rad(inclination_deg)
    return np.sin(i_rad), np.cos(i_rad)


def eccentricity_factor(eccentricity: float) -> float:
    """
    Compute (1 - e^2)^(3/2) — the eccentricity correction term in mass function.

    Parameters
    ----------
    eccentricity : float
        Orbital eccentricity.

    Returns
    -------
    float
        Eccentricity factor.
    """
    e = np.clip(eccentricity, 0.0, 0.9999)
    return (1.0 - e**2) ** 1.5


def orbital_energy_proxy(
    period_days: float, total_mass_solar: float
) -> float:
    """
    Compute a proxy for binding energy E_bind ~ -G M mu / (2a).

    Since mu = M1*M2/(M1+M2) and we often lack individual masses,
    we use the total mass and Kepler's third law to estimate a.

    Parameters
    ----------
    period_days : float
        Orbital period in days.
    total_mass_solar : float
        Total mass estimate (solar masses).

    Returns
    -------
    float
        Binding energy proxy in solar units (dimensionless normalized).
    """
    a_AU = semi_major_axis_from_kepler(period_days, total_mass_solar)
    a_m = a_AU * AU
    M = total_mass_solar * M_SUN
    # Reduced mass proxy: assume equal-mass binary → mu ~ M/4
    mu = M / 4.0
    E_bind = -G * M * mu / (2.0 * a_m)
    # Normalize to solar binding energy scale
    E_sun = G * M_SUN**2 / (2.0 * AU)
    return E_bind / E_sun