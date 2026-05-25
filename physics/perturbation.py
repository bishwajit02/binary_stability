"""
Perturbation and stability module.

Implements the theoretical framework from:
    "Mathematical Modelling of Binary Stability: From Gravitational Binding
     to Evolutionary Disruption"
    Nath, Dev, Karmakar — ICAP, SUST, Bangladesh

Equations implemented:
    - Modified Lagrangian with evolutionary perturbation potential
    - Master Stability Equation: dE_total/dt / E_bind
    - Accretion Asymmetry Index (alpha)
    - Magnetic Braking Coefficient (beta_B) — RJV / Skumanich model
    - Stability Index chi (chi < 1 → stable, chi >= 1 → disruption)
    - Perturbation Index (eta) — empirical instability proxy
"""

import numpy as np
from physics.constants import (
    G, M_SUN, AU, SEC_PER_DAY, KMS_TO_MS,
    KAPPA_DEFAULT, GAMMA_DEFAULT, B_CRIT_DEFAULT, LOG_EPSILON
)


# ---------------------------------------------------------------------------
# Perturbation Index (README-defined empirical proxy)
# ---------------------------------------------------------------------------

def perturbation_index(K1_km_s: float, eccentricity: float, period_days: float) -> float:
    """
    Compute orbital perturbation proxy eta = (K1 * e) / P.

    Higher values indicate stronger orbital perturbation, accretion asymmetry,
    or dynamical instability.

    Parameters
    ----------
    K1_km_s : float
        RV semi-amplitude in km/s.
    eccentricity : float
        Orbital eccentricity.
    period_days : float
        Orbital period in days.

    Returns
    -------
    float
        Perturbation index (km/s / day — kept in observation units).
    """
    if period_days <= 0 or K1_km_s < 0:
        return np.nan
    e = np.clip(eccentricity, 0.0, 0.9999)
    return (K1_km_s * e) / period_days


# ---------------------------------------------------------------------------
# Accretion Asymmetry Index (alpha) — PPT Slide 6
# ---------------------------------------------------------------------------

def accretion_asymmetry_index(
    J_orb_dot: float,
    J_orb: float,
    M_donor_dot: float,
    M_donor: float,
) -> float:
    """
    Compute the Accretion Asymmetry Index alpha.

    alpha = (J_orb_dot / J_orb) / (M_donor_dot / M_donor)

    Interpretation:
        alpha = 1  → stable angular momentum transfer
        alpha > 1  → angular momentum dispersed (orbital decay)
        alpha < 0  → non-conservative mass loss

    Parameters
    ----------
    J_orb_dot : float
        Rate of change of orbital angular momentum (arbitrary units).
    J_orb : float
        Orbital angular momentum (same units).
    M_donor_dot : float
        Mass-loss rate of donor (arbitrary units, positive = losing mass).
    M_donor : float
        Donor mass (same units).

    Returns
    -------
    float
        Accretion asymmetry index alpha.
    """
    if abs(J_orb) < LOG_EPSILON or abs(M_donor) < LOG_EPSILON:
        return np.nan
    if abs(M_donor_dot) < LOG_EPSILON:
        return np.nan
    return (J_orb_dot / J_orb) / (M_donor_dot / M_donor)


# ---------------------------------------------------------------------------
# Magnetic Braking Coefficient (beta_B) — PPT Slide 6
# ---------------------------------------------------------------------------

def magnetic_braking_coefficient(
    R_A: float,
    a: float,
    B_surf: float,
    B_crit: float = B_CRIT_DEFAULT,
) -> float:
    """
    Compute the Magnetic Braking Coefficient beta_B.

    beta_B = (R_A / a) * (B_surf / B_crit)^(2/3)

    Derived from Skumanich law and Rappaport-Joss-Verbunt (RJV) braking model.

    Parameters
    ----------
    R_A : float
        Alfvén radius (same units as a).
    a : float
        Orbital semi-major axis.
    B_surf : float
        Surface magnetic field strength (Gauss).
    B_crit : float
        Critical magnetic field (Gauss). Default from constants.

    Returns
    -------
    float
        Magnetic braking coefficient beta_B.
    """
    if a <= 0 or B_crit <= 0:
        return np.nan
    return (R_A / a) * (B_surf / B_crit) ** (2.0 / 3.0)


# ---------------------------------------------------------------------------
# Stability Index (chi) — PPT Slide 6
# ---------------------------------------------------------------------------

def stability_index(
    alpha: float,
    M_dot: float,
    beta_B: float,
    F_mag: float,
    G_val: float,
    M_total: float,
    mu: float,
    a: float,
    gamma: float = GAMMA_DEFAULT,
) -> float:
    """
    Compute the Stability Index chi.

    chi = (alpha * |M_dot| + beta_B * F_mag) / (gamma * G * M_total * mu / a)

    Stability criterion:
        chi < 1  → Self-Regulating Equilibrium (stable)
        chi >= 1 → Dynamical Disruption (unstable)

    Parameters
    ----------
    alpha : float
        Accretion asymmetry index.
    M_dot : float
        Mass transfer rate (kg/s or normalized).
    beta_B : float
        Magnetic braking coefficient.
    F_mag : float
        Magnetic force term (same units as M_dot in numerator scaling).
    G_val : float
        Gravitational constant (use physics.constants.G).
    M_total : float
        Total system mass (kg).
    mu : float
        Reduced mass (kg).
    a : float
        Orbital semi-major axis (m).
    gamma : float
        Coupling constant (default 1.0).

    Returns
    -------
    float
        Stability index chi.
    """
    numerator = alpha * abs(M_dot) + beta_B * F_mag
    denominator = gamma * G_val * M_total * mu / a
    if abs(denominator) < LOG_EPSILON:
        return np.nan
    return numerator / denominator


def is_stable(chi: float) -> bool:
    """Return True if system is in self-regulating equilibrium (chi < 1)."""
    if np.isnan(chi):
        return None
    return chi < 1.0


# ---------------------------------------------------------------------------
# Master Stability Equation — PPT Slide 5
# ---------------------------------------------------------------------------

def master_stability_rate(
    M_dot: float,
    M_total: float,
    alpha: float,
    kappa: float,
    beta_B: float,
    Omega: float,
) -> float:
    """
    Compute normalized energy dissipation rate from Master Stability Equation.

    dE_total/dt / E_bind = (M_dot / M) * (1 - alpha) - kappa * beta_B^2 * Omega^3

    Parameters
    ----------
    M_dot : float
        Mass-loss rate (kg/s, positive = losing mass).
    M_total : float
        Total system mass (kg).
    alpha : float
        Accretion asymmetry index.
    kappa : float
        Magnetic dissipation coupling constant.
    beta_B : float
        Magnetic braking coefficient.
    Omega : float
        Orbital angular frequency (rad/s).

    Returns
    -------
    float
        Normalized energy dissipation rate.
        Positive → system losing energy (evolving toward disruption).
        Negative → system stabilizing.
    """
    term_accretion = (M_dot / (M_total + LOG_EPSILON)) * (1.0 - alpha)
    term_magnetic = kappa * beta_B**2 * Omega**3
    return term_accretion - term_magnetic


# ---------------------------------------------------------------------------
# Empirical stability proxy from Gaia observables (no FITS required)
# ---------------------------------------------------------------------------

def gaia_stability_proxy(
    period_days: float,
    eccentricity: float,
    K1_km_s: float,
    mass_function_solar: float,
) -> dict:
    """
    Compute all empirical stability-related features from Gaia NSS observables.

    This provides ML-ready stability features without requiring FITS data.
    For full chi computation, use the FITS pipeline.

    Parameters
    ----------
    period_days : float
    eccentricity : float
    K1_km_s : float
    mass_function_solar : float

    Returns
    -------
    dict
        Dictionary of stability-relevant engineered features.
    """
    from physics.orbital_mechanics import orbital_angular_frequency, log_period

    eta = perturbation_index(K1_km_s, eccentricity, period_days)
    Omega = orbital_angular_frequency(period_days)
    e = np.clip(eccentricity, 0.0, 0.9999)

    # Circularization timescale proxy: tau_circ ~ P / e (shorter = more evolved)
    tau_circ_proxy = period_days / (e + LOG_EPSILON)

    # Tidal coupling proxy: higher K1/P → stronger tidal interaction
    tidal_coupling = K1_km_s / (period_days + LOG_EPSILON)

    # Angular momentum proxy: L ~ K1 * P * sqrt(1 - e^2)
    ang_mom_proxy = K1_km_s * period_days * np.sqrt(1.0 - e**2)

    return {
        "perturbation_index": eta,
        "orbital_angular_frequency": Omega,
        "circularization_timescale_proxy": tau_circ_proxy,
        "tidal_coupling_proxy": tidal_coupling,
        "angular_momentum_proxy": ang_mom_proxy,
        "log_mass_function": np.log10(np.maximum(mass_function_solar, LOG_EPSILON))
        if not np.isnan(mass_function_solar)
        else np.nan,
    }