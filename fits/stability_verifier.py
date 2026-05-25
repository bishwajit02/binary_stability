"""
Stability verifier for binary systems using PPT equations.

Implements the full theoretical framework from:
    "Mathematical Modelling of Binary Stability: From Gravitational Binding
     to Evolutionary Disruption" — Nath, Dev, Karmakar

Given FITS-derived time-series and Gaia catalog values, this module:

1. Estimates evolutionary parameters (alpha, beta_B) from observational proxies
2. Computes the Stability Index chi from the paper's Slide 6 equation
3. Classifies systems into stability regimes (Stable / Transition / Disrupted)
4. Generates time-evolution sequences of normalized system energy (Slide 8 model)

These outputs serve three roles:
    A. Verify the theoretical equations against real Gaia data
    B. Produce physics-informed labels for supervised ML training
    C. Generate stability time-series for the temporal encoder branch
"""

import numpy as np
from typing import Optional, Dict, Tuple
from physics.constants import (
    G, M_SUN, AU, SEC_PER_DAY, KMS_TO_MS,
    KAPPA_DEFAULT, GAMMA_DEFAULT, B_CRIT_DEFAULT, LOG_EPSILON
)
from physics.perturbation import (
    master_stability_rate,
    accretion_asymmetry_index,
    magnetic_braking_coefficient,
    stability_index,
    is_stable,
    gaia_stability_proxy,
)
import logging
from physics.orbital_mechanics import orbital_angular_frequency, semi_major_axis_from_kepler
from utils.logging_utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Stability regime labels (for ML classification target)
# ---------------------------------------------------------------------------

STABILITY_LABEL_STABLE = 0           # chi << 1
STABILITY_LABEL_TRANSITION = 1       # chi ≈ 1 (±0.2 buffer)
STABILITY_LABEL_DISRUPTED = 2        # chi > 1


def classify_stability_regime(chi: float, transition_width: float = 0.2) -> int:
    """
    Map stability index chi to discrete regime label.

    chi < 1 - transition_width         → STABLE (0)
    1 - width ≤ chi ≤ 1 + width        → TRANSITION (1)
    chi > 1 + transition_width          → DISRUPTED (2)

    Parameters
    ----------
    chi : float
        Stability index.
    transition_width : float
        Width of transition zone around chi = 1.

    Returns
    -------
    int
        Stability regime label.
    """
    if np.isnan(chi):
        return -1
    if chi < 1.0 - transition_width:
        return STABILITY_LABEL_STABLE
    elif chi <= 1.0 + transition_width:
        return STABILITY_LABEL_TRANSITION
    else:
        return STABILITY_LABEL_DISRUPTED


# ---------------------------------------------------------------------------
# Observational proxies for alpha and beta_B
# ---------------------------------------------------------------------------

def estimate_alpha_from_gaia(
    period_days: float,
    eccentricity: float,
    K1_km_s: float,
    mass_function_solar: float,
) -> float:
    """
    Estimate accretion asymmetry index alpha from Gaia observables.

    Uses the perturbation index eta as a proxy for J_orb_dot/J_orb
    and mass function as a proxy for M_dot/M coupling.

    This is an observational approximation — not a direct measurement.

    Parameters
    ----------
    period_days, eccentricity, K1_km_s, mass_function_solar : float

    Returns
    -------
    float
        Estimated alpha.
    """
    e = np.clip(eccentricity, 0.0, 0.9999)
    if period_days <= 0 or K1_km_s <= 0:
        return np.nan

    # Proxy for J_orb_dot / J_orb: scaled eccentricity-period coupling
    # Higher e → more angular momentum exchange per orbit
    j_ratio_proxy = e * K1_km_s / (period_days + LOG_EPSILON)

    # Proxy for M_dot / M: mass function encodes companion mass lower bound
    if np.isnan(mass_function_solar) or mass_function_solar <= 0:
        return np.nan

    m_ratio_proxy = np.log10(mass_function_solar + LOG_EPSILON) + 2.0  # shift to positive

    if abs(m_ratio_proxy) < LOG_EPSILON:
        return np.nan

    alpha = j_ratio_proxy / m_ratio_proxy
    return float(np.clip(alpha, -2.0, 5.0))  # Physical range clamp


def estimate_beta_B_from_period(
    period_days: float,
    eccentricity: float,
    B_surf_gauss: float = 100.0,
    B_crit: float = B_CRIT_DEFAULT,
    R_A_fraction: float = 0.1,
) -> float:
    """
    Estimate magnetic braking coefficient beta_B.

    Uses orbital period to estimate Alfvén radius proxy via
    R_A / a ~ constant for typical main-sequence donors.

    Parameters
    ----------
    period_days : float
    eccentricity : float
    B_surf_gauss : float
        Assumed surface field (Gauss). Default 100 G (typical late-type star).
    B_crit : float
    R_A_fraction : float
        R_A / a ratio proxy (default 0.1).

    Returns
    -------
    float
        Estimated beta_B.
    """
    if period_days <= 0:
        return np.nan

    # In RJV model, beta_B scales with period (longer period = weaker braking relative to orbit)
    beta_B = R_A_fraction * (B_surf_gauss / B_crit) ** (2.0 / 3.0)
    # Period correction: tidal synchronization weakens for wide orbits
    beta_B *= np.exp(-period_days / 365.0)
    return float(max(beta_B, 0.0))


# ---------------------------------------------------------------------------
# Full stability computation from Gaia observables
# ---------------------------------------------------------------------------

def compute_gaia_stability_index(
    period_days: float,
    eccentricity: float,
    K1_km_s: float,
    mass_function_solar: float,
    total_mass_solar: float = 2.0,
    B_surf_gauss: float = 100.0,
    kappa: float = KAPPA_DEFAULT,
    gamma: float = GAMMA_DEFAULT,
) -> Dict:
    """
    Compute stability index chi from Gaia NSS observables.

    Implements the PPT Slide 6 equation:
        chi = (alpha * |M_dot| + beta_B * F_mag) / (gamma * G * M_total * mu / a)

    With M_dot and F_mag estimated from observational proxies.

    Parameters
    ----------
    period_days, eccentricity, K1_km_s : float
        Gaia NSS orbital observables.
    mass_function_solar : float
        Computed mass function f(M) in solar masses.
    total_mass_solar : float
        Total system mass estimate (solar masses, default 2.0).
    B_surf_gauss : float
        Assumed surface magnetic field.
    kappa, gamma : float
        Coupling constants from PPT framework.

    Returns
    -------
    dict with keys:
        chi, alpha, beta_B, Omega, stability_label, stability_regime, proxies
    """
    if period_days <= 0:
        return {"chi": np.nan, "stability_label": -1, "stability_regime": "unknown"}

    Omega = orbital_angular_frequency(period_days)
    a_AU = semi_major_axis_from_kepler(period_days, total_mass_solar)
    a_m = a_AU * AU

    M_total_kg = total_mass_solar * M_SUN
    mu_kg = M_total_kg / 4.0  # Reduced mass proxy

    alpha = estimate_alpha_from_gaia(period_days, eccentricity, K1_km_s, mass_function_solar)
    beta_B = estimate_beta_B_from_period(period_days, eccentricity, B_surf_gauss)

    if np.isnan(alpha) or np.isnan(beta_B):
        return {"chi": np.nan, "stability_label": -1, "stability_regime": "unknown",
                "alpha": alpha, "beta_B": beta_B}

    # M_dot proxy: from mass function and orbital frequency
    M_dot_proxy = abs(mass_function_solar) * M_SUN * Omega if not np.isnan(mass_function_solar) else M_SUN * Omega * 0.01

    # F_mag proxy: magnetic braking force ~ beta_B * Omega^2 * mu * a
    F_mag_proxy = beta_B * Omega**2 * mu_kg * a_m

    # Stability index
    numerator = alpha * M_dot_proxy + beta_B * F_mag_proxy
    denominator = gamma * G * M_total_kg * mu_kg / (a_m + LOG_EPSILON)
    chi = numerator / (denominator + LOG_EPSILON)

    # Master stability rate (energy dissipation)
    E_dot_norm = master_stability_rate(M_dot_proxy, M_total_kg, alpha, kappa, beta_B, Omega)

    label = classify_stability_regime(chi)
    regime_map = {0: "stable", 1: "transition", 2: "disrupted", -1: "unknown"}

    return {
        "chi": float(chi),
        "alpha": float(alpha),
        "beta_B": float(beta_B),
        "Omega": float(Omega),
        "a_AU": float(a_AU),
        "E_dot_normalized": float(E_dot_norm),
        "stability_label": label,
        "stability_regime": regime_map[label],
        "proxies": {
            "M_dot_proxy": float(M_dot_proxy),
            "F_mag_proxy": float(F_mag_proxy),
        },
    }


# ---------------------------------------------------------------------------
# Stability time-evolution simulation (for temporal encoder ground truth)
# ---------------------------------------------------------------------------

def simulate_stability_evolution(
    chi_0: float,
    alpha: float,
    beta_B: float,
    Omega: float,
    n_periods: int = 60,
    kappa: float = KAPPA_DEFAULT,
    M_dot_fraction: float = 1e-9,
    M_total_solar: float = 2.0,
) -> np.ndarray:
    """
    Simulate time evolution of normalized system energy.

    Reproduces the PPT Slide 8 plot:
        dE/dt / E_bind integrated over orbital periods.

    Three regimes (matching PPT color coding):
        chi << 1  → Stable (oscillates near -1.0)
        chi ≈ 1   → Quasi-Stable (growing amplitude oscillations)
        chi > 1   → Disruption (energy crosses 0, system unbound)

    Parameters
    ----------
    chi_0 : float
        Initial stability index.
    alpha, beta_B, Omega : float
        System parameters.
    n_periods : int
        Number of orbital periods to simulate.
    kappa : float
    M_dot_fraction : float
        Fractional mass loss rate per orbit.
    M_total_solar : float

    Returns
    -------
    np.ndarray
        Shape (n_periods, 2) — columns: [time_normalized, E_total_normalized]
    """
    M_total = M_total_solar * M_SUN
    M_dot = M_dot_fraction * M_total * Omega  # Scale to angular frequency

    E = -1.0  # Start at bound state (E_bind = -1 normalized)
    times = np.linspace(0, n_periods, n_periods * 10)
    dt = times[1] - times[0]

    energies = []
    t_out = []

    for t in times:
        dE_rate = master_stability_rate(M_dot, M_total, alpha, kappa, beta_B, Omega)
        # Oscillatory component from orbital motion
        orbital_oscillation = 0.05 * chi_0 * np.sin(2 * np.pi * t)
        E += (dE_rate * dt + orbital_oscillation * dt)
        # Clip to prevent numerical explosion
        E = np.clip(E, -2.0, 2.0)
        energies.append(E)
        t_out.append(t)

    result = np.stack([np.array(t_out), np.array(energies)], axis=1).astype(np.float32)
    return result


def build_stability_sequence(
    chi_0: float,
    alpha: float,
    beta_B: float,
    Omega: float,
    n_points: int = 128,
    n_periods: int = 60,
) -> np.ndarray:
    """
    Build stability evolution sequence for temporal encoder.

    Resamples the simulated trajectory to n_points.

    Returns
    -------
    np.ndarray
        Shape (n_points, 3) — [time, E_norm, chi_proxy]
    """
    traj = simulate_stability_evolution(chi_0, alpha, beta_B, Omega, n_periods)

    t_orig = traj[:, 0]
    E_orig = traj[:, 1]

    t_u = np.linspace(t_orig[0], t_orig[-1], n_points)
    E_u = np.interp(t_u, t_orig, E_orig)

    # chi proxy per timestep: normalized deviation from -1
    chi_proxy = (E_u + 1.0) * chi_0

    sequence = np.stack([
        t_u / (n_periods + LOG_EPSILON),  # normalize time to [0,1]
        E_u,
        chi_proxy,
    ], axis=1).astype(np.float32)

    return sequence