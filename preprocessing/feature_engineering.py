"""
Feature engineering module.

Applies type-specific physics-aware feature transformations to each binary class.

Per-type feature sets:

    SB1:
        - mass_function, log_mass_function
        - projected_semi_major_axis
        - perturbation_index, stability_proxies
        - sin/cos inclination encoding

    AstroSpectroSB1:
        - All SB1 features
        - orbital_norm (Thiele-Innes)
        - log_orbital_norm
        - astrometric_jitter
        - extended orbital norm (C, H)
        - Campbell element reconstruction

    EclipsingBinary:
        - eclipse phase, period features
        - eclipse_asymmetry (if light curve available)
        - contact indicator from fill factors

    Orbital:
        - orbital_norm
        - Campbell elements
        - astrometric_jitter
        - orbital_asymmetry

    OrbitalAlternative:
        - orbital_norm (fallback orbital descriptors)
        - orbital_asymmetry
"""

import numpy as np
import pandas as pd
import logging
from physics.mass_function import mass_function, log_mass_function, compact_object_flag
from physics.perturbation import perturbation_index, gaia_stability_proxy
from physics.astrometry import (
    orbital_norm, log_orbital_norm, thiele_innes_to_campbell,
    astrometric_jitter, extended_orbital_norm_astrospectro,
    orbital_asymmetry, angular_momentum_direction_proxy,
)
from physics.orbital_mechanics import (
    projected_semi_major_axis, log_period, log_semi_amplitude,
    sin_cos_inclination, orbital_angular_frequency,
)
from physics.eclipsing_geometry import eclipsing_geometry_features
from physics.constants import LOG_EPSILON
from utils.logging_utils import get_logger

logger = get_logger(__name__)


def _safe(func, *args, fallback=np.nan):
    """Call func(*args), return fallback on any exception."""
    try:
        result = func(*args)
        return result if result is not None else fallback
    except Exception:
        return fallback


# ---------------------------------------------------------------------------
# SB1 Feature Engineering
# ---------------------------------------------------------------------------

def engineer_sb1_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer physics-aware features for SB1 systems.

    Requires: period, eccentricity, semi_amplitude_primary
    Optional: inclination
    """
    logger.info(f"Engineering SB1 features: {len(df):,} rows")
    df = df.copy()

    period = df.get("period", pd.Series(np.nan, index=df.index))
    ecc = df.get("eccentricity", pd.Series(0.0, index=df.index)).fillna(0.0)
    K1 = df.get("semi_amplitude_primary", pd.Series(np.nan, index=df.index))
    incl = df.get("inclination", pd.Series(np.nan, index=df.index))

    df["mass_function"] = [
        _safe(mass_function, p, k, e)
        for p, k, e in zip(period, K1, ecc)
    ]
    df["log_mass_function"] = [
        _safe(log_mass_function, p, k, e)
        for p, k, e in zip(period, K1, ecc)
    ]
    df["compact_object_flag"] = [
        _safe(compact_object_flag, fM, fallback=0)
        for fM in df["mass_function"]
    ]
    df["projected_a1_sini_AU"] = [
        _safe(projected_semi_major_axis, k, p, e)
        for k, p, e in zip(K1, period, ecc)
    ]
    df["perturbation_index"] = [
        _safe(perturbation_index, k, e, p)
        for k, e, p in zip(K1, ecc, period)
    ]
    df["log_period"] = [_safe(log_period, p) for p in period]
    df["log_K1"] = [_safe(log_semi_amplitude, k) for k in K1]
    df["orbital_angular_frequency"] = [
        _safe(orbital_angular_frequency, p) for p in period
    ]

    # Angular encoding for inclination
    sin_i_vals, cos_i_vals = [], []
    for i in incl:
        if np.isnan(i):
            sin_i_vals.append(np.nan)
            cos_i_vals.append(np.nan)
        else:
            s, c = sin_cos_inclination(i)
            sin_i_vals.append(s)
            cos_i_vals.append(c)

    df["sin_inclination"] = sin_i_vals
    df["cos_inclination"] = cos_i_vals

    logger.info(f"SB1 features engineered. Compact object candidates: "
                f"{df['compact_object_flag'].sum()}")
    return df


# ---------------------------------------------------------------------------
# AstroSpectroSB1 Feature Engineering
# ---------------------------------------------------------------------------

def engineer_astrospectrosb1_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer hybrid astrometric+spectroscopic features for AstroSpectroSB1 systems.

    Builds on SB1 features and adds Thiele-Innes astrometric features.
    """
    logger.info(f"Engineering AstroSpectroSB1 features: {len(df):,} rows")
    df = engineer_sb1_features(df)

    A = df.get("a_thiele_innes", pd.Series(np.nan, index=df.index))
    B = df.get("b_thiele_innes", pd.Series(np.nan, index=df.index))
    F = df.get("f_thiele_innes", pd.Series(np.nan, index=df.index))
    G = df.get("g_thiele_innes", pd.Series(np.nan, index=df.index))
    C = df.get("c_thiele_innes", pd.Series(0.0, index=df.index)).fillna(0.0)
    H = df.get("h_thiele_innes", pd.Series(0.0, index=df.index)).fillna(0.0)
    A_err = df.get("a_thiele_innes_error", pd.Series(np.nan, index=df.index))
    B_err = df.get("b_thiele_innes_error", pd.Series(np.nan, index=df.index))
    F_err = df.get("f_thiele_innes_error", pd.Series(np.nan, index=df.index))
    G_err = df.get("g_thiele_innes_error", pd.Series(np.nan, index=df.index))

    df["orbital_norm"] = [
        _safe(orbital_norm, a, b, f, g)
        for a, b, f, g in zip(A, B, F, G)
    ]
    df["log_orbital_norm"] = [
        _safe(log_orbital_norm, a, b, f, g)
        for a, b, f, g in zip(A, B, F, G)
    ]
    df["extended_orbital_norm"] = [
        _safe(extended_orbital_norm_astrospectro, a, b, f, g, c, h)
        for a, b, f, g, c, h in zip(A, B, F, G, C, H)
    ]
    df["astrometric_jitter"] = [
        _safe(astrometric_jitter, a, b, f, g, ae, be, fe, ge)
        for a, b, f, g, ae, be, fe, ge in zip(A, B, F, G, A_err, B_err, F_err, G_err)
    ]
    df["orbital_asymmetry"] = [
        _safe(orbital_asymmetry, a, b, f, g)
        for a, b, f, g in zip(A, B, F, G)
    ]

    # Campbell element reconstruction
    campbell_rows = [
        _safe(thiele_innes_to_campbell, a, b, f, g, fallback={})
        for a, b, f, g in zip(A, B, F, G)
    ]
    df["campbell_a_mas"] = [r.get("a_mas", np.nan) if isinstance(r, dict) else np.nan for r in campbell_rows]
    df["campbell_i_deg"] = [r.get("i_deg", np.nan) if isinstance(r, dict) else np.nan for r in campbell_rows]
    df["campbell_omega_deg"] = [r.get("omega_deg", np.nan) if isinstance(r, dict) else np.nan for r in campbell_rows]

    return df


# ---------------------------------------------------------------------------
# EclipsingBinary Feature Engineering
# ---------------------------------------------------------------------------

def engineer_eclipsing_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer geometry features for EclipsingBinary systems.
    """
    logger.info(f"Engineering EclipsingBinary features: {len(df):,} rows")
    df = df.copy()

    geo_rows = [eclipsing_geometry_features(row) for row in df.to_dict("records")]
    geo_df = pd.DataFrame(geo_rows, index=df.index)

    for col in geo_df.columns:
        df[col] = geo_df[col]

    return df


# ---------------------------------------------------------------------------
# Orbital Feature Engineering
# ---------------------------------------------------------------------------

def engineer_orbital_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer astrometric features for pure Orbital systems.
    """
    logger.info(f"Engineering Orbital features: {len(df):,} rows")
    df = df.copy()

    A = df.get("a_thiele_innes", pd.Series(np.nan, index=df.index))
    B = df.get("b_thiele_innes", pd.Series(np.nan, index=df.index))
    F = df.get("f_thiele_innes", pd.Series(np.nan, index=df.index))
    G = df.get("g_thiele_innes", pd.Series(np.nan, index=df.index))
    A_err = df.get("a_thiele_innes_error", pd.Series(np.nan, index=df.index))
    B_err = df.get("b_thiele_innes_error", pd.Series(np.nan, index=df.index))
    F_err = df.get("f_thiele_innes_error", pd.Series(np.nan, index=df.index))
    G_err = df.get("g_thiele_innes_error", pd.Series(np.nan, index=df.index))
    period = df.get("period", pd.Series(np.nan, index=df.index))
    ecc = df.get("eccentricity", pd.Series(np.nan, index=df.index))

    df["orbital_norm"] = [_safe(orbital_norm, a, b, f, g) for a, b, f, g in zip(A, B, F, G)]
    df["log_orbital_norm"] = [_safe(log_orbital_norm, a, b, f, g) for a, b, f, g in zip(A, B, F, G)]
    df["astrometric_jitter"] = [
        _safe(astrometric_jitter, a, b, f, g, ae, be, fe, ge)
        for a, b, f, g, ae, be, fe, ge in zip(A, B, F, G, A_err, B_err, F_err, G_err)
    ]
    df["orbital_asymmetry"] = [_safe(orbital_asymmetry, a, b, f, g) for a, b, f, g in zip(A, B, F, G)]
    df["log_period"] = [_safe(log_period, p) for p in period]

    campbell_rows = [
        _safe(thiele_innes_to_campbell, a, b, f, g, fallback={})
        for a, b, f, g in zip(A, B, F, G)
    ]
    df["campbell_a_mas"] = [r.get("a_mas", np.nan) if isinstance(r, dict) else np.nan for r in campbell_rows]
    df["campbell_i_deg"] = [r.get("i_deg", np.nan) if isinstance(r, dict) else np.nan for r in campbell_rows]

    return df


# ---------------------------------------------------------------------------
# OrbitalAlternative Feature Engineering
# ---------------------------------------------------------------------------

def engineer_orbital_alternative_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer fallback orbital descriptors for OrbitalAlternative systems.
    Mirrors Orbital engineering but flags uncertainty.
    """
    logger.info(f"Engineering OrbitalAlternative features: {len(df):,} rows")
    df = engineer_orbital_features(df)
    df["is_fallback_solution"] = 1  # Mark all as uncertain solutions
    return df


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

ENGINEERING_DISPATCH = {
    "SB1": engineer_sb1_features,
    "AstroSpectroSB1": engineer_astrospectrosb1_features,
    "EclipsingBinary": engineer_eclipsing_features,
    "Orbital": engineer_orbital_features,
    "OrbitalAlternative": engineer_orbital_alternative_features,
}


def engineer_features_for_type(df: pd.DataFrame, solution_type: str) -> pd.DataFrame:
    """
    Route a DataFrame to the correct type-specific feature engineering function.

    Parameters
    ----------
    df : pd.DataFrame
    solution_type : str

    Returns
    -------
    pd.DataFrame with engineered features added.
    """
    if solution_type not in ENGINEERING_DISPATCH:
        raise ValueError(f"Unknown solution type: {solution_type}")
    return ENGINEERING_DISPATCH[solution_type](df)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Run feature engineering on separated binary types.")
    parser.add_argument("--separated-dir", default="data/separated/")
    parser.add_argument("--output-dir", default="data/engineered/")
    args = parser.parse_args()

    type_files = {
        "SB1": "sb1.csv",
        "AstroSpectroSB1": "astrospectrosb1.csv",
        "EclipsingBinary": "eclipsing_binary.csv",
        "Orbital": "orbital.csv",
        "OrbitalAlternative": "orbital_alternative.csv",
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for sol_type, fname in type_files.items():
        in_path = Path(args.separated_dir) / fname
        if not in_path.exists():
            logger.warning(f"{fname} not found, skipping.")
            continue
        df = pd.read_csv(in_path, low_memory=False)
        df_eng = engineer_features_for_type(df, sol_type)
        out_path = out_dir / f"{fname.replace('.csv', '_features.csv')}"
        df_eng.to_csv(out_path, index=False)
        logger.info(f"Saved {sol_type} features to {out_path}")