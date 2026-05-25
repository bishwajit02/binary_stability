"""
Unified dataset builder.

Merges engineered features from all binary types into a common
physics-aware feature space for ML training.

The unified feature space preserves:
    - Type-specific features via NaN for non-applicable columns
    - Missingness masks to signal absent observational modalities
    - Solution type encoding for modality-aware learning
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

import logging

from preprocessing.normalize import AstroNormalizer
from physics.constants import SOLUTION_TYPE_ENCODING, LOG_EPSILON

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Unified feature columns (README final feature vector)
# ---------------------------------------------------------------------------

UNIVERSAL_FEATURES = [
    "source_id",
    "nss_solution_type",
    "solution_type_code",
    # Orbital
    "period",
    "log_period",
    "eccentricity",
    "orbital_angular_frequency",
    # Astrometric
    "parallax",
    "pmra",
    "pmdec",
    # Kinematic
    "center_of_mass_velocity",
    # Quality
    "significance",
]

SB1_FEATURES = [
    "semi_amplitude_primary",
    "log_K1",
    "mass_function",
    "log_mass_function",
    "projected_a1_sini_AU",
    "perturbation_index",
    "tidal_coupling_proxy",
    "angular_momentum_proxy",
    "sin_inclination",
    "cos_inclination",
    "compact_object_flag",
    "semi_amplitude_primary_missing",
]

ASTROSPECTRO_FEATURES = SB1_FEATURES + [
    "orbital_norm",
    "log_orbital_norm",
    "extended_orbital_norm",
    "astrometric_jitter",
    "orbital_asymmetry",
    "campbell_a_mas",
    "campbell_i_deg",
    "campbell_omega_deg",
]

ECLIPSING_FEATURES = [
    "phase_primary",
]

ORBITAL_FEATURES = [
    "a_thiele_innes",
    "b_thiele_innes",
    "f_thiele_innes",
    "g_thiele_innes",
    "orbital_norm",
    "log_orbital_norm",
    "astrometric_jitter",
    "orbital_asymmetry",
    "campbell_a_mas",
    "campbell_i_deg",
]

ALL_FEATURE_COLS = list(dict.fromkeys(
    UNIVERSAL_FEATURES
    + SB1_FEATURES
    + ASTROSPECTRO_FEATURES
    + ECLIPSING_FEATURES
    + ORBITAL_FEATURES
    + ["is_fallback_solution"]
))


def load_engineered_type(engineered_dir: Path, file_stem: str) -> Optional[pd.DataFrame]:
    """Load a single engineered type CSV."""
    path = engineered_dir / f"{file_stem}_features.csv"
    if not path.exists():
        path = engineered_dir / f"{file_stem}.csv"
    if not path.exists():
        logger.warning(f"Engineered file not found: {path}")
        return None
    df = pd.read_csv(path, low_memory=False)
    logger.info(f"  Loaded {file_stem}: {len(df):,} rows")
    return df


def align_to_unified_schema(df: pd.DataFrame) -> pd.DataFrame:
    """
    Align a per-type DataFrame to the unified feature schema.

    Missing columns are filled with NaN (observational incompleteness preserved).

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame with unified column set.
    """
    for col in ALL_FEATURE_COLS:
        if col not in df.columns:
            df[col] = np.nan
    return df[ALL_FEATURE_COLS]


def build_unified_dataset(
    engineered_dir: str,
    output_path: str,
    normalize: bool = True,
    normalizer_save_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Merge all type-specific engineered datasets into one unified dataset.

    Parameters
    ----------
    engineered_dir : str
        Directory containing engineered CSV files.
    output_path : str
        Path to save unified dataset CSV.
    normalize : bool
        If True, run AstroNormalizer on the unified dataset.
    normalizer_save_path : str, optional
        Path to save fitted normalizer state.

    Returns
    -------
    pd.DataFrame
        Unified feature dataset.
    """
    engineered_dir = Path(engineered_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    type_stems = {
        "SB1": "sb1",
        "AstroSpectroSB1": "astrospectrosb1",
        "EclipsingBinary": "eclipsing_binary",
        "Orbital": "orbital",
        "OrbitalAlternative": "orbital_alternative",
    }

    parts = []
    for sol_type, stem in type_stems.items():
        df = load_engineered_type(engineered_dir, stem)
        if df is None:
            continue
        if "nss_solution_type" not in df.columns:
            df["nss_solution_type"] = sol_type
        df["solution_type_code"] = SOLUTION_TYPE_ENCODING.get(sol_type, -1)
        df_aligned = align_to_unified_schema(df)
        parts.append(df_aligned)
        logger.info(f"  Aligned {sol_type}: {len(df_aligned):,} rows, "
                    f"{len(df_aligned.columns)} columns")

    if not parts:
        raise RuntimeError("No engineered type datasets found.")

    unified = pd.concat(parts, ignore_index=True)
    logger.info(f"Unified dataset: {len(unified):,} rows, {len(unified.columns)} columns")

    if normalize:
        normalizer = AstroNormalizer()
        unified = normalizer.fit_transform(unified)
        if normalizer_save_path:
            normalizer.save(normalizer_save_path)

    unified.to_csv(output_path, index=False)
    logger.info(f"Unified dataset saved to {output_path}")

    # Summary statistics
    logger.info("\nType distribution in unified dataset:")
    if "nss_solution_type" in unified.columns:
        counts = unified["nss_solution_type"].value_counts()
        for t, n in counts.items():
            logger.info(f"  {t:<22}: {n:>10,}")

    return unified


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build unified binary feature dataset.")
    parser.add_argument("--engineered-dir", default="data/engineered/")
    parser.add_argument("--output", default="data/engineered/unified_dataset.csv")
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--save-normalizer", default="outputs/normalizer.pkl")
    args = parser.parse_args()

    build_unified_dataset(
        args.engineered_dir,
        args.output,
        normalize=not args.no_normalize,
        normalizer_save_path=args.save_normalizer,
    )