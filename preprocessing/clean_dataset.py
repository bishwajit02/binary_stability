"""
Dataset cleaning module.

Applies physics-constrained cleaning to each binary type separately.

Strategy:
    1. Physical constraint filtering (eccentricity, period, inclination bounds)
    2. Significance-based quality filtering
    3. Duplicate removal by source_id
    4. Missingness mask creation (NOT blind imputation)
    5. Per-type cleaning rules

Key principle from README:
    Missing values are NOT blindly imputed.
    Missingness masks preserve observational incompleteness.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
import logging

from physics.constants import (
    ECCENTRICITY_MIN, ECCENTRICITY_MAX,
    INCLINATION_MIN, INCLINATION_MAX,
    PERIOD_MIN_DAYS, MIN_SIGNIFICANCE,
)
from utils.logging_utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Columns that require missingness masks
# ---------------------------------------------------------------------------

MASK_COLUMNS = {
    "SB1": ["semi_amplitude_primary", "center_of_mass_velocity", "inclination"],
    "AstroSpectroSB1": ["semi_amplitude_primary", "c_thiele_innes", "h_thiele_innes"],
    "EclipsingBinary": ["eccentricity"],
    "Orbital": ["a_thiele_innes", "b_thiele_innes", "f_thiele_innes", "g_thiele_innes"],
    "OrbitalAlternative": ["a_thiele_innes", "b_thiele_innes", "f_thiele_innes", "g_thiele_innes"],
}


def create_missingness_masks(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Add binary missingness indicator columns for specified fields.

    Column naming: {col}_missing = 1 if value is NaN, 0 otherwise.

    Parameters
    ----------
    df : pd.DataFrame
    columns : list of str

    Returns
    -------
    pd.DataFrame with added mask columns.
    """
    for col in columns:
        if col in df.columns:
            mask_col = f"{col}_missing"
            df[mask_col] = df[col].isna().astype(int)
            logger.debug(f"  Mask '{mask_col}': {df[mask_col].sum()} missing values")
    return df


def apply_physical_constraints(df: pd.DataFrame, solution_type: str) -> pd.DataFrame:
    """
    Remove rows violating physical orbital constraints.

    Parameters
    ----------
    df : pd.DataFrame
    solution_type : str
        One of SB1, AstroSpectroSB1, EclipsingBinary, Orbital, OrbitalAlternative.

    Returns
    -------
    pd.DataFrame with unphysical rows removed.
    """
    n_before = len(df)

    # Period must be positive
    if "period" in df.columns:
        df = df[df["period"].isna() | (df["period"] > PERIOD_MIN_DAYS)]

    # Eccentricity bounds — EclipsingBinary often has e=0 locked
    if "eccentricity" in df.columns:
        if solution_type != "EclipsingBinary":
            df = df[
                df["eccentricity"].isna()
                | ((df["eccentricity"] >= ECCENTRICITY_MIN) & (df["eccentricity"] < ECCENTRICITY_MAX))
            ]

    # Inclination bounds (if present)
    if "inclination" in df.columns:
        df = df[
            df["inclination"].isna()
            | ((df["inclination"] >= INCLINATION_MIN) & (df["inclination"] <= INCLINATION_MAX))
        ]

    # Semi-amplitude must be positive if present
    if "semi_amplitude_primary" in df.columns:
        df = df[
            df["semi_amplitude_primary"].isna()
            | (df["semi_amplitude_primary"] > 0)
        ]

    n_removed = n_before - len(df)
    logger.info(f"  Physical constraint filter removed {n_removed:,} rows "
                f"({100.0 * n_removed / max(n_before, 1):.2f}%)")
    return df


def apply_significance_filter(
    df: pd.DataFrame,
    significance_col: str = "significance",
    min_significance: float = MIN_SIGNIFICANCE,
) -> pd.DataFrame:
    """
    Remove low-significance orbital solutions.

    Low-significance solutions are unreliable for ML training.

    Parameters
    ----------
    df : pd.DataFrame
    significance_col : str
        Column name for significance (default: 'significance').
    min_significance : float
        Minimum acceptable significance (default: 5.0).

    Returns
    -------
    pd.DataFrame filtered by significance.
    """
    if significance_col not in df.columns:
        logger.warning(f"Column '{significance_col}' not found, skipping significance filter.")
        return df

    n_before = len(df)
    df = df[df[significance_col].isna() | (df[significance_col] >= min_significance)]
    n_removed = n_before - len(df)
    logger.info(f"  Significance filter (>={min_significance}) removed {n_removed:,} rows")
    return df


def remove_duplicates(df: pd.DataFrame, id_col: str = "source_id") -> pd.DataFrame:
    """
    Remove duplicate entries by source_id.

    Keeps first occurrence (typically highest-significance solution).

    Parameters
    ----------
    df : pd.DataFrame
    id_col : str
        Column containing unique system identifier.

    Returns
    -------
    pd.DataFrame with duplicates removed.
    """
    if id_col not in df.columns:
        logger.warning(f"Column '{id_col}' not found, skipping duplicate removal.")
        return df

    n_before = len(df)
    df = df.drop_duplicates(subset=[id_col], keep="first")
    n_removed = n_before - len(df)
    logger.info(f"  Duplicate removal ({id_col}) removed {n_removed:,} rows")
    return df


def clean_dataset(
    df: pd.DataFrame,
    solution_type: str,
    min_significance: float = MIN_SIGNIFICANCE,
    remove_dups: bool = True,
) -> pd.DataFrame:
    """
    Full cleaning pipeline for a single binary type.

    Pipeline:
        1. Remove duplicates
        2. Apply physical constraints
        3. Significance filter
        4. Create missingness masks

    Parameters
    ----------
    df : pd.DataFrame
    solution_type : str
    min_significance : float
    remove_dups : bool

    Returns
    -------
    pd.DataFrame, cleaned.
    """
    logger.info(f"Cleaning {solution_type}: {len(df):,} rows input")

    if remove_dups:
        df = remove_duplicates(df)

    df = apply_physical_constraints(df, solution_type)
    df = apply_significance_filter(df, min_significance=min_significance)

    mask_cols = MASK_COLUMNS.get(solution_type, [])
    df = create_missingness_masks(df, mask_cols)

    logger.info(f"Cleaning {solution_type}: {len(df):,} rows output")
    return df.reset_index(drop=True)


def clean_all_types(
    separated_dir: str,
    output_dir: str,
    min_significance: float = MIN_SIGNIFICANCE,
) -> None:
    """
    Run cleaning pipeline on all separated binary type files.

    Parameters
    ----------
    separated_dir : str
        Directory with split CSVs (output of split_binary_types.py).
    output_dir : str
        Directory to write cleaned CSVs (same as separated_dir is acceptable).
    min_significance : float
    """
    from physics.constants import SOLUTION_TYPE_ENCODING

    type_files = {
        "SB1": "sb1.csv",
        "AstroSpectroSB1": "astrospectrosb1.csv",
        "EclipsingBinary": "eclipsing_binary.csv",
        "Orbital": "orbital.csv",
        "OrbitalAlternative": "orbital_alternative.csv",
    }

    separated_dir = Path(separated_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for sol_type, filename in type_files.items():
        in_path = separated_dir / filename
        out_path = output_dir / filename

        if not in_path.exists():
            logger.warning(f"  {filename} not found, skipping.")
            continue

        df = pd.read_csv(in_path, low_memory=False)
        df_clean = clean_dataset(df, sol_type, min_significance=min_significance)
        df_clean.to_csv(out_path, index=False)
        logger.info(f"  Saved cleaned {sol_type} to {out_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Clean binary type datasets.")
    parser.add_argument("--separated-dir", default="data/separated/")
    parser.add_argument("--output-dir", default="data/separated/")
    parser.add_argument("--min-significance", type=float, default=MIN_SIGNIFICANCE)
    args = parser.parse_args()

    clean_all_types(args.separated_dir, args.output_dir, args.min_significance)