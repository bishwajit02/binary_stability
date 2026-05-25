"""
Normalization module.

Implements astrophysically-correct normalization:
    - Log10 scaling for quantities spanning many orders of magnitude
    - Angular (sin/cos) encoding for periodic quantities
    - Robust standardization using median + IQR (outlier-resistant)
    - Solution-type one-hot encoding
    - Scaler persistence for inference-time consistency

Key principle: normalization is AFTER feature engineering, not before.
Physical features are normalized, not raw observables.
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from typing import Optional
import logging
from physics.constants import LOG_EPSILON, SOLUTION_TYPE_ENCODING
from utils.logging_utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Column categories for normalization routing
# ---------------------------------------------------------------------------

# Quantities requiring log10 scaling (positive-definite, wide dynamic range)
LOG_SCALE_COLS = [
    "period",
    "log_period",            # already logged, skip double-log
    "mass_function",
    "orbital_norm",
    "extended_orbital_norm",
    "projected_a1_sini_AU",
    "perturbation_index",
    "tidal_coupling_proxy",
    "angular_momentum_proxy",
    "campbell_a_mas",
    "circularization_timescale_proxy",
    "orbital_angular_frequency",
]

# Quantities already log-scaled (no further transformation)
ALREADY_LOG_COLS = [
    "log_mass_function",
    "log_orbital_norm",
    "log_period",
    "log_K1",
]

# Angular quantities requiring sin/cos encoding
ANGULAR_COLS = [
    "inclination",
    "campbell_i_deg",
    "campbell_omega_deg",
    "campbell_Omega_deg",
]

# Bounded [0,1] quantities — pass through with clipping
BOUNDED_COLS = [
    "eccentricity",
    "fill_factor_primary",
    "fill_factor_secondary",
    "luminosity_ratio",
    "temperature_ratio",
    "astrometric_jitter",
    "orbital_asymmetry",
]

# Binary / integer flags — no scaling
FLAG_COLS = [
    "compact_object_flag",
    "contact_binary_indicator",
    "is_fallback_solution",
    # missingness masks
]


class AstroNormalizer:
    """
    Physics-aware normalization transformer.

    Applies appropriate normalization per feature type.
    Learns statistics on training set, applies consistently to validation/test.
    """

    def __init__(self):
        self.log_stats = {}      # col → (median_log, iqr_log) after log transform
        self.linear_stats = {}   # col → (median, iqr) for linear standardization
        self.fitted = False

    def _log10_safe(self, series: pd.Series) -> pd.Series:
        """Log10 transform with epsilon guard."""
        return np.log10(series.clip(lower=LOG_EPSILON))

    def fit(self, df: pd.DataFrame) -> "AstroNormalizer":
        """
        Compute normalization statistics from training data.

        Parameters
        ----------
        df : pd.DataFrame
            Training feature DataFrame.
        """
        logger.info("Fitting AstroNormalizer...")

        for col in LOG_SCALE_COLS:
            if col in df.columns and col not in ALREADY_LOG_COLS:
                log_vals = self._log10_safe(df[col].dropna())
                self.log_stats[col] = {
                    "median": log_vals.median(),
                    "iqr": max(log_vals.quantile(0.75) - log_vals.quantile(0.25), LOG_EPSILON),
                }

        for col in ALREADY_LOG_COLS:
            if col in df.columns:
                vals = df[col].dropna()
                self.linear_stats[col] = {
                    "median": vals.median(),
                    "iqr": max(vals.quantile(0.75) - vals.quantile(0.25), LOG_EPSILON),
                }

        for col in BOUNDED_COLS:
            if col in df.columns:
                vals = df[col].dropna()
                self.linear_stats[col] = {
                    "median": vals.median(),
                    "iqr": max(vals.quantile(0.75) - vals.quantile(0.25), LOG_EPSILON),
                }

        self.fitted = True
        logger.info(f"Fitted statistics for {len(self.log_stats)} log-scale "
                    f"and {len(self.linear_stats)} linear-scale columns.")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply learned normalization to a DataFrame.

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        pd.DataFrame with normalized features.
        """
        if not self.fitted:
            raise RuntimeError("AstroNormalizer must be fitted before transform.")

        df = df.copy()

        # Log-scale + robust standardize
        for col, stats in self.log_stats.items():
            if col in df.columns:
                norm_col = f"{col}_norm"
                log_vals = self._log10_safe(df[col])
                df[norm_col] = (log_vals - stats["median"]) / stats["iqr"]

        # Linear robust standardize (already-log or bounded)
        for col, stats in self.linear_stats.items():
            if col in df.columns:
                norm_col = f"{col}_norm"
                df[norm_col] = (df[col] - stats["median"]) / stats["iqr"]

        # Angular encoding — convert to sin/cos
        for col in ANGULAR_COLS:
            if col in df.columns:
                angle_rad = np.deg2rad(df[col])
                df[f"{col}_sin"] = np.sin(angle_rad)
                df[f"{col}_cos"] = np.cos(angle_rad)

        # Solution type integer encoding
        if "nss_solution_type" in df.columns:
            df["solution_type_code"] = df["nss_solution_type"].map(SOLUTION_TYPE_ENCODING)

        # One-hot encoding for solution type
        if "nss_solution_type" in df.columns:
            for type_name, code in SOLUTION_TYPE_ENCODING.items():
                df[f"is_{type_name.lower()}"] = (df["nss_solution_type"] == type_name).astype(int)

        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit then transform."""
        return self.fit(df).transform(df)

    def save(self, path: str) -> None:
        """Persist normalizer state to disk."""
        with open(path, "wb") as f:
            pickle.dump({"log_stats": self.log_stats, "linear_stats": self.linear_stats}, f)
        logger.info(f"Normalizer saved to {path}")

    @classmethod
    def load(cls, path: str) -> "AstroNormalizer":
        """Load a persisted normalizer."""
        with open(path, "rb") as f:
            state = pickle.load(f)
        normalizer = cls()
        normalizer.log_stats = state["log_stats"]
        normalizer.linear_stats = state["linear_stats"]
        normalizer.fitted = True
        logger.info(f"Normalizer loaded from {path}")
        return normalizer


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Normalize engineered feature dataset.")
    parser.add_argument("--input", default="data/engineered/unified_dataset.csv")
    parser.add_argument("--output", default="data/engineered/unified_normalized.csv")
    parser.add_argument("--save-normalizer", default="outputs/normalizer.pkl")
    args = parser.parse_args()

    df = pd.read_csv(args.input, low_memory=False)
    normalizer = AstroNormalizer()
    df_norm = normalizer.fit_transform(df)
    df_norm.to_csv(args.output, index=False)
    normalizer.save(args.save_normalizer)
    logger.info(f"Normalized dataset saved to {args.output}")