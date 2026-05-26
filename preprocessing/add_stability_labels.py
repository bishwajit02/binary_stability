"""
Script to add theoretical stability labels to the unified dataset.

Uses fits/stability_verifier.py to compute the Stability Index (chi)
and Stability Label (Stable/Transition/Disrupted) for each system
in the unified dataset.

These labels serve as the ground truth for supervised training.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from fits.stability_verifier import compute_gaia_stability_index
from utils.logging_utils import get_logger

logger = get_logger(__name__)


def add_stability_labels(input_path: str, output_path: str):
    """
    Compute stability parameters for each row in the dataset.
    Optimized for large datasets.
    """
    logger.info(f"Loading dataset from {input_path}")
    df = pd.read_csv(input_path, low_memory=False)
    
    logger.info(f"Computing stability indices for {len(df):,} systems...")
    
    # Pre-extract columns for faster access
    periods = df.get("period", pd.Series(np.nan, index=df.index)).values
    eccs = df.get("eccentricity", pd.Series(0.0, index=df.index)).fillna(0.0).values
    k1s = df.get("semi_amplitude_primary", pd.Series(np.nan, index=df.index)).values
    fms = df.get("mass_function", pd.Series(np.nan, index=df.index)).values
    
    chi_vals = np.full(len(df), np.nan)
    labels = np.full(len(df), -1, dtype=int)
    alphas = np.full(len(df), np.nan)
    betas = np.full(len(df), np.nan)
    
    # We use a loop but avoid iterrows() for speed
    for i in range(len(df)):
        res = compute_gaia_stability_index(
            period_days=periods[i],
            eccentricity=eccs[i],
            K1_km_s=k1s[i],
            mass_function_solar=fms[i]
        )
        
        chi_vals[i] = res.get("chi", np.nan)
        labels[i] = res.get("stability_label", -1)
        alphas[i] = res.get("alpha", np.nan)
        betas[i] = res.get("beta_B", np.nan)
        
        if (i + 1) % 100000 == 0:
            logger.info(f"  Processed {i + 1}/{len(df)}...")
            
    df["stability_index_chi"] = chi_vals
    df["stability_label"] = labels
    df["theory_alpha"] = alphas
    df["theory_beta_B"] = betas
    
    # Summary
    logger.info("\nStability Label Distribution:")
    counts = df["stability_label"].value_counts().sort_index()
    regime_map = {0: "Stable", 1: "Transition", 2: "Disrupted", -1: "Unknown"}
    for lbl, count in counts.items():
        logger.info(f"  {regime_map.get(lbl, 'Unknown'):<12}: {count:>10,}")
        
    df.to_csv(output_path, index=False)
    logger.info(f"Saved labeled dataset to {output_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Add stability labels to unified dataset.")
    parser.add_argument("--input", default="data/engineered/unified_dataset.csv")
    parser.add_argument("--output", default="data/engineered/unified_labeled.csv")
    args = parser.parse_args()
    
    add_stability_labels(args.input, args.output)
