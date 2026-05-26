"""
Comparison script: ML Predictions vs. Initial Theoretical Estimations.

This script validates the ML model against the 'initial estimations' 
represented in the graphs folder (Universal Stability Map, Dimensionless Parameters).

It identifies 'Majors' (significant deviations) where the ML model's 
stability prediction differs from the theoretical ground truth.
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from models.anomaly_detector import BinaryAnomalyDetector
from models.fusion_model import BinaryEvolutionFusionModel
from training.train_fusion_model import select_features
from utils.logging_utils import get_logger

# Set up logging
logger = get_logger(__name__)


def plot_universal_stability_map_comparison(df: pd.DataFrame, output_dir: Path):
    """
    Reproduce the 'Universal Stability Map' (alpha vs beta_B)
    comparing theoretical chi vs ML-predicted chi.
    """
    logger.info("Generating Universal Stability Map comparison...")
    
    # Filter for rows with valid alpha/beta
    plot_df = df[df["theory_alpha"].notna() & df["theory_beta_B"].notna()].copy()
    
    if len(plot_df) == 0:
        logger.warning("No valid alpha/beta values for Universal Stability Map.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(18, 8), sharex=True, sharey=True)
    
    # 1. Theoretical Map
    sc1 = axes[0].scatter(
        plot_df["theory_alpha"], 
        plot_df["theory_beta_B"], 
        c=np.log10(np.maximum(plot_df["stability_index_chi"], 1e-20)),
        cmap="viridis",
        s=15,
        alpha=0.6
    )
    plt.colorbar(sc1, ax=axes[0], label="log10(Theoretical chi)")
    axes[0].set_title("Initial Estimation: Universal Stability Map (Theory)")
    axes[0].set_xlabel("Accretion Asymmetry Index (alpha)")
    axes[0].set_ylabel("Magnetic Braking Coefficient (beta_B)")
    
    # 2. ML Predicted Map
    sc2 = axes[1].scatter(
        plot_df["theory_alpha"], 
        plot_df["theory_beta_B"], 
        c=plot_df["ml_predicted_log_chi"],
        cmap="viridis",
        s=15,
        alpha=0.6
    )
    plt.colorbar(sc2, ax=axes[1], label="log10(ML Predicted chi)")
    axes[1].set_title("ML-Refined: Universal Stability Map")
    axes[1].set_xlabel("Accretion Asymmetry Index (alpha)")
    
    plt.tight_layout()
    plt.savefig(output_dir / "ml_vs_theory_map.png")
    plt.close()


def identify_major_deviations(df: pd.DataFrame, output_dir: Path):
    """
    Identify systems where ML and Theory deviate significantly.
    """
    logger.info("Identifying major deviations...")
    
    # Calculate absolute error in log10(chi)
    df["chi_error"] = np.abs(df["ml_predicted_log_chi"] - np.log10(np.maximum(df["stability_index_chi"], 1e-20)))
    
    # Major deviations (top 5% of errors)
    threshold = df["chi_error"].quantile(0.95)
    majors = df[df["chi_error"] > threshold].copy()
    
    logger.info(f"Identified {len(majors)} major deviations (Error > {threshold:.4f})")
    
    # Save major deviations to CSV
    majors_summary = majors[[
        "source_id", "nss_solution_type", "stability_index_chi", 
        "ml_predicted_log_chi", "chi_error", "anomaly_score"
    ]].sort_values("chi_error", ascending=False)
    
    majors_summary.to_csv(output_dir / "major_deviations.csv", index=False)
    
    # Plot deviations
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=df, 
        x="theory_alpha", 
        y="theory_beta_B", 
        hue="chi_error", 
        size="anomaly_score",
        sizes=(10, 200),
        palette="Reds",
        alpha=0.5
    )
    plt.title("Significant Deviations and Anomaly Signals")
    plt.xlabel("alpha")
    plt.ylabel("beta_B")
    plt.savefig(output_dir / "major_deviations_scatter.png")
    plt.close()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Compare ML stability predictions vs theoretical estimations.")
    parser.add_argument("--input", default="data/engineered/unified_labeled.csv")
    parser.add_argument("--output-dir", default="outputs/comparison")
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Load Data and Models
    data_path = Path(args.input)
    if not data_path.exists():
        logger.error(f"Input file not found: {data_path}")
        return
        
    df = pd.read_csv(data_path, low_memory=False)
    features = select_features(df)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load models
    detector_path = Path("outputs/anomaly_detector.pt")
    ckpt_path = Path("outputs/checkpoints/best_fusion_model.pt")
    
    if not (detector_path.exists() and ckpt_path.exists()):
        logger.error("Models not found. Run training first.")
        return
        
    detector = torch.load(detector_path, weights_only=False, map_location=device)
    
    model = BinaryEvolutionFusionModel(
        static_input_dim=len(features),
        temporal_input_dim=0,
        task="regression",
        n_classes=3
    )
    model.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location=device))
    model.to(device)
    model.eval()
    
    # 2. Generate ML Predictions
    X = torch.tensor(df[features].fillna(0).values, dtype=torch.float32).to(device)
    type_codes = torch.tensor(df["solution_type_code"].fillna(5).values, dtype=torch.long).to(device)
    
    with torch.no_grad():
        output = model(X, type_codes=type_codes)
        df["ml_predicted_log_chi"] = output["chi"].cpu().numpy()
        df["anomaly_score"] = detector.score(X.cpu())
    
    # 3. Perform Comparisons
    plot_universal_stability_map_comparison(df, output_dir)
    identify_major_deviations(df, output_dir)
    
    logger.info(f"Comparison complete. Results saved in {output_dir}")


if __name__ == "__main__":
    main()
