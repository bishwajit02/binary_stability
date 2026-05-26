"""
Large-scale inference script for the Binary Evolution ML pipeline.
Designed to handle 4M+ systems efficiently and generate density-based visualizations.
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm

from models.fusion_model import BinaryEvolutionFusionModel
from training.train_fusion_model import select_features
from utils.logging_utils import get_logger

# Set up logging
logger = get_logger(__name__)


def run_large_inference(data_path: Path, output_dir: Path):
    """
    Run model inference on the full catalog and generate density maps.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "plots").mkdir(parents=True, exist_ok=True)
    
    # 1. Load Data
    logger.info(f"Loading large dataset from {data_path}...")
    df = pd.read_csv(data_path, low_memory=False)
    features = select_features(df)
    logger.info(f"Dataset loaded: {len(df):,} systems, {len(features)} features.")
    
    # 2. Load Models
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    detector_path = Path("outputs/anomaly_detector.pt")
    model_path = Path("outputs/checkpoints/best_fusion_model.pt")
    
    if not (detector_path.exists() and model_path.exists()):
        logger.error("Models not found. Run training first.")
        return
        
    detector = torch.load(detector_path, weights_only=False, map_location=device)
    
    fusion_model = BinaryEvolutionFusionModel(
        static_input_dim=len(features),
        temporal_input_dim=0,
        task="regression",
        n_classes=3
    )
    fusion_model.load_state_dict(torch.load(model_path, weights_only=True, map_location=device))
    fusion_model.to(device)
    fusion_model.eval()
    
    # 3. Batch Inference (to handle RAM/VRAM safely)
    batch_size = 100_000
    ml_chi = np.zeros(len(df))
    anomaly_scores = np.zeros(len(df))
    
    X_full = df[features].fillna(0).values
    type_codes_full = df["solution_type_code"].fillna(5).values
    
    logger.info("Starting large-scale inference...")
    for start_idx in tqdm(range(0, len(df), batch_size)):
        end_idx = min(start_idx + batch_size, len(df))
        
        X_batch = torch.tensor(X_full[start_idx:end_idx], dtype=torch.float32).to(device)
        tc_batch = torch.tensor(type_codes_full[start_idx:end_idx], dtype=torch.long).to(device)
        
        with torch.no_grad():
            # Fusion model
            out = fusion_model(X_batch, type_codes=tc_batch)
            ml_chi[start_idx:end_idx] = out["chi"].cpu().numpy()
            
            # Anomaly detector
            # Note: BinaryAnomalyDetector handles its own model. eval() is already called.
            # We call the model directly for efficiency in the loop if needed, 
            # but detector.score works too.
            anomaly_scores[start_idx:end_idx] = detector.score(X_batch.cpu())
            
    df["ml_predicted_log_chi"] = ml_chi
    df["anomaly_score"] = anomaly_scores
    
    # 4. Save results (only essential columns to save space)
    result_path = output_dir / "full_catalog_predictions.csv"
    df[["source_id", "nss_solution_type", "ml_predicted_log_chi", "anomaly_score"]].to_csv(result_path, index=False)
    logger.info(f"Predictions saved to {result_path}")
    
    # 5. Density Plots (The "Newer Graphs")
    logger.info("Generating density-based visualizations...")
    
    # Plot 1: ML Stability Map (Hexbin)
    plt.figure(figsize=(12, 10))
    # Filter for rows with valid alpha/beta if they exist
    plot_df = df[df["theory_alpha"].notna() & df["theory_beta_B"].notna()]
    if not plot_df.empty:
        hb = plt.hexbin(
            plot_df["theory_alpha"], 
            plot_df["theory_beta_B"], 
            C=plot_df["ml_predicted_log_chi"],
            gridsize=100,
            cmap="viridis",
            reduce_C_function=np.mean,
            mincnt=1
        )
        cb = plt.colorbar(hb, label="Mean ML log10(chi)")
        plt.xlabel("Accretion Asymmetry (alpha)")
        plt.ylabel("Magnetic Braking (beta_B)")
        plt.title(f"Density-Averaged ML Stability Map (N={len(plot_df):,})")
        plt.savefig(output_dir / "plots" / "density_stability_map.png")
    
    # Plot 2: Anomaly Density
    plt.figure(figsize=(10, 8))
    sns.histplot(df["anomaly_score"], bins=100, kde=True, log_scale=(False, True))
    plt.axvline(detector.threshold_, color="red", linestyle="--", label="Anomaly Threshold")
    plt.title("Full Catalog Anomaly Distribution (Log Scale)")
    plt.xlabel("Anomaly Score")
    plt.ylabel("Count (Log)")
    plt.legend()
    plt.savefig(output_dir / "plots" / "full_anomaly_dist.png")
    
    plt.close("all")
    logger.info("Large-scale evaluation complete.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/engineered/unified_labeled.csv")
    parser.add_argument("--output-dir", default="outputs/large_scale")
    args = parser.parse_args()
    
    run_large_inference(Path(args.input), Path(args.output_dir))
