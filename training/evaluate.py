"""
Evaluation script for the Binary Evolution ML pipeline.

Loads trained models and performs comprehensive evaluation:
- Anomaly scoring and outlier identification.
- Stability index regression performance.
- Latent manifold visualization.
- Metrics logging and plot generation.
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List

from models.anomaly_detector import BinaryAnomalyDetector
from models.fusion_model import BinaryEvolutionFusionModel
from training.train_fusion_model import select_features
from utils.logging_utils import get_logger
from utils.metrics import compute_regression_metrics
from utils.plotting import plot_embeddings

# Set up logging
logger = get_logger(__name__)


def evaluate_anomaly_detector(detector: BinaryAnomalyDetector, df: pd.DataFrame, features: List[str], output_dir: Path):
    """Evaluate anomaly detector and save plots."""
    logger.info("Evaluating Anomaly Detector...")
    
    X = torch.tensor(df[features].fillna(0).values, dtype=torch.float32)
    scores = detector.score(X)
    
    # Save scores to df for inspection
    df["anomaly_score"] = scores
    df["is_anomaly"] = (scores > detector.threshold_).astype(int)
    
    # Plot score distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(scores, bins=50, kde=True)
    plt.axvline(detector.threshold_, color="red", linestyle="--", label=f"Threshold (p95): {detector.threshold_:.4f}")
    plt.title("Anomaly Score Distribution")
    plt.xlabel("Reconstruction Error")
    plt.ylabel("Frequency")
    plt.legend()
    plt.savefig(output_dir / "plots" / "anomaly_distribution.png")
    plt.close()
    
    # Top anomalies
    top_10 = df.sort_values("anomaly_score", ascending=False).head(10)
    logger.info("\nTop 10 most anomalous systems:")
    logger.info(top_10[["source_id", "nss_solution_type", "anomaly_score"]])
    
    # Visualize latent manifold
    logger.info("Generating latent manifold plot...")
    latent = detector.get_latent_codes(X)
    plt.figure(figsize=(10, 8))
    # Color by solution type
    type_codes = df["solution_type_code"].fillna(5).values
    plot_embeddings(latent, labels=type_codes, method="tsne")
    plt.title("Latent Manifold (t-SNE) colored by Solution Type")
    plt.savefig(output_dir / "plots" / "latent_manifold.png")
    plt.close()


def evaluate_fusion_model(model: BinaryEvolutionFusionModel, df: pd.DataFrame, features: List[str], output_dir: Path):
    """Evaluate fusion model regression/classification."""
    logger.info("Evaluating Fusion Model...")
    
    # Only evaluate on rows with ground truth chi
    eval_df = df[df["stability_index_chi"].notna()].copy()
    if len(eval_df) == 0:
        logger.warning("No ground truth chi found for fusion model evaluation.")
        return
        
    X = torch.tensor(eval_df[features].fillna(0).values, dtype=torch.float32)
    type_codes = torch.tensor(eval_df["solution_type_code"].fillna(5).values, dtype=torch.long)
    
    model.eval()
    with torch.no_grad():
        output = model(X, type_codes=type_codes)
        
    if "chi" in output:
        y_pred = output["chi"].cpu().numpy()
        y_true = np.log10(np.maximum(eval_df["stability_index_chi"].values, 1e-20))
        
        metrics = compute_regression_metrics(y_true, y_pred)
        logger.info(f"\nRegression Metrics (log10 chi):")
        for m, v in metrics.items():
            logger.info(f"  {m:<10}: {v:.6f}")
            
        # Parity plot
        plt.figure(figsize=(8, 8))
        plt.scatter(y_true, y_pred, alpha=0.5, s=10)
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "r--")
        plt.xlabel("True log10(chi)")
        plt.ylabel("Predicted log10(chi)")
        plt.title("Stability Index Prediction Accuracy")
        plt.grid(True, alpha=0.3)
        plt.savefig(output_dir / "plots" / "stability_parity.png")
        plt.close()


def main():
    output_dir = Path("outputs")
    (output_dir / "plots").mkdir(parents=True, exist_ok=True)
    
    # 1. Load Data
    data_path = Path("data/engineered/unified_labeled.csv")
    if not data_path.exists():
        logger.error(f"Labeled dataset not found at {data_path}")
        return
    df = pd.read_csv(data_path, low_memory=False)
    features = select_features(df)
    
    # 2. Evaluate Anomaly Detector
    detector_path = output_dir / "anomaly_detector.pt"
    if detector_path.exists():
        detector = torch.load(detector_path, weights_only=False)
        evaluate_anomaly_detector(detector, df, features, output_dir)
    else:
        logger.warning("Anomaly detector not found.")
        
    # 3. Evaluate Fusion Model
    model_path = output_dir / "checkpoints" / "best_fusion_model.pt"
    if model_path.exists():
        # Need to rebuild model structure to load state_dict
        # We need input_dim which we get from features
        model = BinaryEvolutionFusionModel(
            static_input_dim=len(features),
            temporal_input_dim=0,
            task="regression",
            n_classes=3
        )
        model.load_state_dict(torch.load(model_path, weights_only=True))
        evaluate_fusion_model(model, df, features, output_dir)
    else:
        logger.warning("Fusion model checkpoint not found.")


if __name__ == "__main__":
    main()
