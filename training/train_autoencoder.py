"""
Training script for the Autoencoder-based anomaly detector.

Workflow:
1. Load unified normalized dataset.
2. Select relevant features for training.
3. Split into train/validation sets.
4. Train StandardAutoencoder or VariationalAutoencoder.
5. Calibrate anomaly threshold.
6. Save model and detector.
"""

import os
import yaml
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset, random_split
from typing import Tuple, List

from models.autoencoder import StandardAutoencoder, VariationalAutoencoder
from models.anomaly_detector import BinaryAnomalyDetector
from utils.logging_utils import get_logger

# Set up logging
logger = get_logger(__name__)


def load_config(config_path: str = "configs/training.yaml") -> dict:
    """Load training configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def select_features(df: pd.DataFrame) -> List[str]:
    """
    Automatically select normalized features for training.
    
    Includes:
    - *_norm (standardized)
    - *_sin, *_cos (angular)
    - is_* (one-hot solution types)
    """
    features = [c for c in df.columns if c.endswith("_norm") or c.endswith("_sin") or c.endswith("_cos") or c.startswith("is_")]
    # Exclude non-feature columns if any matched
    exclude = ["source_id", "nss_solution_type"]
    features = [f for f in features if f not in exclude]
    return features


def train_one_epoch(model, dataloader, optimizer, device, is_vae=False):
    model.train()
    total_loss = 0
    
    for batch in dataloader:
        x = batch[0].to(device)
        optimizer.zero_grad()
        
        if is_vae:
            loss, _ = model.elbo_loss(x)
        else:
            loss = model.reconstruction_loss(x)
            
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    return total_loss / len(dataloader)


def validate(model, dataloader, device, is_vae=False):
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for batch in dataloader:
            x = batch[0].to(device)
            if is_vae:
                loss, _ = model.elbo_loss(x)
            else:
                loss = model.reconstruction_loss(x)
            total_loss += loss.item()
            
    return total_loss / len(dataloader)


def main():
    # 1. Load config and data
    config = load_config()
    data_cfg = config["data"]
    ae_cfg = config["autoencoder"]
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Ensure unified_normalized exists, otherwise load unified_dataset
    data_path = Path(data_cfg["normalized_dataset"])
    if not data_path.exists():
        logger.warning(f"{data_path} not found, falling back to {data_cfg['unified_dataset']}")
        data_path = Path(data_cfg["unified_dataset"])
        
    df = pd.read_csv(data_path, low_memory=False)
    features = select_features(df)
    logger.info(f"Selected {len(features)} features for training.")
    
    # 2. Prepare tensors
    # Fill NaNs with 0 (since they are normalized, 0 is the median)
    X = torch.tensor(df[features].fillna(0).values, dtype=torch.float32)
    
    dataset = TensorDataset(X)
    n_val = int(len(dataset) * ae_cfg["val_split"])
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(data_cfg["random_seed"]))
    
    train_loader = DataLoader(train_ds, batch_size=ae_cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=ae_cfg["batch_size"])
    
    # 3. Initialize model
    input_dim = len(features)
    is_vae = ae_cfg["type"].lower() == "vae"
    
    if is_vae:
        model = VariationalAutoencoder(
            input_dim=input_dim,
            hidden_dims=ae_cfg["hidden_dims"],
            latent_dim=ae_cfg["latent_dim"],
            dropout=ae_cfg["dropout"],
            beta=ae_cfg["beta"]
        )
    else:
        model = StandardAutoencoder(
            input_dim=input_dim,
            hidden_dims=ae_cfg["hidden_dims"],
            latent_dim=ae_cfg["latent_dim"],
            dropout=ae_cfg["dropout"]
        )
    
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=ae_cfg["learning_rate"])
    
    # 4. Training loop
    best_val_loss = float("inf")
    patience_counter = 0
    checkpoint_dir = Path("outputs/checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Starting training for {ae_cfg['epochs']} epochs...")
    for epoch in range(ae_cfg["epochs"]):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, is_vae)
        val_loss = validate(model, val_loader, device, is_vae)
        
        logger.info(f"Epoch {epoch+1:03d} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_dir / "best_autoencoder.pt")
        else:
            patience_counter += 1
            if patience_counter >= ae_cfg["early_stopping_patience"]:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
                
    # 5. Load best model and calibrate anomaly detector
    model.load_state_dict(torch.load(checkpoint_dir / "best_autoencoder.pt"))
    detector = BinaryAnomalyDetector(model, device=str(device))
    
    logger.info("Calibrating anomaly threshold...")
    # Use validation data for threshold calibration to avoid overfitting training scores
    X_val = torch.cat([batch[0] for batch in val_loader], dim=0)
    detector.fit_threshold(X_val)
    logger.info(f"Anomaly threshold (p95): {detector.threshold_:.6f}")
    
    # 6. Save final artifacts
    torch.save(detector, "outputs/anomaly_detector.pt")
    logger.info("Saved anomaly detector to outputs/anomaly_detector.pt")


if __name__ == "__main__":
    main()
