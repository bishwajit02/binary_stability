"""
Training script for the Multi-modal Fusion Model.

Supports:
- Classification (Stability Regime)
- Regression (Stability Index chi)
- Static and Temporal branches (though currently static-only due to data availability)
"""

import os
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import DataLoader, random_split
from typing import Tuple, List

from models.fusion_model import BinaryEvolutionFusionModel
from training.dataset import BinaryDataset
from utils.logging_utils import get_logger

# Set up logging
logger = get_logger(__name__)


def load_config(config_path: str = "configs/training.yaml") -> dict:
    """Load training configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def select_features(df: pd.DataFrame) -> List[str]:
    """Select normalized features for training."""
    features = [c for c in df.columns if c.endswith("_norm") or c.endswith("_sin") or c.endswith("_cos") or c.startswith("is_")]
    exclude = ["source_id", "nss_solution_type", "stability_label", "stability_index_chi"]
    features = [f for f in features if f not in exclude]
    return features


def train_one_epoch(model, dataloader, optimizer, device, task="classification"):
    model.train()
    total_loss = 0
    
    for batch in dataloader:
        static_x = batch["static_x"].to(device)
        type_codes = batch["type_code"].to(device)
        
        optimizer.zero_grad()
        output = model(static_x, type_codes=type_codes)
        
        loss = 0
        if task in ("classification", "dual"):
            labels = batch["label"].to(device)
            loss += F.cross_entropy(output["logits"], labels)
            
        if task in ("regression", "dual"):
            chi_target = batch["chi"].to(device)
            loss += F.mse_loss(output["chi"], chi_target)
            
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    return total_loss / len(dataloader)


def validate(model, dataloader, device, task="classification"):
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for batch in dataloader:
            static_x = batch["static_x"].to(device)
            type_codes = batch["type_code"].to(device)
            
            output = model(static_x, type_codes=type_codes)
            
            loss = 0
            if task in ("classification", "dual"):
                labels = batch["label"].to(device)
                loss += F.cross_entropy(output["logits"], labels)
                
            if task in ("regression", "dual"):
                chi_target = batch["chi"].to(device)
                loss += F.mse_loss(output["chi"], chi_target)
                
            total_loss += loss.item()
            
    return total_loss / len(dataloader)


def main():
    config = load_config()
    data_cfg = config["data"]
    cls_cfg = config["classifier"]
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # 1. Load labeled data
    df = pd.read_csv(data_cfg["unified_dataset"], low_memory=False)
    
    # Filter for rows with valid labels
    # For now, we only have label 0 (Stable). 
    # To make it trainable, we need at least one other label.
    # Since we don't have other labels, this script will mostly be a template
    # or we can train on regression which has continuous values.
    
    train_task = "regression" # Defaulting to regression since we have continuous chi
    
    valid_df = df[df["stability_index_chi"].notna()].copy()
    if len(valid_df) < 100:
        logger.warning("Too few labeled samples for training. Using full dataset for regression.")
        valid_df = df.copy()
        valid_df["stability_index_chi"] = valid_df["stability_index_chi"].fillna(1e-15)
        
    features = select_features(valid_df)
    logger.info(f"Training on {len(valid_df):,} samples with {len(features)} features.")
    
    # 2. Prepare Dataset
    dataset = BinaryDataset(
        valid_df, 
        features, 
        label_col="stability_label", 
        regression_col="stability_index_chi"
    )
    
    n_val = int(len(dataset) * cls_cfg["val_split"])
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(data_cfg["random_seed"]))
    
    train_loader = DataLoader(train_ds, batch_size=cls_cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cls_cfg["batch_size"])
    
    # 3. Initialize Fusion Model
    model = BinaryEvolutionFusionModel(
        static_input_dim=len(features),
        temporal_input_dim=0, # Static only for now
        static_hidden_dims=cls_cfg["static_hidden_dims"],
        static_embedding_dim=cls_cfg["static_embedding_dim"],
        fusion_hidden=cls_cfg["fusion_hidden"],
        fusion_output_dim=cls_cfg["fusion_output_dim"],
        task=train_task,
        n_classes=3, # Stable, Transition, Disrupted
        dropout=0.1
    )
    model.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=cls_cfg["learning_rate"])
    
    # 4. Training Loop
    best_val_loss = float("inf")
    checkpoint_dir = Path("outputs/checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Starting {train_task} training...")
    for epoch in range(cls_cfg["epochs"]):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, task=train_task)
        val_loss = validate(model, val_loader, device, task=train_task)
        
        logger.info(f"Epoch {epoch+1:03d} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), checkpoint_dir / "best_fusion_model.pt")
            
    logger.info(f"Training complete. Best Val Loss: {best_val_loss:.6f}")
    logger.info(f"Model saved to {checkpoint_dir / 'best_fusion_model.pt'}")


if __name__ == "__main__":
    main()
