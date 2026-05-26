"""
Custom Dataset for Binary Evolution ML pipeline.
Handles static features and optional temporal sequences.
"""

import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from typing import List, Optional, Tuple


class BinaryDataset(Dataset):
    """
    Dataset for binary system features.
    
    Supports:
    - Static features (normalized)
    - Solution type codes
    - Stability labels (for classification)
    - Stability index chi (for regression)
    """
    
    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        label_col: Optional[str] = "stability_label",
        regression_col: Optional[str] = "stability_index_chi",
        use_type_codes: bool = True
    ):
        self.df = df
        self.feature_cols = feature_cols
        self.label_col = label_col
        self.regression_col = regression_col
        self.use_type_codes = use_type_codes
        
        # Pre-convert to tensors for efficiency
        self.static_x = torch.tensor(df[feature_cols].fillna(0).values, dtype=torch.float32)
        
        if use_type_codes:
            # solution_type_code maps 0-4. Handle NaNs by mapping to 5 (padding_idx)
            self.type_codes = torch.tensor(df["solution_type_code"].fillna(5).values, dtype=torch.long)
        else:
            self.type_codes = None
            
        if label_col and label_col in df.columns:
            # Shift labels if necessary (we want 0, 1, 2). -1 is handled as unknown.
            # For training, we should probably filter out -1 before creating the dataset.
            self.labels = torch.tensor(df[label_col].values, dtype=torch.long)
        else:
            self.labels = None
            
        if regression_col and regression_col in df.columns:
            # Use log10(chi) for regression as it spans many orders of magnitude
            chi = df[regression_col].values
            log_chi = np.log10(np.maximum(chi, 1e-20))
            self.chi = torch.tensor(log_chi, dtype=torch.float32)
        else:
            self.chi = None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        sample = {
            "static_x": self.static_x[idx],
        }
        
        if self.type_codes is not None:
            sample["type_code"] = self.type_codes[idx]
            
        if self.labels is not None:
            sample["label"] = self.labels[idx]
            
        if self.chi is not None:
            sample["chi"] = self.chi[idx]
            
        return sample
