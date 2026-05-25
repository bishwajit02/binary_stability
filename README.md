# Physics-Aware Binary Evolution ML Pipeline

A specialized machine learning framework for analyzing Gaia NSS (Non-Single Star) binary systems. This project implements a hybrid approach, combining **orbital mechanics** and **stability theory** with **multi-modal deep learning** to identify evolutionary anomalies and predict system stability.

---

## 🏗 Project Architecture

```text
├── configs/                # YAML configurations for preprocessing and training
├── data/
│   ├── raw/                # Original Gaia NSS CSV files
│   ├── separated/          # Datasets split by observational solution type
│   ├── engineered/         # Physics-aware feature sets and unified dataset
│   └── sequences/          # (Optional) Time-series data (Light curves/RV)
├── physics/                # Core physics engine (Keplerian & Perturbation)
├── preprocessing/          # Data lifecycle (Split -> Clean -> Engineer -> Unify)
├── models/                 # Deep learning architectures (Static, Temporal, Fusion)
├── fits/                   # FITS processing and theoretical stability verification
├── training/               # Training loops and evaluation (Work in progress)
├── utils/                  # Logging, metrics, and plotting utilities
└── outputs/                # Model checkpoints, embeddings, and plots
```

---

## 🚀 Step-by-Step Workflow

### 1. Data Splitting & Separation
Gaia NSS data is heterogeneous. The first step separates the raw catalog into five physically coherent subsets based on their observational solution type.
- **Script**: `preprocessing/split_binary_types.py`
- **Action**: Groups data into `SB1`, `AstroSpectroSB1`, `EclipsingBinary`, `Orbital`, and `OrbitalAlternative`.

### 2. Physics-Constrained Cleaning
Removes unphysical entries (e.g., eccentricity > 1, negative periods) and low-significance solutions.
- **Script**: `preprocessing/clean_dataset.py`
- **Key Logic**: Preserves observational incompleteness by creating "missingness masks" instead of performing blind imputation.

### 3. Feature Engineering
This is the core "Physics-Aware" stage. It transforms raw Gaia observables into dynamical descriptors.
- **Script**: `preprocessing/feature_engineering.py`
- **Calculations Include**:
    - **Mass Function ($f(M)$)**: Lower limits on companion mass.
    - **Projected Orbit ($a_1 \sin i$)**: Physical scale of the primary's motion.
    - **Perturbation Index ($\eta$)**: Proxy for orbital instability.
    - **Thiele-Innes Norms**: Geometric descriptors for astrometric orbits.

### 4. Stability Verification (Theoretical Ground Truth)
Uses the theoretical framework from *"Mathematical Modelling of Binary Stability"* to classify systems.
- **Script**: `fits/stability_verifier.py`
- **Process**: Calculates the **Stability Index ($\chi$)**.
    - $\chi \ll 1$: Stable
    - $\chi \approx 1$: Transition/Quasi-Stable
    - $\chi > 1$: Disrupted/Unbound
- **Usage**: These labels serve as the "Ground Truth" for supervised ML training.

### 5. Dataset Unification & Normalization
Merges type-specific features into a single ML-ready matrix.
- **Script**: `preprocessing/build_unified_dataset.py`
- **Normalization**: Uses `AstroNormalizer` to apply $log_{10}$ scaling to wide-range physical quantities and $sin/cos$ encoding to angular data (inclination).

### 6. Machine Learning Pipeline
The project utilizes a multi-modal architecture defined in `models/`:
- **Static Branch**: Processes orbital features via a Dense Residual Encoder.
- **Temporal Branch**: (Optional) Processes light curves or RV sequences using a Bi-LSTM or Transformer.
- **Fusion Model**: Combines both branches to predict evolutionary states or stability indices.
- **Anomaly Detector**: A Variational Autoencoder (VAE) used to identify systems that lie outside the standard "stable binary" manifold (e.g., compact object candidates).

---

## 🛠 Execution Guide

Set your `PYTHONPATH` to the project root:
```powershell
$env:PYTHONPATH = "."
```

### Running the Preprocessing Pipeline:
```bash
# 1. Split the raw Gaia CSV
python preprocessing/split_binary_types.py --input data/raw/gaia_nss_5000.csv

# 2. Clean and filter (Adjust significance as needed)
python preprocessing/clean_dataset.py --min-significance 5.0

# 3. Engineer physical features
python preprocessing/feature_engineering.py

# 4. Create the final normalized dataset
python preprocessing/build_unified_dataset.py --save-normalizer outputs/normalizer.pkl
```

---

## 🔬 Scientific Motivation
Traditional ML treats binary catalogs as flat tables. This pipeline treats them as **dynamical systems**. By injecting astrophysical constants and Keplerian laws into the feature space, the model learns the underlying physics of binary evolution rather than just statistical correlations.
