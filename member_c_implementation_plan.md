# Member C — Full Implementation Plan
## Tennis Forehand Motion Prediction Project

> **Your role:** Prediction and Results (Steps 7, 8, 9) + completing any remaining gaps in the full pipeline.
> **Upload this file to your IDE agent** and execute tasks in order.

---

## YOUR TODO LIST (Summary)

### From the diagram (your assigned steps):
- [ ] **Step 7** — Build the early prediction classifier layer
- [ ] **Step 8** — Run benchmarked evaluation (MPJPE, PCK, ablation study)
- [ ] **Step 9** — Generate all visualizations and paper figures

### Additional gaps discovered in the repo:
- [ ] **Fix config bug** — `config.json` says `num_layers: 2` but model uses 1
- [ ] **Write a training script** — `model.pt` exists but no code that produced it
- [ ] **Write a full inference script** — end-to-end from raw video to predictions
- [ ] **Write the evaluation runner** — ties Steps 7 and 8 together

---

## REPOSITORY CONTEXT

```
Math_Model/
├── config.json                     ← model hyperparameters (has a bug, fix first)
├── model.pt                        ← trained LSTM weights (110,789 params)
├── pca.pkl                         ← PCA: 99 → 69 dims
├── scaler.pkl                      ← StandardScaler for normalization
├── mm_annotation_single_clip.ipynb ← single video keypoint extractor
├── mm_final.ipynb                  ← batch pipeline: keypoints → features → X_features.npy
├── load_model.py                   ← loads model and tests with dummy data
└── inspect_model.py                ← inspects model weights/shapes
```

**Data pipeline recap:**
```
Video → MediaPipe (33 keypoints × 4) → clean (33×3) → hip-normalize → flatten (99) 
     → StandardScaler → PCA (69) → sliding windows (40 frames) → LSTM → predict (69)
     → inverse PCA → inverse scaler → reshape (33×3) predicted keypoints
```

**Model:** Single-layer LSTM, input=(batch,40,69), output=(batch,69), hidden=128
**Autoregressive forecasting:** feed predictions back in to get 10 frames ahead

---

## TASK 1 — Fix the Config Bug

**File:** `config.json`

Change:
```json
{
    "latent_dim": 69,
    "seq_len": 40,
    "pred_horizon": 10,
    "hidden_size": 128,
    "num_layers": 2
}
```
To:
```json
{
    "latent_dim": 69,
    "seq_len": 40,
    "pred_horizon": 10,
    "hidden_size": 128,
    "num_layers": 1
}
```

**Why:** The saved `model.pt` was trained with `num_layers=1`. Using `num_layers=2` when loading
will throw a `RuntimeError: size mismatch`. This must be fixed before any other task runs.

---

## TASK 2 — Write the Training Script

**File to create:** `train.py`

This script is missing from the repo entirely. It should reproduce how `model.pt` was trained
so you (or the team) can retrain with more data or different hyperparameters.

```python
# train.py
"""
Training script for the TimeSeriesLSTM model.
Input:  X_features.npy  — shape (total_frames, 301) from mm_final.ipynb
Output: model.pt, pca.pkl, scaler.pkl, config.json
"""

import numpy as np
import pickle
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

# ── CONFIG ──────────────────────────────────────────────────────────────────
SEQ_LEN      = 40     # input frames
PRED_HORIZON = 10     # frames to forecast
LATENT_DIM   = 69     # PCA output dimensions (tune: keep ~95% variance)
HIDDEN_SIZE  = 128
NUM_LAYERS   = 1
BATCH_SIZE   = 64
EPOCHS       = 100
LR           = 1e-3
PATIENCE     = 10     # early stopping patience

# ── DATA LOADING ─────────────────────────────────────────────────────────────
# X_features.npy has shape (total_frames, 301)
# 301 = 99 positions + 99 velocities + 99 accelerations + 4 joint angles
# For LSTM training, only use POSITIONS (first 99 cols), which we will normalize+PCA.
# The model was trained on position only (shape 33×3 = 99), then PCA'd to 69.

data = np.load("X_features.npy")          # (total_frames, 301)
positions = data[:, :99]                   # (total_frames, 99) — positions only

# ── PREPROCESSING ─────────────────────────────────────────────────────────────
scaler = StandardScaler()
positions_scaled = scaler.fit_transform(positions)   # (frames, 99)

pca = PCA(n_components=LATENT_DIM)
positions_pca = pca.fit_transform(positions_scaled)  # (frames, 69)

print(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.3f}")

# Save preprocessors
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open("pca.pkl", "wb") as f:
    pickle.dump(pca, f)

# ── SLIDING WINDOW SEQUENCES ──────────────────────────────────────────────────
# Each sample: 40 frames in → predict frame 41
X, y = [], []
for i in range(len(positions_pca) - SEQ_LEN):
    X.append(positions_pca[i : i + SEQ_LEN])
    y.append(positions_pca[i + SEQ_LEN])

X = np.array(X)   # (N, 40, 69)
y = np.array(y)   # (N, 69)

print(f"Dataset: {X.shape[0]} sequences")

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, shuffle=False)

X_train_t = torch.FloatTensor(X_train)
y_train_t = torch.FloatTensor(y_train)
X_val_t   = torch.FloatTensor(X_val)
y_val_t   = torch.FloatTensor(y_val)

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(TensorDataset(X_val_t,   y_val_t),   batch_size=BATCH_SIZE)

# ── MODEL ─────────────────────────────────────────────────────────────────────
class TimeSeriesLSTM(nn.Module):
    def __init__(self, latent_dim, hidden_size, num_layers, pred_horizon):
        super().__init__()
        self.lstm = nn.LSTM(latent_dim, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc   = nn.Linear(hidden_size, latent_dim)
        self.pred_horizon = pred_horizon
        self.latent_dim   = latent_dim

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model = TimeSeriesLSTM(LATENT_DIM, HIDDEN_SIZE, NUM_LAYERS, PRED_HORIZON)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.MSELoss()

# ── TRAINING LOOP ─────────────────────────────────────────────────────────────
best_val_loss = float("inf")
patience_counter = 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * len(xb)
    train_loss /= len(X_train)

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            val_loss += criterion(model(xb), yb).item() * len(xb)
    val_loss /= len(X_val)

    print(f"Epoch {epoch:3d} | Train: {train_loss:.5f} | Val: {val_loss:.5f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), "model.pt")
        print(f"  ✓ Saved best model (val_loss={val_loss:.5f})")
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break

# ── SAVE CONFIG ──────────────────────────────────────────────────────────────
config = {
    "latent_dim":   LATENT_DIM,
    "seq_len":      SEQ_LEN,
    "pred_horizon": PRED_HORIZON,
    "hidden_size":  HIDDEN_SIZE,
    "num_layers":   NUM_LAYERS
}
with open("config.json", "w") as f:
    json.dump(config, f, indent=4)

print("\n✅ Training complete. Saved: model.pt, pca.pkl, scaler.pkl, config.json")
```

---

## TASK 3 — Write the Inference Script

**File to create:** `predict.py`

End-to-end script: loads a preprocessed `.npy` clip → runs the autoregressive LSTM → returns predicted keypoints.

```python
# predict.py
"""
Inference script. Given a cleaned, hip-normalized .npy file (frames, 33, 3),
produces 10-frame pose predictions using the trained LSTM.

Usage:
    python predict.py --input path/to/clip_clean.npy --output predictions.npy
"""

import argparse
import numpy as np
import pickle
import json
import torch
import torch.nn as nn

# ── MODEL DEFINITION ──────────────────────────────────────────────────────────
class TimeSeriesLSTM(nn.Module):
    def __init__(self, latent_dim, hidden_size, num_layers, pred_horizon):
        super().__init__()
        self.lstm = nn.LSTM(latent_dim, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc   = nn.Linear(hidden_size, latent_dim)
        self.pred_horizon = pred_horizon
        self.latent_dim   = latent_dim

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# ── LOAD ALL COMPONENTS ───────────────────────────────────────────────────────
def load_components():
    with open("config.json") as f:
        config = json.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("pca.pkl", "rb") as f:
        pca = pickle.load(f)

    model = TimeSeriesLSTM(
        latent_dim   = config["latent_dim"],
        hidden_size  = config["hidden_size"],
        num_layers   = config["num_layers"],
        pred_horizon = config["pred_horizon"]
    )
    model.load_state_dict(torch.load("model.pt", map_location="cpu"))
    model.eval()
    return config, scaler, pca, model

# ── PREPROCESSING ─────────────────────────────────────────────────────────────
def preprocess(data_xyz, scaler, pca):
    """
    data_xyz: (frames, 33, 3) — cleaned, hip-normalized keypoints
    Returns:  (frames, latent_dim) — PCA latent vectors
    """
    flat = data_xyz.reshape(len(data_xyz), -1)       # (frames, 99)
    scaled = scaler.transform(flat)                   # (frames, 99)
    latent = pca.transform(scaled)                    # (frames, 69)
    return latent

# ── AUTOREGRESSIVE PREDICTION ─────────────────────────────────────────────────
def predict_sequence(latent, config, model):
    """
    latent: (frames, 69)
    Uses the last seq_len frames and predicts pred_horizon steps ahead.
    Returns: (pred_horizon, 69)
    """
    seq_len = config["seq_len"]
    horizon = config["pred_horizon"]

    assert len(latent) >= seq_len, f"Need at least {seq_len} frames, got {len(latent)}"

    current_seq = torch.FloatTensor(latent[-seq_len:]).unsqueeze(0)  # (1, 40, 69)
    predictions = []

    with torch.no_grad():
        for _ in range(horizon):
            next_step = model(current_seq)             # (1, 69)
            predictions.append(next_step.squeeze(0).numpy())
            current_seq = torch.cat(
                [current_seq[:, 1:, :], next_step.unsqueeze(1)], dim=1
            )

    return np.array(predictions)   # (10, 69)

# ── POSTPROCESSING ────────────────────────────────────────────────────────────
def postprocess(predictions_latent, scaler, pca):
    """
    predictions_latent: (pred_horizon, 69)
    Returns: (pred_horizon, 33, 3) — predicted keypoints in original space
    """
    inv_pca    = pca.inverse_transform(predictions_latent)   # (10, 99)
    inv_scaled = scaler.inverse_transform(inv_pca)           # (10, 99)
    keypoints  = inv_scaled.reshape(len(inv_scaled), 33, 3)  # (10, 33, 3)
    return keypoints

# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  required=True, help="Path to _clean.npy file (frames,33,3)")
    parser.add_argument("--output", default="predictions.npy")
    args = parser.parse_args()

    config, scaler, pca, model = load_components()

    data_xyz = np.load(args.input)   # (frames, 33, 3)
    print(f"Loaded: {data_xyz.shape}")

    latent        = preprocess(data_xyz, scaler, pca)
    pred_latent   = predict_sequence(latent, config, model)
    pred_keypoints = postprocess(pred_latent, scaler, pca)

    np.save(args.output, pred_keypoints)
    print(f"✅ Saved predictions: {pred_keypoints.shape} → {args.output}")
    # Shape: (10, 33, 3)  — 10 predicted frames, 33 landmarks, x/y/z
```

---

## TASK 4 — Step 7: Early Prediction Classifier Layer

**File to create:** `classifier.py`

This builds a secondary classification head on top of the LSTM to classify **shot quality** or **phase of forehand** early in the motion sequence.

```python
# classifier.py
"""
Step 7: Early Prediction Classifier Layer
Classifies forehand quality/phase using partial input sequences (early prediction).

Requires:
  - model.pt, config.json, pca.pkl, scaler.pkl (from pipeline)
  - Labeled dataset: labels.npy — shape (N_clips,) with integer class labels
    e.g. 0=poor_form, 1=good_form   OR   0=preparation, 1=swing, 2=follow-through

Usage:
    python classifier.py --features X_features.npy --labels labels.npy
"""

import numpy as np
import pickle
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# ── CONFIG ────────────────────────────────────────────────────────────────────
EARLY_FRAC  = 0.5    # use only first 50% of sequence for "early" prediction
BATCH_SIZE  = 32
EPOCHS      = 50
LR          = 1e-3
NUM_CLASSES = 2      # change to 3 for phase classification

# ── SHARED LSTM BACKBONE ──────────────────────────────────────────────────────
class TimeSeriesLSTM(nn.Module):
    def __init__(self, latent_dim, hidden_size, num_layers, pred_horizon):
        super().__init__()
        self.lstm = nn.LSTM(latent_dim, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc   = nn.Linear(hidden_size, latent_dim)
        self.pred_horizon = pred_horizon
        self.latent_dim   = latent_dim

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# ── CLASSIFIER HEAD ───────────────────────────────────────────────────────────
class EarlyPredictionClassifier(nn.Module):
    """
    Reuses the frozen LSTM backbone from the motion predictor.
    Adds a classification head on top of the hidden state.
    """
    def __init__(self, backbone, hidden_size, num_classes):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
        self.hidden_size = hidden_size

    def forward(self, x):
        # Get hidden state from LSTM (bypass fc layer)
        lstm_out, _ = self.backbone.lstm(x)
        hidden = lstm_out[:, -1, :]          # last timestep hidden state
        return self.classifier(hidden)

# ── LOAD BACKBONE ─────────────────────────────────────────────────────────────
def load_backbone():
    with open("config.json") as f:
        config = json.load(f)
    backbone = TimeSeriesLSTM(
        latent_dim   = config["latent_dim"],
        hidden_size  = config["hidden_size"],
        num_layers   = config["num_layers"],
        pred_horizon = config["pred_horizon"]
    )
    backbone.load_state_dict(torch.load("model.pt", map_location="cpu"))

    # Freeze backbone weights — only train the classifier head
    for param in backbone.parameters():
        param.requires_grad = False

    return backbone, config

# ── PREPARE CLIP-LEVEL SEQUENCES ──────────────────────────────────────────────
def prepare_clip_sequences(features_path, config, scaler, pca):
    """
    Reads X_features.npy and creates one sequence per clip.
    NOTE: This assumes clips are concatenated in order in X_features.npy.
    You may need to adapt this if you have per-clip .npy files instead.
    """
    data = np.load(features_path)   # (total_frames, 301)
    positions = data[:, :99]

    scaled = scaler.transform(positions)
    latent = pca.transform(scaled)   # (total_frames, 69)

    seq_len = config["seq_len"]
    early_len = int(seq_len * EARLY_FRAC)

    # Create sequences — one per possible window
    sequences = []
    for i in range(0, len(latent) - seq_len, seq_len):  # non-overlapping windows
        seq = latent[i : i + early_len]
        # Pad to seq_len with zeros if needed
        if len(seq) < seq_len:
            pad = np.zeros((seq_len - len(seq), latent.shape[1]))
            seq = np.concatenate([seq, pad], axis=0)
        sequences.append(seq)

    return np.array(sequences)   # (N_clips, seq_len, 69)

# ── TRAINING ──────────────────────────────────────────────────────────────────
def train_classifier(X, y, backbone, config):
    model = EarlyPredictionClassifier(backbone, config["hidden_size"], NUM_CLASSES)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y)

    train_ds = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    test_ds  = TensorDataset(torch.FloatTensor(X_test),  torch.LongTensor(y_test))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR
    )
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if epoch % 10 == 0:
            print(f"Epoch {epoch} | Loss: {total_loss/len(train_loader):.4f}")

    # ── EVALUATION ────────────────────────────────────────────────────────────
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            preds = model(xb).argmax(dim=1)
            all_preds.extend(preds.numpy())
            all_labels.extend(yb.numpy())

    print("\n── Classification Report ──")
    print(classification_report(all_labels, all_preds))
    print("── Confusion Matrix ──")
    print(confusion_matrix(all_labels, all_preds))

    torch.save(model.state_dict(), "classifier.pt")
    print("✅ Saved classifier.pt")
    return model

# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="X_features.npy")
    parser.add_argument("--labels",   required=True, help="labels.npy — shape (N_clips,)")
    args = parser.parse_args()

    with open("scaler.pkl","rb") as f: scaler = pickle.load(f)
    with open("pca.pkl",   "rb") as f: pca    = pickle.load(f)
    backbone, config = load_backbone()

    X = prepare_clip_sequences(args.features, config, scaler, pca)
    y = np.load(args.labels).astype(int)

    assert len(X) == len(y), f"Mismatch: {len(X)} sequences vs {len(y)} labels"

    print(f"Dataset: {X.shape}, Classes: {np.unique(y)}")
    train_classifier(X, y, backbone, config)
```

---

## TASK 5 — Step 8: Evaluation Script (MPJPE, PCK, Ablation)

**File to create:** `evaluate.py`

This is the core of your deliverable — the benchmarked evaluation that goes in the paper.

```python
# evaluate.py
"""
Step 8: Benchmarked Evaluation
Metrics: MPJPE, PCK, Ablation Study
Outputs: metrics_table.csv, ablation_results.csv

Usage:
    python evaluate.py --data_dir path/to/cleaned_keypoints/
"""

import numpy as np
import pickle
import json
import torch
import torch.nn as nn
import pandas as pd
import os
import argparse
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ── MODEL ────────────────────────────────────────────────────────────────────
class TimeSeriesLSTM(nn.Module):
    def __init__(self, latent_dim, hidden_size, num_layers, pred_horizon):
        super().__init__()
        self.lstm = nn.LSTM(latent_dim, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc   = nn.Linear(hidden_size, latent_dim)
        self.pred_horizon = pred_horizon
        self.latent_dim   = latent_dim

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# ── LOAD ──────────────────────────────────────────────────────────────────────
def load_all():
    with open("config.json") as f:
        config = json.load(f)
    with open("scaler.pkl","rb") as f:
        scaler = pickle.load(f)
    with open("pca.pkl","rb") as f:
        pca = pickle.load(f)
    model = TimeSeriesLSTM(
        config["latent_dim"], config["hidden_size"],
        config["num_layers"], config["pred_horizon"]
    )
    model.load_state_dict(torch.load("model.pt", map_location="cpu"))
    model.eval()
    return config, scaler, pca, model

# ── AUTOREGRESSIVE FORECAST ───────────────────────────────────────────────────
def forecast(latent_seq, model, horizon):
    """
    latent_seq: (seq_len, latent_dim) numpy array
    Returns:    (horizon, latent_dim)
    """
    seq = torch.FloatTensor(latent_seq).unsqueeze(0)
    preds = []
    with torch.no_grad():
        for _ in range(horizon):
            nxt = model(seq)
            preds.append(nxt.squeeze(0).numpy())
            seq = torch.cat([seq[:, 1:, :], nxt.unsqueeze(1)], dim=1)
    return np.array(preds)

# ── METRIC: MPJPE ─────────────────────────────────────────────────────────────
def compute_mpjpe(pred_keypoints, gt_keypoints):
    """
    Mean Per Joint Position Error (mm or normalized units).
    pred/gt shape: (frames, 33, 3)
    Returns: scalar mean MPJPE across all frames and joints.
    """
    diff = pred_keypoints - gt_keypoints           # (frames, 33, 3)
    per_joint_error = np.linalg.norm(diff, axis=2) # (frames, 33)
    return per_joint_error.mean()

def compute_mpjpe_per_joint(pred_keypoints, gt_keypoints):
    """Returns per-joint MPJPE — useful for identifying which joints are hardest."""
    diff = pred_keypoints - gt_keypoints
    return np.linalg.norm(diff, axis=2).mean(axis=0)   # (33,)

# ── METRIC: PCK ───────────────────────────────────────────────────────────────
def compute_pck(pred_keypoints, gt_keypoints, threshold=0.05):
    """
    Percentage of Correct Keypoints within distance threshold.
    threshold: fraction of torso diameter (or fixed value in normalized space)
    Returns: scalar PCK percentage (0-100)
    """
    diff = pred_keypoints - gt_keypoints
    dist = np.linalg.norm(diff, axis=2)             # (frames, 33)
    correct = (dist < threshold).astype(float)
    return correct.mean() * 100.0

# ── METRIC: VELOCITY CONSISTENCY ─────────────────────────────────────────────
def compute_velocity_consistency(pred_keypoints):
    """Measures smoothness of predicted motion (lower = smoother)."""
    vel = np.diff(pred_keypoints, axis=0)
    acc = np.diff(vel, axis=0)
    return np.linalg.norm(acc, axis=2).mean()

# ── EVALUATE ONE CLIP ─────────────────────────────────────────────────────────
def evaluate_clip(data_xyz, config, scaler, pca, model):
    """
    data_xyz: (frames, 33, 3) — full cleaned clip
    Splits into history (first seq_len frames) and ground truth (next pred_horizon frames).
    Returns dict of metrics.
    """
    seq_len = config["seq_len"]
    horizon = config["pred_horizon"]

    if len(data_xyz) < seq_len + horizon:
        return None   # clip too short

    # Take a window from the middle of the clip for robustness
    start = max(0, len(data_xyz) // 2 - seq_len)
    history = data_xyz[start : start + seq_len]        # (40, 33, 3)
    gt      = data_xyz[start + seq_len : start + seq_len + horizon]  # (10, 33, 3)

    # Preprocess history
    flat   = history.reshape(seq_len, -1)
    scaled = scaler.transform(flat)
    latent = pca.transform(scaled)          # (40, 69)

    # Forecast
    pred_latent = forecast(latent, model, horizon)   # (10, 69)

    # Inverse transform
    pred_flat   = pca.inverse_transform(pred_latent)
    pred_unscaled = scaler.inverse_transform(pred_flat)
    pred_xyz    = pred_unscaled.reshape(horizon, 33, 3)

    return {
        "mpjpe":           compute_mpjpe(pred_xyz, gt),
        "pck_5":           compute_pck(pred_xyz, gt, threshold=0.05),
        "pck_10":          compute_pck(pred_xyz, gt, threshold=0.10),
        "velocity_smooth": compute_velocity_consistency(pred_xyz),
        "mpjpe_per_joint": compute_mpjpe_per_joint(pred_xyz, gt)
    }

# ── ABLATION STUDY ────────────────────────────────────────────────────────────
def ablation_study(data_dir, config, scaler, pca, model):
    """
    Tests model performance with different input sequence lengths.
    Baseline: seq_len=40. Ablation: 10, 20, 30 frames.
    """
    files = [f for f in os.listdir(data_dir) if f.endswith("_clean.npy")]
    horizon = config["pred_horizon"]
    results = []

    for test_seq_len in [10, 20, 30, 40]:
        mpjpe_scores = []
        pck_scores   = []

        for fname in files:
            data_xyz = np.load(os.path.join(data_dir, fname))
            if len(data_xyz) < test_seq_len + horizon:
                continue

            start   = max(0, len(data_xyz) // 2 - test_seq_len)
            history = data_xyz[start : start + test_seq_len]
            gt      = data_xyz[start + test_seq_len : start + test_seq_len + horizon]

            # Pad or trim history to config seq_len for model input
            flat   = history.reshape(len(history), -1)
            scaled = scaler.transform(flat)
            latent = pca.transform(scaled)

            # Pad with zeros if shorter than seq_len
            if len(latent) < config["seq_len"]:
                pad = np.zeros((config["seq_len"] - len(latent), config["latent_dim"]))
                latent = np.concatenate([pad, latent], axis=0)
            else:
                latent = latent[-config["seq_len"]:]

            pred_latent   = forecast(latent, model, horizon)
            pred_flat     = pca.inverse_transform(pred_latent)
            pred_unscaled = scaler.inverse_transform(pred_flat)
            pred_xyz      = pred_unscaled.reshape(horizon, 33, 3)

            mpjpe_scores.append(compute_mpjpe(pred_xyz, gt))
            pck_scores.append(compute_pck(pred_xyz, gt, threshold=0.05))

        results.append({
            "input_frames":    test_seq_len,
            "n_clips":         len(mpjpe_scores),
            "mean_mpjpe":      np.mean(mpjpe_scores),
            "std_mpjpe":       np.std(mpjpe_scores),
            "mean_pck_5":      np.mean(pck_scores),
        })
        print(f"  seq_len={test_seq_len} | MPJPE={np.mean(mpjpe_scores):.4f} | PCK@5%={np.mean(pck_scores):.1f}%")

    return pd.DataFrame(results)

# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="Folder with *_clean.npy files")
    args = parser.parse_args()

    config, scaler, pca, model = load_all()

    files = [f for f in os.listdir(args.data_dir) if f.endswith("_clean.npy")]
    print(f"Evaluating on {len(files)} clips...\n")

    all_results = []
    all_per_joint = []

    for fname in files:
        path     = os.path.join(args.data_dir, fname)
        data_xyz = np.load(path)
        result   = evaluate_clip(data_xyz, config, scaler, pca, model)
        if result:
            all_results.append({
                "clip":            fname,
                "mpjpe":           result["mpjpe"],
                "pck_5":           result["pck_5"],
                "pck_10":          result["pck_10"],
                "velocity_smooth": result["velocity_smooth"]
            })
            all_per_joint.append(result["mpjpe_per_joint"])

    df = pd.DataFrame(all_results)
    print("\n── Summary ──────────────────────────────────")
    print(df[["mpjpe","pck_5","pck_10","velocity_smooth"]].describe())

    df.to_csv("metrics_table.csv", index=False)
    print("\n✅ Saved: metrics_table.csv")

    # Per-joint analysis
    per_joint_mean = np.array(all_per_joint).mean(axis=0)
    joint_df = pd.DataFrame({"joint_idx": range(33), "mean_mpjpe": per_joint_mean})
    joint_df.to_csv("per_joint_mpjpe.csv", index=False)
    print("✅ Saved: per_joint_mpjpe.csv")

    # Ablation
    print("\n── Ablation Study (input sequence length) ──")
    ablation_df = ablation_study(args.data_dir, config, scaler, pca, model)
    ablation_df.to_csv("ablation_results.csv", index=False)
    print("✅ Saved: ablation_results.csv")
    print(ablation_df.to_string(index=False))
```

---

## TASK 6 — Step 9: Visualization and Paper Figures

**File to create:** `visualize.py`

All figures your team needs for the paper, generated automatically.

```python
# visualize.py
"""
Step 9: Visualization and paper figures generation.
Outputs all figures to ./figures/ directory.

Figures generated:
  fig1_skeleton_overlay.png    — MediaPipe skeleton on sample frames
  fig2_predicted_vs_gt.png     — Predicted vs ground-truth keypoints (overlay)
  fig3_mpjpe_per_joint.png     — Bar chart: MPJPE per body joint
  fig4_pck_curve.png           — PCK curve across thresholds
  fig5_ablation.png            — Ablation: performance vs input seq length
  fig6_trajectory.png          — Wrist trajectory: predicted vs actual
  fig7_joint_angle_over_time.png — Elbow/knee angle over predicted frames

Usage:
    python visualize.py --data_dir path/to/cleaned_keypoints/
"""

import numpy as np
import pickle
import json
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import os
import argparse

os.makedirs("figures", exist_ok=True)

# ── MEDIAPIPE CONNECTIONS (for skeleton drawing) ──────────────────────────────
POSE_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),
    (9,10),(11,12),(11,13),(13,15),(15,17),(15,19),(17,19),
    (12,14),(14,16),(16,18),(16,20),(18,20),(11,23),(12,24),
    (23,24),(23,25),(25,27),(27,29),(27,31),(29,31),
    (24,26),(26,28),(28,30),(28,32),(30,32)
]

KEY_JOINTS = {
    "L_shoulder":11, "R_shoulder":12,
    "L_elbow":13,    "R_elbow":14,
    "L_wrist":15,    "R_wrist":16,
    "L_hip":23,      "R_hip":24,
    "L_knee":25,     "R_knee":26,
    "L_ankle":27,    "R_ankle":28
}

# ── SHARED UTILITIES ──────────────────────────────────────────────────────────
class TimeSeriesLSTM(nn.Module):
    def __init__(self, latent_dim, hidden_size, num_layers, pred_horizon):
        super().__init__()
        self.lstm = nn.LSTM(latent_dim, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc   = nn.Linear(hidden_size, latent_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

def load_all():
    with open("config.json") as f: config = json.load(f)
    with open("scaler.pkl","rb") as f: scaler = pickle.load(f)
    with open("pca.pkl","rb") as f:   pca    = pickle.load(f)
    model = TimeSeriesLSTM(config["latent_dim"], config["hidden_size"],
                           config["num_layers"], config["pred_horizon"])
    model.load_state_dict(torch.load("model.pt", map_location="cpu"))
    model.eval()
    return config, scaler, pca, model

def get_pred_and_gt(data_xyz, config, scaler, pca, model):
    seq_len = config["seq_len"]
    horizon = config["pred_horizon"]
    start   = max(0, len(data_xyz) // 2 - seq_len)
    history = data_xyz[start : start + seq_len]
    gt      = data_xyz[start + seq_len : start + seq_len + horizon]

    flat    = history.reshape(seq_len, -1)
    latent  = pca.transform(scaler.transform(flat))

    seq = torch.FloatTensor(latent).unsqueeze(0)
    preds_latent = []
    with torch.no_grad():
        for _ in range(horizon):
            nxt = model(seq)
            preds_latent.append(nxt.squeeze(0).numpy())
            seq = torch.cat([seq[:, 1:, :], nxt.unsqueeze(1)], dim=1)

    pred_flat  = scaler.inverse_transform(pca.inverse_transform(np.array(preds_latent)))
    pred_xyz   = pred_flat.reshape(horizon, 33, 3)
    return pred_xyz, gt, history

def draw_skeleton_2d(ax, keypoints_3d, color="blue", alpha=0.8, label=None):
    """Draws 2D skeleton from 3D keypoints (using x, y only)."""
    x = keypoints_3d[:, 0]
    y = -keypoints_3d[:, 1]   # flip y for display
    for i, j in POSE_CONNECTIONS:
        ax.plot([x[i], x[j]], [y[i], y[j]], color=color, alpha=alpha, linewidth=1.5)
    ax.scatter(x, y, color=color, s=20, alpha=alpha, zorder=5)
    if label:
        ax.plot([], [], color=color, label=label)

def compute_angle(a, b, c):
    ba = a - b; bc = c - b
    cos_a = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos_a, -1, 1)))

# ── FIG 2: PREDICTED vs GT SKELETON ──────────────────────────────────────────
def fig_predicted_vs_gt(pred_xyz, gt_xyz, n_frames=5):
    fig, axes = plt.subplots(2, n_frames, figsize=(3 * n_frames, 7))
    fig.suptitle("Predicted vs Ground Truth Pose", fontsize=14, fontweight="bold")

    for i in range(n_frames):
        frame_idx = i * (len(pred_xyz) // n_frames)

        ax_gt = axes[0, i]
        ax_gt.set_title(f"GT Frame +{frame_idx+1}", fontsize=9)
        if frame_idx < len(gt_xyz):
            draw_skeleton_2d(ax_gt, gt_xyz[frame_idx], color="#2196F3")
        ax_gt.set_aspect("equal"); ax_gt.axis("off")

        ax_pr = axes[1, i]
        ax_pr.set_title(f"Pred Frame +{frame_idx+1}", fontsize=9)
        draw_skeleton_2d(ax_pr, pred_xyz[frame_idx], color="#F44336")
        ax_pr.set_aspect("equal"); ax_pr.axis("off")

    axes[0, 0].set_ylabel("Ground Truth", fontsize=10)
    axes[1, 0].set_ylabel("Predicted",    fontsize=10)
    plt.tight_layout()
    plt.savefig("figures/fig2_predicted_vs_gt.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ fig2_predicted_vs_gt.png")

# ── FIG 3: MPJPE PER JOINT ────────────────────────────────────────────────────
def fig_mpjpe_per_joint(per_joint_csv="per_joint_mpjpe.csv"):
    if not os.path.exists(per_joint_csv):
        print(f"⚠️  Skipping fig3: {per_joint_csv} not found. Run evaluate.py first.")
        return

    df = pd.read_csv(per_joint_csv)
    joint_names = [
        "nose","l_eye_in","l_eye","l_eye_out","r_eye_in","r_eye","r_eye_out",
        "l_ear","r_ear","l_mouth","r_mouth",
        "l_shoulder","r_shoulder","l_elbow","r_elbow","l_wrist","r_wrist",
        "l_pinky","r_pinky","l_index","r_index","l_thumb","r_thumb",
        "l_hip","r_hip","l_knee","r_knee","l_ankle","r_ankle",
        "l_heel","r_heel","l_foot","r_foot"
    ]
    df["name"] = joint_names

    # Highlight key joints
    colors = ["#F44336" if n in ["l_wrist","r_wrist","l_elbow","r_elbow"] else "#90CAF9"
              for n in df["name"]]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(df["name"], df["mean_mpjpe"], color=colors)
    ax.set_xlabel("Joint", fontsize=11)
    ax.set_ylabel("Mean MPJPE (normalized)", fontsize=11)
    ax.set_title("Per-Joint Prediction Error", fontsize=13, fontweight="bold")
    plt.xticks(rotation=90, fontsize=7)
    red_patch  = mpatches.Patch(color="#F44336",  label="Key arm joints")
    blue_patch = mpatches.Patch(color="#90CAF9", label="Other joints")
    ax.legend(handles=[red_patch, blue_patch])
    plt.tight_layout()
    plt.savefig("figures/fig3_mpjpe_per_joint.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ fig3_mpjpe_per_joint.png")

# ── FIG 4: PCK CURVE ─────────────────────────────────────────────────────────
def fig_pck_curve(data_dir, config, scaler, pca, model):
    files = [f for f in os.listdir(data_dir) if f.endswith("_clean.npy")]
    thresholds = np.linspace(0.01, 0.20, 30)
    pck_means  = []

    for thresh in thresholds:
        scores = []
        for fname in files[:20]:   # use up to 20 clips for speed
            data_xyz = np.load(os.path.join(data_dir, fname))
            pred, gt, _ = get_pred_and_gt(data_xyz, config, scaler, pca, model)
            if gt is not None and len(gt) > 0:
                diff = pred[:len(gt)] - gt
                dist = np.linalg.norm(diff, axis=2)
                scores.append((dist < thresh).mean() * 100)
        pck_means.append(np.mean(scores))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(thresholds, pck_means, color="#1565C0", linewidth=2)
    ax.fill_between(thresholds, pck_means, alpha=0.15, color="#1565C0")
    ax.axvline(0.05, color="gray", linestyle="--", alpha=0.7, label="Threshold=0.05")
    ax.axvline(0.10, color="gray", linestyle=":",  alpha=0.7, label="Threshold=0.10")
    ax.set_xlabel("Distance Threshold (normalized)", fontsize=11)
    ax.set_ylabel("PCK (%)", fontsize=11)
    ax.set_title("Percentage of Correct Keypoints (PCK) Curve", fontsize=13, fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/fig4_pck_curve.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ fig4_pck_curve.png")

# ── FIG 5: ABLATION ──────────────────────────────────────────────────────────
def fig_ablation(ablation_csv="ablation_results.csv"):
    if not os.path.exists(ablation_csv):
        print(f"⚠️  Skipping fig5: {ablation_csv} not found. Run evaluate.py first.")
        return

    df = pd.read_csv(ablation_csv)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(df["input_frames"], df["mean_mpjpe"], "o-", color="#C62828", linewidth=2, markersize=8)
    ax1.fill_between(df["input_frames"],
                     df["mean_mpjpe"] - df["std_mpjpe"],
                     df["mean_mpjpe"] + df["std_mpjpe"], alpha=0.15, color="#C62828")
    ax1.set_xlabel("Input Sequence Length (frames)"); ax1.set_ylabel("MPJPE")
    ax1.set_title("MPJPE vs Input Length"); ax1.grid(alpha=0.3)

    ax2.plot(df["input_frames"], df["mean_pck_5"], "o-", color="#1B5E20", linewidth=2, markersize=8)
    ax2.set_xlabel("Input Sequence Length (frames)"); ax2.set_ylabel("PCK@5% (%)")
    ax2.set_title("PCK@5% vs Input Length"); ax2.grid(alpha=0.3)

    fig.suptitle("Ablation Study: Effect of Input Sequence Length", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("figures/fig5_ablation.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ fig5_ablation.png")

# ── FIG 6: WRIST TRAJECTORY ───────────────────────────────────────────────────
def fig_trajectory(pred_xyz, gt_xyz):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    joints = {"Right Wrist": 16, "Right Elbow": 14}

    for ax, (name, idx) in zip(axes, joints.items()):
        n = min(len(pred_xyz), len(gt_xyz))
        frames = range(1, n + 1)
        ax.plot(frames, gt_xyz[:n, idx, 0],   label="GT x",   color="#1565C0",  linewidth=2)
        ax.plot(frames, pred_xyz[:n, idx, 0], label="Pred x", color="#1565C0",  linestyle="--", linewidth=2)
        ax.plot(frames, gt_xyz[:n, idx, 1],   label="GT y",   color="#E65100",  linewidth=2)
        ax.plot(frames, pred_xyz[:n, idx, 1], label="Pred y", color="#E65100",  linestyle="--", linewidth=2)
        ax.set_title(f"{name} Trajectory", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Frame"); ax.set_ylabel("Normalized Position")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("figures/fig6_trajectory.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ fig6_trajectory.png")

# ── FIG 7: JOINT ANGLES OVER TIME ────────────────────────────────────────────
def fig_joint_angles(pred_xyz, gt_xyz):
    def angles_over_frames(frames_xyz):
        r_elbow = [compute_angle(f[12], f[14], f[16]) for f in frames_xyz]
        r_knee  = [compute_angle(f[24], f[26], f[28]) for f in frames_xyz]
        return np.array(r_elbow), np.array(r_knee)

    n = min(len(pred_xyz), len(gt_xyz))
    pred_elbow, pred_knee = angles_over_frames(pred_xyz[:n])
    gt_elbow,   gt_knee   = angles_over_frames(gt_xyz[:n])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    frames = range(1, n + 1)

    ax1.plot(frames, gt_elbow,   label="GT",        color="#1565C0", linewidth=2)
    ax1.plot(frames, pred_elbow, label="Predicted", color="#C62828", linestyle="--", linewidth=2)
    ax1.set_title("Right Elbow Angle", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Predicted Frame"); ax1.set_ylabel("Angle (°)")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(frames, gt_knee,   label="GT",        color="#1B5E20", linewidth=2)
    ax2.plot(frames, pred_knee, label="Predicted", color="#C62828", linestyle="--", linewidth=2)
    ax2.set_title("Right Knee Angle", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Predicted Frame"); ax2.set_ylabel("Angle (°)")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("figures/fig7_joint_angle_over_time.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ fig7_joint_angle_over_time.png")

# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="Path to cleaned_keypoints folder")
    args = parser.parse_args()

    config, scaler, pca, model = load_all()

    # Load first valid clip for single-clip figures
    files = [f for f in os.listdir(args.data_dir) if f.endswith("_clean.npy")]
    assert files, "No _clean.npy files found"

    sample_path = os.path.join(args.data_dir, files[0])
    data_xyz    = np.load(sample_path)
    pred_xyz, gt_xyz, _ = get_pred_and_gt(data_xyz, config, scaler, pca, model)

    print(f"\nGenerating figures from: {files[0]}")
    print(f"  pred shape: {pred_xyz.shape} | gt shape: {gt_xyz.shape}\n")

    fig_predicted_vs_gt(pred_xyz, gt_xyz)
    fig_trajectory(pred_xyz, gt_xyz)
    fig_joint_angles(pred_xyz, gt_xyz)
    fig_pck_curve(args.data_dir, config, scaler, pca, model)
    fig_mpjpe_per_joint()   # reads per_joint_mpjpe.csv from evaluate.py
    fig_ablation()          # reads ablation_results.csv from evaluate.py

    print("\n✅ All figures saved to ./figures/")
```

---

## EXECUTION ORDER

Run these commands in order after placing all scripts in the project root:

```bash
# 1. Fix the config bug (edit config.json: set num_layers to 1)

# 2. (Optional) Retrain the model from scratch
python train.py
# Requires: X_features.npy in project root

# 3. Test inference on a single clip
python predict.py --input path/to/cleaned_keypoints/tf_001_clean.npy --output predictions.npy

# 4. Run full evaluation → produces metrics_table.csv, ablation_results.csv, per_joint_mpjpe.csv
python evaluate.py --data_dir path/to/cleaned_keypoints/

# 5. Generate all paper figures → saved to ./figures/
python visualize.py --data_dir path/to/cleaned_keypoints/

# 6. (Step 7) Train classifier — requires a labels.npy file
# labels.npy: shape (N_clips,) where each value = class (0=poor, 1=good, etc.)
python classifier.py --features X_features.npy --labels labels.npy
```

---

## DELIVERABLES CHECKLIST

| File | What it is | Status |
|---|---|---|
| `config.json` | Fixed (num_layers=1) | ✏️ Fix needed |
| `train.py` | Full training pipeline | 🆕 Create |
| `predict.py` | End-to-end inference | 🆕 Create |
| `evaluate.py` | MPJPE, PCK, ablation | 🆕 Create |
| `classifier.py` | Early prediction classifier (Step 7) | 🆕 Create |
| `visualize.py` | All paper figures (Step 9) | 🆕 Create |
| `metrics_table.csv` | Per-clip evaluation results | Generated by evaluate.py |
| `per_joint_mpjpe.csv` | Per-joint error breakdown | Generated by evaluate.py |
| `ablation_results.csv` | Ablation study results | Generated by evaluate.py |
| `figures/` | All 7 paper figures (PNG) | Generated by visualize.py |

---

## PAPER WRITING RESPONSIBILITIES (from diagram)

You (Member C) write **sections 5–6: Results and Conclusion**.

Suggested structure for your sections:

**Section 5 — Results**
- 5.1 Quantitative Results (metrics_table.csv — MPJPE, PCK)
- 5.2 Per-Joint Analysis (fig3)
- 5.3 Ablation Study (fig5 — effect of input length)
- 5.4 Qualitative Results (fig2, fig6, fig7 — skeleton and trajectory plots)
- 5.5 Early Classifier Performance (accuracy, confusion matrix from classifier.py)

**Section 6 — Conclusion**
- Summary of what was achieved
- Limitations (single-layer LSTM, no temporal attention, fixed 40-frame window)
- Future work (multi-task learning, attention LSTM, real-time deployment)
