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
