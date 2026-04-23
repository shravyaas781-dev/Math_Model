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
