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
