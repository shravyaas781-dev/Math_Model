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
    "nose": 0, "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26
}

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

def forecast(latent_seq, model, horizon):
    seq = torch.FloatTensor(latent_seq).unsqueeze(0)
    preds = []
    with torch.no_grad():
        for _ in range(horizon):
            nxt = model(seq)
            preds.append(nxt.squeeze(0).numpy())
            seq = torch.cat([seq[:, 1:, :], nxt.unsqueeze(1)], dim=1)
    return np.array(preds)

# ── FIGURE 1: Skeleton Overlay ────────────────────────────────────────────────
def fig1_skeleton_overlay(data_xyz):
    """Draw skeleton on 3 sample frames"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    frames_to_show = [0, len(data_xyz)//2, len(data_xyz)-1]
    
    for ax, frame_idx in zip(axes, frames_to_show):
        keypoints = data_xyz[frame_idx]
        
        # Draw connections
        for (i, j) in POSE_CONNECTIONS:
            if i < len(keypoints) and j < len(keypoints):
                ax.plot([keypoints[i,0], keypoints[j,0]], 
                       [keypoints[i,1], keypoints[j,1]], 'b-', linewidth=2)
        
        # Draw keypoints
        ax.scatter(keypoints[:,0], keypoints[:,1], c='red', s=30, zorder=5)
        ax.set_title(f"Frame {frame_idx}")
        ax.set_aspect('equal')
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("figures/fig1_skeleton_overlay.png", dpi=150)
    plt.close()
    print("✅ Saved: fig1_skeleton_overlay.png")

# ── FIGURE 2: Predicted vs Ground Truth ───────────────────────────────────────
def fig2_predicted_vs_gt(pred_xyz, gt_xyz):
    """Overlay predicted and ground truth skeletons"""
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()
    
    for i in range(min(10, len(pred_xyz))):
        ax = axes[i]
        
        # Ground truth in blue
        for (a, b) in POSE_CONNECTIONS:
            if a < 33 and b < 33:
                ax.plot([gt_xyz[i,a,0], gt_xyz[i,b,0]], 
                       [gt_xyz[i,a,1], gt_xyz[i,b,1]], 'b-', linewidth=2, alpha=0.6, label='GT' if (a,b)==(0,1) else '')
        
        # Predicted in red
        for (a, b) in POSE_CONNECTIONS:
            if a < 33 and b < 33:
                ax.plot([pred_xyz[i,a,0], pred_xyz[i,b,0]], 
                       [pred_xyz[i,a,1], pred_xyz[i,b,1]], 'r--', linewidth=2, alpha=0.6, label='Pred' if (a,b)==(0,1) else '')
        
        ax.set_title(f"Frame {i+1}")
        ax.set_aspect('equal')
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend()
    
    plt.tight_layout()
    plt.savefig("figures/fig2_predicted_vs_gt.png", dpi=150)
    plt.close()
    print("✅ Saved: fig2_predicted_vs_gt.png")

# ── FIGURE 3: MPJPE Per Joint ─────────────────────────────────────────────────
def fig3_mpjpe_per_joint():
    """Bar chart of per-joint MPJPE"""
    if not os.path.exists("per_joint_mpjpe.csv"):
        print("⚠️  per_joint_mpjpe.csv not found. Run evaluate.py first.")
        return
    
    df = pd.read_csv("per_joint_mpjpe.csv")
    
    plt.figure(figsize=(14, 6))
    plt.bar(df["joint_idx"], df["mean_mpjpe"], color='steelblue', edgecolor='black')
    plt.xlabel("Joint Index", fontsize=12)
    plt.ylabel("Mean MPJPE", fontsize=12)
    plt.title("Mean Per-Joint Position Error (MPJPE) by Body Landmark", fontsize=14)
    plt.xticks(range(0, 33, 2))
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/fig3_mpjpe_per_joint.png", dpi=150)
    plt.close()
    print("✅ Saved: fig3_mpjpe_per_joint.png")

# ── FIGURE 4: PCK Curve ───────────────────────────────────────────────────────
def fig4_pck_curve(pred_xyz, gt_xyz):
    """PCK curve across different thresholds"""
    thresholds = np.linspace(0.01, 0.20, 20)
    pck_values = []
    
    for thresh in thresholds:
        diff = pred_xyz - gt_xyz
        dist = np.linalg.norm(diff, axis=2)
        correct = (dist < thresh).astype(float)
        pck_values.append(correct.mean() * 100.0)
    
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, pck_values, 'o-', linewidth=2, markersize=6, color='darkgreen')
    plt.xlabel("Distance Threshold", fontsize=12)
    plt.ylabel("PCK (%)", fontsize=12)
    plt.title("Percentage of Correct Keypoints (PCK) vs Threshold", fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/fig4_pck_curve.png", dpi=150)
    plt.close()
    print("✅ Saved: fig4_pck_curve.png")

# ── FIGURE 5: Ablation Study ──────────────────────────────────────────────────
def fig5_ablation():
    """Plot ablation results"""
    if not os.path.exists("ablation_results.csv"):
        print("⚠️  ablation_results.csv not found. Run evaluate.py first.")
        return
    
    df = pd.read_csv("ablation_results.csv")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # MPJPE vs input frames
    ax1.plot(df["input_frames"], df["mean_mpjpe"], 'o-', linewidth=2, markersize=8, color='crimson')
    ax1.fill_between(df["input_frames"], 
                      df["mean_mpjpe"] - df["std_mpjpe"],
                      df["mean_mpjpe"] + df["std_mpjpe"], alpha=0.2, color='crimson')
    ax1.set_xlabel("Input Sequence Length (frames)", fontsize=12)
    ax1.set_ylabel("Mean MPJPE", fontsize=12)
    ax1.set_title("Ablation: MPJPE vs Input Length", fontsize=13)
    ax1.grid(True, alpha=0.3)
    
    # PCK vs input frames
    ax2.plot(df["input_frames"], df["mean_pck_5"], 'o-', linewidth=2, markersize=8, color='navy')
    ax2.set_xlabel("Input Sequence Length (frames)", fontsize=12)
    ax2.set_ylabel("PCK@5% (%)", fontsize=12)
    ax2.set_title("Ablation: PCK@5% vs Input Length", fontsize=13)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("figures/fig5_ablation.png", dpi=150)
    plt.close()
    print("✅ Saved: fig5_ablation.png")

# ── FIGURE 6: Wrist Trajectory ────────────────────────────────────────────────
def fig6_trajectory(pred_xyz, gt_xyz):
    """Plot wrist trajectory over time"""
    right_wrist_idx = KEY_JOINTS["right_wrist"]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # X-Y plane
    ax1.plot(gt_xyz[:, right_wrist_idx, 0], gt_xyz[:, right_wrist_idx, 1], 
             'o-', label='Ground Truth', linewidth=2, markersize=6, color='blue')
    ax1.plot(pred_xyz[:, right_wrist_idx, 0], pred_xyz[:, right_wrist_idx, 1], 
             's--', label='Predicted', linewidth=2, markersize=6, color='red')
    ax1.set_xlabel("X Position", fontsize=12)
    ax1.set_ylabel("Y Position", fontsize=12)
    ax1.set_title("Right Wrist Trajectory (X-Y Plane)", fontsize=13)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.invert_yaxis()
    
    # Time series
    frames = np.arange(len(pred_xyz))
    ax2.plot(frames, gt_xyz[:, right_wrist_idx, 0], 'o-', label='GT X', color='blue')
    ax2.plot(frames, pred_xyz[:, right_wrist_idx, 0], 's--', label='Pred X', color='red')
    ax2.set_xlabel("Frame", fontsize=12)
    ax2.set_ylabel("X Position", fontsize=12)
    ax2.set_title("Right Wrist X Position Over Time", fontsize=13)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("figures/fig6_trajectory.png", dpi=150)
    plt.close()
    print("✅ Saved: fig6_trajectory.png")

# ── FIGURE 7: Joint Angles Over Time ──────────────────────────────────────────
def compute_angle(p1, p2, p3):
    """Compute angle at p2 formed by p1-p2-p3"""
    v1 = p1 - p2
    v2 = p3 - p2
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))

def fig7_joint_angles(pred_xyz, gt_xyz):
    """Plot elbow angle over predicted frames"""
    # Right elbow angle: shoulder-elbow-wrist
    shoulder_idx = KEY_JOINTS["right_shoulder"]
    elbow_idx = KEY_JOINTS["right_elbow"]
    wrist_idx = KEY_JOINTS["right_wrist"]
    
    gt_angles = []
    pred_angles = []
    
    for i in range(len(pred_xyz)):
        gt_angle = compute_angle(
            gt_xyz[i, shoulder_idx], gt_xyz[i, elbow_idx], gt_xyz[i, wrist_idx]
        )
        pred_angle = compute_angle(
            pred_xyz[i, shoulder_idx], pred_xyz[i, elbow_idx], pred_xyz[i, wrist_idx]
        )
        gt_angles.append(gt_angle)
        pred_angles.append(pred_angle)
    
    plt.figure(figsize=(12, 6))
    frames = np.arange(len(pred_xyz))
    plt.plot(frames, gt_angles, 'o-', label='Ground Truth', linewidth=2, markersize=6, color='blue')
    plt.plot(frames, pred_angles, 's--', label='Predicted', linewidth=2, markersize=6, color='red')
    plt.xlabel("Frame", fontsize=12)
    plt.ylabel("Elbow Angle (degrees)", fontsize=12)
    plt.title("Right Elbow Angle Over Predicted Frames", fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/fig7_joint_angle_over_time.png", dpi=150)
    plt.close()
    print("✅ Saved: fig7_joint_angle_over_time.png")

# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="Folder with *_clean.npy files")
    args = parser.parse_args()

    config, scaler, pca, model = load_all()

    # Load a sample clip
    files = [f for f in os.listdir(args.data_dir) if f.endswith("_clean.npy")]
    if not files:
        print("No _clean.npy files found!")
        exit(1)
    
    sample_file = files[0]
    data_xyz = np.load(os.path.join(args.data_dir, sample_file))
    print(f"Using sample: {sample_file}, shape: {data_xyz.shape}")

    # Generate prediction
    seq_len = config["seq_len"]
    horizon = config["pred_horizon"]
    
    if len(data_xyz) < seq_len + horizon:
        print("Sample clip too short!")
        exit(1)
    
    start = len(data_xyz) // 2 - seq_len
    history = data_xyz[start : start + seq_len]
    gt = data_xyz[start + seq_len : start + seq_len + horizon]
    
    # Preprocess and predict
    flat = history.reshape(seq_len, -1)
    scaled = scaler.transform(flat)
    latent = pca.transform(scaled)
    
    pred_latent = forecast(latent, model, horizon)
    pred_flat = pca.inverse_transform(pred_latent)
    pred_unscaled = scaler.inverse_transform(pred_flat)
    pred_xyz = pred_unscaled.reshape(horizon, 33, 3)
    
    print("\nGenerating figures...")
    fig1_skeleton_overlay(data_xyz)
    fig2_predicted_vs_gt(pred_xyz, gt)
    fig3_mpjpe_per_joint()
    fig4_pck_curve(pred_xyz, gt)
    fig5_ablation()
    fig6_trajectory(pred_xyz, gt)
    fig7_joint_angles(pred_xyz, gt)
    
    print("\n✅ All figures generated in ./figures/")
