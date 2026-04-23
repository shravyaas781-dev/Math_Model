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
