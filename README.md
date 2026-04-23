# Tennis Forehand Motion Prediction Model

An LSTM-based deep learning model for predicting tennis forehand motion sequences using pose estimation and time series forecasting. The model analyzes body keypoints extracted from video footage to predict future player movements.

## Project Structure

```
.
├── config.json                        # Model configuration parameters
├── model.pt                           # Trained PyTorch LSTM model state dictionary
├── pca.pkl                            # PCA transformer (99 → 69 dimensions)
├── scaler.pkl                         # StandardScaler for data normalization
├── mm_annotation_single_clip.ipynb    # Single video pose extraction notebook
├── mm_final.ipynb                     # Batch video processing pipeline
├── load_model.py                      # Script to load and test the model
├── inspect_model.py                   # Script to inspect model components
└── README.md                          # This file
```

## Project Overview

This project analyzes tennis forehand technique by:

1. **Video Processing**: Extracting 33 body keypoints (x, y, z coordinates) from tennis forehand videos using MediaPipe Pose
2. **Data Preprocessing**: Cleaning, normalizing, and reducing dimensionality of pose data
3. **Motion Prediction**: Using an LSTM neural network to predict future player movements based on historical motion sequences

The model takes 40 frames of pose data and predicts the next 10 frames, enabling motion analysis and technique evaluation.

## Model Architecture

The model is a single-layer LSTM network with the following specifications:

- **Architecture**: LSTM + Fully Connected Layer
- **Input Shape**: (batch_size, 40, 69)
  - 40 time steps (sequence length)
  - 69 features (after PCA reduction)
- **Output Shape**: (batch_size, 69)
  - Single-step prediction in latent space
- **Hidden Size**: 128 LSTM units
- **Total Parameters**: 110,789

### Architecture Details

```
TimeSeriesLSTM(
  (lstm): LSTM(69, 128, batch_first=True)
  (fc): Linear(in_features=128, out_features=69, bias=True)
)
```

The model uses:
1. LSTM layer to process sequential data
2. Fully connected layer to map hidden state to output prediction
3. Autoregressive approach for multi-step forecasting (10-step horizon)

## Configuration Parameters

From `config.json`:

```json
{
    "latent_dim": 69,        // PCA-reduced feature dimension
    "seq_len": 40,           // Input sequence length
    "pred_horizon": 10,      // Number of steps to forecast
    "hidden_size": 128,      // LSTM hidden units
    "num_layers": 2          // Config parameter (model uses 1 layer)
}
```

## Components

### Jupyter Notebooks

#### mm_annotation_single_clip.ipynb
Processes a single tennis video to extract pose keypoints:
- Uses MediaPipe Pose (model_complexity=1) for landmark detection
- Extracts 33 body landmarks per frame (x, y, z, visibility)
- Saves keypoints as .npy files
- Visualizes skeleton overlay on sample frames

#### mm_final.ipynb
Complete batch processing pipeline for multiple videos:
- Batch processes all tennis forehand videos in a folder
- Extracts pose keypoints using MediaPipe
- Cleans data (removes visibility, fills missing values)
- Normalizes keypoints relative to hip center
- Reduces from 99 features (33 landmarks × 3 coords) to 69 dimensions using PCA
- Prepares data for LSTM training

### Model Files

#### Model (`model.pt`)
PyTorch state dictionary containing trained LSTM weights:
- `lstm.weight_ih_l0`, `lstm.weight_hh_l0` - LSTM input and hidden weights
- `lstm.bias_ih_l0`, `lstm.bias_hh_l0` - LSTM biases
- `fc.weight`, `fc.bias` - Fully connected layer parameters

#### PCA Transformer (`pca.pkl`)
Scikit-learn PCA object that reduces pose data from 99 dimensions (33 keypoints × 3 coordinates) to 69 principal components, preserving the most important motion patterns.

#### Scaler (`scaler.pkl`)
StandardScaler for normalizing pose data before PCA transformation and model input.

## Complete Workflow

### 1. Video to Keypoints Extraction

```python
# Using mm_annotation_single_clip.ipynb or mm_final.ipynb
import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Process video
cap = cv2.VideoCapture('tennis_video.mp4')
all_keypoints = []

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)
    
    if results.pose_landmarks:
        frame_keypoints = []
        for landmark in results.pose_landmarks.landmark:
            frame_keypoints.append([
                landmark.x, landmark.y, landmark.z, landmark.visibility
            ])
        all_keypoints.append(np.array(frame_keypoints))

# Save keypoints
np.save('video_keypoints.npy', np.array(all_keypoints))
```

### 2. Data Preprocessing

```python
# Load raw keypoints
data = np.load('video_keypoints.npy')  # Shape: (frames, 33, 4)

# Remove visibility column
data_xyz = data[:, :, :3]  # Shape: (frames, 33, 3)

# Fill missing values (forward fill)
for i in range(1, len(data_xyz)):
    mask = data_xyz[i] == 0
    data_xyz[i][mask] = data_xyz[i-1][mask]

# Normalize relative to hip center
normalized_data = []
for frame in data_xyz:
    left_hip = frame[23]
    right_hip = frame[24]
    hip_center = (left_hip + right_hip) / 2
    normalized_frame = frame - hip_center
    normalized_data.append(normalized_frame)

normalized_data = np.array(normalized_data)  # Shape: (frames, 33, 3)

# Flatten for PCA
flattened = normalized_data.reshape(len(normalized_data), -1)  # (frames, 99)
```

### 3. Loading the Model

```python
import json
import torch
import torch.nn as nn

# Load configuration
with open('config.json', 'r') as f:
    config = json.load(f)

# Define model architecture
class TimeSeriesLSTM(nn.Module):
    def __init__(self, latent_dim, hidden_size, pred_horizon):
        super(TimeSeriesLSTM, self).__init__()
        self.hidden_size = hidden_size
        
        self.lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )
        
        self.fc = nn.Linear(hidden_size, latent_dim)
        self.pred_horizon = pred_horizon
        self.latent_dim = latent_dim
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        output = self.fc(last_output)
        return output

# Initialize and load model
model = TimeSeriesLSTM(
    latent_dim=config['latent_dim'],
    hidden_size=config['hidden_size'],
    pred_horizon=config['pred_horizon']
)

state_dict = torch.load('model.pt', map_location=torch.device('cpu'))
model.load_state_dict(state_dict)
model.eval()
```

### 4. Making Predictions

```python
import pickle
import numpy as np

# Load preprocessing components
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('pca.pkl', 'rb') as f:
    pca = pickle.load(f)

# Prepare your tennis video pose data
# your_data shape: (n_frames, 99) - flattened normalized keypoints

# Preprocess
scaled_data = scaler.transform(your_data)
reduced_data = pca.transform(scaled_data)  # (n_frames, 69)

# Reshape for LSTM input: (batch_size, seq_len, features)
input_sequence = torch.FloatTensor(reduced_data[-40:]).unsqueeze(0)

# Single-step prediction
with torch.no_grad():
    prediction = model(input_sequence)

# For multi-step forecasting (10 frames ahead)
predictions = []
current_seq = input_sequence.clone()

for _ in range(10):  # pred_horizon from config
    with torch.no_grad():
        next_step = model(current_seq)
    predictions.append(next_step)
    
    # Update sequence: remove first step, append prediction
    current_seq = torch.cat([current_seq[:, 1:, :], next_step.unsqueeze(1)], dim=1)

# Convert back to original space
predictions_array = torch.stack(predictions).squeeze().numpy()
predictions_original = pca.inverse_transform(predictions_array)
predictions_original = scaler.inverse_transform(predictions_original)

# Reshape back to keypoint format
predicted_keypoints = predictions_original.reshape(-1, 33, 3)
```

## Quick Start

### Process Tennis Videos

```bash
# Open mm_final.ipynb in Jupyter/Colab
# Set your video folder path
# Run all cells to extract and preprocess keypoints
```

### Test the Model

```bash
# Inspect model components
python inspect_model.py

# Load and test the model
python load_model.py
```

## Requirements

```
# Core dependencies
torch>=1.9.0
scikit-learn>=0.24.0
numpy==1.26.4

# For video processing (notebooks)
opencv-python==4.8.1.78
mediapipe==0.10.20
matplotlib
```

Install dependencies:
```bash
pip install torch scikit-learn numpy==1.26.4 opencv-python==4.8.1.78 mediapipe==0.10.20 matplotlib
```

## Model Workflow

1. **Video Input**: Tennis forehand video clips
2. **Pose Extraction**: MediaPipe extracts 33 body landmarks per frame
3. **Data Cleaning**: Remove visibility, fill missing values, normalize to hip center
4. **Dimensionality Reduction**: PCA reduces 99 features to 69 dimensions
5. **Sequence Creation**: Create sliding windows of 40 frames
6. **LSTM Prediction**: Model predicts next frame in latent space
7. **Multi-step Forecasting**: Autoregressive prediction for 10 frames ahead
8. **Reconstruction**: Inverse PCA and scaling to get predicted keypoints

## Data Format

- **Raw keypoints**: (frames, 33, 4) - 33 landmarks with x, y, z, visibility
- **Cleaned keypoints**: (frames, 33, 3) - normalized x, y, z coordinates
- **Flattened**: (frames, 99) - ready for PCA
- **PCA reduced**: (frames, 69) - latent representation
- **Model input**: (batch, 40, 69) - sequence of 40 frames
- **Model output**: (batch, 69) - predicted next frame

## MediaPipe Pose Landmarks

The model uses 33 body landmarks including:
- Face (nose, eyes, ears, mouth)
- Upper body (shoulders, elbows, wrists, hands)
- Lower body (hips, knees, ankles, feet)

Key landmarks for tennis analysis:
- Landmarks 23, 24: Left/right hip (used for normalization)
- Landmarks 11, 12: Shoulders
- Landmarks 13, 14: Elbows
- Landmarks 15, 16: Wrists

## Notes

- The model predicts one frame at a time in the 69-dimensional latent space
- For 10-frame forecasting, use autoregressive prediction (feed predictions back as input)
- Input sequences must be exactly 40 frames
- Data must be preprocessed: cleaned, normalized to hip center, scaled, and PCA-transformed
- Model is trained for CPU inference
- Designed specifically for tennis forehand motion analysis
- Works best with clear, unobstructed views of the player

## Use Cases

- Tennis technique analysis and coaching
- Motion prediction for sports analytics
- Biomechanical analysis of forehand strokes
- Automated technique evaluation
- Training feedback systems
