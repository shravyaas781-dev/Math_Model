# Quick Start Guide
## Tennis Forehand Motion Prediction Project

## Prerequisites

```bash
pip install torch scikit-learn numpy==1.26.4 opencv-python==4.8.1.78 mediapipe==0.10.20 matplotlib pandas
```

## Workflow

### 1. Process Videos → Extract Keypoints

Use the Jupyter notebooks to process your tennis videos:

**Single video:**
```bash
# Open mm_annotation_single_clip.ipynb
# Upload your video
# Run all cells
# Output: video_keypoints.npy
```

**Batch processing:**
```bash
# Open mm_final.ipynb
# Set video_folder path
# Run all cells
# Outputs: 
#   - keypoints/*.npy (raw keypoints)
#   - cleaned_keypoints/*_clean.npy (preprocessed)
#   - X_features.npy (training data)
```

### 2. Train Model (Optional - model.pt already exists)

```bash
python train.py
```

This will:
- Load X_features.npy
- Apply StandardScaler and PCA
- Train LSTM model
- Save model.pt, pca.pkl, scaler.pkl, config.json

### 3. Make Predictions

```bash
python predict.py --input path/to/clip_clean.npy --output predictions.npy
```

Output: predictions.npy with shape (10, 33, 3) - 10 predicted frames

### 4. Evaluate Model Performance

```bash
python evaluate.py --data_dir path/to/cleaned_keypoints/
```

Outputs:
- `metrics_table.csv` - Per-clip MPJPE, PCK, velocity scores
- `per_joint_mpjpe.csv` - Error breakdown by body joint
- `ablation_results.csv` - Performance vs input sequence length

### 5. Generate Visualizations

```bash
python visualize.py --data_dir path/to/cleaned_keypoints/
```

Creates 7 figures in `./figures/`:
- fig1_skeleton_overlay.png
- fig2_predicted_vs_gt.png
- fig3_mpjpe_per_joint.png
- fig4_pck_curve.png
- fig5_ablation.png
- fig6_trajectory.png
- fig7_joint_angle_over_time.png

### 6. Train Classifier (Optional - requires labels)

```bash
# First, create labels.npy with shape (N_clips,)
# Each value is a class: 0=poor_form, 1=good_form, etc.

python classifier.py --features X_features.npy --labels labels.npy
```

Output: classifier.pt + classification report

## File Formats

### Input Files

**video_keypoints.npy**
- Shape: (frames, 33, 4)
- 33 MediaPipe landmarks
- 4 values per landmark: x, y, z, visibility

**clip_clean.npy**
- Shape: (frames, 33, 3)
- Cleaned and hip-normalized keypoints
- 3 values per landmark: x, y, z

**X_features.npy**
- Shape: (total_frames, 301)
- 301 = 99 positions + 99 velocities + 99 accelerations + 4 joint angles
- Used for training

**labels.npy** (optional, for classifier)
- Shape: (N_clips,)
- Integer class labels for each clip

### Output Files

**predictions.npy**
- Shape: (10, 33, 3)
- 10 predicted frames
- 33 landmarks with x, y, z coordinates

**metrics_table.csv**
```csv
clip,mpjpe,pck_5,pck_10,velocity_smooth
tf_001_clean.npy,0.0234,87.3,94.2,0.0012
...
```

**per_joint_mpjpe.csv**
```csv
joint_idx,mean_mpjpe
0,0.0156
1,0.0189
...
```

**ablation_results.csv**
```csv
input_frames,n_clips,mean_mpjpe,std_mpjpe,mean_pck_5
10,36,0.0456,0.0123,72.3
20,36,0.0312,0.0098,81.5
30,36,0.0267,0.0087,85.2
40,36,0.0234,0.0076,87.3
```

## Common Issues

### Issue: "RuntimeError: size mismatch"
**Solution**: Make sure config.json has `"num_layers": 1` (not 2)

### Issue: "File not found: X_features.npy"
**Solution**: Run mm_final.ipynb first to generate training data

### Issue: "Clip too short"
**Solution**: Clips need at least 50 frames (40 input + 10 prediction)

### Issue: "labels.npy shape mismatch"
**Solution**: Number of labels must match number of clips in X_features.npy

### Issue: "per_joint_mpjpe.csv not found" when running visualize.py
**Solution**: Run evaluate.py first to generate the CSV files

## Testing the Installation

Quick test to verify everything works:

```bash
# 1. Test model loading
python load_model.py

# 2. Test model inspection
python inspect_model.py

# 3. Test prediction (requires a _clean.npy file)
python predict.py --input path/to/any_clean.npy --output test_pred.npy

# 4. Check output
python -c "import numpy as np; print(np.load('test_pred.npy').shape)"
# Should print: (10, 33, 3)
```

## Directory Structure After Running

```
Math_Model/
├── config.json
├── model.pt
├── pca.pkl
├── scaler.pkl
├── *.py scripts
├── *.ipynb notebooks
├── *.md documentation
│
├── predictions.npy              # From predict.py
├── metrics_table.csv            # From evaluate.py
├── per_joint_mpjpe.csv          # From evaluate.py
├── ablation_results.csv         # From evaluate.py
├── classifier.pt                # From classifier.py (optional)
│
└── figures/                     # From visualize.py
    ├── fig1_skeleton_overlay.png
    ├── fig2_predicted_vs_gt.png
    ├── fig3_mpjpe_per_joint.png
    ├── fig4_pck_curve.png
    ├── fig5_ablation.png
    ├── fig6_trajectory.png
    └── fig7_joint_angle_over_time.png
```

## Next Steps

1. Run evaluate.py on your test set
2. Run visualize.py to generate figures
3. Analyze results in the CSV files
4. Use figures in your paper/presentation
5. (Optional) Train classifier if you have labeled data

## Support

For issues or questions:
1. Check PROJECT_COMPLETION_SUMMARY.md for detailed documentation
2. Check README.md for technical details
3. Review member_c_implementation_plan.md for implementation context
