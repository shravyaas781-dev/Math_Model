import json
import torch
import pickle

print("=" * 50)
print("MODEL INSPECTION")
print("=" * 50)

# Load configuration
print("\n1. Configuration:")
with open('config.json', 'r') as f:
    config = json.load(f)
    for key, value in config.items():
        print(f"   {key}: {value}")

# Load and inspect scaler
print("\n2. Scaler:")
try:
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
        print(f"   Type: {type(scaler).__name__}")
        if hasattr(scaler, 'n_features_in_'):
            print(f"   Features: {scaler.n_features_in_}")
        if hasattr(scaler, 'mean_'):
            print(f"   Mean shape: {scaler.mean_.shape}")
        if hasattr(scaler, 'scale_'):
            print(f"   Scale shape: {scaler.scale_.shape}")
except Exception as e:
    print(f"   Error: {e}")

# Load and inspect PCA
print("\n3. PCA:")
try:
    with open('pca.pkl', 'rb') as f:
        pca = pickle.load(f)
        print(f"   Type: {type(pca).__name__}")
        if hasattr(pca, 'n_components_'):
            print(f"   Components: {pca.n_components_}")
        if hasattr(pca, 'n_features_in_'):
            print(f"   Input features: {pca.n_features_in_}")
        if hasattr(pca, 'explained_variance_ratio_'):
            print(f"   Explained variance: {sum(pca.explained_variance_ratio_):.2%}")
except Exception as e:
    print(f"   Error: {e}")

# Load and inspect model
print("\n4. Model:")
try:
    model = torch.load('model.pt', map_location=torch.device('cpu'))
    print(f"   Type: {type(model).__name__}")
    
    if isinstance(model, dict):
        print("   Model is a state dict. Keys:")
        for key in list(model.keys())[:10]:
            print(f"      - {key}")
        if len(model.keys()) > 10:
            print(f"      ... and {len(model.keys()) - 10} more")
    else:
        print(f"   Model architecture:\n{model}")
        
        # Count parameters
        if hasattr(model, 'parameters'):
            total_params = sum(p.numel() for p in model.parameters())
            print(f"\n   Total parameters: {total_params:,}")
            
except Exception as e:
    print(f"   Error: {e}")

print("\n" + "=" * 50)
