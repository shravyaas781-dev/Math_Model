import json
import torch
import torch.nn as nn

# Load configuration
with open('config.json', 'r') as f:
    config = json.load(f)

# Define the model architecture based on state dict keys
class TimeSeriesLSTM(nn.Module):
    def __init__(self, latent_dim, hidden_size, pred_horizon):
        super(TimeSeriesLSTM, self).__init__()
        self.hidden_size = hidden_size
        
        # LSTM layer (single layer based on state dict)
        self.lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )
        
        # Fully connected output layer
        self.fc = nn.Linear(hidden_size, latent_dim)
        
        self.pred_horizon = pred_horizon
        self.latent_dim = latent_dim
    
    def forward(self, x):
        # x shape: (batch, seq_len, latent_dim)
        lstm_out, _ = self.lstm(x)
        
        # Take the last output
        last_output = lstm_out[:, -1, :]
        
        # Predict next step
        output = self.fc(last_output)
        
        return output

# Initialize model
model = TimeSeriesLSTM(
    latent_dim=config['latent_dim'],
    hidden_size=config['hidden_size'],
    pred_horizon=config['pred_horizon']
)

# Load weights
state_dict = torch.load('model.pt', map_location=torch.device('cpu'))
model.load_state_dict(state_dict)
model.eval()

print("Model loaded successfully!")
print(f"\nModel architecture:")
print(model)

print(f"\nModel summary:")
print(f"  Input: (batch_size, {config['seq_len']}, {config['latent_dim']})")
print(f"  Output: (batch_size, {config['latent_dim']}) - single step prediction")

total_params = sum(p.numel() for p in model.parameters())
print(f"  Total parameters: {total_params:,}")

# Test with dummy data
print("\n" + "="*50)
print("Testing with dummy data...")
dummy_input = torch.randn(1, config['seq_len'], config['latent_dim'])
with torch.no_grad():
    output = model(dummy_input)
print(f"Input shape: {dummy_input.shape}")
print(f"Output shape: {output.shape}")
print("✓ Model runs successfully!")
