import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import json
import os
import logging
from typing import Tuple

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
SEQ_LENGTH = 48
FORECAST_HORIZON = 24

def generate_synthetic_data(region: str, base_intensity: float, days: int = 365) -> np.ndarray:
    """Generates synthetic hourly carbon data that simulates real patterns."""
    hours = days * 24
    time = np.arange(hours)
    
    # Daily cycle: lowest at noon (12), highest at night
    daily_cycle = -np.cos((time - 12) * 2 * np.pi / 24) * 0.3 * base_intensity
    
    # Weekly pattern: slightly lower on weekends
    day_of_week = (time // 24) % 7
    weekend_effect = np.where(day_of_week >= 5, -0.1 * base_intensity, 0)
    
    # Seasonal variation: summer (middle of the year) has more solar (lower intensity)
    seasonal_cycle = -np.cos(time * 2 * np.pi / (365 * 24)) * 0.15 * base_intensity
    
    # Random noise: ±15% variation
    noise = np.random.normal(0, 0.15 * base_intensity, hours)
    
    data = base_intensity + daily_cycle + weekend_effect + seasonal_cycle + noise
    
    # Ensure no negative carbon intensity
    data = np.clip(data, a_min=1.0, a_max=None)
    return data

def create_sequences(data: np.ndarray, seq_length: int = 48, forecast_horizon: int = 24) -> Tuple[np.ndarray, np.ndarray]:
    """Create input sequences (past 48 hours) and targets (next 24 hours)."""
    X, y = [], []
    for i in range(len(data) - seq_length - forecast_horizon + 1):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length:i + seq_length + forecast_horizon])
    return np.array(X)[..., np.newaxis], np.array(y)

class CarbonLSTM(nn.Module):
    def __init__(self, input_size: int = 1, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2, output_size: int = 24):
        super(CarbonLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Initialize hidden and cell states
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        out, _ = self.lstm(x, (h0, c0))
        # Take the last hidden state
        out = out[:, -1, :]
        out = self.fc(out)
        return out

def train_model(region: str, base_intensity: float, epochs: int = 50, lr: float = 0.001, batch_size: int = 32):
    logger.info(f"Training model for region: {region} with base intensity: {base_intensity}")
    data = generate_synthetic_data(region, base_intensity)
    
    # Split 80/20 train/test
    split_idx = int(0.8 * len(data))
    train_data = data[:split_idx]
    test_data = data[split_idx - SEQ_LENGTH:] # Need sequence length to predict first test point
    
    mean = np.mean(train_data)
    std = np.std(train_data)
    
    # Normalize
    train_scaled = (train_data - mean) / std
    test_scaled = (test_data - mean) / std
    
    X_train, y_train = create_sequences(train_scaled, SEQ_LENGTH, FORECAST_HORIZON)
    X_test, y_test = create_sequences(test_scaled, SEQ_LENGTH, FORECAST_HORIZON)
    
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train)
    X_test_t = torch.FloatTensor(X_test)
    y_test_t = torch.FloatTensor(y_test)
    
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CarbonLSTM().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        if (epoch + 1) % 10 == 0:
            logger.info(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}")
            
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_t.to(device))
        test_loss = criterion(test_outputs, y_test_t.to(device))
        mae = torch.mean(torch.abs(test_outputs - y_test_t.to(device)))
        
        # Denormalize for MAE in actual units
        actual_mae = mae.item() * std
        logger.info(f"Test MAE for {region}: {actual_mae:.2f} gCO2/kWh")
        
    os.makedirs(os.path.dirname(__file__) + '/model', exist_ok=True)
    model_path = os.path.join(os.path.dirname(__file__), f"model/{region}_model.pth")
    torch.save(model.state_dict(), model_path)
    
    scaler_path = os.path.join(os.path.dirname(__file__), f"model/{region}_scaler.json")
    with open(scaler_path, 'w') as f:
        json.dump({'mean': float(mean), 'std': float(std)}, f)
        
    logger.info(f"Saved model and scaler for {region}")

if __name__ == '__main__':
    regions = {
        'IN-SO': 620.0,
        'DK-DK1': 120.0,
        'IS': 18.0,
        'DE': 350.0
    }
    for region, base in regions.items():
        train_model(region, base)
