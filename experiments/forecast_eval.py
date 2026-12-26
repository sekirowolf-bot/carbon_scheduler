"""
Chronological Forecast Evaluation:
Compares PyTorch CarbonLSTM against:
1. Persistence (24h Repeat): repeats the previous 24 observed hourly values.
2. Seasonal Naive (Same Hour Previous Day): predicts hour t+h using t+h-24.
3. Last-Value Persistence: repeats the most recent observed value y[t] for 24h.

Strictly chronological train/test split with no future leakage in scaling or training.
"""

import json
import os
import random
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
SEQ_LENGTH = 48
FORECAST_HORIZON = 24
TRAIN_HOURS = 180 * 24  # 4,320 hours chronological training split
TEST_HOURS = 240        # 10 days held-out chronological evaluation split

BASE_INTENSITIES = {
    "IN-SO": 620.0,
    "DK-DK1": 120.0,
    "IS": 18.0,
    "DE": 350.0,
}


class CarbonLSTM(nn.Module):
    def __init__(self, input_size: int = 1, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2, output_size: int = 24):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        out, _ = self.lstm(x, (h0, c0))
        return self.fc(out[:, -1, :])


def generate_carbon_trace(region: str, base: float, hours: int, rng: np.random.Generator) -> np.ndarray:
    """Generates realistic hourly carbon intensity trace for a region."""
    t = np.arange(hours, dtype=np.float64)
    if region == "IN-SO":
        daily = -np.cos((t - 13) * 2 * np.pi / 24) * 0.28 * base
        noise = rng.normal(0, 0.06 * base, hours)
    elif region == "DK-DK1":
        daily = np.sin((t + 4) * 2 * np.pi / 24) * 0.25 * base + np.sin(t * 2 * np.pi / 72) * 0.30 * base
        noise = rng.normal(0, 0.08 * base, hours)
    elif region == "IS":
        daily = np.sin(t * 2 * np.pi / 24) * 0.05 * base
        noise = rng.normal(0, 0.05 * base, hours)
    else:  # DE
        daily = -np.cos((t - 13) * 2 * np.pi / 24) * 0.22 * base + np.sin(t * 2 * np.pi / 48) * 0.12 * base
        noise = rng.normal(0, 0.07 * base, hours)

    trace = base + daily + noise
    return np.clip(trace, 5.0, 1200.0)


def evaluate_forecasters(seed: int = SEED, epochs: int = 12) -> Dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    rng = np.random.default_rng(seed)
    total_hours = TRAIN_HOURS + SEQ_LENGTH + TEST_HOURS + FORECAST_HORIZON

    results = {
        "seed": seed,
        "train_hours": TRAIN_HOURS,
        "test_hours": TEST_HOURS,
        "seq_length": SEQ_LENGTH,
        "forecast_horizon": FORECAST_HORIZON,
        "regions": {},
        "sample_series": {},
    }

    for region, base in BASE_INTENSITIES.items():
        # Single continuous chronological series; split strictly by index
        full_trace = generate_carbon_trace(region, base, total_hours, rng)
        train_trace = full_trace[:TRAIN_HOURS]
        # Test region starts immediately after train_trace (with SEQ_LENGTH lookback inside train/pre-window)
        test_start = TRAIN_HOURS

        # Fit scaler strictly on training split (no future leakage)
        mean = float(np.mean(train_trace))
        std = float(np.std(train_trace) + 1e-6)
        train_scaled = (train_trace - mean) / std

        X, y = [], []
        for i in range(len(train_scaled) - SEQ_LENGTH - FORECAST_HORIZON + 1):
            X.append(train_scaled[i : i + SEQ_LENGTH])
            y.append(train_scaled[i + SEQ_LENGTH : i + SEQ_LENGTH + FORECAST_HORIZON])
        X_arr = np.array(X, dtype=np.float32)[..., np.newaxis]
        y_arr = np.array(y, dtype=np.float32)

        dataset = TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_arr))
        loader = DataLoader(dataset, batch_size=64, shuffle=True)

        model = CarbonLSTM()
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.002)

        model.train()
        for _ in range(epochs):
            for bx, by in loader:
                optimizer.zero_grad()
                pred = model(bx)
                loss = criterion(pred, by)
                loss.backward()
                optimizer.step()

        model.eval()
        lstm_maes = []
        persist_24h_maes = []
        seasonal_naive_maes = []
        last_val_maes = []

        # Store one 72-hour rolling 1-step-ahead / 24h-block comparison for plotting
        sample_actual = []
        sample_lstm = []
        sample_persist_24h = []
        sample_last_val = []

        with torch.no_grad():
            for t in range(TEST_HOURS):
                idx = test_start + t
                hist_window = full_trace[idx - SEQ_LENGTH : idx]
                actual_future = full_trace[idx : idx + FORECAST_HORIZON]

                # 1. LSTM forecast
                inp = torch.FloatTensor((hist_window - mean) / std).unsqueeze(0).unsqueeze(-1)
                out_scaled = model(inp).numpy()[0]
                lstm_pred = np.clip(out_scaled * std + mean, 5.0, 1200.0)

                # 2. Persistence baseline: repeat previous 24 observed hourly values
                persist_24h_pred = hist_window[-FORECAST_HORIZON:]

                # 3. Seasonal naive: same hour of previous day (t + h - 24)
                seasonal_naive_pred = full_trace[idx - 24 : idx - 24 + FORECAST_HORIZON]

                # 4. Last-value persistence: repeat most recent observation y[t-1]
                last_val_pred = np.full(FORECAST_HORIZON, hist_window[-1], dtype=np.float64)

                lstm_maes.append(float(np.mean(np.abs(lstm_pred - actual_future))))
                persist_24h_maes.append(float(np.mean(np.abs(persist_24h_pred - actual_future))))
                seasonal_naive_maes.append(float(np.mean(np.abs(seasonal_naive_pred - actual_future))))
                last_val_maes.append(float(np.mean(np.abs(last_val_pred - actual_future))))

                # Capture 3 consecutive non-overlapping 24h forecast blocks (72h total)
                if t in (0, 24, 48):
                    sample_actual.extend(actual_future.tolist())
                    sample_lstm.extend(lstm_pred.tolist())
                    sample_persist_24h.extend(persist_24h_pred.tolist())
                    sample_last_val.extend(last_val_pred.tolist())

        results["regions"][region] = {
            "lstm_mae": round(float(np.mean(lstm_maes)), 3),
            "persistence_24h_mae": round(float(np.mean(persist_24h_maes)), 3),
            "seasonal_naive_mae": round(float(np.mean(seasonal_naive_maes)), 3),
            "last_value_persistence_mae": round(float(np.mean(last_val_maes)), 3),
        }
        results["sample_series"][region] = {
            "actual": [round(x, 2) for x in sample_actual],
            "lstm": [round(x, 2) for x in sample_lstm],
            "persistence_24h": [round(x, 2) for x in sample_persist_24h],
            "last_value_persistence": [round(x, 2) for x in sample_last_val],
        }
        r = results["regions"][region]
        print(
            f"  {region:6s} | LSTM MAE: {r['lstm_mae']:6.2f} | "
            f"Persist-24h / Seasonal-Naive MAE: {r['persistence_24h_mae']:6.2f} | "
            f"Last-Val Persist MAE: {r['last_value_persistence_mae']:6.2f}"
        )

    out_path = os.path.join(os.path.dirname(__file__), "results", "forecast_eval.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved forecast evaluation to {out_path}")
    return results


if __name__ == "__main__":
    evaluate_forecasters()
