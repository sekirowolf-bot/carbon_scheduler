import os
import json
import numpy as np
import torch
import logging
from typing import List, Optional
from datetime import datetime
from fastapi import FastAPI, HTTPException
import uvicorn
from train import CarbonLSTM, SEQ_LENGTH, FORECAST_HORIZON

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CarbonForecaster:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.base_intensities = {
            'IN-SO': 620.0,
            'DK-DK1': 120.0,
            'IS': 18.0,
            'DE': 350.0
        }
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._load_models()

    def _load_models(self):
        model_dir = os.path.join(os.path.dirname(__file__), 'model')
        if not os.path.exists(model_dir):
            logger.warning(f"Model directory not found: {model_dir}")
            return

        for region in self.base_intensities.keys():
            model_path = os.path.join(model_dir, f"{region}_model.pth")
            scaler_path = os.path.join(model_dir, f"{region}_scaler.json")
            
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                try:
                    # Load Scaler
                    with open(scaler_path, 'r') as f:
                        self.scalers[region] = json.load(f)
                    
                    # Load Model
                    model = CarbonLSTM().to(self.device)
                    model.load_state_dict(torch.load(model_path, map_location=self.device))
                    model.eval()
                    self.models[region] = model
                    logger.info(f"Loaded model and scaler for {region}")
                except Exception as e:
                    logger.error(f"Error loading model for {region}: {e}")

    def predict(self, region: str, recent_data: Optional[List[float]] = None) -> List[float]:
        if region not in self.base_intensities:
            raise ValueError(f"Unknown region: {region}")

        # Use LSTM if available and we have enough recent data
        if region in self.models and recent_data is not None and len(recent_data) >= SEQ_LENGTH:
            scaler = self.scalers[region]
            mean = scaler['mean']
            std = scaler['std']
            
            # Use last SEQ_LENGTH points
            input_data = np.array(recent_data[-SEQ_LENGTH:])
            input_scaled = (input_data - mean) / std
            input_tensor = torch.FloatTensor(input_scaled).unsqueeze(0).unsqueeze(-1).to(self.device)
            
            with torch.no_grad():
                output_scaled = self.models[region](input_tensor).cpu().numpy()[0]
                
            output = output_scaled * std + mean
            return np.clip(output, a_min=0, a_max=2000).tolist()
            
        else:
            # Fallback: Synthetic forecast
            base = self.base_intensities[region]
            current_hour = datetime.utcnow().hour
            forecast = []
            for i in range(FORECAST_HORIZON):
                h = (current_hour + i) % 24
                # Simulate daily pattern: lowest around noon, highest at night
                val = base - np.cos((h - 12) * 2 * np.pi / 24) * 0.3 * base
                # Add noise
                val += np.random.normal(0, 0.05 * base)
                forecast.append(max(0.0, val))
            return np.clip(forecast, a_min=0, a_max=2000).tolist()

app = FastAPI(title="Carbon Forecaster API")
forecaster = CarbonForecaster()

@app.get("/forecast/{region}")
async def get_forecast(region: str):
    try:
        forecast = forecaster.predict(region)
        return {
            "region": region,
            "forecast": forecast,
            "generated_at": datetime.utcnow().isoformat(),
            "model_used": "lstm" if region in forecaster.models else "synthetic"
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.get("/forecast/{region}/summary")
async def get_forecast_summary(region: str):
    try:
        forecast = forecaster.predict(region)
        return {
            "region": region,
            "min": float(min(forecast)),
            "max": float(max(forecast)),
            "avg": float(sum(forecast)/len(forecast)),
            "greenest_hour": forecast.index(min(forecast)),
            "dirtiest_hour": forecast.index(max(forecast))
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "loaded_models": list(forecaster.models.keys())
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8005)
