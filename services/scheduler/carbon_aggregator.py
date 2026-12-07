import logging
import os
import json
from typing import List, Dict, Optional
from datetime import datetime, timezone
import httpx
import redis.asyncio as redis
import yaml
from pathlib import Path
from math import sin, pi

from .models import CarbonData

logger = logging.getLogger(__name__)

class CarbonSignalAggregator:
    def __init__(self, redis_client: redis.Redis, config_path: str = None):
        self.redis = redis_client
        self.http_client = httpx.AsyncClient(timeout=10.0)
        if config_path is None:
            config_path = os.environ.get(
                "CARBON_CONFIG_PATH",
                os.environ.get("CONFIG_PATH", "/app/configs/carbon_regions.yaml")
            )
            # If the Docker path doesn't exist, try relative to this file
            if not os.path.exists(config_path):
                fallback = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "carbon_regions.yaml")
                if os.path.exists(fallback):
                    config_path = os.path.abspath(fallback)
        self.regions_config = self._load_config(config_path)

    def _load_config(self, path: str) -> dict:
        try:
            with open(path, "r") as f:
                raw = yaml.safe_load(f)
                # The yaml has a top-level 'regions' key containing the region data
                regions = raw.get("regions", raw)
                # Normalize field names: static_carbon_intensity -> fallback_intensity
                normalized = {}
                for region, cfg in regions.items():
                    normalized[region] = {
                        "fallback_intensity": cfg.get("static_carbon_intensity", cfg.get("fallback_intensity", 500)),
                        "renewable_pct": cfg.get("static_renewable_pct", cfg.get("renewable_pct", 20)),
                        "label": cfg.get("label", region),
                    }
                return normalized
        except Exception as e:
            logger.warning(f"Failed to load carbon regions config from {path}: {e}")
            return {
                "IN-SO": {"fallback_intensity": 620, "renewable_pct": 30},
                "DK-DK1": {"fallback_intensity": 120, "renewable_pct": 80},
                "IS": {"fallback_intensity": 18, "renewable_pct": 99},
                "DE": {"fallback_intensity": 350, "renewable_pct": 45}
            }

    async def get_carbon_intensity(self, region: str) -> CarbonData:
        cache_key = f"carbon_intensity:{region}"
        cached = await self.redis.get(cache_key)
        if cached:
            try:
                data = json.loads(cached)
                data['timestamp'] = datetime.fromisoformat(data['timestamp'])
                return CarbonData(**data)
            except Exception as e:
                logger.error(f"Failed to parse cached carbon data for {region}: {e}")

        # Try Electricity Maps API
        try:
            # Replace with actual API key logic
            headers = {"auth-token": "dummy-token"}
            resp = await self.http_client.get(
                f"https://api.electricitymap.org/v3/carbon-intensity/latest?zone={region}",
                headers=headers
            )
            if resp.status_code == 200:
                data = resp.json()
                carbon_data = CarbonData(
                    region=region,
                    current_intensity=data.get("carbonIntensity", 0.0),
                    forecast=[],
                    renewable_pct=data.get("renewablePercentage", 0.0),
                    timestamp=datetime.now(timezone.utc),
                    is_fallback=False
                )
                await self._cache_carbon_data(cache_key, carbon_data)
                return carbon_data
        except Exception as e:
            logger.warning(f"Electricity Maps API failed for {region}: {e}")

        # Try UK Carbon Intensity API for UK (if region is GB)
        if region.startswith("GB"):
            try:
                resp = await self.http_client.get("https://api.carbonintensity.org.uk/intensity")
                if resp.status_code == 200:
                    data = resp.json()
                    intensity = data.get("data", [{}])[0].get("intensity", {}).get("actual", 0.0)
                    carbon_data = CarbonData(
                        region=region,
                        current_intensity=intensity,
                        forecast=[],
                        renewable_pct=0.0, # Not provided by this endpoint
                        timestamp=datetime.now(timezone.utc),
                        is_fallback=False
                    )
                    await self._cache_carbon_data(cache_key, carbon_data)
                    return carbon_data
            except Exception as e:
                logger.warning(f"UK Carbon Intensity API failed for {region}: {e}")

        # Static Fallback
        logger.info(f"Using static fallback for region {region}")
        fallback_cfg = self.regions_config.get(region, {"fallback_intensity": 500, "renewable_pct": 20})
        carbon_data = CarbonData(
            region=region,
            current_intensity=fallback_cfg.get("fallback_intensity", 500),
            forecast=[],
            renewable_pct=fallback_cfg.get("renewable_pct", 20),
            timestamp=datetime.now(timezone.utc),
            is_fallback=True
        )
        await self._cache_carbon_data(cache_key, carbon_data)
        return carbon_data

    async def _cache_carbon_data(self, key: str, data: CarbonData):
        dump = data.model_dump()
        dump['timestamp'] = dump['timestamp'].isoformat()
        await self.redis.set(key, json.dumps(dump), ex=300) # 5-min TTL

    async def get_forecast(self, region: str, hours: int = 24) -> List[float]:
        try:
            headers = {"auth-token": "dummy-token"}
            resp = await self.http_client.get(
                f"https://api.electricitymap.org/v3/carbon-intensity/forecast?zone={region}",
                headers=headers
            )
            if resp.status_code == 200:
                data = resp.json()
                forecast = [item.get("carbonIntensity", 0.0) for item in data.get("forecast", [])][:hours]
                if len(forecast) == hours:
                    return forecast
        except Exception as e:
            logger.warning(f"Electricity Maps forecast API failed for {region}: {e}")

        # Synthetic forecast
        logger.info(f"Generating synthetic forecast for {region}")
        current_data = await self.get_carbon_intensity(region)
        base = current_data.current_intensity
        forecast = []
        for i in range(hours):
            # Sine wave pattern ±20%
            variation = 0.2 * base * sin(2 * pi * i / 24)
            forecast.append(base + variation)
        return forecast

    async def get_all_regions(self) -> Dict[str, CarbonData]:
        regions = list(self.regions_config.keys())
        results = {}
        for region in regions:
            results[region] = await self.get_carbon_intensity(region)
        return results

    def find_greenest_window(self, forecast: List[float], duration_hours: int, deadline_hours: int) -> Optional[int]:
        if duration_hours > deadline_hours or duration_hours <= 0 or not forecast:
            return None
        
        best_start = None
        min_avg_carbon = float('inf')
        
        max_start = min(deadline_hours - duration_hours + 1, len(forecast) - duration_hours + 1)
        
        for start in range(max_start):
            window = forecast[start:start + duration_hours]
            if len(window) < duration_hours:
                break
            avg_carbon = sum(window) / duration_hours
            if avg_carbon < min_avg_carbon:
                min_avg_carbon = avg_carbon
                best_start = start
                
        return best_start
