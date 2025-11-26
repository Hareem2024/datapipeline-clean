import logging
from datetime import datetime, timedelta
from typing import Dict

import pandas as pd
import requests

from features import FeatureEngineering


logger = logging.getLogger(__name__)


class RealTimeDataAPI:
    """Handles real-time data fetching from external APIs."""

    def __init__(self, api_keys: Dict):
        self.weather_api_key = api_keys.get("weather")
        self.flight_api_key = api_keys.get("flight")

    def fetch_weather_data(self, airport_code: str) -> Dict:
        """Fetch current weather using OpenWeatherMap (by airport coordinates)."""
        airports = {
            "MUC": {"lat": 48.3538, "lon": 11.7861},
        }

        if airport_code not in airports or not self.weather_api_key:
            return {}

        coords = airports[airport_code]
        url = "https://api.openweathermap.org/data/2.5/weather"
        params = {
            "lat": coords["lat"],
            "lon": coords["lon"],
            "appid": self.weather_api_key,
            "units": "metric",
        }

        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            return {
                "temperature": data["main"]["temp"],
                "humidity": data["main"]["humidity"],
                "visibility": data.get("visibility", 10000) / 1000.0,
                "wind_speed": data["wind"]["speed"],
                "weather_condition": data["weather"][0]["main"],
            }
        except Exception as exc:
            logger.error("Error fetching weather: %s", exc)
            return {}

    def fetch_flight_status(self, flight_number: str, date: str) -> Dict:
        """Fetch live flight status (placeholder implementation)."""
        # Real implementation would call an aviation API.
        return {
            "flight_number": flight_number,
            "status": "scheduled",
            "scheduled_departure": datetime.now(),
            "estimated_departure": datetime.now() + timedelta(minutes=15),
            "gate": "A12",
            "terminal": "2",
        }

    def prepare_realtime_features(
        self,
        flight_data: Dict,
        feature_engineer: FeatureEngineering,
    ) -> pd.DataFrame:
        """Prepare real-time features for prediction from a single flight dict."""
        df = pd.DataFrame([flight_data])

        weather_data = self.fetch_weather_data(flight_data["origin_airport"])
        if weather_data:
            for key, value in weather_data.items():
                df[key] = value

        df = feature_engineer.create_all_features(df)
        X, _ = feature_engineer.prepare_model_data(df)
        return X


