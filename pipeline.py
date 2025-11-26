import logging
from datetime import datetime, timedelta
from typing import Dict, Tuple

import pandas as pd

from analysis_module import DataAnalysis
from cleaning import DataCleaning
from features import FeatureEngineering
from ingestion import DataIngestion
from realtime_api import RealTimeDataAPI
from storage import SnowflakeStorage


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DelayPilotPipeline:
    """Main pipeline orchestrator for the DelayPilot data pipeline."""

    def __init__(self, config: Dict):
        self.config = config
        self.ingestion = DataIngestion(config["data_directory"])
        self.storage = SnowflakeStorage(config["snowflake"])
        self.feature_engineer = FeatureEngineering()
        self.api_client = RealTimeDataAPI(config["api_keys"])

    def run_historical_pipeline(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Run the complete historical data pipeline."""
        logger.info("Starting historical data pipeline...")

        flights_df = self.ingestion.load_historical_flights()
        weather_df = self.ingestion.load_weather_data()

        flights_df = DataCleaning.clean_flight_data(flights_df)

        self.storage.store_dataframe(
            flights_df,
            "raw_flights",
            self.config["snowflake"]["database"],
            "raw_data",
        )

        stats = DataAnalysis.generate_statistics(flights_df)
        logger.info("Analysis results: %s", stats)

        flights_df = self.feature_engineer.create_all_features(flights_df, weather_df)
        X, y = self.feature_engineer.prepare_model_data(flights_df)

        feature_df = X.copy()
        feature_df["delay_minutes"] = y
        self.storage.store_dataframe(
            feature_df,
            "model_features",
            self.config["snowflake"]["database"],
            "ml_data",
        )

        logger.info("Historical pipeline completed successfully")
        return X, y

    def prepare_realtime_prediction(self, flight_data: Dict) -> pd.DataFrame:
        """Prepare real-time data for prediction."""
        return self.api_client.prepare_realtime_features(
            flight_data,
            self.feature_engineer,
        )


def default_config() -> Dict:
    """Return a simple default configuration dict."""
    return {
        "data_directory": "./data",
        "snowflake": {
            "user": "your_user",
            "password": "your_password",
            "account": "your_account",
            "warehouse": "COMPUTE_WH",
            "database": "DELAYPILOT_DB",
            "schema": "PUBLIC",
        },
        "api_keys": {
            "weather": "your_openweather_key",
            "flight": "your_flight_api_key",
        },
    }


if __name__ == "__main__":
    config = default_config()

    pipeline = DelayPilotPipeline(config)

    X, y = pipeline.run_historical_pipeline()

    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Target variable shape: {y.shape}")
    print(f"\nFeature columns:\n{X.columns.tolist()}")
    print("\nData ready for model training!")

    realtime_flight = {
        "flight_number": "LH123",
        "airline": "Lufthansa",
        "origin_airport": "MUC",
        "destination_airport": "FRA",
        "scheduled_departure_time": datetime.now() + timedelta(hours=2),
        "scheduled_arrival_time": datetime.now() + timedelta(hours=3),
        "aircraft_type": "A320",
    }

    X_realtime = pipeline.prepare_realtime_prediction(realtime_flight)
    print(
        f"\nReal-time feature vector ready for prediction: {X_realtime.shape}",
    )


