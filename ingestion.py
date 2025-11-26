import logging
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


logger = logging.getLogger(__name__)


class DataIngestion:
    """Handles data ingestion from Eurocontrol CSV files."""

    def __init__(self, data_directory: str):
        self.data_dir = Path(data_directory)

    def load_csv_data(self, filename: str) -> pd.DataFrame:
        """Load CSV data from a file in the configured data directory."""
        try:
            filepath = self.data_dir / filename
            df = pd.read_csv(filepath, encoding="utf-8")
            logger.info("Loaded %d records from %s", len(df), filename)
            return df
        except Exception as exc:
            logger.error("Error loading %s: %s", filename, exc)
            raise

    def load_historical_flights(self) -> pd.DataFrame:
        """Load historical flight data."""
        return self.load_csv_data("eurocontrol_flights.csv")

    def load_delay_records(self) -> pd.DataFrame:
        """Load historical delay records."""
        return self.load_csv_data("eurocontrol_delays.csv")

    def load_weather_data(self) -> pd.DataFrame:
        """Load historical weather data."""
        return self.load_csv_data("weather_history.csv")


