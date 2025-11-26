import logging
from typing import Dict

import pandas as pd


logger = logging.getLogger(__name__)


class DataAnalysis:
    """Performs exploratory data analysis on cleaned flight data."""

    @staticmethod
    def generate_statistics(df: pd.DataFrame) -> Dict:
        """Generate a simple statistical summary for delays."""
        stats = {
            "total_flights": len(df),
            "delayed_flights": len(df[df["delay_minutes"] > 0]),
            "avg_delay": df[df["delay_minutes"] > 0]["delay_minutes"].mean(),
            "max_delay": df["delay_minutes"].max(),
            "delay_rate": len(df[df["delay_minutes"] > 0]) / len(df) * 100,
        }
        return stats

    @staticmethod
    def analyze_delay_patterns(df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate delays by hour of day."""
        df["hour"] = df["scheduled_departure_time"].dt.hour
        df["day_of_week"] = df["scheduled_departure_time"].dt.dayofweek
        df["month"] = df["scheduled_departure_time"].dt.month

        hourly_delays = df.groupby("hour")["delay_minutes"].agg(["mean", "count"])
        return hourly_delays

    @staticmethod
    def identify_outliers(df: pd.DataFrame, column: str) -> pd.DataFrame:
        """Identify outliers using the IQR method."""
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
        logger.info("Found %d outliers in %s", len(outliers), column)
        return outliers


